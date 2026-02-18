from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from transformers import AutoTokenizer

from msmarco_hybrid.metrics import compute_metrics, load_qrels
from msmarco_hybrid.model import BiEncoder
from msmarco_hybrid.report import write_report
from msmarco_hybrid.significance import paired_bootstrap_pvalue
from msmarco_hybrid.utils import ensure_dir, get_logger, read_tsv, set_seed, utc_now_iso, write_json

LOGGER = get_logger(__name__)


@dataclass
class Corpus:
    doc_ids: list[str]
    doc_texts: list[str]


class BM25Retriever:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.tokens = [doc.lower().split() for doc in corpus.doc_texts]
        self.index = BM25Okapi(self.tokens)
        self.index_ram_bytes = sum(len(token.encode("utf-8")) for doc in self.tokens for token in doc)

    def retrieve(self, query: str, topk: int) -> list[tuple[str, float]]:
        query_tokens = query.lower().split()
        scores = self.index.get_scores(query_tokens)
        if topk >= len(self.corpus.doc_ids):
            top_idx = np.argsort(-scores)
        else:
            top_idx = np.argpartition(-scores, topk)[:topk]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.corpus.doc_ids[i], float(scores[i])) for i in top_idx]


class DenseRetriever:
    def __init__(
        self,
        cfg: dict[str, Any],
        checkpoint_path: Path,
        retrieval_batch_size: int,
        device: torch.device,
    ) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Dense checkpoint missing: {checkpoint_path}")

        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model_name = payload["model_name"]

        self.device = device
        self.batch_size = retrieval_batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = BiEncoder(model_name, shared_weights=True)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.to(device)
        self.model.eval()

        self.doc_ids: list[str] = []
        self.doc_embeddings: np.ndarray | None = None

    def _encode_texts(self, texts: list[str], is_query: bool, max_length: int) -> np.ndarray:
        vectors: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}

                if is_query:
                    emb = self.model.encode_queries(**enc)
                else:
                    emb = self.model.encode_docs(**enc)

                vectors.append(emb.detach().cpu().numpy())
        return np.vstack(vectors)

    def build_index(self, corpus: Corpus, max_length: int) -> None:
        self.doc_ids = corpus.doc_ids
        self.doc_embeddings = self._encode_texts(corpus.doc_texts, is_query=False, max_length=max_length)

    @property
    def index_ram_bytes(self) -> int:
        if self.doc_embeddings is None:
            return 0
        return int(self.doc_embeddings.nbytes)

    def retrieve(self, query: str, topk: int, max_length: int) -> list[tuple[str, float]]:
        if self.doc_embeddings is None:
            raise RuntimeError("Dense index not built")

        q_emb = self._encode_texts([query], is_query=True, max_length=max_length)[0]
        scores = np.dot(self.doc_embeddings, q_emb)

        if topk >= len(self.doc_ids):
            top_idx = np.argsort(-scores)
        else:
            top_idx = np.argpartition(-scores, topk)[:topk]
            top_idx = top_idx[np.argsort(-scores[top_idx])]

        return [(self.doc_ids[i], float(scores[i])) for i in top_idx]


def _load_corpus_and_queries(cfg: dict[str, Any]) -> tuple[Corpus, dict[str, str]]:
    processed_dir = Path(cfg["paths"]["processed_dir"])
    collection_rows = read_tsv(processed_dir / "collection.tsv")
    queries_rows = read_tsv(processed_dir / "queries.dev.tsv")

    doc_ids = [row[0] for row in collection_rows if len(row) >= 2]
    doc_texts = [row[1] for row in collection_rows if len(row) >= 2]
    queries = {row[0]: row[1] for row in queries_rows if len(row) >= 2}

    return Corpus(doc_ids=doc_ids, doc_texts=doc_texts), queries


def _rankings_from_results(results: dict[str, list[tuple[str, float]]]) -> dict[str, list[str]]:
    return {qid: [pid for pid, _ in doc_scores] for qid, doc_scores in results.items()}


def _scores_to_map(results: dict[str, list[tuple[str, float]]]) -> dict[str, dict[str, float]]:
    return {qid: {pid: score for pid, score in ranked} for qid, ranked in results.items()}


def _normalize_score_map(score_map: dict[str, float]) -> dict[str, float]:
    if not score_map:
        return {}
    values = list(score_map.values())
    mn, mx = min(values), max(values)
    if math.isclose(mx, mn):
        return {k: 0.0 for k in score_map}
    return {k: (v - mn) / (mx - mn) for k, v in score_map.items()}


def _fuse_scores(
    bm25_scores: dict[str, dict[str, float]],
    dense_scores: dict[str, dict[str, float]],
    alpha: float,
    beta: float,
    topk: int,
) -> dict[str, list[tuple[str, float]]]:
    fused: dict[str, list[tuple[str, float]]] = {}
    for qid in dense_scores.keys():
        b = _normalize_score_map(bm25_scores.get(qid, {}))
        d = _normalize_score_map(dense_scores.get(qid, {}))

        all_doc_ids = set(b.keys()) | set(d.keys())
        scored = [(pid, alpha * b.get(pid, 0.0) + beta * d.get(pid, 0.0)) for pid in all_doc_ids]
        scored.sort(key=lambda x: x[1], reverse=True)
        fused[qid] = scored[:topk]
    return fused


def _tune_fusion(
    bm25_scores: dict[str, dict[str, float]],
    dense_scores: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    alpha_grid: list[float],
    beta_grid: list[float],
    topk: int,
) -> tuple[float, float, dict[str, list[tuple[str, float]]]]:
    best_alpha, best_beta = 0.5, 0.5
    best_rankings: dict[str, list[tuple[str, float]]] = {}
    best_mrr = -1.0

    for alpha in alpha_grid:
        for beta in beta_grid:
            if math.isclose(alpha, 0.0) and math.isclose(beta, 0.0):
                continue
            fused = _fuse_scores(bm25_scores, dense_scores, alpha, beta, topk=topk)
            metrics = compute_metrics(_rankings_from_results(fused), qrels)
            if metrics["MRR@10"] > best_mrr:
                best_mrr = float(metrics["MRR@10"])
                best_alpha, best_beta = float(alpha), float(beta)
                best_rankings = fused

    return best_alpha, best_beta, best_rankings


def _latency_p95_ms(latencies_ms: list[float]) -> float:
    if not latencies_ms:
        return 0.0
    return float(np.percentile(np.array(latencies_ms), 95))


def _resolve_device(device_setting: str) -> torch.device:
    if device_setting != "auto":
        return torch.device(device_setting)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_eval_step(cfg: dict[str, Any]) -> dict[str, Any]:
    set_seed(cfg["seed"], deterministic=cfg["deterministic"])

    corpus, queries = _load_corpus_and_queries(cfg)
    qrels = load_qrels(str(Path(cfg["paths"]["processed_dir"]) / "qrels.dev.tsv"))

    eval_cfg = cfg["evaluation"]
    topk = int(eval_cfg["topk"])
    retrieval_batch_size = int(eval_cfg["retrieval_batch_size"])
    alpha_grid = [float(v) for v in eval_cfg["alpha_grid"]]
    beta_grid = [float(v) for v in eval_cfg["beta_grid"]]

    bm25 = BM25Retriever(corpus)

    bm25_results: dict[str, list[tuple[str, float]]] = {}
    bm25_latencies: list[float] = []
    for qid, query in tqdm(queries.items(), desc="bm25"):
        t0 = time.perf_counter()
        bm25_results[qid] = bm25.retrieve(query, topk=topk)
        bm25_latencies.append((time.perf_counter() - t0) * 1000.0)

    bm25_score_map = _scores_to_map(bm25_results)

    device = _resolve_device(cfg["training"].get("device", "auto"))
    dense_cache: dict[str, dict[str, Any]] = {}

    runs: list[dict[str, Any]] = []
    per_query_mrr: dict[str, list[float]] = {}

    for exp in cfg["experiments"]:
        name = exp["name"]
        kind = exp.get("kind", "dense")
        group = exp.get("group", "other")
        fusion = exp.get("fusion", "dense_only")

        if kind == "bm25_only":
            rankings = _rankings_from_results(bm25_results)
            metrics = compute_metrics(rankings, qrels)
            per_query_mrr[name] = list(metrics["per_query_mrr@10"])
            metrics_no_vector = {k: v for k, v in metrics.items() if not k.startswith("per_query_")}
            runs.append(
                {
                    "name": name,
                    "group": group,
                    "kind": kind,
                    "fusion": fusion,
                    "metrics": metrics_no_vector,
                    "latency_ms_p95": _latency_p95_ms(bm25_latencies),
                    "index_ram_bytes": bm25.index_ram_bytes,
                    "fusion_params": {"alpha": 1.0, "beta": 0.0},
                }
            )
            continue

        source_name = exp.get("reuse_from") or name
        if source_name not in dense_cache:
            ckpt_path = Path(cfg["paths"]["models_dir"]) / f"{source_name}.pt"
            dense = DenseRetriever(
                cfg=cfg,
                checkpoint_path=ckpt_path,
                retrieval_batch_size=retrieval_batch_size,
                device=device,
            )
            dense.build_index(corpus, max_length=int(cfg["training"]["max_length"]))

            dense_results: dict[str, list[tuple[str, float]]] = {}
            dense_latencies: list[float] = []
            for qid, query in tqdm(queries.items(), desc=f"dense:{source_name}"):
                t0 = time.perf_counter()
                dense_results[qid] = dense.retrieve(
                    query,
                    topk=topk,
                    max_length=int(cfg["training"]["max_length"]),
                )
                dense_latencies.append((time.perf_counter() - t0) * 1000.0)

            dense_cache[source_name] = {
                "results": dense_results,
                "latencies": dense_latencies,
                "index_ram_bytes": dense.index_ram_bytes,
            }

        dense_results = dense_cache[source_name]["results"]
        dense_latencies = dense_cache[source_name]["latencies"]
        dense_scores = _scores_to_map(dense_results)

        alpha, beta = 0.0, 1.0
        final_results = dense_results
        index_ram_bytes = int(dense_cache[source_name]["index_ram_bytes"])

        if fusion == "hybrid":
            alpha, beta, final_results = _tune_fusion(
                bm25_scores=bm25_score_map,
                dense_scores=dense_scores,
                qrels=qrels,
                alpha_grid=alpha_grid,
                beta_grid=beta_grid,
                topk=topk,
            )
            index_ram_bytes += bm25.index_ram_bytes
        elif fusion == "dense_only":
            alpha, beta = 0.0, 1.0
        else:
            raise ValueError(f"Unsupported fusion type: {fusion}")

        rankings = _rankings_from_results(final_results)
        metrics = compute_metrics(rankings, qrels)
        per_query_mrr[name] = list(metrics["per_query_mrr@10"])
        metrics_no_vector = {k: v for k, v in metrics.items() if not k.startswith("per_query_")}

        runs.append(
            {
                "name": name,
                "group": group,
                "kind": kind,
                "fusion": fusion,
                "metrics": metrics_no_vector,
                "latency_ms_p95": _latency_p95_ms(dense_latencies),
                "index_ram_bytes": index_ram_bytes,
                "fusion_params": {"alpha": alpha, "beta": beta},
            }
        )

    run_by_name = {run["name"]: run for run in runs}
    significance: list[dict[str, Any]] = []

    references = ["bm25_only", "biencoder_plain"]
    for run in runs:
        if run["name"] in references:
            continue
        for ref in references:
            if ref not in run_by_name:
                continue
            stats = paired_bootstrap_pvalue(
                candidate=per_query_mrr[run["name"]],
                reference=per_query_mrr[ref],
                n_samples=int(eval_cfg["bootstrap_samples"]),
                seed=int(cfg["seed"]),
            )
            significance.append(
                {
                    "metric": "MRR@10",
                    "run": run["name"],
                    "vs": ref,
                    "delta": stats["delta"],
                    "p_value": stats["p_value"],
                }
            )

    results = {
        "title": "Distilled Hybrid Sparse-Dense Retrieval on MS MARCO Passage Ranking",
        "generated_at_utc": utc_now_iso(),
        "config": {
            "seed": cfg["seed"],
            "dataset_mode": cfg["dataset"]["mode"],
            "training_model": cfg["training"]["model_name"],
            "teacher_model": cfg["training"]["teacher_model_name"],
        },
        "runs": runs,
        "significance": significance,
    }

    results_path = Path(cfg["paths"]["results_json"])
    ensure_dir(results_path.parent)
    write_json(results_path, results)

    report_path = Path(cfg["paths"]["report_md"])
    write_report(report_path, results)

    LOGGER.info("Wrote evaluation outputs: %s and %s", results_path, report_path)
    return results


def run_report_step(cfg: dict[str, Any]) -> None:
    results_path = Path(cfg["paths"]["results_json"])
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    write_report(Path(cfg["paths"]["report_md"]), results)
