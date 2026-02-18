from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from msmarco_hybrid.utils import read_tsv


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in read_tsv(path):
        if len(row) < 3:
            continue
        qid, pid, rel = row[:3]
        qrels[qid][pid] = int(rel)
    return dict(qrels)


def _relevant_set(qrels_for_query: dict[str, int]) -> set[str]:
    return {pid for pid, rel in qrels_for_query.items() if rel > 0}


def reciprocal_rank_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def success_at_1(ranked_doc_ids: list[str], relevant: set[str]) -> float:
    if not ranked_doc_ids:
        return 0.0
    return 1.0 if ranked_doc_ids[0] in relevant else 0.0


def recall_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for pid in ranked_doc_ids[:k] if pid in relevant)
    return hits / len(relevant)


def average_precision_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit_count = 0
    precision_sum = 0.0
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        if pid in relevant:
            hit_count += 1
            precision_sum += hit_count / rank
    if hit_count == 0:
        return 0.0
    return precision_sum / len(relevant)


def ndcg_at_k(ranked_doc_ids: list[str], qrels_for_query: dict[str, int], k: int) -> float:
    dcg = 0.0
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        rel = qrels_for_query.get(pid, 0)
        dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted(qrels_for_query.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def compute_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float | list[float]]:
    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []
    recall_scores: list[float] = []
    success_scores: list[float] = []
    map_scores: list[float] = []

    qids = sorted(qrels.keys())
    for qid in qids:
        ranked = rankings.get(qid, [])
        relset = _relevant_set(qrels[qid])

        mrr_scores.append(reciprocal_rank_at_k(ranked, relset, k=10))
        ndcg_scores.append(ndcg_at_k(ranked, qrels[qid], k=10))
        recall_scores.append(recall_at_k(ranked, relset, k=100))
        success_scores.append(success_at_1(ranked, relset))
        map_scores.append(average_precision_at_k(ranked, relset, k=1000))

    def mean(values: Iterable[float]) -> float:
        values = list(values)
        return float(sum(values) / max(len(values), 1))

    return {
        "MRR@10": mean(mrr_scores),
        "nDCG@10": mean(ndcg_scores),
        "Recall@100": mean(recall_scores),
        "Success@1": mean(success_scores),
        "MAP@1000": mean(map_scores),
        "per_query_mrr@10": mrr_scores,
    }
