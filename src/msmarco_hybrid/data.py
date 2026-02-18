from __future__ import annotations

import re
import shutil
import tarfile
from pathlib import Path
from typing import Any

import requests
import yaml
from tqdm import tqdm

from msmarco_hybrid.utils import ensure_dir, get_logger, md5_file, read_tsv, sha256_file, write_tsv

LOGGER = get_logger(__name__)


def _extract_md5_candidate(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip().strip('"').lower()
    if re.fullmatch(r"[a-f0-9]{32}", value):
        return value
    return None


def _safe_extract_tar_gz(archive_path: Path, output_dir: Path) -> None:
    ensure_dir(output_dir)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = output_dir / member.name
            resolved_member = member_path.resolve()
            resolved_base = output_dir.resolve()
            if not str(resolved_member).startswith(str(resolved_base)):
                raise ValueError(f"Unsafe path in archive {archive_path}: {member.name}")
        tar.extractall(path=output_dir)


def _verify_file(
    file_path: Path,
    expected_sha256: str | None,
    expected_md5: str | None,
    expected_size: int | None,
    remote_headers: dict[str, str] | None,
) -> None:
    actual_size = file_path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise ValueError(
            f"Size mismatch for {file_path.name}: expected={expected_size}, actual={actual_size}"
        )

    if expected_sha256:
        actual_sha256 = sha256_file(file_path)
        if actual_sha256.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA256 mismatch for {file_path.name}: expected={expected_sha256}, actual={actual_sha256}"
            )
        LOGGER.info("Verified SHA256 for %s", file_path.name)
        return

    md5_source = expected_md5
    if not md5_source and remote_headers:
        md5_source = _extract_md5_candidate(remote_headers.get("Content-MD5"))
        if not md5_source:
            md5_source = _extract_md5_candidate(remote_headers.get("ETag"))

    if md5_source:
        actual_md5 = md5_file(file_path)
        if actual_md5.lower() != md5_source.lower():
            raise ValueError(
                f"MD5 mismatch for {file_path.name}: expected={md5_source}, actual={actual_md5}"
            )
        LOGGER.info("Verified MD5 for %s", file_path.name)
        return

    if expected_size is not None:
        LOGGER.info("Verified size only for %s (checksum unavailable)", file_path.name)
    else:
        LOGGER.warning("No checksum/size available for %s; skipped integrity check", file_path.name)


def _download_file(url: str, output_path: Path, timeout_sec: int) -> dict[str, str]:
    ensure_dir(output_path.parent)

    with requests.get(url, stream=True, timeout=timeout_sec) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", "0"))
        progress = tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc=output_path.name)
        with output_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                progress.update(len(chunk))
        progress.close()
        return dict(response.headers)


def _head_headers(url: str, timeout_sec: int) -> dict[str, str]:
    with requests.head(url, timeout=timeout_sec, allow_redirects=True) as response:
        response.raise_for_status()
        return dict(response.headers)


def _find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    if len(matches) > 1:
        LOGGER.warning("Multiple matches for %s; using %s", filename, matches[0])
    return matches[0]


def _normalize_qrels(raw_qrels_path: Path, output_qrels_path: Path) -> None:
    rows = read_tsv(raw_qrels_path)
    normalized: list[list[str]] = []
    for row in rows:
        if len(row) >= 4:
            qid, _, pid, rel = row[:4]
        elif len(row) == 3:
            qid, pid, rel = row
        else:
            continue
        normalized.append([qid, pid, rel])
    write_tsv(output_qrels_path, normalized)


def _build_smoke_dataset(processed_dir: Path) -> None:
    LOGGER.info("Generating deterministic smoke dataset in %s", processed_dir)
    ensure_dir(processed_dir)

    collection_rows = [
        ["d1", "python package management with virtual environments"],
        ["d2", "bm25 lexical retrieval ranks documents by term frequency"],
        ["d3", "dense retrieval uses transformer encoders and cosine similarity"],
        ["d4", "cross encoder distillation can improve bi encoder quality"],
        ["d5", "hard negatives are informative for representation learning"],
        ["d6", "ms marco passage ranking benchmark for web search"],
        ["d7", "paired bootstrap test checks significance of metric deltas"],
        ["d8", "latency and memory footprint are important serving constraints"],
        ["d9", "retrieval fusion combines bm25 and dense scores"],
        ["d10", "random negatives often lead to weaker retrieval performance"],
        ["d11", "deterministic training requires fixed seeds"],
        ["d12", "query passage relevance labels define ground truth qrels"],
    ]
    queries_train_rows = [
        ["q1", "how to install python deps in virtualenv"],
        ["q2", "what is bm25 ranking"],
        ["q3", "explain dense retrieval model"],
        ["q4", "why use hard negatives"],
        ["q5", "what is distillation in retrieval"],
        ["q6", "what does paired bootstrap test do"],
    ]
    queries_dev_rows = [
        ["qd1", "bm25 plus dense fusion"],
        ["qd2", "distillation for bi encoder"],
        ["qd3", "hard negatives vs random negatives"],
        ["qd4", "ms marco retrieval benchmark"],
    ]
    qrels_dev_rows = [
        ["qd1", "d9", "1"],
        ["qd1", "d2", "1"],
        ["qd2", "d4", "1"],
        ["qd3", "d5", "1"],
        ["qd3", "d10", "0"],
        ["qd4", "d6", "1"],
    ]
    triples_rows = [
        ["q1", "d1", "d10"],
        ["q2", "d2", "d11"],
        ["q3", "d3", "d2"],
        ["q4", "d5", "d10"],
        ["q5", "d4", "d1"],
        ["q6", "d7", "d3"],
        ["q1", "d1", "d8"],
        ["q2", "d2", "d12"],
        ["q3", "d3", "d7"],
        ["q4", "d5", "d1"],
        ["q5", "d4", "d9"],
        ["q6", "d7", "d12"],
    ]

    write_tsv(processed_dir / "collection.tsv", collection_rows)
    write_tsv(processed_dir / "queries.train.tsv", queries_train_rows)
    write_tsv(processed_dir / "queries.dev.tsv", queries_dev_rows)
    write_tsv(processed_dir / "qrels.dev.tsv", qrels_dev_rows)
    write_tsv(processed_dir / "triples.train.small.tsv", triples_rows)


def _download_full_dataset(cfg: dict[str, Any]) -> None:
    dataset_cfg = cfg["dataset"]
    paths_cfg = cfg["paths"]

    raw_dir = ensure_dir(paths_cfg["raw_dir"])
    external_dir = ensure_dir(paths_cfg["external_dir"])
    processed_dir = ensure_dir(paths_cfg["processed_dir"])

    manifest_path = Path(dataset_cfg["manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    timeout_sec = int(dataset_cfg.get("download_timeout_sec", 120))
    verify_remote_md5 = bool(dataset_cfg.get("verify_remote_md5", True))

    for item in manifest["files"]:
        url = item["url"]
        filename = item.get("filename") or Path(url).name
        output_path = raw_dir / filename

        remote_headers: dict[str, str] | None = None
        if output_path.exists():
            LOGGER.info("Skipping existing file: %s", output_path)
            if verify_remote_md5:
                try:
                    remote_headers = _head_headers(url, timeout_sec=timeout_sec)
                except requests.RequestException as exc:
                    LOGGER.warning("HEAD request failed for %s: %s", url, exc)
        else:
            LOGGER.info("Downloading %s", url)
            remote_headers = _download_file(url, output_path, timeout_sec=timeout_sec)

        _verify_file(
            file_path=output_path,
            expected_sha256=item.get("sha256"),
            expected_md5=item.get("md5"),
            expected_size=item.get("size_bytes"),
            remote_headers=remote_headers,
        )

        if filename.endswith(".tar.gz"):
            extract_target = external_dir / filename.replace(".tar.gz", "")
            if extract_target.exists() and any(extract_target.iterdir()):
                LOGGER.info("Archive already extracted: %s", extract_target)
            else:
                LOGGER.info("Extracting %s", filename)
                _safe_extract_tar_gz(output_path, extract_target)

    collection_src = _find_file(external_dir, "collection.tsv")
    queries_train_src = _find_file(external_dir, "queries.train.tsv")
    queries_dev_src = _find_file(external_dir, "queries.dev.tsv")
    triples_src = _find_file(external_dir, "triples.train.small.tsv")
    qrels_dev_src = raw_dir / "qrels.dev.tsv"
    if not qrels_dev_src.exists():
        qrels_dev_src = _find_file(external_dir, "qrels.dev.tsv")

    shutil.copyfile(collection_src, processed_dir / "collection.tsv")
    shutil.copyfile(queries_train_src, processed_dir / "queries.train.tsv")
    shutil.copyfile(queries_dev_src, processed_dir / "queries.dev.tsv")
    shutil.copyfile(triples_src, processed_dir / "triples.train.small.tsv")
    _normalize_qrels(qrels_dev_src, processed_dir / "qrels.dev.tsv")


def run_data_step(cfg: dict[str, Any]) -> None:
    mode = cfg["dataset"].get("mode", "smoke")
    processed_dir = Path(cfg["paths"]["processed_dir"])

    if mode == "smoke":
        _build_smoke_dataset(processed_dir)
        return

    if mode == "full":
        _download_full_dataset(cfg)
        return

    raise ValueError(f"Unsupported dataset.mode: {mode}")
