from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from msmarco_hybrid.utils import ensure_dir


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _merge_dict(out[key], value)
        else:
            out[key] = value
    return out


def default_config() -> dict[str, Any]:
    return {
        "seed": 1337,
        "deterministic": True,
        "paths": {
            "data_dir": "data",
            "artifacts_dir": "artifacts",
            "raw_dir": "data/raw",
            "external_dir": "data/external",
            "processed_dir": "data/processed",
            "runs_dir": "artifacts/runs",
            "models_dir": "artifacts/models",
            "results_json": "artifacts/results.json",
            "report_md": "artifacts/report.md",
        },
        "dataset": {
            "mode": "smoke",
            "manifest_path": "configs/data_manifest_full.yaml",
            "download_timeout_sec": 120,
            "verify_remote_md5": True,
        },
        "training": {
            "model_name": "intfloat/e5-base-v2",
            "teacher_model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "max_length": 128,
            "batch_size": 8,
            "epochs": 1,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "temperature": 0.05,
            "margin": 0.2,
            "margin_weight": 0.5,
            "distillation_weight": 1.0,
            "grad_accum_steps": 1,
            "num_workers": 0,
            "max_steps": None,
            "device": "auto",
        },
        "evaluation": {
            "topk": 1000,
            "retrieval_batch_size": 64,
            "alpha_grid": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
            "beta_grid": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
            "bootstrap_samples": 2000,
        },
        "experiments": [],
    }


def load_config(config_path: str | Path) -> dict[str, Any]:
    p = Path(config_path)
    with p.open("r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}

    cfg = _merge_dict(default_config(), user_config)

    for _, raw_path in cfg["paths"].items():
        path = Path(raw_path)
        if path.suffix:
            ensure_dir(path.parent)
        else:
            ensure_dir(path)

    if not cfg.get("experiments"):
        raise ValueError("Config requires a non-empty experiments list.")

    return cfg


def get_experiment_map(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {exp["name"]: exp for exp in cfg["experiments"]}
