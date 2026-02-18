from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from msmarco_hybrid.config import get_experiment_map
from msmarco_hybrid.datasets import TriplesDataset, collate_raw_text
from msmarco_hybrid.model import BiEncoder
from msmarco_hybrid.utils import ensure_dir, get_logger, set_seed

LOGGER = get_logger(__name__)


def _resolve_device(device_setting: str) -> torch.device:
    if device_setting != "auto":
        return torch.device(device_setting)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _tokenize_batch(tokenizer: AutoTokenizer, texts: list[str], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items()}


def _checkpoint_path(cfg: dict[str, Any], run_name: str) -> Path:
    return Path(cfg["paths"]["models_dir"]) / f"{run_name}.pt"


def _metadata_path(cfg: dict[str, Any], run_name: str) -> Path:
    return Path(cfg["paths"]["runs_dir"]) / run_name / "train_metrics.json"


def _save_checkpoint(
    cfg: dict[str, Any],
    run_name: str,
    model: BiEncoder,
    tokenizer: AutoTokenizer,
    train_meta: dict[str, Any],
) -> None:
    ckpt_path = _checkpoint_path(cfg, run_name)
    ensure_dir(ckpt_path.parent)
    ensure_dir(_metadata_path(cfg, run_name).parent)

    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": cfg["training"]["model_name"],
        "train_meta": train_meta,
    }
    torch.save(payload, ckpt_path)

    tokenizer_path = Path(cfg["paths"]["runs_dir"]) / run_name / "tokenizer"
    tokenizer.save_pretrained(tokenizer_path)

    with _metadata_path(cfg, run_name).open("w", encoding="utf-8") as f:
        json.dump(train_meta, f, indent=2, sort_keys=True)


def _train_single_experiment(cfg: dict[str, Any], exp: dict[str, Any]) -> None:
    run_name = exp["name"]
    if exp.get("kind") != "dense":
        LOGGER.info("Skipping non-dense train step for %s", run_name)
        return

    if exp.get("reuse_from"):
        src_ckpt = _checkpoint_path(cfg, exp["reuse_from"])
        dst_ckpt = _checkpoint_path(cfg, run_name)
        if not src_ckpt.exists():
            raise FileNotFoundError(f"Cannot reuse checkpoint, source missing: {src_ckpt}")
        ensure_dir(dst_ckpt.parent)
        dst_ckpt.write_bytes(src_ckpt.read_bytes())
        ensure_dir(_metadata_path(cfg, run_name).parent)
        _metadata_path(cfg, run_name).write_text(
            json.dumps({"reused_from": exp["reuse_from"]}, indent=2),
            encoding="utf-8",
        )
        LOGGER.info("Reused checkpoint for %s from %s", run_name, exp["reuse_from"])
        return

    set_seed(cfg["seed"], deterministic=cfg["deterministic"])

    training_cfg = cfg["training"]
    device = _resolve_device(training_cfg.get("device", "auto"))
    max_length = int(training_cfg["max_length"])

    tokenizer = AutoTokenizer.from_pretrained(training_cfg["model_name"])
    model = BiEncoder(training_cfg["model_name"], shared_weights=True).to(device)

    dataset = TriplesDataset(
        processed_dir=cfg["paths"]["processed_dir"],
        use_hard_negatives=bool(exp.get("hard_negatives", True)),
        seed=int(cfg["seed"]),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(training_cfg["num_workers"]),
        collate_fn=collate_raw_text,
        drop_last=False,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    teacher: CrossEncoder | None = None
    if exp.get("distillation", False):
        teacher = CrossEncoder(training_cfg["teacher_model_name"], device=str(device))

    temperature = float(training_cfg["temperature"])
    margin = float(training_cfg["margin"])
    margin_weight = float(training_cfg["margin_weight"])
    distill_weight = float(training_cfg["distillation_weight"])
    grad_accum_steps = int(training_cfg["grad_accum_steps"])
    epochs = int(training_cfg["epochs"])
    max_steps = training_cfg.get("max_steps")

    global_step = 0
    history: list[dict[str, float]] = []

    model.train()
    for epoch in range(epochs):
        running = {"loss": 0.0, "contrastive": 0.0, "margin": 0.0, "distill": 0.0, "steps": 0.0}

        progress = tqdm(dataloader, desc=f"train:{run_name}:epoch{epoch+1}")
        optimizer.zero_grad(set_to_none=True)
        for batch in progress:
            queries = batch["queries"]
            positives = batch["positives"]
            negatives = batch["negatives"]

            q_inputs = _tokenize_batch(tokenizer, queries, max_length=max_length, device=device)
            p_inputs = _tokenize_batch(tokenizer, positives, max_length=max_length, device=device)
            n_inputs = _tokenize_batch(tokenizer, negatives, max_length=max_length, device=device)

            q_emb = model.encode_queries(**q_inputs)
            p_emb = model.encode_docs(**p_inputs)
            n_emb = model.encode_docs(**n_inputs)

            pos_scores = torch.sum(q_emb * p_emb, dim=-1)
            neg_scores = torch.sum(q_emb * n_emb, dim=-1)

            logits = (q_emb @ p_emb.transpose(0, 1)) / temperature
            labels = torch.arange(logits.size(0), device=device)
            contrastive_loss = F.cross_entropy(logits, labels)

            margin_loss = F.relu(margin - pos_scores + neg_scores).mean()
            loss = contrastive_loss + margin_weight * margin_loss

            distill_loss = torch.tensor(0.0, device=device)
            if teacher is not None:
                teacher_pairs_pos = list(zip(queries, positives))
                teacher_pairs_neg = list(zip(queries, negatives))
                teacher_pos = torch.tensor(
                    teacher.predict(teacher_pairs_pos, show_progress_bar=False),
                    device=device,
                    dtype=pos_scores.dtype,
                )
                teacher_neg = torch.tensor(
                    teacher.predict(teacher_pairs_neg, show_progress_bar=False),
                    device=device,
                    dtype=neg_scores.dtype,
                )
                teacher_gap = teacher_pos - teacher_neg
                student_gap = pos_scores - neg_scores
                distill_loss = F.mse_loss(student_gap, teacher_gap)
                loss = loss + distill_weight * distill_loss

            loss = loss / grad_accum_steps
            loss.backward()

            if (global_step + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running["loss"] += float(loss.item() * grad_accum_steps)
            running["contrastive"] += float(contrastive_loss.item())
            running["margin"] += float(margin_loss.item())
            running["distill"] += float(distill_loss.item())
            running["steps"] += 1.0

            global_step += 1
            if max_steps and global_step >= int(max_steps):
                break

            progress.set_postfix(
                {
                    "loss": f"{running['loss'] / max(running['steps'], 1.0):.4f}",
                    "distill": f"{running['distill'] / max(running['steps'], 1.0):.4f}",
                }
            )

        epoch_avg = {
            "epoch": float(epoch + 1),
            "loss": running["loss"] / max(running["steps"], 1.0),
            "contrastive": running["contrastive"] / max(running["steps"], 1.0),
            "margin": running["margin"] / max(running["steps"], 1.0),
            "distill": running["distill"] / max(running["steps"], 1.0),
        }
        if global_step % grad_accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        history.append(epoch_avg)
        LOGGER.info("Run=%s epoch=%d metrics=%s", run_name, epoch + 1, epoch_avg)

        if max_steps and global_step >= int(max_steps):
            break

    _save_checkpoint(
        cfg=cfg,
        run_name=run_name,
        model=model,
        tokenizer=tokenizer,
        train_meta={
            "run_name": run_name,
            "steps": global_step,
            "history": history,
            "distillation": bool(exp.get("distillation", False)),
            "hard_negatives": bool(exp.get("hard_negatives", True)),
        },
    )


def run_train_step(cfg: dict[str, Any]) -> None:
    experiments = cfg["experiments"]
    exp_map = get_experiment_map(cfg)

    for exp in experiments:
        if exp.get("reuse_from") and exp["reuse_from"] not in exp_map:
            raise ValueError(f"Experiment {exp['name']} references unknown reuse_from={exp['reuse_from']}")

    for exp in experiments:
        _train_single_experiment(cfg, exp)
