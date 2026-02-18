# Hybrid BM25 + Dense Retrieval for MS MARCO Passage Ranking

A PyTorch pipeline for training and evaluating hybrid sparse-dense retrievers on the [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/) benchmark. The system combines BM25 lexical retrieval with a bi-encoder dense retriever (optionally distilled from a cross-encoder teacher), and fuses their scores to improve ranking quality.

## Overview

This project investigates whether cross-encoder distillation and learned sparse-dense score fusion improve passage ranking over BM25-only and dense-only baselines, under explicit latency and memory constraints.

### Components

- **Bi-encoder model** (`src/msmarco_hybrid/model.py`): Shared-weight transformer encoder with mean pooling and L2 normalization.
- **Training** (`src/msmarco_hybrid/training.py`):
  - In-batch contrastive loss (temperature-scaled cross-entropy over query-positive similarity matrix).
  - Margin ranking loss on positive vs. negative scores.
  - Optional distillation: MSE between cross-encoder teacher and student score gaps.
  - Configurable hard-negative vs. random-negative training.
- **Retrieval and evaluation** (`src/msmarco_hybrid/evaluation.py`):
  - Sparse: BM25 via `rank-bm25`.
  - Dense: Dot-product against pre-encoded corpus embeddings.
  - Hybrid: Per-query min-max normalization with weighted fusion (`alpha * BM25 + beta * dense`), grid-tuned on dev MRR@10.
  - Metrics: MRR@10, nDCG@10, Recall@100, Success@1, MAP@1000.
  - Significance: Paired bootstrap p-value on per-query MRR@10.

### Baselines and ablations

| Experiment | Description |
|---|---|
| `bm25_only` | BM25 lexical retrieval baseline |
| `biencoder_plain` | Dense bi-encoder without distillation |
| `hybrid_distilled` | Distilled bi-encoder with BM25+dense fusion |
| `ablation_no_distillation` | Hybrid fusion without cross-encoder distillation |
| `ablation_no_hard_negatives` | Hybrid fusion with random negatives only |
| `ablation_dense_only_fusion` | Distilled model, dense scores only (no BM25 fusion) |

## Dataset

This pipeline uses the official [MS MARCO Passage Ranking v1](https://microsoft.github.io/msmarco/) dataset:

- **Collection**: ~8.8 million passages
- **Queries**: ~500K train, ~6,980 dev
- **Training triples**: `triples.train.small` (official subset)
- **Relevance judgments**: Binary qrels for train and dev splits

The download URLs are specified in `configs/data_manifest_full.yaml`. All files are hosted by Microsoft and downloaded automatically by the data pipeline.

## Quick start

### Requirements

- Python 3.10+
- CUDA-capable GPU with >= 16 GB VRAM (tested on RTX 4090)

### Installation

```bash
pip install -r requirements.txt
```

### Running the full pipeline

```bash
# Download data, train models, evaluate, and generate report
make all CONFIG=configs/full.yaml
```

Or run individual steps:

```bash
make data   CONFIG=configs/full.yaml
make train  CONFIG=configs/full.yaml
make eval   CONFIG=configs/full.yaml
make report CONFIG=configs/full.yaml
```

### Smoke test (sanity check only)

The smoke config runs on a tiny synthetic 12-passage corpus to verify that the code executes end-to-end. Metrics from smoke mode are meaningless and should not be reported.

```bash
make all CONFIG=configs/smoke.yaml
```

### Outputs

- `artifacts/results.json` -- machine-readable evaluation results
- `artifacts/report.md` -- formatted report with metric tables and significance tests
- `artifacts/models/*.pt` -- trained model checkpoints
- `artifacts/runs/*/train_metrics.json` -- per-experiment training metadata

## Configuration

All experiment parameters are controlled via YAML config files in `configs/`:

| Config | Purpose |
|---|---|
| `configs/full.yaml` | Full MS MARCO run (production) |
| `configs/smoke.yaml` | Quick sanity check with synthetic data |

Key configuration sections:

- `dataset.mode`: `full` (real MS MARCO) or `smoke` (synthetic 12-passage corpus)
- `training`: Model backbone, learning rate, batch size, distillation settings
- `evaluation`: Top-k retrieval depth, fusion weight grid, bootstrap samples
- `experiments`: List of experiment definitions with ablation controls

## Project structure

```
configs/
  full.yaml                  # Full MS MARCO experiment config
  smoke.yaml                 # Smoke test config
  data_manifest_full.yaml    # Download URLs and checksums
src/msmarco_hybrid/
  cli.py                     # Command-line interface
  config.py                  # Configuration loading and defaults
  data.py                    # Dataset download, extraction, preprocessing
  datasets.py                # PyTorch Dataset for training triples
  evaluation.py              # BM25/dense/hybrid retrieval and metric computation
  metrics.py                 # MRR, nDCG, Recall, MAP, Success metric implementations
  model.py                   # Bi-encoder architecture
  report.py                  # Markdown report generation
  significance.py            # Paired bootstrap significance test
  training.py                # Training loop with contrastive + margin + distillation loss
  utils.py                   # Logging, I/O, seeding, checksum utilities
```

## License

This project uses the MS MARCO dataset, which is subject to the [Microsoft Research License](https://microsoft.github.io/msmarco/). Check redistribution and commercial use terms before release.
