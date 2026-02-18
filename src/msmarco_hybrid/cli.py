from __future__ import annotations

import argparse

from msmarco_hybrid.config import load_config
from msmarco_hybrid.data import run_data_step
from msmarco_hybrid.evaluation import run_eval_step, run_report_step
from msmarco_hybrid.training import run_train_step
from msmarco_hybrid.utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MS MARCO hybrid retrieval pipeline")
    parser.add_argument("--config", required=True, help="Path to YAML config")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("data", help="Download/prepare dataset")
    subparsers.add_parser("train", help="Train experiments")
    subparsers.add_parser("eval", help="Evaluate and write results/report")
    subparsers.add_parser("report", help="Regenerate report from results.json")
    subparsers.add_parser("all", help="Run data + train + eval + report")

    return parser


def main() -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.command == "data":
        run_data_step(cfg)
    elif args.command == "train":
        run_train_step(cfg)
    elif args.command == "eval":
        run_eval_step(cfg)
    elif args.command == "report":
        run_report_step(cfg)
    elif args.command == "all":
        run_data_step(cfg)
        run_train_step(cfg)
        run_eval_step(cfg)
        run_report_step(cfg)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
