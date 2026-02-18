from __future__ import annotations

from pathlib import Path
from typing import Any

from msmarco_hybrid.utils import pretty_bytes


def render_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Distilled Hybrid Sparse-Dense Retrieval on MS MARCO")
    lines.append("")
    lines.append(f"Generated at: `{results['generated_at_utc']}`")
    lines.append("")
    lines.append("## Run Summary")
    lines.append("")
    lines.append(
        "| Run | Group | MRR@10 | nDCG@10 | Recall@100 | Success@1 | MAP@1000 | p95 Latency (ms) | Index RAM |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run in results["runs"]:
        metrics = run["metrics"]
        lines.append(
            "| {name} | {group} | {mrr:.4f} | {ndcg:.4f} | {recall:.4f} | {s1:.4f} | {mapk:.4f} | {lat:.2f} | {ram} |".format(
                name=run["name"],
                group=run["group"],
                mrr=metrics["MRR@10"],
                ndcg=metrics["nDCG@10"],
                recall=metrics["Recall@100"],
                s1=metrics["Success@1"],
                mapk=metrics["MAP@1000"],
                lat=run["latency_ms_p95"],
                ram=pretty_bytes(int(run["index_ram_bytes"])),
            )
        )

    lines.append("")
    lines.append("## Significance (Paired Bootstrap on MRR@10)")
    lines.append("")
    if results["significance"]:
        lines.append("| Candidate | Reference | Delta | p-value | Significant (p<0.05) |")
        lines.append("|---|---|---:|---:|---:|")
        for entry in results["significance"]:
            lines.append(
                "| {run} | {vs} | {delta:.4f} | {p:.4f} | {sig} |".format(
                    run=entry["run"],
                    vs=entry["vs"],
                    delta=entry["delta"],
                    p=entry["p_value"],
                    sig="yes" if entry["p_value"] < 0.05 else "no",
                )
            )
    else:
        lines.append("No significance comparisons generated.")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Baselines included exactly as planned: BM25-only and plain bi-encoder.")
    lines.append(
        "- Ablations included exactly as planned: no distillation, no hard negatives, and dense-only scoring versus hybrid fusion."
    )
    lines.append("- Fusion weights (`alpha`, `beta`) were tuned on dev MRR@10 for runs with `fusion=hybrid`.")

    return "\n".join(lines) + "\n"


def write_report(path: str | Path, results: dict[str, Any]) -> None:
    report = render_report(results)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report, encoding="utf-8")
