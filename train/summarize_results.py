#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_value(metrics: dict) -> float:
    if "spearman" in metrics:
        return float(metrics["spearman"])
    if "ndcg@10" in metrics:
        return float(metrics["ndcg@10"])
    if "final" in metrics and "spearman" in metrics["final"]:
        return float(metrics["final"]["spearman"])
    if "final" in metrics and "ndcg@10" in metrics["final"]:
        return float(metrics["final"]["ndcg@10"])
    return float("nan")


def main() -> None:
    rows = []
    metrics_paths = list((ROOT / "outputs/sts").glob("*/metrics.json"))
    metrics_paths.extend((ROOT / "outputs/retrieval").glob("*/metrics.json"))
    for metrics_path in sorted(metrics_paths):
        out_dir = metrics_path.parent
        args = load_json(out_dir / "run_args.json")
        metrics = load_json(metrics_path)
        summary = load_json(out_dir / "trainable_summary.json")
        rows.append(
            {
                "run": out_dir.name,
                "variant": args["variant"],
                "metric": metric_value(metrics),
                "task": "retrieval" if out_dir.parent.name == "retrieval" else "sts",
                "trainable": summary["trainable"],
                "pct": summary["pct"],
                "output_dir": str(out_dir),
            }
        )

    rows.sort(key=lambda x: (x["task"], x["variant"], x["run"]))
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Embedding AffLoRA Results",
        "",
        "| task | run | variant | metric | trainable | pct |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['task']}` | `{row['run']}` | `{row['variant']}` | {row['metric']:.6f} | "
            f"{row['trainable']} | {row['pct']:.6%} |"
        )
    lines.append("")
    (docs / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    from index_retrieval_models import main as index_retrieval_models

    index_retrieval_models()
    print(json.dumps({"event": "summary_written", "rows": len(rows), "path": str(docs / "summary.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
