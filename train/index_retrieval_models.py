#!/usr/bin/env python
"""Build a readable catalog and stable aliases for retrieval experiment outputs."""

from __future__ import annotations

import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).absolute().parents[1]
OUTPUTS = ROOT / "outputs" / "retrieval"
DOCS = ROOT / "docs"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def model_slug(path: str) -> str:
    name = Path(path).name.lower().replace("qwen3-embedding-", "qwen3-")
    return re.sub(r"[^a-z0-9.-]+", "-", name).strip("-")


def metric_value(metrics: dict[str, Any]) -> float:
    return float(metrics.get("final", metrics)["ndcg@10"])


def readable_name(config: dict[str, Any], args: dict[str, Any]) -> str:
    model = model_slug(config["model"]["path"])
    variant = args["variant"].replace("_", "-")
    seed = config["run"]["seed"]
    parts = [model, variant]
    if args["variant"] == "afflora":
        aff = config["afflora"]
        scale = float(aff["alpha"]) / int(aff["rank"])
        parts += [f"r{aff['rank']}", f"scale{scale:g}", f"bias{aff.get('bias_scale', 1):g}"]
    elif args["variant"] == "afflora_hidden_lora":
        aff, lora = config["afflora"], config["lora"]
        scale = float(aff["alpha"]) / int(aff["rank"])
        parts += [f"aff-r{aff['rank']}", f"scale{scale:g}", f"bias{aff.get('bias_scale', 1):g}", f"hidden-r{lora['rank']}"]
    elif args["variant"] == "emb_lora":
        parts += [f"r{config['embedding_lora']['rank']}"]
    elif args["variant"] == "hidden_lora":
        lora = config["lora"]
        layers = lora.get("layers_to_transform")
        if not layers:
            layers = sorted({int(x) for x in re.findall(r"layers\.(\d+)", lora.get("target_modules", ""))})
        if layers:
            parts += ["layers-" + "-".join(str(x) for x in layers)]
        parts += [f"r{lora['rank']}"]
    elif args["variant"] == "frozen_base":
        parts += [f"eval-bs{config['eval']['batch_size']}", f"corpus-bs{config['eval'].get('corpus_batch_size', config['eval']['batch_size'])}"]
    parts += [f"seed{seed}"]
    return "__".join(parts)


def collect() -> list[dict[str, Any]]:
    rows = []
    for metrics_path in sorted(OUTPUTS.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        config = load_json(run_dir / "run_config.json")
        args = load_json(run_dir / "run_args.json")
        summary = load_json(run_dir / "trainable_summary.json")
        rows.append(
            {
                "name": readable_name(config, args),
                "directory_name": run_dir.name,
                "model": model_slug(config["model"]["path"]),
                "variant": args["variant"],
                "seed": config["run"]["seed"],
                "ndcg@10": metric_value(load_json(metrics_path)),
                "trainable": summary["trainable"],
                "adapter": str(run_dir / "adapter") if (run_dir / "adapter").is_dir() else None,
            }
        )
    return sorted(rows, key=lambda x: (x["model"], x["variant"], -x["ndcg@10"], x["seed"]))


def write_best_aliases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_dir = OUTPUTS / "best"
    best_dir.mkdir(exist_ok=True)
    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not row["adapter"]:
            continue
        key = (row["model"], row["variant"])
        if key not in candidates or row["ndcg@10"] > candidates[key]["ndcg@10"]:
            candidates[key] = row
    selected = sorted(candidates.values(), key=lambda x: (x["model"], x["variant"]))
    expected = set()
    for row in selected:
        alias_name = f"{row['model']}__{row['variant'].replace('_', '-')}"
        expected.add(alias_name)
        alias = best_dir / alias_name
        target = Path("..") / row["directory_name"]
        if alias.is_symlink() and os.readlink(alias) == str(target):
            continue
        if alias.is_symlink() or alias.exists():
            alias.unlink()
        alias.symlink_to(target, target_is_directory=True)
    for alias in best_dir.iterdir():
        if alias.is_symlink() and alias.name not in expected:
            alias.unlink()
    return selected


def aggregate_seed_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group_name = re.sub(r"__seed\d+$", "", row["name"])
        groups.setdefault(group_name, []).append(row)
    aggregated = []
    for name, members in groups.items():
        seeds = sorted({int(x["seed"]) for x in members})
        values = [float(x["ndcg@10"]) for x in members]
        aggregated.append(
            {
                "name": name,
                "model": members[0]["model"],
                "variant": members[0]["variant"],
                "seeds": seeds,
                "runs": len(values),
                "mean_ndcg@10": statistics.mean(values),
                "std_ndcg@10": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min_ndcg@10": min(values),
                "max_ndcg@10": max(values),
            }
        )
    return sorted(aggregated, key=lambda x: (x["model"], x["variant"], -x["mean_ndcg@10"]))


def main() -> None:
    rows = collect()
    best = write_best_aliases(rows)
    groups = aggregate_seed_groups(rows)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "retrieval_models.json").write_text(
        json.dumps({"runs": rows, "seed_groups": groups, "best": best}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Retrieval Model Catalog",
        "",
        f"Indexed runs: {len(rows)}. Historical directories are preserved; `outputs/retrieval/best/` provides stable aliases.",
        "",
        "## Best saved adapter per model and variant",
        "",
        "| model | variant | NDCG@10 | seed | trainable | alias | directory |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in best:
        alias = f"outputs/retrieval/best/{row['model']}__{row['variant'].replace('_', '-')}"
        lines.append(
            f"| `{row['model']}` | `{row['variant']}` | {row['ndcg@10']:.6f} | {row['seed']} | "
            f"{row['trainable']} | `{alias}` | `{row['directory_name']}` |"
        )
    lines += [
        "",
        "## Multi-seed aggregates",
        "",
        "Prefer these means over a single best run when comparing methods.",
        "",
        "| configuration | runs | seeds | mean NDCG@10 | std | range |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for group in groups:
        if group["runs"] < 2:
            continue
        lines.append(
            f"| `{group['name']}` | {group['runs']} | `{','.join(map(str, group['seeds']))}` | "
            f"{group['mean_ndcg@10']:.6f} | {group['std_ndcg@10']:.6f} | "
            f"{group['min_ndcg@10']:.6f}–{group['max_ndcg@10']:.6f} |"
        )
    lines += [
        "",
        "## All runs",
        "",
        "| readable name | NDCG@10 | directory |",
        "| --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(f"| `{row['name']}` | {row['ndcg@10']:.6f} | `{row['directory_name']}` |")
    lines.append("")
    (DOCS / "retrieval_models.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"event": "retrieval_index_written", "runs": len(rows), "best_aliases": len(best)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
