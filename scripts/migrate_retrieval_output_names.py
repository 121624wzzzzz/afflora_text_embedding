#!/usr/bin/env python
"""Migrate legacy date-first retrieval output directories to readable names."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "train"))

from index_retrieval_models import load_json, readable_name  # noqa: E402

OUTPUTS = ROOT / "outputs" / "retrieval"
MAPPING_PATH = ROOT / "docs" / "retrieval_name_migration.json"
LEGACY_PATTERN = re.compile(r"^(\d{8})_(\d{6})_(.+)$")


def build_mapping() -> list[dict[str, str]]:
    mapping = []
    destinations: set[str] = set()
    for run_dir in sorted(OUTPUTS.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "best":
            continue
        match = LEGACY_PATTERN.match(run_dir.name)
        if not match:
            continue
        required = [run_dir / "run_config.json", run_dir / "run_args.json", run_dir / "metrics.json"]
        if not all(path.is_file() for path in required):
            raise RuntimeError(f"Refusing to migrate incomplete run: {run_dir}")
        config = load_json(run_dir / "run_config.json")
        args = load_json(run_dir / "run_args.json")
        timestamp = f"{match.group(1)}-{match.group(2)}"
        new_name = f"{readable_name(config, args)}__{timestamp}"
        if new_name in destinations or ((OUTPUTS / new_name).exists() and new_name != run_dir.name):
            raise RuntimeError(f"Destination collision: {new_name}")
        destinations.add(new_name)
        mapping.append({"old_name": run_dir.name, "new_name": new_name})
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Perform the migration; otherwise only validate and print the plan")
    args = parser.parse_args()
    mapping = build_mapping()
    if args.apply:
        if not mapping:
            print(json.dumps({"event": "retrieval_name_migration", "apply": True, "runs": 0, "status": "already_migrated", "mapping": str(MAPPING_PATH)}, ensure_ascii=False))
            return
        for item in mapping:
            (OUTPUTS / item["old_name"]).rename(OUTPUTS / item["new_name"])
        MAPPING_PATH.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "retrieval_name_migration", "apply": args.apply, "runs": len(mapping), "mapping": str(MAPPING_PATH)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
