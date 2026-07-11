#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from embedding_afflora import (  # noqa: E402
    EmbeddingAffineConfig,
    apply_embedding_affine,
    save_embedding_affine,
    trainable_summary,
)
from common import (  # noqa: E402
    load_config,
    set_seed,
    get_device,
    last_token_pool,
    get_detailed_instruct,
    encode_texts,
    print_event,
    experiment_name,
)


class PairDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], query_instruction: str | None = None) -> None:
        self.rows = rows
        self.query_instruction = query_instruction

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        left = str(row["sentence1"])
        right = str(row["sentence2"])
        if self.query_instruction:
            left = get_detailed_instruct(self.query_instruction, left)
        return {"left": left, "right": right, "score": float(row["score"])}


def collate_pairs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "left": [x["left"] for x in batch],
        "right": [x["right"] for x in batch],
        "score": torch.tensor([x["score"] for x in batch], dtype=torch.float32),
    }


def _extract_sts_rows(split: Any) -> list[dict[str, Any]]:
    cols = set(split.column_names)
    sentence_cols = None
    for cand in [("sentence1", "sentence2"), ("sent1", "sent2"), ("text1", "text2")]:
        if cand[0] in cols and cand[1] in cols:
            sentence_cols = cand
            break
    if sentence_cols is None:
        raise ValueError(f"Cannot infer sentence columns from {split.column_names}")

    score_col = None
    for cand in ["score", "label", "similarity_score"]:
        if cand in cols:
            score_col = cand
            break
    if score_col is None:
        raise ValueError(f"Cannot infer score column from {split.column_names}")

    rows = []
    for row in split:
        score = float(row[score_col])
        if score > 1.0:
            score = score / 5.0
        rows.append(
            {
                "sentence1": row[sentence_cols[0]],
                "sentence2": row[sentence_cols[1]],
                "score": score,
            }
        )
    return rows


def load_sts_data(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_cfg = cfg["data"]
    os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "data" / "hf_datasets_cache"))
    names = data_cfg.get("dataset_fallbacks") or [data_cfg["dataset_name"]]
    last_error: Exception | None = None
    for name in names:
        try:
            ds = load_dataset(name, data_cfg.get("dataset_config"))
            train_split = data_cfg.get("train_split", "train")
            eval_split = data_cfg.get("eval_split", "validation")
            if eval_split not in ds and "test" in ds:
                eval_split = "test"
            train_rows = _extract_sts_rows(ds[train_split])
            eval_rows = _extract_sts_rows(ds[eval_split])
            return train_rows, eval_rows
        except Exception as exc:  # try the next standard STS source
            last_error = exc
    raise RuntimeError(f"Failed to load all configured datasets: {names}") from last_error


def make_train_rows(rows: list[dict[str, Any]], threshold: float, max_samples: int | None) -> list[dict[str, Any]]:
    positives = [row for row in rows if float(row["score"]) >= threshold]
    if max_samples is not None:
        positives = positives[:max_samples]
    if not positives:
        raise ValueError("No positive STS pairs available for contrastive training.")
    return positives


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    eval_cfg = cfg["eval"]
    if eval_cfg.get("max_eval_samples") is not None:
        rows = rows[: int(eval_cfg["max_eval_samples"])]
    scores: list[float] = []
    labels: list[float] = []
    loader = DataLoader(
        PairDataset(rows, query_instruction=eval_cfg.get("query_instruction")),
        batch_size=int(eval_cfg["batch_size"]),
        shuffle=False,
        collate_fn=collate_pairs,
    )
    for batch in loader:
        left = encode_texts(model, tokenizer, batch["left"], int(cfg["model"]["max_length"]), device)
        right = encode_texts(model, tokenizer, batch["right"], int(cfg["model"]["max_length"]), device)
        scores.extend((left * right).sum(dim=1).detach().cpu().tolist())
        labels.extend(batch["score"].cpu().tolist())
    rho = spearmanr(labels, scores).correlation
    return {
        "spearman": float(0.0 if rho is None or math.isnan(rho) else rho),
        "n": float(len(labels)),
    }


def build_model(cfg: dict[str, Any], variant: str, device: torch.device) -> torch.nn.Module:
    model_cfg = cfg["model"]
    dtype_name = model_cfg.get("torch_dtype", "bfloat16")
    dtype = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[dtype_name]
    model = AutoModel.from_pretrained(
        model_cfg["path"],
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        dtype=dtype,
    )

    peft_cfg = None
    if variant in {"hidden_lora", "afflora_hidden_lora"}:
        lora_cfg = cfg["lora"]
        peft_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=int(lora_cfg["rank"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=[x.strip() for x in lora_cfg["target_modules"].split(",") if x.strip()],
            bias="none",
        )
    if variant in {"afflora", "afflora_hidden_lora"}:
        aff_cfg = cfg["afflora"]
        emb_cfg = EmbeddingAffineConfig(
            hidden_size=int(model.config.hidden_size),
            rank=int(aff_cfg["rank"]),
            alpha=float(aff_cfg["alpha"]),
            dropout=float(aff_cfg.get("dropout", 0.0)),
            bias_scale=float(aff_cfg.get("bias_scale", 1.0)),
            use_bias=bool(aff_cfg.get("use_bias", True)),
            placement=str(aff_cfg.get("placement", "input")),
        )
        model = apply_embedding_affine(model, emb_cfg)
    if peft_cfg is not None:
        model = get_peft_model(model, peft_cfg)
        if variant == "afflora_hidden_lora":
            for name, param in model.named_parameters():
                if ".affine." in name:
                    param.requires_grad_(True)
    elif variant != "afflora":
        for param in model.parameters():
            param.requires_grad_(False)

    return model.to(device)


def train(
    model: torch.nn.Module,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    train_cfg = cfg["train"]
    loader = DataLoader(
        PairDataset(train_rows, query_instruction=train_cfg.get("query_instruction")),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        collate_fn=collate_pairs,
        drop_last=True,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    total_steps = min(int(train_cfg["max_steps"]), len(loader) * int(train_cfg["epochs"]))
    accumulation = int(train_cfg.get("gradient_accumulation_steps", 1))
    total_updates = math.ceil(total_steps / accumulation)
    warmup_updates = int(total_updates * float(train_cfg.get("warmup_ratio", 0.03)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_updates, total_updates)
    scaler_enabled = bool(device.type == "cuda" and train_cfg.get("fp16", False))
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    best: dict[str, Any] = {"spearman": -1.0}
    global_step = 0
    update_step = 0
    temperature = float(train_cfg.get("temperature", 0.05))
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(train_cfg["epochs"])):
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                left = encode_texts(model, tokenizer, batch["left"], int(cfg["model"]["max_length"]), device)
                right = encode_texts(model, tokenizer, batch["right"], int(cfg["model"]["max_length"]), device)
                logits = left @ right.T / temperature
                labels = torch.arange(logits.shape[0], device=device)
                loss = F.cross_entropy(logits, labels) / accumulation

            scaler.scale(loss).backward()
            should_update = (global_step + 1) % accumulation == 0 or global_step + 1 >= total_steps
            if should_update:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1

            global_step += 1
            if global_step % int(train_cfg["logging_steps"]) == 0:
                print(json.dumps({"micro_step": global_step, "update_step": update_step, "loss": float(loss.item() * accumulation)}, ensure_ascii=False), flush=True)
            if global_step >= total_steps:
                break
        metrics = evaluate(model, tokenizer, eval_rows, cfg, device)
        print(json.dumps({"epoch": epoch + 1, "eval": metrics}, ensure_ascii=False), flush=True)
        if metrics["spearman"] > best["spearman"]:
            best = {"epoch": epoch + 1, "micro_step": global_step, "update_step": update_step, **metrics}
        if global_step >= total_steps:
            break
        model.train()

    return best


def save_outputs(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
    metrics: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "trainable_summary.json").write_text(
        json.dumps(trainable_summary(model), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.variant in {"hidden_lora", "afflora_hidden_lora"}:
        model.save_pretrained(output_dir / "adapter")
    if args.variant in {"afflora", "afflora_hidden_lora"}:
        aff_cfg = cfg["afflora"]
        save_embedding_affine(
            model,
            output_dir / "adapter",
            EmbeddingAffineConfig(
                hidden_size=int(model.config.hidden_size),
                rank=int(aff_cfg["rank"]),
                alpha=float(aff_cfg["alpha"]),
                dropout=float(aff_cfg.get("dropout", 0.0)),
                bias_scale=float(aff_cfg.get("bias_scale", 1.0)),
                use_bias=bool(aff_cfg.get("use_bias", True)),
                placement=str(aff_cfg.get("placement", "input")),
            ),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AffLoRA STS training")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--variant", required=True, choices=["frozen_base", "hidden_lora", "afflora", "afflora_hidden_lora"])
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--afflora-rank", type=int, default=None)
    parser.add_argument("--afflora-alpha", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["run"]["seed"]))
    if args.max_train_samples is not None:
        cfg["train"]["max_train_samples"] = args.max_train_samples
    if args.max_eval_samples is not None:
        cfg["eval"]["max_eval_samples"] = args.max_eval_samples
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.afflora_rank is not None:
        cfg["afflora"]["rank"] = args.afflora_rank
    if args.afflora_alpha is not None:
        cfg["afflora"]["alpha"] = args.afflora_alpha
    if args.lora_rank is not None:
        cfg["lora"]["rank"] = args.lora_rank
    if args.lora_alpha is not None:
        cfg["lora"]["alpha"] = args.lora_alpha

    run_id = time.strftime("%Y%m%d-%H%M%S")
    details = [f"seed{cfg['run']['seed']}"]
    if args.variant in {"afflora", "afflora_hidden_lora"}:
        rank = int(cfg["afflora"]["rank"])
        scale = float(cfg["afflora"]["alpha"]) / rank
        details = [f"aff-r{rank}", f"scale{scale:g}", *details]
    if args.variant in {"hidden_lora", "afflora_hidden_lora"}:
        details = [f"hidden-r{cfg['lora']['rank']}", *details]
    default_name = experiment_name(cfg["model"]["path"], args.variant, run_id, details)
    output_dir = Path(args.output_dir or ROOT / "outputs/sts" / default_name)

    print(json.dumps({"event": "start", "variant": args.variant, "output_dir": str(output_dir)}, ensure_ascii=False), flush=True)
    if args.dry_run:
        print(json.dumps({"event": "dry_run_ok", "config": cfg}, ensure_ascii=False), flush=True)
        return

    train_raw, eval_rows = load_sts_data(cfg)
    train_rows = make_train_rows(
        train_raw,
        threshold=float(cfg["data"].get("positive_threshold", 0.8)),
        max_samples=cfg["train"].get("max_train_samples"),
    )
    if cfg["eval"].get("max_eval_samples") is not None:
        eval_rows = eval_rows[: int(cfg["eval"]["max_eval_samples"])]

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], padding_side="left", trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)))
    model = build_model(cfg, args.variant, device)
    print(json.dumps({"event": "model_ready", "device": str(device), "trainable": trainable_summary(model)}, ensure_ascii=False), flush=True)

    if args.variant == "frozen_base":
        metrics = evaluate(model, tokenizer, eval_rows, cfg, device)
    else:
        best = train(model, tokenizer, train_rows, eval_rows, cfg, output_dir, device)
        final_eval = evaluate(model, tokenizer, eval_rows, cfg, device)
        metrics = {"best": best, "final": final_eval}
    save_outputs(model, cfg, args, output_dir, metrics)
    print(json.dumps({"event": "done", "variant": args.variant, "metrics": metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
