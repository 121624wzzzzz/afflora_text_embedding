#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embedding_afflora import (  # noqa: E402
    EmbeddingAffineConfig,
    apply_embedding_affine,
    save_embedding_affine,
    trainable_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "retrieval_afflora.yaml"))
    parser.add_argument(
        "--variant",
        choices=["frozen_base", "hidden_lora", "emb_lora", "afflora", "afflora_hidden_lora", "full_finetune"],
        required=True,
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-queries", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--afflora-rank", type=int, default=None)
    parser.add_argument("--afflora-alpha", type=float, default=None)
    parser.add_argument("--afflora-bias-scale", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-target-modules", default=None)
    parser.add_argument("--lora-layers-to-transform", default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--torch-dtype", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device), lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery:{query}"


def make_doc(row: dict[str, Any]) -> str:
    title = str(row.get("title") or "").strip()
    text = str(row.get("text") or "").strip()
    return f"{title}\n{text}".strip() if title else text


class RetrievalPairDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        query_instruction: str | None,
    ) -> None:
        self.rows = rows
        self.query_instruction = query_instruction

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, str]:
        row = self.rows[idx]
        query = row["query"]
        if self.query_instruction:
            query = get_detailed_instruct(self.query_instruction, query)
        return {"query": query, "doc": row["doc"]}


def collate_pairs(batch: list[dict[str, str]]) -> dict[str, list[str]]:
    return {
        "query": [x["query"] for x in batch],
        "doc": [x["doc"] for x in batch],
    }


def load_retrieval_data(cfg: dict[str, Any]) -> dict[str, Any]:
    data_cfg = cfg["data"]
    os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "data" / "hf_datasets_cache"))

    corpus = load_dataset(data_cfg["dataset_name"], "corpus")["corpus"]
    queries = load_dataset(data_cfg["dataset_name"], "queries")["queries"]
    qrels = load_dataset(data_cfg["qrels_name"])

    corpus_by_id = {str(row["_id"]): make_doc(row) for row in corpus}
    query_by_id = {str(row["_id"]): str(row["text"]) for row in queries}

    def qrel_rows(split: str) -> list[dict[str, str]]:
        rows = []
        for row in qrels[split]:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            if int(row.get("score", 0)) <= 0:
                continue
            if qid in query_by_id and did in corpus_by_id:
                rows.append({"query_id": qid, "doc_id": did, "query": query_by_id[qid], "doc": corpus_by_id[did]})
        return rows

    eval_qrels: dict[str, set[str]] = {}
    for row in qrels[data_cfg.get("eval_split", "test")]:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        if int(row.get("score", 0)) > 0 and qid in query_by_id and did in corpus_by_id:
            eval_qrels.setdefault(qid, set()).add(did)

    eval_queries = [{"query_id": qid, "query": query_by_id[qid], "positive_ids": sorted(doc_ids)} for qid, doc_ids in eval_qrels.items()]
    return {
        "train_rows": qrel_rows(data_cfg.get("train_split", "train")),
        "eval_queries": eval_queries,
        "corpus_ids": list(corpus_by_id.keys()),
        "corpus_texts": [corpus_by_id[doc_id] for doc_id in corpus_by_id],
    }


def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    outputs = model(**batch)
    embeddings = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
    return F.normalize(embeddings, p=2, dim=1)


@torch.no_grad()
def encode_corpus(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    cfg: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    embs = []
    batch_size = int(cfg["eval"].get("corpus_batch_size", cfg["eval"]["batch_size"]))
    for i in range(0, len(texts), batch_size):
        embs.append(encode_texts(model, tokenizer, texts[i : i + batch_size], int(cfg["model"]["doc_max_length"]), device).cpu())
    return torch.cat(embs, dim=0)


def _dcg(rels: list[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))


@torch.no_grad()
def evaluate_retrieval(
    model: torch.nn.Module,
    tokenizer: Any,
    data: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    eval_queries = data["eval_queries"]
    if cfg["eval"].get("max_eval_queries") is not None:
        eval_queries = eval_queries[: int(cfg["eval"]["max_eval_queries"])]

    corpus_emb = encode_corpus(model, tokenizer, data["corpus_texts"], cfg, device)
    doc_ids = data["corpus_ids"]
    doc_index = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    k = int(cfg["eval"].get("k", 10))
    ndcgs = []
    recalls = []
    mrrs = []
    query_instruction = cfg["eval"].get("query_instruction")
    batch_size = int(cfg["eval"]["batch_size"])

    for i in range(0, len(eval_queries), batch_size):
        batch = eval_queries[i : i + batch_size]
        texts = [get_detailed_instruct(query_instruction, x["query"]) if query_instruction else x["query"] for x in batch]
        q_emb = encode_texts(model, tokenizer, texts, int(cfg["model"]["query_max_length"]), device).cpu()
        scores = q_emb @ corpus_emb.T
        top = torch.topk(scores, k=min(k, scores.shape[1]), dim=1).indices.tolist()
        for query, top_indices in zip(batch, top):
            positives = set(query["positive_ids"])
            rels = [1 if doc_ids[idx] in positives else 0 for idx in top_indices]
            ideal_hits = min(len(positives), k)
            ideal = [1] * ideal_hits + [0] * (k - ideal_hits)
            ndcgs.append(_dcg(rels) / _dcg(ideal) if ideal_hits else 0.0)
            recalls.append(sum(rels) / len(positives) if positives else 0.0)
            rr = 0.0
            for rank, rel in enumerate(rels, start=1):
                if rel:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

    return {
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"recall@{k}": float(np.mean(recalls)),
        f"mrr@{k}": float(np.mean(mrrs)),
        "queries": float(len(eval_queries)),
        "corpus": float(len(doc_ids)),
    }


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or value == "":
        return None
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def build_lora_config(cfg: dict[str, Any], task_variant: str) -> LoraConfig:
    lora_cfg = cfg["embedding_lora"] if task_variant == "emb_lora" else cfg["lora"]
    kwargs: dict[str, Any] = {
        "task_type": TaskType.FEATURE_EXTRACTION,
        "r": int(lora_cfg["rank"]),
        "lora_alpha": int(lora_cfg["alpha"]),
        "lora_dropout": float(lora_cfg.get("dropout", 0.05)),
        "target_modules": [x.strip() for x in lora_cfg["target_modules"].split(",") if x.strip()],
        "bias": "none",
    }
    layers = _parse_int_list(lora_cfg.get("layers_to_transform"))
    if layers is not None:
        kwargs["layers_to_transform"] = layers
        kwargs["layers_pattern"] = lora_cfg.get("layers_pattern", "layers")
    return LoraConfig(**kwargs)


def _affine_config_from_cfg(model: torch.nn.Module, cfg: dict[str, Any]) -> EmbeddingAffineConfig:
    aff_cfg = cfg["afflora"]
    return EmbeddingAffineConfig(
        hidden_size=int(model.config.hidden_size),
        rank=int(aff_cfg["rank"]),
        alpha=float(aff_cfg["alpha"]),
        dropout=float(aff_cfg.get("dropout", 0.0)),
        bias_scale=float(aff_cfg.get("bias_scale", 1.0)),
        use_bias=bool(aff_cfg.get("use_bias", True)),
        placement=str(aff_cfg.get("placement", "input")),
    )


def enable_affine_trainable(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        if ".affine." in name:
            param.requires_grad_(True)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.random.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    torch.random.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def build_model(cfg: dict[str, Any], variant: str, device: torch.device) -> torch.nn.Module:
    dtype = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}[cfg["model"].get("torch_dtype", "bfloat16")]
    model = AutoModel.from_pretrained(cfg["model"]["path"], trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)), torch_dtype=dtype)
    if variant in {"hidden_lora", "emb_lora"}:
        model = get_peft_model(model, build_lora_config(cfg, variant))
    elif variant == "afflora":
        model = apply_embedding_affine(model, _affine_config_from_cfg(model, cfg))
    elif variant == "afflora_hidden_lora":
        rng_state = get_rng_state()
        model = apply_embedding_affine(model, _affine_config_from_cfg(model, cfg))
        # Keep the hidden LoRA initialization comparable to the pure hidden_lora run.
        set_rng_state(rng_state)
        model = get_peft_model(model, build_lora_config(cfg, "hidden_lora"))
        enable_affine_trainable(model)
    elif variant == "full_finetune":
        for param in model.parameters():
            param.requires_grad_(True)
    else:
        for param in model.parameters():
            param.requires_grad_(False)
    return model.to(device)


def train(
    model: torch.nn.Module,
    tokenizer: Any,
    data: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    train_cfg = cfg["train"]
    rows = data["train_rows"]
    if train_cfg.get("max_train_samples") is not None:
        rows = rows[: int(train_cfg["max_train_samples"])]
    loader = DataLoader(
        RetrievalPairDataset(rows, query_instruction=train_cfg.get("query_instruction")),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        collate_fn=collate_pairs,
        drop_last=True,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    total_steps = min(int(train_cfg["max_steps"]), len(loader) * int(train_cfg["epochs"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * float(train_cfg.get("warmup_ratio", 0.03))), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    accumulation = int(train_cfg.get("gradient_accumulation_steps", 1))
    temperature = float(train_cfg.get("temperature", 0.05))
    global_step = 0
    key = f"ndcg@{int(cfg['eval'].get('k', 10))}"
    best: dict[str, Any] = {key: -1.0}
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(train_cfg["epochs"])):
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                queries = encode_texts(model, tokenizer, batch["query"], int(cfg["model"]["query_max_length"]), device)
                docs = encode_texts(model, tokenizer, batch["doc"], int(cfg["model"]["doc_max_length"]), device)
                logits = queries @ docs.T / temperature
                labels = torch.arange(logits.shape[0], device=device)
                loss = F.cross_entropy(logits, labels) / accumulation
            scaler.scale(loss).backward()
            if (global_step + 1) % accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if global_step % int(train_cfg["logging_steps"]) == 0:
                print(json.dumps({"step": global_step, "loss": float(loss.item() * accumulation)}, ensure_ascii=False), flush=True)
            if global_step >= total_steps:
                break
        metrics = evaluate_retrieval(model, tokenizer, data, cfg, device)
        print(json.dumps({"epoch": epoch + 1, "eval": metrics}, ensure_ascii=False), flush=True)
        if metrics[key] > best.get(key, -1.0):
            best = {"epoch": epoch + 1, "step": global_step, **metrics}
        if global_step >= total_steps:
            break
    return best


def save_outputs(model: torch.nn.Module, cfg: dict[str, Any], args: argparse.Namespace, output_dir: Path, metrics: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "trainable_summary.json").write_text(json.dumps(trainable_summary(model), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.variant in {"hidden_lora", "emb_lora", "afflora_hidden_lora"}:
        model.save_pretrained(output_dir / "adapter")
    if args.variant in {"afflora", "afflora_hidden_lora"}:
        aff_cfg = cfg["afflora"]
        save_embedding_affine(model, output_dir / "adapter", EmbeddingAffineConfig(hidden_size=int(model.config.hidden_size), rank=int(aff_cfg["rank"]), alpha=float(aff_cfg["alpha"]), dropout=float(aff_cfg.get("dropout", 0.0)), bias_scale=float(aff_cfg.get("bias_scale", 1.0)), use_bias=bool(aff_cfg.get("use_bias", True)), placement=str(aff_cfg.get("placement", "input"))))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["run"]["seed"] = args.seed
    set_seed(int(cfg["run"]["seed"]))
    if args.max_train_samples is not None:
        cfg["train"]["max_train_samples"] = args.max_train_samples
    if args.max_eval_queries is not None:
        cfg["eval"]["max_eval_queries"] = args.max_eval_queries
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.afflora_rank is not None:
        cfg["afflora"]["rank"] = args.afflora_rank
    if args.afflora_alpha is not None:
        cfg["afflora"]["alpha"] = args.afflora_alpha
    if args.afflora_bias_scale is not None:
        cfg["afflora"]["bias_scale"] = args.afflora_bias_scale
    if args.lora_rank is not None:
        cfg["lora"]["rank"] = args.lora_rank
        cfg["embedding_lora"]["rank"] = args.lora_rank
    if args.lora_alpha is not None:
        cfg["lora"]["alpha"] = args.lora_alpha
        cfg["embedding_lora"]["alpha"] = args.lora_alpha
    if args.lora_target_modules is not None:
        cfg["lora"]["target_modules"] = args.lora_target_modules
        cfg["embedding_lora"]["target_modules"] = args.lora_target_modules
    if args.lora_layers_to_transform is not None:
        cfg["lora"]["layers_to_transform"] = args.lora_layers_to_transform
    if args.learning_rate is not None:
        cfg["train"]["learning_rate"] = args.learning_rate
    if args.torch_dtype is not None:
        cfg["model"]["torch_dtype"] = args.torch_dtype

    run_id = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or ROOT / "outputs_retrieval" / f"{run_id}_{args.variant}")
    print(json.dumps({"event": "start", "variant": args.variant, "output_dir": str(output_dir)}, ensure_ascii=False), flush=True)
    if args.dry_run:
        print(json.dumps({"event": "dry_run_ok", "config": cfg}, ensure_ascii=False), flush=True)
        return

    data = load_retrieval_data(cfg)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], padding_side="left", trust_remote_code=bool(cfg["model"].get("trust_remote_code", False)))
    model = build_model(cfg, args.variant, device)
    print(json.dumps({"event": "model_ready", "device": str(device), "trainable": trainable_summary(model)}, ensure_ascii=False), flush=True)
    if args.variant == "frozen_base":
        metrics = evaluate_retrieval(model, tokenizer, data, cfg, device)
    else:
        best = train(model, tokenizer, data, cfg, device)
        metrics = {"best": best, "final": evaluate_retrieval(model, tokenizer, data, cfg, device)}
    save_outputs(model, cfg, args, output_dir, metrics)
    print(json.dumps({"event": "done", "variant": args.variant, "metrics": metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
