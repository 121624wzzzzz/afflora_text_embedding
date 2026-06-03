#!/usr/bin/env python
"""Cross-task evaluation: frozen_base vs AffLoRA — no MTEB dependency.

Direct evaluation with datasets + sklearn for:
  - STS: cosine similarity + Spearman
  - Classification: logistic regression on frozen embeddings
  - Retrieval: NDCG@10 (both training domain SciFact and cross-domain NFCorpus)

Usage:
    python train/eval_cross_task.py --model 0.6B
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "train"))

from embedding_afflora import (  # noqa: E402
    EmbeddingAffineConfig,
    load_embedding_affine,
)
from common import last_token_pool  # noqa: E402


# ── Model wrapper ──────────────────────────────────────────────

class EvalModel:
    def __init__(self, model, tokenizer, device, max_length=512):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

    def encode(self, texts, batch_size=8):
        self.model.eval()
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self.model(**encoded)
                emb = last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
                emb = F.normalize(emb, p=2, dim=1)
                all_embs.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(all_embs, axis=0)


def load_model_cfg(model_dir, adapter_dir, device, variant="afflora"):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left", trust_remote_code=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32)
    if adapter_dir:
        adapter_path = Path(adapter_dir)
        if variant == "afflora":
            cfg = json.loads((adapter_path / "embedding_affine_config.json").read_text())
            emb_cfg = EmbeddingAffineConfig(
                hidden_size=cfg["hidden_size"], rank=cfg["rank"], alpha=cfg["alpha"],
                dropout=cfg.get("dropout", 0.0), bias_scale=cfg.get("bias_scale", 1.0),
                use_bias=cfg.get("use_bias", True), placement=cfg.get("placement", "input"),
            )
            model = load_embedding_affine(model, adapter_path, emb_cfg)
        elif variant == "hidden_lora":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
    return model, tokenizer


# ── STS evaluation ─────────────────────────────────────────────

def eval_sts(model, tokenizer, dataset_path, device):
    from datasets import load_dataset
    from scipy.stats import spearmanr
    ds = load_dataset(dataset_path, split="test")
    s1 = [str(x["sentence1"]) for x in ds]
    s2 = [str(x["sentence2"]) for x in ds]
    labels = [float(x["score"]) for x in ds]
    m = EvalModel(model, tokenizer, device)
    e1 = m.encode(s1, batch_size=8)
    e2 = m.encode(s2, batch_size=8)
    scores = (e1 * e2).sum(axis=1)
    rho, _ = spearmanr(labels, scores)
    return {"spearman": float(rho if not np.isnan(rho) else 0.0), "n": len(labels)}


# ── Classification evaluation ──────────────────────────────────

def eval_classification(model, tokenizer, dataset_path, device, **kwargs):
    """Train logistic regression on train split, evaluate on test split."""
    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    config = kwargs.get("config") or None
    ds = load_dataset(dataset_path, config) if config else load_dataset(dataset_path)
    train_ds = ds["train"]
    test_ds = ds["test"]

    train_texts = [str(x["text"]) for x in train_ds]
    train_labels = [int(x["label"]) for x in train_ds]
    test_texts = [str(x["text"]) for x in test_ds]
    test_labels = [int(x["label"]) for x in test_ds]

    m = EvalModel(model, tokenizer, device)
    X_train = m.encode(train_texts, batch_size=8)
    X_test = m.encode(test_texts, batch_size=8)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_labels)
    preds = clf.predict(X_test)
    acc = accuracy_score(test_labels, preds)
    return {"accuracy": float(acc), "n_train": len(train_labels), "n_test": len(test_labels)}


# ── Retrieval evaluation ───────────────────────────────────────

def _dcg(rels):
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))


def eval_retrieval(model, tokenizer, dataset_name, device, k=10, max_queries=300):
    """Direct retrieval evaluation: encode corpus + queries, compute NDCG@k."""
    from datasets import load_dataset

    corpus = load_dataset(dataset_name, "corpus")["corpus"]
    queries = load_dataset(dataset_name, "queries")["queries"]
    qrels = load_dataset(f"{dataset_name}-qrels" if not dataset_name.endswith("-qrels") else dataset_name)

    corpus_by_id = {}
    for row in corpus:
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        doc = f"{title}\n{text}".strip() if title else text
        corpus_by_id[str(row["_id"])] = doc

    query_by_id = {}
    for row in queries:
        query_by_id[str(row["_id"])] = str(row["text"])

    # Build eval queries
    eval_qrels = {}
    for row in qrels["test"] if "test" in qrels else qrels["validation"]:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        if int(row.get("score", 0)) > 0 and qid in query_by_id and did in corpus_by_id:
            eval_qrels.setdefault(qid, set()).add(did)

    eval_queries = [
        {"query_id": qid, "query": query_by_id[qid], "positive_ids": sorted(dids)}
        for qid, dids in eval_qrels.items()
    ]
    if max_queries and len(eval_queries) > max_queries:
        eval_queries = eval_queries[:max_queries]

    m = EvalModel(model, tokenizer, device)
    doc_ids = list(corpus_by_id.keys())
    doc_texts = [corpus_by_id[did] for did in doc_ids]
    doc_index = {did: idx for idx, did in enumerate(doc_ids)}

    print(f"    Encoding {len(doc_texts)} docs ...", end=" ", flush=True)
    t0 = time.time()
    doc_emb = m.encode(doc_texts, batch_size=8)
    print(f"({time.time()-t0:.0f}s)", end=" ", flush=True)

    print(f"Encoding {len(eval_queries)} queries ...", end=" ", flush=True)
    t0 = time.time()
    q_texts = [x["query"] for x in eval_queries]
    q_emb = m.encode(q_texts, batch_size=8)
    print(f"({time.time()-t0:.0f}s)", end=" ", flush=True)

    scores = q_emb @ doc_emb.T
    top = np.argsort(-scores, axis=1)[:, :k]

    ndcgs = []
    recalls = []
    for i, query in enumerate(eval_queries):
        positives = set(query["positive_ids"])
        rels = [1 if doc_ids[idx] in positives else 0 for idx in top[i]]
        ideal_hits = min(len(positives), k)
        ideal = [1] * ideal_hits + [0] * (k - ideal_hits)
        ndcgs.append(_dcg(rels) / _dcg(ideal) if ideal_hits else 0.0)
        recalls.append(sum(rels) / len(positives) if positives else 0.0)

    return {
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"recall@{k}": float(np.mean(recalls)),
        "n_queries": len(eval_queries),
        "n_docs": len(doc_ids),
    }


# ── Main ────────────────────────────────────────────────────────

MODEL_CFG = {
    "0.6B": {
        "model_dir": str(ROOT / "models/Qwen3-Embedding-0.6B"),
        "adapters": {
            "afflora": str(ROOT / "outputs/retrieval/20260525_093222_input_aff_r128_s18_b0p5_seed44/adapter"),
            "hidden_lora": str(ROOT / "outputs/retrieval/20260522_123157_hidden_lora_seed45/adapter"),
        },
    },
    "4B": {
        "model_dir": str(ROOT / "models/Qwen3-Embedding-4B"),
        "adapters": {
            "afflora": str(ROOT / "outputs/retrieval/20260525_111310_qwen4b_input_aff_r256_s18_b0p5_seed43/adapter"),
            "hidden_lora": str(ROOT / "outputs/retrieval/20260522_160124_qwen4b_hidden_r4_seed42/adapter"),
        },
    },
    "8B": {
        "model_dir": str(ROOT / "models/Qwen3-Embedding-8B"),
        "adapters": {
            "afflora": str(ROOT / "outputs/retrieval/20260525_120731_qwen8b_input_aff_r128_s10_b0p5_seed42/adapter"),
        },
    },
}

TASKS = [
    # (key, kind, dataset_path, extra_kwargs)
    ("STS12", "sts", "mteb/sts12-sts", {}),
    ("STSBenchmark", "sts", "mteb/stsbenchmark-sts", {}),
    ("AmazonCounterfactual", "classification", "mteb/amazon_counterfactual", {"config": "en"}),
    ("NFCorpus", "retrieval", "BeIR/nfcorpus", {}),          # cross-domain
    ("SciFact", "retrieval", "BeIR/scifact", {}),             # training domain
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="0.6B", choices=["0.6B", "4B", "8B"])
    args = parser.parse_args()

    cfg = MODEL_CFG[args.model]
    device = torch.device("cpu")

    out_path = ROOT / "outputs" / f"cross_task_eval_{args.model}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        results = json.loads(out_path.read_text())
    else:
        results = {"model": args.model}

    # Ensure all mode keys exist
    for mode in ["frozen", "hidden_lora", "afflora"]:
        results.setdefault(mode, {})

    modes = [("frozen", None, ""), ("hidden_lora", cfg["adapters"].get("hidden_lora"), "hidden_lora"), ("afflora", cfg["adapters"].get("afflora"), "afflora")]
    # Only run modes that have adapter dirs defined (or frozen)
    modes = [(name, adapter_dir, variant) for name, adapter_dir, variant in modes if not adapter_dir or Path(adapter_dir).exists()]

    for mode, adapter_dir, variant in modes:
        todo = [(k, kind, ds_path, ek) for k, kind, ds_path, ek in TASKS if k not in results.get(mode, {})]
        if not todo:
            continue

        print(f"\n{'='*60}")
        print(f"Model: {args.model} | Mode: {mode} | {len(todo)} tasks")
        print(f"{'='*60}")

        model, tokenizer = load_model_cfg(cfg["model_dir"], adapter_dir, device, variant=mode)

        for key, kind, ds_path, extra_kwargs in todo:
            t0 = time.time()
            print(f"  [{key}] ({kind}) {ds_path} ...", end=" ", flush=True)
            try:
                if kind == "sts":
                    res = eval_sts(model, tokenizer, ds_path, device)
                elif kind == "classification":
                    res = eval_classification(model, tokenizer, ds_path, device, **extra_kwargs)
                elif kind == "retrieval":
                    res = eval_retrieval(model, tokenizer, ds_path, device)
                else:
                    res = {"error": f"unknown kind: {kind}"}
                results[mode][key] = res
                elapsed = time.time() - t0
                print(f"{json.dumps(res)} ({elapsed:.0f}s)")
            except Exception as e:
                import traceback
                traceback.print_exc()
                results[mode][key] = {"error": str(e)}
                print(f"ERROR: {e}")

            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        del model

    # ── Summary ──
    print(f"\n{'='*80}")
    print(f"Cross-task Evaluation: {args.model}")
    print(f"{'='*80}")
    print(f"{'Task':<30s} {'Kind':<16s} {'frozen':>10s} {'hidden_lora':>12s} {'AffLoRA':>10s}")
    print("-" * 82)

    for key, kind, _, _ in TASKS:
        fr = results.get("frozen", {}).get(key, {})
        hl = results.get("hidden_lora", {}).get(key, {})
        af = results.get("afflora", {}).get(key, {})
        if "error" in fr or "error" in af:
            print(f"{key:<30s} {'error':<16s} {'—':>10s} {'—':>12s} {'—':>10s}")
            continue

        # Extract primary metric
        if "spearman" in fr:
            fv, hlv, av, mn = fr["spearman"], hl.get("spearman", 0), af["spearman"], "spearman"
        elif "accuracy" in fr:
            fv, hlv, av, mn = fr["accuracy"], hl.get("accuracy", 0), af["accuracy"], "accuracy"
        elif "ndcg@10" in fr:
            fv, hlv, av, mn = fr["ndcg@10"], hl.get("ndcg@10", 0), af["ndcg@10"], "ndcg@10"
        else:
            continue

        hl_str = f"{hlv:>10.4f}" if hl else f"{'—':>10s}"
        print(f"{key:<30s} {kind:<16s} {fv:>10.4f}  {hl_str}  {av:>10.4f}")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
