#!/usr/bin/env python
"""Shared utilities for AffLoRA training scripts."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    model_path = Path(config.get("model", {}).get("path", ""))
    if model_path.name:
        local_model = config_path.parent.parent / "models" / model_path.name
        if local_model.exists():
            config["model"]["path"] = str(local_model)
    return config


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
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery:{query}"


def encode_texts(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer | Any,
    texts: list[str],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch = {k: v.to(device) for k, v in batch.items()}
    outputs = model(**batch)
    embeddings = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
    return F.normalize(embeddings, p=2, dim=1)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"cpu": torch.random.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    torch.random.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def print_event(**kwargs: Any) -> None:
    print(json.dumps(kwargs, ensure_ascii=False), flush=True)


def model_slug(model_path: str | Path) -> str:
    name = Path(model_path).name.lower().replace("qwen3-embedding-", "qwen3-")
    return re.sub(r"[^a-z0-9.-]+", "-", name).strip("-")


def experiment_name(
    model_path: str | Path,
    variant: str,
    timestamp: str,
    details: list[str] | None = None,
) -> str:
    parts = [model_slug(model_path), variant.replace("_", "-")]
    parts.extend(str(x).replace("_", "-") for x in details or [] if x)
    parts.append(timestamp)
    return "__".join(parts)
