from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn


@dataclass
class EmbeddingAffineConfig:
    hidden_size: int
    rank: int = 16
    alpha: float = 64.0
    dropout: float = 0.0
    bias_scale: float = 1.0
    use_bias: bool = True
    placement: str = "input"

    @property
    def scale(self) -> float:
        return self.alpha / max(1, self.rank)


class LowRankAffineMap(nn.Module):
    """Hidden-space affine adapter: x -> x + scale * U(D(x)) + bias."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        alpha: float,
        dropout: float,
        use_bias: bool,
        bias_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.scale = alpha / max(1, rank)
        self.bias_scale = bias_scale
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden_size)) if use_bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        x = x.to(dtype=self.down.weight.dtype)
        out = x + self.up(self.down(self.dropout(x))) * self.scale
        if self.bias is not None:
            out = out + self.bias_scale * self.bias.to(dtype=out.dtype)
        return out.to(dtype=out_dtype)


class AffineEmbedding(nn.Module):
    def __init__(self, base_embedding: nn.Embedding, cfg: EmbeddingAffineConfig) -> None:
        super().__init__()
        self.base_embedding = base_embedding
        self.affine = LowRankAffineMap(
            cfg.hidden_size,
            cfg.rank,
            cfg.alpha,
            cfg.dropout,
            cfg.use_bias,
            bias_scale=cfg.bias_scale,
        )
        self.affine.to(device=base_embedding.weight.device)
        self.base_embedding.weight.requires_grad_(False)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_embedding.weight

    @property
    def num_embeddings(self) -> int:
        return self.base_embedding.num_embeddings

    @property
    def embedding_dim(self) -> int:
        return self.base_embedding.embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.affine(self.base_embedding(input_ids))


def freeze_model(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)


def _infer_hidden_size(model: nn.Module) -> int:
    emb = model.get_input_embeddings()
    return int(emb.embedding_dim)


def apply_embedding_affine(model: nn.Module, cfg: EmbeddingAffineConfig) -> nn.Module:
    freeze_model(model)
    cfg.hidden_size = cfg.hidden_size or _infer_hidden_size(model)
    if cfg.placement not in {"", "input"}:
        raise ValueError(f"Unsupported affine placement: {cfg.placement!r}; only 'input' is supported")
    cfg.placement = "input"
    model.set_input_embeddings(AffineEmbedding(model.get_input_embeddings(), cfg))

    for module in model.modules():
        if isinstance(module, LowRankAffineMap):
            for param in module.parameters():
                param.requires_grad_(True)
    return model


def trainable_summary(model: nn.Module) -> dict[str, Any]:
    trainable = 0
    total = 0
    tensors: dict[str, list[int]] = {}
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            tensors[name] = list(param.shape)
    return {
        "trainable": trainable,
        "total": total,
        "pct": trainable / total if total else 0.0,
        "tensors": tensors,
    }


def save_embedding_affine(model: nn.Module, output_dir: str | Path, cfg: EmbeddingAffineConfig) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if ".affine." in name
    }
    save_file(state, output / "embedding_affine_adapter.safetensors")
    (output / "embedding_affine_config.json").write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_embedding_affine(model: nn.Module, adapter_dir: str | Path, cfg: EmbeddingAffineConfig) -> nn.Module:
    model = apply_embedding_affine(model, cfg)
    state = load_file(str(Path(adapter_dir) / "embedding_affine_adapter.safetensors"))
    model.load_state_dict(state, strict=False)
    return model
