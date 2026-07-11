# afflora_text_embedding

## Purpose

Research repository for parameter-efficient adaptation of Qwen3 Embedding models. The custom AffLoRA adapter transforms token embeddings with a zero-initialized low-rank affine residual:

```text
x -> x + (alpha / rank) * up(down(dropout(x))) + bias_scale * bias
```

The base model is frozen for AffLoRA experiments. Retrieval training uses in-batch contrastive loss; evaluation uses normalized last-token embeddings over the full SciFact corpus.

## Start here

- `README.md`: project usage and layout
- `src/embedding_afflora.py`: adapter implementation and serialization
- `train/train_embedding_retrieval.py`: primary retrieval entry point
- `train/train_embedding_afflora.py`: STS entry point
- `docs/retrieval_models.md`: generated model catalog and multi-seed statistics
- `outputs/retrieval/best/`: stable aliases to best saved adapters

## Environment

```bash
conda activate torch24
# /home/wz/anaconda3/envs/torch24/bin/python
```

Core dependencies: PyTorch, Transformers, Datasets, PEFT, safetensors, SciPy, PyYAML, NumPy and scikit-learn for cross-task classification.

## Conventions

- Historical retrieval directories use readable names; preserve `docs/retrieval_name_migration.json` as the old-to-new audit trail.
- New output names group by model and method, with timestamps last.
- Prefer multi-seed means over a single maximum when reporting results.
- Saved adapters correspond to `metrics.final`; `metrics.best` is the best observed epoch metric.
- Run `python train/summarize_results.py` after experiments to refresh indexes and aliases.
- Run `python -m unittest discover -s tests -v` for fast checks.

## Current evidence

On SciFact, AffLoRA provides strong task-specific adaptation with very few trainable parameters. The most robust result is Qwen3-4B AffLoRA rank 256, scale 18 (three-seed mean NDCG@10 about 0.802). Cross-domain gains are not consistent, so avoid claiming universal embedding improvement.
