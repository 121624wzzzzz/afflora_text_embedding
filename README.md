# AffLoRA Text Embedding

Parameter-efficient adaptation experiments for Qwen3 Embedding models. AffLoRA applies a shared low-rank affine residual to token embeddings while keeping the base model frozen.

## Project layout

```text
src/       AffLoRA implementation and adapter serialization
train/     STS/retrieval training, evaluation, and result indexing
configs/   Reproducible YAML configurations for 0.6B, 4B, and 8B
run/       Single-run and sweep launchers
models/    Local base models (not tracked by Git)
outputs/   Historical metrics and saved adapters (not tracked by Git)
docs/      Generated result catalogs
tests/     Fast unit tests for core behavior
```

## Find trained models

Use `outputs/retrieval/best/` for stable aliases to the best saved adapter of each model/method. See [the retrieval model catalog](docs/retrieval_models.md) for all runs and multi-seed aggregates.

Historical retrieval and STS directories have been migrated to the same readable convention. Old-to-new audit trails are stored in `docs/retrieval_name_migration.json` and `docs/sts_name_migration.json`. New runs use names such as:

```text
qwen3-4b__afflora__r256__scale18__bias0.5__seed43__20260712-120000
```

## Run

```bash
conda activate torch24
bash run/run_retrieval.sh
bash run/run_main.sh
```

Direct invocation is also supported:

```bash
python train/train_embedding_retrieval.py \
  --config configs/retrieval_0.6B.yaml \
  --variant afflora
```

Model paths in old configs are normalized to the matching model under the current repository. Override `--output-dir` when an external output location is desired.

## Results and reproducibility

- Retrieval uses normalized last-token embeddings and full-corpus SciFact NDCG@10, Recall@10, and MRR@10.
- Training logs distinguish `micro_step` from optimizer `update_step`.
- Multi-seed means in the catalog should be preferred over single-run maxima.
- Saved adapters correspond to the `final` metrics in each run.

Refresh summaries after adding experiments:

```bash
python train/summarize_results.py
```

Run fast checks with:

```bash
python -m unittest discover -s tests -v
```
