from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "train")]

from common import experiment_name, last_token_pool, load_config  # noqa: E402
from embedding_afflora import LowRankAffineMap  # noqa: E402
from train_embedding_retrieval import _dcg  # noqa: E402


class CoreTests(unittest.TestCase):
    def test_affine_starts_as_identity(self) -> None:
        layer = LowRankAffineMap(16, 4, alpha=8, dropout=0, use_bias=True)
        inputs = torch.randn(2, 3, 16)
        torch.testing.assert_close(layer(inputs), inputs)

    def test_last_token_pool_handles_left_and_right_padding(self) -> None:
        hidden = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
        left_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        right_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        torch.testing.assert_close(last_token_pool(hidden, left_mask), hidden[:, -1])
        torch.testing.assert_close(last_token_pool(hidden, right_mask), torch.stack([hidden[0, 1], hidden[1, 2]]))

    def test_experiment_name_groups_by_model_and_method(self) -> None:
        name = experiment_name("/models/Qwen3-Embedding-4B", "afflora", "20260712-120000", ["r256", "seed43"])
        self.assertEqual(name, "qwen3-4b__afflora__r256__seed43__20260712-120000")

    def test_local_model_path_takes_precedence(self) -> None:
        cfg = load_config(ROOT / "configs" / "retrieval_0.6B.yaml")
        self.assertEqual(Path(cfg["model"]["path"]).resolve(), (ROOT / "models" / "Qwen3-Embedding-0.6B").resolve())

    def test_binary_dcg(self) -> None:
        self.assertEqual(_dcg([1, 0, 0]), 1.0)
        self.assertLess(_dcg([0, 1, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
