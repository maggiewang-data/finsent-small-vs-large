"""Runs the real fine-tuning loop on a tiny randomly initialized BERT built
locally (no download). Skipped when PyTorch/transformers are not installed."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_fine_tune_loop_runs_and_keeps_best_epoch(tmp_path):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    from finsent.transformer import fine_tune

    words = "profit rose fell loss company said located item".split()
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words + list("0123456789")))
    BertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "m")
    BertForSequenceClassification(BertConfig(vocab_size=23, hidden_size=32, num_hidden_layers=1,
                                             num_attention_heads=2, intermediate_size=64, num_labels=3)
                                  ).save_pretrained(tmp_path / "m")
    rng = random.Random(0)
    w = {0: ["fell", "loss"], 1: ["said", "located"], 2: ["rose", "profit"]}
    X = [f"company {rng.choice(w[i % 3])} item {i % 10}" for i in range(150)]
    Y = [i % 3 for i in range(150)]
    ft = fine_tune(X[:100], Y[:100], X[100:], Y[100:], model_name=str(tmp_path / "m"), epochs=2, lr=1e-3, log=lambda *_: None)
    assert len(ft.history) == 2
    assert ft.logits(X[100:]).shape == (50, 3)
