"""End-to-end run of run_experiment.py on synthetic data with a fake LLM
(transformer skipped: needs PyTorch and a model download)."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import run_experiment  # noqa: E402
from finsent.data import Example  # noqa: E402
from test_core import FakeClient  # noqa: E402


def fake_data(*_a, **_k):
    rng = random.Random(0)
    words = {0: ["fell", "loss", "cut"], 1: ["located", "announced", "said"], 2: ["rose", "profit", "grew"]}
    return [Example(f"company {rng.choice(words[i % 3])} item {i}", i % 3) for i in range(240)]


def test_full_pipeline(tmp_path, monkeypatch):
    import anthropic
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_experiment, "load_phrasebank", fake_data)
    monkeypatch.setattr(run_experiment, "OUT", tmp_path / "results")
    monkeypatch.setattr(anthropic, "Anthropic", lambda: FakeClient())
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--skip-transformer", "--learning-curve",
                                      "--price-in", "1", "--price-out", "5"])
    run_experiment.main()
    out = json.loads((tmp_path / "results" / "metrics.json").read_text())
    models = [r["model"] for r in out["results"]]
    assert models == ["tfidf_logreg", "claude-haiku-5-5_0shot"]
    assert len(out["comparisons"]) == 1 and len(out["learning_curve"]) == 5
    assert "usd_per_1k_sentences" in out["results"][1]
    assert (tmp_path / "results" / "report.md").read_text().startswith("# Results")
    assert (tmp_path / "results" / "learning_curve.png").exists()
