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


def test_reuse_transformer_lines_up_saved_predictions(tmp_path, monkeypatch):
    import csv
    import anthropic
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results"
    monkeypatch.setattr(run_experiment, "load_phrasebank", fake_data)
    monkeypatch.setattr(run_experiment, "OUT", out)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: FakeClient())
    # first run: baseline only, then fake a saved DistilBERT column + metrics row
    monkeypatch.setattr(sys, "argv", ["x", "--skip-transformer", "--skip-llm"])
    run_experiment.main()
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "true", "tfidf_logreg", "distilbert_finetuned"])
        for r in rows:
            w.writerow([r["text"], r["true"], r["tfidf_logreg"], r["true"]])  # a perfect fake model
    m = json.loads((out / "metrics.json").read_text())
    m["results"].append({"model": "distilbert_finetuned", "macro_f1": 1.0, "accuracy": 1.0,
                         "accuracy_ci95": [1, 1], "macro_f1_ci95": [1, 1],
                         "f1_per_class": {"negative": 1, "neutral": 1, "positive": 1}, "ece": 0.0})
    (out / "metrics.json").write_text(json.dumps(m))
    monkeypatch.setattr(sys, "argv", ["x", "--reuse-transformer"])
    run_experiment.main()
    res = json.loads((out / "metrics.json").read_text())
    assert [r["model"] for r in res["results"]] == ["tfidf_logreg", "distilbert_finetuned", "claude-haiku-5-5_0shot"]
    assert res["results"][1]["reused_from_earlier_run"]
    assert len(res["comparisons"]) == 3
