"""Offline tests: no network, no API key, no PyTorch needed."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finsent import metrics as M
from finsent.baseline import TfidfBaseline
from finsent.data import Example, dedupe, parse_phrasebank_lines, stratified_split, subsample
from finsent.llm import ClaudeClassifier, build_messages, parse_reply


# ---------- data ----------
def test_parse_splits_on_last_at_sign():
    raw = "Profit rose to EUR 5 mn @ quarter end .@positive\nSales fell .@negative\nbad line\nX@unknown\n"
    ex = parse_phrasebank_lines(raw)
    assert [e.label for e in ex] == [2, 0]
    assert ex[0].text == "Profit rose to EUR 5 mn @ quarter end ."


def test_dedupe_case_insensitive():
    ex = [Example("A b", 1), Example("a B", 2), Example("c", 0)]
    assert [e.text for e in dedupe(ex)] == ["A b", "c"]


def _toy(n=300):
    return [Example(f"sentence {i}", i % 3) for i in range(n)]


def test_split_is_disjoint_stratified_and_deterministic():
    tr, va, te = stratified_split(_toy(), seed=1)
    assert len(tr) + len(va) + len(te) == 300
    assert not ({e.text for e in tr} & {e.text for e in te})
    for part in (tr, va, te):
        counts = np.bincount([e.label for e in part], minlength=3)
        assert counts.max() - counts.min() <= 1
    assert stratified_split(_toy(), seed=1)[2] == te


def test_subsample_fraction():
    assert len(subsample(_toy(), 0.1)) == 30
    assert len(subsample(_toy(), 1.0)) == 300


# ---------- metrics ----------
def test_accuracy_and_macro_f1():
    y, p = [0, 0, 1, 2], [0, 1, 1, 2]
    assert M.accuracy(y, p) == 0.75
    # class0 F1 = 2/3, class1 F1 = 2/3, class2 F1 = 1
    assert M.macro_f1(y, p) == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)


def test_macro_f1_punishes_ignoring_minority_class():
    y = [1] * 90 + [0] * 10
    p = [1] * 100  # always predicts majority
    assert M.accuracy(y, p) == 0.9
    assert M.macro_f1(y, p) < 0.35


def test_ece_perfect_and_overconfident():
    assert M.ece([0.8] * 10, [1] * 8 + [0] * 2) == pytest.approx(0.0)
    assert M.ece([1.0] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.5)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 400)
    p = np.where(rng.random(400) < 0.8, y, (y + 1) % 3)
    lo, hi = M.bootstrap_ci(y, p, M.accuracy, n_boot=500)
    assert lo < M.accuracy(y, p) < hi


def test_paired_bootstrap_detects_clear_winner():
    y = np.array([0, 1, 2] * 100)
    good, bad = y.copy(), (y + 1) % 3
    d, lo, hi, share = M.paired_bootstrap_diff(y, good, bad, M.macro_f1, n_boot=300)
    assert d == pytest.approx(1.0) and lo > 0.9 and share == 0.0


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    logits = rng.normal(size=(500, 3))
    logits[np.arange(500), y] += 1.0      # weak signal ...
    logits *= 6                            # ... but extreme confidence
    t = M.fit_temperature(logits, y)
    assert t > 2
    assert M.nll(logits, y, t) < M.nll(logits, y, 1.0)
    assert (M.softmax(logits, t).argmax(1) == logits.argmax(1)).all()  # accuracy unchanged


# ---------- baseline ----------
def test_baseline_learns_obvious_words():
    texts = ["profit rose strongly"] * 20 + ["loss widened sharply"] * 20 + ["the company is based in Oslo"] * 20
    labels = [2] * 20 + [0] * 20 + [1] * 20
    probs = TfidfBaseline().fit(texts, labels).predict_proba(["profit rose", "loss widened", "based in Oslo"])
    assert list(probs.argmax(1)) == [2, 0, 1]


# ---------- LLM parsing & caching ----------
@pytest.mark.parametrize("reply,label,conf", [
    ('{"label": "negative", "confidence": 85}', 0, 0.85),
    ('```json\n{"label": "Positive", "confidence": 70}\n```', 2, 0.70),
    ('I think "label": "neutral", "confidence": 55 because...', 1, 0.55),
    ('{"label": "bullish", "confidence": 90}', None, 0.90),
    ("", None, None),
])
def test_parse_reply(reply, label, conf):
    got_label, got_conf = parse_reply(reply)
    assert got_label == label
    assert got_conf == (pytest.approx(conf) if conf is not None else None)


def test_few_shot_messages_alternate_roles():
    msgs = build_messages("Sales fell .", [Example("Profit rose .", 2)])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert json.loads(msgs[1]["content"])["label"] == "positive"


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        text = kw["messages"][-1]["content"]
        label = "negative" if "fell" in text else "positive"
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"label": label, "confidence": 80}))],
                               usage=SimpleNamespace(input_tokens=50, output_tokens=10))


def test_classifier_caches_and_resumes(tmp_path):
    cache = tmp_path / "c.jsonl"
    fake = FakeClient()
    rows = ClaudeClassifier(client=fake, cache_path=cache).classify(["Sales fell .", "Profit rose .", "Sales fell ."])
    assert [r["label"] for r in rows] == [0, 2, 0]
    assert fake.calls == 2  # duplicate sentence called once
    fake2 = FakeClient()
    ClaudeClassifier(client=fake2, cache_path=cache).classify(["Sales fell .", "Profit rose ."])
    assert fake2.calls == 0  # served from the cache file
