"""Small fine-tuned model vs. frontier LLM on financial sentiment.

Usage (in Codespaces, after `pip install -r requirements.txt`):
    export ANTHROPIC_API_KEY=...
    python run_experiment.py                      # main experiment
    python run_experiment.py --learning-curve     # + how much labeled data the small model needs
    python run_experiment.py --fast --skip-llm    # 2-minute smoke test, no API calls

Everything is written to results/: metrics.json, report.md, predictions.csv,
disagreements.csv, learning_curve.png, reliability.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from finsent import metrics as M  # noqa: E402
from finsent.baseline import TfidfBaseline  # noqa: E402
from finsent.data import LABELS, load_phrasebank, stratified_split, subsample  # noqa: E402

OUT = Path("results")


def summarize(name, y_true, probs_or_pred, confidences=None, extra=None):
    y_true = np.asarray(y_true)
    pred = np.asarray(probs_or_pred)
    if pred.ndim == 2:
        confidences = pred.max(1) if confidences is None else confidences
        pred = pred.argmax(1)
    row = {
        "model": name,
        "accuracy": M.accuracy(y_true, pred),
        "accuracy_ci95": M.bootstrap_ci(y_true, pred, M.accuracy),
        "macro_f1": M.macro_f1(y_true, pred),
        "macro_f1_ci95": M.bootstrap_ci(y_true, pred, M.macro_f1),
        "f1_per_class": dict(zip(LABELS, M.per_class_f1(y_true, pred))),
        "confusion": M.confusion(y_true, pred).tolist(),
    }
    if confidences is not None:
        conf = np.asarray(confidences, dtype=float)
        row["ece"] = M.ece(conf, pred == y_true)
        row["reliability"] = M.reliability_bins(conf, pred == y_true)
    row.update(extra or {})
    return row, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agreement", default="66", choices=["50", "66", "75", "all"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--llm-model", default="claude-haiku-5-5")
    ap.add_argument("--few-shot", type=int, default=0, help="examples per class from TRAIN (0 = zero-shot)")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--skip-transformer", action="store_true")
    ap.add_argument("--reuse-transformer", action="store_true",
                    help="reuse DistilBERT results saved in results/ by an earlier run instead of retraining")
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--fast", action="store_true", help="tiny subset, 1 epoch: checks the pipeline end to end")
    ap.add_argument("--price-in", type=float, default=None, help="LLM $ per million input tokens (optional)")
    ap.add_argument("--price-out", type=float, default=None, help="LLM $ per million output tokens (optional)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    examples = load_phrasebank(args.agreement)
    train, val, test = stratified_split(examples, seed=args.seed)
    if args.fast:
        train, val, test = subsample(train, 0.15), val[:80], test[:80]
        args.epochs = 1
    tx, ty = [e.text for e in train], [e.label for e in train]
    vx, vy = [e.text for e in val], [e.label for e in val]
    sx, sy = [e.text for e in test], np.array([e.label for e in test])
    print(f"Data: {len(examples)} sentences ({args.agreement}% agreement) -> "
          f"train {len(train)} / val {len(val)} / test {len(test)}")
    dist = {LABELS[c]: int((sy == c).sum()) for c in range(3)}
    print(f"Test labels: {dist}")

    results, preds = [], {}

    # 1. Baseline
    base = TfidfBaseline(seed=args.seed).fit(tx, ty)
    t0 = time.perf_counter()
    probs = base.predict_proba(sx)
    infer = time.perf_counter() - t0
    row, preds["tfidf_logreg"] = summarize("tfidf_logreg", sy, probs, extra={
        "train_seconds": round(base.train_seconds, 2),
        "seconds_per_1k_sentences": round(infer / len(sx) * 1000, 3)})
    results.append(row)
    print(f"[baseline] macro-F1 {row['macro_f1']:.3f}")

    # 2. Fine-tuned small transformer
    ft = None
    if args.reuse_transformer:
        # Same seed -> same test split, so the saved predictions line up sentence by sentence.
        prev = json.loads((OUT / "metrics.json").read_text())
        row = next(r for r in prev["results"] if r["model"] == "distilbert_finetuned")
        with (OUT / "predictions.csv").open(newline="") as f:
            saved = list(csv.DictReader(f))
        if [r["text"] for r in saved] != sx:
            raise SystemExit("saved predictions do not match this test split; retrain instead")
        preds["distilbert_finetuned"] = np.array([LABELS.index(r["distilbert_finetuned"]) for r in saved])
        row["reused_from_earlier_run"] = True
        results.append(row)
        print(f"[distilbert] reused earlier run: macro-F1 {row['macro_f1']:.3f}")
    elif not args.skip_transformer:
        from finsent.transformer import fine_tune
        print("[distilbert] fine-tuning ...")
        ft = fine_tune(tx, ty, vx, vy, epochs=args.epochs, seed=args.seed)
        t0 = time.perf_counter()
        logits = ft.logits(sx)
        infer = time.perf_counter() - t0
        temp = M.fit_temperature(ft.logits(vx), vy)
        raw_probs, cal_probs = M.softmax(logits), M.softmax(logits, temp)
        row, preds["distilbert_finetuned"] = summarize("distilbert_finetuned", sy, cal_probs, extra={
            "train_seconds": round(ft.train_seconds, 1),
            "seconds_per_1k_sentences": round(infer / len(sx) * 1000, 3),
            "device": ft.device,
            "temperature": temp,
            "ece_before_temperature": M.ece(raw_probs.max(1), raw_probs.argmax(1) == sy),
            "training_history": ft.history})
        results.append(row)
        print(f"[distilbert] macro-F1 {row['macro_f1']:.3f}  (T={temp:.2f})")

    # 3. Claude
    llm_rows = None
    if not args.skip_llm:
        from finsent.llm import ClaudeClassifier
        shots = []
        if args.few_shot:
            for c in range(3):
                shots += [e for e in train if e.label == c][: args.few_shot]
        clf = ClaudeClassifier(model=args.llm_model, shots=shots)
        print(f"[{clf.name}] classifying {len(sx)} test sentences ...")
        llm_rows = clf.classify(sx)
        unparsed = sum(r["label"] is None for r in llm_rows)
        # An unreadable reply falls back to "neutral" (the majority class) and is
        # reported, so the model is not silently credited or dropped.
        pred = np.array([r["label"] if r["label"] is not None else 1 for r in llm_rows])
        conf = np.array([r["confidence"] if r["confidence"] is not None else 0.34 for r in llm_rows])
        lat = [r["latency_s"] for r in llm_rows if r.get("latency_s")]
        tin = sum(r["input_tokens"] for r in llm_rows)
        tout = sum(r["output_tokens"] for r in llm_rows)
        extra = {"unparsed_replies": unparsed, "errors": sum("error" in r for r in llm_rows),
                 "hit_max_tokens": sum(r.get("stop_reason") == "max_tokens" for r in llm_rows),
                 "mean_latency_s": round(float(np.mean(lat)), 3) if lat else None,
                 "input_tokens_per_1k": round(tin / len(sx) * 1000),
                 "output_tokens_per_1k": round(tout / len(sx) * 1000)}
        if args.price_in is not None and args.price_out is not None:
            extra["usd_per_1k_sentences"] = round((tin * args.price_in + tout * args.price_out) / 1e6 / len(sx) * 1000, 4)
        row, preds[clf.name] = summarize(clf.name, sy, pred, confidences=conf, extra=extra)
        results.append(row)
        print(f"[{clf.name}] macro-F1 {row['macro_f1']:.3f}  (unparsed: {unparsed})")

    # 4. Paired comparisons on the same test sentences
    comparisons = []
    names = list(preds)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            d, lo, hi, p = M.paired_bootstrap_diff(sy, preds[a], preds[b], M.macro_f1)
            comparisons.append({"a": a, "b": b, "macro_f1_diff": d, "ci95": [lo, hi], "share_a_not_better": p})

    # 5. Learning curve: how much labeled data does each trained model need?
    curve = []
    if args.learning_curve:
        from finsent.transformer import fine_tune
        for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
            sub = subsample(train, frac, seed=args.seed)
            stx, sty = [e.text for e in sub], [e.label for e in sub]
            b = TfidfBaseline(seed=args.seed).fit(stx, sty)
            point = {"fraction": frac, "n_train": len(sub),
                     "tfidf_logreg": M.macro_f1(sy, b.predict_proba(sx).argmax(1))}
            if not args.skip_transformer:
                f = fine_tune(stx, sty, vx, vy, epochs=args.epochs, seed=args.seed, log=lambda *_: None)
                point["distilbert_finetuned"] = M.macro_f1(sy, f.logits(sx).argmax(1))
            curve.append(point)
            print(f"[curve] n={len(sub)}: {point}")

    # 6. Save everything
    meta = {"agreement": args.agreement, "n_total": len(examples), "n_train": len(train),
            "n_val": len(val), "n_test": len(test), "test_label_counts": dist,
            "seed": args.seed, "fast_mode": args.fast}
    (OUT / "metrics.json").write_text(json.dumps(
        {"meta": meta, "results": results, "comparisons": comparisons, "learning_curve": curve}, indent=2))

    with (OUT / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "true"] + names)
        for k, text in enumerate(sx):
            w.writerow([text, LABELS[sy[k]]] + [LABELS[preds[n][k]] for n in names])

    if "distilbert_finetuned" in preds and llm_rows is not None:
        llm_name = names[-1]
        with (OUT / "disagreements.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text", "true", "distilbert", llm_name, "llm_confidence"])
            for k, text in enumerate(sx):
                if preds["distilbert_finetuned"][k] != preds[llm_name][k]:
                    w.writerow([text, LABELS[sy[k]], LABELS[preds["distilbert_finetuned"][k]],
                                LABELS[preds[llm_name][k]], llm_rows[k]["confidence"]])

    make_plots(results, curve)
    write_report(meta, results, comparisons, curve)
    print(f"\nDone. See {OUT}/report.md")


def make_plots(results, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="perfect calibration")
    for r in results:
        if r.get("reliability"):
            xs, ys, _ = zip(*r["reliability"])
            ax.plot(xs, ys, marker="o", label=f"{r['model']} (ECE {r['ece']:.3f})")
    ax.set(xlabel="mean confidence", ylabel="accuracy", title="Reliability on test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=150)

    if curve:
        fig, ax = plt.subplots(figsize=(6, 4))
        n = [p["n_train"] for p in curve]
        for key in ("tfidf_logreg", "distilbert_finetuned"):
            if key in curve[0]:
                ax.plot(n, [p[key] for p in curve], marker="o", label=key)
        for r in results:
            if r["model"].startswith("claude"):
                ax.axhline(r["macro_f1"], ls="--", c="black", label=f"{r['model']} (no training data)")
        ax.set(xscale="log", xlabel="labeled training sentences", ylabel="test macro-F1",
               title="How much labeled data does a small model need?")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "learning_curve.png", dpi=150)


def write_report(meta, results, comparisons, curve):
    def ci(x):
        return f"[{x[0]:.3f}, {x[1]:.3f}]"

    lines = ["# Results", "",
             f"Financial PhraseBank, {meta['agreement']}% agreement: {meta['n_total']} sentences; "
             f"train {meta['n_train']} / val {meta['n_val']} / test {meta['n_test']} (seed {meta['seed']}).",
             f"Test labels: {meta['test_label_counts']}." + ("  **FAST MODE: smoke test only, not real results.**" if meta["fast_mode"] else ""),
             "", "| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 neg / neu / pos | ECE |",
             "|---|---|---|---|---|"]
    for r in results:
        f = r["f1_per_class"]
        lines.append(f"| {r['model']} | {r['accuracy']:.3f} {ci(r['accuracy_ci95'])} | "
                     f"{r['macro_f1']:.3f} {ci(r['macro_f1_ci95'])} | "
                     f"{f['negative']:.2f} / {f['neutral']:.2f} / {f['positive']:.2f} | "
                     f"{r.get('ece', float('nan')):.3f} |")
    lines += ["", "## Paired comparisons (macro-F1, same test sentences)", ""]
    for c in comparisons:
        lines.append(f"- {c['a']} minus {c['b']}: {c['macro_f1_diff']:+.3f}, 95% CI {ci(c['ci95'])}")
    lines += ["", "## Cost and speed", ""]
    for r in results:
        bits = [f"{k}: {r[k]}" for k in ("train_seconds", "seconds_per_1k_sentences", "device", "mean_latency_s",
                                         "input_tokens_per_1k", "output_tokens_per_1k", "usd_per_1k_sentences",
                                         "unparsed_replies", "hit_max_tokens", "temperature", "ece_before_temperature") if k in r]
        lines.append(f"- **{r['model']}**: " + ", ".join(bits))
    if curve:
        lines += ["", "## Learning curve (test macro-F1)", "", "| n train | TF-IDF | DistilBERT |", "|---|---|---|"]
        for p in curve:
            lines.append(f"| {p['n_train']} | {p['tfidf_logreg']:.3f} | {p.get('distilbert_finetuned', float('nan')):.3f} |")
    lines += ["", "Confusion matrices (rows = true, cols = predicted; order neg/neu/pos) are in metrics.json."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
