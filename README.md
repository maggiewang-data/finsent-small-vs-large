# Small fine-tuned model vs. frontier LLM on financial sentiment

**Question.** On a narrow financial-language task, when does a small model fine-tuned on
labeled data beat a frontier LLM used zero-shot, and what does each cost in accuracy,
calibration, speed and money?

Regulated firms often can't send every document to a large hosted model, and they
need confidence scores they can act on (for example, "send anything below 70% to a
human"). So this project measures **calibration** and **cost** as well as accuracy, and
tests whether differences between models are real or just noise in a small test set.

## Setup

| | |
|---|---|
| **Data** | [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014): sentences from financial news labeled positive / neutral / negative by 5-8 annotators. Default: the 66%-agreement subset, deduplicated. |
| **Split** | Stratified 70 / 15 / 15 train / validation / test, fixed seed. The test set is used once, for the final numbers only. |
| **Baseline** | TF-IDF (words + bigrams) + logistic regression, class-balanced. |
| **Small model** | DistilBERT (66M parameters), all weights fine-tuned with a hand-written PyTorch loop (AdamW, linear warmup/decay, gradient clipping). The best epoch is picked on validation macro-F1. Confidence is calibrated with temperature scaling fit on validation. |
| **LLM** | Claude, zero-shot (optionally few-shot with examples from the training set only), using the dataset's own annotation instruction. Returns a label and a 0-100 confidence. |

**Metrics.** Accuracy and macro-F1 with 95% bootstrap CIs; per-class F1; confusion matrices;
expected calibration error (ECE) with reliability plots; paired bootstrap tests between
models on the same sentences; training time, inference time and tokens per 1,000 sentences.
`--learning-curve` retrains the two trainable models on 5% to 100% of the training data to find
how many labeled sentences the small model needs to match the LLM.

## Design choices worth knowing

- **Why not FinBERT?** ProsusAI/finbert was trained on this same dataset, so testing it here would score it on sentences it has already seen.
- **Why 66% agreement?** The 100% subset is so easy that strong models all score about 97%. The 50% subset is full of sentences the annotators themselves disagreed on, so "errors" there are partly label noise.
- **Why macro-F1?** Neutral is the majority class; a model can score high accuracy while missing negatives, the class that matters most for risk.
- **Unreadable LLM replies** fall back to "neutral" and are counted in the report, not silently dropped.
- **Every LLM call is cached** to `results/llm_cache.jsonl` with the raw reply, latency and token counts, so the run can be audited and resumed.

## Run it

Open in GitHub Codespaces (the devcontainer installs CPU PyTorch), then:

```bash
pytest -q                                    # 20 offline tests
python run_experiment.py --fast --skip-llm   # 2-minute smoke test
export ANTHROPIC_API_KEY=...                 # your key, never committed
python run_experiment.py --learning-curve    # full run, ~30-60 min on CPU
```

Outputs land in `results/`: `report.md`, `metrics.json`, `predictions.csv`,
`disagreements.csv` (sentences where DistilBERT and Claude disagree), `reliability.png`,
`learning_curve.png`.

## Results

Test set: 632 held-out sentences (77 negative, 380 neutral, 175 positive). Full numbers in `results/report.md` and `results/metrics.json`.

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 neg / neu / pos | ECE |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.780 [0.747, 0.812] | 0.737 [0.696, 0.778] | 0.68 / 0.84 / 0.69 | 0.046 |
| DistilBERT, fine-tuned (66M params) | **0.899** [0.873, 0.921] | **0.884** [0.853, 0.910] | 0.88 / 0.93 / 0.85 | **0.023** |
| Claude Haiku 5.5, zero-shot | 0.878 | 0.867 [0.836, 0.896] | 0.88 / 0.90 / 0.82 | 0.051 |

**Paired bootstrap on macro-F1 (same sentences):**
- DistilBERT − TF-IDF: **+0.147**, 95% CI [0.108, 0.184]: a real gain, largest on negatives (0.68 → 0.88).
- Claude − TF-IDF: **+0.130**, 95% CI [0.086, 0.175].
- DistilBERT − Claude: **+0.017**, 95% CI [−0.018, 0.052]: **statistically tied.**

**Findings**
1. **A 66M-parameter model trained on ~2,900 labeled sentences ties a frontier LLM used zero-shot** on this task. The point estimate favors DistilBERT, but the interval includes zero, so I don't claim it is better.
2. **Its confidence is more trustworthy.** After temperature scaling (T = 1.8, fit on validation), DistilBERT's calibration error is 0.023 vs. 0.051 for Claude's self-reported confidence. Raw DistilBERT was overconfident (ECE 0.077); scaling fixed that without changing a single prediction. For routing ("send anything under 70% to a human"), that difference matters more than a point of accuracy.
3. **Costs pull in opposite directions.** DistilBERT needed labeled data and 35 minutes of CPU training, then runs locally with no per-call cost and no data leaving the machine. Claude needed no training data but used about 190 input and 32 output tokens per sentence.
4. **A bug worth recording.** In the first Claude run I capped replies at 60 tokens. Claude Haiku 5.5 sometimes reasons briefly before answering, and 69 of 632 replies (11%) hit the cap with no label, which pushed its score down to 0.826. Raising the cap to 1,024 gave 0 unreadable replies. The first run's raw replies are kept in `results/llm_cache_first_run_60tok.jsonl`. Lesson: count truncated replies before comparing models.

## Limits

- One dataset, one language, one domain (news sentences). It doesn't show how the models handle filings or earnings calls.
- Short sentences favor small models; long documents would favor the LLM's context.
- Verbalized LLM confidence and softmax probability are different kinds of numbers. ECE compares how useful each is as a routing signal, not which model "knows" more.
