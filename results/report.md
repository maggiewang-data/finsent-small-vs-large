# Results

Financial PhraseBank, 66% agreement: 4211 sentences; train 2948 / val 631 / test 632 (seed 13).
Test labels: {'negative': 77, 'neutral': 380, 'positive': 175}.

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 neg / neu / pos | ECE |
|---|---|---|---|---|
| tfidf_logreg | 0.780 [0.747, 0.812] | 0.737 [0.696, 0.778] | 0.68 / 0.84 / 0.69 | 0.046 |
| distilbert_finetuned | 0.899 [0.873, 0.921] | 0.884 [0.853, 0.910] | 0.88 / 0.93 / 0.85 | 0.023 |
| claude-haiku-5-5_0shot | 0.851 [0.824, 0.878] | 0.826 [0.791, 0.859] | 0.83 / 0.89 / 0.76 | 0.060 |

## Paired comparisons (macro-F1, same test sentences)

- tfidf_logreg minus distilbert_finetuned: -0.147, 95% CI [-0.184, -0.108]
- tfidf_logreg minus claude-haiku-5-5_0shot: -0.089, 95% CI [-0.134, -0.044]
- distilbert_finetuned minus claude-haiku-5-5_0shot: +0.058, 95% CI [0.019, 0.096]

## Cost and speed

- **tfidf_logreg**: train_seconds: 2.02, seconds_per_1k_sentences: 0.075
- **distilbert_finetuned**: train_seconds: 2099.0, seconds_per_1k_sentences: 30.648, device: cpu, temperature: 1.8, ece_before_temperature: 0.07707514619556959
- **claude-haiku-5-5_0shot**: mean_latency_s: 0.507, input_tokens_per_1k: 191658, output_tokens_per_1k: 23570, unparsed_replies: 69

Confusion matrices (rows = true, cols = predicted; order neg/neu/pos) are in metrics.json.
