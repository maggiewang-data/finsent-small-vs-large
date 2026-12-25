# Results

Financial PhraseBank, 66% agreement: 4211 sentences; train 2948 / val 631 / test 632 (seed 13).
Test labels: {'negative': 77, 'neutral': 380, 'positive': 175}.

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 neg / neu / pos | ECE |
|---|---|---|---|---|
| tfidf_logreg | 0.780 [0.747, 0.812] | 0.737 [0.696, 0.778] | 0.68 / 0.84 / 0.69 | 0.046 |
| distilbert_finetuned | 0.899 [0.873, 0.921] | 0.884 [0.853, 0.910] | 0.88 / 0.93 / 0.85 | 0.023 |
| claude-haiku-5-5_0shot | 0.878 [0.851, 0.903] | 0.867 [0.836, 0.896] | 0.88 / 0.90 / 0.82 | 0.051 |

## Paired comparisons (macro-F1, same test sentences)

- tfidf_logreg minus distilbert_finetuned: -0.147, 95% CI [-0.184, -0.108]
- tfidf_logreg minus claude-haiku-5-5_0shot: -0.130, 95% CI [-0.175, -0.086]
- distilbert_finetuned minus claude-haiku-5-5_0shot: +0.017, 95% CI [-0.018, 0.052]

## Cost and speed

- **tfidf_logreg**: train_seconds: 1.85, seconds_per_1k_sentences: 0.042
- **distilbert_finetuned**: train_seconds: 2099.0, seconds_per_1k_sentences: 30.648, device: cpu, temperature: 1.8, ece_before_temperature: 0.07707514619556959
- **claude-haiku-5-5_0shot**: mean_latency_s: 0.529, input_tokens_per_1k: 191658, output_tokens_per_1k: 32184, unparsed_replies: 0, hit_max_tokens: 0

Confusion matrices (rows = true, cols = predicted; order neg/neu/pos) are in metrics.json.
