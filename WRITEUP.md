# Choosing a model for banking intent classification

**Problem.** A bank's support system must send each message ("my card still hasn't arrived") to one of 77 intents. A wrong route costs the customer time, a slow one makes the chat feel broken, and every query costs money. I compared four approaches on the same test data.

**Method.** The data is Banking77: 9,002 training, 1,001 validation and 3,080 test queries. The models are TF-IDF with logistic regression; DistilBERT with every weight fine-tuned; Qwen3-0.6B with LoRA; and gpt-oss-20b (Groq) and Gemini Flash-Lite, prompted with zero examples and with one example per intent. Settings were chosen on validation data only. Latency is per single query. Cost uses list prices, not free tiers.

**Results.**

<!-- RESULTS:START -->
| Approach | Test queries | Accuracy (95% range) | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 queries | Ran on |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 3,080 | 88.4% (87.3% to 89.5%) | 0.885 | 3.3 ms | 4.9 ms | $0.000040 | CPU, 2 cores (Linux) |
| distilbert-base-uncased (fine-tuned) | 3,080 | 92.7% (91.8% to 93.6%) | 0.927 | 6.4 ms | 10.0 ms | $0.0010 | Tesla T4 |
| Qwen3-0.6B (LoRA) | 3,080 | 93.2% (92.3% to 94.0%) | 0.932 | 58.4 ms | 82.3 ms | $0.0091 | Tesla T4 |

**Incomplete.** Still to run: groq_zero, groq_few, gemini_zero, gemini_few.
<!-- RESULTS:END -->

![Accuracy vs latency](reports/accuracy_vs_latency.png)

**What I would choose for production.** TO WRITE after all runs finish. The rule I set before running the neural and API models:

1. Drop any model whose p95 latency is above 300 ms.
2. Of the rest, take the highest macro-F1.
3. If a cheaper model is within 1 percentage point of it, take the cheaper one.

**Limits.** The API models were scored on a small random subset, so their accuracy has a wide range. Training used one seed.
