# Choosing a model for banking intent classification

**Problem.** A bank's support system must send each message ("my card still hasn't arrived") to one of 77 intents. A wrong route costs the customer time, a slow one makes the chat feel broken, and every query costs money. I compared three trained approaches on the same test data; a fourth, prompted LLM APIs, is built but not yet run.

**Method.** The data is Banking77: 9,002 training, 1,001 validation and 3,080 test queries. The models are TF-IDF with logistic regression; DistilBERT with every weight fine-tuned; and Qwen3-0.6B with LoRA, which trains 0.8% of its weights. Settings were chosen on validation data only. Latency is per single query. Cost uses cloud list prices.

**Results.**

<!-- RESULTS:START -->
| Approach | Test queries | Accuracy (95% range) | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 queries | Ran on |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 3,080 | 88.4% (87.3% to 89.5%) | 0.885 | 3.3 ms | 4.9 ms | $0.000040 | CPU, 2 cores (Linux) |
| DistilBERT (fine-tuned) | 3,080 | 92.7% (91.8% to 93.6%) | 0.927 | 6.4 ms | 10.0 ms | $0.0010 | Tesla T4 |
| Qwen3-0.6B (LoRA) | 3,080 | 93.2% (92.3% to 94.0%) | 0.932 | 58.4 ms | 82.3 ms | $0.0091 | Tesla T4 |

**In progress.** LLM API or model runs not finished yet: groq_zero, groq_few, gemini_zero, gemini_few.
<!-- RESULTS:END -->

![Accuracy vs latency](reports/accuracy_vs_latency.png)

**What I would choose for production: fine-tuned DistilBERT.** I set this rule before running the neural models: drop any model with p95 latency above 300 ms, take the highest macro-F1, but prefer a cheaper model if it is within 1 point.

- All three models pass the latency limit. Qwen3 with LoRA has the highest macro-F1 (0.932).
- DistilBERT (0.927) is 0.5 points behind, about 9 times faster and about 9 times cheaper per query. The accuracy gap is 15 of 3,080 queries and could be chance (p = 0.30).
- The baseline is cheapest, but at 0.885 it is outside the 1-point margin. Compared with it, DistilBERT makes 132 fewer mistakes on the test set.

**What I would watch.** DistilBERT's weakest intents are easily confused ones, such as `pending_transfer` (F1 0.81) and `card_arrival` (F1 0.83). I would send low-confidence messages to a person. The cost assumes a GPU that is always busy; at low traffic I would first test DistilBERT on a CPU.

**Limits.** One training seed, English only, and latency measured on a shared Colab machine. Next step: run Gemini and gpt-oss-20b on a fixed random subset of 100 test queries.
