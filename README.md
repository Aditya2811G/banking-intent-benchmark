# Banking Intent Benchmark

Which model should route a bank customer's message to the right one of 77 intents: a classic ML model, a fine-tuned transformer, a LoRA-tuned small LLM, or a prompted LLM API? This repo compares them on [Banking77](https://huggingface.co/datasets/PolyAI/banking77) for accuracy, macro-F1, latency and cost.

**Finding so far:** fine-tuned DistilBERT is my pick. It is within 0.5 points of the LoRA-tuned LLM's accuracy (a gap that could be chance) at about one ninth of the latency. The prompted LLM APIs are implemented and tested, but their results are still to come. See the [one-page write-up](WRITEUP.md).

## Results

<!-- RESULTS:START -->
| Approach | Test queries | Accuracy (95% range) | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 queries | Ran on |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 3,080 | 88.4% (87.3% to 89.5%) | 0.885 | 3.3 ms | 4.9 ms | $0.000040 | CPU, 2 cores (Linux) |
| DistilBERT (fine-tuned) | 3,080 | 92.7% (91.8% to 93.6%) | 0.927 | 6.4 ms | 10.0 ms | $0.0010 | Tesla T4 |
| Qwen3-0.6B (LoRA) | 3,080 | 93.2% (92.3% to 94.0%) | 0.932 | 58.4 ms | 82.3 ms | $0.0091 | Tesla T4 |

**In progress.** LLM API or model runs not finished yet: groq_zero, groq_few, gemini_zero, gemini_few.
<!-- RESULTS:END -->

![Accuracy vs latency](reports/accuracy_vs_latency.png)

### Same queries for every model

The API models only see a random subset, so this table scores every model on exactly those queries.

<!-- SUBSET:START -->
_Not available yet: no API model has been run._
<!-- SUBSET:END -->

## What is compared

| # | Approach | What learns |
|---|---|---|
| 1 | TF-IDF + Logistic Regression | One weight per word or word pair, per intent |
| 2 | DistilBERT, fine-tuned | All weights of a small pretrained transformer |
| 3 | Qwen3-0.6B with LoRA | Small added matrices and a new output layer; the original weights are frozen |
| 4 | gpt-oss-20b (Groq) and Gemini Flash-Lite, zero-shot and few-shot (_results pending_) | Nothing; the instructions are in the prompt |

Groq [ended free and developer access to its Llama chat models](https://console.groq.com/docs/deprecations) in August 2026, so this project uses gpt-oss-20b, the replacement Groq recommends for Llama 3.1 8B.

## Reproduce

**In the browser (everything):** open `notebooks/banking_intent_colab.ipynb` in Google Colab, choose a T4 GPU and run the cells in order. The API steps read `GROQ_API_KEY` and `GEMINI_API_KEY` from Colab's Secrets panel.

**On your own machine:** on Windows, double-click `START.bat`. By hand (Python 3.10 to 3.13; fine-tuning needs a GPU and the packages in `requirements-colab.txt`):

```bash
pip install -r requirements.txt
python run.py test
python run.py baseline
python run.py distilbert        # GPU
python run.py lora              # GPU
python run.py llm groq zero     # keys go in .env, see .env.example
python run.py llm groq few
python run.py llm gemini zero
python run.py llm gemini few
python run.py report            # rebuilds the tables and the chart above
```

Each API answer is saved as it arrives. If a daily limit stops a run, run the same command again the next day.

## Method

- **Data:** the authors' original files, pinned by checksum. 10,003 training queries (9,002 train, 1,001 validation) and 3,080 test queries, 40 per intent.
- **Choosing settings:** only the validation split is used. The test split is scored once per final model.
- **Seed:** 42 for the split, the API subset, the few-shot examples and training.
- **Latency:** one query at a time, including text processing. API latency also includes the network trip from the machine that ran it.
- **Invalid answers:** an LLM reply that is not one of the 77 names counts as wrong.
- **Versions:** each `reports/*_run.json` records the library versions, model and hardware used.

### Cost calculation

Self-hosted: mean latency x hourly machine price. API: average tokens x list price. Free tiers are ignored because production traffic would not be free.

<!-- COST:START -->
- **TF-IDF + Logistic Regression**: 3.48 ms mean x 1000 queries / 3,600,000 ms per hour x $0.0416/h (AWS t3.medium (2 vCPU), us-east-1 on-demand) = $0.000040. Price: [source](https://www.doit.com/compute/spot/us-east-1/t3.medium), read 2026-12-28.
- **DistilBERT (fine-tuned)**: 6.99 ms mean x 1000 queries / 3,600,000 ms per hour x $0.526/h (AWS g4dn.xlarge (1x T4), us-east-1 on-demand) = $0.0010. Price: [source](https://www.doit.com/compute/spot/us-east-1/g4dn.xlarge), read 2026-12-28.
- **Qwen3-0.6B (LoRA)**: 62.49 ms mean x 1000 queries / 3,600,000 ms per hour x $0.526/h (AWS g4dn.xlarge (1x T4), us-east-1 on-demand) = $0.0091. Price: [source](https://www.doit.com/compute/spot/us-east-1/g4dn.xlarge), read 2026-12-28.
<!-- COST:END -->

## Limitations

- API models are tested on a small random subset because of free-tier limits. Compare the 95% ranges, not just the percentages.
- Self-hosted cost assumes a machine that is busy all the time. A mostly idle GPU costs far more per query.
- Self-hosted cost also assumes the priced cloud machine is as fast as the one that ran the test.
- API latency was measured on free tiers over a home or Colab connection, so production latency may differ.
- DistilBERT and Qwen3 disagree in accuracy by 15 of 3,080 queries, which is not statistically significant (exact McNemar test, p = 0.30).
- One training seed. A different seed can move accuracy slightly, and GPU runs are not bit-for-bit repeatable.
- Banking77 is English only, single-intent, and contains some debatable labels. 6 of the 3,080 test queries also appear in the training file.
- LLM providers may have seen Banking77 during training.
