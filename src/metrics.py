"""Metrics, cost and the one format in which every model saves its results."""
import json
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config_loader import ROOT

REPORTS = ROOT / "reports"


def wilson_interval(correct: int, n: int, z: float = 1.96):
    """95% range for an accuracy measured on n queries. Small n -> wide range."""
    p = correct / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def score(df: pd.DataFrame) -> dict:
    """df has gold, pred, latency_ms. pred may be 'INVALID' for LLM answers."""
    gold, pred = df["gold"], df["pred"]
    low, high = wilson_interval(int((gold == pred).sum()), len(df))
    # Average F1 over the intents that occur in these rows; on the full test set that is all 77.
    return {
        "n": len(df),
        "accuracy": accuracy_score(gold, pred),
        "acc_low": low,
        "acc_high": high,
        "macro_f1": f1_score(gold, pred, labels=sorted(gold.unique()),
                             average="macro", zero_division=0),
        "p50_ms": float(np.percentile(df["latency_ms"], 50)),
        "p95_ms": float(np.percentile(df["latency_ms"], 95)),
        "mean_ms": float(df["latency_ms"].mean()),
        "invalid": int((pred == "INVALID").sum()),
    }


def token_cost_per_1000(mean_in: float, mean_out: float, price: dict) -> float:
    per_query = (mean_in * price["input_per_million"]
                 + mean_out * price["output_per_million"]) / 1e6
    return per_query * 1000


def machine_cost_per_1000(mean_ms: float, per_hour: float) -> float:
    """Best case: the machine is busy all the time, answering one query at a time."""
    return mean_ms / 1000 * 1000 / 3600 * per_hour


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "torch", "transformers",
                "peft", "accelerate", "groq", "google-genai"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def save_run(name: str, rows: pd.DataFrame, meta: dict) -> None:
    """rows: test_row, gold, pred, latency_ms (+ token counts for APIs)."""
    REPORTS.mkdir(exist_ok=True)
    rows.to_csv(REPORTS / f"{name}_predictions.csv", index=False)
    meta = {**meta, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": _versions()}
    (REPORTS / f"{name}_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    s = score(rows)
    print(f"[{name}] n={s['n']}  accuracy={s['accuracy']:.4f}  macro-F1={s['macro_f1']:.4f}  "
          f"p50={s['p50_ms']:.2f} ms  p95={s['p95_ms']:.2f} ms")
