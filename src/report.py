"""Build the results table, chart and CV bullets from the saved predictions only."""
import json
import math
import re

import pandas as pd

from src.config_loader import ROOT
from src.metrics import REPORTS, machine_cost_per_1000, score, token_cost_per_1000

ORDER = ["baseline", "distilbert", "lora", "groq_zero", "groq_few", "gemini_zero", "gemini_few"]


def load_runs(cfg) -> list:
    runs = []
    for name in ORDER:
        path = REPORTS / f"{name}_run.json"
        if not path.exists():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        df = pd.read_csv(REPORTS / f"{name}_predictions.csv")
        meta["label"] = meta["label"].replace("distilbert-base-uncased", "DistilBERT")
        s, price = score(df), cfg["prices"][meta["price_key"]]
        if meta["approach"] == "prompting":
            tin, tout = df["input_tokens"].mean(), df["output_tokens"].mean()
            cost = token_cost_per_1000(tin, tout, price)
            how = (f"({tin:.0f} input tokens x ${price['input_per_million']}/M + {tout:.0f} output "
                   f"tokens x ${price['output_per_million']}/M) x 1000 = {_money(cost)}")
        else:
            cost = machine_cost_per_1000(s["mean_ms"], price["per_hour"])
            how = (f"{s['mean_ms']:.2f} ms mean x 1000 queries / 3,600,000 ms per hour x "
                   f"${price['per_hour']}/h ({price['machine']}) = {_money(cost)}")
        runs.append({"name": name, "meta": meta, "df": df, "cost": cost, "how": how,
                     "price": price, **s})
    return runs


def _money(x):
    if x >= 0.01 or x <= 0:
        return f"${x:.3f}"
    return f"${x:.{1 - math.floor(math.log10(x))}f}"  # small values: two significant digits


def results_table(runs) -> str:
    out = ["| Approach | Test queries | Accuracy (95% range) | Macro-F1 | p50 latency | p95 latency | Cost / 1,000 queries | Ran on |",
           "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f1 = f"{r['macro_f1']:.3f}" + ("*" if r["n"] < 1000 else "")
        out.append(f"| {r['meta']['label']} | {r['n']:,} | {r['accuracy']:.1%} "
                   f"({r['acc_low']:.1%} to {r['acc_high']:.1%}) | {f1} | {r['p50_ms']:.1f} ms | "
                   f"{r['p95_ms']:.1f} ms | {_money(r['cost'])} | {r['meta']['hardware']} |")
    if any(r["n"] < 1000 for r in runs):
        out += ["", "\\* API models were tested on a fixed random subset. Macro-F1 there is averaged only over "
                "the intents present in the subset, with one or two queries each, so treat it as rough."]
    return "\n".join(out)


def subset_table(runs) -> str:
    """Every model on exactly the same queries: those answered by all API runs."""
    api = [r for r in runs if r["meta"]["approach"] == "prompting"]
    if not api:
        return "_Not available yet: no API model has been run._"
    common = set.intersection(*(set(r["df"]["test_row"]) for r in api))
    if not common:
        return "_The API runs do not share any queries yet._"
    out = [f"Same {len(common)} queries for every model:", "",
           "| Approach | Correct | Accuracy (95% range) | Invalid answers |", "|---|---|---|---|"]
    for r in runs:
        s = score(r["df"][r["df"]["test_row"].isin(common)])
        out.append(f"| {r['meta']['label']} | {round(s['accuracy'] * s['n'])}/{s['n']} | {s['accuracy']:.1%} "
                   f"({s['acc_low']:.1%} to {s['acc_high']:.1%}) | {s['invalid']} |")
    return "\n".join(out)


def cost_notes(runs) -> str:
    out = [f"- **{r['meta']['label']}**: {r['how']}. Price: [source]({r['price']['source']}), "
           f"read {r['price']['date']}." for r in runs]
    return "\n".join(out)


def chart(runs, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    groups = [("Self-hosted", "#257de0", "o", [r for r in runs if r["meta"]["approach"] != "prompting"]),
              ("Hosted API", "#f47230", "D", [r for r in runs if r["meta"]["approach"] == "prompting"])]
    for label, color, marker, items in groups:
        if items:
            acc = [r["accuracy"] for r in items]
            ax.errorbar([r["p50_ms"] for r in items], acc,
                        yerr=[[r["accuracy"] - r["acc_low"] for r in items],
                              [r["acc_high"] - r["accuracy"] for r in items]],
                        fmt=marker, ms=9, color=color, ecolor=color, elinewidth=1.5, capsize=3,
                        mec="white", mew=1.5, label=label, zorder=3)
    ax.set_xscale("log")
    xs = [r["p50_ms"] for r in runs]
    ax.set_xlim(min(xs) / 2, max(xs) * (18 if groups[1][3] else 4))
    low = min(r["acc_low"] for r in runs)
    ax.set_ylim(max(0, low - 0.04), 1.0)
    # API points sit close together, so their labels form one spaced column with leader lines.
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for _, _, _, items in groups:
        api = bool(items) and items[0]["meta"]["approach"] == "prompting"
        previous = -1.0
        for r in sorted(items, key=lambda r: r["accuracy"]):
            y = max(r["accuracy"], previous + 0.05 * span) if api else r["accuracy"]
            previous = y
            x = max(i["p50_ms"] for i in items) * 1.5 if api else r["p50_ms"] * 1.16
            # Self-hosted: the most accurate model is labelled above its point, others below.
            shift = (0.03 if r is max(items, key=lambda i: i["accuracy"]) else -0.03) * span
            ax.annotate(f"{r['meta']['label']}, {r['accuracy']:.1%}", (r["p50_ms"], r["accuracy"]),
                        xytext=(x, y + (0 if api else shift)), va="center",
                        fontsize=9, color="#191919",
                        arrowprops={"arrowstyle": "-", "color": "#9c9c9c", "lw": 0.8} if api else None)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Median latency per query, ms (log scale; left is faster)")
    ax.set_ylabel("Test accuracy (bars: 95% range)")
    ax.set_title("Banking77: accuracy vs latency", loc="left", fontsize=13, fontweight="bold")
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if all(g[3] for g in groups):
        ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cv_bullets(runs) -> list:
    """Two bullets, once the three trained models are complete. Numbers come from the files."""
    by = {r["name"]: r for r in runs}
    api = [r for r in runs if r["meta"]["approach"] == "prompting"
           and r["n"] == r["meta"]["planned_queries"]]
    if not {"baseline", "distilbert", "lora"} <= set(by):
        return []
    d, lo, b = by["distilbert"], by["lora"], by["baseline"]
    top = max((d, lo), key=lambda r: r["macro_f1"])
    second = (f"Benchmarked accuracy, latency & cost; chose DistilBERT: {lo['p50_ms'] / d['p50_ms']:.0f}x faster than "
              f"LoRA LLM, {100 * (lo['accuracy'] - d['accuracy']):.1f} pts less accurate")
    if len(api) == 4:
        second = (f"Benchmarked 7 setups on accuracy, latency, cost; DistilBERT p50 {d['p50_ms']:.0f} ms "
                  f"vs {min(r['p50_ms'] for r in api):.0f} ms for fastest LLM API")
    return [
        f"Fine-tuned DistilBERT & {lo['meta']['model_id'].split('/')[-1]} (LoRA) in PyTorch: "
        f"{top['accuracy']:.1%} acc on Banking77 vs {b['accuracy']:.1%} baseline",
        second,
    ]


def _fill(path, blocks) -> None:
    text = path.read_text(encoding="utf-8")
    for key, body in blocks.items():
        text = re.sub(rf"(<!-- {key}:START -->).*?(<!-- {key}:END -->)",
                      lambda m: f"{m[1]}\n{body}\n{m[2]}", text, flags=re.S)
    path.write_text(text, encoding="utf-8")


def run(cfg) -> None:
    runs = load_runs(cfg)
    if not runs:
        raise SystemExit("No results yet. Start with: python run.py baseline")
    missing = [n for n in ORDER if n not in {r["name"] for r in runs}]
    partial = [f"{r['name']} ({r['n']}/{r['meta']['planned_queries']})" for r in runs
               if r["n"] < r["meta"].get("planned_queries", 0)]
    todo = ("\n\n**In progress.** LLM API or model runs not finished yet: " + ", ".join(missing + partial) + "."
            if missing or partial else "")
    table = results_table(runs)
    chart(runs, REPORTS / "accuracy_vs_latency.png")
    blocks = {"RESULTS": table + todo, "SUBSET": subset_table(runs), "COST": cost_notes(runs)}
    for name in ("README.md", "WRITEUP.md"):
        _fill(ROOT / name, blocks)
    print(table + todo.replace("**", ""))
    print("\n" + subset_table(runs))
    bullets = cv_bullets(runs)
    print("\nCV BULLETS")
    if not bullets:
        print("  Available once baseline, distilbert and lora are complete.")
    for b in bullets:
        print(f"  - {b}   [{len(b)} characters]")
    print("\nUpdated README.md, WRITEUP.md and reports/accuracy_vs_latency.png")
