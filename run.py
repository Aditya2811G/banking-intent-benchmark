"""Command line for the benchmark. Run `python run.py --help`."""
import argparse
import subprocess
import sys

from src.config_loader import load_config


def main() -> None:
    p = argparse.ArgumentParser(description="Banking Intent Benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data", help="download and check the dataset")
    sub.add_parser("baseline", help="TF-IDF + Logistic Regression (CPU)")
    for kind in ("distilbert", "lora"):
        s = sub.add_parser(kind, help=f"train and test {kind} (needs a GPU)")
        s.add_argument("--allow-cpu", action="store_true")
    s = sub.add_parser("models", help="list the models your API key can use")
    s.add_argument("provider", choices=["groq", "gemini"])
    s = sub.add_parser("llm", help="prompt a hosted LLM; safe to stop and re-run")
    s.add_argument("provider", choices=["groq", "gemini"])
    s.add_argument("mode", choices=["zero", "few"])
    s.add_argument("--limit", type=int, help="ask at most this many queries now")
    sub.add_parser("report", help="update the table, chart, README and CV bullets")
    sub.add_parser("test", help="run the automated tests")
    a = p.parse_args()
    cfg = load_config()

    if a.cmd == "data":
        from src.data_loader import describe
        describe(cfg)
    elif a.cmd == "baseline":
        from src.baseline import run
        run(cfg)
    elif a.cmd in ("distilbert", "lora"):
        from src.finetune import run
        run(a.cmd, cfg, a.allow_cpu)
    elif a.cmd == "models":
        from src.prompting import list_models
        list_models(a.provider)
    elif a.cmd == "llm":
        from src.prompting import run
        run(cfg, a.provider, a.mode, a.limit)
    elif a.cmd == "report":
        from src.report import run
        run(cfg)
    elif a.cmd == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"]))


if __name__ == "__main__":
    main()
