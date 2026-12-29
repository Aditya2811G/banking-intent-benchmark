"""Approach 4: ask a hosted LLM, with no training at all.

zero-shot = instructions + the list of 77 intents
few-shot  = the same, plus one solved example per intent from the training split

Each answer is saved the moment it arrives, so a run stopped by a daily limit
continues where it left off when you run the same command again.
"""
import json
import os
import re
import time

import pandas as pd

from src.config_loader import ROOT
from src.data_loader import api_subset, load_splits
from src.metrics import REPORTS, save_run

KEY_NAMES = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
MAX_WAIT_SECONDS = 120


def build_system_prompt(labels, train=None, seed=42) -> str:
    lines = [
        "You classify banking customer queries into exactly one intent.",
        "Reply with one intent name copied exactly from the list. No other text.",
        "", "Intents:", *labels,
    ]
    if train is not None:
        examples = train.groupby("category").sample(1, random_state=seed)
        lines += ["", "Examples:"]
        lines += [f"Query: {t}\nIntent: {c}" for t, c in zip(examples["text"], examples["category"])]
    return "\n".join(lines)


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_answer(text, labels) -> str:
    """Accept harmless formatting differences; anything else is INVALID (counted wrong)."""
    lookup = {_normal(name): name for name in labels}
    answer = _normal(text or "")
    return lookup.get(answer.removeprefix("intent_"), lookup.get(answer, "INVALID"))


def load_env_file() -> None:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def make_client(provider: str):
    load_env_file()
    key = os.environ.get(KEY_NAMES[provider])
    if not key:
        raise SystemExit(f"{KEY_NAMES[provider]} is not set. Put it in the .env file.")
    # Retries are off inside the SDKs: hidden waiting would corrupt our latency numbers.
    if provider == "groq":
        from groq import Groq
        return Groq(api_key=key, max_retries=0, timeout=60)
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)))


def ask(provider, client, c, system, query):
    """One API call -> (answer text, input tokens, output tokens incl. thinking)."""
    if provider == "groq":
        extra = {"reasoning_effort": c["reasoning_effort"]} if c.get("reasoning_effort") else {}
        r = client.chat.completions.create(
            model=c["model_id"], temperature=c["temperature"],
            max_completion_tokens=c["max_output_tokens"],
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": f"Query: {query}\nIntent:"}], **extra)
        return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens
    from google.genai import types
    thinking = (types.ThinkingConfig(thinking_level=c["thinking_level"])
                if c.get("thinking_level") else None)
    r = client.models.generate_content(
        model=c["model_id"], contents=f"Query: {query}\nIntent:",
        config=types.GenerateContentConfig(
            system_instruction=system, temperature=c["temperature"],
            max_output_tokens=c["max_output_tokens"], thinking_config=thinking))
    u = r.usage_metadata
    return r.text, u.prompt_token_count or 0, (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)


def _status(error):
    return getattr(error, "status_code", None) or getattr(error, "code", None)


def _wait_seconds(error) -> float:
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        found = re.search(r"retry(?:Delay| in)\D{0,6}([\d.]+)\s*s", str(error))
        return float(found.group(1)) if found else 60.0


def ask_with_retry(call, sleep=time.sleep):
    """Return (result, latency_ms) of the successful try, or None if the limit is long."""
    for attempt in range(5):
        start = time.perf_counter()
        try:
            result = call()
            return result, (time.perf_counter() - start) * 1000
        except Exception as error:
            status = _status(error)
            if not (status == 429 or (isinstance(status, int) and status >= 500)):
                raise
            wait = _wait_seconds(error) if status == 429 else 15.0
            print(f"  HTTP {status}: {str(error)[:200]}")
            if wait > MAX_WAIT_SECONDS:
                return None
            print(f"  waiting {wait:.0f}s (try {attempt + 1} of 5)")
            sleep(wait + 1)
    return None


def list_models(provider: str) -> None:
    client = make_client(provider)
    names = ([m.id for m in client.models.list().data] if provider == "groq"
             else [m.name for m in client.models.list()])
    print("\n".join(sorted(names)))


def run(cfg, provider, mode, limit=None, client=None, sleep=time.sleep) -> None:
    c = cfg["llm"][provider]
    train, _, test, labels = load_splits(cfg)
    system = build_system_prompt(labels, train if mode == "few" else None, cfg["seed"])
    rows = [int(i) for i in api_subset(test, cfg)]
    client = client or make_client(provider)

    name = f"{provider}_{mode}"
    # What was asked must be identical for every saved answer.
    fingerprint = {"settings": {k: v for k, v in c.items() if k != "requests_per_minute"},
                   "system": system}
    REPORTS.mkdir(exist_ok=True)
    cache, prompt_file = REPORTS / f"{name}_raw.jsonl", REPORTS / f"{name}_prompt.json"
    if cache.exists():
        if json.loads(prompt_file.read_text(encoding="utf-8")) != fingerprint:
            raise SystemExit(f"Model or prompt changed since {cache.name} was started. "
                             "Delete that file to start this run again.")
    else:
        prompt_file.write_text(json.dumps(fingerprint, indent=1), encoding="utf-8")
    done = ([json.loads(x) for x in cache.read_text(encoding="utf-8").splitlines()]
            if cache.exists() else [])
    have = {d["test_row"] for d in done}
    todo = [i for i in rows if i not in have][:limit]
    print(f"{name}: {len(have)} answers saved, {len(todo)} to ask now")

    gap, last = 60 / c["requests_per_minute"], None
    for k, i in enumerate(todo, 1):
        if last is not None:
            sleep(max(0.0, gap - (time.monotonic() - last)))
        last = time.monotonic()
        query = test["text"].iloc[i]
        got = ask_with_retry(lambda: ask(provider, client, c, system, query), sleep)
        if got is None:
            print("Stopped by an API limit. Your answers are saved: "
                  "run the same command again later (daily limits reset within 24 hours).")
            break
        (text, tok_in, tok_out), ms = got
        record = {"test_row": i, "query": query, "gold": test["category"].iloc[i],
                  "raw": text, "pred": parse_answer(text, labels), "latency_ms": ms,
                  "input_tokens": tok_in, "output_tokens": tok_out}
        with open(cache, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.append(record)
        mark = "ok " if record["pred"] == record["gold"] else "MISS"
        print(f"  {k}/{len(todo)} {mark} {ms:.0f} ms  gold={record['gold']}  answer={text!r}")

    wanted = set(rows)
    done = [d for d in done if d["test_row"] in wanted]
    if not done:
        return
    df = pd.DataFrame(done)[["test_row", "gold", "pred", "latency_ms", "input_tokens", "output_tokens"]]
    save_run(name, df, {
        "label": f"{c['model_id'].split('/')[-1]} ({mode}-shot)",
        "approach": "prompting", "model_id": c["model_id"], "settings": fingerprint["settings"],
        "planned_queries": len(rows), "hardware": "hosted API", "price_key": provider,
    })
