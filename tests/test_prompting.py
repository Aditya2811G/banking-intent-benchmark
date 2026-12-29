"""Runs the real Groq and Gemini SDKs against a fake server on this computer."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import prompting
from src.config_loader import load_config


@pytest.fixture
def server():
    state = {"plan": [], "bodies": []}  # plan: (status, headers) for upcoming calls; then 200

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["bodies"].append(body)
            status, headers = state["plan"].pop(0) if state["plan"] else (200, {})
            if status != 200:
                out = {"error": {"code": status, "message": "limit", "status": "RESOURCE_EXHAUSTED"}}
            elif "generateContent" in self.path:
                out = {"candidates": [{"content": {"role": "model", "parts": [{"text": "card_arrival"}]},
                                       "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 4,
                                         "thoughtsTokenCount": 6}}
            else:
                out = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                       "choices": [{"index": 0, "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "card_arrival"}}],
                       "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}}
            data = json.dumps(out).encode()
            self.send_response(status)
            for k, v in {"Content-Type": "application/json", "Content-Length": len(data), **headers}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()


def client_for(provider, url):
    if provider == "groq":
        from groq import Groq
        return Groq(api_key="test", base_url=url, max_retries=0)
    from google import genai
    from google.genai import types
    return genai.Client(api_key="test", http_options=types.HttpOptions(
        base_url=url, retry_options=types.HttpRetryOptions(attempts=1)))


def config():
    cfg = load_config()
    cfg["data"]["api_subset_size"] = 6
    return cfg


def saved(folder, name):
    return [json.loads(x) for x in (folder / f"{name}_raw.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_waits_on_short_limit_then_resumes_after_daily_limit(provider, tiny, server):
    waits, client = [], client_for(provider, server["url"])
    # call 1 ok, call 2 rate-limited for 7 s then ok, call 3 hits a daily limit
    server["plan"] = [(200, {}), (429, {"retry-after": 7}), (200, {}), (429, {"retry-after": 9000})]
    prompting.run(config(), provider, "zero", client=client, sleep=waits.append)
    assert 8 in waits
    assert len(saved(tiny, f"{provider}_zero")) == 2

    prompting.run(config(), provider, "zero", client=client, sleep=waits.append)
    rows = saved(tiny, f"{provider}_zero")
    assert len(rows) == 6 and len({r["test_row"] for r in rows}) == 6
    assert rows[0]["pred"] == "card_arrival"
    assert (rows[0]["input_tokens"], rows[0]["output_tokens"]) == (50, 10)  # thinking is counted

    n = len(server["bodies"])
    prompting.run(config(), provider, "zero", client=client, sleep=waits.append)
    assert len(server["bodies"]) == n  # finished runs make no more calls


def test_refuses_to_mix_two_models_in_one_result(tiny, server):
    cfg, client = config(), client_for("groq", server["url"])
    prompting.run(cfg, "groq", "few", limit=1, client=client, sleep=lambda s: None)
    cfg["llm"]["groq"]["model_id"] = "another-model"
    with pytest.raises(SystemExit):
        prompting.run(cfg, "groq", "few", client=client, sleep=lambda s: None)


def test_bad_key_fails_immediately(tiny, server):
    server["plan"] = [(401, {})]
    with pytest.raises(Exception):
        prompting.run(config(), "groq", "zero", client=client_for("groq", server["url"]))
    assert len(server["bodies"]) == 1
