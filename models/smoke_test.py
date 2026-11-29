"""Day 1 smoke test: one call to each model through Ollama's OpenAI-compatible API.

Usage:
    uv run python models/smoke_test.py                 # all models in models/config.yaml
    uv run python models/smoke_test.py qwen3-4b        # one model

For each model it checks: the call works, the reply is valid JSON of the expected shape,
whether <think> tags leaked, and how long it took. Output is a table plus raw replies.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

PROMPT = (
    "A holding is a large-cap equity mutual fund with no lock-in and a 100% portfolio weight. "
    "Tag the concentration risk. Reply with JSON only, in this shape: "
    '{"factor": "concentration", "level": "Low|Medium|High", "reason": "<one short sentence>"}'
)

SCHEMA = {
    "name": "factor_tag",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "factor": {"type": "string", "enum": ["concentration"]},
            "level": {"type": "string", "enum": ["Low", "Medium", "High"]},
            "reason": {"type": "string"},
        },
        "required": ["factor", "level", "reason"],
        "additionalProperties": False,
    },
}


def load_config() -> dict:
    return yaml.safe_load((ROOT / "models" / "config.yaml").read_text())


def call(client: OpenAI, cfg: dict, name: str, use_schema: bool) -> dict:
    defaults, model = cfg["defaults"], cfg["models"][name]
    params = model.get("params", {})
    kwargs: dict = {
        "model": model["ollama_tag"],
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": defaults["temperature"],
        "seed": defaults["seed"],
        "max_tokens": params.get("max_tokens", defaults["max_tokens"]),
    }
    if use_schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": SCHEMA}
    if "reasoning_effort" in params:
        kwargs["reasoning_effort"] = params["reasoning_effort"]

    start = time.perf_counter()
    resp = client.chat.completions.create(**kwargs)
    latency = time.perf_counter() - start

    msg = resp.choices[0].message
    raw = msg.content or ""
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
    leaked = "<think>" in raw
    text = THINK_RE.sub("", raw).strip()

    parsed, ok, problem = None, False, ""
    try:
        parsed = json.loads(text)
        ok = (
            isinstance(parsed, dict)
            and parsed.get("factor") == "concentration"
            and parsed.get("level") in {"Low", "Medium", "High"}
            and isinstance(parsed.get("reason"), str)
        )
        if not ok:
            problem = "valid JSON but wrong shape"
    except json.JSONDecodeError as e:
        problem = f"not JSON ({e.msg})"

    usage = resp.usage
    return {
        "latency_s": round(latency, 1),
        "tokens_in": getattr(usage, "prompt_tokens", None),
        "tokens_out": getattr(usage, "completion_tokens", None),
        "json_ok": ok,
        "think_leaked": leaked,
        "separate_reasoning_field": bool(reasoning),
        "problem": problem,
        "raw": raw,
    }


def call_native(base_url: str, cfg: dict, name: str, think: bool) -> dict:
    """Ollama native /api/chat, which supports the `think` switch (the OpenAI endpoint may not)."""
    import urllib.request

    defaults, model = cfg["defaults"], cfg["models"][name]
    native_url = base_url.removesuffix("/").removesuffix("/v1") + "/api/chat"
    body = {
        "model": model["ollama_tag"],
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "think": think,
        "options": {
            "temperature": defaults["temperature"],
            "seed": defaults["seed"],
            "num_predict": defaults["max_tokens"],
        },
    }
    start = time.perf_counter()
    req = urllib.request.Request(
        native_url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=defaults["timeout_s"]) as resp:
        data = json.loads(resp.read())
    latency = time.perf_counter() - start
    msg = data.get("message", {})
    raw = msg.get("content") or ""
    text = THINK_RE.sub("", raw).strip()

    parsed, ok, problem = None, False, ""
    try:
        parsed = json.loads(text)
        ok = isinstance(parsed, dict) and parsed.get("level") in {"Low", "Medium", "High"}
        if not ok:
            problem = "valid JSON but wrong shape"
    except json.JSONDecodeError as e:
        problem = f"not JSON ({e.msg})"
    return {
        "latency_s": round(latency, 1),
        "tokens_in": data.get("prompt_eval_count"),
        "tokens_out": data.get("eval_count"),
        "json_ok": ok,
        "think_leaked": "<think>" in raw,
        "separate_reasoning_field": bool(msg.get("thinking")),
        "problem": problem,
        "raw": raw,
    }


def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = load_config()
    base_url = os.getenv("OLLAMA_BASE_URL", cfg["serving"]["base_url"])
    api_key = os.getenv("OLLAMA_API_KEY", cfg["serving"]["api_key"])
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=cfg["defaults"]["timeout_s"])

    names = sys.argv[1:] or list(cfg["models"])
    failures = 0
    for name in names:
        if name not in cfg["models"]:
            print(f"[{name}] not in models/config.yaml")
            failures += 1
            continue
        print(f"\n=== {name} ({cfg['models'][name]['ollama_tag']}) ===")
        # (label, runner). The first two use the OpenAI-compatible endpoint, the last uses native.
        modes = [
            ("json_schema", lambda: call(client, cfg, name, True)),
            ("prompt-only", lambda: call(client, cfg, name, False)),
            ("native think=false", lambda: call_native(base_url, cfg, name, think=False)),
        ]
        for mode, run in modes:
            try:
                r = run()
            except Exception as e:  # noqa: BLE001 - we want any failure printed
                print(f"  {mode:18} ERROR: {type(e).__name__}: {e}")
                failures += 1
                continue
            flag = "OK  " if r["json_ok"] else "FAIL"
            print(
                f"  {mode:18} {flag} {r['latency_s']}s "
                f"in={r['tokens_in']} out={r['tokens_out']} "
                f"think_leaked={r['think_leaked']} reasoning_field={r['separate_reasoning_field']} "
                f"{r['problem']}"
            )
            print(f"    raw: {r['raw'][:300]!r}")
            if not r["json_ok"]:
                failures += 1
    print("\nAll good." if not failures else f"\n{failures} problem(s). See notes in models/config.yaml.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
