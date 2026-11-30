"""Minimal Ollama client for the pipeline. Uses the native /api/chat so that `think: false` works.

    client = OllamaClient("qwen3-4b")
    reply = client.chat(rendered_prompt.messages, max_tokens=300)
    reply.text          # content with any <think> block removed
    reply.latency_s, reply.tokens_in, reply.tokens_out, reply.truncated
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
log = logging.getLogger("ollama")


class ModelError(RuntimeError):
    """Server unreachable, timeout, or an HTTP error."""


@dataclass(frozen=True)
class Reply:
    raw: str
    text: str                 # raw without <think>...</think> and without a markdown fence
    thinking: str             # content of the separate `thinking` field, if the server sent one
    latency_s: float
    tokens_in: int | None
    tokens_out: int | None
    truncated: bool           # stopped because of num_predict, so the JSON is probably cut off


def clean(raw: str) -> str:
    text = _THINK.sub("", raw).strip()
    m = _FENCE.match(text)
    return m.group(1) if m else text


class OllamaClient:
    def __init__(self, model_key: str = "qwen3-4b", num_ctx: int = 8192):
        load_dotenv(ROOT / ".env")
        cfg = yaml.safe_load((ROOT / "models" / "config.yaml").read_text())
        self.defaults = cfg["defaults"]
        self.model_key = model_key
        self.tag = cfg["models"][model_key]["ollama_tag"]
        base = os.getenv("OLLAMA_BASE_URL", cfg["serving"]["base_url"])
        self.url = base.rstrip("/").removesuffix("/v1") + "/api/chat"
        # The few-shot prompts are 1.2k to 2.5k tokens and a factsheet adds up to about 1.5k. Ollama's
        # default window may be smaller and silently cuts the start of the prompt, so we set it.
        self.num_ctx = num_ctx

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, json_mode: bool = False,
             think: bool = False) -> Reply:
        d = self.defaults
        body = {
            "model": self.tag,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": {
                "temperature": d["temperature"],
                "seed": d["seed"],
                "num_predict": max_tokens or d["max_tokens"],
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            body["format"] = "json"   # valid JSON syntax only. The schema is still checked by Pydantic.
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        start = time.perf_counter()
        log.debug("POST %s model=%s options=%s format=%s", self.url, self.tag, body["options"], body.get("format"))
        try:
            with urllib.request.urlopen(req, timeout=d["timeout_s"]) as resp:
                data = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            log.error("Ollama call failed after %.1fs: %s: %s", time.perf_counter() - start, type(exc).__name__, exc)
            raise ModelError(f"{type(exc).__name__}: {exc}. Is `ollama serve` running and is "
                             f"`{self.tag}` pulled?") from exc
        latency = time.perf_counter() - start
        msg = data.get("message", {})
        raw = msg.get("content") or ""
        return Reply(
            raw=raw,
            text=clean(raw),
            thinking=msg.get("thinking") or "",
            latency_s=round(latency, 1),
            tokens_in=data.get("prompt_eval_count"),
            tokens_out=data.get("eval_count"),
            truncated=data.get("done_reason") == "length",
        )
