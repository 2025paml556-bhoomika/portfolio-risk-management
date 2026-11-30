"""Client for the LLM gateway (OpenAI-compatible). Same `chat()` and `Reply` as `models.client.OllamaClient`,
so the pipeline and the evaluation harness do not change.

    client = GatewayClient("gpt-oss-20b")
    reply = client.chat(rendered_prompt.messages, max_tokens=300, json_mode=True)

Needs LLM_GW_KEY in .env (LLM_GW_URL is optional). Models are listed in models/gateway.yaml.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from dotenv import load_dotenv

from models.client import ModelError, Reply, clean

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "models" / "gateway.yaml"
log = logging.getLogger("gateway")


def gateway_models() -> dict:
    """{model_key: settings} from models/gateway.yaml."""
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]


class GatewayClient:
    def __init__(self, model_key: str):
        load_dotenv(ROOT / ".env")
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        if model_key not in cfg["models"]:
            raise KeyError(model_key)
        self.model_key = model_key
        m = cfg["models"][model_key]
        self.tag = m["gateway_id"]
        self.send_temperature = m.get("send_temperature", True)
        self.min_max_tokens = m.get("min_max_tokens", 0)
        self.defaults = cfg["defaults"]
        gw = cfg["gateway"]
        base = os.getenv("LLM_GW_URL", gw["base_url"])
        self.url = base.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
        self.timeout = gw["timeout_s"]
        self.retries = gw["retries"]
        self.key = os.getenv("LLM_GW_KEY")
        if not self.key:
            raise ModelError("LLM_GW_KEY is not set. Add it to .env.")

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, json_mode: bool = False,
             think: bool = False) -> Reply:
        """`think` is ignored: these are server-side reasoning models and the gateway has no switch for it."""
        body: dict = {
            "model": self.tag,
            "messages": messages,
            "seed": self.defaults["seed"],
            "max_tokens": max(max_tokens or 0, self.min_max_tokens) or 1024,
        }
        if self.send_temperature:
            body["temperature"] = self.defaults["temperature"]
        if json_mode:
            body["response_format"] = {"type": "json_object"}   # valid JSON syntax only. Pydantic checks the rest.
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})

        start = time.perf_counter()
        log.debug("POST %s model=%s max_tokens=%s json=%s", self.url, self.tag, body["max_tokens"], json_mode)
        data, last = None, ""
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                last = f"HTTP {exc.code}: {detail}"
                if exc.code not in (429, 500, 502, 503, 504):   # 400/401/403/404: retrying cannot help
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            log.warning("gateway call failed (try %d/%d): %s", attempt + 1, self.retries + 1, last)
            time.sleep(2 * (attempt + 1))
        if data is None:
            log.error("gateway call failed after %.1fs: %s", time.perf_counter() - start, last)
            raise ModelError(f"{last} (model {self.tag})")

        latency = time.perf_counter() - start
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw = msg.get("content") or ""
        usage = data.get("usage") or {}
        return Reply(
            raw=raw,
            text=clean(raw),
            thinking=msg.get("reasoning_content") or "",
            latency_s=round(latency, 1),
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
            truncated=choice.get("finish_reason") == "length",
        )
