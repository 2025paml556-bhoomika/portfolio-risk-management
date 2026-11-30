"""Logging for the whole app: one setup function, one request id on every line.

    from logging_setup import setup_logging, new_request_id
    setup_logging()                 # console (INFO) + logs/app.log (DEBUG, rotating). Safe to call twice.

Follow one request from the browser to the model and back:

    grep "\\[a1b2c3d4\\]" logs/app.log

What each level holds:
  INFO   the story: request in, per-holding steps, verdicts, overall result, latency. Also goes to the console.
  DEBUG  the evidence: the full prompt messages sent to the model, the raw reply, validation detail.
         Only goes to the file, because one request can write 100 KB.

Environment: LOG_DIR (default ./logs), LOG_LEVEL (console level, default INFO), LOG_FILE_LEVEL (default DEBUG).

The request id is a contextvar. The API endpoint runs in a worker thread and the pipeline runs in that same
thread, so every log call below it carries the id without passing it around.
"""

from __future__ import annotations

import contextvars
import logging
import os
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_FORMAT = "%(asctime)s %(levelname)-5s [%(request_id)s] %(name)s: %(message)s"
_MARK = "_pra_handler"


def new_request_id() -> str:
    """Start a new request: 8 hex characters, set for the current context, and returned for the response header."""
    rid = uuid.uuid4().hex[:8]
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    return _request_id.get()


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


def setup_logging() -> Path:
    """Attach the console and file handlers to the root logger once. Returns the log file path."""
    log_dir = Path(os.getenv("LOG_DIR", ROOT / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "app.log"

    root = logging.getLogger()
    if any(getattr(h, _MARK, False) for h in root.handlers):
        return path

    fmt = logging.Formatter(_FORMAT)
    flt = _RequestIdFilter()

    console = logging.StreamHandler()
    console.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    file = RotatingFileHandler(path, maxBytes=10_000_000, backupCount=5, encoding="utf-8")
    file.setLevel(os.getenv("LOG_FILE_LEVEL", "DEBUG").upper())
    for h in (console, file):
        h.setFormatter(fmt)
        h.addFilter(flt)       # on the handler, so records from every logger get the id
        setattr(h, _MARK, True)
        root.addHandler(h)
    root.setLevel(logging.DEBUG)
    # Keep third-party noise out of the file.
    for noisy in ("urllib3", "httpx", "httpcore", "asyncio", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("app").info("logging to %s", path)
    return path
