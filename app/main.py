"""Web layer: two JSON endpoints and one static page. No login, no database.

    uv run uvicorn app.main:app

  GET  /api/holdings   sample portfolios (from data/sample_portfolios.json) with weights and flags
  POST /api/assess     body: PortfolioRequest. Returns the AssessmentResult without the raw model calls
  GET  /               the page (app/static/index.html)

All assessment logic lives in pipeline.py. This file only validates, calls `Pipeline.assess` and trims the
result. A bad request is rejected with 422 before any model call.

Tests build their own app with a stub client: `create_app(client_factory=lambda: stub)`.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import pipeline
from logging_setup import new_request_id, setup_logging
from pipeline import LLM, UnknownInstrumentError
from schemas import Appetite, PortfolioRequest, constants

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger("app")

# Fields that must not reach the browser. `calls` holds raw model text (long, and for an injected factsheet it
# can repeat the attack). `suspicious_excerpt` quotes the attack itself.
_HIDE = {"calls": True, "holdings": {"__all__": {"text_check": {"suspicious_excerpt"}}}}


def _default_client() -> LLM:
    from models.client import OllamaClient
    return OllamaClient(pipeline.DEFAULT_MODEL)


def _sample_portfolios(data_dir: Path) -> list[dict]:
    """Sample portfolios joined with the master record. Weights and flags are computed here by Python."""
    master = {m["id"]: m for m in json.loads((data_dir / "instrument_master.json").read_text("utf-8"))}
    out = []
    for p in json.loads((data_dir / "sample_portfolios.json").read_text("utf-8")):
        total = sum(h["amount"] for h in p["holdings"])
        rows = []
        for h in p["holdings"]:
            m = master[h["instrument_id"]]
            weight = h["amount"] / total * 100
            rows.append({
                "instrument_id": m["id"], "name": m["name"], "instrument_type": m["instrument_type"],
                "amount": h["amount"], "weight_pct": round(weight, 1), "lock_in_years": m["lock_in_years"],
                "concentration_flag": weight > constants.CONCENTRATION_THRESHOLD_PCT,
                "lock_in_flag": m["lock_in_years"] > 0,
            })
        out.append({"id": p["id"], "name": p["name"], "total_amount": total, "holdings": rows})
    return out


def create_app(client_factory: Callable[[], LLM] | None = None, data_dir: Path | str = pipeline.DATA_DIR) -> FastAPI:
    setup_logging()
    data_dir = Path(data_dir)
    make_client = client_factory or _default_client
    app = FastAPI(title="Portfolio Risk Assessment", docs_url=None, redoc_url=None)

    @app.get("/api/holdings")
    def holdings() -> dict:
        return {
            "appetites": [a.value for a in Appetite],      # no default is chosen here: the page forces a pick
            "max_holdings": constants.MAX_HOLDINGS,
            "concentration_threshold_pct": constants.CONCENTRATION_THRESHOLD_PCT,
            "disclaimer": constants.DISCLAIMER,
            "portfolios": _sample_portfolios(data_dir),
        }

    # Plain `def`, so FastAPI runs it in a worker thread. The model call takes 40 to 60 seconds and must not
    # block the event loop. The request body is validated by FastAPI first, which gives 422 with no model call.
    @app.post("/api/assess")
    def assess(request: PortfolioRequest) -> JSONResponse:
        rid = new_request_id()
        t0 = time.perf_counter()
        log.info("POST /api/assess appetite=%s holdings=%d", request.risk_appetite.value, len(request.holdings))
        log.info("request body: %s", request.model_dump_json())
        try:
            client = make_client()
            result = pipeline.Pipeline(client, data_dir=data_dir).assess(request)
        except UnknownInstrumentError as exc:     # raised before any model call
            log.warning("rejected, 422: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception:                          # the pipeline reports model problems itself, so this is a bug
            log.exception("assessment crashed")
            raise HTTPException(status_code=500, detail="The assessment failed unexpectedly. Please try again.")
        body = result.model_dump(mode="json", exclude=_HIDE)
        body["latency_s"] = round(sum(c.latency_s for c in result.calls), 1)
        body["request_id"] = rid
        log.info("response: status=%s overall=%s model_latency=%ss total=%.1fs", result.status,
                 result.overall_verdict.value if result.overall_verdict else None, body["latency_s"],
                 time.perf_counter() - t0)
        log.debug("response body: %s", json.dumps(body, ensure_ascii=False))
        return JSONResponse(body, headers={"X-Request-ID": rid})

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
