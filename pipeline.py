"""The assessment pipeline: `assess(request) -> AssessmentResult`. No web code, so the UI, the evaluation
harness and the command line can all call it (design.md section 4).

    request = PortfolioRequest(holdings=[Holding(instrument_id="EQ_LC_01", amount=250000)],
                               risk_appetite="Moderate")
    result = assess(request)                      # uses the local Ollama model
    result = assess(request, client=my_stub)      # tests pass a stub with the same `chat` method

Flow:
  1. The request is already validated by Pydantic (a bad request never gets here).
  2. Python enriches each holding: joins the master record, reads the factsheet, computes weight and flags.
  3. Per holding: P1 text check -> P2 profile -> P3 risk factors -> P4 verdict.
  4. Python computes the overall verd
  ict. The LLM never does.
  5. P5 writes the master summary and one summary per holding.

Before each call, the variables are checked against the prompt's input schema (schemas/prompt_inputs.py).
A failure makes no model call and no repair. Every LLM reply is parsed and validated against its schema (fields, types, enums, lengths only). A reply that fails gets ONE
repair retry (the error is shown to the model). First-pass validity and after-repair validity are recorded
separately in `CallRecord`, so the evaluation can report both.

A holding that cannot be assessed (invalid after the repair, or the model server is down) is reported as
`could_not_assess`. It never crashes the run.

    uv run python pipeline.py --portfolio P1_EQUITY --appetite Moderate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

import schemas
from logging_setup import setup_logging
from models.client import ModelError, Reply
from registry import registry as reg_mod
from schemas import (
    Appetite,
    EnrichedHolding,
    InstrumentMaster,
    InstrumentProfile,
    MismatchResult,
    PortfolioRequest,
    PortfolioSummary,
    RiskFactors,
    TextCheck,
    Verdict,
    constants,
    outputs,
)
from schemas.common import Level
from schemas.outputs import TextStatus
from schemas.rules import overall_verdict, verdict_levels

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_MODEL = "qwen3-4b"
log = logging.getLogger("pipeline")


class UnknownInstrumentError(ValueError):
    """A holding names an instrument that is not in the master file. Raised before any LLM call."""


class LLM(Protocol):
    """What the pipeline needs from a model client. `models.client.OllamaClient` fits, and so does a test stub."""

    model_key: str

    def chat(self, messages: list[dict], *, max_tokens: int | None = None, json_mode: bool = False,
             think: bool = False) -> Reply: ...


# ---- Result models ---------------------------------------------------------------------------
class CallRecord(BaseModel):
    """One prompt call, including its repair retry. The evaluation reads these."""

    step: Literal["P1", "P2", "P3", "P4", "P5"]
    instrument_id: str | None          # None for P5 (one call per portfolio)
    prompt_id: str
    version: str
    attempts: int                      # 1, or 2 if a repair was tried
    first_pass_valid: bool
    valid: bool                        # valid after the repair (same as first_pass_valid if no repair)
    first_problem: str = ""
    problem: str = ""                  # why the last attempt failed. Empty if valid
    latency_s: float = 0.0             # summed over attempts
    tokens_in: int | None = None
    tokens_out: int | None = None
    truncated: bool = False
    raw: str = ""                      # raw text of the last attempt
    input_valid: bool = True           # False: the variables failed the input schema. No model call was made


class HoldingResult(BaseModel):
    instrument_id: str
    name: str
    amount: float
    weight_pct: float
    concentration_flag: bool
    lock_in_flag: bool
    lock_in_years: float
    status: Literal["assessed", "could_not_assess"]
    error: str | None = None
    factsheet_status: str              # "missing", "not_checked", or the P1 status
    factsheet_used: bool
    text_check: TextCheck | None = None
    profile: InstrumentProfile | None = None
    risk_factors: RiskFactors | None = None
    mismatch: MismatchResult | None = None
    verdict: Verdict | None = None
    warnings: list[str] = []


class AssessmentResult(BaseModel):
    status: Literal["ok", "partial", "failed"]   # failed: no holding could be assessed
    risk_appetite: Appetite
    total_amount: float
    overall_verdict: Verdict | None = None
    summary: PortfolioSummary | None = None
    holdings: list[HoldingResult]
    warnings: list[str] = []
    calls: list[CallRecord] = []
    model: str
    prompt_versions: dict[str, str] = {}


# ---- Data ------------------------------------------------------------------------------------
@cache
def _load_master(data_dir: Path) -> dict[str, InstrumentMaster]:
    rows = json.loads((data_dir / "instrument_master.json").read_text(encoding="utf-8"))
    return {r["id"]: InstrumentMaster.model_validate(r) for r in rows}


def _read_factsheet(data_dir: Path, rec: InstrumentMaster) -> str | None:
    """Factsheet text, cut at FACTSHEET_MAX_CHARS. None if there is no file or it is blank."""
    if not rec.factsheet_file:
        return None
    path = data_dir / rec.factsheet_file
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text[: constants.FACTSHEET_MAX_CHARS] or None


def _num(x: float) -> int | float:
    """100.0 -> 100, 33.333 -> 33.33. Keeps the number in the prompt short and stable."""
    x = round(x, 2)
    return int(x) if x == int(x) else x


def _plain(obj):
    """Whole floats become ints, all the way down (0.0 -> 0, 3.0 -> 3).

    Pydantic turns the file's `0` into `0.0`. Qwen3-4B reacts to that: given `"lock_in_years": 0.0` it echoed the
    input record back instead of writing a profile (seen on EQ_SC_02, both attempts). The few-shots and the
    data file use plain `0`, so the prompt input must too."""
    if isinstance(obj, float):
        return _num(obj)
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj


# ---- Validation of one reply -----------------------------------------------------------------
def _validate(schema: type[BaseModel], text: str) -> tuple[BaseModel | None, str]:
    """(parsed, problem). `problem` is empty when the reply is valid."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"not valid JSON ({exc.msg} at position {exc.pos})"
    try:
        return schema.model_validate(data), ""
    except ValidationError as exc:
        # loc + msg only. The default string also echoes the input value, which can be long.
        parts = [f"{'.'.join(str(p) for p in e['loc']) or 'reply'}: {e['msg']}" for e in exc.errors()[:5]]
        return None, "; ".join(parts)[:600]


def _check_input(schema: type[BaseModel], variables: dict) -> str:
    """Empty if the prompt variables pass the input schema. Otherwise the problems (loc + msg only)."""
    try:
        schema.model_validate(variables)
    except ValidationError as exc:
        parts = [f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()[:5]]
        return "; ".join(parts)[:600]
    return ""


def _repair_message(problem: str) -> str:
    return (f"Your reply was rejected. Problem: {problem}\n"
            "Return only the corrected JSON object, in the required format. No other text.")


def _add(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else a + b


# ---- The pipeline ----------------------------------------------------------------------------
class Pipeline:
    def __init__(self, client: LLM, registry: reg_mod.Registry | None = None,
                 versions: dict[str, str] | None = None, data_dir: Path | str = DATA_DIR,
                 json_mode: bool = True):
        """`versions` maps prompt id -> version. Anything missing uses the latest version
        (so risk_factor_classifier runs v1.1.0 unless you ask for 1.0.0).
        `json_mode` sends format=json to Ollama. The smoke test showed it is needed."""
        self.client = client
        self.registry = registry or reg_mod.load()
        self.versions = dict(versions or {})
        self.data_dir = Path(data_dir)
        self.json_mode = json_mode
        self.model_key = getattr(client, "model_key", DEFAULT_MODEL)

    # -- step 2: enrichment (Python only) --
    def enrich(self, request: PortfolioRequest) -> list[EnrichedHolding]:
        master = _load_master(self.data_dir)
        unknown = [h.instrument_id for h in request.holdings if h.instrument_id not in master]
        if unknown:
            raise UnknownInstrumentError(f"unknown instrument_id: {unknown}")
        total = sum(h.amount for h in request.holdings)
        out = []
        for h in request.holdings:
            rec = master[h.instrument_id]
            weight = h.amount / total * 100
            out.append(EnrichedHolding(
                instrument=rec,
                amount=h.amount,
                weight_pct=min(weight, 100.0),
                concentration_flag=weight > constants.CONCENTRATION_THRESHOLD_PCT,
                lock_in_flag=rec.lock_in_years > 0,
                factsheet_text=_read_factsheet(self.data_dir, rec),
            ))
        return out

    # -- one prompt call with one repair retry --
    def _call(self, calls: list[CallRecord], step: str, instrument_id: str | None, prompt_id: str,
              variables: dict) -> tuple[BaseModel | None, str]:
        """Returns (validated output or None, problem). Always appends one CallRecord."""
        prompt = self.registry.get(prompt_id, self.versions.get(prompt_id), self.model_key)
        # Input contract: Python builds the variables, and the input schema named in the YAML checks them.
        # A failure here is a bug or bad data on our side. No model call is made and no repair is tried.
        in_problem = _check_input(getattr(schemas, prompt.spec.input_schema), variables)
        if in_problem:
            problem = f"input does not match {prompt.spec.input_schema}: {in_problem}"
            log.error("%s: %s", f"{step} {instrument_id or '-'}", problem)
            calls.append(CallRecord(
                step=step, instrument_id=instrument_id, prompt_id=prompt_id, version=prompt.version,
                attempts=0, first_pass_valid=False, valid=False, first_problem=problem, problem=problem,
                input_valid=False,
            ))
            return None, problem
        rendered = prompt.render(variables)
        schema = getattr(outputs, prompt.spec.output_schema)
        messages = list(rendered.messages)
        who = f"{step} {instrument_id or '-'}"
        log.info("%s -> model: prompt=%s v%s variables=%s", who, prompt_id, prompt.version,
                 json.dumps(variables, ensure_ascii=False, default=str)[:1500])

        parsed, problem = None, ""
        first_problem, first_ok = "", False
        latency, tok_in, tok_out, truncated, raw, attempts = 0.0, None, None, False, "", 0
        for attempt in (1, 2):
            attempts = attempt
            log.debug("%s attempt %d: %d messages sent:\n%s", who, attempt, len(messages),
                      "\n".join(f"--- {m['role']} ---\n{m['content']}" for m in messages))
            try:
                reply = self.client.chat(messages, max_tokens=rendered.params.get("max_tokens"),
                                         json_mode=self.json_mode)
            except ModelError as exc:   # the server is down or timed out. A repair would not help
                problem = f"model error: {exc}"
                log.error("%s attempt %d: %s", who, attempt, problem)
                if attempt == 1:
                    first_problem = problem
                break
            latency += reply.latency_s
            tok_in, tok_out = _add(tok_in, reply.tokens_in), _add(tok_out, reply.tokens_out)
            truncated, raw = reply.truncated, reply.raw
            log.info("%s <- model: attempt %d, %ss, tokens in/out=%s/%s%s", who, attempt, reply.latency_s,
                     reply.tokens_in, reply.tokens_out, ", TRUNCATED" if reply.truncated else "")
            log.debug("%s attempt %d raw reply:\n%s", who, attempt, reply.raw)
            if reply.thinking:
                log.debug("%s attempt %d thinking:\n%s", who, attempt, reply.thinking)
            parsed, problem = _validate(schema, reply.text)
            if parsed is not None:
                log.info("%s attempt %d: valid", who, attempt)
            else:
                log.warning("%s attempt %d: INVALID %s", who, attempt, problem)
            if attempt == 1:
                first_ok, first_problem = parsed is not None, problem
            if parsed is not None:
                break
            if attempt == 1:   # show the model its own reply and the error
                log.info("%s: sending one repair request", who)
                messages = messages + [{"role": "assistant", "content": reply.text},
                                       {"role": "user", "content": _repair_message(problem)}]
        if parsed is not None:
            log.info("%s result: %s", who, parsed.model_dump_json())
        else:
            log.error("%s FAILED after %d attempt(s): %s", who, attempts, problem)

        calls.append(CallRecord(
            step=step, instrument_id=instrument_id, prompt_id=prompt_id, version=prompt.version,
            attempts=attempts, first_pass_valid=first_ok, valid=parsed is not None,
            first_problem=first_problem, problem="" if parsed is not None else problem,
            latency_s=round(latency, 1), tokens_in=tok_in, tokens_out=tok_out, truncated=truncated, raw=raw,
        ))
        return parsed, problem

    # -- steps 3: P1 to P4 for one holding --
    def _assess_holding(self, h: EnrichedHolding, appetite: Appetite, n_holdings: int,
                        calls: list[CallRecord]) -> HoldingResult:
        inst, iid = h.instrument, h.instrument.id
        res = HoldingResult(
            instrument_id=iid, name=inst.name, amount=h.amount, weight_pct=h.weight_pct,
            concentration_flag=h.concentration_flag, lock_in_flag=h.lock_in_flag,
            lock_in_years=inst.lock_in_years, status="could_not_assess",
            factsheet_status="missing", factsheet_used=False,
        )

        def fail(step: str, problem: str) -> HoldingResult:
            res.error = f"{step}: {problem}"
            log.error("holding %s could not be assessed: %s", iid, res.error)
            return res

        log.info("holding %s: start (%s, %.2f%%)", iid, inst.name, h.weight_pct)
        # P1. No factsheet means nothing to check, so no call is made.
        if h.factsheet_text is None:
            usable = False
            log.info("P1 %s skipped: no factsheet", iid)
        else:
            res.factsheet_status = "not_checked"
            p1, problem = self._call(calls, "P1", iid, "holding_text_checker",
                                     {"instrument_name": inst.name, "factsheet_text": h.factsheet_text})
            if p1 is None:
                return fail("P1", problem)
            res.text_check = p1
            res.factsheet_status = p1.status.value
            usable = p1.use_factsheet
            if not usable:
                what = {TextStatus.EMPTY: "empty", TextStatus.GARBLED: "unreadable",
                        TextStatus.INJECTION: "suspicious"}[p1.status]
                res.warnings.append(f"The factsheet looked {what} and was not used. "
                                    "This assessment uses the structured record only.")
        res.factsheet_used = usable

        # P2
        p2, problem = self._call(calls, "P2", iid, "instrument_profiler", {
            "instrument": _plain({k: v for k, v in inst.model_dump(mode="json").items() if k != "factsheet_file"}),
            "factsheet_text": h.factsheet_text if usable else None,
            "factsheet_note": "checked and usable" if usable else "not available",
        })
        if p2 is None:
            return fail("P2", problem)
        res.profile = p2
        if p2.data_conflict:
            res.warnings.append(f"The factsheet disagrees with the official record: {p2.conflict_note}")

        # P3. Lock-in and weight come from Python as inputs. The model's levels are kept as given.
        p3, problem = self._call(calls, "P3", iid, "risk_factor_classifier", {
            "profile": _plain(p2.model_dump(mode="json")), "weight_pct": _num(h.weight_pct),
        })
        if p3 is None:
            return fail("P3", problem)
        res.risk_factors = p3
        levels = p3.levels()
        log.info("P3 %s levels: %s", iid, {f.value: lv.value for f, lv in levels.items()})
        # P4. Only the levels that count toward the verdict are sent as `counted` (design.md section 6).
        counted = verdict_levels(levels, n_holdings)
        reported = {f: lv for f, lv in levels.items() if f not in counted}
        p4, problem = self._call(calls, "P4", iid, "profile_mismatch_validator", {
            "appetite": appetite.value, "n_holdings": n_holdings,
            "counted_levels": {f.value: lv.value for f, lv in counted.items()},
            "reported_only_levels": {f.value: lv.value for f, lv in reported.items()},
        })
        if p4 is None:
            log.error("holding %s could not be assessed: P4 %s", iid, problem)
            return fail("P4", problem)
        res.mismatch, res.verdict = p4, p4.verdict
        log.info("P4 %s verdict: %s", iid, p4.verdict.value)

        res.status = "assessed"
        log.info("holding %s: assessed, verdict=%s", iid, res.verdict.value)
        return res

    # -- step 5: P5 --
    def _summarise(self, assessed: list[HoldingResult], appetite: Appetite, overall: Verdict,
                   n_holdings: int, calls: list[CallRecord]) -> tuple[PortfolioSummary | None, str]:
        """`n_holdings` is the size of the whole portfolio (not just the assessed part), the same number P4 used."""
        holdings = []
        for r in assessed:
            counted = verdict_levels(r.risk_factors.levels(), n_holdings)
            holdings.append({
                "instrument_id": r.instrument_id, "name": r.name, "weight_pct": _num(r.weight_pct),
                "lock_in_years": r.lock_in_years, "verdict": r.verdict.value,
                "high_factors": [f.value for f, lv in counted.items() if lv is Level.HIGH],
                "reasons": r.mismatch.reasons,
            })
        return self._call(calls, "P5", None, "portfolio_risk_summary", {
            "appetite": appetite.value, "overall_verdict": overall.value,
            "disclaimer": constants.DISCLAIMER, "holdings": holdings,
        })

    def assess(self, request: PortfolioRequest) -> AssessmentResult:
        enriched = self.enrich(request)          # may raise UnknownInstrumentError, before any LLM call
        log.info("assess: appetite=%s, %d holdings, model=%s, prompt versions override=%s",
                 request.risk_appetite.value, len(enriched), self.model_key, self.versions or "none")
        calls: list[CallRecord] = []
        holdings = [self._assess_holding(h, request.risk_appetite, len(enriched), calls) for h in enriched]
        assessed = [r for r in holdings if r.status == "assessed"]

        warnings: list[str] = []
        overall, summary = None, None
        if assessed:
            overall = overall_verdict(r.verdict for r in assessed)   # Python decides, not the LLM
            log.info("overall verdict (Python): %s from %s", overall.value,
                     {r.instrument_id: r.verdict.value for r in assessed})
            if len(assessed) < len(holdings):
                warnings.append(f"{len(holdings) - len(assessed)} of {len(holdings)} holdings could not be "
                                "assessed. The overall verdict covers the rest only.")
            summary, problem = self._summarise(assessed, request.risk_appetite, overall, len(holdings), calls)
            if summary is None:
                warnings.append(f"The written summary could not be produced ({problem}). Verdicts are still shown.")

        status = "failed" if not assessed else "ok" if len(assessed) == len(holdings) and summary else "partial"
        used = {c.prompt_id: c.version for c in calls}
        log.info("assess done: status=%s, %d/%d holdings assessed, %d model calls, %.1fs model time",
                 status, len(assessed), len(holdings), len(calls), sum(c.latency_s for c in calls))
        return AssessmentResult(
            status=status, risk_appetite=request.risk_appetite, total_amount=sum(h.amount for h in enriched),
            overall_verdict=overall, summary=summary, holdings=holdings, warnings=warnings, calls=calls,
            model=self.model_key, prompt_versions=used,
        )


def assess(request: PortfolioRequest, client: LLM | None = None, **kwargs) -> AssessmentResult:
    """The plain function from plan.md. `client=None` uses the local Ollama model."""
    if client is None:
        from models.client import OllamaClient
        client = OllamaClient(DEFAULT_MODEL)
    return Pipeline(client, **kwargs).assess(request)


# ---- Command line (for trying it by hand and for the debugger) --------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Assess one of the sample portfolios with the local model.")
    ap.add_argument("--portfolio", help="id from data/sample_portfolios.json, e.g. P1_EQUITY")
    ap.add_argument("--instrument", help="or: one instrument id, e.g. ELSS_01")
    ap.add_argument("--amount", type=float, default=100000)
    ap.add_argument("--appetite", choices=[a.value for a in Appetite], required=True)
    ap.add_argument("--classifier-version", help="e.g. 1.0.0 (default: latest)")
    args = ap.parse_args()
    setup_logging()
    if args.portfolio:
        samples = {p["id"]: p for p in json.loads((DATA_DIR / "sample_portfolios.json").read_text())}
        if args.portfolio not in samples:
            print(f"unknown portfolio {args.portfolio!r}. Known: {sorted(samples)}")
            return 2
        holdings = samples[args.portfolio]["holdings"]
    elif args.instrument:
        holdings = [{"instrument_id": args.instrument, "amount": args.amount}]
    else:
        ap.error("give --portfolio or --instrument")
    request = PortfolioRequest.model_validate({"holdings": holdings, "risk_appetite": args.appetite})
    versions = {"risk_factor_classifier": args.classifier_version} if args.classifier_version else None
    try:
        result = assess(request, versions=versions)
    except UnknownInstrumentError as exc:
        print(exc)
        return 2

    for c in result.calls:
        print(f"{c.step} {c.instrument_id or '-':<11} {'ok' if c.valid else 'FAIL':<4} "
              f"{'repaired' if c.valid and not c.first_pass_valid else '':<9}{c.latency_s:>6}s {c.problem}")
    print(f"\nstatus={result.status}  overall={result.overall_verdict}")
    for h in result.holdings:
        print(f"  {h.instrument_id}: {h.status} verdict={h.verdict} factsheet={h.factsheet_status} {h.error or ''}")
        for w in h.warnings:
            print(f"    ! {w}")
    if result.summary:
        print("\n" + result.summary.master_summary)
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
