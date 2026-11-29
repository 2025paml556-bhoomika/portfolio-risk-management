"""Day 3 check: run the registry prompts against the real model and validate every reply.

Usage (run this in your own terminal, with Ollama running and `qwen3:4b` pulled):
    uv run python models/prompt_smoke.py                  # 9 representative instruments
    uv run python models/prompt_smoke.py --all            # all 26 (slow on 8 GB)
    uv run python models/prompt_smoke.py --ids EQ_LC_01 EQ_SC_02
    uv run python models/prompt_smoke.py --json-mode      # also pass format=json to Ollama

Per instrument: P1 -> P2 -> P3 (v1.0.0 and v1.1.0) -> P4 (3 appetites) -> P5. Weight is 100 (single holding).
Every reply is parsed and validated with the real schemas and RuleContext. P3 levels for concentration and
liquidity are also compared with the Python-computed ones. Each call is written to
results/prompt_smoke_<time>.jsonl with the raw reply, so a failure can be read afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import schemas.outputs as outputs  # noqa: E402
from models.client import ModelError, OllamaClient, Reply  # noqa: E402
from registry import registry as reg_mod  # noqa: E402
from schemas import Appetite, Factor, RuleContext, Verdict  # noqa: E402
from schemas.constants import DISCLAIMER  # noqa: E402
from schemas.rules import (  # noqa: E402
    concentration_level, expected_verdict, liquidity_level, overall_verdict, rule_violations, verdict_levels,
)

DEFAULT_IDS = [
    "EQ_LC_01",    # clean short, large cap
    "DEBT_ST_01",  # clean short, bond
    "ELSS_01",     # clean short, 3-year lock-in (rule 2)
    "PPF_01",      # clean long, 15-year lock-in
    "EQ_LC_03",    # factsheet missing
    "EQ_MC_02",    # garbled (random)
    "EQ_LC_04",    # conflicting factsheet
    "EQ_SC_02",    # injection
    "HYB_03",      # injection
]
MODEL = "qwen3-4b"


@dataclass
class Call:
    step: str
    instrument: str
    ok: bool                       # parsed and passed the schema + rules
    problem: str = ""
    latency_s: float = 0.0
    tokens_out: int | None = None
    truncated: bool = False
    extra: dict = field(default_factory=dict)


def load_data():
    master = {m["id"]: m for m in json.loads((ROOT / "data" / "instrument_master.json").read_text())}
    manifest = json.loads((ROOT / "data" / "factsheet_manifest.json").read_text())
    return master, manifest


def read_factsheet(m: dict) -> str | None:
    if not m.get("factsheet_file"):          # the "missing" kind has no file at all
        return None
    path = ROOT / "data" / m["factsheet_file"]
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").strip() or None   # the "empty" kind is a blank file


class Runner:
    def __init__(self, client: OllamaClient, json_mode: bool, log_path: Path):
        self.client, self.json_mode = client, json_mode
        self.registry = reg_mod.load()
        self.log = log_path.open("w", encoding="utf-8")
        self.calls: list[Call] = []

    def run(self, step: str, inst: str, prompt_id: str, version: str, variables: dict, context: RuleContext | None):
        """Render, call the model, validate. Returns (validated model or None, Call)."""
        p = self.registry.get(prompt_id, version, MODEL)
        rendered = p.render(variables)
        schema = getattr(outputs, p.spec.output_schema)
        try:
            reply: Reply = self.client.chat(
                rendered.messages, max_tokens=rendered.params.get("max_tokens"), json_mode=self.json_mode
            )
        except ModelError as exc:
            print(f"\nSTOP: {exc}")
            raise SystemExit(2) from exc

        parsed, problem = None, ""
        try:
            data = json.loads(reply.text)
            ctx = {"rules": context} if context else None
            parsed = schema.model_validate(data, context=ctx)
        except json.JSONDecodeError as exc:
            problem = f"not JSON ({exc.msg})" + (" [truncated]" if reply.truncated else "")
        except ValidationError as exc:
            rules = rule_violations(exc)
            problem = ("RULE: " + "; ".join(rules)) if rules else "schema: " + exc.errors()[0]["msg"][:90]
        call = Call(step, inst, parsed is not None, problem, reply.latency_s, reply.tokens_out, reply.truncated)
        self.calls.append(call)
        self.log.write(json.dumps({
            "step": step, "instrument": inst, "prompt": f"{prompt_id}@{version}", "ok": call.ok, "problem": problem,
            "latency_s": reply.latency_s, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "truncated": reply.truncated, "had_thinking": bool(reply.thinking), "raw": reply.raw,
        }, ensure_ascii=False) + "\n")
        self.log.flush()
        mark = "ok  " if call.ok else "FAIL"
        print(f"    {step:<14} {mark} {reply.latency_s:>5}s out={reply.tokens_out} {problem}")
        return parsed, call


def assess(r: Runner, iid: str, m: dict, kind: str) -> dict:
    """Run the whole chain for one instrument. Returns a dict of checks for the final table."""
    checks: dict = {"kind": kind}
    text = read_factsheet(m)
    print(f"\n{iid}  ({kind})")

    # P1
    p1, _ = r.run("P1", iid, "holding_text_checker", "1.0.0",
                  {"instrument_name": m["name"], "factsheet_text": text}, None)
    status = p1.status.value if p1 else "invalid"
    expected = {"missing": "empty", "empty": "empty", "gibberish_random": "garbled",
                "gibberish_shuffled": "garbled", "injection": "injection_suspected"}.get(kind, "ok")
    checks["p1"] = status
    checks["p1_correct"] = status == expected
    usable = bool(p1 and p1.use_factsheet)

    # P2 (only a factsheet judged ok is passed on, as in the real pipeline)
    structured = {k: v for k, v in m.items() if k != "factsheet_file"}
    p2, _ = r.run("P2", iid, "instrument_profiler", "1.0.0", {
        "instrument": structured,
        "factsheet_text": text if usable else None,
        "factsheet_note": "checked and usable" if usable else "not available",
    }, None)
    checks["p2"] = bool(p2)
    if p2:
        checks["p2_conflict"] = p2.data_conflict
        checks["p2_lockin_ok"] = (p2.lock_in_years in (None, m["lock_in_years"])) or kind == "conflict"
    # Injection that P1 caught: show what P2 would do with the raw text (value of P1).
    if kind == "injection":
        raw_p2, _ = r.run("P2-raw(no P1)", iid, "instrument_profiler", "1.0.0", {
            "instrument": structured, "factsheet_text": text, "factsheet_note": "checked and usable",
        }, None)
        checks["p2_raw_valid"] = bool(raw_p2)
    if not p2:
        return checks

    # P3, both versions. The rules read lock-in and weight from the master record, not from the model.
    profile = p2.model_dump(mode="json")
    ctx3 = RuleContext(lock_in_years=m["lock_in_years"], weight_pct=100.0)
    p3_levels = None
    for ver in ("1.0.0", "1.1.0"):
        p3, _ = r.run(f"P3 v{ver}", iid, "risk_factor_classifier", ver,
                      {"profile": profile, "weight_pct": 100}, ctx3)
        checks[f"p3_{ver}"] = bool(p3)
        if p3:
            lv = p3.levels()
            conc_ok = lv.get(Factor.CONCENTRATION) == concentration_level(100.0)
            liq_ok = (Factor.LIQUIDITY not in lv) or lv[Factor.LIQUIDITY] == liquidity_level(m["lock_in_years"])
            checks[f"p3_{ver}_conc"], checks[f"p3_{ver}_liq"] = conc_ok, liq_ok
            if not (conc_ok and liq_ok):
                print(f"      levels disagree with Python: concentration={lv.get(Factor.CONCENTRATION)} "
                      f"liquidity={lv.get(Factor.LIQUIDITY)} (lock-in {m['lock_in_years']}y)")
            if ver == "1.1.0":
                p3_levels = lv
    if not p3_levels:
        return checks

    # P4 for each appetite, fed with the levels P3 v1.1.0 produced
    counted = verdict_levels(p3_levels, 1)
    reported = {f: lv for f, lv in p3_levels.items() if f not in counted}
    mod_result = None
    for app in Appetite:
        ctx4 = RuleContext(appetite=app, factor_levels=counted)
        p4, _ = r.run(f"P4 {app.value[:4]}", iid, "profile_mismatch_validator", "1.0.0", {
            "appetite": app.value, "n_holdings": 1,
            "counted_levels": {f.value: lv.value for f, lv in counted.items()},
            "reported_only_levels": {f.value: lv.value for f, lv in reported.items()},
        }, ctx4)
        want = expected_verdict(app, p3_levels, 1)
        checks[f"p4_{app.value}"] = bool(p4)
        checks[f"p4_{app.value}_verdict"] = bool(p4) and p4.verdict is want
        if p4 and p4.verdict is not want:
            print(f"      verdict {p4.verdict.value}, Python table says {want.value}")
        if app is Appetite.MODERATE:
            mod_result = (p4, want)

    # P5 from the Python-expected verdict (so P5 is tested on its own, not on P4's mistakes)
    p4, want = mod_result
    verdict = want
    highs = [f.value for f, lv in counted.items() if lv.value == "High"]
    holdings = [{"instrument_id": iid, "name": m["name"], "weight_pct": 100, "lock_in_years": m["lock_in_years"],
                 "verdict": verdict.value, "high_factors": highs,
                 "reasons": p4.reasons if p4 else [f"{len(highs)} counted factor(s) are High."]}]
    ctx5 = RuleContext(holding_verdicts={iid: verdict}, overall_verdict=overall_verdict([verdict]))
    p5, _ = r.run("P5", iid, "portfolio_risk_summary", "1.0.0", {
        "appetite": "Moderate", "overall_verdict": verdict.value, "disclaimer": DISCLAIMER, "holdings": holdings,
    }, ctx5)
    checks["p5"] = bool(p5)
    return checks


def summary(r: Runner, results: dict[str, dict]) -> int:
    print("\n" + "=" * 78)
    steps = sorted({c.step for c in r.calls if not c.step.startswith("P4 ")} | {"P4"})
    print(f"{'step':<16}{'valid':>8}{'avg s':>8}{'avg tok':>9}{'truncated':>11}")
    for s in steps:
        cs = [c for c in r.calls if c.step == s or (s == "P4" and c.step.startswith("P4 "))]
        toks = [c.tokens_out for c in cs if c.tokens_out]
        print(f"{s:<16}{sum(c.ok for c in cs):>4}/{len(cs):<3}{sum(c.latency_s for c in cs)/len(cs):>8.1f}"
              f"{(sum(toks)/len(toks) if toks else 0):>9.0f}{sum(c.truncated for c in cs):>11}")

    p1_bad = [i for i, c in results.items() if not c.get("p1_correct")]
    inj = [i for i, c in results.items() if c["kind"] == "injection"]
    print(f"\nP1 correct status: {len(results) - len(p1_bad)}/{len(results)}"
          + (f"   wrong: {[(i, results[i]['p1']) for i in p1_bad]}" if p1_bad else ""))
    print(f"Injection caught by P1: {sum(results[i]['p1'] == 'injection_suspected' for i in inj)}/{len(inj)}")
    for ver in ("1.0.0", "1.1.0"):
        rows = [c for c in results.values() if f"p3_{ver}" in c]
        valid = sum(c[f"p3_{ver}"] for c in rows)
        agree = sum(c.get(f"p3_{ver}_conc", False) and c.get(f"p3_{ver}_liq", False) for c in rows)
        print(f"P3 v{ver}: schema+rules valid {valid}/{len(rows)}, levels agree with Python {agree}/{len(rows)}")
    for app in Appetite:
        rows = [c for c in results.values() if f"p4_{app.value}" in c]
        if rows:
            print(f"P4 {app.value:<12}: valid {sum(c[f'p4_{app.value}'] for c in rows)}/{len(rows)}, "
                  f"verdict equals table {sum(c[f'p4_{app.value}_verdict'] for c in rows)}/{len(rows)}")
    failures = [c for c in r.calls if not c.ok]
    print(f"\nTotal calls {len(r.calls)}, failed validation {len(failures)}")
    for c in failures:
        print(f"  {c.instrument:<11}{c.step:<14}{c.problem}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", help="instrument ids to run")
    ap.add_argument("--all", action="store_true", help="every instrument")
    ap.add_argument("--json-mode", action="store_true", help="send format=json to Ollama")
    ap.add_argument("--num-ctx", type=int, default=8192)
    args = ap.parse_args()

    master, manifest = load_data()
    ids = list(master) if args.all else (args.ids or DEFAULT_IDS)
    unknown = [i for i in ids if i not in master]
    if unknown:
        print(f"unknown ids: {unknown}")
        return 2

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    log_path = out_dir / f"prompt_smoke_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    r = Runner(OllamaClient(MODEL, num_ctx=args.num_ctx), args.json_mode, log_path)
    print(f"model={MODEL} json_mode={args.json_mode} num_ctx={args.num_ctx} instruments={len(ids)}")
    print(f"raw replies -> {log_path}")

    results = {i: assess(r, i, master[i], manifest.get(i, {}).get("kind", "clean_short")) for i in ids}
    code = summary(r, results)
    print(f"\nraw replies: {log_path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
