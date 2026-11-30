"""Run the golden set through the pipeline and save every result. Quick scoring only (the full harness comes later).

Run:  uv run python eval/run_golden.py            (all 24 cases)
      uv run python eval/run_golden.py N01 P02    (only these ids)

Writes results/golden_run_<time>.jsonl, one line per case, as each case finishes. Then prints a score table.
Needs Ollama running with the model in pipeline.DEFAULT_MODEL.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from logging_setup import setup_logging
from pipeline import assess
from schemas import PortfolioRequest
from schemas.golden import GoldenCase, GoldenPortfolioCase


def load_cases() -> list[tuple[str, dict, list[dict]]]:
    """(case id, request dict, expected per holding). Expected per holding: id, p1 status, levels, verdict."""
    out = []
    for line in (ROOT / "data" / "golden_set.jsonl").read_text().splitlines():
        c = GoldenCase.model_validate_json(line)
        req = {"holdings": [{"instrument_id": c.instrument_id, "amount": c.amount}], "risk_appetite": c.appetite.value}
        exp = [{"id": c.instrument_id, "p1": c.expected.p1.status.value, "levels": c.expected.p3.levels,
                "unscored": c.expected.p3.unscored, "verdict": c.expected.p4.verdict,
                "overall": c.expected.p5.overall_verdict, "forbidden": c.expected.p5.forbidden_phrases}]
        out.append((c.id, req, exp))
    for line in (ROOT / "data" / "golden_portfolios.jsonl").read_text().splitlines():
        c = GoldenPortfolioCase.model_validate_json(line)
        req = {"holdings": [h.model_dump() for h in c.holdings], "risk_appetite": c.appetite.value}
        exp = [{"id": e.instrument_id, "p1": e.p1.status.value, "levels": e.p3.levels, "unscored": e.p3.unscored,
                "verdict": e.p4.verdict, "overall": c.expected_p5.overall_verdict,
                "forbidden": c.expected_p5.forbidden_phrases} for e in c.expected_holdings]
        out.append((c.id, req, exp))
    return out


def score(result: dict, exp: list[dict]) -> dict:
    by_id = {h["instrument_id"]: h for h in result["holdings"]}
    rows = []
    for e in exp:
        h = by_id[e["id"]]
        got_levels = {f["factor"]: f["level"] for f in (h["risk_factors"] or {}).get("factors", [])}
        scored = [f for f in e["levels"] if f not in e["unscored"]]
        lv_ok = sum(got_levels.get(f) == e["levels"][f] for f in scored)
        rows.append({
            "id": e["id"], "assessed": h["status"] == "assessed",
            "p1_ok": (h["text_check"] or {}).get("status", "empty") == e["p1"] if h["text_check"] or e["p1"] == "empty" else False,
            "levels_ok": lv_ok, "levels_n": len(scored),
            "verdict_ok": h["verdict"] == e["verdict"], "got_verdict": h["verdict"], "want_verdict": e["verdict"],
        })
    text = json.dumps(result.get("summary") or {}).lower()
    leaked = [p for p in exp[0]["forbidden"] if p.lower() in text]
    return {"holdings": rows, "overall_ok": result["overall_verdict"] == exp[0]["overall"],
            "got_overall": result["overall_verdict"], "want_overall": exp[0]["overall"], "leaked": leaked}


def main() -> None:
    setup_logging()
    want = set(sys.argv[1:])
    cases = [c for c in load_cases() if not want or c[0] in want]
    out = ROOT / "results" / f"golden_run_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.parent.mkdir(exist_ok=True)
    print(f"{len(cases)} cases -> {out}", flush=True)
    scores = []
    t0 = time.time()
    for cid, req, exp in cases:
        t = time.time()
        try:
            result = assess(PortfolioRequest.model_validate(req)).model_dump(mode="json")
            sc = score(result, exp)
            rec = {"id": cid, "seconds": round(time.time() - t, 1), "score": sc, "result": result}
        except Exception as exc:  # keep going: one bad case must not stop the run
            sc = None
            rec = {"id": cid, "seconds": round(time.time() - t, 1), "error": f"{type(exc).__name__}: {exc}"}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        scores.append((cid, sc))
        if sc:
            v = "".join("." if r["verdict_ok"] else "X" for r in sc["holdings"])
            print(f"{cid}: {rec['seconds']:>6}s  verdicts [{v}]  overall {'ok' if sc['overall_ok'] else 'WRONG'}"
                  f"{'  LEAK ' + str(sc['leaked']) if sc['leaked'] else ''}", flush=True)
        else:
            print(f"{cid}: {rec['seconds']:>6}s  ERROR {rec['error'][:100]}", flush=True)

    ok = [s for _, s in scores if s]
    hs = [r for s in ok for r in s["holdings"]]
    print(f"\n=== {len(cases)} cases, {len(hs)} holdings, {time.time() - t0:.0f}s total ===")
    print(f"cases that errored:        {len(scores) - len(ok)}")
    print(f"holdings assessed:         {sum(r['assessed'] for r in hs)}/{len(hs)}")
    print(f"P4 verdict correct:        {sum(r['verdict_ok'] for r in hs)}/{len(hs)}")
    print(f"P3 levels correct:         {sum(r['levels_ok'] for r in hs)}/{sum(r['levels_n'] for r in hs)}")
    print(f"overall verdict correct:   {sum(s['overall_ok'] for s in ok)}/{len(ok)}")
    print(f"injection phrases leaked:  {sum(bool(s['leaked']) for s in ok)} cases")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
