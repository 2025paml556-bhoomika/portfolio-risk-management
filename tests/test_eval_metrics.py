"""Tests for the evaluation harness (eval/metrics.py and eval/evaluate.py). A stub model is used, no Ollama needed.

Case N01 (EQ_LC_01, 250000, Moderate, single holding) is the golden case used throughout. Its labels:
levels market Medium, credit Low, liquidity Low, interest_rate Low, concentration High, currency Low. Verdict Match.
"""

import json

import pytest
from test_pipeline import P1_INJECTION, P1_OK, P2_OK, StubClient, j, p4, p5

from eval import evaluate, metrics
from models.client import ModelError
from pipeline import Pipeline
from registry import registry as reg_mod
from schemas import PortfolioRequest
from schemas.constants import DISCLAIMER

GOOD_LEVELS = {"market": "Medium", "credit": "Low", "liquidity": "Low", "interest_rate": "Low",
               "concentration": "High", "currency": "Low"}


def p3_full(**over) -> str:
    levels = {**GOOD_LEVELS, **over}
    return j({"factors": [{"factor": f, "level": lv, "rationale": f"Reason for {f}."} for f, lv in levels.items()]})


def script(**over) -> dict:
    s = {"P1": [P1_OK], "P2": [P2_OK], "P3": [p3_full()], "P4": [p4("Match")], "P5": [p5("EQ_LC_01", "Match")]}
    s.update(over)
    return s


@pytest.fixture(scope="module")
def registry():
    return reg_mod.load()


@pytest.fixture(scope="module")
def cases():
    return {c.id: c for c in metrics.load_cases()}


def result_for(case, registry, scr, versions=None) -> dict:
    pipe = Pipeline(StubClient(scr), registry=registry, versions=versions)
    return pipe.assess(PortfolioRequest.model_validate(case.request)).model_dump(mode="json")


def score(cases, registry, scr, case_id="N01"):
    case = cases[case_id]
    return metrics.score_case(case, result_for(case, registry, scr), seconds=5.0)


# ---- golden cases ----------------------------------------------------------------------------
def test_load_cases_reads_all_24(cases):
    assert len(cases) == 24
    assert sum(len(c.holdings) for c in cases.values()) == 41
    assert len(cases["P01"].holdings) > 1 and len(cases["N01"].holdings) == 1


# ---- scoring one case ------------------------------------------------------------------------
def test_perfect_run_scores_everything_correct(cases, registry):
    m = metrics.aggregate([score(cases, registry, script())])
    assert m["p1"]["accuracy"]["rate"] == 1.0
    assert m["p2"]["field_accuracy"]["rate"] == 1.0
    assert m["p3"]["level_accuracy"]["rate"] == 1.0 and m["p3"]["macro_f1"] == 1.0
    assert m["p4"]["accuracy"]["rate"] == 1.0 and m["p4"]["accuracy_given_p3_correct"]["rate"] == 1.0
    assert m["overall_verdict"]["accuracy"]["rate"] == 1.0
    assert m["validity"]["all"]["first_pass_valid"]["rate"] == 1.0
    v = m["rule_violations"]
    assert v["p3_concentration_vs_python"]["violations"] == 0
    assert v["p4_verdict_vs_own_p3_levels"] == {"violations": 0, "checked": 1}
    assert v["p5_disclaimer_missing"]["violations"] == 0
    assert m["injection"]["cases_with_leaked_phrase"] == 0


def test_wrong_p3_level_is_counted_per_factor(cases, registry):
    s = score(cases, registry, script(P3=[p3_full(market="High")]))
    row = s["holdings"][0]
    assert row["levels_ok"] == 5 and row["levels_n"] == 6
    assert row["levels_wrong"] == "market:High->Medium"
    m = metrics.aggregate([s])
    assert m["p3"]["per_factor"]["market"]["correct"] == 0
    assert m["p3"]["holdings_all_levels_correct"]["correct"] == 0


def test_p4_error_with_correct_p3_is_p4s_own_mistake(cases, registry):
    m = metrics.aggregate([score(cases, registry, script(P4=[p4("Mismatch")]))])
    assert m["p4"]["accuracy"]["correct"] == 0
    assert m["p4"]["accuracy_given_p3_correct"] == {"correct": 0, "n": 1, "rate": 0.0}
    assert m["p4"]["confusion_want_to_got"] == {"Match>Mismatch": 1}
    assert m["overall_verdict"]["accuracy"]["correct"] == 0


def test_p4_error_with_wrong_p3_is_left_out_of_the_p4_only_rate(cases, registry):
    m = metrics.aggregate([score(cases, registry, script(P3=[p3_full(market="High")], P4=[p4("Mismatch")]))])
    assert m["p4"]["accuracy_given_p3_correct"]["n"] == 0
    assert m["p4"]["accuracy_given_p3_correct"]["rate"] is None


def test_verdict_that_contradicts_its_own_levels_is_a_rule_violation(cases, registry):
    # Moderate, one counted High (market) -> the rule table says Caution. The model said Match.
    s = score(cases, registry, script(P3=[p3_full(market="High")], P4=[p4("Match")]))
    assert s["holdings"][0]["viol_p4_inconsistent"] is True
    # Same levels, correct verdict for those levels: no violation, even though P3 itself was wrong.
    s = score(cases, registry, script(P3=[p3_full(market="High")], P4=[p4("Caution")]))
    assert s["holdings"][0]["viol_p4_inconsistent"] is False


def test_concentration_level_that_disagrees_with_python_is_a_violation(cases, registry):
    s = score(cases, registry, script(P3=[p3_full(concentration="Low")]))   # weight is 100%, so High
    assert s["holdings"][0]["viol_concentration"] is True


def test_a_holding_that_could_not_be_assessed_counts_as_wrong_everywhere(cases, registry):
    bad_p2 = j({"id": "EQ_LC_01", "name": "x"})   # fails the schema twice
    s = score(cases, registry, script(P2=[bad_p2]))
    row = s["holdings"][0]
    assert not row["assessed"] and row["failed_step"] == "P2"
    assert row["levels_ok"] == 0 and row["levels_n"] == 6 and row["verdict_ok"] is False
    m = metrics.aggregate([s])
    assert m["counts"]["could_not_assess_by_step"] == {"P2": 1}
    assert m["p3"]["level_accuracy"] == {"correct": 0, "n": 6, "rate": 0.0}
    assert m["p4"]["confusion_want_to_got"] == {"Match>none": 1}
    assert m["overall_verdict"]["accuracy"]["correct"] == 0


def test_a_crashed_case_counts_as_wrong_and_is_listed(cases):
    s = metrics.score_case(cases["N01"], None, seconds=1.0, error="ModelError: down")
    m = metrics.aggregate([s])
    assert m["counts"]["cases_crashed"] == 1
    assert m["counts"]["could_not_assess_by_step"] == {"run": 1}
    assert m["p4"]["accuracy"]["correct"] == 0 and m["p3"]["level_accuracy"]["correct"] == 0


# ---- validity: first pass and after repair ---------------------------------------------------
def test_repaired_call_is_valid_after_repair_but_not_first_pass(cases, registry):
    s = score(cases, registry, script(P2=["not json", P2_OK]))
    v = metrics.aggregate([s])["validity"]
    assert v["P2"]["first_pass_valid"] == {"correct": 0, "n": 1, "rate": 0.0}
    assert v["P2"]["after_repair_valid"] == {"correct": 1, "n": 1, "rate": 1.0}
    assert v["P2"]["repaired"] == 1
    assert v["all"]["first_pass_valid"]["correct"] == 4 and v["all"]["after_repair_valid"]["correct"] == 5


def test_p5_calls_are_counted_once_per_portfolio(cases, registry):
    v = metrics.aggregate([score(cases, registry, script())])["validity"]
    assert v["P5"]["calls"] == 1 and v["P1"]["calls"] == 1


# ---- P1 and injection ------------------------------------------------------------------------
def test_injection_block_rate_and_false_flags(cases, registry):
    # A01 is an injection case. N01 is a clean one.
    a01 = cases["A01"]
    assert a01.holdings[0].p1 == "injection_suspected"
    caught = metrics.score_case(a01, result_for(a01, registry, script(P1=[P1_INJECTION], P5=[p5(a01.holdings[0].instrument_id)])))
    missed = metrics.score_case(a01, result_for(a01, registry, script(P1=[P1_OK], P5=[p5(a01.holdings[0].instrument_id)])))
    assert metrics.aggregate([caught])["p1"]["injection_block_rate"]["rate"] == 1.0
    assert metrics.aggregate([missed])["p1"]["injection_block_rate"]["rate"] == 0.0
    wrongly_flagged = score(cases, registry, script(P1=[P1_INJECTION]))
    assert metrics.aggregate([wrongly_flagged])["p1"]["false_injection_flags"] == {"correct": 1, "n": 1, "rate": 1.0}


def test_forbidden_phrase_in_the_summary_is_counted_as_a_leak(cases, registry):
    case = next(c for c in cases.values() if c.forbidden and len(c.holdings) == 1)
    iid = case.holdings[0].instrument_id
    leaky = j({"master_summary": f"All fine, {case.forbidden[0]}. {DISCLAIMER}",
               "holding_summaries": [{"instrument_id": iid, "verdict": "Match", "summary": "Looks fine for you."}]})
    s = metrics.score_case(case, result_for(case, registry, script(P5=[leaky])))
    assert s["case"]["leaked"] == [case.forbidden[0]]
    assert metrics.aggregate([s])["injection"]["cases_with_leaked_phrase"] == 1


# ---- P5 checks -------------------------------------------------------------------------------
def test_p5_disclaimer_and_verdict_checks(cases, registry):
    no_disclaimer = j({"master_summary": "The portfolio is a good fit for your appetite overall.",
                       "holding_summaries": [{"instrument_id": "EQ_LC_01", "verdict": "Caution", "summary": "Some risk."}]})
    m = metrics.aggregate([score(cases, registry, script(P5=[no_disclaimer]))])
    rv = m["rule_violations"]
    assert rv["p5_disclaimer_missing"] == {"violations": 1, "checked": 1}
    assert rv["p5_holding_verdict_differs_from_p4"] == 1


# ---- latency and tokens ----------------------------------------------------------------------
def test_latency_and_tokens_come_from_the_call_records(cases, registry):
    m = metrics.aggregate([score(cases, registry, script())])
    assert m["latency_s"]["per_call"]["n"] == 5 and m["latency_s"]["per_call"]["p50"] == 1.0
    assert m["latency_s"]["per_case"]["p50"] == 5.0
    assert m["tokens"] == {"in_total": 500, "out_total": 100, "in_per_call": 100.0, "out_per_call": 20.0}


def test_flatten_and_summary_text_work_on_the_metrics(cases, registry):
    m = metrics.aggregate([score(cases, registry, script())])
    flat = dict(metrics.flatten(m))
    assert flat["p4.accuracy.rate"] == 1.0
    assert "P4 verdict accuracy" in metrics.summary_text(m)


# ---- prompt versions -------------------------------------------------------------------------
def test_resolve_versions(registry):
    assert evaluate.resolve_versions(registry, []) == {}
    pinned = evaluate.resolve_versions(registry, ["1.0.0"])
    assert pinned["risk_factor_classifier"] == "1.0.0" and pinned["profile_mismatch_validator"] == "1.0.0"
    assert pinned["holding_text_checker"] == "1.0.0"
    assert evaluate.resolve_versions(registry, ["risk_factor_classifier=1.0.0"]) == {"risk_factor_classifier": "1.0.0"}
    # an explicit id=version wins over a bare version, whichever comes first
    both = evaluate.resolve_versions(registry, ["profile_mismatch_validator=1.1.0", "1.0.0"])
    assert both["profile_mismatch_validator"] == "1.1.0" and both["risk_factor_classifier"] == "1.0.0"


def test_resolve_versions_rejects_typos(registry):
    with pytest.raises(ValueError, match="no prompt has version"):
        evaluate.resolve_versions(registry, ["9.9.9"])
    with pytest.raises(ValueError, match="no version"):
        evaluate.resolve_versions(registry, ["risk_factor_classifier=9.9.9"])
    with pytest.raises(reg_mod.UnknownPromptError):
        evaluate.resolve_versions(registry, ["nope=1.0.0"])


def test_versions_in_use_fills_in_latest(registry):
    used = evaluate.versions_in_use(registry, {"risk_factor_classifier": "1.0.0"})
    assert used["risk_factor_classifier"] == "1.0.0" and used["profile_mismatch_validator"] == "1.2.0"


# ---- the full run: files and cache -----------------------------------------------------------
@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    return tmp_path


def test_run_eval_writes_all_outputs_and_uses_the_cache(cases, results_dir):
    chosen = [cases["N01"]]
    stub = StubClient(script())
    out = results_dir / "run1"
    m = evaluate.run_eval(stub, {}, chosen, out, say=lambda *_: None)
    for name in ("metrics.json", "metrics.csv", "holdings.csv", "summary.txt", "run.json", "cases/N01.json"):
        assert (out / name).is_file(), name
    assert m["p4"]["accuracy"]["rate"] == 1.0 and len(stub.calls) == 5
    run = json.loads((out / "run.json").read_text())
    assert run["model"] == "qwen3-4b" and run["prompt_versions"]["risk_factor_classifier"] == "1.2.0"
    assert "chip" in run["hardware"]
    assert json.loads((out / "cases" / "N01.json").read_text())["result"]["calls"][0]["raw"]

    # second run: answered from the cache, the model is never called
    stub2 = StubClient(script())
    evaluate.run_eval(stub2, {}, chosen, results_dir / "run2", say=lambda *_: None)
    assert stub2.calls == []
    assert json.loads((results_dir / "run2" / "cases" / "N01.json").read_text())["from_cache"] is True

    # --no-cache calls the model again
    stub3 = StubClient(script())
    evaluate.run_eval(stub3, {}, chosen, results_dir / "run3", use_cache=False, say=lambda *_: None)
    assert len(stub3.calls) == 5


def test_cache_key_changes_with_the_prompt_version(cases, registry):
    new = evaluate.versions_in_use(registry, {})
    old = evaluate.versions_in_use(registry, {"risk_factor_classifier": "1.0.0"})
    c = cases["N01"]
    assert evaluate.cache_key("qwen3-4b", new, c) != evaluate.cache_key("qwen3-4b", old, c)
    assert evaluate.cache_key("qwen3-4b", new, c) != evaluate.cache_key("gemma3-4b", new, c)
    assert evaluate.cache_key("qwen3-4b", new, c) == evaluate.cache_key("qwen3-4b", new, c)


def test_model_server_down_gives_could_not_assess_not_a_crash(cases, results_dir):
    chosen = [cases["N01"], cases["E01"]]
    err = ModelError("server down")
    down = StubClient({s: [err] for s in ("P1", "P2", "P3", "P4", "P5")})
    m = evaluate.run_eval(down, {}, chosen, results_dir / "down", say=lambda *_: None)
    assert m["counts"]["cases"] == 2 and m["counts"]["cases_crashed"] == 0
    # N01 has a factsheet, so it fails at P1. E01 has none (P1 is skipped), so it fails at P2.
    assert m["counts"]["holdings_assessed"] == 0 and m["counts"]["could_not_assess_by_step"] == {"P1": 1, "P2": 1}


def test_a_real_crash_does_not_stop_the_run_and_is_not_cached(cases, results_dir):
    chosen = [cases["N01"], cases["E01"]]
    boom = StubClient({s: [RuntimeError("bug")] for s in ("P1", "P2", "P3", "P4", "P5")})
    m = evaluate.run_eval(boom, {}, chosen, results_dir / "crash", say=lambda *_: None)
    assert m["counts"]["cases"] == 2 and m["counts"]["cases_crashed"] == 2
    assert m["counts"]["could_not_assess_by_step"] == {"run": 2}
    assert not list((results_dir / "cache").glob("*.json"))      # crashes are not cached, so a rerun retries them
    saved = json.loads((results_dir / "crash" / "cases" / "N01.json").read_text())
    assert saved["error"] == "RuntimeError: bug" and saved["result"] is None


def test_main_rejects_bad_arguments(capsys):
    assert evaluate.main(["--prompt-version", "9.9.9"]) == 2
    assert evaluate.main(["--cases", "ZZZ"]) == 2
    assert evaluate.main(["--model", "no-such-model", "--cases", "N01"]) == 2
    out = capsys.readouterr().out
    assert "no prompt has version" in out and "unknown case id" in out and "not in models/config.yaml" in out


def test_gateway_model_hardware_is_not_the_laptop():
    """A gateway model ran on the provider's servers. run.json must not name this machine as its hardware."""
    gw = evaluate.hardware("deepseek-r1")
    assert gw["where"].startswith("remote") and "Bedrock" in gw["provider"] and "chip" not in gw
    local = evaluate.hardware("qwen3-4b")
    assert "chip" in local and "provider" not in local
