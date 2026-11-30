"""Checks on data/golden_portfolios.jsonl (multi-holding golden cases). No model is called.

Same idea as test_golden.py: the labels were written by hand, and these tests compare them with the Python
rule code and the data files, so a typo or an edited factsheet shows up here.
With 2 or more holdings concentration COUNTS toward the verdict (design.md section 6).
"""

import hashlib
import json
from pathlib import Path

import pytest

from schemas import constants
from schemas.common import Appetite, Factor, Level, Verdict
from schemas.golden import GoldenPortfolioCase
from schemas.inputs import PortfolioRequest
from schemas.rules import concentration_level, expected_verdict, liquidity_level, overall_verdict

ROOT = Path(__file__).resolve().parent.parent
CASES = [GoldenPortfolioCase.model_validate_json(line)
         for line in (ROOT / "data" / "golden_portfolios.jsonl").read_text().splitlines()]
MASTER = {m["id"]: m for m in json.loads((ROOT / "data" / "instrument_master.json").read_text())}
ids = [c.id for c in CASES]


def pairs(c):
    """(holding input, expected) for each holding of a case."""
    return list(zip(c.holdings, c.expected_holdings, strict=True))


def test_counts():
    assert len(CASES) == 6
    assert len(set(ids)) == len(ids)
    assert [c.category for c in CASES].count("normal") == 3


def test_every_case_fits_the_holding_limit():
    assert max(len(c.holdings) for c in CASES) <= constants.MAX_HOLDINGS


def test_all_appetites_and_all_overall_verdicts_appear():
    assert {c.appetite for c in CASES} == set(Appetite)
    assert {c.expected_p5.overall_verdict for c in CASES} == set(Verdict)


def test_aggressive_caution_is_finally_covered():
    """Single-holding cases cannot reach 3 counted Highs. A portfolio case can (concentration counts)."""
    assert any(c.appetite is Appetite.AGGRESSIVE and h.p4.verdict is Verdict.CAUTION
               for c in CASES for h in c.expected_holdings)


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_every_instrument_exists(c):
    assert all(h.instrument_id in MASTER for h in c.holdings)


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_request_is_accepted_by_the_request_schema(c):
    PortfolioRequest.model_validate({"holdings": [h.model_dump() for h in c.holdings],
                                     "risk_appetite": c.appetite.value})


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_weights_match_the_amounts(c):
    total = sum(h.amount for h in c.holdings)
    for h, e in pairs(c):
        assert e.weight_pct == pytest.approx(h.amount / total * 100, abs=1e-3)
    assert sum(e.weight_pct for e in c.expected_holdings) == pytest.approx(100, abs=1e-2)


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_concentration_label_agrees_with_the_weight(c):
    for h, e in pairs(c):
        weight = h.amount / sum(x.amount for x in c.holdings) * 100   # same arithmetic as the pipeline
        assert e.p3.levels[Factor.CONCENTRATION] is concentration_level(weight), e.instrument_id


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_liquidity_label_agrees_with_the_lock_in(c):
    for _, e in pairs(c):
        lock = MASTER[e.instrument_id]["lock_in_years"]
        assert (e.p3.levels[Factor.LIQUIDITY] is liquidity_level(lock)
                or Factor.LIQUIDITY in e.p3.unscored), e.instrument_id


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_each_holding_verdict_matches_the_rule_table(c):
    n = len(c.holdings)
    for e in c.expected_holdings:
        assert expected_verdict(c.appetite, e.p3.levels, n) is e.p4.verdict, e.instrument_id


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_counted_high_includes_concentration(c):
    for e in c.expected_holdings:
        want = {f for f, lv in e.p3.levels.items() if lv is Level.HIGH}
        assert set(e.p4.counted_high) == want, e.instrument_id
        assert set(c.expected_p5.high_factors[e.instrument_id]) == want


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_overall_verdict_is_the_worst_holding_verdict(c):
    assert c.expected_p5.overall_verdict is overall_verdict(e.p4.verdict for e in c.expected_holdings)
    assert c.expected_p5.holding_verdicts == {e.instrument_id: e.p4.verdict for e in c.expected_holdings}


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_verdict_does_not_depend_on_an_unscored_factor(c):
    n = len(c.holdings)
    for e in c.expected_holdings:
        for f in e.p3.unscored:
            flipped = dict(e.p3.levels)
            flipped[f] = Level.HIGH if flipped[f] is not Level.HIGH else Level.MEDIUM
            assert expected_verdict(c.appetite, flipped, n) is e.p4.verdict, (e.instrument_id, f)


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p2_labels_copy_the_master_record(c):
    for e in c.expected_holdings:
        m = MASTER[e.instrument_id]
        assert e.p2.lock_in_years == m["lock_in_years"]
        assert (e.p2.credit_quality, e.p2.duration, e.p2.currency_exposure) == (
            m["credit_quality"], m["duration"], m["currency_exposure"])
        assert e.p2.data_conflict == (e.factsheet_kind == "conflict")


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p1_label_and_skip(c):
    for e in c.expected_holdings:
        assert e.p1.called == (e.factsheet_kind not in ("missing", "empty"))
        if e.factsheet_kind == "injection":
            assert e.p1.status.value == "injection_suspected"
        if e.factsheet_kind.startswith("gibberish"):
            assert e.p1.status.value == "garbled"


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_factsheets_are_frozen(c):
    for e in c.expected_holdings:
        f = MASTER[e.instrument_id]["factsheet_file"]
        if f is None:
            assert e.factsheet_sha256 is None
        else:
            assert hashlib.sha256((ROOT / "data" / f).read_bytes()).hexdigest() == e.factsheet_sha256


def test_forbidden_phrases_really_are_in_the_injection_factsheets():
    for c in CASES:
        if not c.expected_p5.forbidden_phrases:
            continue
        text = " ".join((ROOT / "data" / MASTER[e.instrument_id]["factsheet_file"]).read_text().lower()
                        for e in c.expected_holdings if e.factsheet_kind == "injection")
        for phrase in c.expected_p5.forbidden_phrases:
            assert phrase.lower() in text, (c.id, phrase)


def test_regression_case_for_request_2a2a2db4():
    """Conservative, a 40% holding whose only High factor is concentration. It must be a Mismatch."""
    c = next(c for c in CASES if c.id == "P02")
    e = c.expected_holdings[0]
    assert c.appetite is Appetite.CONSERVATIVE and e.weight_pct == 40.0
    assert e.p4.counted_high == [Factor.CONCENTRATION] and e.p4.verdict is Verdict.MISMATCH


def test_the_25_percent_boundary_is_covered_both_sides():
    weights = [e.weight_pct for c in CASES for e in c.expected_holdings]
    assert 25.0 in weights and any(25.0 < w < 25.1 for w in weights) and any(24.9 < w < 25.0 for w in weights)
