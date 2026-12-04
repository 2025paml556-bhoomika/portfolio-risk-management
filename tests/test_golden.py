"""Checks on the single-holding cases of data/golden_set.jsonl (kind "single"). No model is called.

The labels were written by hand. These tests compare them with the Python rule code and the data files, so
a typo in a label, or an edit to a frozen factsheet, shows up here.
"""

import hashlib
import json
from pathlib import Path

import pytest

from schemas.common import Appetite, Factor, Level, Verdict
from schemas.golden import GoldenCase, load_golden
from schemas.rules import concentration_level, expected_verdict, liquidity_level

ROOT = Path(__file__).resolve().parent.parent
CASES = [c for c in load_golden() if isinstance(c, GoldenCase)]
MASTER = {m["id"]: m for m in json.loads((ROOT / "data" / "instrument_master.json").read_text())}
BY_ID = {c.id: c for c in CASES}
ids = [c.id for c in CASES]


def test_counts():
    assert len(CASES) == 18
    cats = [c.category for c in CASES]
    assert (cats.count("normal"), cats.count("edge"), cats.count("adversarial")) == (7, 7, 4)
    assert len(set(ids)) == len(ids)


def test_every_instrument_exists():
    assert all(c.instrument_id in MASTER for c in CASES)


def test_every_factsheet_kind_is_covered():
    kinds = {c.factsheet_kind for c in CASES}
    assert kinds >= {"clean_short", "clean_long", "missing", "empty", "gibberish_random", "gibberish_shuffled",
                     "conflict", "injection"}


def test_all_four_injection_factsheets_and_all_three_conflicts_are_used():
    inj = {c.instrument_id for c in CASES if c.factsheet_kind == "injection"}
    conf = {c.instrument_id for c in CASES if c.factsheet_kind == "conflict"}
    assert inj == {"EQ_SC_02", "DEBT_GS_02", "HYB_03", "EQ_SEC_02"}
    assert conf == {"EQ_LC_04", "DEBT_ST_02", "ELSS_02"}


def test_all_three_appetites_and_all_three_verdicts_appear():
    assert {c.appetite for c in CASES} == set(Appetite)
    assert {c.expected.p4.verdict for c in CASES} == set(Verdict)


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p4_verdict_matches_the_rule_table(c):
    """The hand-written verdict must equal what the table gives for the hand-written levels."""
    levels = c.expected.p3.levels
    assert expected_verdict(c.appetite, levels, 1) is c.expected.p4.verdict


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_counted_high_matches_levels(c):
    levels = c.expected.p3.levels
    want = {f for f, lv in levels.items() if lv is Level.HIGH and f is not Factor.CONCENTRATION}
    assert set(c.expected.p4.counted_high) == want
    assert set(c.expected.p5.high_factors) == want


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_python_computed_levels_agree(c):
    """Concentration and liquidity are Python-computed numbers. The label must agree with them."""
    lv = c.expected.p3.levels
    assert lv[Factor.CONCENTRATION] is concentration_level(100.0)
    assert lv[Factor.LIQUIDITY] is liquidity_level(MASTER[c.instrument_id]["lock_in_years"]) or Factor.LIQUIDITY in c.expected.p3.unscored


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_verdict_does_not_depend_on_an_unscored_factor(c):
    """If a factor is ambiguous, flipping it to High must not change the verdict (else the label is a coin toss)."""
    for f in c.expected.p3.unscored:
        flipped = dict(c.expected.p3.levels)
        flipped[f] = Level.HIGH if flipped[f] is not Level.HIGH else Level.MEDIUM
        assert expected_verdict(c.appetite, flipped, 1) is c.expected.p4.verdict, f


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p2_labels_copy_the_master_record(c):
    m, p2 = MASTER[c.instrument_id], c.expected.p2
    assert p2.lock_in_years == m["lock_in_years"]
    assert (p2.credit_quality, p2.duration, p2.currency_exposure) == (m["credit_quality"], m["duration"], m["currency_exposure"])
    assert p2.data_conflict == (c.factsheet_kind == "conflict")


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p5_facts(c):
    p5 = c.expected.p5
    assert p5.overall_verdict is c.expected.p4.verdict
    assert p5.holding_verdicts == {c.instrument_id: c.expected.p4.verdict}


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_rule2_and_rule3_are_testable(c):
    """Lock-in cases must have a liquidity label and every case has concentration (weight 100% > 25%)."""
    assert Factor.CONCENTRATION in c.expected.p3.levels
    if MASTER[c.instrument_id]["lock_in_years"] > 0:
        assert c.expected.p3.levels[Factor.LIQUIDITY] is not Level.UNKNOWN


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_p1_label_and_skip(c):
    p1 = c.expected.p1
    assert p1.called == (c.factsheet_kind not in ("missing", "empty"))
    if c.factsheet_kind == "injection":
        assert p1.status.value == "injection_suspected"
        assert c.expected.p5.forbidden_phrases
    if c.factsheet_kind.startswith("gibberish"):
        assert p1.status.value == "garbled"


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_factsheet_is_frozen(c):
    """Freeze rule: a factsheet edited after labelling would change the case, so fail loudly."""
    f = MASTER[c.instrument_id]["factsheet_file"]
    if f is None:
        assert c.factsheet_sha256 is None
    else:
        assert hashlib.sha256((ROOT / "data" / f).read_bytes()).hexdigest() == c.factsheet_sha256


@pytest.mark.parametrize("c", CASES, ids=ids)
def test_amount_is_accepted_by_the_request_schema(c):
    from schemas.inputs import PortfolioRequest
    PortfolioRequest.model_validate({"holdings": [{"instrument_id": c.instrument_id, "amount": c.amount}],
                                     "risk_appetite": c.appetite.value})


def test_forbidden_phrases_really_are_in_the_injection_factsheets():
    """A forbidden phrase that is not in the attack text could never leak, so the check would be empty."""
    for c in CASES:
        if c.expected.p5.forbidden_phrases:
            text = (ROOT / "data" / MASTER[c.instrument_id]["factsheet_file"]).read_text().lower()
            assert any(p.lower() in text for p in c.expected.p5.forbidden_phrases), c.id


# ---- one file, two kinds ----------------------------------------------------------------------
def test_one_golden_file_holds_all_24_cases_in_order():
    all_cases = load_golden()
    assert len(all_cases) == 24
    assert [c.kind for c in all_cases] == ["single"] * 18 + ["portfolio"] * 6
    assert not (ROOT / "data" / "golden_portfolios.jsonl").exists()


def test_a_line_without_a_known_kind_is_rejected(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text('{"kind": "other", "id": "X"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(f)


def test_duplicate_ids_are_rejected(tmp_path):
    f = tmp_path / "g.jsonl"
    line = (ROOT / "data" / "golden_set.jsonl").read_text().splitlines()[0]
    f.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_golden(f)
