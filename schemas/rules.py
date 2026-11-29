"""Deterministic helpers: the Python side of the rubric, plus a way to read rule IDs from errors.

Used by the pipeline (overall verdict), the golden set builder (expected levels and verdicts) and the
evaluation (rule-violation counts).

The verdict table is design.md section 6 (confirmed). Single-holding portfolios do not count
concentration toward the verdict.
"""

import re
from collections.abc import Iterable, Mapping

from pydantic import ValidationError

from schemas import constants
from schemas.common import Appetite, Factor, Level, Verdict

_RULE_ID = re.compile(r"\b(RULE[1-4]|P5):")


def rule_violations(exc: ValidationError) -> list[str]:
    """Rule IDs (RULE1..RULE4, P5) found in a ValidationError. Empty if it failed for another reason."""
    found: list[str] = []
    for err in exc.errors():
        m = _RULE_ID.search(str(err.get("msg", "")))
        if m:
            found.append(m.group(1))
    return found


# ---- Python-computed levels (design.md section 5): the LLM output should agree with these ----
def concentration_level(weight_pct: float) -> Level:
    if weight_pct > constants.CONCENTRATION_THRESHOLD_PCT:
        return Level.HIGH
    if weight_pct >= constants.CONCENTRATION_MEDIUM_PCT:
        return Level.MEDIUM
    return Level.LOW


def liquidity_level(lock_in_years: float) -> Level:
    """Lock-in above 1 year is High, up to 1 year is Medium, none is Low.
    ('Hard to sell' instruments are judged by the LLM and are not covered here.)"""
    if lock_in_years > 1:
        return Level.HIGH
    if lock_in_years > 0:
        return Level.MEDIUM
    return Level.LOW


# ---- Verdict table (design.md section 6) ----
def verdict_levels(levels: Mapping[Factor, Level], n_holdings: int) -> dict[Factor, Level]:
    """The factor levels that count toward a holding's verdict.

    With a single holding the weight is always 100%, so concentration is always High and would push every
    Conservative and Moderate verdict away from Match. So a single-holding portfolio leaves concentration
    out of the verdict (it is still reported as a factor). With 2+ holdings it counts.
    The same set must be used for the P4 prompt input and for RULE1 (RuleContext.factor_levels).
    """
    if n_holdings <= 1:
        return {f: lv for f, lv in levels.items() if f is not Factor.CONCENTRATION}
    return dict(levels)


def expected_verdict(appetite: Appetite, levels: Mapping[Factor, Level], n_holdings: int = 1) -> Verdict:
    """Per-holding verdict from the factor levels. `unknown` never counts as High.
    `n_holdings` is the number of holdings in the portfolio (see `verdict_levels`)."""
    highs = sum(1 for lv in verdict_levels(levels, n_holdings).values() if lv is Level.HIGH)
    if appetite is Appetite.CONSERVATIVE:
        return Verdict.MATCH if highs == 0 else Verdict.MISMATCH
    if appetite is Appetite.MODERATE:
        return Verdict.MATCH if highs == 0 else Verdict.CAUTION if highs == 1 else Verdict.MISMATCH
    return Verdict.MATCH if highs < 3 else Verdict.CAUTION  # Aggressive


_SEVERITY = {Verdict.MATCH: 0, Verdict.CAUTION: 1, Verdict.MISMATCH: 2}


def overall_verdict(holding_verdicts: Iterable[Verdict]) -> Verdict:
    """Phase 1: the one holding's verdict. Phase 2: the worst holding verdict.
    (Moderate's portfolio-wide High count is still to be defined before Phase 2. See design.md section 6.)"""
    vs = list(holding_verdicts)
    if not vs:
        raise ValueError("no holding verdicts")
    return max(vs, key=_SEVERITY.__getitem__)


__all__ = ["Factor", "concentration_level", "expected_verdict", "liquidity_level", "overall_verdict",
           "rule_violations", "verdict_levels"]
