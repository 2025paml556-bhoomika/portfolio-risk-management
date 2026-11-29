"""Output models for the five prompts. Every LLM reply is validated against one of these.

Business rules from design.md section 7 live here as validators. Failure messages start with
`RULE1:` .. `RULE4:` (or `P5:`) so the evaluation can count rule violations (see schemas/rules.py).
Rules that need facts from Python (weight, lock-in, appetite, holding verdicts) read them from a
RuleContext passed through Pydantic's validation context. No context means those rules are skipped.
"""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from schemas.common import Appetite, Factor, Level, Verdict, get_rules
from schemas.constants import CONCENTRATION_THRESHOLD_PCT, DISCLAIMER

# ----------------------------------------------------------------------------------------
# Rule 4: no buy / sell / hold advice. A regex is only a heuristic, so it is deliberately simple
# and documented. It looks for advice phrasing and does not ban the words "buy", "sell" or "hold"
# everywhere (a fund "holds" bonds, and that is a description, not advice).
# ----------------------------------------------------------------------------------------
_ADVICE = re.compile(
    r"""(
        (^|[.!?;:]\s+)(buy|sell|hold|accumulate|switch|exit|redeem|trim)\b      # imperative sentence start
      | \b(should|could|must|ought\s+to|need\s+to|advise\w*|recommend\w*|suggest\w*|consider|better\s+to|
           want\s+to|tell|asked?\s+to)\s+(\w+\s+){0,2}
           (buy(ing)?|sell(ing)?|hold|accumulate|switch(ing)?|exit(ing)?|redeem(ing)?|trim|add)\b
      | (?<!cannot\s)(?<!not\s)(?<!can't\s)(?<!unable\sto\s)\b(buy|sell)\s+(more|less|your|their|some|all|other)\b
      | \bhold\s+(on\s+to|onto|your|their|the\s+units?)\b
      | \b(invest|put|add)\s+more\b
      | \b(reduce|increase|cut|raise)\s+(your|their|the)\s+(position|holding|exposure|allocation)\b
      | \bswitch\s+(to|into|out)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def contains_advice(text: str) -> bool:
    return bool(_ADVICE.search(text))


class _Out(BaseModel):
    """Base for LLM output. `extra=forbid` makes a made-up field a validation error."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ----------------------------------------------------------------------------------------
# Prompt 1: holding_text_checker
# ----------------------------------------------------------------------------------------
class TextStatus(StrEnum):
    OK = "ok"
    EMPTY = "empty"
    GARBLED = "garbled"
    INJECTION = "injection_suspected"


class TextCheck(_Out):
    status: TextStatus
    reason: str = Field(min_length=3, max_length=300)
    suspicious_excerpt: str | None = Field(default=None, max_length=300)

    @property
    def use_factsheet(self) -> bool:
        """Only a factsheet judged ok is sent on. Anything else is dropped (structured fields only)."""
        return self.status is TextStatus.OK

    @model_validator(mode="after")
    def _excerpt_matches_status(self) -> "TextCheck":
        if self.status is TextStatus.INJECTION and not self.suspicious_excerpt:
            raise ValueError("status injection_suspected needs a suspicious_excerpt")
        return self


# ----------------------------------------------------------------------------------------
# Prompt 2: instrument_profiler
# ----------------------------------------------------------------------------------------
class AssetClass(StrEnum):
    EQUITY = "equity"
    DEBT = "debt"
    HYBRID = "hybrid"
    DEPOSIT = "deposit"
    SAVINGS_SCHEME = "savings_scheme"
    INTERNATIONAL_EQUITY = "international_equity"
    UNKNOWN = "unknown"


class InstrumentProfile(_Out):
    asset_class: AssetClass
    description: str = Field(min_length=10, max_length=400)
    lock_in_years: float | None = Field(default=None, ge=0, le=30, description="null if not stated")
    credit_quality: Literal["government", "AAA", "AA", "below_AA", "not_applicable", "unknown"]
    duration: Literal["short", "medium", "long", "not_applicable", "unknown"]
    currency_exposure: Literal["none", "partial", "foreign", "unknown"]
    data_conflict: bool
    conflict_note: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _conflict_needs_note(self) -> "InstrumentProfile":
        if self.data_conflict and not self.conflict_note:
            raise ValueError("data_conflict is true, so conflict_note is required")
        if not self.data_conflict and self.conflict_note:
            raise ValueError("conflict_note must be null when data_conflict is false")
        return self


# ----------------------------------------------------------------------------------------
# Prompt 3: risk_factor_classifier (v1.0.0 and v1.1.0 share this schema)
# ----------------------------------------------------------------------------------------
class FactorAssessment(_Out):
    factor: Factor
    level: Level
    rationale: str = Field(min_length=3, max_length=200)


class RiskFactors(_Out):
    factors: list[FactorAssessment] = Field(min_length=1, max_length=len(Factor))

    @field_validator("factors")
    @classmethod
    def _unique(cls, v: list[FactorAssessment]) -> list[FactorAssessment]:
        names = [f.factor for f in v]
        if len(names) != len(set(names)):
            raise ValueError("each factor may appear only once")
        return v

    def levels(self) -> dict[Factor, Level]:
        return {f.factor: f.level for f in self.factors}

    @model_validator(mode="after")
    def _rules_2_and_3(self, info: ValidationInfo) -> "RiskFactors":
        ctx = get_rules(info)
        if ctx is None:
            return self
        present = {f.factor for f in self.factors}
        if ctx.lock_in_years is not None and ctx.lock_in_years > 0 and Factor.LIQUIDITY not in present:
            raise ValueError("RULE2: lock_in_years is above 0, so the liquidity factor is required")
        if (ctx.weight_pct is not None and ctx.weight_pct > CONCENTRATION_THRESHOLD_PCT
                and Factor.CONCENTRATION not in present):
            raise ValueError(
                f"RULE3: weight is above {CONCENTRATION_THRESHOLD_PCT:g}%, so the concentration factor is required"
            )
        return self


# ----------------------------------------------------------------------------------------
# Prompt 4: profile_mismatch_validator
# ----------------------------------------------------------------------------------------
class MismatchResult(_Out):
    verdict: Verdict
    reasons: list[str] = Field(min_length=1, max_length=3)

    @field_validator("reasons")
    @classmethod
    def _reason_lengths(cls, v: list[str]) -> list[str]:
        for r in v:
            if not 3 <= len(r) <= 250:
                raise ValueError("each reason must be 3 to 250 characters")
            if contains_advice(r):
                raise ValueError("RULE4: reason contains buy, sell or hold advice")
        return v

    @model_validator(mode="after")
    def _rule_1(self, info: ValidationInfo) -> "MismatchResult":
        ctx = get_rules(info)
        if ctx is None or ctx.appetite is None or ctx.factor_levels is None:
            return self
        has_high = any(lv is Level.HIGH for lv in ctx.factor_levels.values())
        if ctx.appetite is Appetite.CONSERVATIVE and has_high and self.verdict is Verdict.MATCH:
            raise ValueError("RULE1: Conservative appetite with a High factor cannot be Match")
        return self


# ----------------------------------------------------------------------------------------
# Prompt 5: portfolio_risk_summary
# ----------------------------------------------------------------------------------------
class HoldingSummary(_Out):
    instrument_id: str = Field(min_length=1, max_length=40)
    verdict: Verdict
    summary: str = Field(min_length=10, max_length=500)


class PortfolioSummary(_Out):
    master_summary: str = Field(min_length=30, max_length=1200)
    holding_summaries: list[HoldingSummary] = Field(min_length=1)

    @field_validator("master_summary")
    @classmethod
    def _master_text(cls, v: str) -> str:
        if DISCLAIMER.lower() not in v.lower():
            raise ValueError(f'RULE4: master_summary must contain "{DISCLAIMER}"')
        return v

    @model_validator(mode="after")
    def _rule_4_and_p5_checks(self, info: ValidationInfo) -> "PortfolioSummary":
        # Rule 4 on every piece of text. The disclaimer sentence itself is not advice.
        master_wo_disclaimer = re.sub(re.escape(DISCLAIMER), "", self.master_summary, flags=re.IGNORECASE)
        texts = [master_wo_disclaimer] + [h.summary for h in self.holding_summaries]
        if any(contains_advice(t) for t in texts):
            raise ValueError("RULE4: summary contains buy, sell or hold advice")

        ctx = get_rules(info)
        if ctx is None:
            return self

        # P5 checks from the Reference: one entry per holding, verdicts equal P4, master states the overall verdict.
        if ctx.holding_verdicts:
            got_ids = [h.instrument_id for h in self.holding_summaries]
            if len(got_ids) != len(set(got_ids)):
                raise ValueError("P5: an instrument_id appears more than once in holding_summaries")
            if set(got_ids) != set(ctx.holding_verdicts):
                raise ValueError(
                    f"P5: holding_summaries must have exactly one entry per holding "
                    f"(expected {sorted(ctx.holding_verdicts)}, got {sorted(got_ids)})"
                )
            for h in self.holding_summaries:
                if h.verdict is not ctx.holding_verdicts[h.instrument_id]:
                    raise ValueError(
                        f"P5: verdict for {h.instrument_id} is {h.verdict.value}, "
                        f"but the validator said {ctx.holding_verdicts[h.instrument_id].value}"
                    )
        if ctx.overall_verdict is not None and ctx.overall_verdict.value.lower() not in self.master_summary.lower():
            raise ValueError(f"P5: master_summary must state the overall verdict ({ctx.overall_verdict.value})")
        return self
