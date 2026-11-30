"""Output models for the five prompts. Every LLM reply is validated against one of these.

Schema checks only: field names, types, enums, lengths and counts, and `extra=forbid`.
There are no business rules here. The model's verdicts and levels are kept as it gave them.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.common import Factor, Level, Verdict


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
        return v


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
