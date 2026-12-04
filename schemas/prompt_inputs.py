"""Input schemas of the five prompts.

Each class describes the variables that one prompt template takes. The YAML field `input_schema` names
the class. The registry test checks that every few-shot example in the YAML passes its class.

`Pipeline._call` (pipeline.py) validates the variables of every prompt against its class before it renders
the prompt. A failure means a bug or bad data on our side. The pipeline makes no model call, tries no
repair, and records the call with `input_valid=False`. The tests also check every few-shot example in the
YAML files against its class, so a YAML file and the code cannot drift apart.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas import constants
from schemas.common import Appetite, Factor, Level, Verdict
from schemas.inputs import CreditQuality, CurrencyExposure, Duration, InstrumentType
from schemas.outputs import InstrumentProfile


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- Prompt 1: holding_text_checker --------------------------------------------------------------
class TextCheckInput(_In):
    instrument_name: str = Field(min_length=1, max_length=200)
    factsheet_text: str | None = None   # None renders as "(no text)"


# ---- Prompt 2: instrument_profiler ---------------------------------------------------------------
class ProfilerInstrument(_In):
    """The trusted record, without `factsheet_file`."""

    id: str
    name: str
    issuer: str | None = None
    instrument_type: InstrumentType
    category: str
    currency_exposure: CurrencyExposure
    credit_quality: CreditQuality
    duration: Duration
    lock_in_years: float = Field(ge=0, le=30)
    expense_ratio_pct: float = Field(ge=0, le=10)


class ProfilerInput(_In):
    instrument: ProfilerInstrument
    factsheet_text: str | None = None   # None when P1 did not clear the factsheet
    factsheet_note: Literal["checked and usable", "not available"]


# ---- Prompt 3: risk_factor_classifier ------------------------------------------------------------
class ClassifierInput(_In):
    profile: InstrumentProfile           # the output of prompt 2
    weight_pct: float = Field(gt=0, le=100)


# ---- Prompt 4: profile_mismatch_validator --------------------------------------------------------
class MismatchInput(_In):
    appetite: Appetite
    n_holdings: int = Field(ge=1, le=30)
    counted_levels: dict[Factor, Level]
    reported_only_levels: dict[Factor, Level]

    @model_validator(mode="after")
    def _factor_is_counted_or_reported_not_both(self) -> "MismatchInput":
        both = set(self.counted_levels) & set(self.reported_only_levels)
        if both:
            raise ValueError(f"a factor cannot be counted and reported only: {sorted(f.value for f in both)}")
        return self


# ---- Prompt 5: portfolio_risk_summary ------------------------------------------------------------
class SummaryHolding(_In):
    instrument_id: str
    name: str
    weight_pct: float = Field(gt=0, le=100)
    lock_in_years: float = Field(ge=0, le=30)
    verdict: Verdict
    high_factors: list[Factor]
    reasons: list[str] = Field(min_length=1)
    factsheet_withheld: bool = False     # the few-shot examples set it. pipeline.py does not send it


class SummaryInput(_In):
    appetite: Appetite
    overall_verdict: Verdict
    disclaimer: str
    holdings: list[SummaryHolding] = Field(min_length=1)

    @model_validator(mode="after")
    def _disclaimer_is_the_fixed_sentence(self) -> "SummaryInput":
        if self.disclaimer != constants.DISCLAIMER:
            raise ValueError("disclaimer must be the fixed sentence in schemas/constants.py")
        return self
