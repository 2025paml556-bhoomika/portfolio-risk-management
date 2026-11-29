"""Request and data-side models (nothing here comes from an LLM)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas import constants
from schemas.common import Appetite

CurrencyExposure = Literal["none", "partial", "foreign"]
CreditQuality = Literal["government", "AAA", "AA", "below_AA", "not_applicable"]
Duration = Literal["short", "medium", "long", "not_applicable"]
InstrumentType = Literal[
    "equity_fund", "debt_fund", "hybrid_fund", "elss_fund",
    "international_fund", "fixed_deposit", "savings_scheme",
]


class Holding(BaseModel):
    """What the page sends for each holding. Everything else is joined in by Python."""

    model_config = ConfigDict(extra="forbid")

    instrument_id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")
    amount: float = Field(gt=0, le=1_000_000_000, allow_inf_nan=False, description="Amount in INR")


class PortfolioRequest(BaseModel):
    """Body of POST /api/assess. A bad request is rejected with 422 before any LLM call."""

    model_config = ConfigDict(extra="forbid")

    holdings: list[Holding] = Field(min_length=1, max_length=constants.HARD_MAX_HOLDINGS)
    risk_appetite: Appetite

    @model_validator(mode="after")
    def _check_holdings(self) -> "PortfolioRequest":
        if len(self.holdings) > constants.MAX_HOLDINGS:  # read at call time, so tests can change it
            raise ValueError(f"at most {constants.MAX_HOLDINGS} holding(s) allowed in this version")
        ids = [h.instrument_id for h in self.holdings]
        if len(ids) != len(set(ids)):
            raise ValueError("the same instrument_id appears twice. Merge the amounts into one holding")
        return self


class InstrumentMaster(BaseModel):
    """One record of data/instrument_master.json."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    issuer: str
    instrument_type: InstrumentType
    category: str
    currency_exposure: CurrencyExposure
    credit_quality: CreditQuality
    duration: Duration
    lock_in_years: float = Field(ge=0, le=30)
    expense_ratio_pct: float = Field(ge=0, le=10)
    factsheet_file: str | None = None  # None means no factsheet


class EnrichedHolding(BaseModel):
    """A holding after Python has joined the master record and computed the numbers."""

    model_config = ConfigDict(extra="forbid")

    instrument: InstrumentMaster
    amount: float = Field(gt=0)
    weight_pct: float = Field(gt=0, le=100.0001)
    concentration_flag: bool   # weight above CONCENTRATION_THRESHOLD_PCT
    lock_in_flag: bool         # lock_in_years above 0
    factsheet_text: str | None = None  # None if missing or empty. Truncated to FACTSHEET_MAX_CHARS

    @field_validator("factsheet_text")
    @classmethod
    def _blank_is_none(cls, v: str | None) -> str | None:
        return None if v is None or not v.strip() else v
