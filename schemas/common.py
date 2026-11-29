"""Enums and small helpers used by every schema."""

from dataclasses import dataclass, field
from enum import StrEnum


class Appetite(StrEnum):
    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    AGGRESSIVE = "Aggressive"


class Level(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    UNKNOWN = "unknown"  # the LLM must use this instead of inventing a value. Never counts as High.


class Factor(StrEnum):
    MARKET = "market"
    CREDIT = "credit"
    LIQUIDITY = "liquidity"
    INTEREST_RATE = "interest_rate"
    CONCENTRATION = "concentration"
    CURRENCY = "currency"


class Verdict(StrEnum):
    MATCH = "Match"
    CAUTION = "Caution"
    MISMATCH = "Mismatch"


@dataclass(frozen=True)
class RuleContext:
    """Facts that only Python knows. Pass as `model_validate(data, context={"rules": RuleContext(...)})`.

    A field left as None means "not known here", and the rule that needs it is skipped.
    """

    appetite: Appetite | None = None
    lock_in_years: float | None = None          # P3 rule 2
    weight_pct: float | None = None             # P3 rule 3
    factor_levels: dict[Factor, Level] | None = None   # P4 rule 1 (levels from the correct P3 output)
    holding_verdicts: dict[str, Verdict] = field(default_factory=dict)  # P5: instrument_id -> P4 verdict
    overall_verdict: Verdict | None = None      # P5: computed by Python


def get_rules(info) -> RuleContext | None:
    """Read the RuleContext out of a Pydantic ValidationInfo, or None if none was given."""
    ctx = getattr(info, "context", None)
    if isinstance(ctx, dict):
        return ctx.get("rules")
    return None
