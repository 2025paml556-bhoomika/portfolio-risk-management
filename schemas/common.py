"""Enums and small helpers used by every schema."""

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
