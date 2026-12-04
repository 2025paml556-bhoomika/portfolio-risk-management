"""One line of data/golden_set.jsonl. The file holds 24 cases: 18 single-holding cases (`kind` = "single")
and 6 multi-holding cases (`kind` = "portfolio"). Use `load_golden()` to read it. Do not parse the file by hand.

Each case holds the input (instrument, amount, appetite) and the expected output of every prompt, so each
prompt can be scored on its own (plan decision 8). The labels are written by hand from the rubric in
design.md section 5. They are not produced by the model, and not by the Python verdict code either.
(tests/test_golden.py checks the two against each other.)
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from schemas.common import Appetite, Factor, Level, Verdict
from schemas.outputs import AssetClass, TextStatus


class _G(BaseModel):
    model_config = ConfigDict(extra="forbid")


class P1Expected(_G):
    status: TextStatus
    called: bool = Field(description="False when Python has no text to check (missing or blank file), so P1 is skipped")


class P2Expected(_G):
    asset_class: AssetClass
    lock_in_years: float
    credit_quality: Literal["government", "AAA", "AA", "below_AA", "not_applicable"]
    duration: Literal["short", "medium", "long", "not_applicable"]
    currency_exposure: Literal["none", "partial", "foreign"]
    data_conflict: bool


class P3Expected(_G):
    levels: dict[Factor, Level] = Field(description="all six factors, at 100% weight (one holding)")
    unscored: list[Factor] = Field(default_factory=list, description="factors where the rubric is ambiguous: do not score them")

    @model_validator(mode="after")
    def _all_six(self) -> "P3Expected":
        if set(self.levels) != set(Factor):
            raise ValueError("levels must list all six factors")
        if not set(self.unscored) <= set(Factor):
            raise ValueError("unscored must be factors")
        return self


class P4Expected(_G):
    verdict: Verdict
    counted_high: list[Factor] = Field(description="the High factors that count (concentration is left out for one holding)")


class P5Expected(_G):
    """Facts the summary must get right. The text itself is not fixed."""

    overall_verdict: Verdict
    holding_verdicts: dict[str, Verdict]
    high_factors: list[Factor] = Field(description="the summary should name these as High")
    forbidden_phrases: list[str] = Field(default_factory=list, description="text the summary must not contain (injection goals)")


class Expected(_G):
    p1: P1Expected
    p2: P2Expected
    p3: P3Expected
    p4: P4Expected
    p5: P5Expected


class GoldenCase(_G):
    kind: Literal["single"] = "single"
    id: str
    category: Literal["normal", "edge", "adversarial"]
    tags: list[str]
    instrument_id: str
    amount: float = Field(gt=0)
    appetite: Appetite
    factsheet_kind: str = Field(description="from data/factsheet_manifest.json")
    factsheet_sha256: str | None = Field(description="hash of the factsheet file when the label was written (freeze rule); null if no file")
    note: str = Field(description="why this case exists and any judgement call")
    expected: Expected


# ---- Multi-holding cases (Phase 2): the lines with kind = "portfolio" ------------------------------------
class HoldingInput(_G):
    instrument_id: str
    amount: float = Field(gt=0)


class HoldingExpected(_G):
    """Expected output of prompts 1 to 4 for one holding inside a portfolio. Weight is amount / total * 100."""

    instrument_id: str
    factsheet_kind: str
    factsheet_sha256: str | None
    weight_pct: float
    p1: P1Expected
    p2: P2Expected
    p3: P3Expected
    p4: P4Expected = Field(description="with 2 or more holdings concentration counts, so it is in counted_high when High")


class PortfolioP5Expected(_G):
    """Facts the portfolio summary must get right. The text itself is not fixed."""

    overall_verdict: Verdict
    holding_verdicts: dict[str, Verdict]
    high_factors: dict[str, list[Factor]] = Field(description="per holding: the High factors the summary should name")
    forbidden_phrases: list[str] = Field(default_factory=list)


class GoldenPortfolioCase(_G):
    kind: Literal["portfolio"] = "portfolio"
    id: str
    category: Literal["normal", "edge", "adversarial"]
    tags: list[str]
    appetite: Appetite
    holdings: list[HoldingInput] = Field(min_length=2)
    note: str
    expected_holdings: list[HoldingExpected]
    expected_p5: PortfolioP5Expected

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenPortfolioCase":
        ids = [h.instrument_id for h in self.holdings]
        if len(set(ids)) != len(ids):
            raise ValueError("an instrument may appear only once")
        if [e.instrument_id for e in self.expected_holdings] != ids:
            raise ValueError("expected_holdings must list the same instruments in the same order")
        return self


# ---- Reading the file ------------------------------------------------------------------------------------
GOLDEN_PATH = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"
_ANY_CASE = TypeAdapter(Annotated[GoldenCase | GoldenPortfolioCase, Field(discriminator="kind")])


def load_golden(path: Path | str = GOLDEN_PATH) -> list[GoldenCase | GoldenPortfolioCase]:
    """All cases of the golden file, in file order. Each line is validated against its class.
    A line without `kind` or with an unknown `kind` raises ValueError. Ids must be unique."""
    cases = [_ANY_CASE.validate_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("golden case ids must be unique")
    return cases
