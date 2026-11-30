# Design (frozen on Day 1)

Source: the Implementation Reference and `plan.md`. If this file and the code disagree, fix the code or change this file and note why.

## 1. Scope

- Customer self-service risk check. Output is information about risk, never buy, sell or hold advice.
- **Phase 1:** one holding per portfolio. **Now:** up to 6 holdings per request (`MAX_HOLDINGS = 6`, a latency limit; the Reference allows 1–30). The sample portfolios have 5.
- Python computes numbers and flags. LLM prompts interpret. The LLM never computes weights, totals or the overall verdict.

## 2. Python vs LLM

| Python (deterministic) | LLM prompts |
|---|---|
| Weight % of each holding | Understand the instrument from its factsheet |
| Total value, number of holdings | Tag risk factors and levels |
| Concentration flag (weight above 25%) | Compare risk with the selected appetite |
| Lock-in flag | Plain-language summary |
| Overall portfolio verdict | |

## 3. Data rules

- Synthetic data only. The holding sent from the page has only `instrument_id` and `amount`. Python joins it with `instrument_master.json` and reads the factsheet.
- Structured fields win over factsheet text. If they conflict, prompt 2 reports `data_conflict` and `conflict_note`.
- The LLM never invents a missing value. It returns `unknown`.
- Missing or empty factsheet: Python passes `None`. No crash.
- Factsheets are truncated at `FACTSHEET_MAX_CHARS = 3000`. This is a latency and token trade-off. Report it.
- If prompt 1 flags a factsheet, drop its text and use structured fields only. Show a warning.
- Do not edit factsheet files after the golden set is written.

## 4. Pipeline

1. Pydantic validates the request. A bad request is rejected with 422 before any LLM call.
2. Python enriches each holding (join master, read factsheet, weight, flags).
3. P1 text checker, then P2 profiler, then P3 classifier, then P4 mismatch validator. All per holding.
4. Python computes the overall verdict.
5. P5 writes `master_summary` and `holding_summaries[]`.
6. Every LLM output is validated, with one repair retry. First-pass and after-repair validity are logged separately.

## 5. Risk rubric (simplified simulation, not a regulated model)

Factors: market, credit, liquidity, interest_rate, concentration, currency. Levels: `Low`, `Medium`, `High`, `unknown`. `unknown` never counts as High.

| Factor | High | Medium | Low |
|---|---|---|---|
| Market | small or mid-cap equity, sector funds | large-cap equity, hybrid | FD, government bonds |
| Credit | low-rated corporate bonds | AA-rated bonds | government securities, FD |
| Liquidity | lock-in above 1 year, or hard to sell | lock-in up to 1 year | can withdraw any time |
| Interest rate | long-duration bond funds | medium duration | short duration, FD |
| Concentration | weight above 25% | 15 to 25% | below 15% |
| Currency | foreign-currency exposure | partial | none |

Python computes the weight and reads `lock_in_years` and passes them to the prompts. The model's factor levels are kept as it gives them. Python does not replace or correct them.

## 6. Verdict rules

Per holding (prompt 4 output), by appetite and the holding's factor levels. Confirmed on Day 2.

| Appetite | Match | Caution | Mismatch |
|---|---|---|---|
| Conservative | no High factor | (not used) | one or more High |
| Moderate | no High factor | exactly one High | two or more High |
| Aggressive | fewer than 3 High | 3 or more High | (not used) |

**Single-holding rule.** One holding is always 100% of the portfolio, so its concentration factor is always High. Counting it would make `Match` impossible for Conservative and Moderate, and the golden set would have no Match class for those appetites. So when the portfolio has one holding, **concentration is reported but not counted** toward the verdict. With two or more holdings it counts. This is `verdict_levels(levels, n_holdings)` in `schemas/rules.py`. The same set of levels is used for the P4 prompt input and for the golden-set labels.

Other design choices: Conservative has no Caution (a single High is a Mismatch), Aggressive has no Mismatch (it tops out at Caution), and the thresholds of 0, 1 and 3 High factors are a simplification chosen to be easy to explain.

Overall portfolio verdict (Python, `overall_verdict` in `schemas/rules.py`). **Decided and closed:**
- One holding: that holding's verdict.
- Two or more holdings: the **worst holding verdict** (`Mismatch` > `Caution` > `Match`).
- High factors are **not added up across holdings**, for any appetite (including Moderate). Each holding is judged on its own factors against the appetite table above. Example: five Moderate holdings with one High each are all `Caution`, so the portfolio is `Caution`, not `Mismatch`. Golden case P03 checks this.
- Why: the rule is simple to explain, it is what the code already does, and a portfolio-wide count would double-count a risk that the per-holding table already scores. A portfolio-wide count can be added later as a separate, reported-only figure.

## 7. Checks (no business rules)

Only two kinds of check exist:

1. **Input checks (before any model call, 422 on failure):** 1 to MAX_HOLDINGS holdings, no duplicate `instrument_id`, id pattern and length, amount above 0 and finite, `instrument_id` must exist in the master data.
2. **Schema checks on every model reply:** valid JSON, exact field names (`extra=forbid`), types, enums (levels, factors, verdicts, asset classes), length limits, list sizes, unique factors in P3. A failing reply gets one repair retry.

There are no business-rule validators and no Python overrides. The model's verdicts and levels are used as given. Python's only decisions are the inputs it passes in (weight, lock-in, which levels go into the P4 prompt) and the overall verdict (worst holding verdict).

## 8. Prompts

| # | ID | Scope | Target tokens |
|---|---|---|---|
| 1 | `holding_text_checker` | per holding | ~600 |
| 2 | `instrument_profiler` | per holding | ~900 |
| 3 | `risk_factor_classifier` (v1.0.0, v1.1.0) | per holding | ~1,400 |
| 4 | `profile_mismatch_validator` | per holding | ~1,000 |
| 5 | `portfolio_risk_summary` | per portfolio | ~800 |

Each at least 500 tokens, total at least 4,000, counted with the Qwen tokenizer. Content must be real (rubrics, rules, few-shots, schema descriptions), not padding. v1.1.0 of the classifier adds the concentration rule and 2 adversarial few-shots.

## 9. Models and serving

- Open models only, run locally with Ollama through its OpenAI-compatible endpoint. No closed model anywhere, including the judge.
- Start with one model, Qwen3-4B (the Reference models do not fit in 8 GB RAM). DeepSeek-R1-Distill-Qwen-7B and Gemma 3 4B may be added later. Temperature 0, fixed seed.
- Tags, quantisation, hardware and per-model settings live in `models/config.yaml`.
- Run one model at a time and cache raw outputs.

## 10. Evaluation (summary)

- Golden set: 24 cases (10 normal, 6 edge, 8 adversarial). Phase 1 starts with about 18 single-holding cases.
- Each prompt is scored on the correct output of the previous step. One end-to-end pass is run as well.
- Metrics: first-pass and after-repair validity, accuracy and macro-F1, injection-block rate, p50 and p95 latency, tokens.
- The judge is one of the three open models, used for summaries only. Calibrate on at least 5 hand-scored cases.
