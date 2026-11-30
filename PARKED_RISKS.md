# Parked risks (for later review)

Status: **parked, not fixed.** Decision: the pipeline keeps only input checks and schema checks. No business-rule
validators and no Python overrides (see design.md section 7). The items below are the known consequences of that
decision. Review them before any real use.

## Context

- Request `2a2a2db4`: P4 returned `Match` for `EQ_LC_01` (Conservative, concentration High). Fixed by P4 v1.1.0
  (prompt only). Verified on request `173ffd31` and again after the removal (request `82da8731`: status ok,
  5/5 assessed, overall Mismatch, 21 calls, no retries).
- That fix covers that failure only. It is not a general guarantee.

## Parked items

| # | Risk | Effect now | Removed check | Review question |
|---|------|-----------|---------------|-----------------|
| R1 | Wrong verdict reaches the customer, e.g. `Match` for a Conservative customer with a High factor | Nothing catches or retries it | RULE1 | Is prompt-only enough, or do we need a check or a warning flag? |
| R2 | P5 summary may contain buy/sell/hold advice | Not flagged | RULE4 (advice regex) | Is this acceptable for the intended use (legal/regulatory)? Injection attacks on factsheets are also less contained |
| R3 | P5 may omit the disclaimer sentence | Not flagged. The UI still shows the disclaimer from its own metadata, so the page is fine, but API users see the raw summary | RULE4 (disclaimer) | Should the API response carry the disclaimer separately? |
| R4 | P5 may contradict P4 (verdict per holding, missing or extra holding, overall verdict not named) | Accepted as is | P5 cross-checks | Should P5 verdicts be taken from Python rather than from the model? |
| R5 | P3 may omit `liquidity` (lock-in) or `concentration` (weight above 25%) | Accepted. The P4 input then lacks that factor | RULE2, RULE3 | Does a missing factor change verdicts? |
| R6 | P3 concentration / liquidity levels may be wrong (e.g. 1-year FD rated liquidity High) | Kept as given, no warning | `_apply_python_levels` | Do we want a report-only warning instead of a correction? |
| R7 | P1 `injection_suspected` without an excerpt, P2 `data_conflict` without a note | Accepted | P1 / P2 consistency checks | Is the missing audit trail acceptable? |
| R8 | No visibility of wrong levels or verdicts in logs | Only the golden-set evaluation can measure accuracy | "differs from rule table" warning | Run the golden set and decide if the numbers are acceptable |

## Suggested review steps

1. Run the golden set (`data/golden_set.jsonl`) end to end with the current prompts. Record per-prompt accuracy
   for P3 levels, P4 verdicts and P5 consistency.
2. For each item above, decide: accept, add a prompt change, or add a report-only warning (no override).
3. Keep any chosen fix consistent with the rule: no Python overrides of model output.
4. Update design.md section 7 with the decisions.

## Still in place (not parked)

- Input checks (422 before any model call) and schema checks on every model reply, with one repair retry.
- `verdict_levels` (which levels go into the P4 prompt) and `overall_verdict` (worst holding verdict).
- `concentration_level`, `liquidity_level`, `expected_verdict` in `schemas/rules.py`: offline only (golden set
  labels, smoke script, tests). The pipeline does not call them.
