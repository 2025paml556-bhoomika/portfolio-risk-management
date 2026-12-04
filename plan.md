# Part B Plan: Customer Portfolio Risk Assessment

PCAM ZG516 Assignment 2 Part B (Versioned Prompt Registry, 8 marks). Source: the Reference document.

## 1. What we are building

A customer sees their holdings on one page, picks a risk appetite (Conservative, Moderate or Aggressive) and clicks **Assess**. Python computes the numbers. Five versioned prompts interpret the holdings. Every LLM output is checked with Pydantic v2, with one repair retry. An evaluation harness runs a golden set on three open models and picks a model per prompt.

Marks come from the registry, schemas, golden set, harness, model comparison and report. The UI is a small extra. Keep `assess(request) -> result` as a plain function with no web code, so the UI, the harness and a CLI can all call it.

```mermaid
flowchart TD
    U[Page: holdings + appetite + Assess] --> A[POST /api/assess]
    A --> B{Pydantic validation}
    B -- invalid --> X[422, no LLM call]
    B -- valid --> C[Python: weights, concentration and lock-in flags]
    C --> D[P1 text checker]
    D --> E[P2 profiler]
    E --> F[P3 risk factor classifier]
    F --> G[P4 mismatch validator]
    G --> V[Python: overall portfolio verdict]
    V --> H[P5 summary: master + per-holding]
    H --> J[Result card]
```

## 2. Phases: one holding first, then widen

**Phase 1 (Days 1–4): portfolio with exactly one holding.** Get the whole flow working end to end on the smallest case: page, validation, prompts 1–5, result card.

**Phase 2 (after Phase 1 works, before the Day 6 model runs): portfolios with many holdings.** Lift the limit, add multi-holding data and cases.

To make Phase 2 cheap, build for a list from the start:
- `PortfolioRequest.holdings` is a list. Phase 1 enforces length 1 with one setting (`MAX_HOLDINGS = 1`), and Phase 2 raises it.
- Prompts 1–4 already run per holding, so they do not change.
- The prompt 5 schema keeps `master_summary` and `holding_summaries[]`. With one holding the list has one entry.
- The overall verdict is a Python function over a list of holding verdicts. With one holding it just returns that holding's verdict.

What differs with one holding:

| Area | Phase 1 (one holding) | Phase 2 (many holdings) |
|---|---|---|
| Weight | Always 100%, so the concentration flag is always on | Real weights, with a mix of above and below 25% |
| Overall verdict | Equals the holding's verdict | Derived from the rule table over all holdings, including Moderate's "at most one High" |
| UI | Table with one row, then result card | Full table, concurrent calls, one block per holding |
| Summary | Master and one holding block, so they will look alike | Master gives the portfolio view, blocks give the detail |
| Mock data | 3–4 single-holding portfolios (equity, bond fund, ELSS with lock-in, a holding with a bad factsheet) | The 2–3 mixed portfolios |
| Golden set | Single-holding cases | Add multi-holding cases (about 6 of the 24) |

Concentration note: in Phase 1 the "weight above 25%" rule always applies. For the classifier v1.0.0 vs v1.1.0 comparison, the P3 isolated test cases can set the weight directly (for example 10% or 40%), so the comparison does not have to wait for Phase 2.

## 3. Key decisions

1. **Scope:** prompts 1–4 run per holding. Prompt 5 runs once per portfolio.
2. **Verdicts:** `Match` (within the appetite limits), `Caution` (at the limit), `Mismatch` (over the limit). Prompt 4 gives a verdict per holding. **Python** works out the overall portfolio verdict from the appetite rule table. The LLM never decides it.
3. **Summary has two parts:** a `master_summary` for the whole portfolio, and `holding_summaries[]` with one short entry per holding under it. One LLM call returns both.
4. **Levels:** `Low`, `Medium`, `High`, `unknown`. `unknown` never counts as High.
5. **Flagged factsheet:** if prompt 1 flags it, drop it and use the structured fields only. Show a warning.
6. **Conflicting data:** structured fields win. Prompt 2 reports `data_conflict` and `conflict_note`.
7. **Ground truth:** one rubric lookup (instrument type to factor levels) plus the verdict rule table. Both live in `design.md`.
8. **Evaluating each prompt:** feed it the correct output of the previous step, so one prompt's mistake doesn't hurt the next one's score. Also run one end-to-end pass.
9. **Judge:** one of the three open models. Say in the report that this can be biased. Check it against at least 5 hand-scored cases.
10. **Provider: Ollama, running locally.** Use its OpenAI-compatible endpoint (`http://localhost:11434/v1`) with the `openai` package. On Day 1, pull the three models and check they fit in memory (see section 4). If one doesn't fit, use a smaller quantisation or an open fallback model, and document it.

## 4. Fixed by the Reference

- **Models (open only, no closed model anywhere, including the judge):** this machine is a MacBook Pro, Apple M3, 8 GB RAM, so the Reference models do not fit. We start with ONE model, Qwen3-4B (`qwen3:4b`), served by local Ollama. DeepSeek-R1-Distill-Qwen-7B and Gemma 3 4B are optional later additions, to be decided. Temperature 0, fixed seed. State the deviation from the Reference in the report.
- **Model settings:** Qwen3 thinking off (`reasoning_effort: none`, to be verified by the smoke test), `strip_think_tags=true` as a safety net. See `models/config.yaml`.
- **4 business rules:**
  1. Conservative with a High factor: the verdict cannot be `Match`.
  2. Lock-in present: the liquidity factor is required.
  3. Weight above 25%: the concentration factor is required.
  4. No buy, sell or hold advice in any summary text. The master summary must say "This is information, not investment advice."
- **Summary checks in Python:** one entry per holding, each entry's verdict matches prompt 4, and the master states the overall verdict.
- **Data:** synthetic only. About 25 instruments. Factsheets are 150–1,200 words, and a missing one becomes `None`. Do not edit factsheets after the golden set is written.

## 5. Prompts

| # | ID | Scope | Tokens |
|---|---|---|---|
| 1 | `holding_text_checker` | per holding | ~600 |
| 2 | `instrument_profiler` | per holding | ~900 |
| 3 | `risk_factor_classifier` (v1.0.0 and v1.1.0) | per holding | ~1,400 |
| 4 | `profile_mismatch_validator` | per holding | ~1,000 |
| 5 | `portfolio_risk_summary` | per portfolio | ~900 |

Total at least 4,000 tokens, each prompt at least 500, counted with the Qwen tokenizer. Version 1.1.0 of the classifier adds the concentration rule and 2 adversarial few-shots. Each YAML has a system policy, task, few-shots and an output format.

## 6. Web UI (kept simple)

- **Stack:** FastAPI plus one static HTML page. No login and no database.
- **Data:** `GET /api/holdings` loads a mock portfolio from `data/sample_portfolios.json`, with a dropdown. Phase 1 has 3–4 single-holding portfolios. Phase 2 adds 2–3 mixed ones.
- **Page:** a holdings table (name, type, amount, weight, lock-in), three appetite radio buttons with no default, and an Assess button that stays disabled until one is picked. In Phase 1 the table has one row.
- **Result card, top to bottom:**
  1. Overall verdict.
  2. Concentration and lock-in flags.
  3. Master summary.
  4. Disclaimer: "This is information, not investment advice."
  5. One block per holding: risk factor chips, verdict and short summary.
  6. A warning on any holding whose factsheet was withheld.
- **Rules:** no buy, sell or hold wording anywhere. Show a loading state. A failed holding shows "could not be assessed" and the page does not crash.
- **Speed (Phase 2):** run holdings concurrently with `asyncio`. Prompt 5 runs last.

## 7. Repo layout

```
README.md  design.md  pyproject.toml  uv.lock
registry/   prompts/*.yaml, registry.py
schemas/    input/output models + validators
pipeline.py
app/        main.py, static/index.html
data/       instrument_master.json, sample_portfolios.json, factsheets/,
            golden_set.jsonl, DATA_STATEMENT.md, GROUND_TRUTH.md (DATA_STATEMENT.md is in data/)
eval/       evaluate.py, metrics.py, judge.py, results/
models/config.yaml
token_count.py
tests/
report.pdf  (8 pages at most)
```

## 8. Build plan (7 days)

**Day 1: Setup and design**
- [ ] Run `uv sync` with network access and commit `uv.lock`.
- [ ] Write `design.md`: the decisions above, the rubric lookup and the verdict rule table.
- [ ] Install Ollama and pull the first model (`ollama pull qwen3:4b`. Other models later, if decided). Confirm the exact tags with `ollama list`.
- [ ] Fill `models/config.yaml` with the tag, quantisation and your hardware (chip and RAM). Copy `.env.example` to `.env`.
- [ ] Test whether each model gives schema-shaped JSON through the OpenAI-compatible endpoint, and whether the thinking settings take effect.
- *Done when:* a test call works on each model.

**Day 2: Schemas and data**
- [x] Pydantic v2 schemas for all 5 prompts, with Enum, nested models and field length limits. Business-rule validators were removed on purpose: only input and schema checks remain (`design.md` section 7, `PARKED_RISKS.md`). Prompt 5 output: `master_summary` plus `holding_summaries[]` (`instrument_id`, `verdict`, `summary`).
- [ ] `instrument_master.json` and factsheets: 10 clean short, 5 clean long, a few missing or gibberish, 3 conflicting, 4 injection.
- [ ] `DATA_STATEMENT.md` and unit tests (good samples pass, bad ones fail, each rule fires).
- *Done when:* all samples validate or fail as expected.

**Day 3: Registry and prompts**
- [ ] `registry.py` with `load`, `get(id, version, model)`, `list`, `render` (Jinja2).
- [ ] The 5 YAML prompts, the two classifier versions, and the model variants.
- [ ] `token_count.py` and tests (version lookup, unknown id or version, render).
- *Done when:* at least 4,000 tokens in total, with real content and not padding.

**Day 4: Pipeline, golden set and UI**
- [x] **Phase 1:** `pipeline.py` for a one-holding portfolio: Python enrichment, prompts 1–5, validation, one repair retry. Log first-pass and after-repair validity separately. Strip `<think>` tags. Handle `None` factsheets. Set `MAX_HOLDINGS = 1`.
- [x] **Phase 1:** `golden_set.jsonl` with about 18 single-holding cases (normal, edge and adversarial), each with the expected output for each prompt. For prompt 5, store expected facts, not fixed text.
- [x] `GROUND_TRUTH.md`, single-holding `sample_portfolios.json`, and the FastAPI page.
- [x] API tests with a stubbed LLM: a bad request returns 422 with no LLM call, and a good request returns a result.
- [x] **Phase 2:** `MAX_HOLDINGS` raised to 6, overall verdict for many holdings (worst holding verdict, decided in `design.md` section 6), and the mixed sample portfolios (4 portfolios of 5 holdings).
- [x] **Phase 2:** 6 multi-holding golden cases (`kind` = "portfolio"), in the same file `data/golden_set.jsonl` (24 cases in total with the 18 single-holding ones), with `tests/test_golden_portfolios.py`.
- [ ] **Phase 2 (not started, by decision):** run holdings concurrently. Holdings run one after another for now.
- *Done when:* Phase 1: you can pick an appetite, click Assess and see a result card for one holding. Phase 2: the same works for a multi-holding portfolio.

**Day 5: Evaluation harness**
- [x] `evaluate.py` and `metrics.py`, run with one command: `uv run python eval/evaluate.py --model ... --prompt-version ...`. (`--prompt-version 1.0.0` pins every prompt that has that version, `--prompt-version risk_factor_classifier=1.0.0` pins one. `--cases N01 P02` runs a subset.)
- [x] Metrics: schema validity (first pass and after repair), accuracy and macro-F1, rule violations, injection-block rate, p50 and p95 latency, tokens. Ollama has no API cost, so report latency and tokens instead, and note the hardware. Rule violations are checked offline against `schemas.rules`, never enforced at run time.
- [x] A cache for raw outputs (`results/cache/`, keyed by model, prompt files, model config and request), and per-case logs (`results/<run>/cases/<id>.json`). Outputs: `metrics.json`, `metrics.csv`, `holdings.csv`, `summary.txt`, `run.json`. Tests: `tests/test_eval_metrics.py`.
- Baseline (qwen3-4b, latest prompts, one run): P4 verdict 22/41, P3 levels 206/244, overall 13/24, first-pass validity 92%, after repair 98%, 0 leaks.
- [ ] `judge.py` for summaries. Score the master and the per-holding parts on accuracy, coherence and alignment. Hand-score at least 5 cases and check agreement.
- *Done when:* one model runs the full golden set and writes a CSV.

**Day 6: Cross-model runs**
- [ ] Run all 3 models, one at a time.
- [ ] Compare classifier v1.0.0 and v1.1.0.
- [ ] Build the results table (prompt by model).
- [ ] Error analysis with 2–3 examples each: schema break, wrong class, made-up field, `<think>` leak, refusal, injection success.
- [ ] Re-check the golden labels and log any changes. Pick a model per prompt, backed by numbers.

**Day 7: Report and packaging**
- [ ] Report (8 pages at most): Anchor, Apply, Analyse, Reflect. Include the flow diagram, the prompt inventory, the results table, the version comparison, the error analysis and the data statement.
- [ ] Say the rubric is a simplified simulation. Add the reflection and the AI-assistant declaration.
- [ ] 1–2 screenshots of the UI.
- [ ] README with the UI command (`uv run uvicorn app.main:app`) and the evaluation command. Test both from a clean clone.

If time runs short, cut Days 6 and 7 first. Keep at least 20 golden cases.

## 9. Main risks

- A model doesn't fit in your RAM, or runs too slowly. Check on Day 1 and document any smaller quantisation or substitute.
- Local runs are slow, and Ollama loads one model at a time. Run one model at a time, cache outputs, and start the Day 6 runs early.
- Local quantised models can differ from hosted ones. Record the exact tag and quantisation, and mention this in the report.
- DeepSeek `<think>` tags break the JSON. Strip them and count the leaks as an error type.
- The golden labels and the prompts are written by the same person. Re-check the labels on another day and mention it in the reflection.

## 10. Final checklist

- [ ] No closed model anywhere, including the judge (minus 2).
- [ ] One command reproduces the evaluation (minus 1).
- [ ] No real personal data (minus 1).
- [ ] At least 4 prompts, 4,000 tokens in total, none under 500, and one prompt with 2 versions.
- [ ] `uv.lock` committed and `.env` not committed.
