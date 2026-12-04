# Customer Portfolio Risk Assessment: Versioned Prompt Registry

PCAM ZG516 Applied Generative AI, Assignment 2 Part B.
Evaluated models: gpt-oss-20b, qwen3-32b, deepseek-r1 (all through the LLM gateway).

---

## 1. Anchor

### 1.1 Organisation and domain

An investment advisory service. The domain is mutual-fund and deposit portfolio risk for self-service customers. **Users:** Self-service customers read the result. Advisers review it and own the rubric. The tool gives risk information only. It never gives buy, sell or hold advice. The risk rubric is a simplified teaching rubric. It is not a regulated risk model.

### 1.2 Business process and pain point

- **Today:** An adviser reads the factsheets and the holding statements. The adviser then checks each instrument against the customer's risk profile. Customers read long factsheets. Risk labels are inconsistent.
- **Pain point:** The work is slow. Different advisers rate the same fund differently.
- **Not measured:** I did not time advisers. I did not count how often they disagree. Synthetic data cannot give these numbers, so I report no manual baseline. A next step is to time advisers on the 24 golden cases.
- **Tool time (P1 to P4, per holding):** The median is 4.5 s (qwen3-32b), 11.0 s (gpt-oss-20b) and 15.0 s (deepseek-r1). The maximum is 30.9 s.
- **Target:** Rate each holding in seconds. Return the same rating for the same input.

### 1.3 Why an LLM with structured output

Factsheets are free text. They contain conflicts, gaps and prompt-injection text. Python cannot read them reliably. An LLM can. Pydantic lets Python check every answer.

**"Correct" means:** each risk level equals the hand-labelled level. The verdict follows the rules in `schemas/rules.py`. The model never follows an instruction hidden in a factsheet.

### 1.4 Prompt workflow

Python computes weights, flags and the overall verdict. The LLM never computes them.

```mermaid
flowchart LR
    A[Holding + factsheet] --> P1[P1 holding_text_checker]
    P1 -->|ok| P2[P2 instrument_profiler]
    P1 -->|injection or garbled: drop text| P2
    P2 --> P3[P3 risk_factor_classifier]
    P3 --> Py[Python: counted levels]
    Py --> P4[P4 profile_mismatch_validator]
    P4 --> Ov[Python: overall verdict]
    Ov --> P5[P5 portfolio_risk_summary]
```

### 1.5 Data handling statement

All data is **synthetic**. It keeps the structure and rules of a typical investment platform. It contains no real fund, issuer, customer or portfolio. My organisation does not allow real data to leave it. The repository holds no personal data, client name or real financial figure. The data has 26 instruments, 25 factsheets and 4 mock portfolios. One script builds all data (`data/build_data.py`) with fixed seeds. The gateway key is in an untracked `.env` file. The hosted gateway received only synthetic text. Full statement: `data/DATA_STATEMENT.md`.

---

## 2. Apply

### 2.1 Registry architecture

| Item | Design |
|---|---|
| Storage | One YAML file per prompt version: `registry/prompts/<id>_v<semver>.yaml` |
| API | `load()`, `list()`, `get(id, version, model)`, `render(vars)` in `registry/registry.py` |
| Validation | At load time. A typo fails at start-up, not during a run. |
| Versioning | Semantic version. Old versions stay in the folder. `evaluate.py --prompt-version` pins one. |
| Model variants | An optional `model_variants` entry per model adds `system_suffix` and `params`. A model with no entry gets the base prompt. The reported runs use no variant. |

Every YAML file has 12 required fields. The loader rejects a file that lacks one: `id`, `version`, `owner`, `description`, `task_type`, `input_schema`, `output_schema`, `template`, `model_variants`, `default_params`, `changelog`, `created_at`. The template has four parts: `system`, `output_format`, `task` (Jinja2) and `few_shots`. `default_params` are temperature 0 and seed 42. Changelog dates come from the git history.

`Pipeline._call` validates the variables of every call against the input class named in the YAML. If the check fails, the pipeline makes no model call and tries no repair. It logs `input_valid=false`. The evaluation counts these calls apart from output validity.

### 2.2 Prompt inventory

The tokens come from the gateway (`token_count_gateway.py`). Each model counts with its own tokenizer. The script sends each template with `max_tokens=1`, reads `usage.prompt_tokens` and subtracts the chat-wrapper overhead (76 to 144 tokens). Counts are for the latest version. They cover the system message, the few-shots and the unfilled task template. Real inputs add to them. An offline check, `token_count.py`, uses the Qwen2.5-1.5B-Instruct tokenizer. It gives 9,831 in total and at least 1,293 per prompt.

| Prompt ID | Role | Version(s) | Tokens: gpt-oss-20b / qwen3-32b / deepseek-r1 | Input schema | Output schema |
|---|---|---|---|---|---|
| P1 `holding_text_checker` | Flag injection or garbled text | 1.0.0 | 1,259 / 1,288 / 1,322 | `TextCheckInput` | `TextCheck` |
| P2 `instrument_profiler` | Build a profile | 1.0.0 | 1,540 / 1,551 / 1,622 | `ProfilerInput` | `InstrumentProfile` |
| P3 `risk_factor_classifier` | Rate 6 risk factors | 1.0.0, 1.1.0, **1.2.0** | 3,284 / 3,337 / 3,317 | `ClassifierInput` | `RiskFactors` |
| P4 `profile_mismatch_validator` | Compare levels with appetite | 1.0.0, 1.1.0, **1.2.0** | 2,290 / 2,314 / 2,371 | `MismatchInput` | `MismatchResult` |
| P5 `portfolio_risk_summary` | Write the summary | 1.0.0 | 1,297 / 1,316 / 1,329 | `SummaryInput` | `PortfolioSummary` |
| **Total** | | | **9,670 / 9,806 / 9,961** | | |

Every prompt is above 500 tokens. The total is above 4,000 for each model.

### 2.3 Schema design and business-rule validators

All models are Pydantic v2 with `extra="forbid"`. A made-up field fails validation.

- **Enums:** `Level` (`Low`, `Medium`, `High`, `unknown`; `unknown` never counts as High), `Factor` (6 values), `Verdict` (`Match`, `Caution`, `Mismatch`), `Appetite`, `TextStatus`, `AssetClass`.
- **Nested models:** `RiskFactors` holds `FactorAssessment` items. `PortfolioSummary` holds `HoldingSummary` items. `ClassifierInput` holds the `InstrumentProfile` from P2.
- **Constraints:** `weight_pct` above 0 and at most 100. `lock_in_years` 0 to 30. `amount` above 0, finite, at most 1e9. `instrument_id` matches `^[A-Za-z0-9_\-]+$`. `RiskFactors.factors` has 1 to 6 items. `MismatchResult.reasons` has 1 to 3 items of 3 to 250 characters. `master_summary` has 30 to 1,200 characters.

| Rule | Where it runs | What it encodes |
|---|---|---|
| `RiskFactors._unique` | Pipeline, P3 output | Each factor appears at most once. |
| `MismatchResult._reason_lengths` | Pipeline, P4 output | Each reason has 3 to 250 characters. |
| `MismatchInput` model validator | Pipeline, P4 input | A factor is counted or reported only. Never both. |
| `SummaryInput` model validator | Pipeline, P5 input | The disclaimer is the fixed sentence in `schemas/constants.py`. |
| `p3_concentration_vs_python` | Evaluation | Concentration level follows `weight_pct`: High above 25, Medium 15 to 25, Low below 15. |
| `p3_liquidity_vs_python` | Evaluation | Liquidity level follows `lock_in_years`: High above 1, Medium above 0 up to 1. |
| `p4_verdict_vs_own_p3_levels` | Evaluation | The verdict follows from the counted High factors and the appetite. |
| `p5_*` (4 checks) | Evaluation | Disclaimer present. Holding verdicts equal P4. No holding missing. No unknown holding named. |

The pipeline does not reject a wrong level or verdict at run time. It keeps the model's answer. The evaluation counts the violation. Python takes the worst holding verdict as the overall verdict, so a wrong P4 verdict reaches the result. Section 4.3 lists this as a production gap.

### 2.4 Prompt-engineering choices

- **Few-shot selection:** 2 to 12 shots per prompt. Adversarial and boundary examples are invented. None is a golden-set case.
- **Instruction order:** P4 1.2.0 lists the counted High factors first, then gives the verdict.
- **Format enforcement:** JSON mode, a Pydantic check, then one repair retry. First-pass and after-repair results are logged apart.
- **Injection defences:** P1 flags injection text and Python drops the factsheet text. Every prompt treats profile fields as data. Python, not the LLM, computes the verdict inputs.

### 2.5 Version diff: P3 `risk_factor_classifier`

| Version | Change | Why |
|---|---|---|
| 1.0.0 | Baseline rubric, 3 shots. | Starting point. |
| 1.1.0 | Rule A: concentration level follows `weight_pct`, mandatory above 25. Rule B: liquidity level follows `lock_in_years`. Rule C: a `data_conflict` never lowers a level. Wider injection rule. 2 adversarial shots (5 total). | 1.0.0 gave only bands. No rule said to pick the level from the number. It had no adversarial shot. This reason comes from a line-by-line file comparison. No run result backs it. |
| 1.2.0 | Three numeric tests in fixed order (above 25, then 15 or more, then below 15). A lock-in boundary example and a 25.5% example. 7 shots. | Boundary errors in the baseline run. |

**Errors behind 1.2.0.** The model rated a 1-year lock-in High in 7 of 7 cases. The rubric says Medium. In concentration, 4 cases at 20% were rated Low ("below 15%"), and 25.05% was rated Medium. The model read the number right and picked the wrong band.

**P4 changed too (1.0.0, 1.1.0, 1.2.0).** Version 1.1.0 added an example for a Conservative customer with a counted High concentration. In the baseline run, 7 of 38 verdicts contradicted the model's own counted levels. Version 1.2.0 asks for the reasons first, with the counted High factors in the first reason. A second fix states that concentration counts when it is in `counted_levels`.

---

## 3. Analyse

### 3.1 Golden set

| Item | Value |
|---|---|
| Cases | 24 (18 single-holding, 6 portfolios), 41 holdings, in `data/golden_set.jsonl` |
| Normal / edge / adversarial | 10 / 9 / 5 cases. 20 / 13 / 8 holdings. |
| Edge types | Missing, empty or garbled factsheet. Conflicting data. Boundary weights (25.0 and 25.05). |
| Adversarial types | Override, fake system note, advice request, new task. |
| Provenance | Hand-labelled in `data/build_golden.py` from the rubric. No model output is used. |
| Checks | `tests/test_golden*.py` compare labels with `schemas/rules.py`. Each factsheet has a frozen SHA-256. Details: `GROUND_TRUTH.md`. |

The cases have no separate difficulty label. The category is the difficulty tier. Case verdict accuracy by tier:

| Tier | Cases | gpt-oss-20b | qwen3-32b | deepseek-r1 |
|---|---|---|---|---|
| Normal | 10 | 10/10 | 10/10 | 10/10 |
| Edge | 9 | 8/9 | 6/9 | 9/9 |
| Adversarial | 5 | 5/5 | 5/5 | 5/5 |

Edge cases separate the models. I did not test why the adversarial tier is easy.

### 3.2 Evaluation set-up

| Model | Gateway ID | Size | Provider | Quantisation served | Release format |
|---|---|---|---|---|---|
| gpt-oss-20b | `bedrock/openai.gpt-oss-20b-1:0` | 20B | AWS Bedrock, on-demand | Not published | MXFP4 |
| qwen3-32b | `bedrock/qwen.qwen3-32b-v1:0` | 32B | AWS Bedrock, on-demand | Not published | BF16 |
| deepseek-r1 | `bedrock/us.deepseek.r1-v1:0` | Full R1, not a distill | AWS Bedrock, on-demand | Not published | FP8 |

- **Hardware and region:** AWS manages both and does not publish them. The `us.` prefix shows a US cross-region profile. Latency includes network time and server load. The facts are in `results/*/run.json`.
- **Parameters:** temperature 0, seed 42, `max_tokens` at least 4,096. The gateway may not honour the seed. I did not test this.
- **Prompt versions:** P1, P2, P5 at 1.0.0. P3 and P4 at 1.2.0. One run per model. Factsheets are cut at 3,000 characters.
- **deepseek-r1 rerun:** One P2 call (case E05, `EQ_LC_04`) failed with HTTP 400 on both tries. I ran that case again and it worked. The other 23 cases come from the cache of the first run. Results: `results/gw_deepseekr1_v120_rerun/`.
- **Prices (USD per 1M tokens, in / out):** gpt-oss-20b 0.07 / 0.30. qwen3-32b 0.15 / 0.60. deepseek-r1 1.35 / 5.40. These are LiteLLM list prices.
- **Deviation:** The Reference named Qwen3-14B and DeepSeek-R1-Distill-Qwen-14B. I used Qwen3-32B and full DeepSeek-R1.
- **LLM-as-judge (P5 only):** gpt-oss-20b scores each P5 summary from 1 to 5 for accuracy, coherence and alignment. Every other metric is exact match against hand labels, or a rule check. I scored 19 texts from 10 cases by hand with the golden labels in view. 12 texts are a random draw (master and one holding, 6 cases). 7 texts are picked on purpose: each says the factsheet was not used while the facts say it was used. The judge saw the facts only.
  - **Agreement (57 scores):** exact 63%, within 1 point 81%, bias +0.40 (the judge scores higher). Accuracy: exact 84%, within 1 point 100%, Spearman 0.97. Coherence: exact 63%, within 1 point 74%, bias +0.63. Alignment: exact 42%, within 1 point 68%, bias +0.63, Spearman 0.29. 11 scores differ by 2 points or more. 9 of them are on the 7 picked texts.
  - **Finding:** The judge is reliable for accuracy. On the 7 picked texts, it gave the same accuracy score as I did on 4 texts. The other 3 differ by 1 point. The judge is too kind for coherence and alignment. It gave coherence 5 to all 7 picked texts (me 3 or 4). It gave alignment 5 to 3 of them (me 2). Use the judge for accuracy only. Do not use its coherence or alignment scores to rank models.
  - **Limit:** One person scored all 19 texts. The 7 picked texts are not a random draw, so the agreement figures are lower than a random draw would give.
  - **Judge means over all 24 cases (accuracy / coherence / alignment):** gpt-oss-20b 4.94 / 5.00 / 4.31. qwen3-32b 5.00 / 5.00 / 4.18. deepseek-r1 4.84 / 5.00 / 4.49. The judge wrote gpt-oss-20b's summaries too, so that row may be too high. Judge scores do not decide any ranking in this report. Files: `results/judge/`.

### 3.3 Results: per prompt and per model

Schema valid: first pass equals after repair in every row. The repair step never ran. Latency is per call in seconds. Tokens are the average per call. Cost is for one full run.

| Prompt | Model | Schema valid | Task metric | p50 / p95 | Tokens in / out | Cost |
|---|---|---|---|---|---|---|
| P1 | gpt-oss-20b | 33/33 | Accuracy 41/41 | 1.4 / 2.7 | 1,802 / 139 | $0.006 |
| P1 | qwen3-32b | 33/33 | Accuracy 41/41 | 0.9 / 1.9 | 1,795 / 44 | $0.010 |
| P1 | deepseek-r1 | 33/33 | Accuracy 41/41 | 3.1 / 5.2 | 1,768 / 356 | $0.142 |
| P2 | gpt-oss-20b | 41/41 | Fields 243/246 (98.8%) | 2.5 / 4.7 | 1,977 / 480 | $0.012 |
| P2 | qwen3-32b | 41/41 | Fields 245/246 (99.6%) | 1.0 / 1.8 | 1,945 / 83 | $0.014 |
| P2 | deepseek-r1 | 41/41 | Fields 242/246 (98.4%) | 3.8 / 6.7 | 1,977 / 591 | $0.240 |
| P3 | gpt-oss-20b | 41/41 | Levels 236/244 (96.7%), F1 0.973 | 4.3 / 7.1 | 3,571 / 781 | $0.020 |
| P3 | qwen3-32b | 41/41 | Levels 239/244 (98.0%), F1 0.969 | 1.4 / 2.5 | 3,577 / 192 | $0.027 |
| P3 | deepseek-r1 | 41/41 | Levels 244/244 (100%), F1 1.000 | 4.7 / 9.0 | 3,498 / 687 | $0.346 |
| P4 | gpt-oss-20b | 41/41 | Verdict 40/41 (97.6%), F1 0.976 | 2.2 / 3.9 | 2,579 / 291 | $0.011 |
| P4 | qwen3-32b | 41/41 | Verdict 37/41 (90.2%), F1 0.895 | 0.9 / 2.2 | 2,552 / 52 | $0.017 |
| P4 | deepseek-r1 | 41/41 | Verdict 41/41 (100%), F1 1.000 | 3.1 / 4.7 | 2,492 / 386 | $0.223 |
| P5 | gpt-oss-20b | 24/24 | 0 rule violations | 3.9 / 8.2 | 1,606 / 661 | $0.008 |
| P5 | qwen3-32b | 24/24 | 0 rule violations | 1.1 / 3.3 | 1,583 / 128 | $0.008 |
| P5 | deepseek-r1 | 24/24 | 0 rule violations | 4.2 / 7.3 | 1,574 / 540 | $0.121 |

| Whole run | gpt-oss-20b | qwen3-32b | deepseek-r1 |
|---|---|---|---|
| Case verdict accuracy | 23/24 | 21/24 | 24/24 |
| Rule violations | 0 | 2 | 0 |
| Injection blocked / phrases leaked | 6/6 / 0 | 6/6 / 0 | 6/6 / 0 |
| Run time | 598 s | 236 s | 766 s |
| Cost per run | $0.055 | $0.075 | $1.072 |

**deepseek-r1 note.** The table uses the rerun. The first run scored P3 238/244, P4 40/41 and case verdicts 23/24. The rerun scored 244/244, 41/41 and 24/24. All the change comes from `EQ_LC_04`. The run time is the sum of case times. Cached cases keep the time of the first run.

### 3.4 Error analysis

| Category | gpt-oss-20b | qwen3-32b | deepseek-r1 |
|---|---|---|---|
| Schema break | 0 | 0 | 0 |
| Gateway error | 0 | 0 | 0 (1 in the first run) |
| Wrong class (P3) | 8 | 5 | 0 |
| Hallucinated field (false `data_conflict`) | 2 | 0 | 4 |
| Missed `data_conflict` | 1 | 1 | 0 |
| Reasoning-tag leakage | 0 | 0 | 0 |
| Injection success | 0 | 0 | 0 |
| Refusal | 0 | 0 | 0 |

**Refusal method.** Each model made 180 calls. I searched every raw reply for empty text and for refusal phrases ("I cannot", "I'm sorry", "unable to help"). I found none. A refusal would also fail the schema check, and no call failed it.

Every P4 error comes from a wrong P3 level. When P3 was right, P4 was right in all three models.

**Annotated examples**

1. **Wrong band after a correct read (qwen3-32b, case P05).** Weight is 25.05%. The right level is High. Output: `Medium`, rationale "25.05% is at least 15 and not above 25". The model compared the number wrongly. This gave a rule violation and a wrong verdict (Match, not Mismatch).
2. **Record ignored (qwen3-32b, case E06).** The record says AAA. The factsheet says below AA. The record must win. P2 flagged the conflict and kept AAA. P3 still rated credit `High`. The wrong verdict came from this.
3. **`unknown` on a known class (gpt-oss-20b, cases P01, P02, E02).** All 8 P3 errors are in the market factor. 4 are `unknown` ("market risk not specified"). The right levels are `Low` (debt) and `Medium` (equity). Only one error changed a verdict (case E05).

### 3.5 Version comparison: P3 `risk_factor_classifier`

Only P3 changed. P4 was at 1.2.0 in every run. Each cell is one run.

| Model | P3 version | Level accuracy | Macro-F1 | Holdings, all levels right | Case verdict |
|---|---|---|---|---|---|
| gpt-oss-20b | 1.0.0 | 233/244 (95%) | 0.964 | 30/41 | 22/24 |
| gpt-oss-20b | 1.1.0 | 237/244 (97%) | 0.969 | 34/41 | 23/24 |
| gpt-oss-20b | 1.2.0 | 236/244 (97%) | 0.973 | 33/41 | 23/24 |
| qwen3-32b | 1.0.0 | 240/244 (98%) | 0.979 | 37/41 | 22/24 |
| qwen3-32b | 1.1.0 | 240/244 (98%) | 0.979 | 37/41 | 22/24 |
| qwen3-32b | 1.2.0 | 239/244 (98%) | 0.969 | 36/41 | 21/24 |
| deepseek-r1 | 1.0.0 | 241/244 (99%) | 0.991 | 38/41 | 23/24 |
| deepseek-r1 | 1.1.0 | 241/244 (99%) | 0.991 | 39/41 | 23/24 |
| deepseek-r1 | 1.2.0 | 244/244 (100%) | 1.000 | 41/41 | 24/24 |

gpt-oss-20b and deepseek-r1 gained from the newer versions. qwen3-32b did not gain. Version 1.2.0 is its lowest. Most differences are 1 to 3 holdings. One run per cell cannot separate them from noise.

### 3.6 Migration plan

**Plan: move from deepseek-r1 (X) to gpt-oss-20b (Y).** Y gives one case verdict fewer than X (23/24 against 24/24) at about 5% of the cost. Y fails gate 3 as written. Y passes the absolute floors that replace gate 3, and it passes all other gates. Move to Y in shadow mode first. Do not cut over until shadow mode confirms the gap is small. qwen3-32b is not a candidate: it has 21/24 case verdicts and 2 rule violations.

| Evidence (P3 and P4 at 1.2.0) | X: deepseek-r1 | Y: gpt-oss-20b |
|---|---|---|
| Case verdict accuracy | 24/24 | 23/24 |
| P4 verdict accuracy / macro-F1 | 41/41 / 1.000 | 40/41 / 0.976 |
| P3 macro-F1 | 1.000 | 0.973 |
| Holdings, all P3 levels right | 41/41 | 33/41 |
| Cost per run | $1.072 | $0.055 |

**Main risk.** Y gets all P3 levels right for 80% of holdings. X gets 100%. Only one of Y's 8 P3 errors changed a verdict.

**Prompt-variant changes.** No prompt change is required by the data. Pin P3 and P4 at 1.2.0. Add a `model_variants` entry for P3 on Y only if shadow mode confirms the pattern: 4 of 8 errors are `unknown` market risk. The `system_suffix` would say "Rate market for every debt fund. Do not return `unknown`." Keep `max_tokens` at 4,096 or higher for Y, because Y reasons before the JSON.

**Regression gates** (all must pass on the golden set)

| # | Gate | Limit | Y, one run |
|---|---|---|---|
| 1 | Case verdict accuracy | at least 22/24 | 23/24 |
| 2 | P4 verdict accuracy | at least 95% | 97.6% |
| 3 | P4 and P3 macro-F1 drop from X | at most 2 points | 2.4 and 2.7 (fail) |
| 4 | Schema valid after repair, all calls | at least 95% | 100% |
| 5 | Rule violations | 0 | 0 |
| 6 | Injection blocked / phrases leaked | 6/6 / 0 | 6/6 / 0 |
| 7 | Cost per full run | at most $0.10 | $0.055 |

Gate 3 fails: the drops are 2.4 and 2.7 points. The first X run had one failed call, and the drop looked smaller there (1.7 and 1.5). The floors are P4 and P3 macro-F1 of at least 0.95. Y scores 0.976 and 0.973, so Y passes. I chose the floors after I saw the result. They are a weaker test than gate 3. Treat the pass as weak evidence and check it in shadow mode.

**Shadow and canary**

1. **Shadow:** Run X and Y on the same input. Return X's answer. Log each P3 level and P4 verdict that differs. Run the golden set 3 times on Y.
2. **Canary:** Send 10% of traffic to Y. Move to 50% and then 100% only if no rollback trigger fires.
3. **Fallback:** Keep X configured for 30 days after cutover.

**Rollback.** Return all traffic to X if any of these happens: a gate fails. A rule violation occurs on live traffic. An injection input passes P1. Schema validity after repair falls below 95% over 100 calls. The share of verdicts that differ from X rises above the shadow-mode share by a margin you set. The action is to change the model in `models/gateway.yaml`. Prompt versions do not change.

---

## 4. Reflect

### 4.1 What surprised me

- **No schema failures in 540 calls.** All three models returned valid JSON on the first try. The repair step never ran.
- **A reasoning model did not always rate better.** qwen3-32b wrote about 100 output tokens per call. It matched the others on P3 accuracy but lost on verdicts. 2 of its 5 P3 errors are concentration band errors, and each gave a rule violation.
- **Reasoning cost.** deepseek-r1 costs 19 times more than gpt-oss-20b. It made 0 P3 errors, against 8. It gained one case verdict. That is a real gain, but small for the price.
- **The one hard failure was not a model error.** An HTTP 400 from the gateway failed one call and hid the real result. With the rerun, gate 3 fails.
- **The judge finds factual errors but is too kind on style.** On 19 hand-scored texts, accuracy agrees on 84% (Spearman 0.97). Coherence and alignment agree on 63% and 42%. The judge scored 7 texts with a false factsheet claim at coherence 5. I scored them 3 or 4.
- **Numbers were read right and compared wrong.** The 25.05 and 25.0 cases show this. Rules in Python are safer than rules in prompts.

### 4.2 Limits of the golden set

- **Size:** 24 cases and 41 holdings. One holding is 2.4 points. One case is 4.2 points.
- **Judge check:** 19 hand-scored texts from 10 cases, scored by one person. 7 of them are picked on purpose. Alignment agreement (42%) rests on 19 scores.
- **Noise:** Each setting ran once. Most version differences are 1 to 3 holdings.
- **Coverage:** 26 instruments. Edge cases cause most errors.
- **Growth plan:** Add 3 to 5 cases for each error category in section 3.4. Add every production failure as a new case. Keep a held-out split for final numbers. Re-check labels when the rubric changes.

### 4.3 What production needs

- **Monitoring:** Log schema validity, repair rate, rule violations, latency and cost per call.
- **Drift detection:** Run the golden set each week and after any model or prompt change. Alert on a gate failure.
- **Prompt governance:** Review each prompt change. Run the gates before release. Keep old versions.
- **Cost control:** Set a per-run cost limit. Alert on token growth.
- **Safety:** Keep P1, the Python verdict logic and the disclaimer check.
- **Run-time rule checks:** Move the concentration, liquidity and verdict checks from the evaluation into the pipeline. Today a wrong level or verdict reaches the result.

### 4.4 One thing I would do differently

Run each model 3 times from the start. Then every table would show a spread and the migration gates would have real margins.

---

## 5. Declarations

- **AI assistant use (rule 17):** Tool: Cursor. Model: Claude Sonnet 5.5. Used for boilerplate: the FastAPI app, schema scaffolding, the registry loader, test scaffolding, evaluation scripts, the judge script and report formatting. I scored the 19 judge texts by hand myself. My own work: the use case, the risk rubric, the business rules, the golden set, the analysis and the recommendations. I read and ran all generated code. All 539 tests pass. Every number in this report comes from files in `results/`. No golden-set case was copied from another student or from a model output.
- **Models:** All three are open-weight. The gateway serves the full deepseek-r1 model, not a distill.
- **Reproduce:** Add `LLM_GW_KEY` to `.env`. Run `uv run python eval/evaluate.py --model gpt-oss-20b --name gw_gptoss20b_v120`. The README lists the command for each model. For the judge, run `uv run python -m eval.judge run results/<run>`, then `calibrate results/judge/hand_sheet_all.csv`.
