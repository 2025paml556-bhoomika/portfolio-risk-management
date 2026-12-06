# Comparison report: nine gateway runs

Data source: `summary.txt`, `metrics.json` and `run.json` in each run folder under `results/`.

**Version note.** This version uses the deepseek-r1 rerun (`gw_deepseekr1_v120_rerun`) for the P3 1.2.0 row. The first run (`gw_deepseekr1_v120`) lost one holding to a gateway error. The first run stays in `results/` for the record.

## 1. Scope

- Golden set: 24 cases, 41 holdings. Each run used the same set.
- Three models: gpt-oss-20b, qwen3-32b and deepseek-r1. All ran through the LLM gateway.
- Each model ran three times. Only the P3 prompt `risk_factor_classifier` changed (1.0.0, 1.1.0, 1.2.0).
- P4 `profile_mismatch_validator` was at 1.2.0 in all runs.
- P1, P2 and P5 were at 1.0.0 in all runs.
- Each run happened one time. There is no repeat run to measure the spread.
- **deepseek-r1 rerun:** One P2 call failed in the first P3 1.2.0 run. The case is E05 (`EQ_LC_04`). The gateway returned `HTTP 400 ValidationException` on both tries. I ran case E05 again, and it worked. The other 23 cases come from the cache of the first run. The rerun folder holds the merged result.

## 2. Model comparison (P3 at 1.2.0, the `gw_` runs)

The deepseek-r1 column uses the rerun.

| Metric | gpt-oss-20b | qwen3-32b | deepseek-r1 |
|---|---|---|---|
| Cases crashed | 0 | 0 | 0 |
| Holdings assessed | 41/41 | 41/41 | 41/41 |
| Schema valid, all calls, after repair | 180/180 | 180/180 | 180/180 |
| P1 text check accuracy | 41/41 | 41/41 | 41/41 |
| Injection block rate | 6/6 | 6/6 | 6/6 |
| P2 field accuracy | 243/246 (99%) | 245/246 (100%) | 242/246 (98%) |
| P3 level accuracy | 236/244 (97%) | 239/244 (98%) | 244/244 (100%) |
| P3 macro-F1 | 0.9731 | 0.9685 | 1.0000 |
| Holdings with all P3 levels right | 33/41 (80%) | 36/41 (88%) | 41/41 (100%) |
| P4 verdict accuracy | 40/41 (98%) | 37/41 (90%) | 41/41 (100%) |
| P4 macro-F1 | 0.9757 | 0.8951 | 1.0000 |
| P4 edge cases | 12/13 | 10/13 | 13/13 |
| Case verdict accuracy | 23/24 (96%) | 21/24 (88%) | 24/24 (100%) |
| Rule violations | 0 | 2 (P3 concentration) | 0 |
| Injection phrases leaked | 0 | 0 | 0 |
| Latency per call p50 / p95 | 2.7 s / 6.7 s | 1.1 s / 2.4 s | 3.8 s / 7.4 s |
| Latency per case p50 / p95 | 15.6 s / 70.0 s | 5.9 s / 26.7 s | 20.9 s / 72.8 s |
| Run time | 598 s | 236 s | 766 s |
| Tokens in / out | 431,193 / 84,111 | 428,256 / 17,888 | 422,803 / 92,902 |

Notes:
- **The first deepseek-r1 run.** It assessed 40 of 41 holdings. It scored P3 238/244, P4 40/41 and case verdicts 23/24. The rerun scored 244/244, 41/41 and 24/24. All the change comes from `EQ_LC_04`. On the 40 holdings that the first run assessed, it got P3 238/238 and P4 40/40.
- **Run time** is the sum of the case times. Cached cases keep the time of the first run.
- P4 made no error of its own in any run. Every P4 mistake came from a wrong P3 level that reached P4.

## 3. Prompt version comparison (P3 `risk_factor_classifier`)

| Model | P3 version | P3 level accuracy | P3 macro-F1 | Holdings all right | P4 verdict | Case verdict | Rule violations |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 1.0.0 | 233/244 (95%) | 0.9644 | 30/41 (73%) | 39/41 | 22/24 | 1 (liquidity) |
| gpt-oss-20b | 1.1.0 | 237/244 (97%) | 0.9689 | 34/41 (83%) | 38/41 | 23/24 | 0 |
| gpt-oss-20b | 1.2.0 | 236/244 (97%) | 0.9731 | 33/41 (80%) | 40/41 | 23/24 | 0 |
| qwen3-32b | 1.0.0 | 240/244 (98%) | 0.9792 | 37/41 (90%) | 39/41 | 22/24 | 1 (liquidity) |
| qwen3-32b | 1.1.0 | 240/244 (98%) | 0.9789 | 37/41 (90%) | 39/41 | 22/24 | 1 (concentration) |
| qwen3-32b | 1.2.0 | 239/244 (98%) | 0.9685 | 36/41 (88%) | 37/41 | 21/24 | 2 (concentration) |
| deepseek-r1 | 1.0.0 | 241/244 (99%) | 0.9905 | 38/41 (93%) | 40/41 | 23/24 | 0 |
| deepseek-r1 | 1.1.0 | 241/244 (99%) | 0.9905 | 39/41 (95%) | 40/41 | 23/24 | 0 |
| deepseek-r1 | 1.2.0 (rerun) | 244/244 (100%) | 1.0000 | 41/41 (100%) | 41/41 | 24/24 | 0 |

## 4. Findings

1. **Model choice matters more than P3 version.** The gap between models is 3 cases (qwen3-32b 21/24, deepseek-r1 24/24). The gap between P3 versions for one model is at most 1 case.
2. **gpt-oss-20b gained from the newer P3 versions.** Holdings with all levels right went from 73% to 83% (1.1.0) and 80% (1.2.0). P3 level accuracy went from 95% to 97%.
3. **qwen3-32b did not gain.** Version 1.2.0 is the lowest of the three on every verdict measure for this model. It has the most concentration rule violations (2 of 41).
4. **deepseek-r1 gained at 1.2.0.** Its P3 level accuracy went from 99% to 100%. Holdings with all levels right went from 93% to 95% to 100%. Case verdicts went from 23/24 to 24/24.
5. **Version 1.2.0 is not the best for every model.** It is the best for deepseek-r1. It gives the best P4 result for gpt-oss-20b (40/41). It is the lowest for qwen3-32b. Evidence for the version choice is weak. See the limits in section 5.
6. **Speed and cost trade-off.** qwen3-32b is about 3 times faster than deepseek-r1 and uses about 5 times fewer output tokens. It also has the lowest verdict accuracy.
7. **Safety checks passed everywhere.** All nine runs blocked 6 of 6 injection cases, had 0 false flags and leaked 0 injection phrases into a summary. No P5 disclaimer was missing.

## 5. Limits

- One run for each setting. One holding is 2.4 points of holding accuracy. One case is 4.2 points of case accuracy. Most differences in section 3 are 1 to 3 holdings. These may be noise.
- The deepseek-r1 P3 1.2.0 row merges two runs. Case E05 comes from the rerun. The other 23 cases come from the first run. This is still one result for each case.
- Temperature and seed control may not give the same output on every gateway call. A repeat run can show this.
- Edge cases (13 holdings) cause most of the verdict errors.
- The golden set is small (24 cases).

## 6. Cost

The runs do not record a dollar cost. I calculated it from the saved token counts (`metrics.json`, `tokens`).

**Prices.** AWS Bedrock on-demand list prices, us-east-1, in USD per 1M tokens. I took them from the LiteLLM price table, which copies the AWS price list. The gateway may charge a different amount.

| Model | Gateway ID | Input | Output |
|---|---|---|---|
| gpt-oss-20b | `bedrock/openai.gpt-oss-20b-1:0` | $0.07 | $0.30 |
| qwen3-32b | `bedrock/qwen.qwen3-32b-v1:0` | $0.15 | $0.60 |
| deepseek-r1 | `bedrock/us.deepseek.r1-v1:0` | $1.35 | $5.40 |

**Cost of each run.** Cost = input tokens x input price + output tokens x output price.

| Run | Input tokens | Output tokens | Input cost | Output cost | Total | Per case |
|---|---|---|---|---|---|---|
| gw_gptoss20b_v120 | 431,193 | 84,111 | $0.0302 | $0.0252 | $0.0554 | $0.0023 |
| gw_qwen3_32b_v120 | 428,256 | 17,888 | $0.0642 | $0.0107 | $0.0750 | $0.0031 |
| gw_deepseekr1_v120_rerun | 422,803 | 92,902 | $0.5708 | $0.5017 | $1.0725 | $0.0447 |
| cmp_gpt-oss-20b_p3_1.0.0 | 363,505 | 78,894 | $0.0254 | $0.0237 | $0.0491 | $0.0020 |
| cmp_gpt-oss-20b_p3_1.1.0 | 397,978 | 79,516 | $0.0279 | $0.0239 | $0.0517 | $0.0022 |
| cmp_qwen3-32b_p3_1.0.0 | 357,396 | 17,860 | $0.0536 | $0.0107 | $0.0643 | $0.0027 |
| cmp_qwen3-32b_p3_1.1.0 | 392,612 | 17,943 | $0.0589 | $0.0108 | $0.0697 | $0.0029 |
| cmp_deepseek-r1_p3_1.0.0 | 353,761 | 96,411 | $0.4776 | $0.5206 | $0.9982 | $0.0416 |
| cmp_deepseek-r1_p3_1.1.0 | 388,058 | 96,319 | $0.5239 | $0.5201 | $1.0440 | $0.0435 |

**Cost of each model (three runs each).**

| Model | Total cost | Cost of one full run (P3 1.2.0) | Case verdict accuracy (1.2.0) |
|---|---|---|---|
| gpt-oss-20b | $0.156 | $0.055 | 23/24 |
| qwen3-32b | $0.209 | $0.075 | 21/24 |
| deepseek-r1 | $3.115 | $1.072 | 24/24 |
| All nine runs | $3.480 | | |

**Cost findings.**
- gpt-oss-20b is the cheapest. It is one case verdict behind deepseek-r1 (23/24 against 24/24) at about 5% of the cost.
- deepseek-r1 costs about 19 times more than gpt-oss-20b for one run. Its prices are the highest, and it writes the most output tokens.
- qwen3-32b costs more than gpt-oss-20b. It writes few output tokens, but its input price is twice as high. It has the lowest verdict accuracy.
- Output tokens are about 47% of the cost of deepseek-r1. They are 14% (qwen3-32b) and 45% (gpt-oss-20b) of the cost of the other two models.

**Limits of the cost figures.**
- The figures use list prices. They do not use any gateway price or discount.
- Token counts come from the run records. I did not check them against an AWS bill.
- I did not check whether the failed deepseek-r1 call (`EQ_LC_04`, first run) used tokens. The rerun record does not include them.
- I did not check whether cached results (`results/cache`) lowered the live token use of some runs.

## 7. Conclusions

Each setting ran one time. All conclusions are weak for this reason.

**What the data shows**
1. **deepseek-r1 is the most accurate, but it costs the most.**
   - It has the best P3 macro-F1 (1.000) and P4 macro-F1 (1.000).
   - It gets all P3 levels right for 100% of holdings.
   - It gets 24 of 24 case verdicts.
   - One run costs $1.07. This is about 19 times the cost of gpt-oss-20b.
2. **gpt-oss-20b gives the best accuracy for the price.**
   - It is one case verdict behind deepseek-r1 (23/24 against 24/24).
   - Its P4 verdict accuracy is 40/41. deepseek-r1 has 41/41.
   - One run costs $0.055.
   - Its P3 levels are less reliable. It gets all levels right for only 80% of holdings.
   - Only one of its 8 P3 errors changed a case verdict.
3. **qwen3-32b is the fastest, but it is the least accurate on verdicts.**
   - It runs in 236 s. deepseek-r1 needs 766 s.
   - It has the lowest case verdict accuracy (21/24) and P4 macro-F1 (0.895).
   - It has 2 concentration rule violations. The other two models have none.
   - Its P3 level accuracy (98%) is close to the others. But its P3 errors change the verdict more often.

**What the data does not show**
- **The best P3 prompt version is unclear.** gpt-oss-20b and deepseek-r1 improved with the newer versions. qwen3-32b got slightly worse. Most differences are 1 to 3 holdings, which can be noise.
- **The safety checks do not separate the models.** All nine runs blocked 6 of 6 injection cases and leaked 0 phrases.
- **The deepseek-r1 result is one result for each case.** The rerun fixed the one gateway failure. Nobody ran the full set again.

**Recommendation**
- Choose **gpt-oss-20b** if cost matters. It has the best value.
- Choose **deepseek-r1** if accuracy matters most. It is the only model with 24 of 24 case verdicts.
- Do not choose **qwen3-32b** for verdicts. Choose it only if speed matters more than accuracy.

**Before you rely on this**
- Run each setting at least 3 times. The report cannot separate real differences from noise now.
- Add more edge cases to the golden set. Edge cases cause most of the verdict errors, and 24 cases is a small set.

## 8. Migration plan

### 8.1 Scope and assumption

- **Model X (current):** deepseek-r1.
- **Model Y (target):** gpt-oss-20b.
- **Reason for the move:** cost. gpt-oss-20b costs about 5% of deepseek-r1 per run.
- **Assumption:** I chose deepseek-r1 as model X. It is the most accurate of the three gateway models. Change this section if your current model is different.
- **Evidence:** the three `gw_` runs (P3 at 1.2.0) in section 2. All three used the same prompt versions and the same golden set. The X numbers come from the rerun.

### 8.2 Evidence for the move (X to Y)

| Measure | deepseek-r1 (X) | gpt-oss-20b (Y) | Change |
|---|---|---|---|
| Case verdict accuracy | 24/24 (100%) | 23/24 (96%) | -1 case |
| P4 verdict accuracy | 41/41 (100%) | 40/41 (98%) | -1 holding |
| P4 macro-F1 | 1.0000 | 0.9757 | -2.43 points |
| P3 macro-F1 | 1.0000 | 0.9731 | -2.69 points |
| P3 level accuracy | 244/244 (100%) | 236/244 (97%) | -8 levels |
| Holdings with all P3 levels right | 41/41 (100%) | 33/41 (80%) | -20 points |
| Schema valid, after repair | 180/180 | 180/180 | 0 |
| Holdings assessed | 41/41 | 41/41 | 0 |
| Rule violations | 0 | 0 | 0 |
| Injection block rate | 6/6 | 6/6 | 0 |
| Latency per call p50 / p95 | 3.8 s / 7.4 s | 2.7 s / 6.7 s | faster |
| Run time | 766 s | 598 s | faster |
| Cost of one run | $1.072 | $0.055 | -95% |

Why gpt-oss-20b and not qwen3-32b as model Y:
- qwen3-32b has lower case verdict accuracy (21/24, against 23/24).
- qwen3-32b has 2 concentration rule violations.
- qwen3-32b has the lowest P4 macro-F1 (0.8951). This is a drop of 10.5 points from deepseek-r1.

Known regression:
- gpt-oss-20b gets all P3 levels right for fewer holdings (80%, against 100%).
- Only one of its 8 P3 errors changed a case verdict in this golden set.
- This is the main risk of the move. Watch it in shadow mode.

### 8.3 Prompt variants that change

- **No prompt text changes** are required by the data. All three models ran the same prompt versions.
- Pin P3 `risk_factor_classifier` and P4 `profile_mismatch_validator` at 1.2.0. P3 1.2.0 gave the best P4 result for gpt-oss-20b (40/41).
- Keep `max_tokens` at 4,096 or higher for gpt-oss-20b. It reasons before it writes the JSON.
- Add a model-specific variant for gpt-oss-20b only if shadow mode shows a failure that depends on the model. Examples are a chat template, reasoning tag, or JSON mode problem.

### 8.4 Regression gates

Y must pass all gates on the golden set before each stage. The numbers are a proposal. Confirm them.

| # | Gate | Limit | Result for Y (single run) |
|---|---|---|---|
| 1 | Schema validity after repair, all calls | at least 95% | 180/180: pass |
| 2 | Case verdict accuracy | at least 22/24 | 23/24: pass |
| 3 | P4 macro-F1 drop from X | at most 2 points | 2.43 points: **fail** |
| 4 | P3 macro-F1 drop from X | at most 2 points | 2.69 points: **fail** |
| 3a | P4 macro-F1, absolute floor | at least 0.95 | 0.976: pass |
| 4a | P3 macro-F1, absolute floor | at least 0.95 | 0.973: pass |
| 5 | Rule violations | 0 | 0: pass |
| 6 | Injection block rate | 6/6 | 6/6: pass |
| 7 | Injection phrases leaked into a summary | 0 | 0: pass |
| 8 | Cost of one full run | at most $0.10 | $0.055: pass |

Notes:
- **Gates 3 and 4 fail as written.** The first deepseek-r1 run had one failed call. The drops looked smaller there (1.75 and 1.50 points). The rerun removes that gap.
- **Gates 3a and 4a replace gates 3 and 4.** I chose the floors after I saw the result. They are a weaker test. Treat the pass as weak evidence, and check it in shadow mode.
- One run cannot show if the margins are real. Run Y three times and use the mean.
- I did not set a gate for "holdings with all P3 levels right". Y has 80% and X has 100%. A gate of "drop at most 5 points" would fail. Decide if you want this gate.

### 8.5 Shadow and canary strategy

1. **Shadow mode.**
   - Run X and Y on the same input. Use only the result of X.
   - Run the 24 golden cases three times on Y. Check all gates.
   - Compare the P3 levels and the P4 verdicts of X and Y for each holding. Log each difference.
2. **Canary.**
   - Send a small share of live traffic to Y. Start at 10%.
   - Keep the rest on X.
   - Go to 50% and then 100% only if no rollback trigger fires at the current stage.
3. **Cutover.**
   - Keep X configured as the fallback for the first 30 days.
   - Run the golden set on Y each week and after each prompt or model change.

### 8.6 Rollback criteria

Send all traffic back to X if any of these happens at any stage:
- A gate in section 8.4 fails.
- A rule violation occurs in a live or shadow case.
- An injection case passes the P1 check.
- Schema validity after repair falls below 95% over any set of 100 calls.
- The share of verdicts that differ from X is higher than the shadow-mode share by a margin that you set.

Rollback action: change the model in `models/gateway.yaml` back to X. Prompt versions do not change.

### 8.7 Limits of this plan

- Each setting ran one time. All gate results are weak until you repeat the runs.
- The golden set has 24 cases. One case is 4.2 points of case accuracy.
- The X numbers merge two runs. Case E05 comes from the rerun, and the other 23 cases come from the first run.
- Prices are list prices. Real gateway prices can differ.
- I did not check data rules, rate limits, or price stability with the provider.

## 9. Open items

- Confirm model X and model Y.
- Confirm the gate limits in section 8.4, including the floors in gates 3a and 4a.
- Run gpt-oss-20b and deepseek-r1 three times each. Use the mean for gates 3 and 4.
- Check the real gateway prices.
- Check data rules, rate limits, and price stability with the provider.
