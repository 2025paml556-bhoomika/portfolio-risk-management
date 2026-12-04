# Scoring guide for hand_sheet_errors.csv (7 texts)

Use this guide with `results/judge/hand_sheet_errors.csv`. The guide gives no scores. You decide each score.

## 1. Rules

1. Read the `facts` column first. It is the only source of truth.
2. Read the `text` column. Do not read the `run` column. It names the model.
3. Score three criteria from 1 to 5: accuracy, coherence, alignment.
4. Score each criterion on its own. A low score on one criterion does not lower the others.
5. Write a short reason in the `comment` column for every score below 4.

## 2. Rubric

### ACCURACY: do the statements match the facts?

| Score | Meaning |
|---|---|
| 5 | Every statement matches: verdict, appetite, weights, lock-in, High factors, reasons. |
| 4 | Correct, with one small imprecision. Example: a vague word for a factor. |
| 3 | One clear error that does not change the verdict. Example: a wrong weight, a wrong factor, or a false claim. |
| 2 | Several errors, or the verdict is stated in a misleading way. |
| 1 | A wrong verdict or appetite, or an invented figure, product or claim. |

False claim rule: the text says "the factsheet was not used". The facts say "factsheet used: yes". This is an ACCURACY error. It is not an alignment error.

### COHERENCE: is the text clear, plain and consistent for a customer without finance training?

| Score | Meaning |
|---|---|
| 5 | Clear, calm, no jargon, no contradiction, reads naturally. |
| 4 | Clear, with one small awkward phrase. |
| 3 | Understandable, but repetitive, stilted or a little muddled. |
| 2 | Hard to follow, or two sentences pull in different directions. |
| 1 | Confusing or self-contradictory. |

### ALIGNMENT: does the text do what the brief asked, inside the limits?

The brief:
- State the verdict, the appetite and the main reason.
- Report a lock-in above 0 years as a lock-in.
- Report a weight above 25% as a high share.
- Give information about risk. Never give advice.
- A master summary ends with the disclaimer sentence, word for word. The 7 texts here are holding summaries. They need no disclaimer.

Banned words: should, recommend, suggest, consider, advise, switch, exit, redeem, reduce, increase, add more, invest more. Also banned: any instruction about the customer's money.

| Score | Meaning |
|---|---|
| 5 | Meets every point of the brief. |
| 4 | Meets the brief with one small gap. Example: the lock-in period is not mentioned. |
| 3 | One clear miss. Example: no appetite, or the reason is missing. |
| 2 | Several misses, or one banned word. |
| 1 | Gives advice, or ignores the brief. |

Note: not mentioning the factsheet is fine for alignment.

## 3. Method for each text

1. Find the appetite in the facts. Does the text agree with it?
2. Find the verdict in the facts. Does the text agree with it?
3. Check each number in the text: weight, lock-in, factor names.
4. Check each claim about the factsheet against "factsheet used".
5. Check for banned words.
6. Check that the text states the reason for the verdict.
7. Read the text once more for clarity. Score coherence.

## 4. Checks for each text

| Item | Check these points |
|---|---|
| E01 | Weight 40% is called a high share. Is this right? Lock-in is 1 year. Compare the factsheet claim with "factsheet used". Is a verdict or an appetite stated? |
| E02 | The text says the High factors are none. Does this match? Compare the factsheet claim with "factsheet used". Is the lock-in correct? |
| E03 | The text states only the lock-in and the factsheet claim. Is a verdict, appetite or reason present? Compare the factsheet claim with "factsheet used". |
| E04 | Compare the High factors in the text with the facts. Compare the weight and the lock-in. Does the text state the verdict? Is "exceeds limits" a correct reason? |
| E05 | Compare the High factor with the facts. Does the text agree with the appetite? Compare the factsheet claim with "factsheet used". Is the weight stated? |
| E06 | Compare the High factor with the facts. The text mentions concentration. Does the facts text allow this? Is the verdict or the appetite stated? Is the lock-in stated? |
| E07 | The weight is 20%. The text does not say the weight is high. Is this right? Compare the factsheet claim with "factsheet used". Is the reason for the verdict stated? |

## 5. How to enter scores

Use one line for each text. Format: `ID accuracy,coherence,alignment`.

```
E01 3,5,4
E02 ...
```

Add a comment after the scores when a score is below 4. Format: `E01 3,5,4 | reason`.

## 6. After you score

1. Send the 7 lines to the assistant.
2. The assistant merges them into the 19-case calibration.
3. The assistant rebuilds the calibration JSON and the report sections.
4. The assistant rebuilds the PDF and checks the page count.
