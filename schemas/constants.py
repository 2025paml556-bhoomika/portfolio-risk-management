"""Settings shared by schemas, pipeline and tests.

MAX_HOLDINGS is read at validation time (as `constants.MAX_HOLDINGS`), so Phase 2 only has to change
this one number. HARD_MAX_HOLDINGS is the limit from the Implementation Reference.
"""

MAX_HOLDINGS = 6           # Each holding is 4 model calls (about 10s each locally), so keep it small. Max is HARD_MAX_HOLDINGS.
HARD_MAX_HOLDINGS = 30     # Reference allows 1 to 30 holdings

CONCENTRATION_THRESHOLD_PCT = 25.0   # weight above this is a concentration flag (High)
CONCENTRATION_MEDIUM_PCT = 15.0      # 15 to 25 is Medium
FACTSHEET_MAX_CHARS = 3000           # latency / token trade-off. Report it.

DISCLAIMER = "This is information, not investment advice."
