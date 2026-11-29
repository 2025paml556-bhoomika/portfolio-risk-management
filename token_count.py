"""Count the tokens of every registered prompt with a Qwen tokenizer.

    uv run python token_count.py            # table + checks
    uv run python token_count.py --json     # machine-readable

What is counted for one prompt (`Prompt.template_text()`): the system message (policy, output format,
model suffix), every few-shot rendered through the task template (input and JSON output), and the
unrendered task template. Real inputs add to this at run time, so the numbers are a floor.

Tokenizer: Qwen3 uses the same byte-level BPE vocabulary family as Qwen2.5, but the Qwen3 files are not on
this machine and huggingface.co is not reachable, so the cached Qwen2.5 tokenizer is used. Counts can
differ slightly from Qwen3's. Say this in the report. Set QWEN_TOKENIZER to use another one.

Targets (design.md section 8): each prompt at least MIN_EACH tokens, total at least MIN_TOTAL.
"""

import argparse
import json
import os
import sys
from functools import lru_cache

from registry import load

MIN_EACH = 500
MIN_TOTAL = 4000
# Latest versions only count toward the total (v1.0.0 of the classifier is the comparison baseline).
CANDIDATES = ("Qwen/Qwen3-4B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-1.5B-Instruct")


@lru_cache(maxsize=1)
def get_tokenizer():
    """Return (tokenizer, name). Tries the candidates in order, from local cache only."""
    from transformers import AutoTokenizer

    names = (os.environ["QWEN_TOKENIZER"],) if os.environ.get("QWEN_TOKENIZER") else CANDIDATES
    errors = []
    for name in names:
        try:
            return AutoTokenizer.from_pretrained(name, local_files_only=True), name
        except Exception as exc:  # noqa: BLE001 - any load failure means "try the next one"
            errors.append(f"{name}: {type(exc).__name__}")
    raise RuntimeError(f"no Qwen tokenizer available locally ({'; '.join(errors)})")


def count_tokens(text: str) -> int:
    tok, _ = get_tokenizer()
    return len(tok(text, add_special_tokens=False)["input_ids"])


def count_all(model: str | None = "qwen3-4b") -> list[dict]:
    reg = load()
    rows = []
    for info in reg.list():
        prompt = reg.get(info.id, info.version, model)
        rows.append({
            "id": info.id,
            "version": info.version,
            "tokens": count_tokens(prompt.template_text()),
            "few_shots": info.n_few_shots,
            "latest": info.version == reg.latest(info.id),
        })
    return rows


def check(rows: list[dict]) -> list[str]:
    """Problems against the targets. Empty means all good."""
    problems = [f"{r['id']} {r['version']} has {r['tokens']} tokens (< {MIN_EACH})" for r in rows if r["tokens"] < MIN_EACH]
    total = sum(r["tokens"] for r in rows if r["latest"])
    if total < MIN_TOTAL:
        problems.append(f"total of latest versions is {total} tokens (< {MIN_TOTAL})")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="qwen3-4b", help="model key whose variant is applied (default qwen3-4b)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = count_all(args.model)
    problems = check(rows)
    _, tok_name = get_tokenizer()
    total = sum(r["tokens"] for r in rows if r["latest"])
    if args.json:
        print(json.dumps({"tokenizer": tok_name, "total_latest": total, "rows": rows, "problems": problems}, indent=2))
    else:
        print(f"tokenizer: {tok_name}   model variant: {args.model}")
        print(f"{'prompt id':28} {'version':8} {'tokens':>7} {'shots':>6}  note")
        for r in rows:
            print(f"{r['id']:28} {r['version']:8} {r['tokens']:>7} {r['few_shots']:>6}  {'' if r['latest'] else 'older version'}")
        print(f"{'TOTAL (latest versions)':37} {total:>7}   target >= {MIN_TOTAL}, each >= {MIN_EACH}")
        for p in problems:
            print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
