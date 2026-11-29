"""Token budget: each prompt at least 500 tokens and the latest versions at least 4,000 in total."""

import pytest

import token_count


@pytest.fixture(scope="module")
def rows():
    try:
        token_count.get_tokenizer()
    except RuntimeError:
        pytest.skip("no Qwen tokenizer cached locally")
    return token_count.count_all("qwen3-4b")


def test_each_prompt_at_least_500(rows):
    assert all(r["tokens"] >= token_count.MIN_EACH for r in rows), rows


def test_total_at_least_4000(rows):
    assert sum(r["tokens"] for r in rows if r["latest"]) >= token_count.MIN_TOTAL


def test_check_reports_no_problems(rows):
    assert token_count.check(rows) == []


def test_v110_is_bigger_than_v100(rows):
    t = {(r["id"], r["version"]): r["tokens"] for r in rows}
    assert t[("risk_factor_classifier", "1.1.0")] > t[("risk_factor_classifier", "1.0.0")]


def test_check_flags_small_prompt():
    rows = [{"id": "x", "version": "1.0.0", "tokens": 100, "few_shots": 1, "latest": True}]
    assert len(token_count.check(rows)) == 2   # too small, and total too small
