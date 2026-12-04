"""Tests for eval/judge.py. A stub model stands in for the judge, so no gateway is needed.

Uses a saved real run (results/gw_gptoss20b_v120) as input, so the facts rebuilt from it are checked against
what the P5 prompt was given.
"""

import csv
import json
from pathlib import Path

import pytest

from eval import judge
from models.client import Reply

RUN = Path(__file__).resolve().parent.parent / "results" / "gw_gptoss20b_v120"
pytestmark = pytest.mark.skipif(not (RUN / "run.json").exists(), reason="saved results folder not present")


def reply(text: str) -> Reply:
    return Reply(raw=text, text=text, thinking="", latency_s=1.0, tokens_in=100, tokens_out=50, truncated=False)


def good(summary: dict, **over) -> str:
    one = {"accuracy": 5, "coherence": 4, "alignment": 5, "note": "ok"}
    return json.dumps({"master": {**one, **over},
                       "holdings": [{**one, "instrument_id": s["instrument_id"]} for s in summary["holding_summaries"]]})


class Stub:
    def __init__(self, *replies: str):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, *, max_tokens=None, json_mode=False, think=False):
        self.calls.append(messages)
        return reply(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "RESULTS", tmp_path)   # judge cache goes to tmp, not results/cache


@pytest.fixture(scope="module")
def items():
    return judge.load_run(RUN)


def test_every_case_with_a_summary_is_loaded(items):
    assert len(items) == 24
    assert all(i["facts"]["holdings"] and i["summary"]["master_summary"] for i in items)


def test_facts_match_what_p5_was_given(items):
    """P03 is five Moderate holdings with one High factor each: every holding's High list has exactly one factor."""
    p03 = next(i for i in items if i["case"] == "P03")
    assert p03["facts"]["overall_verdict"] == "Caution"
    sc = next(h for h in p03["facts"]["holdings"] if h["instrument_id"] == "EQ_SC_01")
    assert sc["high_factors"] == ["market"] and sc["verdict"] == "Caution" and sc["weight_pct"] == 20


def test_single_holding_leaves_concentration_out_of_high_factors(items):
    one = next(i for i in items if len(i["facts"]["holdings"]) == 1)
    assert "concentration" not in one["facts"]["holdings"][0]["high_factors"]


def test_judge_message_holds_facts_and_summary_but_no_model_name(items):
    it = items[0]
    c = Stub(good(it["summary"]))
    judge.judge_one(c, "stub", it["facts"], it["summary"])
    system, user = (m["content"] for m in c.calls[0])
    assert "ACCURACY" in system and "COHERENCE" in system and "ALIGNMENT" in system
    assert it["summary"]["master_summary"] in user and it["facts"]["overall_verdict"] in user
    assert "gpt-oss" not in user   # the judge must not be told who wrote the text


def test_valid_reply_is_parsed_and_cached(items):
    it = items[0]
    c = Stub(good(it["summary"]))
    first = judge.judge_one(c, "stub", it["facts"], it["summary"])
    again = judge.judge_one(c, "stub", it["facts"], it["summary"])
    assert first["judgement"]["master"]["coherence"] == 4 and not first["from_cache"]
    assert again["from_cache"] and len(c.calls) == 1


def test_invalid_reply_gets_one_repair_try(items):
    it = items[0]
    c = Stub("not json", good(it["summary"]))
    r = judge.judge_one(c, "stub", it["facts"], it["summary"])
    assert r["attempts"] == 2 and len(c.calls) == 2
    assert "rejected" in c.calls[1][-1]["content"]


def test_score_out_of_range_is_rejected(items):
    it = items[0]
    c = Stub(good(it["summary"], accuracy=9))
    with pytest.raises(ValueError, match="invalid after 2"):
        judge.judge_one(c, "stub", it["facts"], it["summary"])


def test_missing_or_invented_holding_is_rejected(items):
    it = items[0]
    bad = json.dumps({"master": {"accuracy": 5, "coherence": 5, "alignment": 5, "note": ""},
                      "holdings": [{"instrument_id": "NOT_REAL", "accuracy": 5, "coherence": 5, "alignment": 5}]})
    with pytest.raises(ValueError):
        judge.judge_one(Stub(bad), "stub", it["facts"], it["summary"])


def test_judge_run_writes_csv_with_master_and_holding_rows():
    c = Stub(json.dumps({"master": {"accuracy": 5, "coherence": 5, "alignment": 5, "note": "ok"}, "holdings": []}))
    # every case has a different holding list, so answer per call from the prompt instead of a fixed reply
    items = judge.load_run(RUN)

    class Smart:
        def chat(self, messages, **kw):
            user = messages[-1]["content"]
            summary = json.loads(user.split("SUMMARY TO SCORE\n")[1].split("\n\nReturn the JSON")[0])
            return reply(good(summary))

    rows = judge.judge_run(RUN.parent.parent / "results" / "gw_gptoss20b_v120", "stub", Smart(), say=lambda *_: None)
    try:
        assert sum(r["item"] == "master" for r in rows) == len(items)
        assert len(rows) == len(items) + sum(len(i["summary"]["holding_summaries"]) for i in items)
        assert judge.means(rows)["all"]["accuracy"] == 5
    finally:
        for f in RUN.glob("judge_stub.*"):
            f.unlink()
    del c


def test_agreement_numbers():
    a = judge.agreement([5, 4, 3, 5, 2], [5, 5, 3, 4, 4])
    assert a["exact"] == 0.4 and a["within_1"] == 0.8 and a["bias_judge_minus_human"] == 0.4
    assert judge.agreement([4, 4, 4], [5, 5, 5])["spearman"] is None   # no variation, so no correlation


def test_sheet_is_blind_and_covers_the_requested_cases():
    rows, picks = judge.make_sheet([RUN], 3, seed=1)
    assert len(picks) == 3 and len({p["case"] for p in picks}) == 3
    assert len(rows) == 6 and [r["item"] == "master" for r in rows] == [True, False] * 3
    assert all(set(r) <= set(judge.SHEET_FIELDS) for r in rows)   # no judge score column leaks into the sheet


def test_calibrate_reads_a_filled_sheet(tmp_path):
    rows, _ = judge.make_sheet([RUN], 2, seed=3)
    folder = judge.RESULTS / RUN.name
    folder.mkdir(parents=True)
    judge_rows = [{"run": RUN.name, "case": r["case"], "item": r["item"], "accuracy": 5, "coherence": 4,
                   "alignment": 5} for r in rows]
    with (folder / "judge_stub.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(judge_rows[0]))
        w.writeheader()
        w.writerows(judge_rows)
    sheet = tmp_path / "sheet.csv"
    with sheet.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=judge.SHEET_FIELDS)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**r, "accuracy": 5, "coherence": 3 if i == 0 else 4, "alignment": 5, "comment": ""})
    res = judge.calibrate(sheet, "stub")
    assert res["items_scored"] == 4 and res["cases"] == 2
    assert res["by_dimension"]["accuracy"]["exact"] == 1.0
    assert res["by_dimension"]["coherence"]["exact"] == 0.75


def test_sheet_rows_carry_the_golden_input_labels_and_note():
    rows, _ = judge.make_sheet([RUN], 4, seed=2)
    for r in rows:
        assert r["golden_input"].startswith("Appetite:") and "Overall verdict:" in r["golden_labels"]
        assert r["golden_note"].startswith("[") and r["golden_note"].count("]") >= 1
    holding = next(r for r in rows if r["item"] != "master")
    assert holding["item"] in holding["golden_labels"]                  # a holding row shows only its own labels
    assert holding["golden_labels"].count("counted High factors") == 1
    assert judge.SHEET_FIELDS[-1] == "run"                              # model name stays at the far end
