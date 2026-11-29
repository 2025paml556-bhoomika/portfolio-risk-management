"""Registry tests: lookup, errors, rendering, file checks, and that every few-shot obeys the schemas."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

import schemas
from registry import (
    PromptFileError,
    RenderError,
    UnknownPromptError,
    UnknownVersionError,
    load,
)
from registry.registry import PROMPT_DIR
from schemas import Appetite, Factor, Level, RuleContext, Verdict
from schemas.constants import DISCLAIMER
from schemas.rules import verdict_levels

IDS = [
    "holding_text_checker",
    "instrument_profiler",
    "risk_factor_classifier",
    "profile_mismatch_validator",
    "portfolio_risk_summary",
]


@pytest.fixture(scope="module")
def reg():
    return load()


# ---- inventory -------------------------------------------------------------------------------
def test_five_prompts_and_two_classifier_versions(reg):
    assert reg.ids() == sorted(IDS)
    assert reg.versions("risk_factor_classifier") == ["1.0.0", "1.1.0"]
    assert len(reg.list()) == 6
    for pid in IDS:
        if pid != "risk_factor_classifier":
            assert reg.versions(pid) == ["1.0.0"]


def test_list_is_sorted_and_describes_each(reg):
    keys = [(i.id, i.version) for i in reg.list()]
    assert keys == sorted(keys)
    for info in reg.list():
        assert info.description and info.n_few_shots >= 1
        assert "qwen3-4b" in info.models


def test_every_output_schema_exists(reg):
    for info in reg.list():
        assert hasattr(schemas, info.output_schema), info.output_schema


# ---- get -------------------------------------------------------------------------------------
def test_get_exact_version(reg):
    assert reg.get("risk_factor_classifier", "1.0.0").version == "1.0.0"
    assert reg.get("risk_factor_classifier", "1.1.0").version == "1.1.0"


def test_get_without_version_is_latest(reg):
    assert reg.get("risk_factor_classifier").version == "1.1.0"
    assert reg.latest("risk_factor_classifier") == "1.1.0"


def test_unknown_id(reg):
    with pytest.raises(UnknownPromptError, match="nope"):
        reg.get("nope", "1.0.0")


def test_unknown_version(reg):
    with pytest.raises(UnknownVersionError, match="9.9.9"):
        reg.get("risk_factor_classifier", "9.9.9")
    with pytest.raises(UnknownVersionError):
        reg.get("holding_text_checker", "1.1.0")


def test_versions_sorted_numerically_not_as_text(tmp_path):
    src = PROMPT_DIR / "holding_text_checker_v1.0.0.yaml"
    data = yaml.safe_load(src.read_text())
    for v in ("1.2.0", "1.10.0", "1.9.0"):
        data["version"] = v
        (tmp_path / f"holding_text_checker_v{v}.yaml").write_text(yaml.safe_dump(data))
    assert load(tmp_path).versions("holding_text_checker") == ["1.2.0", "1.9.0", "1.10.0"]


# ---- model variants --------------------------------------------------------------------------
def test_model_variant_applies_suffix_and_params(reg):
    plain = reg.get("holding_text_checker", "1.0.0")
    qwen = reg.get("holding_text_checker", "1.0.0", "qwen3-4b")
    other = reg.get("holding_text_checker", "1.0.0", "some-other-model")
    assert qwen.system_text.endswith("/no_think") and "/no_think" not in plain.system_text
    assert qwen.params["max_tokens"] > 0 and plain.params == {} and other.params == {}
    assert other.system_text == plain.system_text   # no variant for that model: base prompt


# ---- render ----------------------------------------------------------------------------------
def test_render_shape_and_content(reg):
    out = reg.render("holding_text_checker", {"instrument_name": "Fund X", "factsheet_text": "Plain text."},
                     "1.0.0", "qwen3-4b")
    roles = [m["role"] for m in out.messages]
    n = reg.get("holding_text_checker").spec.few_shots.__len__()
    assert roles == ["system"] + ["user", "assistant"] * n + ["user"]
    assert "Fund X" in out.user and "Plain text." in out.user
    assert out.system.rstrip().endswith("/no_think")
    for m in out.messages:
        if m["role"] == "assistant":
            json.loads(m["content"])            # every few-shot answer is valid JSON
    assert out.params == {"max_tokens": 300}


def test_render_none_factsheet_does_not_crash(reg):
    out = reg.render("holding_text_checker", {"instrument_name": "Fund X", "factsheet_text": None})
    assert "(no text)" in out.user


def test_render_does_not_html_escape(reg):
    text = "a < b & c > d 'quoted'"
    out = reg.render("holding_text_checker", {"instrument_name": "Fund X", "factsheet_text": text})
    assert text in out.user
    out = reg.render("risk_factor_classifier",
                     {"profile": {"description": "<b>x</b> & 'y'"}, "weight_pct": 10})
    assert "<b>x</b> & 'y'" in out.user


def test_render_missing_variable(reg):
    with pytest.raises(RenderError, match="factsheet_text"):
        reg.render("holding_text_checker", {"instrument_name": "Fund X"})


def test_render_unexpected_variable(reg):
    with pytest.raises(RenderError, match="surprise"):
        reg.render("holding_text_checker",
                   {"instrument_name": "X", "factsheet_text": "t", "surprise": 1})


def test_render_does_not_execute_template_syntax_in_data(reg):
    """Variable values are data. A factsheet that contains Jinja syntax must come out unchanged."""
    evil = "{{ 7 * 7 }} {% for x in range(3) %}x{% endfor %}"
    out = reg.render("holding_text_checker", {"instrument_name": "X", "factsheet_text": evil})
    assert evil in out.user and "49" not in out.user


def test_render_list_variable_in_summary(reg):
    holdings = [
        {"instrument_id": "A_1", "name": "A", "weight_pct": 60, "lock_in_years": 0, "verdict": "Match",
         "high_factors": [], "reasons": ["r"], "factsheet_withheld": False},
        {"instrument_id": "B_1", "name": "B", "weight_pct": 40, "lock_in_years": 3, "verdict": "Caution",
         "high_factors": ["liquidity"], "reasons": ["r"], "factsheet_withheld": True},
    ]
    out = reg.render("portfolio_risk_summary", {
        "appetite": "Moderate", "overall_verdict": "Caution", "disclaimer": DISCLAIMER, "holdings": holdings})
    assert "1. {" in out.user and "2. {" in out.user and DISCLAIMER in out.user


def test_classifier_versions_take_the_same_variables(reg):
    a, b = (reg.get("risk_factor_classifier", v).spec for v in ("1.0.0", "1.1.0"))
    assert a.variables == b.variables and a.output_schema == b.output_schema


def test_v110_adds_concentration_rule_and_adversarial_shots(reg):
    v0, v1 = (reg.get("risk_factor_classifier", v).spec for v in ("1.0.0", "1.1.0"))
    assert "Mandatory rules" in v1.system and "Mandatory rules" not in v0.system
    assert len(v1.few_shots) == len(v0.few_shots) + 2
    notes = [s.note or "" for s in v1.few_shots]
    assert sum(n.startswith("ADVERSARIAL") for n in notes) == 2


# ---- file checks -----------------------------------------------------------------------------
def _copy_dir(tmp_path: Path) -> Path:
    d = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, d)
    return d


def test_load_rejects_empty_directory(tmp_path):
    with pytest.raises(PromptFileError, match="no prompt files"):
        load(tmp_path)


def test_load_rejects_wrong_file_name(tmp_path):
    d = _copy_dir(tmp_path)
    (d / "holding_text_checker_v1.0.0.yaml").rename(d / "wrong_name.yaml")
    with pytest.raises(PromptFileError, match="file name must be"):
        load(d)


def test_load_rejects_undeclared_template_variable(tmp_path):
    d = _copy_dir(tmp_path)
    p = d / "holding_text_checker_v1.0.0.yaml"
    p.write_text(p.read_text().replace("{{ instrument_name }}", "{{ instrument_nam }}"))
    with pytest.raises(PromptFileError, match="undeclared variables"):
        load(d)


def test_load_rejects_few_shot_with_wrong_vars(tmp_path):
    d = _copy_dir(tmp_path)
    p = d / "holding_text_checker_v1.0.0.yaml"
    data = yaml.safe_load(p.read_text())
    del data["few_shots"][0]["vars"]["instrument_name"]
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(PromptFileError, match="few_shots"):
        load(d)


def test_load_rejects_unknown_key_and_bad_version(tmp_path):
    d = _copy_dir(tmp_path)
    p = d / "holding_text_checker_v1.0.0.yaml"
    data = yaml.safe_load(p.read_text())
    bad = {**data, "extra_key": 1}
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(PromptFileError):
        load(d)
    p.write_text(yaml.safe_dump({**data, "version": "1.0"}))
    with pytest.raises(PromptFileError):
        load(d)


def test_load_rejects_duplicate_id_and_version(tmp_path):
    d = _copy_dir(tmp_path)
    src = d / "holding_text_checker_v1.0.0.yaml"
    sub = d / "holding_text_checker_v1.0.0.yaml"
    assert sub.exists() and src.exists()
    from registry.registry import PromptSpec, Registry
    spec = PromptSpec.model_validate(yaml.safe_load(src.read_text()))
    with pytest.raises(PromptFileError, match="duplicate"):
        Registry([spec, spec])


# ---- every few-shot answer must pass the real schema and the business rules -------------------
def _shots(reg):
    for info in reg.list():
        for i, shot in enumerate(reg.get(info.id, info.version).spec.few_shots):
            yield pytest.param(info, shot, id=f"{info.id}-{info.version}-{i}")


def _context(info, shot):
    """The RuleContext Python would build for this few-shot input."""
    v = shot.vars
    if info.id == "risk_factor_classifier":
        p = v["profile"]
        return RuleContext(lock_in_years=p["lock_in_years"], weight_pct=v["weight_pct"])
    if info.id == "profile_mismatch_validator":
        levels = {Factor(k): Level(x) for k, x in {**v["counted_levels"], **v["reported_only_levels"]}.items()}
        return RuleContext(appetite=Appetite(v["appetite"]),
                           factor_levels=verdict_levels(levels, v["n_holdings"]))
    if info.id == "portfolio_risk_summary":
        return RuleContext(
            holding_verdicts={h["instrument_id"]: Verdict(h["verdict"]) for h in v["holdings"]},
            overall_verdict=Verdict(v["overall_verdict"]))
    return None


def test_few_shot_outputs_match_schemas_and_rules():
    reg = load()
    checked = 0
    for info in reg.list():
        cls = getattr(schemas, info.output_schema)
        for i, shot in enumerate(reg.get(info.id, info.version).spec.few_shots):
            ctx = _context(info, shot)
            kwargs = {"context": {"rules": ctx}} if ctx else {}
            try:
                cls.model_validate(shot.output, **kwargs)
            except Exception as exc:                                # noqa: BLE001
                pytest.fail(f"{info.id} {info.version} few-shot {i} ({shot.note}): {exc}")
            checked += 1
    assert checked >= 20


def test_mismatch_few_shots_agree_with_the_verdict_table():
    """The verdict in each prompt-4 example must equal rules.expected_verdict on the same levels."""
    from schemas.rules import expected_verdict
    reg = load()
    for shot in reg.get("profile_mismatch_validator").spec.few_shots:
        v = shot.vars
        levels = {Factor(k): Level(x) for k, x in {**v["counted_levels"], **v["reported_only_levels"]}.items()}
        want = expected_verdict(Appetite(v["appetite"]), levels, v["n_holdings"])
        assert shot.output["verdict"] == want.value, shot.note


def test_classifier_few_shots_agree_with_python_computed_levels():
    """Concentration and liquidity in the classifier examples must match the Python rubric."""
    from schemas.rules import concentration_level, liquidity_level
    reg = load()
    for version in ("1.0.0", "1.1.0"):
        for shot in reg.get("risk_factor_classifier", version).spec.few_shots:
            levels = {f["factor"]: f["level"] for f in shot.output["factors"]}
            assert levels["concentration"] == concentration_level(shot.vars["weight_pct"]).value, shot.note
            lock = shot.vars["profile"]["lock_in_years"]
            if lock is not None:
                assert levels["liquidity"] == liquidity_level(lock).value, shot.note


def test_prompts_are_information_only():
    """No prompt text should itself tell the customer to buy, sell or hold. Examples must pass RULE4."""
    from schemas.outputs import contains_advice
    reg = load()
    for info in reg.list():
        for shot in reg.get(info.id, info.version).spec.few_shots:
            for text in json.dumps(shot.output).replace("\\n", " ").split('"'):
                if len(text) > 25 and text != DISCLAIMER:
                    assert not contains_advice(text.replace(DISCLAIMER, "")), (info.id, text)
