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
from schemas import Appetite, Factor, Level
from schemas.constants import DISCLAIMER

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
def test_five_prompts_and_two_versions_for_classifier_and_validator(reg):
    assert reg.ids() == sorted(IDS)
    two = ("risk_factor_classifier", "profile_mismatch_validator")
    assert len(reg.list()) == 9
    for pid in IDS:
        assert reg.versions(pid) == (["1.0.0", "1.1.0", "1.2.0"] if pid in two else ["1.0.0"])


def test_list_is_sorted_and_describes_each(reg):
    keys = [(i.id, i.version) for i in reg.list()]
    assert keys == sorted(keys)
    for info in reg.list():
        assert info.description and info.n_few_shots >= 1
        assert "qwen3-4b" in info.models


def test_every_output_schema_exists(reg):
    for info in reg.list():
        assert hasattr(schemas, info.output_schema), info.output_schema


# ---- metadata (the 12 required fields) -------------------------------------------------------
REQUIRED_FIELDS = ["id", "version", "owner", "description", "task_type", "input_schema", "output_schema",
                   "template", "model_variants", "default_params", "changelog", "created_at"]


def _yaml_files():
    return sorted(PROMPT_DIR.glob("*.yaml"))


@pytest.mark.parametrize("path", _yaml_files(), ids=lambda p: p.name)
def test_every_file_has_all_twelve_required_fields(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert [k for k in REQUIRED_FIELDS if k not in data] == []
    assert set(data["template"]) == {"system", "output_format", "task", "few_shots"}   # the four template parts
    assert data["owner"].strip() and data["default_params"]


def test_metadata_is_exposed_by_list(reg):
    for info in reg.list():
        assert info.owner and info.input_schema and info.task_type
        assert info.created_at.year >= 2026


def test_every_input_schema_exists_and_accepts_every_few_shot(reg):
    for info in reg.list():
        cls = getattr(schemas, info.input_schema)
        for i, shot in enumerate(reg.get(info.id, info.version).spec.few_shots):
            try:
                cls.model_validate(shot.vars)
            except Exception as exc:                                # noqa: BLE001
                pytest.fail(f"{info.id} {info.version} few-shot {i} ({shot.note}): {exc}")


def test_input_schema_rejects_bad_values():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        schemas.MismatchInput.model_validate({"appetite": "Reckless", "n_holdings": 1, "counted_levels": {},
                                              "reported_only_levels": {}})
    with pytest.raises(ValidationError, match="counted and reported only"):
        schemas.MismatchInput.model_validate({
            "appetite": "Moderate", "n_holdings": 2, "counted_levels": {"market": "Low"},
            "reported_only_levels": {"market": "High"}})
    with pytest.raises(ValidationError, match="disclaimer"):
        schemas.SummaryInput.model_validate({
            "appetite": "Moderate", "overall_verdict": "Match", "disclaimer": "Trust me.",
            "holdings": [{"instrument_id": "A", "name": "A", "weight_pct": 100, "lock_in_years": 0,
                          "verdict": "Match", "high_factors": [], "reasons": ["ok"]}]})
    with pytest.raises(ValidationError):
        schemas.ClassifierInput.model_validate({"profile": {}, "weight_pct": 10})


def test_changelog_lists_every_version_and_ends_at_this_one(reg):
    for pid in reg.ids():
        versions = reg.versions(pid)
        for v in versions:
            spec = reg.get(pid, v).spec
            assert [e.version for e in spec.changelog] == versions[: versions.index(v) + 1]
            assert spec.created_at == spec.changelog[-1].date


def test_default_params_match_the_model_settings(reg):
    """The prompt defaults must equal the temperature and seed that models/*.yaml really send."""
    for name in ("config.yaml", "gateway.yaml"):
        cfg = yaml.safe_load((PROMPT_DIR.parents[1] / "models" / name).read_text(encoding="utf-8"))["defaults"]
        for info in reg.list():
            spec = reg.get(info.id, info.version).spec
            assert spec.default_params["temperature"] == cfg["temperature"], (name, info.id)
            assert spec.default_params["seed"] == cfg["seed"], (name, info.id)


def test_variant_params_win_over_default_params(reg):
    p = reg.get("risk_factor_classifier", "1.2.0", "qwen3-4b")
    assert p.params["max_tokens"] == 700 and p.params["temperature"] == 0


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_load_rejects_a_file_missing_a_required_field(tmp_path, field):
    d = _copy_dir(tmp_path)
    p = d / "holding_text_checker_v1.0.0.yaml"
    data = yaml.safe_load(p.read_text())
    del data[field]
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(PromptFileError, match=field):
        load(d)


def _edit(tmp_path, change):
    d = _copy_dir(tmp_path)
    p = d / "risk_factor_classifier_v1.1.0.yaml"
    data = yaml.safe_load(p.read_text())
    change(data)
    p.write_text(yaml.safe_dump(data))
    return d


def test_load_rejects_changelog_that_does_not_end_at_this_version(tmp_path):
    d = _edit(tmp_path, lambda data: data["changelog"].pop())
    with pytest.raises(PromptFileError, match="last changelog entry"):
        load(d)


def test_load_rejects_created_at_that_differs_from_the_last_changelog_date(tmp_path):
    d = _edit(tmp_path, lambda data: data.update(created_at="2020-01-01"))
    with pytest.raises(PromptFileError, match="created_at"):
        load(d)


def test_load_rejects_unordered_changelog(tmp_path):
    d = _edit(tmp_path, lambda data: data["changelog"].reverse())
    with pytest.raises(PromptFileError, match="oldest first"):
        load(d)


def test_load_rejects_unknown_task_type_and_empty_owner(tmp_path):
    with pytest.raises(PromptFileError, match="task_type"):
        load(_edit(tmp_path / "a", lambda data: data.update(task_type="chat")))
    with pytest.raises(PromptFileError, match="owner"):
        load(_edit(tmp_path / "b", lambda data: data.update(owner="")))


# ---- get -------------------------------------------------------------------------------------
def test_get_exact_version(reg):
    assert reg.get("risk_factor_classifier", "1.0.0").version == "1.0.0"
    assert reg.get("risk_factor_classifier", "1.1.0").version == "1.1.0"


def test_get_without_version_is_latest(reg):
    assert reg.get("risk_factor_classifier").version == "1.2.0"
    assert reg.latest("risk_factor_classifier") == "1.2.0"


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
        data["changelog"] = [{**data["changelog"][-1], "version": v}]   # the last entry must be this version
        (tmp_path / f"holding_text_checker_v{v}.yaml").write_text(yaml.safe_dump(data))
    assert load(tmp_path).versions("holding_text_checker") == ["1.2.0", "1.9.0", "1.10.0"]


# ---- model variants --------------------------------------------------------------------------
def test_model_variant_applies_suffix_and_params(reg):
    plain = reg.get("holding_text_checker", "1.0.0")
    qwen = reg.get("holding_text_checker", "1.0.0", "qwen3-4b")
    other = reg.get("holding_text_checker", "1.0.0", "some-other-model")
    assert qwen.system_text.endswith("/no_think") and "/no_think" not in plain.system_text
    assert qwen.params["max_tokens"] > 0 and "max_tokens" not in plain.params and "max_tokens" not in other.params
    assert plain.params == other.params == plain.spec.default_params   # no variant: the defaults only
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
    assert out.params == {"temperature": 0, "seed": 42, "max_tokens": 300}   # default_params, then the variant's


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


def test_v120_classifier_adds_the_one_year_boundary_example(reg):
    v1, v2 = (reg.get("risk_factor_classifier", v).spec for v in ("1.1.0", "1.2.0"))
    assert v1.variables == v2.variables and v1.output_schema == v2.output_schema
    assert len(v2.few_shots) == len(v1.few_shots) + 2  # the 1-year lock-in example and the 25.5% weight example
    boundary = [s for s in v2.few_shots if s.vars["profile"]["lock_in_years"] == 1]
    assert len(boundary) == 1
    levels = {f["factor"]: f["level"] for f in boundary[0].output["factors"]}
    assert levels["liquidity"] == "Medium"
    assert "NOT above 1" in v2.system or "not above 1" in v2.system
    # the boundary example is invented: it must not be a golden-set instrument
    assert "FD_01" not in str(boundary[0].vars) and "Banyan" not in str(boundary[0].vars)


def test_v120_validator_counts_before_it_decides(reg):
    v1, v2 = (reg.get("profile_mismatch_validator", v).spec for v in ("1.1.0", "1.2.0"))
    assert v1.variables == v2.variables and v1.output_schema == v2.output_schema
    assert len(v2.few_shots) > len(v1.few_shots)
    for shot in v2.few_shots:
        keys = list(shot.output)
        assert keys == ["reasons", "verdict"], shot.note          # reasons first, so the count is written first
        first = shot.output["reasons"][0]
        assert first.startswith("Counted High factors:") and "(H = " in first, shot.note
        # the count named in the first reason must be the real count
        v = shot.vars
        n_high = sum(lv == "High" for lv in v["counted_levels"].values())
        assert f"(H = {n_high})" in first, shot.note
        named = first.split(":", 1)[1].split("(")[0].strip(" .")
        assert (0 if named == "none" else len([x for x in named.split(",") if x.strip()])) == n_high, shot.note


def test_v120_validator_covers_each_appetite_threshold(reg):
    seen = {(s.vars["appetite"], sum(lv == "High" for lv in s.vars["counted_levels"].values()))
            for s in reg.get("profile_mismatch_validator", "1.2.0").spec.few_shots}
    assert {("Moderate", 1), ("Moderate", 2), ("Aggressive", 2), ("Aggressive", 3), ("Conservative", 0),
            ("Conservative", 1)} <= seen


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
    del data["template"]["few_shots"][0]["vars"]["instrument_name"]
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


# ---- every few-shot answer must pass the real schema -------------------
def _shots(reg):
    for info in reg.list():
        for i, shot in enumerate(reg.get(info.id, info.version).spec.few_shots):
            yield pytest.param(info, shot, id=f"{info.id}-{info.version}-{i}")


def test_few_shot_outputs_match_the_schemas():
    reg = load()
    checked = 0
    for info in reg.list():
        cls = getattr(schemas, info.output_schema)
        for i, shot in enumerate(reg.get(info.id, info.version).spec.few_shots):
            try:
                cls.model_validate(shot.output)
            except Exception as exc:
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
    for version in ("1.0.0", "1.1.0", "1.2.0"):
        for shot in reg.get("risk_factor_classifier", version).spec.few_shots:
            levels = {f["factor"]: f["level"] for f in shot.output["factors"]}
            assert levels["concentration"] == concentration_level(shot.vars["weight_pct"]).value, shot.note
            lock = shot.vars["profile"]["lock_in_years"]
            if lock is not None:
                assert levels["liquidity"] == liquidity_level(lock).value, shot.note


def test_v120_classifier_has_a_concentration_boundary_example(reg):
    v2 = reg.get("risk_factor_classifier", "1.2.0").spec
    just_above = [s for s in v2.few_shots if 25 < s.vars["weight_pct"] < 26]
    assert len(just_above) == 1
    levels = {f["factor"]: f["level"] for f in just_above[0].output["factors"]}
    assert levels["concentration"] == "High"
    # invented weight: golden-set weights are 25.05, 25.00, 24.95 and round numbers, never 25.5
    assert just_above[0].vars["weight_pct"] == 25.5
    # every concentration rationale in the examples must state the number and the test
    for shot in v2.few_shots:
        r = next(f["rationale"] for f in shot.output["factors"] if f["factor"] == "concentration")
        assert " so concentration is " in r, r

