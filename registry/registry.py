"""Versioned prompt registry.

Prompts live in `registry/prompts/<id>_v<version>.yaml`. One file is one version of one prompt.

    reg = load()                                         # read and validate every YAML file
    reg.list()                                           # what is registered
    p = reg.get("risk_factor_classifier", "1.1.0", "qwen3-4b")
    out = p.render({...variables...})                    # -> RenderedPrompt with chat messages

A YAML file has these required fields (all twelve are checked when the file is loaded):

    id, version (semver), owner, description, task_type, input_schema, output_schema, template,
    model_variants, default_params, changelog, created_at

and `variables` (the names the `template.task` text uses). The `template` field holds four parts:

- `system` and `output_format` are plain text (no templating, so JSON braces are safe).
- `task` is a Jinja2 template. It is the final user message. Undefined variables are errors.
- Each few-shot gives `vars` (rendered through the same `task` template, so the examples always have
  the same shape as the real input) and `output` (a mapping, sent as compact JSON).

Other fields:

- `input_schema` and `output_schema` name classes in schemas/. Every few-shot `vars` must pass the first.
  Every few-shot `output` must pass the second.
- `default_params` are call settings for every model (for example `max_tokens`).
- A `model_variants` entry adds a `system_suffix` and/or `params` for one model key (see models/config.yaml).
  The params are merged over `default_params`. A model with no entry gets the base prompt.
- `changelog` lists every version up to this one. The last entry must be this version.

Everything is checked when the files are loaded, so a typo fails at start-up and not in the middle
of an evaluation run.
"""

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Literal

import jinja2
import yaml
from jinja2 import meta
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

PROMPT_DIR = Path(__file__).parent / "prompts"

_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
_ID = re.compile(r"^[a-z][a-z0-9_]*$")

# No autoescape (this is plain text, not HTML). StrictUndefined turns a missing variable into an error.
_ENV = jinja2.Environment(
    undefined=jinja2.StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=False,
)


# ---- Errors ---------------------------------------------------------------------------------
class RegistryError(Exception):
    """Base class for every registry error."""


class PromptFileError(RegistryError, ValueError):
    """A YAML file is malformed, or two files clash."""


class UnknownPromptError(RegistryError, LookupError):
    """No prompt with that id."""


class UnknownVersionError(RegistryError, LookupError):
    """The prompt exists but not in that version."""


class RenderError(RegistryError, ValueError):
    """Variables passed to render() do not match what the prompt declares."""


# ---- File format ----------------------------------------------------------------------------
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FewShot(_Strict):
    note: str | None = None          # for people and tests, never sent to the model
    vars: dict[str, Any]
    output: dict[str, Any]


class Variant(_Strict):
    system_suffix: str = ""
    params: dict[str, Any] = Field(default_factory=dict)   # e.g. max_tokens, merged over default_params


class Template(_Strict):
    """The four parts of a prompt, in the order the model reads them."""

    system: str                      # system policy
    output_format: str               # output-format contract (added to the system message)
    task: str                        # task instruction: a Jinja2 template, the final user message
    few_shots: list[FewShot] = Field(min_length=1)


class ChangelogEntry(_Strict):
    version: str
    date: dt.date
    change: str = Field(min_length=10)

    @field_validator("version")
    @classmethod
    def _version_ok(cls, v: str) -> str:
        if not _SEMVER.match(v):
            raise ValueError(f"changelog version {v!r} must look like 1.2.3")
        return v


TaskType = Literal["classification", "extraction", "validation", "summarisation"]


class PromptSpec(_Strict):
    """One YAML file. All twelve metadata fields are required."""

    id: str
    version: str
    owner: str = Field(min_length=1)
    description: str = Field(min_length=10)
    task_type: TaskType
    input_schema: str                # name of the class in schemas/ that describes `variables`
    output_schema: str               # name of the class in schemas/ that validates the reply
    variables: list[str]
    template: Template
    model_variants: dict[str, Variant]
    default_params: dict[str, Any]   # call settings for every model. A variant's params win over these
    changelog: list[ChangelogEntry] = Field(min_length=1)
    created_at: dt.date

    # Short names for the parts of `template`, so callers write spec.few_shots and not spec.template.few_shots.
    @property
    def system(self) -> str:
        return self.template.system

    @property
    def output_format(self) -> str:
        return self.template.output_format

    @property
    def task(self) -> str:
        return self.template.task

    @property
    def few_shots(self) -> list[FewShot]:
        return self.template.few_shots

    @property
    def variants(self) -> dict[str, Variant]:
        return self.model_variants

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not _ID.match(v):
            raise ValueError(f"id {v!r} must be lower_snake_case")
        return v

    @field_validator("version")
    @classmethod
    def _version_ok(cls, v: str) -> str:
        if not _SEMVER.match(v):
            raise ValueError(f"version {v!r} must look like 1.2.3 (quote it in YAML)")
        return v

    @model_validator(mode="after")
    def _changelog_ends_at_this_version(self) -> "PromptSpec":
        versions = [e.version for e in self.changelog]
        keys = [_version_key(v) for v in versions]
        if keys != sorted(set(keys)):
            raise ValueError(f"changelog versions must be unique and oldest first, got {versions}")
        if versions[-1] != self.version:
            raise ValueError(f"the last changelog entry must be version {self.version}, got {versions[-1]}")
        if self.created_at != self.changelog[-1].date:
            raise ValueError(
                f"created_at {self.created_at} must equal the date of the {self.version} changelog entry "
                f"({self.changelog[-1].date})"
            )
        return self

    @model_validator(mode="after")
    def _template_matches_variables(self) -> "PromptSpec":
        declared = set(self.variables)
        if len(declared) != len(self.variables):
            raise ValueError("variables has a duplicate")
        try:
            used = meta.find_undeclared_variables(_ENV.parse(self.task))
        except jinja2.TemplateSyntaxError as exc:
            raise ValueError(f"task template has a syntax error: {exc}") from exc
        if used - declared:
            raise ValueError(f"task uses undeclared variables: {sorted(used - declared)}")
        for i, shot in enumerate(self.few_shots):
            if set(shot.vars) != declared:
                raise ValueError(
                    f"few_shots[{i}].vars must have exactly the declared variables "
                    f"(missing {sorted(declared - set(shot.vars))}, extra {sorted(set(shot.vars) - declared)})"
                )
        return self


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in version.split("."))


@cache
def _compile(task: str) -> jinja2.Template:
    return _ENV.from_string(task)


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# `{{ value | json }}` in a template. Jinja's built-in `tojson` escapes <, > and ' for HTML, which
# would change the text the model sees, so we register a plain one.
_ENV.filters["json"] = _json


# ---- Resolved prompt ------------------------------------------------------------------------
@dataclass(frozen=True)
class RenderedPrompt:
    prompt_id: str
    version: str
    model: str | None
    messages: list[dict[str, str]]       # system, (user, assistant) per few-shot, final user
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def system(self) -> str:
        return self.messages[0]["content"]

    @property
    def user(self) -> str:
        return self.messages[-1]["content"]


@dataclass(frozen=True)
class Prompt:
    """One (id, version) with the variant for one model already applied."""

    spec: PromptSpec
    model: str | None = None

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def version(self) -> str:
        return self.spec.version

    @property
    def variant(self) -> Variant | None:
        return self.spec.variants.get(self.model) if self.model else None

    @property
    def params(self) -> dict[str, Any]:
        """`default_params`, with the params of this model's variant (if any) merged over them."""
        merged = dict(self.spec.default_params)
        if self.variant:
            merged.update(self.variant.params)
        return merged

    @property
    def system_text(self) -> str:
        """Policy, output format and (if the model has a variant) its suffix. This is the system message."""
        parts = [self.spec.system.strip(), self.spec.output_format.strip()]
        if self.variant and self.variant.system_suffix.strip():
            parts.append(self.variant.system_suffix.strip())
        return "\n\n".join(parts)

    def _render_task(self, variables: dict[str, Any]) -> str:
        declared = set(self.spec.variables)
        missing, extra = declared - set(variables), set(variables) - declared
        if missing or extra:
            raise RenderError(
                f"{self.id} {self.version}: missing variables {sorted(missing)}, unexpected variables {sorted(extra)}"
            )
        try:
            return _compile(self.spec.task).render(**variables).strip()
        except jinja2.UndefinedError as exc:   # e.g. a dict item without the key the template reads
            raise RenderError(f"{self.id} {self.version}: {exc}") from exc

    def render(self, variables: dict[str, Any]) -> RenderedPrompt:
        messages = [{"role": "system", "content": self.system_text}]
        for shot in self.spec.few_shots:
            messages.append({"role": "user", "content": self._render_task(shot.vars)})
            messages.append({"role": "assistant", "content": _json(shot.output)})
        messages.append({"role": "user", "content": self._render_task(variables)})
        return RenderedPrompt(self.id, self.version, self.model, messages, self.params)

    def template_text(self) -> str:
        """Everything that is fixed in this prompt, as one string: system message, rendered few-shots,
        and the unrendered task template. This is what token_count.py measures."""
        parts = [self.system_text]
        for shot in self.spec.few_shots:
            parts += [self._render_task(shot.vars), _json(shot.output)]
        parts.append(self.spec.task.strip())
        return "\n\n".join(parts)


@dataclass(frozen=True)
class PromptInfo:
    id: str
    version: str
    owner: str
    description: str
    task_type: str
    input_schema: str
    output_schema: str
    created_at: dt.date
    n_few_shots: int
    models: tuple[str, ...]     # models with a variant


# ---- Registry -------------------------------------------------------------------------------
class Registry:
    def __init__(self, specs: list[PromptSpec]):
        self._specs: dict[str, dict[str, PromptSpec]] = {}
        for spec in specs:
            by_version = self._specs.setdefault(spec.id, {})
            if spec.version in by_version:
                raise PromptFileError(f"duplicate prompt {spec.id} {spec.version}")
            by_version[spec.version] = spec

    def ids(self) -> list[str]:
        return sorted(self._specs)

    def versions(self, prompt_id: str) -> list[str]:
        """Versions of one prompt, oldest first."""
        if prompt_id not in self._specs:
            raise UnknownPromptError(f"unknown prompt id {prompt_id!r}. Known ids: {self.ids()}")
        return sorted(self._specs[prompt_id], key=_version_key)

    def latest(self, prompt_id: str) -> str:
        return self.versions(prompt_id)[-1]

    def get(self, prompt_id: str, version: str | None = None, model: str | None = None) -> Prompt:
        """Look up a prompt. `version=None` means the latest. `model` picks that model's variant if it has one."""
        versions = self.versions(prompt_id)   # raises UnknownPromptError
        if version is None:
            version = versions[-1]
        if version not in self._specs[prompt_id]:
            raise UnknownVersionError(f"{prompt_id} has no version {version!r}. Known versions: {versions}")
        return Prompt(self._specs[prompt_id][version], model)

    def list(self) -> list[PromptInfo]:
        """Every (id, version), sorted by id and then version."""
        return [
            PromptInfo(s.id, s.version, s.owner, s.description, s.task_type, s.input_schema, s.output_schema,
                       s.created_at, len(s.few_shots), tuple(sorted(s.variants)))
            for pid in self.ids()
            for s in (self._specs[pid][v] for v in self.versions(pid))
        ]

    def render(self, prompt_id: str, variables: dict[str, Any], version: str | None = None,
               model: str | None = None) -> RenderedPrompt:
        return self.get(prompt_id, version, model).render(variables)


def load(directory: Path | str = PROMPT_DIR) -> Registry:
    """Read every `*.yaml` in `directory`. Raises PromptFileError naming the file if anything is wrong."""
    directory = Path(directory)
    files = sorted(directory.glob("*.yaml"))
    if not files:
        raise PromptFileError(f"no prompt files in {directory}")
    specs = []
    for path in files:
        try:
            spec = PromptSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (ValidationError, yaml.YAMLError) as exc:
            raise PromptFileError(f"{path.name}: {exc}") from exc
        expected = f"{spec.id}_v{spec.version}.yaml"
        if path.name != expected:
            raise PromptFileError(f"{path.name}: file name must be {expected}")
        specs.append(spec)
    return Registry(specs)


__all__ = [
    "PROMPT_DIR",
    "ChangelogEntry",
    "FewShot",
    "Prompt",
    "PromptFileError",
    "PromptInfo",
    "PromptSpec",
    "Registry",
    "RegistryError",
    "RenderError",
    "RenderedPrompt",
    "Template",
    "UnknownPromptError",
    "UnknownVersionError",
    "Variant",
    "load",
]
