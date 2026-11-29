# Customer Portfolio Risk Assessment

PCAM ZG516 Applied Generative AI, Assignment 2 Part B (Versioned Prompt Registry).
See `plan.md` for the implementation plan.

## Setup (uv)

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 automatically if needed.

```bash
uv sync                 # creates .venv and installs locked dependencies
cp .env.example .env    # defaults work for local Ollama (not committed)
```

## Run

```bash
uv run python eval/evaluate.py --model <model> --prompt-version <version>
uv run pytest           # tests
uv run ruff check .     # lint
```

## Managing dependencies

```bash
uv add <package>          # add a runtime dependency
uv add --dev <package>    # add a dev dependency
uv lock                   # refresh uv.lock
```

Commit `pyproject.toml`, `uv.lock` and `.python-version` so the run is reproducible.
