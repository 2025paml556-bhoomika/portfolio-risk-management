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
uv run uvicorn app.main:app                  # web page at http://127.0.0.1:8000 (needs `ollama serve` and qwen3:4b)
uv run python pipeline.py --portfolio P1_EQUITY --appetite Moderate   # same pipeline from the command line
uv run python eval/evaluate.py --model <model> --prompt-version <version>
uv run pytest           # tests (a stub model is used, no Ollama needed)
uv run ruff check .     # lint
```

The page has no login and no database. `GET /api/holdings` lists the sample portfolios and `POST /api/assess` runs
`pipeline.assess`. Each holding takes about a minute with the local model, so a five-holding portfolio takes several minutes. A request may hold up to 6 holdings (`MAX_HOLDINGS` in `schemas/constants.py`).

## Managing dependencies

```bash
uv add <package>          # add a runtime dependency
uv add --dev <package>    # add a dev dependency
uv lock                   # refresh uv.lock
```

Commit `pyproject.toml`, `uv.lock` and `.python-version` so the run is reproducible.
