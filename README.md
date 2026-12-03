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
uv run python eval/evaluate.py --model qwen3-4b --prompt-version 1.0.0   # score the golden set (see below)
uv run pytest           # tests (a stub model is used, no Ollama needed)
uv run ruff check .     # lint
```

The page has no login and no database. `GET /api/holdings` lists the sample portfolios and `POST /api/assess` runs
`pipeline.assess`. Each holding takes about a minute with the local model, so a five-holding portfolio takes several minutes. A request may hold up to 6 holdings (`MAX_HOLDINGS` in `schemas/constants.py`).

## Evaluation

```bash
uv run python eval/evaluate.py                                    # all 24 golden cases, latest prompts, qwen3-4b
uv run python eval/evaluate.py --prompt-version 1.0.0             # pin every prompt that has 1.0.0
uv run python eval/evaluate.py --prompt-version risk_factor_classifier=1.0.0   # pin one prompt (repeatable)
uv run python eval/evaluate.py --cases N01 P02 --name quick       # a subset, into results/quick/
```

### Reproduce the reported results

Add `LLM_GW_KEY=<your key>` to `.env`. Then run one command for each gateway model:

```bash
uv run python eval/evaluate.py --model gpt-oss-20b --name gw_gptoss20b_v120
uv run python eval/evaluate.py --model qwen3-32b --name gw_qwen3_32b_v120
uv run python eval/evaluate.py --model deepseek-r1 --name gw_deepseekr1_v120
```

The gateway models are listed in `models/gateway.yaml`. Use `--no-cache` to call the models again.

The path `eval/results` is a symlink to `results/`. Use either path.

Each run writes `results/<name>/` with `summary.txt`, `metrics.json`, `metrics.csv`, `holdings.csv` (one row per
holding), `run.json` (model, prompt versions, hardware) and `cases/<id>.json` (full result and raw replies). Raw model
outputs are cached in `results/cache/`, so an interrupted run resumes and a rerun is free (`--no-cache` to redo).
A full run takes about 20 minutes on the M3 with 8 GB. Run one model at a time.

## Managing dependencies

```bash
uv add <package>          # add a runtime dependency
uv add --dev <package>    # add a dev dependency
uv lock                   # refresh uv.lock
```

Commit `pyproject.toml`, `uv.lock` and `.python-version` so the run is reproducible.
