"""Run the golden set through the pipeline with one model and one set of prompt versions, then score it.

    uv run python eval/evaluate.py --model qwen3-4b                          # latest version of every prompt
    uv run python eval/evaluate.py --model qwen3-4b --prompt-version 1.0.0   # every prompt that has 1.0.0 uses it
    uv run python eval/evaluate.py --prompt-version risk_factor_classifier=1.0.0 --prompt-version profile_mismatch_validator=1.1.0
    uv run python eval/evaluate.py --cases N01 P02                           # only these cases

`--prompt-version X.Y.Z` pins that version for every prompt that has it. The others stay on their latest version.
`--prompt-version <prompt_id>=X.Y.Z` pins one prompt. Repeat the flag to pin several. The versions that were
really used are printed and saved in run.json.

Output, in results/<run name>/ :
    metrics.json   all metrics, nested            metrics.csv   the same, one row per number (key, value)
    holdings.csv   one row per holding             summary.txt   the table printed at the end
    run.json       model, hardware, prompt versions, time        cases/<id>.json  full result, score and raw replies

Raw outputs are cached in results/cache/, keyed by model, prompt text and request. An interrupted run picks up
where it stopped. `--no-cache` ignores the cache. Needs Ollama running with the model in models/config.yaml.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import metrics
from logging_setup import setup_logging
from pipeline import DEFAULT_MODEL, LLM, Pipeline
from registry import registry as reg_mod
from schemas import PortfolioRequest

RESULTS = ROOT / "results"


# ---- Prompt versions -------------------------------------------------------------------------
def resolve_versions(reg: reg_mod.Registry, pins: list[str]) -> dict[str, str]:
    """Turn the --prompt-version flags into {prompt_id: version}. Raises ValueError on a typo."""
    out: dict[str, str] = {}
    for pin in pins:
        if "=" in pin:
            pid, ver = (s.strip() for s in pin.split("=", 1))
            if ver not in reg.versions(pid):   # raises UnknownPromptError for a bad id
                raise ValueError(f"{pid} has no version {ver!r}. Known versions: {reg.versions(pid)}")
            out[pid] = ver
        else:
            hits = [pid for pid in reg.ids() if pin in reg.versions(pid)]
            if not hits:
                known = sorted({v for pid in reg.ids() for v in reg.versions(pid)})
                raise ValueError(f"no prompt has version {pin!r}. Known versions: {known}")
            for pid in hits:
                out.setdefault(pid, pin)   # an explicit id=version flag wins over a bare version
    return out


def versions_in_use(reg: reg_mod.Registry, pinned: dict[str, str]) -> dict[str, str]:
    return {pid: pinned.get(pid) or reg.latest(pid) for pid in reg.ids()}


# ---- Cache -----------------------------------------------------------------------------------
def _prompt_bytes(pid: str, version: str) -> bytes:
    return (ROOT / "registry" / "prompts" / f"{pid}_v{version}.yaml").read_bytes()


def cache_key(model: str, used: dict[str, str], case: metrics.Case, extra: str = "") -> str:
    """Changes when the model, any prompt file, the model settings, the request or the golden case changes."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update((ROOT / "models" / "config.yaml").read_bytes())
    for pid in sorted(used):
        h.update(_prompt_bytes(pid, used[pid]))
    h.update(json.dumps(case.request, sort_keys=True).encode())
    h.update(extra.encode())
    return h.hexdigest()[:24]


def _read_cache(key: str) -> dict | None:
    path = RESULTS / "cache" / f"{key}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_cache(key: str, record: dict) -> None:
    path = RESULTS / "cache" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, default=str), encoding="utf-8")


# ---- Running ---------------------------------------------------------------------------------
def run_case(pipe: Pipeline, case: metrics.Case, key: str, use_cache: bool) -> tuple[dict, bool]:
    """(record, from_cache). The record is {"result", "error", "seconds"}. A crash is recorded, never raised."""
    if use_cache and (hit := _read_cache(key)):
        return hit, True
    t = time.perf_counter()
    try:
        result = pipe.assess(PortfolioRequest.model_validate(case.request)).model_dump(mode="json")
        record = {"result": result, "error": None}
    except Exception as exc:  # noqa: BLE001  one bad case must not stop the run
        record = {"result": None, "error": f"{type(exc).__name__}: {exc}"}
    record["seconds"] = round(time.perf_counter() - t, 1)
    if record["error"] is None:    # do not cache crashes: rerun them next time
        _write_cache(key, record)
    return record, False


def hardware(model: str | None = None) -> dict:
    """Where the model ran. A gateway model ran on the provider's servers, so report its `serving` block from
    models/gateway.yaml. Any other model ran on this machine, so report the block from models/config.yaml."""
    from models.gateway import gateway_models
    served = gateway_models().get(model or "")
    if served is not None:
        return {"where": "remote, through the LLM gateway", **served.get("serving", {}),
                "client_os": platform.platform(), "client_python": platform.python_version()}
    cfg = yaml.safe_load((ROOT / "models" / "config.yaml").read_text(encoding="utf-8"))
    return {**cfg.get("hardware", {}), "os": platform.platform(), "python": platform.python_version()}


def run_eval(client: LLM, pinned: dict[str, str], cases: list[metrics.Case], out_dir: Path,
             use_cache: bool = True, say=print) -> dict:
    """Run every case, write all files into `out_dir`, return the metrics dict."""
    reg = reg_mod.load()
    pipe = Pipeline(client, registry=reg, versions=pinned)
    used = versions_in_use(reg, pinned)
    model = pipe.model_key
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    t0 = time.perf_counter()

    scored = []
    for i, case in enumerate(cases, 1):
        key = cache_key(model, used, case)
        record, cached = run_case(pipe, case, key, use_cache)
        sc = metrics.score_case(case, record["result"], seconds=record["seconds"], error=record["error"])
        scored.append(sc)
        (out_dir / "cases" / f"{case.id}.json").write_text(
            json.dumps({"id": case.id, "cache_key": key, "from_cache": cached, "request": case.request,
                        "score": {k: v for k, v in sc.items() if k != "calls"}, **record},
                       ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        marks = "".join("." if r["verdict_ok"] else "X" for r in sc["holdings"])
        c = sc["case"]
        say(f"[{i:>2}/{len(cases)}] {case.id}: {record['seconds']:>6}s{' (cached)' if cached else ''}  "
            f"verdicts [{marks}]  overall {'ok' if c['overall_ok'] else 'WRONG'}"
            f"{'  CRASH ' + record['error'][:80] if record['error'] else ''}"
            f"{'  LEAK ' + str(c['leaked']) if c['leaked'] else ''}")

    m = metrics.aggregate(scored)
    wall = round(time.perf_counter() - t0, 1)
    write_outputs(out_dir, m, scored, {
        "model": model, "prompt_versions": used, "pinned": pinned, "cases": [c.id for c in cases],
        "started": started.isoformat(timespec="seconds"), "wall_seconds": wall, "hardware": hardware(model),
        "note": ("LLM gateway: latency includes the network and server load, not this machine."
                 if getattr(client, "url", "").endswith("/v1/chat/completions")
                 else "Local Ollama, so no API cost. Latency is from this machine only.")})
    return m


def write_outputs(out_dir: Path, m: dict, scored: list[dict], meta: dict) -> None:
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out_dir / "summary.txt").write_text(metrics.summary_text(m) + "\n", encoding="utf-8")
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(metrics.flatten(m))
    rows = [{k: v for k, v in r.items() if k != "p3_pairs"} for s in scored for r in s["holdings"]]
    with (out_dir / "holdings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---- Command line ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate one model and one set of prompt versions on the golden set.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"key in models/config.yaml (default {DEFAULT_MODEL})")
    ap.add_argument("--prompt-version", action="append", default=[], metavar="VER|ID=VER",
                    help="pin a version for all prompts that have it, or one prompt (repeatable). Default: latest")
    ap.add_argument("--cases", nargs="*", help="only these case ids, e.g. N01 P02 (default: all 24)")
    ap.add_argument("--name", help="output folder name under results/ (default: <model>_<time>)")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached raw outputs and call the model again")
    args = ap.parse_args(argv)

    setup_logging()
    reg = reg_mod.load()
    try:
        pinned = resolve_versions(reg, args.prompt_version)
    except (ValueError, reg_mod.RegistryError) as exc:
        print(f"error: {exc}")
        return 2
    cases = metrics.load_cases()
    if args.cases:
        known = {c.id for c in cases}
        if bad := sorted(set(args.cases) - known):
            print(f"error: unknown case id(s) {bad}. Known: {sorted(known)}")
            return 2
        cases = [c for c in cases if c.id in set(args.cases)]

    from models.client import ModelError, OllamaClient
    from models.gateway import GatewayClient, gateway_models
    try:
        if args.model in gateway_models():   # models/gateway.yaml: served by the LLM gateway
            client = GatewayClient(args.model)
        else:
            client = OllamaClient(args.model)
    except KeyError:
        print(f"error: model {args.model!r} is not in models/config.yaml or models/gateway.yaml")
        return 2
    except ModelError as exc:
        print(f"error: {exc}")
        return 2

    name = args.name or f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = RESULTS / name
    used = versions_in_use(reg, pinned)
    print(f"model {args.model} | {len(cases)} cases | prompt versions {used}\nwriting to {out_dir}", flush=True)
    m = run_eval(client, pinned, cases, out_dir, use_cache=not args.no_cache)
    print("\n" + metrics.summary_text(m) + f"\n\nsaved: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
