"""Count the tokens of every registered prompt with the gateway's own usage numbers.

    uv run python token_count_gateway.py                     # all gateway models
    uv run python token_count_gateway.py --model gpt-oss-20b

For each prompt, the script sends `Prompt.template_text()` as one user message with max_tokens=1.
The gateway returns usage.prompt_tokens, counted with that model's own tokenizer.
A baseline call with a one-word message gives the chat-wrapper overhead. The script subtracts it.
Cost: about 10 short calls per model, no generation.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

from models.gateway import GatewayClient, gateway_models
from registry import load


def prompt_tokens(client: GatewayClient, text: str) -> int:
    body = {
        "model": client.tag,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 1,
        "seed": client.defaults["seed"],
    }
    if client.send_temperature:
        body["temperature"] = client.defaults["temperature"]
    req = urllib.request.Request(client.url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {client.key}"})
    try:
        with urllib.request.urlopen(req, timeout=client.timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}") from exc
    return data["usage"]["prompt_tokens"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="one model key from models/gateway.yaml (default: all)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    reg = load()
    keys = [args.model] if args.model else list(gateway_models())
    out = {}
    for key in keys:
        client = GatewayClient(key)
        try:
            base = prompt_tokens(client, "x")
        except RuntimeError as exc:
            out[key] = {"error": str(exc)}
            continue
        rows = []
        for info in reg.list():
            text = reg.get(info.id, info.version, key).template_text()
            try:
                n = prompt_tokens(client, text) - base
            except RuntimeError as exc:
                rows.append({"id": info.id, "version": info.version, "error": str(exc)})
                continue
            rows.append({"id": info.id, "version": info.version, "tokens": n,
                         "latest": info.version == reg.latest(info.id)})
        out[key] = {"baseline": base, "rows": rows,
                    "total_latest": sum(r.get("tokens", 0) for r in rows if r.get("latest"))}

    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for key, res in out.items():
        print(f"== {key}")
        if "error" in res:
            print("  ERROR:", res["error"])
            continue
        print(f"  wrapper overhead removed: {res['baseline']} tokens")
        for r in res["rows"]:
            note = "" if r.get("latest") else "older version"
            print(f"  {r['id']:28} {r['version']:8} {r.get('tokens', r.get('error')):>7}  {note}")
        print(f"  TOTAL (latest versions): {res['total_latest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
