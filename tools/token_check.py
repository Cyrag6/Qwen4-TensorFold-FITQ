#!/usr/bin/env python3
"""Greedy token check for a running TensorFold server (temperature 0).

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal co-authors.

Sends six fixed prompts one at a time with temperature 0 and return_token_ids, and saves the integer token IDs.
With --reference it compares them against an earlier run and passes only when every prompt returns the
identical token-ID sequence. Used as the launch gate for a preset: run it once against the README
"Quick start" command and once against tools/start.sh --preset <name>, with the same pack and engine.

Thinking stays at the server default (the documented commands do not turn it off), so a short reply can
sit entirely in reasoning_content. A reply counts as text when content or reasoning_content is non-empty;
each row says which field held the text (text_field: content, reasoning_content, both or none).

  python3 tools/token_check.py --out documented.json
  python3 tools/token_check.py --out preset.json --reference documented.json

Standard library only. Exit code 0 on pass, 1 on a mismatch or a broken reply.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: 'The meeting is moved to Thursday afternoon because of the holiday.'",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
}


def get_json(url: str, body: dict | None = None, timeout: float = 900) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_ready(base: str, timeout_s: float) -> str:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            models = get_json(base + "/models", timeout=10)
            data = models.get("data") or []
            if data:
                return str(data[0]["id"])
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            last = str(exc)
        time.sleep(3)
    raise SystemExit(f"Error: no server answered at {base}/models within {timeout_s:.0f} s ({last}).")


def ask(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "return_token_ids": True}
    t0 = time.time()
    r = get_json(base + "/chat/completions", body)
    choice = r["choices"][0]
    ids = (r.get("tensorfold") or {}).get("token_ids")
    if ids is None:
        for value in r.values():
            if isinstance(value, dict) and "token_ids" in value:
                ids = value["token_ids"]
    usage = r.get("usage") or {}
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if content.strip() and reasoning.strip():
        field = "both"
    elif content.strip():
        field = "content"
    elif reasoning.strip():
        field = "reasoning_content"
    else:
        field = "none"
    return {"text": content, "reasoning_text": reasoning, "text_field": field, "ids": ids,
            "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "finish": choice.get("finish_reason"), "wall_s": round(time.time() - t0, 3)}


def first_diff(a, b):
    if a is None or b is None:
        return "missing"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="server base URL ending in /v1 (tools/start.ps1 serves on port 8080; pass --url http://127.0.0.1:8080/v1 there)")
    ap.add_argument("--model", default="", help="served model name (default: first entry of /v1/models)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--wait", type=float, default=900, help="seconds to wait for the server to come up")
    ap.add_argument("--label", default="")
    ap.add_argument("--reference", help="JSON from an earlier run to compare against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = a.url.rstrip("/")
    model = a.model or wait_ready(base, a.wait)
    replies = {name: ask(base, model, prompt, a.max_tokens) for name, prompt in PROMPTS.items()}
    ref = None
    if a.reference:
        with open(a.reference, encoding="utf-8") as fh:
            ref = json.load(fh)["replies"]

    rows = []
    for name, rep in replies.items():
        bad = (rep["ids"] is None or rep["text_field"] == "none"
               or "�" in rep["text"] or "�" in rep["reasoning_text"])
        row = {"prompt": name, "prompt_tokens": rep["prompt_tokens"], "completion_tokens": rep["completion_tokens"],
               "n_ids": len(rep["ids"] or []), "finish": rep["finish"], "text_field": rep["text_field"], "bad": bad}
        if ref is not None:
            row["equal_to_reference"] = rep["ids"] is not None and rep["ids"] == ref[name]["ids"]
            row["first_diff"] = first_diff(rep["ids"], ref[name]["ids"])
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {"label": a.label, "model": model, "max_tokens": a.max_tokens, "temperature": 0,
               "prompts": len(rows), "bad": sum(r["bad"] for r in rows),
               "compare": "integer token IDs (tensorfold.token_ids)",
               "text_check": "content or reasoning_content non-empty, no U+FFFD",
               "text_fields": {f: sum(r["text_field"] == f for r in rows)
                               for f in ("content", "reasoning_content", "both", "none")}}
    if ref is not None:
        summary["equal_to_reference"] = sum(r["equal_to_reference"] for r in rows)
    summary["pass"] = summary["bad"] == 0 and (ref is None or summary["equal_to_reference"] == len(rows))
    print(json.dumps(summary), flush=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows, "replies": replies}, fh, indent=1)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
