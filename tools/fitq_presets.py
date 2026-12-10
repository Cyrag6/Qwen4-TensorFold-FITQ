#!/usr/bin/env python3
"""Preset, pack and card-class resolver for scripts/install.sh and tools/start.sh.

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal co-authors.

Reads ENGINE_PIN.json, configs/packs.toml, configs/card-classes.toml and configs/presets/*.toml and prints
shell assignments (shlex-quoted) for the two bash scripts, so both scripts share one source of truth.

  fitq_presets.py list
  fitq_presets.py detect --compute-cap 12.1 [--vram-mib 97887]
  fitq_presets.py resolve <preset> [--arch aarch64|x86_64]
  fitq_presets.py pack <pack-name>
  fitq_presets.py sources <file.fitq or header bytes> [--hf-listing <api json>]

"sources" reads the JSON header at the start of a .fitq file (or the header bytes alone, as install.sh fetches
them) and prints one tab-separated line per file the header lists in meta.source_files: name, bytes, SHA-256,
and 1 or 0 for whether the Hugging Face listing contains it (- without a listing). TensorFold refuses to load a
pack folder in which one of these files is missing or differs.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shlex
import struct
import sys

if sys.version_info < (3, 11):
    sys.stderr.write("Error: Python 3.11 or newer is required (tomllib). Found %s.\n" % sys.version.split()[0])
    sys.exit(2)

import tomllib  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_toml(path: pathlib.Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_pin(path: pathlib.Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def pin_artifact(pin: dict, pack: str) -> dict:
    for art in pin.get("artifacts", []):
        if str(art.get("hf_repo", "")).split("/")[-1] == pack:
            return art
    raise SystemExit(f"Error: pack {pack!r} has no entry in ENGINE_PIN.json artifacts.")


def pack_info(pin: dict, packs: dict, pack: str) -> dict:
    art = pin_artifact(pin, pack)
    meta = packs.get("packs", {}).get(pack)
    if meta is None:
        raise SystemExit(f"Error: pack {pack!r} has no entry in configs/packs.toml.")
    sha = str(art.get("sha256", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise SystemExit(f"Error: ENGINE_PIN.json has no full SHA-256 for {pack!r}.")
    return {
        "name": pack,
        "repo": str(art["hf_repo"]),
        "file": str(art["file"]),
        "bytes": int(art["bytes"]),
        "sha256": sha,
        "status": str(meta.get("status", "not-released")),
        "files": [str(f) for f in meta.get("files", [])],
    }


def pack_bpw(pack: str) -> str:
    m = re.search(r"FITQ-(\d+\.\d+)bpw$", pack)
    return m.group(1) if m else ""


def load_presets(configs: pathlib.Path) -> dict[str, dict]:
    presets = {}
    for path in sorted((configs / "presets").glob("*.toml"), key=lambda q: (len(q.stem), q.stem)):
        data = load_toml(path)
        name = str(data.get("name", path.stem))
        if name != path.stem:
            raise SystemExit(f"Error: preset file {path.name} declares name {name!r}; they must match.")
        presets[name] = data
    return presets


def emit(**kv) -> None:
    for key, value in kv.items():
        if isinstance(value, (list, tuple)):
            value = " ".join(str(v) for v in value)
        print(f"{key}={shlex.quote(str(value))}")


def emit_any(fmt: str, kv: dict) -> None:
    """Shell assignments (install.sh/start.sh) or one JSON object (the PowerShell ports)."""
    if fmt == "json":
        print(json.dumps(kv))
    else:
        emit(**kv)


def cmd_list(args, pin, packs, classes, presets) -> int:
    print("Presets (only card classes with a real-hardware receipt in this repo):")
    for name, p in presets.items():
        pk = pack_info(pin, packs, p["pack"])
        drafter = p.get("drafter", "off")
        dstatus = "" if drafter == "off" else pack_info(pin, packs, drafter)["status"]
        default = " (default for its class)" if p.get("default_for_class") else ""
        print(f"  {name:<20} {p.get('title', '')}{default}")
        print(f"  {'':<20} pack {p['pack']}: {pk['status']}" + (f"; drafter: {dstatus}" if dstatus else ""))
    print("")
    print("Card classes without a preset yet:")
    for cname, c in classes.get("classes", {}).items():
        if c.get("status") != "covered":
            print(f"  {cname:<20} {c.get('label', '')}: {c.get('note', 'pending')}")
    return 0


def cmd_detect(args, pin, packs, classes, presets) -> int:
    cap = args.compute_cap.strip()
    vram = args.vram_mib
    best = None
    for cname, c in classes.get("classes", {}).items():
        if str(c.get("compute_cap")) != cap:
            continue
        need = int(c.get("min_vram_mib", 0))
        if need > 0 and (vram is None or vram < need):
            continue
        if best is None or need > int(best[1].get("min_vram_mib", 0)):
            best = (cname, c)
    if best is None:
        emit_any(args.format, dict(DETECT_CLASS="", DETECT_STATUS="unsupported", DETECT_PRESET="", DETECT_LABEL="",
                                   DETECT_NOTE=f"compute capability {cap or 'unknown'} is not a supported Blackwell target (sm_120 or sm_121)"))
        return 0
    cname, c = best
    preset = ""
    if c.get("status") == "covered":
        for name, p in presets.items():
            if p.get("card_class") == cname and p.get("default_for_class"):
                preset = name
                break
    emit_any(args.format, dict(DETECT_CLASS=cname, DETECT_STATUS=str(c.get("status", "pending")), DETECT_PRESET=preset,
                                DETECT_LABEL=str(c.get("label", cname)), DETECT_NOTE=str(c.get("note", ""))))
    return 0


def cmd_resolve(args, pin, packs, classes, presets) -> int:
    p = presets.get(args.preset)
    if p is None:
        c = classes.get("classes", {}).get(args.preset)
        if c is not None and c.get("status") != "covered":
            sys.stderr.write(f"Error: there is no preset for {c.get('label', args.preset)} yet. {c.get('note', '')}\n")
        else:
            sys.stderr.write(f"Error: unknown preset {args.preset!r}.\n")
        sys.stderr.write(f"Presets: {', '.join(presets) or 'none'} (see --list-presets).\n")
        return 2
    serve_name = p.get("serve_name", "")
    if not isinstance(serve_name, str) or (serve_name and not re.fullmatch(r"[^\s]+", serve_name)):
        raise SystemExit(f"Error: preset {args.preset!r} has invalid serve_name {serve_name!r} (expected a single model-id token without whitespace; omit it to serve the pack name).")
    # serve_name is authoritative here (the preset is the single source for the served id).
    # aktor-verify's model_aliases are only case-insensitive disambiguation hints for
    # multi-model servers, so no manifest entry needs to stay in sync with serve_name.
    pk = pack_info(pin, packs, p["pack"])
    drafter = str(p.get("drafter", "off"))
    dk = pack_info(pin, packs, drafter) if drafter != "off" else None
    eng = pin["engine"]
    sm = str(p["sm"])
    grammar = eng.get("grammar", {}) or {}
    env = p.get("env", {}) or {}
    serve_args = p.get("serve_args", []) or []
    raw_ctx = p["context"]
    if isinstance(raw_ctx, str) and raw_ctx.strip().lower() == "auto":
        preset_ctx: int | str = "auto"
    else:
        ctx_val = int(raw_ctx)
        if ctx_val <= 0:
            raise SystemExit(f"Error: preset {args.preset!r} has invalid context {raw_ctx!r}.")
        preset_ctx = ctx_val
    emit_any(args.format, dict(
        PRESET_NAME=args.preset,
        PRESET_TITLE=p.get("title", ""),
        PRESET_CLASS=p.get("card_class", ""),
        PRESET_SM=sm,
        PRESET_CONTEXT=preset_ctx,
        PRESET_PARALLEL=int(p["parallel"]),
        PRESET_SERVE_NAME=serve_name,
        PRESET_ENV=[f"{k}={v}" for k, v in env.items()],
        PRESET_ARGS=[str(x) for x in serve_args],
        PACK_NAME=pk["name"], PACK_REPO=pk["repo"], PACK_FILE=pk["file"], PACK_BYTES=pk["bytes"],
        PACK_SHA256=pk["sha256"], PACK_STATUS=pk["status"], PACK_FILES=pk["files"],
        PACK_BPW=pack_bpw(pk["name"]),
        DRAFTER_NAME=drafter,
        DRAFTER_REPO=dk["repo"] if dk else "", DRAFTER_FILE=dk["file"] if dk else "",
        DRAFTER_BYTES=dk["bytes"] if dk else 0, DRAFTER_SHA256=dk["sha256"] if dk else "",
        DRAFTER_STATUS=dk["status"] if dk else "", DRAFTER_FILES=dk["files"] if dk else [],
        ENGINE_REPO=eng["repo"], ENGINE_BRANCH=eng["branch"], ENGINE_COMMIT=eng["commit"],
        ENGINE_ZIG=eng.get("toolchain", {}).get("zig", ""), ENGINE_CUDA=eng.get("toolchain", {}).get("cuda", ""),
        GRAMMAR_LIB=grammar.get("library", ""),
        GRAMMAR_LIB_WINDOWS=(eng.get("windows") or {}).get("grammar_library", "tfgrammar.dll"),
        XGRAMMAR_REPO=grammar.get("xgrammar_repo", ""),
        XGRAMMAR_TAG=grammar.get("xgrammar_tag", ""), XGRAMMAR_COMMIT=grammar.get("xgrammar_commit", ""),
    ))
    return 0


def cmd_pack(args, pin, packs, classes, presets) -> int:
    pk = pack_info(pin, packs, args.pack)
    emit_any(args.format, dict(PACK_NAME=pk["name"], PACK_REPO=pk["repo"], PACK_FILE=pk["file"], PACK_BYTES=pk["bytes"],
                               PACK_SHA256=pk["sha256"], PACK_STATUS=pk["status"], PACK_FILES=pk["files"]))
    return 0


HEADER_MAX = 1 << 30


def fitq_header_length(path: str) -> int:
    with open(path, "rb") as fh:
        head = fh.read(16)
    if len(head) < 16 or head[:4] != b"FITQ":
        raise SystemExit("Error: %s does not start with a FITQ header." % path)
    (length,) = struct.unpack("<Q", head[8:16])
    if not 0 < length < HEADER_MAX:
        raise SystemExit("Error: implausible FITQ header length %d in %s." % (length, path))
    return length


def cmd_header_length(args, pin, packs, classes, presets) -> int:
    print(fitq_header_length(args.file))
    return 0


def cmd_sources(args, pin, packs, classes, presets) -> int:
    length = fitq_header_length(args.file)
    with open(args.file, "rb") as fh:
        fh.seek(16)
        body = fh.read(length)
    if len(body) != length:
        raise SystemExit("Error: the FITQ header in %s is truncated (%d of %d bytes)." % (args.file, len(body), length))
    sources = (json.loads(body).get("meta") or {}).get("source_files") or {}
    listed = None
    if args.hf_listing:
        with open(args.hf_listing, encoding="utf-8") as fh:
            listed = {s.get("rfilename") for s in json.load(fh).get("siblings") or []}
    for name in sorted(sources):
        entry = sources[name] or {}
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", name):
            raise SystemExit("Error: unexpected source file name %r in the FITQ header." % name)
        flag = "-" if listed is None else ("1" if name in listed else "0")
        print("%s\t%s\t%s\t%s" % (name, entry.get("bytes", ""), entry.get("sha256", ""), flag))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pin", default=str(ROOT / "ENGINE_PIN.json"))
    ap.add_argument("--configs", default=str(ROOT / "configs"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("detect")
    d.add_argument("--compute-cap", required=True)
    d.add_argument("--vram-mib", type=int)
    d.add_argument("--format", choices=("shell", "json"), default="shell")
    r = sub.add_parser("resolve")
    r.add_argument("preset")
    r.add_argument("--arch", default="")
    r.add_argument("--format", choices=("shell", "json"), default="shell")
    k = sub.add_parser("pack")
    k.add_argument("pack")
    k.add_argument("--format", choices=("shell", "json"), default="shell")
    hl = sub.add_parser("header-length")
    hl.add_argument("file")
    so = sub.add_parser("sources")
    so.add_argument("file")
    so.add_argument("--hf-listing", default="")
    args = ap.parse_args()

    configs = pathlib.Path(args.configs)
    pin = load_pin(pathlib.Path(args.pin))
    packs = load_toml(configs / "packs.toml")
    classes = load_toml(configs / "card-classes.toml")
    presets = load_presets(configs)
    handler = {"list": cmd_list, "detect": cmd_detect, "resolve": cmd_resolve, "pack": cmd_pack,
               "header-length": cmd_header_length, "sources": cmd_sources}[args.cmd]
    return handler(args, pin, packs, classes, presets)


if __name__ == "__main__":
    sys.exit(main())
