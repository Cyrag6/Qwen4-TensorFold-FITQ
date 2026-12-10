#!/usr/bin/env bash
# Qwen4-35B-A3B FITQ launcher for TensorFold (Blackwell sm_120 and sm_121)
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Upstream credit: ashhart/TensorFold (Apache-2.0), Qwen/Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-Dflash2
#
# One command: picks the preset for the detected card (or takes one by name), checks that the engine binary
# was built by scripts/install.sh from the commit in ENGINE_PIN.json and the pack folders against their
# pinned sizes, then starts
# tensorfold-native serve with exactly the flags of the README "Quick start" launch for that preset,
# and prints the OpenAI-compatible endpoint. No system settings are changed, no sudo.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
HELPER="$SCRIPT_DIR/fitq_presets.py"

PIN_FILE="$ROOT_DIR/ENGINE_PIN.json"
PRESET="${FITQ_PRESET:-auto}"
ENGINE_BIN="${FITQ_ENGINE_BIN:-$ROOT_DIR/engine/TensorFold/out/native/bin/tensorfold-native}"
WEIGHTS_DIR="${FITQ_WEIGHTS_DIR:-$ROOT_DIR/weights}"
MODEL_DIR="${FITQ_MODEL:-}"
DRAFTER_DIR_ARG="${FITQ_DRAFTER:-}"
HOST="127.0.0.1"
PORT="8000"
GPU_INDEX=""
ALLOW_UNPINNED_ENGINE=0
IGNORE_CARD_CHECK=0
BENCH=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: tools/start.sh [--preset NAME|auto] [options] [-- <extra tensorfold-native serve flags>]

Starts the OpenAI-compatible TensorFold server for one preset (configs/presets/). Default serving
keeps thinking ON, prefix caching ON, passes --kv-cache fp8 explicitly (unless --kv-cache is supplied
after --), passes --max-tokens 262144 explicitly (capped at the preset --context when the preset pins
a smaller one; an explicit --max-tokens after -- or in the preset's serve_args wins),
omits --context on auto-headroom presets so TensorFold auto-sizes up to 262,144 against
remaining VRAM after TENSORFOLD_MEMORY_RESERVE_GIB, and sets TF_DFLASH2_SUFFIX=1 on DFlash2 presets
(exact KL=0.0 hybrid suffix drafter; ON by default in both serving and --bench; set
TF_DFLASH2_SUFFIX=0 to disable for isolated ablations). On hosts with < 48 GiB total RAM, TF_FLASHNEXT_PLE_HOLD=mapped is set
automatically to keep the ~20.8 GB PLE table in page cache and prevent OOM kills on 32 GB hosts
(set TF_FLASHNEXT_PLE_HOLD=anon to override).

Presets (only card classes with a real-hardware receipt in this repo):
  rtx-pro-6000          RTX PRO 6000 96 GB: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 16 = 4.19M KV (default)
  rtx-pro-6000-quality  RTX PRO 6000 96 GB: 6.00 bpw + FITQ-6 drafter, auto (up to 256K) x 14 = 3.67M KV (max quality)
  dgx-spark             DGX Spark GB10: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 16 = 4.19M KV (default on GB10)
  dgx-spark-quality     DGX Spark GB10: 6.00 bpw + FITQ-6 drafter, 16K x 8 (max quality on GB10)
  rtx-32gb              32 GB Blackwell: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 1 (default on 32 GB)
  rtx-32gb-quality      32 GB Blackwell: 5.00 bpw + FITQ-6 drafter, auto (up to 256K) x 1 (max quality on 32 GB)
  rtx-16gb              16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 128K x 1 with expert offload (>= 32 GB RAM, default on 16 GB)
  rtx-16gb-64k          16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 64K x 1 max-speed offload (>= 32 GB RAM)
  rtx-16gb-256k         16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 256K x 1 max-context offload (>= 32 GB RAM)
  rtx-16gb-no-offload   16 GB Blackwell: 3.00 bpw all-on-card, 16K x 1 --no-drafts (safe on 16 GB RAM hosts)
  auto                  detect the card with nvidia-smi and use its default preset (default)
Only 24 GB cards have no preset yet; use the manual Quick start commands in README.md.

Options:
  --preset NAME          Preset name or auto (env FITQ_PRESET)
  --list-presets         Show presets, pack status and pending card classes, then exit
  --engine-bin PATH      tensorfold-native (env FITQ_ENGINE_BIN;
                         default: ./engine/TensorFold/out/native/bin/tensorfold-native from scripts/install.sh)
  --weights-dir PATH     Folder holding one sub-folder per pack (env FITQ_WEIGHTS_DIR; default: ./weights)
  --model DIR            Target pack folder (env FITQ_MODEL; default: <weights-dir>/<preset pack>).
                         If the folder has another name, --name <serve_name> is added so the served
                         model id is still the preset's serve_name (or the pack name when the preset
                         sets none; for example Qwen4-35B-A3B-FITQ-6.00bpw)
  --drafter DIR          FITQ-6 drafter folder (env FITQ_DRAFTER; default: <weights-dir>/<drafter pack>)
  --host ADDR            Bind address (default: 127.0.0.1)
  --port PORT            Bind port (default: 8000)
  --gpu N                Serve on GPU N (sets CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N)
  --bench                Append --no-thinking --prompt-cache-gib 0 for cold benchmark runs (keeps TF_DFLASH2_SUFFIX=1 on DFlash2 presets; set TF_DFLASH2_SUFFIX=0 to disable)
  --allow-unpinned-engine
                         Start an engine binary that scripts/install.sh did not build from the pinned commit
  --ignore-card-check    Allow a preset whose card class differs from the detected card
  --dry-run              Print the exact command and exit (works without a GPU when --preset is given)
  -h, --help             Show this help text
Flags after -- are appended to the preset command and printed as additions (for example --kv-cache bf16).
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --preset)       PRESET="${2:?missing value for --preset}"; shift 2 ;;
    --list-presets) python3 "$HELPER" --pin "$PIN_FILE" list; exit 0 ;;
    --engine-bin)   ENGINE_BIN="${2:?missing value for --engine-bin}"; shift 2 ;;
    --weights-dir)  WEIGHTS_DIR="${2:?missing value for --weights-dir}"; shift 2 ;;
    --model)        MODEL_DIR="${2:?missing value for --model}"; shift 2 ;;
    --drafter)      DRAFTER_DIR_ARG="${2:?missing value for --drafter}"; shift 2 ;;
    --host)         HOST="${2:?missing value for --host}"; shift 2 ;;
    --port)         PORT="${2:?missing value for --port}"; shift 2 ;;
    --gpu)          GPU_INDEX="${2:?missing value for --gpu}"; shift 2 ;;
    --bench)        BENCH=1; shift ;;
    --allow-unpinned-engine) ALLOW_UNPINNED_ENGINE=1; shift ;;
    --ignore-card-check)     IGNORE_CARD_CHECK=1; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    --)             shift; EXTRA_ARGS+=("$@"); break ;;
    *)              echo "Error: unknown option $1 (pass engine flags after --)." >&2; usage >&2; exit 2 ;;
  esac
done

say() { echo "[start] $*" >&2; }
die() { echo "Error: $*" >&2; exit 1; }

command -v python3 >/dev/null 2>&1 || die "python3 (3.11 or newer) is required."
[[ -f "$PIN_FILE" ]] || die "ENGINE_PIN.json not found at $PIN_FILE"

HOST_ARCH="$(uname -m)"
[[ "$HOST_ARCH" == "arm64" ]] && HOST_ARCH="aarch64"

# ---------------------------------------------------------------- card and preset
GPU_CAP=""; GPU_VRAM_MIB=""; GPU_NAME=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi -i "${GPU_INDEX:-0}" --query-gpu=name,compute_cap,memory.total \
              --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -n "$GPU_LINE" ]]; then
    IFS=',' read -r GPU_NAME GPU_CAP GPU_VRAM_MIB <<<"$GPU_LINE"
    GPU_NAME="$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')"
    GPU_CAP="$(echo "$GPU_CAP" | tr -d ' ')"
    GPU_VRAM_MIB="$(echo "$GPU_VRAM_MIB" | tr -dc '0-9')"
  fi
fi
DETECT_CLASS=""; DETECT_STATUS=""; DETECT_PRESET=""; DETECT_LABEL=""; DETECT_NOTE=""
if [[ -n "$GPU_CAP" ]]; then
  eval "$(python3 "$HELPER" --pin "$PIN_FILE" detect --compute-cap "$GPU_CAP" ${GPU_VRAM_MIB:+--vram-mib "$GPU_VRAM_MIB"})"
fi

if [[ "$PRESET" == "auto" ]]; then
  if [[ -z "$GPU_CAP" ]]; then
    die "no NVIDIA GPU visible (nvidia-smi), so the card cannot be detected. Pass --preset <name> (see --list-presets)."
  fi
  case "$DETECT_STATUS" in
    covered) PRESET="$DETECT_PRESET" ;;
    pending)
      say "This card is a ${DETECT_LABEL} ($GPU_NAME). There is no preset for it yet."
      say "$DETECT_NOTE"
      say "Covered today: RTX PRO 6000 96 GB, DGX Spark (GB10), 32 GB Blackwell, and 16 GB Blackwell. See tools/start.sh --list-presets."
      exit 3 ;;
    *) say "Unsupported GPU $GPU_NAME: $DETECT_NOTE."; exit 3 ;;
  esac
fi

RESOLVED="$(python3 "$HELPER" --pin "$PIN_FILE" resolve "$PRESET" --arch "$HOST_ARCH")" || exit 2
eval "$RESOLVED"

if [[ -n "$DETECT_CLASS" && "$DETECT_CLASS" != "$PRESET_CLASS" ]]; then
  if (( IGNORE_CARD_CHECK )); then
    say "WARNING: preset $PRESET_NAME is for card class $PRESET_CLASS, this card is $DETECT_CLASS (--ignore-card-check)."
  else
    die "preset $PRESET_NAME is for card class $PRESET_CLASS, but this GPU is a ${DETECT_LABEL} ($GPU_NAME). Pick the matching preset, or pass --ignore-card-check."
  fi
fi

[[ -n "$MODEL_DIR" ]] || MODEL_DIR="$WEIGHTS_DIR/$PACK_NAME"
[[ "$MODEL_DIR" == "/" ]] || MODEL_DIR="${MODEL_DIR%/}"
DRAFTER_DIR=""
if [[ "$DRAFTER_NAME" != "off" ]]; then
  DRAFTER_DIR="${DRAFTER_DIR_ARG:-$WEIGHTS_DIR/$DRAFTER_NAME}"
fi

# ---------------------------------------------------------------- pre-flight
file_size_bytes() { stat -L -c %s -- "$1" 2>/dev/null || stat -L -f %z -- "$1" 2>/dev/null || echo ""; }
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | awk '{print $1}'
  else shasum -a 256 -- "$1" | awk '{print $1}'; fi
}

PROBLEMS=()
check_folder() { # label dir file bytes status companions...
  local label="$1" dir="$2" file="$3" bytes="$4" status="$5"; shift 5
  local f have missing=()
  if [[ ! -f "$dir/$file" ]]; then
    if [[ "$status" == "not-released" ]]; then
      PROBLEMS+=("$label is not released on Hugging Face, and there is no local copy at $dir. Use a released preset (see --list-presets), or pass --model <folder> with your own copy.")
    else
      PROBLEMS+=("$label not found at $dir/$file. Run ./scripts/install.sh --preset $PRESET_NAME first, or pass the folder explicitly.")
    fi
    return 0
  fi
  have="$(file_size_bytes "$dir/$file")"
  if [[ "$have" != "$bytes" ]]; then
    PROBLEMS+=("$dir/$file is $have bytes, but the pinned $label is $bytes bytes. Re-run ./scripts/install.sh (it checks the SHA-256).")
  fi
  for f in "$@"; do
    [[ "$f" == *.sha256 ]] && continue
    [[ -f "$dir/$f" ]] || missing+=("$f")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    PROBLEMS+=("$dir is missing ${missing[*]}. TensorFold loads the whole folder; re-run ./scripts/install.sh.")
  fi
}
# shellcheck disable=SC2086
check_folder "$PACK_NAME" "$MODEL_DIR" "$PACK_FILE" "$PACK_BYTES" "$PACK_STATUS" $PACK_FILES
if [[ -n "$DRAFTER_DIR" ]]; then
  # shellcheck disable=SC2086
  check_folder "$DRAFTER_NAME" "$DRAFTER_DIR" "$DRAFTER_FILE" "$DRAFTER_BYTES" "$DRAFTER_STATUS" $DRAFTER_FILES
fi

ENGINE_NOTE=""
if [[ ! -x "$ENGINE_BIN" ]]; then
  PROBLEMS+=("tensorfold-native not found at $ENGINE_BIN. Run ./scripts/install.sh first, or pass --engine-bin <path>.")
else
  BIN_SHA="$(sha256_of "$ENGINE_BIN")"
  STAMP="$(dirname -- "$ENGINE_BIN")/.fitq-engine-stamp"
  # No comparison with the SHA-256 values in ENGINE_PIN.json: they identify the release gate binaries, and
  # builds are not byte-reproducible. A binary is known when scripts/install.sh built it from the pinned commit.
  if [[ -f "$STAMP" ]] && grep -qx "commit=$ENGINE_COMMIT" "$STAMP" && grep -qx "sm=$PRESET_SM" "$STAMP" \
       && grep -qx "sha256=$BIN_SHA" "$STAMP"; then
    ENGINE_NOTE="built by scripts/install.sh from the pinned commit $ENGINE_COMMIT ($BIN_SHA)"
  elif (( ALLOW_UNPINNED_ENGINE )); then
    ENGINE_NOTE="binary not built by scripts/install.sh, source commit not checked ($BIN_SHA, --allow-unpinned-engine); check it with tools/token_check.py or tools/verify.sh"
  else
    PROBLEMS+=("$ENGINE_BIN ($BIN_SHA) was not built by scripts/install.sh from commit $ENGINE_COMMIT for sm_$PRESET_SM, so its source commit cannot be checked (builds are not byte-reproducible; the SHA-256 values in ENGINE_PIN.json identify the release gate binaries only). Build it with ./scripts/install.sh, or pass --allow-unpinned-engine and check the running server with tools/token_check.py or tools/verify.sh.")
  fi
fi

# Structured output and forced tool calls need libtfgrammar, which TensorFold loads from the server's
# ../lib (where scripts/install.sh builds it), from its own folder, or from the library path.
GRAMMAR_NOTE=""
if [[ -x "$ENGINE_BIN" && -n "$GRAMMAR_LIB" ]]; then
  BIN_DIR="$(dirname -- "$ENGINE_BIN")"
  if [[ -f "$BIN_DIR/../lib/$GRAMMAR_LIB" ]]; then
    GRAMMAR_NOTE="$(cd -- "$BIN_DIR/../lib" && pwd)/$GRAMMAR_LIB"
  elif [[ -f "$BIN_DIR/$GRAMMAR_LIB" ]]; then
    GRAMMAR_NOTE="$BIN_DIR/$GRAMMAR_LIB"
  else
    # The loader path as well (LD_LIBRARY_PATH lookup taken from pull request 3).
    IFS=':' read -r -a LD_DIRS <<<"${LD_LIBRARY_PATH:-}"
    for d in ${LD_DIRS[@]+"${LD_DIRS[@]}"}; do
      if [[ -n "$d" && -f "$d/$GRAMMAR_LIB" ]]; then GRAMMAR_NOTE="$d/$GRAMMAR_LIB (LD_LIBRARY_PATH)"; break; fi
    done
  fi
  if [[ -z "$GRAMMAR_NOTE" ]]; then
    say "WARNING: no $GRAMMAR_LIB beside $ENGINE_BIN (in ../lib or its own folder) or on LD_LIBRARY_PATH."
    say "WARNING: structured output (response_format json_object or json_schema, guided_*) and tool calls with tool_choice \"required\" or a named function are refused with HTTP 400. Plain chat works."
    say "WARNING: re-run ./scripts/install.sh without --no-grammar and without --engine-bin to build it beside the engine (xgrammar $XGRAMMAR_TAG)."
  fi
fi

if [[ ${#PROBLEMS[@]} -gt 0 ]]; then
  if (( DRY_RUN )); then
    say "Dry run: a real start would stop here:"
  else
    say "Cannot start. Fix these first:"
  fi
  for p in "${PROBLEMS[@]}"; do echo "  - $p" >&2; done
  (( DRY_RUN )) || exit 1
fi

# ---------------------------------------------------------------- command
# Same order as the README "Quick start" launches:
#   <ENV> tensorfold-native serve <model> --backend cuda --drafter <dir|off> --context N --parallel N --kv-cache fp8 --host H --port P
host_mem_total_kib() {
  if [[ -n "${FITQ_HOST_MEM_KIB:-}" ]]; then
    printf '%s\n' "$FITQ_HOST_MEM_KIB"
    return 0
  fi
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ { print $2; exit }' /proc/meminfo
    return 0
  fi
  echo ""
}

HAS_NO_DRAFTS=0
if [[ " ${PRESET_ARGS:-} " == *" --no-drafts "* ]]; then
  HAS_NO_DRAFTS=1
fi

ENV_ASSIGN=()
OFFLOAD_ACTIVE=0
if [[ "${TF_FITQ_EXPERT_OFFLOAD:-}" == "1" ]]; then
  OFFLOAD_ACTIVE=1
fi
for kv in $PRESET_ENV; do
  if [[ "$kv" == TENSORFOLD_MEMORY_RESERVE_GIB=* && -n "${TENSORFOLD_MEMORY_RESERVE_GIB:-}" ]]; then
    continue
  fi
  if [[ "$kv" == TF_FITQ_EXPERT_PROFILE=* ]]; then
    if [[ -n "${TF_FITQ_EXPERT_PROFILE:-}" ]]; then
      continue
    fi
    prof_val="${kv#TF_FITQ_EXPERT_PROFILE=}"
    if [[ -n "$prof_val" && "$prof_val" != /* ]]; then
      kv="TF_FITQ_EXPERT_PROFILE=$ROOT_DIR/$prof_val"
    fi
  fi
  if [[ "$kv" == TF_FITQ_EXPERT_OFFLOAD=1 ]]; then
    OFFLOAD_ACTIVE=1
  fi
  ENV_ASSIGN+=("$kv")
done
HOST_MEM_KIB="$(host_mem_total_kib)"
OFFLOAD_MIN_RAM_KIB=$((24 * 1024 * 1024))
if (( OFFLOAD_ACTIVE )) && [[ "${FITQ_IGNORE_RAM_CHECK:-0}" != "1" ]] \
      && [[ "$HOST_MEM_KIB" =~ ^[0-9]+$ && "$HOST_MEM_KIB" -lt "$OFFLOAD_MIN_RAM_KIB" ]]; then
  HOST_MEM_GIB=$(( HOST_MEM_KIB / 1024 / 1024 ))
  die "Phase 1 cold-expert offload (TF_FITQ_EXPERT_OFFLOAD=1) requires >= 32 GB system RAM (+ TF_FLASHNEXT_PLE_HOLD=mapped), but this host has ~${HOST_MEM_GIB} GiB (< 24 GiB). Offload pins ~12.24 GiB of non-pageable host RAM for all 256 experts (invariant to --context and TF_FITQ_EXPERT_LINES) and risks OOM on 16 GB RAM hosts. On 16 GB RAM hosts, use --preset rtx-16gb-no-offload (16K all-on-card without offload), or set FITQ_IGNORE_RAM_CHECK=1 to override."
fi
LOW_RAM_THRESHOLD_KIB=$((48 * 1024 * 1024))
if [[ -z "${TF_FLASHNEXT_PLE_HOLD:-}" && " $PRESET_ENV " != *" TF_FLASHNEXT_PLE_HOLD="* \
      && "$HOST_MEM_KIB" =~ ^[0-9]+$ && "$HOST_MEM_KIB" -lt "$LOW_RAM_THRESHOLD_KIB" ]]; then
  ENV_ASSIGN+=("TF_FLASHNEXT_PLE_HOLD=mapped")
  HOST_MEM_GIB=$(( HOST_MEM_KIB / 1024 / 1024 ))
  say "Host RAM is ~${HOST_MEM_GIB} GiB (< 48 GiB): setting TF_FLASHNEXT_PLE_HOLD=mapped to keep the ~20.8 GB PLE table in page cache and prevent OOM kills on 32 GB hosts (set TF_FLASHNEXT_PLE_HOLD=anon to override)."
fi
if (( ! HAS_NO_DRAFTS )) && [[ "${DRAFTER_NAME:-off}" != "off" ]]; then
  if [[ -z "${TF_DFLASH2_SUFFIX:-}" && " $PRESET_ENV " != *" TF_DFLASH2_SUFFIX="* ]]; then
    ENV_ASSIGN+=("TF_DFLASH2_SUFFIX=1")
  fi
fi
if [[ -n "$GPU_INDEX" ]]; then
  ENV_ASSIGN+=("CUDA_DEVICE_ORDER=PCI_BUS_ID" "CUDA_VISIBLE_DEVICES=$GPU_INDEX")
fi

HAS_CONTEXT=0
HAS_KV_CACHE=0
HAS_MAX_TOKENS=0
HAS_NAME=0
HAS_NO_THINKING=0
HAS_PROMPT_CACHE=0
for arg in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
  case "$arg" in
    --context|--context=*) HAS_CONTEXT=1 ;;
    --kv-cache|--kv-cache=*) HAS_KV_CACHE=1 ;;
    --max-tokens|--max-tokens=*) HAS_MAX_TOKENS=1 ;;
    --name|--name=*) HAS_NAME=1 ;;
    --no-thinking) HAS_NO_THINKING=1 ;;
    --prompt-cache-gib|--prompt-cache-gib=*) HAS_PROMPT_CACHE=1 ;;
  esac
done

if (( HAS_NO_DRAFTS )); then
  CMD=("$ENGINE_BIN" serve "$MODEL_DIR" --backend cuda)
else
  CMD=("$ENGINE_BIN" serve "$MODEL_DIR" --backend cuda --drafter "${DRAFTER_DIR:-off}")
fi
if (( ! HAS_CONTEXT )) && [[ -n "${PRESET_CONTEXT:-}" && "${PRESET_CONTEXT}" != "auto" ]]; then
  CMD+=(--context "$PRESET_CONTEXT")
fi
CMD+=(--parallel "$PRESET_PARALLEL")
if (( ! HAS_KV_CACHE )); then
  CMD+=(--kv-cache fp8)
fi
if (( ! HAS_MAX_TOKENS )) && [[ " ${PRESET_ARGS:-} " != *" --max-tokens"* ]]; then
  DEFAULT_MAX_TOKENS=262144
  if [[ "${PRESET_CONTEXT:-}" =~ ^[0-9]+$ ]] && (( PRESET_CONTEXT < 262144 )); then
    DEFAULT_MAX_TOKENS="$PRESET_CONTEXT"
  fi
  CMD+=(--max-tokens "$DEFAULT_MAX_TOKENS")
fi
for arg in ${PRESET_ARGS:-}; do
  CMD+=("$arg")
done
CMD+=(--host "$HOST" --port "$PORT")
# TensorFold serves a folder under its folder name. A --model folder with another name still serves as
# the preset's serve_name (or the pack name when the preset sets none), unless the extra flags set
# --name themselves.
SERVE_NAME="${PRESET_SERVE_NAME:-$PACK_NAME}"
NAME_NOTE=""
if [[ "$(basename -- "$MODEL_DIR")" != "$SERVE_NAME" ]] && (( ! HAS_NAME )); then
  CMD+=(--name "$SERVE_NAME")
  if [[ "$SERVE_NAME" == "$PACK_NAME" ]]; then
    NAME_NOTE="--name $SERVE_NAME (the folder is named $(basename -- "$MODEL_DIR"))"
  else
    NAME_NOTE="--name $SERVE_NAME (preset serve_name; the folder is named $(basename -- "$MODEL_DIR"))"
  fi
fi
if (( BENCH )); then
  (( HAS_NO_THINKING )) || CMD+=(--no-thinking)
  (( HAS_PROMPT_CACHE )) || CMD+=(--prompt-cache-gib 0)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

print_cmd() {
  local first=1 a
  for a in ${ENV_ASSIGN[@]+"${ENV_ASSIGN[@]}"} "${CMD[@]}"; do
    if (( first )); then printf '%q' "$a"; first=0; else printf ' %q' "$a"; fi
  done
  printf '\n'
}

if (( DRY_RUN )); then
  print_cmd
  exit 0
fi

DISPLAY_HOST="$HOST"
[[ "$HOST" == "0.0.0.0" ]] && DISPLAY_HOST="127.0.0.1"
say "Preset:   $PRESET_NAME ($PRESET_TITLE)"
say "Engine:   $ENGINE_NOTE"
say "Grammar:  ${GRAMMAR_NOTE:-not found: structured output and required tool calls return HTTP 400}"
say "Model:    $MODEL_DIR"
if (( HAS_NO_DRAFTS )); then
  say "Drafter:  off (--no-drafts)"
else
  say "Drafter:  ${DRAFTER_DIR:-off}"
fi
if [[ -n "$NAME_NOTE" ]]; then
  say "Added so the served model id is right: $NAME_NOTE"
fi
if (( BENCH )); then
  say "Benchmark mode (--bench): --no-thinking --prompt-cache-gib 0 (TF_DFLASH2_SUFFIX=1 stays ON on DFlash2 presets unless TF_DFLASH2_SUFFIX=0 is set)"
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  say "Added to the preset command: ${EXTRA_ARGS[*]}"
fi
say "Command:  $(print_cmd)"
say "OpenAI-compatible endpoint: http://$DISPLAY_HOST:$PORT/v1 (models: http://$DISPLAY_HOST:$PORT/v1/models). Loading takes a minute."
VERIFY_HINT="./tools/verify.sh --preset $PRESET_NAME"
[[ "$HOST" == "127.0.0.1" ]] || VERIFY_HINT+=" --host $DISPLAY_HOST"
[[ "$PORT" == "8000" ]] || VERIFY_HINT+=" --port $PORT"
[[ "$WEIGHTS_DIR" == "$ROOT_DIR/weights" ]] || VERIFY_HINT+=" --weights-dir $WEIGHTS_DIR"
[[ "$MODEL_DIR" == "$WEIGHTS_DIR/$PACK_NAME" ]] || VERIFY_HINT+=" --model $MODEL_DIR"
say "Benchmark it from a second shell once it is up: $VERIFY_HINT"
exec env ${ENV_ASSIGN[@]+"${ENV_ASSIGN[@]}"} "${CMD[@]}"
