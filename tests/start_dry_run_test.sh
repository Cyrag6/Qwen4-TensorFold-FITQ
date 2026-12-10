#!/usr/bin/env bash
# Dry-run checks for tools/start.sh UX defaults across all 10 verified presets.
# No GPU, no CUDA and no network needed.
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
#   bash tests/start_dry_run_test.sh
set -uo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
START="$ROOT_DIR/tools/start.sh"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/fitq-start-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

FAILS=0
pass() { echo "PASS $1"; }
fail() { echo "FAIL $1"; FAILS=$((FAILS + 1)); }

run_start() { # out-file err-file args...
  local out="$1" err="$2"; shift 2
  "$START" --ignore-card-check --dry-run "$@" >"$out" 2>"$err"
}

ALL_PRESETS=(
  rtx-pro-6000
  rtx-pro-6000-quality
  dgx-spark
  dgx-spark-quality
  rtx-32gb
  rtx-32gb-quality
  rtx-16gb
  rtx-16gb-64k
  rtx-16gb-256k
  rtx-16gb-no-offload
)

# 1. Default serving mode across all 10 presets (high-RAM mock, unset TF_DFLASH2_SUFFIX)
# Expected default --max-tokens per preset: 262144 (engine window ceiling; the engine clamps
# the server default to the room left in the actually-resolved window), capped at a smaller
# pinned --context.
expected_max_tokens() {
  case "$1" in
    dgx-spark-quality|rtx-16gb-no-offload) echo 16384 ;;
    rtx-16gb-64k) echo 65536 ;;
    rtx-16gb) echo 131072 ;;
    *) echo 262144 ;;
  esac
}
for preset in "${ALL_PRESETS[@]}"; do
  out="$TMP/$preset.out"
  err="$TMP/$preset.err"
  want_max_tokens="$(expected_max_tokens "$preset")"
  if ! FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD -u TF_DFLASH2_SUFFIX "$START" --ignore-card-check --dry-run --preset "$preset" >"$out" 2>"$err" \
    || ! grep -q -- "--kv-cache fp8" "$out" \
    || ! grep -q -- "--max-tokens $want_max_tokens" "$out" \
    || [[ "$(grep -o -- '--max-tokens' "$out" | wc -l | tr -d ' ')" != "1" ]] \
    || grep -q -- "--prompt-cache-gib" "$out" \
    || grep -q -- "--no-thinking" "$out"; then
    fail "1.$preset default mode"; cat "$out" "$err"
    continue
  fi

  case "$preset" in
    rtx-pro-6000|dgx-spark)
      if ! grep -q -- "--context" "$out" \
        && grep -q -- "--parallel 16" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-4.00bpw" "$out" \
        && grep -q "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9" "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out" \
        && grep -q -- "--drafter " "$out"; then
        pass "1.$preset default flags (auto context omitted, --parallel 16, PLAIN_STREAMS=9, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-pro-6000-quality)
      if ! grep -q -- "--context" "$out" \
        && grep -q -- "--parallel 14" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-6.00bpw" "$out" \
        && grep -q "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9" "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out"; then
        pass "1.$preset default flags (6.00 bpw, auto context omitted, --parallel 14, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    dgx-spark-quality)
      if grep -q -- "--context 16384 --parallel 8" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-6.00bpw" "$out" \
        && grep -q "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9" "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out"; then
        pass "1.$preset default flags (6.00 bpw --context 16384 --parallel 8, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-32gb)
      if ! grep -q -- "--context" "$out" \
        && grep -q -- "--parallel 1" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-4.00bpw" "$out" \
        && grep -q -- "--drafter " "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out" \
        && ! grep -q "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS" "$out"; then
        pass "1.$preset default flags (4.00 bpw, auto context omitted, --parallel 1, TF_DFLASH2_SUFFIX=1, no PLAIN_STREAMS)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-32gb-quality)
      if ! grep -q -- "--context" "$out" \
        && grep -q -- "--parallel 1" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-5.00bpw" "$out" \
        && grep -q -- "--drafter " "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out" \
        && ! grep -q "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS" "$out"; then
        pass "1.$preset default flags (5.00 bpw, auto context omitted, --parallel 1, TF_DFLASH2_SUFFIX=1, no PLAIN_STREAMS)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-16gb)
      if grep -q -- "--context 131072 --parallel 1 --kv-cache fp8" "$out" \
        && grep -q "TF_FITQ_EXPERT_OFFLOAD=1" "$out" \
        && grep -q "TF_FITQ_EXPERT_LINES=160" "$out" \
        && grep -q "TF_FITQ_EXPERT_PROFILE=$ROOT_DIR/configs/profiles/qwen4exp-40x256.prof" "$out" \
        && grep -q "TF_FLASHNEXT_CHUNK=128" "$out" \
        && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-3.00bpw" "$out" \
        && grep -q -- "--drafter " "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out" \
        && ! grep -q -- "--no-drafts" "$out"; then
        pass "1.$preset default flags (3.00 bpw + DFlash2, 128K offload L=160, profile resolved, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-16gb-64k)
      if grep -q -- "--context 65536 --parallel 1 --kv-cache fp8" "$out" \
        && grep -q "TF_FITQ_EXPERT_OFFLOAD=1" "$out" \
        && grep -q "TF_FITQ_EXPERT_LINES=176" "$out" \
        && grep -q "TF_FITQ_EXPERT_PROFILE=$ROOT_DIR/configs/profiles/qwen4exp-40x256.prof" "$out" \
        && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$out" \
        && grep -q -- "--drafter " "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out"; then
        pass "1.$preset default flags (3.00 bpw + DFlash2, 64K offload L=176, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-16gb-256k)
      if grep -q -- "--context 262144 --parallel 1 --kv-cache fp8" "$out" \
        && grep -q "TF_FITQ_EXPERT_OFFLOAD=1" "$out" \
        && grep -q "TF_FITQ_EXPERT_LINES=128" "$out" \
        && grep -q "TF_FITQ_EXPERT_PROFILE=$ROOT_DIR/configs/profiles/qwen4exp-40x256.prof" "$out" \
        && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$out" \
        && grep -q -- "--drafter " "$out" \
        && grep -q "TF_DFLASH2_SUFFIX=1" "$out"; then
        pass "1.$preset default flags (3.00 bpw + DFlash2, 256K offload L=128, TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
    rtx-16gb-no-offload)
      if grep -q -- "--context 16384 --parallel 1 --kv-cache fp8 --max-tokens 16384 --no-drafts" "$out" \
        && grep -q "TF_FLASHNEXT_CHUNK=128" "$out" \
        && grep -q "Qwen4-35B-A3B-FITQ-3.00bpw" "$out" \
        && ! grep -q -- "--drafter" "$out" \
        && ! grep -q "TF_FITQ_EXPERT_OFFLOAD=1" "$out" \
        && ! grep -q "TF_DFLASH2_SUFFIX=1" "$out"; then
        pass "1.$preset default flags (3.00 bpw --context 16384 --no-drafts, no --drafter, no offload, no TF_DFLASH2_SUFFIX=1)"
      else
        fail "1.$preset flags"; cat "$out"
      fi
      ;;
  esac
done

# 2. --bench mode keeps TF_DFLASH2_SUFFIX=1 on all 9 DFlash2 presets (and omits it on rtx-16gb-no-offload --no-drafts) while appending --no-thinking --prompt-cache-gib 0
for preset in "${ALL_PRESETS[@]}"; do
  if ! FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD -u TF_DFLASH2_SUFFIX "$START" --ignore-card-check --dry-run --preset "$preset" --bench >"$TMP/$preset.bench.out" 2>"$TMP/$preset.bench.err" \
    || ! grep -q -- "--no-thinking --prompt-cache-gib 0" "$TMP/$preset.bench.out" \
    || ! grep -q -- "--kv-cache fp8" "$TMP/$preset.bench.out"; then
    fail "2.$preset --bench mode"; cat "$TMP/$preset.bench.out" "$TMP/$preset.bench.err"
    continue
  fi
  if [[ "$preset" == "rtx-16gb-no-offload" ]]; then
    if ! grep -q "TF_DFLASH2_SUFFIX=1" "$TMP/$preset.bench.out"; then
      pass "2.$preset --bench appends --no-thinking --prompt-cache-gib 0 without TF_DFLASH2_SUFFIX=1"
    else
      fail "2.$preset --bench should not set TF_DFLASH2_SUFFIX=1"; cat "$TMP/$preset.bench.out"
    fi
  else
    if grep -q "TF_DFLASH2_SUFFIX=1" "$TMP/$preset.bench.out" \
      && ! grep -q "TF_DFLASH2_SUFFIX=0" "$TMP/$preset.bench.out"; then
      pass "2.$preset --bench keeps TF_DFLASH2_SUFFIX=1 and appends --no-thinking --prompt-cache-gib 0"
    else
      fail "2.$preset --bench should keep TF_DFLASH2_SUFFIX=1"; cat "$TMP/$preset.bench.out"
    fi
  fi
done

# 2b. Caller TF_DFLASH2_SUFFIX=0 under --bench is respected and does not emit TF_DFLASH2_SUFFIX=1
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_DFLASH2_SUFFIX=0 run_start "$TMP/bench_override.out" "$TMP/bench_override.err" --preset rtx-pro-6000 --bench \
  && ! grep -q "TF_DFLASH2_SUFFIX=1" "$TMP/bench_override.out" \
  && grep -q -- "--no-thinking --prompt-cache-gib 0" "$TMP/bench_override.out"; then
  pass "2b caller TF_DFLASH2_SUFFIX=0 under --bench is respected (no TF_DFLASH2_SUFFIX=1)"
else
  fail "2b caller TF_DFLASH2_SUFFIX=0 under --bench"; cat "$TMP/bench_override.out" "$TMP/bench_override.err"
fi

# 3. Override -- --kv-cache bf16 does not duplicate --kv-cache fp8
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD="" run_start "$TMP/kv.out" "$TMP/kv.err" --preset rtx-pro-6000 -- --kv-cache bf16 \
  && grep -q -- "--kv-cache bf16" "$TMP/kv.out" \
  && ! grep -q -- "--kv-cache fp8" "$TMP/kv.out"; then
  pass "3 -- --kv-cache bf16 suppresses default --kv-cache fp8"
else
  fail "3 -- --kv-cache bf16 override"; cat "$TMP/kv.out" "$TMP/kv.err"
fi

# 4. Low-RAM mock (< 48 GiB) sets TF_FLASHNEXT_PLE_HOLD=mapped + prints [start] log note
if FITQ_HOST_MEM_KIB=$((32 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD "$START" --ignore-card-check --dry-run --preset rtx-pro-6000 >"$TMP/low.out" 2>"$TMP/low.err" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/low.out" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/low.err" \
  && grep -q "TF_FLASHNEXT_PLE_HOLD=anon" "$TMP/low.err"; then
  pass "4 low-RAM mock (32 GiB) sets TF_FLASHNEXT_PLE_HOLD=mapped and logs note"
else
  fail "4 low-RAM mock"; cat "$TMP/low.out" "$TMP/low.err"
fi

# 5. High-RAM mock (>= 48 GiB) does not set TF_FLASHNEXT_PLE_HOLD=mapped
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) env -u TF_FLASHNEXT_PLE_HOLD "$START" --ignore-card-check --dry-run --preset rtx-pro-6000 >"$TMP/high.out" 2>"$TMP/high.err" \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/high.out"; then
  pass "5 high-RAM mock (64 GiB) does not set TF_FLASHNEXT_PLE_HOLD=mapped"
else
  fail "5 high-RAM mock"; cat "$TMP/high.out" "$TMP/high.err"
fi

# 6. Caller override TF_FLASHNEXT_PLE_HOLD=anon is respected on low-RAM host
if FITQ_HOST_MEM_KIB=$((32 * 1024 * 1024)) TF_FLASHNEXT_PLE_HOLD=anon run_start "$TMP/anon.out" "$TMP/anon.err" --preset rtx-pro-6000 \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/anon.out" \
  && ! grep -q "TF_FLASHNEXT_PLE_HOLD=mapped" "$TMP/anon.err"; then
  pass "6 caller TF_FLASHNEXT_PLE_HOLD=anon respected on low-RAM host"
else
  fail "6 caller TF_FLASHNEXT_PLE_HOLD=anon override"; cat "$TMP/anon.out" "$TMP/anon.err"
fi

# 7. Caller TF_DFLASH2_SUFFIX=0 overrides serving default (does not emit TF_DFLASH2_SUFFIX=1)
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TF_DFLASH2_SUFFIX=0 run_start "$TMP/suffix0.out" "$TMP/suffix0.err" --preset rtx-pro-6000 \
  && ! grep -q "TF_DFLASH2_SUFFIX=1" "$TMP/suffix0.out"; then
  pass "7 caller TF_DFLASH2_SUFFIX=0 overrides serving default"
else
  fail "7 caller TF_DFLASH2_SUFFIX=0 override"; cat "$TMP/suffix0.out" "$TMP/suffix0.err"
fi

# 8. Caller TENSORFOLD_MEMORY_RESERVE_GIB override is respected (never clobbered by preset env)
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) TENSORFOLD_MEMORY_RESERVE_GIB=2.0 run_start "$TMP/reserve.out" "$TMP/reserve.err" --preset rtx-pro-6000 \
  && ! grep -q "TENSORFOLD_MEMORY_RESERVE_GIB=" "$TMP/reserve.out"; then
  pass "8 caller TENSORFOLD_MEMORY_RESERVE_GIB override respected"
else
  fail "8 caller TENSORFOLD_MEMORY_RESERVE_GIB override"; cat "$TMP/reserve.out" "$TMP/reserve.err"
fi

# 9. -- --context 65536 passes through cleanly on both auto and explicit-context presets
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/ctx_auto.out" "$TMP/ctx_auto.err" --preset rtx-pro-6000 -- --context 65536 \
  && grep -q -- "--context 65536" "$TMP/ctx_auto.out" \
  && FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/ctx_expl.out" "$TMP/ctx_expl.err" --preset dgx-spark-quality -- --context 65536 \
  && grep -q -- "--context 65536" "$TMP/ctx_expl.out" \
  && ! grep -q -- "--context 16384" "$TMP/ctx_expl.out"; then
  pass "9 -- --context 65536 passes through cleanly on auto and explicit presets"
else
  fail "9 -- --context 65536 passthrough"; cat "$TMP/ctx_auto.out" "$TMP/ctx_expl.out"
fi

# 10. Host-RAM preflight for Phase 1 cold-expert offload (< 24 GiB refused on rtx-16gb; 31 GiB accepted; rtx-16gb-no-offload accepted on 16 GiB)
if ! FITQ_HOST_MEM_KIB=$((16 * 1024 * 1024)) env -u FITQ_IGNORE_RAM_CHECK "$START" --ignore-card-check --dry-run --preset rtx-16gb >"$TMP/ram16.out" 2>"$TMP/ram16.err" \
  && grep -q "rtx-16gb-no-offload" "$TMP/ram16.err" \
  && grep -q "32 GB" "$TMP/ram16.err"; then
  pass "10a < 24 GiB host RAM refused on rtx-16gb with actionable rtx-16gb-no-offload hint"
else
  fail "10a < 24 GiB host RAM refusal on rtx-16gb"; cat "$TMP/ram16.out" "$TMP/ram16.err"
fi

if FITQ_HOST_MEM_KIB=$((31 * 1024 * 1024)) env -u FITQ_IGNORE_RAM_CHECK "$START" --ignore-card-check --dry-run --preset rtx-16gb >"$TMP/ram31.out" 2>"$TMP/ram31.err" \
  && grep -q "TF_FITQ_EXPERT_OFFLOAD=1" "$TMP/ram31.out"; then
  pass "10b 31 GiB host RAM accepted on rtx-16gb"
else
  fail "10b 31 GiB host RAM acceptance on rtx-16gb"; cat "$TMP/ram31.out" "$TMP/ram31.err"
fi

if FITQ_HOST_MEM_KIB=$((16 * 1024 * 1024)) env -u FITQ_IGNORE_RAM_CHECK "$START" --ignore-card-check --dry-run --preset rtx-16gb-no-offload >"$TMP/ram16_nooff.out" 2>"$TMP/ram16_nooff.err" \
  && grep -q -- "--no-drafts" "$TMP/ram16_nooff.out"; then
  pass "10c 16 GiB host RAM accepted on rtx-16gb-no-offload"
else
  fail "10c 16 GiB host RAM on rtx-16gb-no-offload"; cat "$TMP/ram16_nooff.out" "$TMP/ram16_nooff.err"
fi

# 11. serve_name preset (rtx-pro-6000-5bpw): --name qwen4-35b-a3b by default; explicit --name (both
# forms) and a folder already named serve_name suppress it; explicit --max-tokens overrides the default.
if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/serve_name.out" "$TMP/serve_name.err" --preset rtx-pro-6000-5bpw \
  && grep -q -- "--name qwen4-35b-a3b" "$TMP/serve_name.out" \
  && grep -q -- "--max-tokens 262144" "$TMP/serve_name.out"; then
  pass "11a rtx-pro-6000-5bpw passes preset serve_name and default --max-tokens 262144"
else
  fail "11a rtx-pro-6000-5bpw serve_name"; cat "$TMP/serve_name.out" "$TMP/serve_name.err"
fi

if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/serve_name_override.out" "$TMP/serve_name_override.err" --preset rtx-pro-6000-5bpw -- --name custom-name \
  && grep -q -- "--name custom-name" "$TMP/serve_name_override.out" \
  && ! grep -q -- "--name qwen4-35b-a3b" "$TMP/serve_name_override.out" \
  && FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/serve_name_eq.out" "$TMP/serve_name_eq.err" --preset rtx-pro-6000-5bpw -- --name=custom2 \
  && grep -q -- "--name=custom2" "$TMP/serve_name_eq.out" \
  && ! grep -q -- "--name qwen4-35b-a3b" "$TMP/serve_name_eq.out"; then
  pass "11b explicit --name (separate and = forms) overrides preset serve_name"
else
  fail "11b explicit --name overrides preset serve_name"; cat "$TMP/serve_name_override.out" "$TMP/serve_name_eq.out"
fi

if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/serve_name_leaf.out" "$TMP/serve_name_leaf.err" --preset rtx-pro-6000-5bpw --model "$TMP/qwen4-35b-a3b" \
  && ! grep -q -- "--name qwen4-35b-a3b" "$TMP/serve_name_leaf.out"; then
  pass "11c folder already named serve_name needs no --name"
else
  fail "11c folder named serve_name"; cat "$TMP/serve_name_leaf.out" "$TMP/serve_name_leaf.err"
fi

if FITQ_HOST_MEM_KIB=$((64 * 1024 * 1024)) run_start "$TMP/max_tokens_override.out" "$TMP/max_tokens_override.err" --preset rtx-pro-6000-5bpw -- --max-tokens 4096 \
  && grep -q -- "--max-tokens 4096" "$TMP/max_tokens_override.out" \
  && ! grep -q -- "--max-tokens 262144" "$TMP/max_tokens_override.out" \
  && [[ "$(grep -o -- '--max-tokens' "$TMP/max_tokens_override.out" | wc -l | tr -d ' ')" == "1" ]]; then
  pass "11d explicit --max-tokens overrides server default 262144 exactly once"
else
  fail "11d explicit --max-tokens override"; cat "$TMP/max_tokens_override.out" "$TMP/max_tokens_override.err"
fi

if [[ "$FAILS" -eq 0 ]]; then
  echo "All start.sh dry-run checks passed."
else
  echo "$FAILS start.sh dry-run check(s) failed."
  exit 1
fi
