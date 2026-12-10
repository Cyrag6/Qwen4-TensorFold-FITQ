![Qwen4-35B-A3B TensorFold FITQ](assets/preview-banner.png)

*Banner figures (greedy `T=0`, lossless): `544.2 tok/s` = RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`), `4.00 bpw` + FITQ-6 DFlash2 `code` c=1 (`34263ee0`, `544.16` code / `302.42` prose / `406.98` conv / `441.03` structured, `4K` prefill `22,769.9 tok/s` [`-1.93%` TTFT], `c=64` soak `1,092.2 tok/s`, `KL=0`); `1,101 tok/s` = RTX PRO 6000 (stock `600 W / 3,090 MHz`), `6.00 bpw` plain `code` c=16 (`376c1fd8`, `1,100.8` code / `1,111.5` prose, `0.025` KL vs BF16); `1,536 tok/s` = RTX PRO 6000 (stock `600 W / 3,090 MHz`), `4.00 bpw` + FITQ-6 DFlash2 `code` c=8 (`34263ee0`, `1,535.78` code / `1,107.51` prose / `1,256.43` conv / `1,484.77` structured, `0.037` KL vs BF16); `152.0 tok/s` = DGX Spark GB10 (`2,200 MHz` GPU clock limit disclosed, `stock: false`), `4.00 bpw` + FITQ-6 DFlash2 `code` c=1 (`b2e11b03e`, `152.01` code [`+8.32%` vs `79c3dcb57`] / `105.75` prose [`+9.08%`] / `101.95` conv [`+10.83%`] / `166.33` structured [`-0.57%`], `4K` `+9.74%` / `32K` `+12.50%` prefill, `KL=0`).*

# Qwen4-35B-A3B · FITQ on TensorFold

**Verified FITQ (trellis) quantizations of `Qwen/Qwen4-35B-A3B` for NVIDIA Blackwell, served by TensorFold with an optional FITQ-6 DFlash2 speculative drafter.**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Apache-2.0.

| | |
|---|---|
| **Recipes (this repo)** | [`aktor-lab/Qwen4-TensorFold-FITQ`](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ) |
| **Engine** | [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), branch `qwen4-fitq` @ [`b2e11b03e`](https://github.com/aktor-lab/TensorFold/commit/b2e11b03e8e367a04ccc52b1cc8335f7b0685092) (pin in [`ENGINE_PIN.json`](ENGINE_PIN.json)) |
| **Weights** | [`huggingface.co/aktor-lab`](https://huggingface.co/aktor-lab) |
| **Receipts** | [`RESULTS.md`](RESULTS.md) and [`receipts/`](receipts/): every number below links back to a server receipt. Earlier DGX Spark speed runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`); the `ce031fa2f` GB10 vision gate ran at `3,003 MHz` unthrottled. RTX 5090 runs used a `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`). The other RTX cards had no clock or power limit configured. |

Headline numbers:

- **Active pin `b2e11b03e` (fused HC prefill + `c=1` confidence-pruned DFlash2 tree verify + GB10 `sm_121` `c>=2` adaptive calibration, lossless `KL=0.0`):** `b2e11b03e` lands 4 commits atop previous pin `79c3dcb57` (`17/17` Zig tests, `0` new `ptxas` spills). On **DGX Spark GB10** (`sm_121`, `2,200 MHz` GPU clock limit disclosed, `stock: false`, `4.00 bpw` `4067a980` + `DFlash2-FITQ-6.00bpw` `47406efe` + `TF_DFLASH2_SUFFIX=1`), `640/640` exact `KL=0.0`, `c=1` reaches **`152.01 tok/s` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` prefill **`+9.74%`** (`4,566.2 tok/s`) / `32K` **`+12.50%`** (`5,802.5 tok/s`), `16K` NIAH & `c=8` soak PASS. On **stock RTX PRO 4500 32 GB** (`sm_120`, 82 SMs, `200 W / 3,090 MHz`), `640/640` exact `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=8` `code 1,049.19 tok/s` (`+11.82%`), `4K` `+2.39%` / `16K` `+2.31%` prefill, `16K` NIAH & `c=8` soak `32/32` PASS, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM), `--vision` HTTP 200 in `0.351 s` ([receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)).
- **16 GB Blackwell 128K/256K + DFlash2 (previous pin `79c3dcb57`, preserved in `b2e11b03e`, Phase 1 `sm_120` Cold-Expert Offload, requires `>= 32 GB` system RAM):** on a 16 GB RTX 5060 Ti (`31.16 GiB` host RAM, default `1.0 GiB` reserve), FITQ `3.00 bpw` (`df298e22`) + FITQ-6 DFlash2 (`47406efe`) + Phase 1 Cold-Expert Offload (`configs/profiles/qwen4exp-40x256.prof`, `TF_FLASHNEXT_PLE_HOLD=mapped`) delivers **`191.47 tok/s` code (`2.25×`) / `130.58 tok/s` prose (`1.51×`)** at `64K` (`rtx-16gb-64k`, `2,551 MiB` free), **`175.61 tok/s` code (`1.89×`) / `122.33 tok/s` prose (`1.27×`)** at `128K` (**new default `rtx-16gb`**, `3,409 MiB` free, `93.39%` hit rate), and **`168.10 tok/s` code (`2.06×`) / `122.25 tok/s` prose (`1.45×`)** at **`256K`** (`rtx-16gb-256k`, `4,969 MiB` free, `256K` NIAH PASS `252,888` prompt tok, `62.05 tok/s` plain), all with exact **`KL = 0.0`** ([16 GB receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)). Offload pins `~12.24 GiB` of non-pageable host RAM for all 256 experts (invariant to `--context` and `TF_FITQ_EXPERT_LINES`), so **>= 32 GB system RAM** is required; on 16 GB system-RAM hosts, use `--preset rtx-16gb-no-offload` (`16K` all-on-card, `--no-drafts`).
- **Dual-arch `fn_attn_fused8` prefill (previous pin `79c3dcb57`, preserved in `b2e11b03e`, `sm_120` + `sm_121`, lossless `KL=0.0`):** `79c3dcb57` landed 6 commits atop previous pin `cabb6ad1`: `fn_attn_fused8` prefill delivers **`+11.14%` 4K** (`10,768.9 -> 11,968.4 tok/s`) & **`+8.95%` 16K** (`10,882.2 -> 11,856.1 tok/s`) on stock RTX PRO 4500 32 GB (`200.0 W / 3,090 MHz`, `640/640` `KL=0.0`, `32/32` `c=8` soak, `16K` NIAH PASS, Offload+DFlash2 `320/320` `KL=0.0` `-6,959 MiB` VRAM, `--vision` HTTP 200 in `0.753 s`) and **`+4.39%` 4K** / **`+4.28%` 16K** on DGX Spark GB10 (`2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`, `640/640` `KL=0.0`, `16K` NIAH PASS, `16/16` `c=8` soak, `sm_121` offload refusal `48/48` PASS) with `0` new `ptxas` spills / `0 B` stack ([receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md)). *Opt-in Tier-2 B2 GDN state compression (`TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled TF_FLASHNEXT_GDN_STATE_FP32_MASK=32767`, strictly OFF by default; default remains exact `fp32`): `1.56×` smaller state (`61,440 -> 39,360 KiB`), B2 KL PASS 4/4 canonical & held-out (`prose 0.0191 / 0.0179`), RTX PRO 6000 `c=32 +6.17%` / `c=64 +9.09%`, GB10 `2,200 MHz` cap `c=32 +14.68%` / `c=64 +18.35%`.*
- **6.00 bpw (`ab93977e`, HF commit `231c96d0`) is near-lossless:** paired 48-doc (`32,005`-token) Corpus v1 forward KL **0.015959** vs BF16 (**`-6.28%`** vs prior 6.00 bpw `7f11e5a3`, Wilcoxon `p=0.00052`, `36/48` improved), **95.82 %** top-1, **99.92 %** top-5, only **1** high-confidence flip (vs `3`), `0` `t2`/`t2p5`/`t3`/`t3p5` experts, MTP `packed4` included, `--vision omit` (text-only), `48.41 GB` (`48,405,986,688` B); dual-arch live serve + DFlash2 (`47406efe`) exact greedy parity: **`sm_120` 96 GB `381.70 tok/s`**, **`sm_121` GB10 `135.67 tok/s`** ([receipt](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md)).
- **Tuned `TF_DFLASH2_SUFFIX=1` hybrid suffix drafter (`cabb6ad1`, previous pin, preserved in `b2e11b03e`):** host-only matcher tuning in `zig/src/families/flashnext/drafts.zig` (`WAYS=16`, `DEFAULT_MIN_MATCH=6`, `DEFAULT_MAX_MATCH=128`, 5-bucket `>=48` prior `q=0.985`, zero CUDA kernel edits, `9/9` unit tests PASS) atop `ce031fa2`. Verified on DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`, 4.00 bpw `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe`): **`0/2,024` greedy mismatches × `7` arms (`KL=0.0`)**, Tier-2 exact gate PASS, **`0%` OFF-path overhead** (`+0.51%` all), **`+20.43%`** `structured_json_repeat` (**`635.50 tok/s`**, `+5.24%` vs `ce031fa2` ON), **`+13.18%`** `structured`, **`+15.57%`** `code_edit_rename` (**`556.20 tok/s`**), and **`+1.18%`** `cold_conv` recovery vs `ce031fa2` ON ([receipt](receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md)).
- **FITQ `--vision` support (`ce031fa2`, preserved in active pin `b2e11b03e`, `sm_120` + `sm_121`):** native `--vision` on Qwen4-35B-A3B FITQ packs (single & multi-image HTTP 200, plain & DFlash2 speculative decoding byte-identical `1.72x`–`1.98x` faster, `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom; verified on RTX 5090 `450.00 W` cap / `3,105 MHz` and DGX Spark GB10 `3,003 MHz` unthrottled, [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)).
- **RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`, greedy `T=0`, lossless):** on `526fd92a` (`sm_120 >= 64 SMs` BF16 GDN prefill pipeline atop `34263ee0`, preserved in active pin `b2e11b03e`), 4.00 bpw with FITQ-6 DFlash2 reaches **26,230.1 tok/s** `4K` prefill (**`-12.50%` TTFT / `+14.29%` throughput**, `178.47 -> 156.16 ms`), **24,730.3 tok/s** `32K` prefill (**`-10.24%` TTFT / `+11.41%` throughput**, `1,476.24 -> 1,325.02 ms`), **`128K` retrieval in `5.27 s`** (**`-10.6%` wall**, `6/6` exact), **`c=64` soak `1,115.3 tok/s`** (`512/512`, `0` errors), and `df2_c1` **`prose 307.2 (+3.63% above)` / `code 523.0 (+2.33%)` / `conv 430.7 (+7.79%)` / `structured 449.0 (+6.73% above)`** (`df2_c4` neutral `-0.63%`, `df2_c8` `+1.81%`, `0` below, `640/640` `KL=0.0`); on `34263ee0` (`policy=rowcost, skip_ingest=true, plain_streams=9` automatic default), the matched-suite decode baseline reached **544.2 tok/s** `code` / **302.4** `prose` / **407.0** `conv` / **441.0** `structured` at `c=1`, **1,051.1** `code` at `c=4`, and **1,535.8 tok/s** `code` at `c=8`; on previous pin `376c1fd8`, prior 6.00 bpw (`7f11e5a3`) reaches **298.8 tok/s** single-stream on code with FITQ-6 DFlash2, **1,111.5 tok/s** (prose) / **1,100.8 tok/s** (code) at `c=16` plain, and **1,086.1 tok/s** at `c=8` plain (code).
- **DGX Spark (GB10, `sm_121a`, 48 SMs, `2,200 MHz` GPU clock limit disclosed, `stock: false`, greedy `T=0`, lossless):** on active pin `b2e11b03e` (`4.00 bpw` `4067a980` + pinned `DFlash2-FITQ-6.00bpw` `47406efe` + `TF_DFLASH2_SUFFIX=1`), DF2 `c=1` reaches **105.8** `prose` (`+9.08%` vs `79c3dcb57`) / **152.0** `code` (`+8.32%`) / **102.0** `conv` (`+10.83%`) / **166.3** `structured` (`-0.57%`) tok/s, DF2 `c=4` reaches **202.1** / **236.8** / **204.3** / **313.4** tok/s (`+2.71%` mean, 4/4 ABOVE), DF2 `c=8` reaches **302.0** / **332.4** / **295.6** / **454.0** tok/s (`+1.77%` mean), and prefill reaches **4,566.2 tok/s** `4K` (`+9.74%`) / **5,802.5 tok/s** `32K` (`+12.50%`) with `640/640` exact `KL=0.0`, `16K` NIAH PASS, and `16/16` `c=8` soak clean ([receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md); historical `34263ee0` baseline was `121.2` `code` / `95.5` `prose` at `c=1`).
- **RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`) & RTX 5090 (`sm_120`, 170 SMs, `450 W` power limit disclosed, not stock `600 W`):** on `34263ee0`, strict `sms > 112` `sm_120` gating keeps 82-SM RTX PRO 4500 on `policy=legacy, skip_ingest=false, plain_streams=5` (`640/640` `KL=0`, `0/0` `c=8` graph captures, `c=1 8K` `prose +8.82% / code +10.57% / conv +6.09%`, `c=8 4K` `prose +8.10% / code +7.18%`; pre-verified on the `526fd92a` BF16 GDN prefill kernel at `-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`), while 170-SM RTX 5090 enables `policy=rowcost, skip_ingest=true, plain_streams=9` (`640/640` `KL=0`, `0/24` regressions, `c=8 4K` `code +14.17% / conv +5.13% / prose +0.87% / structured +13.64%`).

## Quick Install

**Option 1 — Install with a coding agent (copy-paste into Claude Code, Codex, Antigravity, or Cursor):**

```text
Clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ and run ./scripts/install.sh (auto-detects the Blackwell GPU, builds pinned TensorFold b2e11b03e + libtfgrammar.so, and downloads + SHA-256 verifies the weight pack and FITQ-6 DFlash2 drafter).
Start the OpenAI-compatible server with ./tools/start.sh, then verify the running server with ./tools/verify.sh.
```

**Option 2 — 3-command script or manual step-by-step:**

```sh
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh
./tools/start.sh          # optional: ./tools/verify.sh from a second shell
```

Prefer doing each step yourself? See [Manual step-by-step build & launch](#quick-start) or the [full installer & flag reference](#install-and-start).

**Option 3 — Native Windows 11 (PowerShell, CUDA 13.x + MSVC):**

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1   # checks the machine (vswhere/MSVC, CUDA 13 nvcc, Zig 0.17.0), applies patches\windows\*.patch to the pinned engine, builds tensorfold-native.exe + tfgrammar.dll, downloads + SHA-256 verifies pack & drafter
.\tools\start.ps1          # optional: .\tools\verify.ps1 from a second shell
```

Same presets, pins and exit codes as the bash scripts; see [`WINDOWS.md`](WINDOWS.md) for the port notes and the Windows-vs-Linux performance differences (WDDM submission latency, soft VRAM accounting, Defender/long-path caveats) that a straight port would have missed.

**Default serving baseline (out of the box):**

- **Auto-headroom context sizing (up to `262,144` / 256K) & 16 GB Cold-Expert Offload:** `rtx-pro-6000` (`× 16` = **`4.19M`** KV), `rtx-pro-6000-quality` (`6.00 bpw × 14` = **`3.67M`** KV), `dgx-spark` (`× 16` = **`4.19M`** KV), `rtx-32gb` (`× 1`, `6.14 GiB` headroom on desktop 32 GB; headless 32 GB can pass `-- --parallel 2`), and `rtx-32gb-quality` (`5.00 bpw × 1`, auto-adapting from ~208K on desktop to 256K headless) omit `--context` so TensorFold's `cuda_auto_window.zig` auto-sizes up to `262,144` against remaining VRAM after `TENSORFOLD_MEMORY_RESERVE_GIB` (default `max(1 GiB, total/32)` discrete / `max(4 GiB, total/10)` unified GB10). On 16 GB Blackwell (`sm_120`), the new default **`rtx-16gb`** runs `3.00 bpw` + FITQ-6 DFlash2 at **`131,072 × 1` (128K)** with Phase 1 Cold-Expert Offload (`rtx-16gb-64k` for max-speed 64K, `rtx-16gb-256k` for full 256K; **requires >= 32 GB system RAM** + `TF_FLASHNEXT_PLE_HOLD=mapped`). On 16 GB system-RAM hosts, use **`--preset rtx-16gb-no-offload`** (`16,384 × 1`, `--no-drafts`, all-on-card).
- **8-bit FP8 KV cache (`--kv-cache fp8`) & Prefix caching ON:** `--kv-cache fp8` (`kv8`) allocates dynamic `per_request` whole-window buffers (`3.65 GiB/stream` at `256K` with DFlash2; `0.28 GiB/stream` at `16K --no-drafts`) with **Prefix caching ON** — automatically spilling to host RAM at default high concurrency (`p=14/16`) or tight 32/16 GB cards (`1.2–8.0 GiB` host), while `--parallel 4` / `8` keeps `16.0–26.5 GiB` (PRO 6000) or `16.0–22.6 GiB` (DGX Spark) device-resident for fastest multi-turn TTFT (thinking is also ON — pass `--bench` to `./tools/start.sh` to append `--no-thinking --prompt-cache-gib 0` for cold benchmark runs while keeping `TF_DFLASH2_SUFFIX=1` ON; set `TF_DFLASH2_SUFFIX=0` to opt out for isolated ablations)
- **Current engine ceiling (`262,144` / 256K):** `262,144` is the current compile-time context ceiling (`error.ContextOverWindow` above `262,144`). Verified `256K -> 1M` roadmap audit ([receipt](receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)): raise `cuda_prompt_wt.zig` `window`, budget `reserveScores` `64 -> 256 MiB` (`+192 MiB`), zero static RoPE table needed (`rope_theta = 10M` computed on the fly), audit QSA top-k block indices for `> u16` (`262,144` blocks at 1M), and cap target DFlash2 draft KV (`512 MiB` -> `2.0 GiB/stream` at 1M) to the drafter's `2,048` sliding window
- **FITQ-6 DFlash2 + Hybrid Suffix Drafter (`TF_DFLASH2_SUFFIX=1`) ON** by default in `tools/start.sh` (both serving and `--bench`) on 96 GB, DGX Spark, and 32 GB (`+5.8%` general E2E, higher on copy-paste/code editing, exact `KL=0.0`, `0%` overhead when OFF; pass `TF_DFLASH2_SUFFIX=0 ./tools/start.sh` to opt out for isolated ablations; the raw engine binary keeps `TF_DFLASH2_SUFFIX=0` opt-in). Automatic `sms > 112` `rowcost` / `plain_streams=9` on RTX PRO 6000 & RTX 5090, `plain_streams=9` preset on DGX Spark, and `policy=legacy` / `plain_streams=5` on 82-SM RTX PRO 4500 (`--no-drafts` on 16 GB)

## Models

| Hugging Face repo | bpw | File size | `model.fitq` SHA-256 | Recommended for |
|---|---:|---:|---|---|
| [`aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw) | 6.00 | 48.41 GB | `ab93977e99ff6c23d72870518f6e7d9d669607d13331fc0020acbfe5474a867d` | Max quality (text-only `--vision omit`, MTP `packed4`): 96 GB cards, DGX Spark; 32 GB cards at the short windows below |
| [`aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw) | 5.00 | 44.17 GB | `547bafe7a4d1104b020cd1391afa3641352a9fcb81c9441ff85cd4de6db8095f` | 32 GB cards |
| [`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) | 4.00 | 40.01 GB | `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a` | Speed: RTX PRO 6000, DGX Spark, 24 GB cards |
| [`aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw) | 3.50 | 37.93 GB | `b82032efdfbb195ee48647ccc03bdf4b3c00f684dea5819f9f9fe09b99805aba` | 24 GB cards; fastest plain decode on DGX Spark |
| [`aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw) | 3.00 | 35.82 GB | `df298e22776cac6b178872786564c80300b58b57398c94fdc6f43a6e0cf7fe62` | 16 GB cards (RTX 5060 Ti / 5070 Ti), text-only default (`--parallel 1 --no-drafts`) |
| [`aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw) | 6.00 | 455.7 MB | `drafter.fitq` `47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2` | Speculative drafter for 6.00–3.50 bpw (off on 16 GB / 3.00 bpw) |

The pinned engine loads a pack straight from a plain Hugging Face download, without the optional `fitq_stats.json` ([receipt](receipts/fitq-optional-stats-gb10-n2-20261205/README.md)).

All five FITQ tiers (`6.00`, `5.00`, `4.00`, `3.50`, and `3.00 bpw`) and the FITQ-6 drafter are released.

All five targets are `r4096` packs: every Hadamard input block is at most 4,096 wide, so TensorFold's admission check accepts them unchanged. "File size" counts the `.fitq` file bytes (10⁹ B). The large on-disk size relative to the bpw comes from the int8 vision tower, the int8 embedding and the host-side PLE n-gram tables. Only the text trunk is GPU-resident (see the card-resident column below).

The drafter is our own FITQ t6 quantization of the `RadixArk/Qwen4-35B-A3B-Dflash2` BF16 drafter (its publisher states no licence) (47 t6 linears + 34 exact tensors, no calibration data). See [receipt](receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md).

## Accuracy vs BF16

`fitq eval` against the local BF16 checkpoint, identical token IDs on both sides. **Corpus: v1**, the FITQ built-in 6-domain held-out set (chat, code, math, multilingual, structured, tools), 32 rows × 2,048 = **65,504 predictions**, A8 activation route, bf16 layer execution. The refreshed **6.00 bpw** (`ab93977e`) and **5.00 bpw** (`547bafe7`) rows marked `*` were scored on paired 48-document (`32,005`-token) Corpus v1 `fitq eval-compare` panels against their prior packs (`7f11e5a3` and `33846eb9`; see note below).

| Tier | Size | Forward KL (nats/tok) | Top-1 | Top-5 | HC flips (p ≥ 0.9) | PPL FITQ vs BF16 | Card-resident | MTP head | Receipt |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **6.00 bpw** r4096 + MTP | 48.41 GB | **0.01596\*** | **95.82 %** | **99.92 %** | **1** (0.006 %) | 3.544 vs 3.550 | 25.29 GiB | packed4 (`--vision omit`) | [receipt](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md) |
| **5.00 bpw** r4096 + MTP | 44.17 GB | 0.01922\* | 95.40 % | 99.91 % | 4 (0.024 %) | 3.548 vs 3.549 | 21.35 GiB | packed4 | [receipt](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md) |
| **4.00 bpw** r4096 | 40.01 GB | 0.03695 | 93.97 % | 99.71 % | 25 (0.075 %) | 3.807 vs 3.813 | 17.05 GiB | included | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |
| **3.50 bpw** r4096 + MTP | 37.93 GB | 0.05186 | 92.76 % | 99.58 % | 44 (0.133 %) | 3.799 vs 3.809 | 15.12 GiB | kept | [receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |
| **3.00 bpw** r4096 (16 GB text-only) | 35.82 GB | 0.09213 | 90.04 % | 99.19 % | 86 (0.259 %) | 3.801 vs 3.810 | 13.15 GiB | off on 16 GB | [receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md) |

*\*Paired 48-doc (32,005-token) Corpus v1 `fitq eval-compare` panels (separate from the earlier single-pack 4.00 / 3.50 / 3.00 rows): `ab93977e` beat prior `6.00 bpw` `7f11e5a3` (legacy Corpus v1 KL `0.02479`, [receipt 1](receipts/qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.md), [receipt 2](receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md)) by `-6.28%` (`0.017029 -> 0.015959`, Wilcoxon `p=0.00052`, `36/48` improved, `3 -> 1` HC flips, `0` `t2`/`t2p5`/`t3`/`t3p5` experts, MTP `packed4` included, `--vision omit` text-only); `547bafe7` beat prior `5.00 bpw` `33846eb9` by `-14.99%` (`0.02260 -> 0.01922`, `10 -> 4` HC flips).*

- On corpus v1, prior 5.00 bpw (`33846eb9`, KL `0.03065`) cut mean KL by about 17 % against 4.00 bpw and 6.00 bpw cut it by 33 % with a third of the high-confidence flips; the refreshed 5.00 bpw (`547bafe7`) cuts paired forward KL a further **-14.99 %** (`0.02260 -> 0.01922`) and HC flips by **-60 %** (`10 -> 4`) vs `33846eb9`.
- **Multilingual is the weakest domain at every tier.** On corpus v1, KL is 0.069 at 6.00, 0.105 at 4.00, **0.143 at 3.50 bpw (top-1 83.6 %)**, and **0.249 at 3.00 bpw (top-1 78.0 %)**; on the paired 48-doc panel for 5.00 bpw, `547bafe7` lowers multilingual KL from `0.05412` (`33846eb9`) to **`0.04755`** (`-12.15%`).
- Perplexity stays within ±0.3 % of BF16 for all tiers. BF16 reference PPL differs slightly between hosts (3.804–3.813 on corpus v1) because of a PyTorch fallback kernel on some hosts; compare KL and top-k, which are scored within each run.
- `weights_sha256` (FITQ payload digest): 6.00 `93aa23ca…`, 5.00 `cd7c85d6…`, 4.00 `670a2ce5…`, 3.50 `a944210c…`, 3.00 `ad07130b…`.
- **3.00 bpw (16 GB budget tier) disclosures:** `fitq eval` measures language transformer weights and excludes host-backed `20.8 GB` `int8row` PLE table quantization error and `int8` vision encoder error; `3.00 bpw` is a low-bit 16 GB budget tier below `3.50`/`4.00 bpw`. The 16 GB preset serves text-only by default for VRAM headroom; FITQ `--vision` is supported on pinned TensorFold `b2e11b03e` ([receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)).
- The built-in MTP heads (4.00, 5.00, 3.50) serve exactly but are slower than plain decode on this engine (internal runs), so use the DFlash2 drafter instead.

## Speed

All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. Greedy, FP8 KV, prompt cache off, calibrated 8K prompts, 400 output tokens unless noted. Cells are **code / prose / structured**. "DFlash2" in the first two tables uses the RadixArk BF16 drafter; the FITQ-6 drafter table follows.

### RTX PRO 6000 Blackwell Workstation 96 GB (`sm_120`, 188 SMs), 4.00 bpw, TensorFold `526fd92a` (preserved in active pin `b2e11b03e`; [receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md))

Stock `600 W / 3,090 MHz` clocks (`stock: true`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Cold nonce-seeded ABBA vs `34263ee0` (`24/24` / `640/640` exact greedy parity `KL=0.0`, `16` touched kernels `0` spills / `0 B` stack). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 233.2 / 233.2 / 233.2 / 233.2 (`-0.03% / -0.04% / -0.03% / +0.13%`) | 742.8 / 726.9 / 748.6 / 759.9 (`+1.09% / -2.64% / +0.09% / +1.25%`) | 1,262.5 / 1,259.5 / 1,277.2 / 1,278.0 (`-0.50% / +1.82% / +0.64% / -1.96%`) |
| FITQ-6 DFlash2 | **307.2** (`+3.63%`, `above`) / **523.0** (`+2.33%`) / **430.7** (`+7.79%`) / **449.0** (`+6.73%`, `above`) | 711.9 (`-0.04%`) / 986.1 (`-1.97%`) / 818.6 (`+0.50%`) / 955.1 (`+2.25%`) (neutral `-0.63%`, `0` below) | 1,134.2 (`-1.19%`) / **1,506.3** (`+3.27%`) / **1,264.1** (`+2.90%`, `above`) / 1,480.2 (`-1.75%`) (`+1.81%`, `0` below) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `178.47 -> 156.16 ms` (**`-12.50%` TTFT / `+14.29%` throughput**, `22,950.1 -> 26,230.1 tok/s`), `32K` `1,476.24 -> 1,325.02 ms` (**`-10.24%` TTFT / `+11.41%` throughput**, `22,197.0 -> 24,730.3 tok/s`), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`32K` `1.50 -> 1.36 s` [`-9.3%`], `128K` `5.89 -> 5.27 s` [**`-10.6%` wall**]); `c=64` soak **`512/512`** (`1,115.28 tok/s` mean, `0` errors, `0` graph failures).

### RTX PRO 6000 Blackwell Workstation 96 GB (`sm_120`, 188 SMs), 4.00 bpw, previous pin TensorFold `34263ee0` ([receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md))

Stock `600 W / 3,090 MHz` clocks (`stock: true`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`), automatic in-engine `policy=rowcost, skip_ingest=true, plain_streams=9`. Stream decode tok/s (mean of `B1`/`B2` arms in cold nonce-seeded ABBA vs `0eb16f75`, `640/640` + `512/512` exact greedy parity `KL=0.0`). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 233.1 / 233.0 / 233.1 / 233.1 (`+0.15% / +0.05% / +0.08% / +0.20%`) | 741.9 / 743.4 / 744.5 / 745.4 (`-0.12% / -0.04% / -0.84% / -0.22%`) | 1,248.6 / 1,259.7 / 1,279.0 / 1,264.2 (`-1.35% / +0.01% / -0.03% / +0.07%`) |
| FITQ-6 DFlash2 | **302.4** (`+6.01%`) / **544.2** (`+9.16%`) / **407.0** (`+8.46%`) / **441.0** (`+5.12%`) | **723.0** (`+3.98%`) / **1,051.1** (`+12.37%`) / **814.5** (`+1.04%`) / **960.2** (`+6.55%`) | **1,107.5** (`+0.51%`) / **1,535.8** (`+5.46%`) / **1,256.4** (`+1.37%`) / **1,484.8** (`+5.15%`) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `183.44 -> 179.89 ms` (**`-1.93%`**, `22,769.9 tok/s`, **`+1.97%`**), `32K` `1,506.77 -> 1,484.80 ms` (**`-1.46%`**, `22,068.9 tok/s`, **`+1.48%`**), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`32K` `1.50 s`, `128K` `5.89 s`); `c=64` soak **`512/512`** (`1,092.18 tok/s` mean, `0` errors, `0` graph failures).

### DGX Spark GB10 (`sm_121a`, 48 SMs), 4.00 bpw, TensorFold `34263ee0` ([receipt](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md))

`2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, `stock: false` — not stock clocks), greedy (`T=0`), pinned `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`). Cold nonce-seeded ABBA vs `0eb16f75` (`640/640` + `512/512` exact parity `KL=0.0`). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | **58.4** (`+3.50%`) / **59.8** (`+4.67%`) / **58.6** (`+4.54%`) / **63.0** (`+4.68%`) | 174.1 (`-1.26%`) / 167.9 (`+0.69%`) / 170.0 (`-0.30%`) / 180.8 (`+0.45%`) |
| FITQ-6 DFlash2 | **95.5** (`+3.48%`) / **121.2** (`+9.10%`) / **110.4** (`+9.12%`) / **136.7** (`+8.15%`) | **347.5** (`+4.24%`) / **426.9** (`+2.11%`) / 319.7 (`-1.89%` stream, `+0.91%` E2E; final-HEAD confirm `+6.13%` 4/4 above) / **468.1** (`+6.88%`) |

- **4K Prefill TTFT:** `864.16 -> 800.96 ms` (**`-7.31%` TTFT / `+7.89%` throughput**, `exact = true`: `prose -7.89%`, `code -7.03%`, `conv -7.23%`, `structured -8.89%`).
- **Retrieval & Soak:** `4/4` DF2 + `4/4` plain retrieval exact; `48/48` `c=8` soak clean (`0` errors).

### RTX PRO 4500 (`sm_120`, 82 SMs) & RTX 5090 (`sm_120`, 170 SMs), 4.00 bpw, TensorFold `34263ee0`

- **RTX PRO 4500 (`sm_120`, 82 SMs, stock `200 W / 3,090 MHz`, `policy=legacy, skip_ingest=false, plain_streams=5`, [receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)):** `640/640` exact parity (`KL=0`), `0/0` `c=8` graph captures; vs `0eb16f75`: `c=1 8K` (`prose +8.82% / code +10.57% / conv +6.09%`), `c=1 4K` (`prose +9.03% / code +22.30% / conv -6.98%` inside `10.37%` A-drift), `c=4 8K` (`prose -0.61% / code +2.97% / conv +5.02%`), `c=8 4K` (`prose +8.10% / code +7.18% / conv -3.07%` inside `11.37%` A-drift).
- **RTX 5090 (`sm_120`, 170 SMs, `450 W` power cap disclosed, `nvidia-smi -pl 450`, not stock `600 W`, `policy=rowcost, skip_ingest=true, plain_streams=9`, [receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)):** `640/640` exact parity (`KL=0`), `0/24` regressions; vs `0eb16f75`: `c=8 4K` (`prose 606.6 [+0.87%] / code 686.4 [+14.17%] / conv 630.5 [+5.13%] / structured 670.9 [+13.64%]`), `c=8 8K` (`prose 346.2 [-1.06%] / code 374.6 [+6.48%] / conv 362.4 [+2.99%] / structured 367.5 [+5.17%]`), `c=1 8K` (`prose 301.6 [+3.13%] / code 385.9 [+0.41%] / conv 345.6 [+0.84%] / structured 407.9 [+1.11%]`).

### RTX PRO 6000 Blackwell Workstation 96 GB (`sm_120`), 4.00 bpw, previous pin TensorFold `0eb16f75` ([receipt](receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md))

Stock `600 W / 3,090 MHz` clocks (`stock: true`), greedy (`T=0`), `--context 8192 --parallel 8 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`) and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms in cold nonce-seeded ABBA vs `376c1fd8`, `24/24` / `640/640` exact greedy parity `KL=0.0`, `23/24` cells strictly `above`, `1/24` `overlap`, `0/24` `below`). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=4 | c=8 |
|---|---|---|---|
| Plain | 232.9 / 232.8 / 232.7 / 232.8 (`232.8` primary mean, `+22.48%`) | 744.2 / 748.7 / 749.7 / 748.8 (`747.5` primary mean, `+21.14%`) | 1,136.5 / 1,259.2 / 1,278.4 / 1,262.3 (`1,224.7` primary mean, `+11.32%`) |
| FITQ-6 DFlash2 | 291.6 / **457.5** / 377.1 / 408.5 (`375.4` primary mean, `+45.15%`) | 665.4 / **1,016.7** / 800.4 / 938.8 (`827.5` primary mean, `+24.43%`) | 1,062.9 / **1,445.9** / 1,239.5 / 1,448.9 (`1,249.5` primary mean, `+23.98%`) |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `205.25 -> 184.57 ms` (**`-10.08%`**, `22,192.0 tok/s`, **`+11.21%`**), `32K` `1,657.74 -> 1,509.49 ms` (**`-8.94%`**, `21,708.0 tok/s`, **`+9.82%`**), exact IDs PASS.
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `5.96–5.99 s`); `c=64` soak **`512/512`** (`1,114.25 tok/s` mean, `0` errors, `0` graph failures).

### DGX Spark GB10 (`sm_121a`), 4.00 bpw, previous pin TensorFold `0eb16f75` ([receipt](receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md))

`2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, max SM `3,003 MHz`, `stock: false` — not stock clocks), greedy (`T=0`), pinned `4.00 bpw` (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`). Cold nonce-seeded ABBA vs `ff17165d` (`20/20` cells bit-exact, `0/20` below; Stage 1 exact parity `24/24` / `640/640` `KL=0.0`). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | 57.0 / 59.7 / 58.9 / 61.1 (`58.5` primary mean, `+5.82%`) | 171.8 / 180.1 / 169.2 / 177.8 (`173.7` primary mean, `+0.66%`) |
| FITQ-6 DFlash2 | 93.1 / **131.6** / 101.0 / 136.1 (`108.6` primary mean, `+4.35%`) | 335.4 / **357.6** / 331.7 / 454.5 (`341.5` primary mean, `+1.47%`) |

- **4K Prefill TTFT:** `969.08 -> 855.22 ms` (**`-11.75%` TTFT / `+13.31%` throughput**, `4/4` bit-exact).
- **Retrieval & Soak:** `4/4` factual retrieval exact (`df2 == plain`); `48/48` `c=8` soak clean (`0` errors).
- **Runtime preset (`TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9`):** Keeping DFlash2 active through `c=8` at `4K` context on `0eb16f752` (`4.00 bpw` + `DFlash2-FITQ-6.00bpw`, `2,200 MHz` GPU clock limit disclosed) delivers **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `512/512` exact parity (`KL=0`), and `0` `c=1`/`c=4`/`c=16` regressions ([receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)).

### DGX Spark GB10 (`sm_121a`), 5.00 bpw (`33846eb9…`), previous pin TensorFold `ff17165d` ([receipt](receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md))

`2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks), greedy (`T=0`), `5.00 bpw` (`33846eb9…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`). Cold nonce-seeded ABBA vs `376c1fd8` (`16/16` cells bit-exact, `0/16` below; Stage 1 exact parity `24/24` / `640/640` `KL=0.0` on `4.00 bpw` `4067a980…`). Cells are **prose / code / conv / structured**. Warm-`A2` deltas are listed alongside raw ABBA because `A1` on `df2` was the first NVMe read of the `44.17 GB` pack into OS page cache.

| Mode | c=1 | c=8 |
|---|---|---|
| Plain (default MTP) | 52.1 / 48.9 / 49.9 / 57.4 (`50.3` primary mean, `+3.57%`) | 142.3 / 131.1 / 132.1 / 129.8 (`135.1` primary mean, `+2.51%`) |
| FITQ-6 DFlash2 | 70.0 / **96.4** / 66.1 / 157.4 (warm-A2 `+20.46%` / raw `+70.79%`) | 243.7 / **284.2** / 256.9 / 414.1 (`261.6` primary mean, warm-A2 `+9.61%`) |

- **Retrieval & Soak:** `4/4` factual retrieval exact (`df2 == plain`); `48/48` `c=8` soak clean (`0` errors).

### RTX PRO 6000 Blackwell Workstation 96 GB (`sm_120`), 4.00 bpw & 6.00 bpw, previous pin TensorFold `376c1fd8` ([receipt](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md))

Stock `600 W / 3,090 MHz` clocks (`stock: true`), greedy (`T=0`), `--context 8192 --parallel 64 --no-thinking --prompt-cache-gib 0`, 1,024-token prompts, pinned `4.00 bpw` (`4067a980…`), `6.00 bpw` (`7f11e5a3…`), and FITQ-6 DFlash2 drafter (`47406efe…`). Stream decode tok/s (mean of `B1`/`B2` arms in interleaved ABBA vs `b17dea4a`, `0/1,940` token-ID mismatches across `139,008` tokens, `KL=0.0`). Cells are **prose / code / conv / structured**.

**4.00 bpw (`4067a980…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 188.6 / 189.6 / 189.7 / 189.8 | 1,106.9 / 1,136.1 / 1,081.6 / 1,150.1 | 1,220.5 / **1,312.6** / 1,120.2 / 1,169.2 | 1,049.1 / 1,029.6 / 1,035.0 / 1,051.9 | 976.9 / 1,015.4 / **1,023.5** / 954.6 |
| FITQ-6 DFlash2 | 185.8 / **306.2** / 216.0 / 284.2 | 862.4 / 1,011.0 / 998.0 / 1,066.8 | 749.3 / 868.1 / 877.3 / 1,056.2 | 700.0 / 728.4 / 701.3 / 828.3 | 730.0 / 765.0 / 695.3 / 751.0 |

- **Prefill TTFT (`c=1 plain`, `4.00` bpw):** `4K` `333.0 -> 205.4 ms` (**`-38.3%`**, `19,939 tok/s`), `32K` `2,716.5 -> 1,664.7 ms` (**`-38.7%`**, `19,684 tok/s`).
- **Retrieval & Soak (`4.00` bpw):** `32K`/`128K` retrieval **`6/6` exact** (`128K` in `6.5 s`, down from `10.5 s`); `c=64` soak **`512/512`** (`1,005.9 tok/s` mean, `0` errors, `0` graph failures).

**6.00 bpw (`7f11e5a3…`):**

| Mode | c=1 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|
| Plain | 178.0 / 179.3 / 179.4 / 179.5 | 1,016.4 / **1,086.1** / 1,039.0 / 1,047.6 | **1,111.5** / **1,100.8** / 897.4 / 1,051.6 | 889.9 / 880.3 / 902.4 / 967.1 | 974.5 / 926.1 / 959.7 / 960.0 |
| FITQ-6 DFlash2 | 185.0 / **298.8** / 220.0 / 252.8 | 807.0 / 943.4 / 894.9 / 949.0 | 782.9 / 954.1 / 824.7 / 938.1 | 726.4 / 790.0 / 748.1 / 791.8 | 708.9 / 773.5 / 688.1 / 789.4 |

### DGX Spark GB10 (`sm_121a`), 4.00 bpw `out-r4096`, TensorFold `376c1fd8` ([receipt](receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md))

`2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`, not stock clocks), greedy (`T=0`), `--parallel 64 --no-thinking --prompt-cache-gib 0` (`--context 4096` plain / `--context 2048` dflash2), ~1,024-token prompts. Measured with the `39.61 GB` `4.00 bpw` `out-r4096` pack (`60d1a7fe…`) and pinned `DFlash2-FITQ-6.00bpw` drafter (`47406efe…`), identical on baseline `b17dea4a` and candidate `376c1fd8` (`0/34,464` exact parity, `KL=0.0`). Cells are **prose / code / conv / structured**.

| Mode | c=1 | c=8 | c=32 | c=64 |
|---|---|---|---|---|
| Plain | 54.8 / 54.8 / 54.8 / 54.8 | 250.5 / 295.8 / **323.5** / 301.9 (`+69..117%`) | 245.5 / **250.8** / 238.1 / 246.6 (`+65..70%`) | 179.5 / **179.8** / 160.9 / 176.5 (`+71..76%`) |
| FITQ-6 DFlash2 | 67.5 / **83.6** / 68.2 / 80.1 | 246.7 / 247.9 / **309.9** / 300.5 (`+69..104%`) | 201.3 / 211.7 / 218.8 / **225.5** (`+49..65%`) | 156.9 / 155.8 / 151.5 / **161.5** (`+71..119%`) |

- **Prefill TTFT (`c=1 plain`):** `~4K` `1,042.7 -> 703.2 ms` (**`-32.6%`**, `4,448 tok/s`), `~32K` `8,376.8 -> 5,636.2 ms` (**`-32.7%`**, `4,411 tok/s`).
- **Soak:** `c=32` plain soak **`128/128`** at `247.3 tok/s` mean (`0` errors, `0` graph failures).

### RTX PRO 6000 Blackwell Workstation 96 GB (`sm_120`), 4.00 bpw (historical `e8d655b38`, BF16 drafter, [receipt](receipts/qwen4-35b-a3b-fitq-4p0-rtxpro6000-sm120.md))

| Mode | c=1 decode tok/s | c=4 aggregate | c=8 aggregate | 128K c=1 decode | Peak VRAM (8K×8 / 128K×1) |
|---|---|---|---|---|---|
| Plain | 149.6 / 148.7 / 148.5 | 296.8 / 295.9 / 296.4 | **361.8 / 362.7 / 363.3** | 144.7 / 144.8 / 144.6 | 22.2 GB / 25.8 GB |
| DFlash2 | **242.4 / 191.6 / 205.0** | 310.4 / 302.3 / 295.4 | 355.9 / 338.0 / 335.1 | **232.8 / 195.5 / 229.0** | 26.0 GB / 27.2 GB |

128K prefill runs at 11,722 tok/s (11.2 s TTFT). DFlash2 output matches plain greedy token-for-token (7/7 integer-ID parity).

### RTX 5060 Ti 16 GB (`sm_120`, stock clocks), 3.00 bpw (text-only), TensorFold `376c1fd8` ([receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md))

Verified 16 GB text serve (`13.15 GiB` card-resident trunk + `20.8 GB` host-backed `int8row` PLE, `--parallel 1 --no-thinking --prompt-cache-gib 0 --no-drafts`, default `1.0 GiB` reserve):

- **8K context (`TF_FLASHNEXT_CHUNK=256`):** `14,578 / 16,311 MiB` VRAM (`1,273 MiB` free), `19.8 s` warm start. Short greedy (`44` in / `107` out): TTFT `0.0561 s`, **`92.51 tok/s`** client (`92.6` server). 6.5K greedy (`6,508` in / `80` out): TTFT `1.7733 s`, **`90.56 tok/s`** client (`90.6` server).
- **16K all-on-card ceiling (`rtx-16gb-no-offload`, `TF_FLASHNEXT_CHUNK=128`):** PASS (`14,484 / 16,311 MiB` VRAM, `21.53 s` startup). Without offload, `32K` and `parallel=4/8` do not fit under the default `1.0 GiB` reserve; with Phase 1 Cold-Expert Offload on `79c3dcb57` (preserved in active pin `b2e11b03e`, `>= 32 GB` system RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`), `64K` (`191.5 tok/s` code), `128K` (`175.6 tok/s` code, default `rtx-16gb`), and `256K` (`168.1 tok/s` code, `256K` NIAH PASS) all fit with DFlash2 enabled ([16 GB offload receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)). FITQ `--vision` is supported on active pin `b2e11b03e`.

### RTX 5090 32 GB (`sm_120`), 5.00 bpw (prior `33846eb9`), TensorFold `dd2cfe0a` ([receipt](receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md))

8K prompts, 256 output tokens, 3 reps, FITQ-6 drafter for DFlash2. Decode tok/s summed over streams at c>1. Cells are **code / prose / conv / structured**.

| Mode | c=1 decode | c=4 decode | c=8 decode | Peak VRAM (16K×8) |
|---|---|---|---|---|
| Plain | 182.0 / 180.5 / 181.1 / 181.2 | 285.0 / 281.3 / 280.1 / 281.4 | **320.4 / 316.5 / 314.2 / 316.9** | 26,932 MiB |
| DFlash2 | **262.4 / 215.1 / 234.2 / 247.7** | **313.3 / 289.8 / 290.7 / 286.4** | 315.8 / 307.0 / 306.8 / 308.5 | 28,516 MiB |

DFlash2 = plain on 7/7 prompts (integer IDs, 128 tokens). 262,144 × 1 with the drafter loads; a 258K-token prompt peaked at 30,074 MiB (1 rep).

### NVIDIA DGX Spark GB10, 121 GiB unified (`sm_121`), all tiers

| Tier | Plain c=1 | DFlash2 c=1 | Plain c=8 agg | DFlash2 c=8 agg | 128K c=1 plain / DFlash2 (code) | Receipt |
|---|---|---|---|---|---|---|
| 6.00 bpw | 49.8 / 49.4 / 49.2 | 68.0 / 61.5 / 67.2 | 90.9 / 93.1 / 93.0 | 95.0 / 92.4 / 91.9 | 47.3 / 73.2 | [receipt](receipts/gb10-n6-fitq-6p00-r4096-20261205/README.md) |
| 5.00 bpw (prior `33846eb9`) | 51.5 / 51.4 / 51.2 | 75.3 / 57.9 / 66.2 | 91.8 / 90.8 / 91.2 | 95.6 / 90.0 / 88.8 | not measured | [receipt](receipts/gb10-n5-fitq-5p00-r4096-mtp-serve-20261204/README.md) |
| 4.00 bpw | 53.6 / 53.7 / 53.8 | 76.5 / 65.7 / 62.7 | 87.4 / 86.9 / 86.9 ¹ | 90.6 / 85.4 / 83.5 ¹ | 39.2 / 73.5 | [receipt](receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md) |
| 3.50 bpw ² | 57.0 / — / 56.7 | 77.7 / — / 66.4 | — | — | not measured | [receipt](receipts/gb10-n6-fitq-3p50-42d29304-20261204/README.md) |

¹ End-to-end aggregate including prefill (the internal run harness predates the decode-only aggregate). ² 200 output tokens, code and structured only; the 200-token c=8 cells are prefill-dominated and omitted.

**5.00 bpw with the FITQ-6 drafter (prior `33846eb9`)** (TensorFold `dd2cfe0a`, prior `33846eb9` pack, 8,192 input / 400 output IDs, aggregate decode tok/s, code / prose / structured): plain c=1 52.13 / 52.11 / 52.18, DFlash2 c=1 90.84 / 57.76 / 71.14; plain c=8 100.20 / 101.68 / 99.46, DFlash2 c=8 111.72 / 98.50 / 100.84. Both DFlash2 runs equal plain token for token on 156/156 streams (78 each), and the plain repeat equals the first plain run on 78/78 ([receipt](receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)).

**Refreshed 5.00 bpw (`547bafe7`) serve gates (TensorFold `251bf834c`, [receipt](receipts/fitq-5p00-547bafe7-refresh-20261208/README.md)):**
- **RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, HF-pinned FITQ-6 drafter `47406efe`):** `8/8` clean loads, `0` graph failures, peak VRAM `31,160 MiB`, `72/72` streams / `10,240/10,240` tokens exact greedy parity (`DF2 == plain`). Quick ABBA vs prior `33846eb9`: plain `c=1` `-3.30%..-5.30%` (`166.27–168.16` vs `172.80–176.56` tok/s, reflecting elimination of `t2`/`t2p5` experts), plain `c=8` iso-speed (`+0.48%` mean); DFlash2 `c=1` still `+12.5%..+53.3%` faster than plain (`prose -1.78%`, `code -18.97%` at `257.8` vs `318.1` on single-prompt acceptance shift `2.71 -> 2.22` tok/rnd, `conv -8.94%`, `structured +0.78%`), `c=8` `+1.08%` mean.
- **DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, drafter `d93c0dcd`):** `10/10` clean loads, `0` graph failures, `640/640` tokens exact greedy parity (`DF2 == plain`). Quick ABBA vs prior `33846eb9`: plain `c=1` `+0.68%` (`50.75 -> 51.10` tok/s), plain `c=8` E2E `-0.44%`; DFlash2 `c=1` `+0.50%` mean stream (`prose +13.88%`, `code +8.40%`, `conv +1.38%`, `structured -15.85%`), `c=8` `+8.42%` stream / `+1.01%` E2E.

### FITQ-6 DFlash2 vs plain decode, 6.00 bpw on DGX Spark, TensorFold `0892d1ae`

DGX Spark GB10 (`sm_121`) with a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). 6.00 bpw pack `7f11e5a3…`, FITQ-6 drafter `47406efe…`, TensorFold `0892d1ae`. Greedy decoding, 8,192-token context, calibrated prompts, 256 output tokens, 3 reps, single stream (c=1), median stream decode tok/s per workload, mean of the two cold runs per mode. DFlash2 output equals plain output token for token on the strict panel (Release gate below), so these are lossless numbers ([receipt](receipts/gb10-n1-cell1-speed-20261206/README.md)).

| Workload | Plain c=1 | DFlash2 c=1 |
|---|---:|---:|
| Code | 49.38 | **74.00** |
| Prose | 49.12 | **60.27** |
| Conversation | 49.10 | **63.11** |
| Structured | 49.14 | **58.22** |

The same run measured the previous pin `76055ac6` in the same sequence; `0892d1ae` is within ±0.4 % of it on every workload. RTX PRO 6000 6.00 bpw speeds (TensorFold `376c1fd8`) are published above; 6.00 bpw speed numbers are not yet published for the RTX 5090 or RTX PRO 4500. The 6.00 bpw row in the all-tier DGX Spark table above was measured on an earlier engine commit.

### FITQ-6 DFlash2 drafter vs BF16 drafter on DGX Spark (engine `dd2cfe0a`)

Matched cold A1→B1→B2→A2 runs, exactly 8,192 input IDs, pooled over code / prose / structured. Every greedy integer token ID matched the plain target.

| Target tier | BF16 drafter c=1 | **FITQ-6 drafter c=1** | Δ c=1 (95 % CI) | Δ c=4 / c=8 | Output tokens | Receipt |
|---|---:|---:|---|---|---:|---|
| 4.00 bpw | 69.58 | **75.17** | **+7.76 %** (+3.47 to +9.01) | +2.72 % / +1.56 % | 128 | [receipt](receipts/gb10-n2-dflash2-fitq-6bpw-self-quant-20261204/README.md) |
| 5.00 bpw | 68.25 | 71.37 | +4.58 % (+4.16 to +6.83) † | +0.82 % / +0.84 % | 400 | Internal run |
| 6.00 bpw | 66.57 | 69.66 | +4.54 % (+3.43 to +5.45) † | +1.16 % / +0.41 % | 128 | Internal run |

† Measured with an earlier, independently produced t6 build of the same RadixArk drafter (same 47 t6 linears, same payload size). On the 4.00 bpw target the two t6 builds measured +7.62 % and +7.76 % on the same host, binary and target, which is within noise. The drafter uses 0.28 GiB of FITQ weights plus 0.19 GiB of scratch, against 0.51 GiB of BF16 weights; acceptance is unchanged and the gain comes from shorter drafter rounds.

**Serving recipe:** On TensorFold `526fd92a` (and `34263ee0`), high-SM `sm_120` cards (`sms > 112`, i.e. 188-SM RTX PRO 6000 and 170-SM RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine (and the `rtx-pro-6000` preset sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` explicitly; [526fd92a PRO 6000 receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md), [34263ee0 PRO 6000 receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md), [RTX 5090 receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md)). 82-SM RTX PRO 4500 automatically stays on `policy=legacy, skip_ingest=false, plain_streams=5` ([PRO 4500 receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md)). DGX Spark (`sm_121`, 48 SMs) uses `policy=legacy, skip_ingest=false` in-engine and sets `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` in presets to keep DFlash2 active through `c=8` at `4K` context (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s, `512/512` `KL=0`, `2,200 MHz` GPU clock cap disclosed; [receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md)).

## Release gate

### Active pin `b2e11b03e` (fused HC prefill, `c=1` confidence-pruned DFlash2 tree verify, GB10 `sm_121` `c>=2` adaptive calibration)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `640/640` exact `KL=0.0`, `c=1` **`152.01` `code` (`+8.32%`) / `105.75` `prose` (`+9.08%`) / `101.95` `conv` (`+10.83%`) / `166.33` `structured` (`-0.57%`)** (mean `+5.94%`, 3/4 ABOVE), `c=4` **`+2.71%`** (4/4 ABOVE), `c=8` **`+1.77%`**, `4K` **`+9.74%`** (`4,566.2 tok/s`) & `32K` **`+12.50%`** (`5,802.5 tok/s`) prefill, `16K` NIAH PASS, `16/16` `c=8` soak PASS, `17/17` Zig tests, `0` new spills | `2,200 MHz` GPU clock limit disclosed (`stock: false`) | [receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md) |
| RTX PRO 4500 (`sm_120`, 32 GB, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `TF_DFLASH2_SUFFIX=1` | `640/640` exact `KL=0.0`, `c=1` `conv +14.13%` / `structured +9.90%`, `c=4` `conv +14.76%`, `c=8` `prose +9.27%` / **`code 1,049.19 tok/s` (`+11.82%`)** / `structured +8.01%`, `4K` `+2.39%` (`12,575.3 tok/s`) & `16K` `+2.31%` (`12,721.3 tok/s`) prefill, `16K` NIAH PASS (`17,091` tok), `32/32` `c=8` soak, Phase 1 Offload+DFlash2 `320/320` `KL=0.0` (`-6,795 MiB` VRAM, `85.12%` hit), `--vision` HTTP 200 in `0.351 s`, `0` new spills | stock `200.0 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md) |

### Previous pin `79c3dcb57` (dual-arch `fn_attn_fused8` prefill, Phase 1 `sm_120` Cold-Expert Offload + 16 GB 128K/256K DFlash2, opt-in Tier-2 B2 GDN `fp8_scaled`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 4500 (`sm_120`, 32 GB) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` default `KL=0.0`, cold ABBA prefill **`+11.14%` 4K** (`11,968.4 tok/s`) & **`+8.95%` 16K** (`11,856.1 tok/s`), `32/32` `c=8` soak, `16K` NIAH PASS, opt-in B2 `fp8_scaled + FP32_MASK=32767` PASS (`8/8` `c=8`, `462.81` agg tok/s), Phase 1 Offload+DFlash2 `320/320` exact `KL=0.0` (`-6,959 MiB` VRAM, `84.48%` hit), `--vision` HTTP 200 in `0.753 s`, `0` new spills / `0 B` stack | stock `200.0 W / 3,090 MHz` | [receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact `KL=0.0`, **`+4.39%` 4K** / **`+4.28%` 16K** prefill ABBA, non-regressing DF2 decode, `16K` NIAH PASS, `16/16` `c=8` soak OK, `sm_121` offload refusal `48/48` PASS, `0` new spills / `0 B` stack | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, `stock: false`) | [receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md) |
| RTX 5060 Ti (`sm_120`, 16 GB, `31.16 GiB` RAM) | 3.00 bpw (`df298e22…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + Phase 1 Offload | `64K` `L=176` **`191.47/130.58 tok/s`** (`2.25×`/`1.51×`, `2,551 MiB` free), `128K` `L=160` **`175.61/122.33 tok/s`** (`1.89×`/`1.27×`, `3,409 MiB` free, default), `256K` `L=128` **`168.10/122.25 tok/s`** (`2.06×`/`1.45×`, `4,969 MiB` free, `256K` NIAH PASS `252,888` tok), exact `KL=0.0` (cherry-picked verbatim from `542121f63` into `79c3dcb57`) | stock clocks (`stock: true`) | [receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md) |

### Previous pin `cabb6ad1` (host-only `TF_DFLASH2_SUFFIX=1` matcher tuning vs `ce031fa2`)

| GPU | Pack + drafter | Gate result | Clocks / power | Receipt |
| --- | --- | --- | --- | --- |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `0/2,024` greedy mismatches × `7` arms (`KL=0.0`), Tier-2 exact PASS, `0%` OFF-path overhead (`+0.51%` all), `+20.43%` `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2` ON), `+13.18%` `structured`, `+15.57%` `code_edit_rename` (`556.20 tok/s`), `+1.18%` `cold_conv` recovery vs `ce031fa2` ON, `9/9` unit tests PASS, `0` CUDA kernel edits | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, `stock: false`, max boost `3,003 MHz`) | [receipt](receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md) |

### Previous pin `ce031fa2` (FITQ `--vision` dual-arch `sm_120` + `sm_121` vs `526fd92a`, preserved in active pin `b2e11b03e`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX 5090 (`sm_120`, 170 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `--vision` | Single & multi-image HTTP 200 (plain `0.593 s` / `0.756 s`, DFlash2 `0.344 s` byte-identical `1.72x` faster), `640/640` exact text parity (`KL=0.0`, plain `225.89` / DFlash2 `462.28 tok/s`), `262,144` live auto-window (`8.13` / `7.68 GiB` free at `--parallel 2`), `0` spills / `0 B` stack | `450.00 W` power limit (`600 W` default, max SM `3,105 MHz`) | [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md) |
| DGX Spark GB10 (`sm_121`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) + `--vision` | Single & multi-image HTTP 200 (plain `2.338 s` / `2.703 s`, DFlash2 `1.179 s` byte-identical `1.98x` faster), `640/640` exact text parity (`KL=0.0`, plain `61.14` / DFlash2 `138.29 tok/s`), `262,144` live auto-window (`61.49` / `32.17 GiB` free at `--parallel 4`), `0` spills / `0 B` stack | `3,003 MHz` unthrottled (earlier GB10 speed receipts used `2,200 MHz` limit) | [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md) |

### Previous pin `526fd92a` (`sm_120 >= 64 SMs` BF16 GDN prefill pipeline vs `34263ee0`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`, 188 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` exact (`KL=0`), `4K` prefill `26,230.1 tok/s` (`-12.50%` TTFT / `+14.29%`), `32K` prefill `24,730.3 tok/s` (`-10.24%` TTFT / `+11.41%`), `6/6` `32K`/`128K` retrieval exact (`32K` `1.36 s` `-9.3%`, `128K` `5.27 s` `-10.6%`), `df2_c1` `prose 307.2 (+3.63% above) / code 523.0 (+2.33%) / conv 430.7 (+7.79%) / structured 449.0 (+6.73% above)`, `df2_c4` neutral (`-0.63%`, `0` below), `df2_c8` `+1.81%` (`0` below, `conv +2.90% above`), `512/512` `c=64` soak (`1,115.28 tok/s`, `0` errors), `0` graph failures, `16` kernels `0` spills / `0 B` stack | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-526fd92a0-qualify-20261208/README.md) |

*48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`; 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) was pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`).*

### Previous pin `34263ee0` (tri-GPU + RTX 5090 release qualify vs `0eb16f75`, including `@Droptops` PRs #1–#3)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`, 188 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` + `512/512` exact (`KL=0`), `policy=rowcost, skip_ingest=true, plain_streams=9`, `df2_c1` `prose 302.4 (+6.01%) / code 544.2 (+9.16%) / conv 407.0 (+8.46%) / structured 441.0 (+5.12%)`, `df2_c4` `code 1,051.1 (+12.37%)`, `df2_c8` `code 1,535.8 (+5.46%)`, `4K`/`32K` prefill `22,769.9 (-1.93% TTFT) / 22,068.9 tok/s (-1.46% TTFT)`, `6/6` `32K`/`128K` retrieval exact, `512/512` `c=64` soak (`1,092.18 tok/s`), `0` spills / `0 B` stack across `102` kernels | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`, 48 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` + `512/512` exact (`KL=0`), `policy=legacy, skip_ingest=false`, `df2_c1` `prose 95.5 (+3.48%) / code 121.2 (+9.10%) / conv 110.4 (+9.12%) / structured 136.7 (+8.15%)`, `df2_c8` `prose 347.5 (+4.24%) / code 426.9 (+2.11%) / structured 468.1 (+6.88%)` + final-HEAD `df2_c8__conv +6.13%` (4/4 above), `plain_c1 +4.24%`, `4K` prefill `-7.31%` TTFT (`+7.89%`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` spills / `0 B` stack across `102` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md) |
| RTX PRO 4500 32 GB (`sm_120`, 82 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact (`KL=0`), `policy=legacy, skip_ingest=false, plain_streams=5`, `0/0` `c=8` graph captures, `c=1 8K` `+8.49%` (`prose +8.82% / code +10.57% / conv +6.09%`), `c=1 4K` `+8.12%`, `c=4 8K` `+2.46%`, `c=8 4K` `+4.07%` | stock `200 W / 3,090 MHz` | [receipt](receipts/rtxpro4500-fitq-rc-34263ee0d-confirm-20261208/README.md) |
| RTX 5090 32 GB (`sm_120`, 170 SMs) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `640/640` exact (`KL=0`), `0/24` regressions, `c=8 4K` `code +14.17% / conv +5.13% / prose +0.87% / structured +13.64%`, `c=8 8K` `code +6.48% / conv +2.99%`, `c=1 8K` `prose +3.13% / code +0.41% / conv +0.84%` | `450 W` power limit (`nvidia-smi -pl 450`, not stock `600 W`) | [receipt](receipts/rtx5090-fitq-rc-34263ee0d-confirm-20261208/README.md) |

### Previous pin `0eb16f75` (dual-arch release qualify: PRO 6000 vs `376c1fd8`, GB10 vs `ff17165d`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` tok exact (`KL=0`), `23/24` cold ABBA cells strictly `above` / `1` `overlap` / `0` `below` (`df2_c1` `+45.15%` `code 457.5`, `df2_c8` `+23.98%` `code 1,445.9`, `plain_c1` `+22.48%` `232.8`, `plain_c8` `+11.32%` `1,224.7`), `4K`/`32K` TTFT `-10.08% / -8.94%` (`22,192 / 21,708 tok/s`), `6/6` `32K`/`128K` retrieval exact (`128K` in `5.96–5.99 s`), `512/512` `c=64` soak (`1,114.25 tok/s`, `0` errors), `0` new spills across `584` kernel entries | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-0eb16f752-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` Stage 1 exact (`KL=0`), `20/20` ABBA cells bit-exact / `0/20` below (`plain_c1` `+5.82%` `58.5`, `df2_c1` `+4.35%` `code 131.6`, `df2_c8` `+1.47%` `code 357.6`, `plain_c8` `+0.66%` `173.7`, `4K` prefill `-11.75%` TTFT / `+13.31%`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` new spills across `586` kernel entries | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-0eb16f752-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`, `PLAIN_STREAMS=9` preset) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `512/512` exact greedy parity (`KL=0`), cold ABBA `c=8` at `4K`: **`+23.94%`** primary mean / **`+25.79%`** median (`prose +17.10%` `232.3`, `code +25.09%` `247.9`, `conv +29.70%` `253.7`, `structured +42.43%` `283.2` tok/s; E2E `+10.78%..+25.55%`), `0` `c=1`/`c=4`/`c=16` regressions, `0` spills across `52` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 0,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-df2-plain-streams9-0eb16f752-20261208/README.md) |

### Previous pin `ff17165d` (dual-arch release qualify vs `376c1fd8`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw (`4067a980…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` tok exact (`KL=0`), `24/24` cold ABBA cells strictly `above` (`df2_c1` `+40.01%` `code 509.5`, `df2_c8` `+27.52%` `code 1,627.4`, `plain_c1` `+16.10%` `220.8`, `plain_c8` `+10.39%` `1,214.5`), `4K`/`32K` TTFT neutral (`-0.52% / +0.22%`), `6/6` `32K`/`128K` retrieval exact, `512/512` `c=64` soak (`1,011.49 tok/s`, `0` errors), `0` spills across `476` kernel entries | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-rc-ff17165dc-qualify-20261208/README.md) |
| DGX Spark GB10 (`sm_121a`) | Stage 1 `4.00 bpw` (`4067a980…`); Stages 2–4 `5.00 bpw` (`33846eb9…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `24/24` / `640/640` Stage 1 exact (`KL=0`, `0` errors on default MTP & DF2), `16/16` ABBA cells bit-exact / `0/16` below (`df2_c1` warm-A2 `+20.46%` / raw `+70.79%` `code 96.4`, `df2_c8` warm-A2 `+9.61%` `code 284.2`, `plain_c1` `+3.57%` `50.3`, `plain_c8` `+2.51%` `135.1`), `4/4` retrieval exact, `48/48` `c=8` soak clean, `0` spills across `108` `flashnext_hc.cu` kernels | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, not stock clocks) | [receipt](receipts/gb10-fitq-rc-ff17165dc-qualify-20261208/README.md) |

### Previous pin `376c1fd8` (B11 HC fusion + MoE `u1` inline rotations + fused `.qwen4_moe` router on `251bf834`)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw & 6.00 bpw | `1,940/1,940` streams / `139,008` tok exact (`KL=0`), `4K`/`32K` TTFT `-38.3% / -38.7%`, `6/6` `32K`/`128K` retrieval exact (`128K` in `6.5 s`), `512/512` `c=64` soak (`1,005.9 tok/s`, `0` errors, `0` graph failures), `80/80` ABBA cells mean `+45.28%` | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw `out-r4096` (`60d1a7fe…`) + pinned `DFlash2-FITQ-6.00bpw` (`47406efe…`) | `34,464/34,464` tok exact (`KL=0`, `c=1/8/32/64`, plain & DF2), `~4K`/`~32K` TTFT `-32.6% / -32.7%`, `128/128` `c=32` soak (`247.3 tok/s`, `0` errors), `0` new `ptxas -v` spills across `94` kernels, `0` graph failures | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b11-376c1fd8d-qualify-20261207/README.md) |

### Previous pin `251bf834` (B10 64-lane + chunk8192 + DF2 `plain_streams=5` & B8 48 KiB `promptCompact` prefill)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw | `716/716` streams / `53,504` tok exact (`KL=0`), `4K`/`32K` TTFT `-37.3% / -37.5%`, `6/6` `32K`/`128K` retrieval exact (`128K` in `6.7 s`), `512/512` `c=64` soak (`937.3 tok/s`, `0` errors, `0` graph failures), `0` new `ptxas -v` spills | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b8-b10-251bf834c-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 4.00 bpw `out-r4096` (`60d1a7fe…`) + RadixArk BF16 drafter (`50dd263e…`) | `18,080/18,080` tok exact (`KL=0`, `c=1/8/32`, plain & DF2), `~4K`/`~32K` TTFT `-29.5% / -28.4%`, `128/128` `c=32` soak (`236.2 tok/s`, `0` errors), `0` new `ptxas -v` spills, `0` graph failures | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b8-b10-251bf834c-qualify-20261207/README.md) |

### Previous pin `b17dea4a` (B5 batched GDN 64-lane `LanesP` + B6 `qmmf` `sm_120` retiling)

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw & 6.00 bpw | `1,968/1,968` streams / `141,312` tok exact (`KL=0`), `6/6` 32K/128K retrieval exact, `768/768` `c=32/64` `LanesP` soak (`0` errors, `0` graph failures), `80/80` ABBA cells mean `+7.26%` | stock `600 W / 3,090 MHz` | [receipt](receipts/rtxpro6000-fitq-b5-b6-b17dea4a8-qualify-20261207/README.md) |
| DGX Spark GB10 (`sm_121a`) | 5.00 bpw | `168/168` streams / `34,816` tok exact (`KL=0`, `c=1/16/64`, plain & DF2), `84/84` DF2 == plain, `0` new `ptxas -v` spills across `+13` new kernels, `0` graph failures (`-2,860` nodes at `c=64`) | `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`) | [receipt](receipts/gb10-fitq-b5-b6-b17dea4a8-parity-20261207/README.md) |

### Previous pin `0892d1ae`

The 6.00 bpw release and the previous pin `0892d1ae` passed these gates. Each is a strict panel: DFlash2 against plain decode, 400 greedy output tokens per stream, exact integer token IDs. A panel is 4 cold runs (plain, DFlash2, DFlash2, plain) of 78 streams each at c=1, 4 and 8; the 234 streams of the three later runs must equal the first plain run. "234/234" means every one did (93,600 token IDs, 0 splits). All runs used pack `model.fitq` and drafter `drafter.fitq` as listed in the Models table.

| Card | Tier | Result | Clocks | Receipt |
|---|---|---|---|---|
| DGX Spark GB10 | 6.00 bpw | 234/234, plus 6.00 bpw speed above | 2,200 MHz GPU clock limit | [receipt](receipts/gb10-n1-cell1-speed-20261206/README.md) |
| RTX PRO 6000 Blackwell 96 GB | 6.00 bpw | 234/234 | stock clocks, 600 W default | [receipt](receipts/rtxpro6000-fitq-6p00-0892d1ae-cell2-20261206/README.md) |
| RTX 5090 32 GB, 147,456-token window, one request at a time | 6.00 bpw | 234/234 | 450 W power limit (default 600 W) | [receipt](receipts/rtx5090-fitq-6p00-0892d1ae-cell3-20261206/README.md) |
| RTX PRO 4500 32 GB | 4.00 bpw and 5.00 bpw | 234/234 each | stock clocks, 200 W default | [receipt](receipts/pin-gate-rtxpro4500-sm120-0892d1ae-20261206/README.md) |
| RTX PRO 4500 32 GB, 8,192-token window, no drafter | 6.00 bpw | plain decode only (no drafter), 10/10 streams give identical token IDs on `0892d1ae` and `76055ac6` | stock clocks, 200 W default | [receipt](receipts/rtxpro4500-cell6-speed-20261206/README.md) |
| DGX Spark GB10 | 4.00 bpw | 234/234 | 2,200 MHz GPU clock limit | [receipt](receipts/cell5a-gb10-n2-4p00-0892d1ae-20261206/README.md) |
| DGX Spark GB10 | 5.00 bpw | 234/234 | 2,200 MHz GPU clock limit | [receipt](receipts/gb10-n2-fitq-5p00-0892d1ae-cell5b-20261206/README.md) |

The 6.00 bpw pack did not load at 8 slots × 16K on the RTX PRO 4500 (the engine asks for `--parallel 6` or a lower `--context`), so on 32 GB cards its gates ran at the windows in the table. The RTX PRO 4500 receipt also records the same 4.00 bpw and 5.00 bpw prompts giving identical output on `0892d1ae` and `76055ac6`.

## Which file for which card

| Memory | Pick | Why |
|---|---|---|
| **96 GB** (RTX PRO 6000 Blackwell) | **6.00 bpw + FITQ-6 drafter** for quality; **4.00 bpw + drafter** for peak batched throughput and lower VRAM footprint | On `526fd92a` (stock `600 W / 3,090 MHz`), 4.00 bpw reaches 26,230.1 tok/s 4K prefill (`-12.50%` TTFT), 24,730.3 tok/s 32K prefill (`-10.24%` TTFT), `128K` retrieval in `5.27 s`, and 1,115.3 tok/s `c=64` soak (`df2_c1` 307.2 prose / 523.0 code / 430.7 conv / 449.0 structured); on `34263ee0` matched-suite decode it reached 544.2 tok/s c=1 code / 302.4 prose (DFlash2), 1,535.8 tok/s c=8 code (DFlash2), and 233.1 tok/s c=1 plain (17.05 GiB card-resident); on previous pin `376c1fd8`, 6.00 bpw reaches 298.8 tok/s c=1 code (DFlash2), 1,111.5 tok/s c=16 plain (prose) / 1,100.8 (code), and 1,086.1 tok/s c=8 plain (code) (25.30 GiB card-resident). Either fits 128K context with tens of GB to spare |
| **128 GB unified** (DGX Spark GB10, 121 GiB usable) | **6.00 bpw + FITQ-6 drafter** for quality; **4.00 bpw + drafter** for speed (152.0 tok/s code DF2 on `b2e11b03e`) | Every tier fits at 128K. Decode is bandwidth-bound, so fewer bits decode faster (`b2e11b03e` 4.00 bpw: 152.0 tok/s code DF2 / 105.8 tok/s prose DF2 at `2,200 MHz` GPU clock limit disclosed) |
| **32 GB** (RTX 5090, RTX PRO 4500) | **5.00 bpw + FITQ-6 drafter**; 4.00 bpw + drafter for more KV headroom; 6.00 bpw at the explicit context limits below | 5.00 bpw is admitted with `--card-cap 32` at 21.35 GiB card-resident, leaving room for KV. 6.00 bpw (25.30 GiB card-resident) leaves little KV headroom on 32 GB: **RTX 5090** runs it with the drafter at a 147,456-token window; **RTX PRO 4500** runs it at an 8,192-token window, one request at a time, without the drafter. The 6.00 bpw shape of 8 slots × 16K did not load on the RTX PRO 4500 |
| **24 GB** | **4.00 bpw** or **3.50 bpw** | 3.50 bpw is admitted with `--card-cap 24` at 15.12 GiB card-resident (16.69 GiB loaded on device, 17.41 GiB with the drafter). Note the weaker multilingual domain |
| **16 GB** (RTX 5060 Ti, RTX 5070 Ti) | **3.00 bpw** (text-only default, `--parallel 1 --no-drafts`) | 13.15 GiB card-resident + 20.8 GB host-backed `int8row` PLE. Verified on a physical RTX 5060 Ti 16 GB at 8K (`TF_FLASHNEXT_CHUNK=256`, `92.51` / `90.56 tok/s`) and 16K (`TF_FLASHNEXT_CHUNK=128`); `32K` and `parallel=4/8` do not fit ([receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)) |

5.00 bpw has been served on a physical RTX 5090 32 GB ([receipt](receipts/rtx5090-fitq-5p00-dd2cfe0a-20261205/README.md)), 6.00 bpw on a physical RTX 5090 ([receipt](receipts/rtx5090-fitq-6p00-0892d1ae-cell3-20261206/README.md)) and a physical RTX PRO 4500 ([receipt](receipts/rtxpro4500-cell6-speed-20261206/README.md)), and 3.00 bpw on a physical RTX 5060 Ti 16 GB ([receipt](receipts/fitq-3p00-df298e22-16gb-serve-20261208/README.md)). The remaining 32 GB and 24 GB entries are based on TensorFold's admission check and on the device footprint measured on larger cards.

### Companion files (required)

TensorFold loads a model **folder**, not a bare `.fitq` file:

- **Target folder:** `model.fitq`, `config.json`, **`tokenizer.json`**, **`chat_template.jinja`** and **`tokenizer_config.json`**. Without `tokenizer.json` the server refuses the folder with `UnsupportedModel`. All five files ship in each Hugging Face repo; keep them together.
- **Drafter folder:** `drafter.fitq` **and the sibling `config.json`** in the same directory. TensorFold reads the drafter architecture from `<dir>/config.json`; without it the load fails with `FileNotFound`.

Verify downloads with `sha256sum -c` against the `.sha256` files in each repo (values in the Models table above).

## Install and start

Two commands from a fresh Linux machine with a Blackwell GPU, the NVIDIA driver and CUDA 13.x to a running OpenAI-compatible server. By Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

```sh
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ && cd Qwen4-TensorFold-FITQ
./scripts/install.sh      # checks the machine, builds the pinned engine + libtfgrammar.so, downloads + verifies pack & drafter
./tools/start.sh          # detects the card, starts the server, prints http://127.0.0.1:8000/v1
./tools/verify.sh         # optional, from a second shell: benchmark the running server with aktor-verify
```

**`scripts/install.sh`**

- Checks the machine first and lists everything that is missing in one go: Linux, an `sm_120` or `sm_121` GPU (`nvidia-smi`), CUDA 13.x `nvcc`, Zig 0.17.0, `git`, Python 3.11+, free disk space and the Hugging Face CLI. Without `--nvcc` it looks for `nvcc` in `$CUDA_HOME/bin`, `/usr/local/cuda/bin` and `/usr/local/cuda-13*/bin` before `PATH`, and refuses a CUDA below 13 with a message naming `--nvcc`.
- Never uses `sudo` and changes no system settings. If Zig 0.17.0 is missing it downloads the official release tarball (SHA-256 checked) into `./engine/toolchain`. If the Hugging Face CLI is missing it installs it into `./.venv`. CUDA and the NVIDIA driver need administrator rights, so the script only tells you what to install.
- Fetches TensorFold at exactly the commit in [`ENGINE_PIN.json`](ENGINE_PIN.json) (`cabb6ad1`), checks the checked-out commit and builds it with the build line for your card from the manual steps below (a full `scripts/install.sh` run took about 7 to 8 minutes on DGX Spark). Builds are not byte-reproducible (the binary embeds build paths), so the installer never compares your build with the binary SHA-256 values in `ENGINE_PIN.json`: those identify the binaries the release gates ran. It checks the source commit, and you check the result by running it (token check or `tools/verify.sh`, below). `--engine-bin <path>` uses an existing `tensorfold-native` instead; its source commit cannot be checked, so it needs `--allow-unpinned-engine`.
- Builds the grammar library `libtfgrammar.so` beside the engine (`out/native/lib`) with TensorFold's own `zig build grammar` step, from `xgrammar` `v0.2.8` cloned with its submodules into `./engine/toolchain/xgrammar-v0.2.8` (its commit is checked against `ENGINE_PIN.json`). It needs nothing beyond `git` and Zig. **Without this library, structured output (`response_format` `json_object` or `json_schema`, `guided_*`) and tool calls with `tool_choice` `"required"` or a named function are refused with HTTP 400; plain chat works.** `--no-grammar` skips it, and the installer then says at the end what does not work; `--xgrammar <dir>` builds from your own checkout of that tag. With `--engine-bin`, the installer only checks that the library sits in the binary's `../lib` (or beside it) and warns if it does not.
- Downloads the preset's pack and the FITQ-6 DFlash2 drafter with their companion files into `./weights/<pack>/` and checks `model.fitq` / `drafter.fitq` against the SHA-256 in `ENGINE_PIN.json`. It also reads the source-file list from the pack's FITQ header, downloads every listed file and checks each one against the size and SHA-256 in that header, because TensorFold refuses a folder in which one is missing or differs. Files already on disk are verified and reused, never downloaded again. Hugging Face requests and downloads are retried three times with backoff, and a failure prints the real error.
- A plain Hugging Face download is enough: the pinned `cabb6ad1` loads a pack without the optional `fitq_stats.json`, so the installer skips it when absent from the repo.
- Installs the benchmark tool [`aktor-verify`](https://github.com/aktor-lab/aktor-verify) at the tested version `0.1.6` into `./.venv`, after checking the wheel against its pinned SHA-256. `--skip-aktor-verify` installs everything else without it.
- Paths are yours to choose: `--engine-dir`, `--weights-dir`, `--model`, `--venv`, `--nvcc`, `--zig` (or the `FITQ_*` environment variables in `--help`). `--dry-run` prints every step without doing it.

**`tools/start.sh`** picks the preset for the detected card (or `--preset <name>`), checks the engine binary and the pack folders, and runs `tensorfold-native serve` with the preset's flags. Default serving keeps thinking ON, prefix caching ON, passes `--kv-cache fp8` explicitly (8-bit FP8 KV cache is active across all presets; override after `--`, for example `-- --kv-cache bf16`), omits `--context` on `context = "auto"` presets so TensorFold's `cuda_auto_window.zig` auto-sizes up to `262,144` against remaining VRAM after `TENSORFOLD_MEMORY_RESERVE_GIB`, and enables `TF_DFLASH2_SUFFIX=1` on DFlash2 presets (exact `KL=0.0` hybrid suffix drafter; set `TF_DFLASH2_SUFFIX=0` to disable). Pass `--bench` to append `--no-thinking --prompt-cache-gib 0` for cold benchmark runs (keeps `TF_DFLASH2_SUFFIX=1` ON by default on DFlash2 presets; set `TF_DFLASH2_SUFFIX=0` to opt out for isolated ablations). Only the paths come from your machine; if a `--model` folder has a different name than its pack, `--name <pack name>` is added so the served model id stays the pack name. Flags after `--` are appended and printed as additions (for example `-- --context 65536` overrides auto-sizing). `--dry-run` prints the command, `--list-presets` shows what is covered. If `libtfgrammar.so` is not in the engine binary's `../lib`, beside it or on `LD_LIBRARY_PATH`, `start.sh` warns that structured output and forced tool calls will return HTTP 400. It starts a binary that `scripts/install.sh` built from the pinned commit; any other binary needs `--allow-unpinned-engine`. On hosts with `< 48 GiB` total RAM, `tools/start.sh` automatically sets `TF_FLASHNEXT_PLE_HOLD=mapped` (unless `TF_FLASHNEXT_PLE_HOLD` is already set in the environment; set `TF_FLASHNEXT_PLE_HOLD=anon` to override) to keep the ~20.8 GB PLE table in page cache and prevent OOM kills on 32 GB hosts.

**`tools/verify.sh`** runs the installed `aktor-verify` against the running server with this repo's manifest for the preset's pack (`aktor/qwen4-fitq-<bpw>bpw.aktor.json`), the pinned engine version (`cabb6ad1`) and the `model.fitq` the server loaded. Before the benchmark it sends one structured-output request (`response_format` `json_schema`) and prints `Structured output OK` with the reply; if the server refuses it or the reply does not match the schema (usually a missing `libtfgrammar.so`), it stops with exit code 2 and does not run `aktor-verify`. It writes `./aktor-receipt-<date>-<id>/receipt.json` (SHA-256 sealed) and `receipt.png`, fully local. Use the same `--preset`, `--port` and `--model` as for `start.sh`.

**Token check (`tools/token_check.py`)** checks your build and launch: it sends six fixed prompts at temperature 0 and compares the integer token IDs of two runs. Serve the manual launch command for your card, run `python3 tools/token_check.py --label documented --out documented.json`, stop it, start `./tools/start.sh`, then run `python3 tools/token_check.py --label preset --reference documented.json --out preset.json`. It must end with `"pass": true` (6/6 prompts equal).

### Presets

Presets ship in [`configs/presets/`](configs/presets/) across 4 verified Blackwell tiers (7 presets total):

| Preset | Card | Pack + drafter | Context × streams | Pack download |
|---|---|---|---|---|
| `rtx-pro-6000` (default on 96 GB `sm_120`) | RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 4.00 bpw + FITQ-6 DFlash2 | `auto` (262,144) × 16 (**4.19M KV**) | available |
| `rtx-pro-6000-quality` | RTX PRO 6000 Blackwell 96 GB (`sm_120`) | 6.00 bpw + FITQ-6 DFlash2 | `auto` (262,144) × 14 (**3.67M KV**) | available |
| `dgx-spark` (default on GB10) | DGX Spark GB10 (`sm_121`) | 4.00 bpw + FITQ-6 DFlash2 | `auto` (262,144) × 16 (**4.19M KV**) | available |
| `dgx-spark-quality` | DGX Spark GB10 (`sm_121`) | 6.00 bpw + FITQ-6 DFlash2 | 16,384 × 8 (explicit) | available |
| `rtx-32gb` (default on 32 GB `sm_120`) | 32 GB Blackwell (RTX 5090, RTX PRO 4500) | 4.00 bpw + FITQ-6 DFlash2 | `auto` (up to 262,144) × 1 | available |
| `rtx-32gb-quality` | 32 GB Blackwell (RTX 5090, RTX PRO 4500) | 5.00 bpw + FITQ-6 DFlash2 | `auto` (~208K desktop / 256K headless) × 1 | available |
| `rtx-16gb` (default on 16 GB `sm_120`) | 16 GB Blackwell (RTX 5060 Ti, RTX 5070 Ti) | 3.00 bpw text-only (`--no-drafts`) | 16,384 × 1 (explicit guardrail) | available |

**Default serving baseline across all presets:**

- **Auto-headroom context sizing (`context = "auto"`):** omitting `--context` lets TensorFold's `cuda_auto_window.zig` auto-size up to `262,144` against remaining VRAM after `TENSORFOLD_MEMORY_RESERVE_GIB` (default `max(1 GiB, total/32)` discrete / `max(4 GiB, total/10)` unified GB10; override with `TENSORFOLD_MEMORY_RESERVE_GIB=...` or `-- --context <N>`). On `rtx-16gb`, `context = 16384` is kept explicit because `cuda_auto_window.zig`'s `512 MiB` safety margin would collapse `0.33 GiB` free under the default `1.0 GiB` reserve to `1,024` tokens.
- **8-bit FP8 KV cache (`--kv-cache fp8`) & Prefix caching ON:** `--kv-cache fp8` (`kv8`) allocates dynamic `per_request` whole-window buffers (`3.65 GiB/stream` at `256K` with DFlash2; `0.28 GiB/stream` at `16K --no-drafts`) with **Prefix caching ON** — automatically spilling to host RAM at default `p=14/16` or tight 32/16 GB cards (`1.2–8.0 GiB` host), while passing `-- --parallel 4` (or `8`) keeps `16.0–26.5 GiB` (PRO 6000) or `16.0–22.6 GiB` (DGX Spark) device-resident for fastest multi-turn TTFT (thinking is also ON — pass `--bench` to `./tools/start.sh` to append `--no-thinking --prompt-cache-gib 0` for cold benchmark runs while keeping `TF_DFLASH2_SUFFIX=1` ON; set `TF_DFLASH2_SUFFIX=0` to opt out for isolated ablations)
- **Current engine ceiling (`262,144` / 256K):** `262,144` is the current compile-time context ceiling (`error.ContextOverWindow` above `262,144`). Verified `256K -> 1M` roadmap audit ([receipt](receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)): raise `cuda_prompt_wt.zig` `window`, budget `reserveScores` `64 -> 256 MiB`, zero static RoPE table needed, audit QSA top-k `> u16` block indices, and cap target DFlash2 draft KV to the drafter's `2,048` sliding window
- **FITQ-6 DFlash2 + Hybrid Suffix Drafter (`TF_DFLASH2_SUFFIX=1`) ON** by default in `tools/start.sh` (both serving and `--bench`) on 96 GB, DGX Spark, and 32 GB (`+5.8%` general E2E, higher on copy-paste/code editing, exact `KL=0.0`, `0%` overhead when OFF; pass `TF_DFLASH2_SUFFIX=0 ./tools/start.sh` to opt out for isolated ablations; raw `tensorfold-native` keeps `TF_DFLASH2_SUFFIX=0` opt-in). `sms > 112` `rowcost` / `plain_streams=9` on RTX PRO 6000 & RTX 5090, `plain_streams=9` preset on DGX Spark, `policy=legacy` / `plain_streams=5` on 82-SM RTX PRO 4500 (`rtx-32gb` / `rtx-32gb-quality` set `env = {}` so SM gating applies automatically; `rtx-16gb` uses `--no-drafts`)

#### High-Context & Multi-User Capacity (`262,144` FP8 KV)

Measured live on TensorFold `34263ee0` (identical KV/VRAM budget on active pin `b2e11b03e`, `--kv-cache fp8`, prefix caching ON; [receipt](receipts/blackwell-fitq-high-context-presets-34263ee0d-20261208/README.md)):

| Tier / GPU | Pack + drafter | Default preset | Max verified capacity | Active footprint & retrieval |
|---|---|---|---|---|
| **96 GB** RTX PRO 6000 (`sm_120`, stock `600 W`) | `4.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 16`** (**`4.19M`** KV, `12.3 GiB` headroom, `8.0 GiB` host prompt cache) | `262,144 × 18` (**`4.72M`** KV, `5.0 GiB` headroom); `--parallel 4/8` keeps `16.0–26.5 GiB` device prompt cache | `24,934 MiB` boot (`72,315 MiB` free); `33,030 MiB` post-136K needle (`p=4`); **136K needle PASS in `6.41 s`** |
| **96 GB** RTX PRO 6000 (`sm_120`, stock `600 W`) | `6.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 14`** (**`3.67M`** KV, `11.4 GiB` headroom, `8.0 GiB` host prompt cache) | `262,144 × 16` (**`4.19M`** KV, `4.1 GiB` headroom); `--parallel 4/8` keeps `16.0–22.5 GiB` device prompt cache | `33,262 MiB` boot (`63,987 MiB` free); `33,912 MiB` active (`p=4`), greedy `2/2` exact |
| **121 GiB** DGX Spark GB10 (`sm_121`, `2,200 MHz` cap disclosed) | `4.00 bpw` + FITQ-6 DFlash2 | **`262,144 × 16`** (**`4.19M`** KV, `~18.8 GiB` OS/PLE headroom, `1.2 GiB` host prompt cache) | `262,144 × 16` (**`4.19M`** max clean); `--parallel 4/8` keeps `16.0–22.6 GiB` device prompt cache | `51,041 MiB` boot (`73,566 MiB` avail); `59,272 MiB` post-136K needle (`p=4`); **136K needle PASS in `27.95 s`** |
| **121 GiB** DGX Spark GB10 (`sm_121`, `2,200 MHz` cap disclosed) | `5.00 bpw` + FITQ-6 DFlash2 | *(manual launch)* `262,144 × 14` (**`3.67M`** KV, `~22.0 GiB` OS/PLE headroom, `4.4 GiB` host prompt cache) | `262,144 × 14` (**`3.67M`** max clean); `--parallel 4` keeps `20.5 GiB` device prompt cache | `55,325 MiB` boot (`69,283 MiB` avail), greedy sanity PASS |
| **32 GB** Blackwell (`sm_120`, desktop ~`2.98 GiB` compositor) | `4.00 bpw` / `5.00 bpw` + FITQ-6 DFlash2 | **`auto (262,144) × 1`** (`rtx-32gb`, `6.14 GiB` headroom) / **`auto (~171K–200K) × 1`** (`rtx-32gb-quality`) | Headless 32 GB can pass `-- --parallel 2` (or explicit `262,144 × 2`); `5.00 bpw` also verified `65,536 × 2` (`28,251 MiB`) and headless `262,144 × 1` | `4.00 bpw` `auto × 1`: `25,085 / 32,623 MiB` (`95.44 tok/s`, `2/2` acc, exact `KL=0`); `5.00 bpw` `auto × 1`: `28,153 MiB` (`87.54 tok/s`, `KL=0`) ([receipt](receipts/fitq-6p00-ab93977e-refresh-20261209/README.md)) |
| **16 GB** Blackwell (`sm_120`, stock clocks) | `3.00 bpw` text-only (`--no-drafts`) | **`16,384 × 1`** (`TF_FLASHNEXT_CHUNK=128`) | `16,384 × 1` under default `1.0 GiB` reserve (`32K`/`48K` opt-in with `TENSORFOLD_MEMORY_RESERVE_GIB=0.5`) | `14,554 MiB` (`1,297 MiB` free / `16,311 MiB`), greedy `2/2` exact |

**Preset notes:**

- On the RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`), `4.00 bpw` with the FITQ-6 DFlash2 drafter is verified on `526fd92a` (preserved in active pin `b2e11b03e`) (`640/640` exact parity `KL=0`, `4K` prefill `26,230.1 tok/s` `-12.50%` TTFT, `32K` prefill `24,730.3 tok/s` `-10.24%` TTFT, `128K` retrieval `5.27 s`, `c=64` soak `1,115.3 tok/s`) and on `34263ee0` (`policy=rowcost, skip_ingest=true, plain_streams=9`), and both `4.00 bpw` and `6.00 bpw` were verified on previous pin `376c1fd8` (`1,940/1,940` parity streams, `139,008` tok `KL=0`; see Speed and Release gate above).
- **No preset yet:** only 24 GB Blackwell cards remain without a dedicated launcher preset (no live 24 GB serving receipt yet). Both `4.00 bpw` and `3.50 bpw` are released; pass `--model <folder>` or use the manual launch lines in Quick start below.

## Quick start

Everything below lives side by side in one working folder: the `TensorFold` checkout, this recipe repo (`Qwen4-TensorFold-FITQ`), `xgrammar` and the weights folders. Run every command from that folder.

Prerequisites on `PATH`: `zig` 0.17.0, `uv` (for `aktor-verify`) and the `hf` command from the `huggingface_hub` CLI (for example `pip install -U "huggingface_hub[cli]"`).

```sh
mkdir qwen4-fitq && cd qwen4-fitq

# 0. Zig 0.17.0, if you don't have it (x86_64 RTX cards and aarch64 DGX Spark)
curl -LO https://ziglang.org/download/0.17.0/zig-$(uname -m)-linux-0.17.0.tar.xz
tar xf zig-$(uname -m)-linux-0.17.0.tar.xz && export PATH="$PWD/zig-$(uname -m)-linux-0.17.0:$PATH"

# 1. Engine (pinned): Zig 0.17.0 + CUDA 13.x. Run the build line for your card.
# -Dnvcc must be the nvcc of a CUDA 13 install; check it with `<path>/nvcc --version` and change the path if /usr/local/cuda points to another CUDA version.
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold
git -C TensorFold checkout b2e11b03e8e367a04ccc52b1cc8335f7b0685092
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ   # recipes and aktor-verify manifests
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build native -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -p out)   # DGX Spark (GB10)

# Grammar library for structured output and forced tool calls (without it they return HTTP 400), into TensorFold/out/native/lib.
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dxgrammar="$PWD/../xgrammar" -p out)   # RTX PRO 6000 / RTX PRO 4500 / RTX 50-series
(cd TensorFold && zig build grammar -Doptimize=safe -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dxgrammar="$PWD/../xgrammar" -p out)   # DGX Spark (GB10)

# 2. Weights + drafter
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --local-dir Qwen4-35B-A3B-FITQ-4.00bpw   # RTX PRO 6000 / DGX Spark / 24 GB
hf download aktor-lab/Qwen4-35B-A3B-FITQ-5.00bpw --local-dir Qwen4-35B-A3B-FITQ-5.00bpw   # 32 GB cards
hf download aktor-lab/Qwen4-35B-A3B-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-FITQ-6.00bpw   # max quality: RTX PRO 6000 / DGX Spark / RTX 5090 / RTX PRO 4500 (limits below)
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw --local-dir Qwen4-35B-A3B-FITQ-3.50bpw   # 24 GB cards
hf download aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw --local-dir Qwen4-35B-A3B-FITQ-3.00bpw   # 16 GB cards (text-only on 376c1fd8d)
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

Launch commands (OpenAI-compatible server on `127.0.0.1:8000`, thinking ON, prefix caching ON, 8-bit FP8 KV cache `--kv-cache fp8`):

```sh
# RTX PRO 6000 (sm_120, 188 SMs): 4.00 bpw + FITQ-6 DFlash2 drafter, 256K x 16 = 4.19M KV (use --parallel 4/8 for 16.0-26.5 GiB device prompt cache, or --parallel 18 for 4.72M KV; PLAIN_STREAMS=9 is automatic on >112-SM sm_120 cards)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 262144 --parallel 16 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX PRO 6000 max quality: 6.00 bpw + FITQ-6 DFlash2 drafter, 256K x 14 = 3.67M KV (use --parallel 16 for 4.19M KV, or --parallel 4/8 for 16.0-22.5 GiB device prompt cache)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 262144 --parallel 14 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark (sm_121): 4.00 bpw + FITQ-6 DFlash2 drafter, 256K x 16 = 4.19M KV (use --parallel 4/8 for 16.0-22.6 GiB device prompt cache; PLAIN_STREAMS=9 keeps DFlash2 active through c=8)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 262144 --parallel 16 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark 5.00 bpw high-context: 256K x 14 = 3.67M KV (~22.0 GiB OS/PLE headroom)
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-5.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 262144 --parallel 14 --kv-cache fp8 --host 127.0.0.1 --port 8000

# DGX Spark max quality: 6.00 bpw + drafter, 8 slots x 16K
TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 16384 --parallel 8 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 32 GB (default): 4.00 bpw + drafter, 256K context, 2 streams (170-SM RTX 5090 defaults to plain_streams=9 / rowcost; 82-SM RTX PRO 4500 defaults to plain_streams=5 / legacy)
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 262144 --parallel 2 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 32 GB (max quality): 5.00 bpw + drafter, 192K context, 1 stream (or --context 65536 --parallel 2 on desktop 32 GB; headless 32 GB fits --context 262144 --parallel 1)
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-5.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 196608 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX 5090 (32 GB): 6.00 bpw + drafter, 147,456-token window, one request at a time
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --context 147456 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# RTX PRO 4500 (32 GB): 6.00 bpw, 8,192-token window, one request at a time, no drafter
./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-6.00bpw --backend cuda --drafter off --context 8192 --parallel 1 --kv-cache fp8 --host 127.0.0.1 --port 8000

# 16 GB (RTX 5060 Ti / 5070 Ti): 3.00 bpw, text-only, 16K context (--no-drafts is mandatory on 16 GB to avoid loading MTP +0.86 GiB)
TF_FLASHNEXT_CHUNK=128 ./TensorFold/out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-3.00bpw --backend cuda --context 16384 --parallel 1 --kv-cache fp8 --no-drafts --host 127.0.0.1 --port 8000
```

8-bit FP8 KV cache (`--kv-cache fp8`), prefix caching, and thinking are ON across all presets and Quick Start launches above. Historical benchmark receipts ran cold with `--no-thinking --prompt-cache-gib 0` (or `./tools/start.sh --bench`); append those flags for cold benchmark runs. On TensorFold `526fd92a` (and `34263ee0`), `>112`-SM `sm_120` cards (RTX PRO 6000, RTX 5090) automatically select `policy=rowcost, skip_ingest=true, plain_streams=9` in-engine, while 82-SM RTX PRO 4500 automatically stays at `policy=legacy, skip_ingest=false, plain_streams=5`. On DGX Spark (`sm_121`), `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9` keeps DFlash2 active through `c=8`.

### Optional / Opt-in Flags

- **`TF_DFLASH2_SUFFIX=1` (exact `KL = 0.0`; ON by default in `tools/start.sh` for both serving and `--bench`, opt-in `0` in raw `tensorfold-native`):** Serving-only per-request in-RAM hybrid suffix-draft fallback for DFlash2 (`+5.8%` general E2E, higher on copy-paste/code editing, `0%` overhead when OFF). Every drafted token is still verified against the target, preserving exact `KL = 0.0` greedy parity. Pass `TF_DFLASH2_SUFFIX=0 ./tools/start.sh` to disable for isolated ablations.
- **`TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled` (opt-in lossy, strictly OFF by default):** Per-head-row E8M0-scaled FP16 GDN recurrent state. Strictly OFF by default (default serving path stays exact `KL = 0.0`); measured `KL = 0.0145` with `+5.3%..+6.9%` throughput on DGX Spark GB10 at `c=8..64`. Lossy numbers are never mixed into default tables or the preview banner.

Hosts with little system RAM (`< 48 GiB`, e.g. 32 GB): `tools/start.sh` automatically sets `TF_FLASHNEXT_PLE_HOLD=mapped` (set `TF_FLASHNEXT_PLE_HOLD=anon` to override). For manual launches on low-RAM hosts, prefix the command with `TF_FLASHNEXT_PLE_HOLD=mapped`. By default (`TF_FLASHNEXT_PLE_HOLD` unset) a single-process server always copies the 20.8 GB PLE n-gram table into anonymous memory, however much `/dev/shm` has free; only a multi-rank server (`--tp 2`) shares it through `/dev/shm`. That anonymous copy is what tripped the memory guard on a 31 GB host; `mapped` reads the same bytes from the page cache ([receipt](receipts/fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)).

### Sampling parameters

What the pinned engine (`b2e11b03e`) takes on the Linux CUDA backend, read from its source:

- **`presence_penalty`, `frequency_penalty`:** send `0` or leave them out. This backend applies no penalties, so any nonzero value, including the `presence_penalty: 1.5` of the base model card's sampling values, is refused with HTTP 400. The engine checks the range -2 to 2 first, but on this backend only `0` passes.
- **`temperature`, `top_p`, `top_k`, `min_p`, `seed`:** accepted per request. `temperature: 0` decodes greedily, `top_k: 0` turns top-k off and `min_p` must be between 0 and 1.
- **`repetition_penalty`:** the chat and completion routes do not read it, so it has no effect.
- **The Qwen cards' values for non-thinking chat**, as the engine records them: send `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` and no presence penalty. Sending the three values per request works too, or start the server with `--instruct-sampling temperature=0.7,top_p=0.8,top_k=20` (not listed in `serve --help`): thinking-off requests that send no sampling fields then use those values.
- **Fields you leave out** take their defaults from the model folder's `generation_config.json`. The 4.00 and 5.00 bpw repos ship `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, so a request without `temperature` is sampled: send `temperature: 0` for greedy. The serve flags `--temperature`, `--top-p`, `--top-k` and `--min-p` override these defaults.

## Mac (Apple Silicon)

FITQ 4.00 also runs on a Mac with Apple Silicon through TensorFold's Metal backend. The Mac serves one request at a time. The CUDA rows elsewhere on this page use the pinned engine in [`ENGINE_PIN.json`](ENGINE_PIN.json); the Mac uses a different engine commit, [`eac0408d`](https://github.com/aktor-lab/TensorFold/commit/eac0408defaeeb0fa8db788922dc80bc5e436e23) on the same `qwen4-fitq` branch.

You need Zig 0.17.0 and full Xcode with its Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`); the Command Line Tools alone cannot compile the Metal kernels. The 4.00 pack is 40.01 GB, so use a Mac with enough unified memory for it plus the context.

Run everything in one terminal, from top to bottom. Step 1 changes into the `TensorFold` folder, and all later commands run from there.

```sh
# 0. Zig 0.17.0 and the hf command, if you don't have them
curl -LO https://ziglang.org/download/0.17.0/zig-aarch64-macos-0.17.0.tar.xz
tar xf zig-aarch64-macos-0.17.0.tar.xz && export PATH="$PWD/zig-aarch64-macos-0.17.0:$PATH"
python3 -m venv hf-venv && source hf-venv/bin/activate && pip install huggingface_hub

# 1. Engine at the Mac commit (default fast build, no -Dcpu flag)
git clone -b qwen4-fitq https://github.com/aktor-lab/TensorFold && cd TensorFold && git checkout eac0408defaeeb0fa8db788922dc80bc5e436e23
zig build native

# 2. Weights + drafter (the released DFlash2 drafter used with 4.00)
hf download aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw --local-dir Qwen4-35B-A3B-FITQ-4.00bpw
hf download aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --local-dir Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw
```

The server binary is `zig-out/native/bin/tensorfold-native`. Start it (OpenAI-compatible, `127.0.0.1:8090`), either with drafts off or with drafts on:

```sh
# Drafts off
./zig-out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --host 127.0.0.1 --port 8090 --context 132096 --parallel 1 --no-drafts --no-update-check

# Drafts on (DFlash2)
./zig-out/native/bin/tensorfold-native serve Qwen4-35B-A3B-FITQ-4.00bpw --host 127.0.0.1 --port 8090 --context 132096 --parallel 1 --drafter Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw --drafter-bits 0 --no-update-check
```

`--drafter-bits 0` loads the drafter in bf16, as measured; the Metal default of 4 re-quantizes it. Thinking is switched off per request, not by a server flag:

```sh
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

### Mac speed and quality (M5 Ultra 256 GB, FITQ 4.00, one request at a time)

Engine `eac0408d`. Decode tok/s, thinking off, 512 output tokens per run (code prompt 1,269 tokens, prose prompt 1,364 tokens), no prompt cache, 1 warm-up plus 2 runs each, median reported.

| Mode | Code | Prose |
|---|---:|---:|
| Drafts off | 61.89 | 61.85 |
| Drafts on (DFlash2) | 86.75 | 90.24 |

Quality (FITQ 4.00): MMLU-Pro 63.0 ±4.71, GPQA 42.42 ±6.82, IFEval 79.0 ±5.62, with 2 answers cut off.

Quality method: MMLU-Pro 400 questions, GPQA Diamond 198 (public mirror), IFEval 200, thinking off, seed 42, answer limit 1024 tokens for MMLU-Pro and GPQA, 4096 for IFEval; a cut-off answer counts as wrong, and both cut-offs are in GPQA.

oMLX runs this model faster on the same Mac; this section shows the same recipe running on every hardware class. Method and run facts: [`receipts/m5ultra-fitq-4p00-eac0408d-20261206/RESULTS.md`](receipts/m5ultra-fitq-4p00-eac0408d-20261206/RESULTS.md).

## Verify your setup (`aktor-verify`)

With the server running, open a second terminal in the same working folder. One command measures it and writes a sealed receipt (`receipt.json` plus a `receipt.png` card) into `./aktor-receipt-<date>-<id>/`. About 1 to 2 minutes, fully local, nothing is uploaded. Pick the manifest for the tier you serve (`aktor/qwen4-fitq-<bpw>bpw.aktor.json`):

```sh
# 4.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-4.00bpw.aktor.json \
  --engine-version b2e11b03e --weights Qwen4-35B-A3B-FITQ-4.00bpw/model.fitq --yes

# 5.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-5.00bpw.aktor.json \
  --engine-version b2e11b03e --weights Qwen4-35B-A3B-FITQ-5.00bpw/model.fitq --yes

# 6.00 bpw
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./Qwen4-TensorFold-FITQ/aktor/qwen4-fitq-6.00bpw.aktor.json \
  --engine-version b2e11b03e --weights Qwen4-35B-A3B-FITQ-6.00bpw/model.fitq --yes
```

The card shows decode tok/s (1 request, greedy, code and prose), cold 8K prefill and time to first token, peak VRAM (peak system memory on DGX Spark), 8 sanity checks and the weights check: `--weights` takes the path to the `model.fitq` file the server loaded, hashes it and says `verified` when it matches the Models table above (`declared` otherwise). The manifests send `enable_thinking: false`. Exit code `0` means all good, `2` a sanity check failed, `3` below the recipe's expected range, `1` a tool error. Expected ranges and reference values exist only in the 4.00 bpw manifest, for DGX Spark (GB10); an RTX card and the other tiers have none yet, so there the run reports its numbers without a range check. A 5.00 bpw run prints no expected range yet. Receipts are self-reported: the SHA-256 seal shows the file was not edited after the run. No `uv`? See the [aktor-verify README](https://github.com/aktor-lab/aktor-verify) for `pipx` and plain `venv`.

<img src="https://raw.githubusercontent.com/aktor-lab/aktor-verify/v0.1.6/docs/sample-card.png" alt="aktor-verify sample card" width="360">

Sample card (from a Basalt run on an RTX 5090, to show the layout).

## Engine notes

- The receipts above were measured on TensorFold `e8d655b3` (internal runs) and on `dd2cfe0a` (drafter A/B rows and the [5.00 bpw strict-parity run](receipts/fitq-5p00-strict-parity-dd2cfe0a-20261205/README.md)). `dd2cfe0a` is `e8d655b3` plus DFlash2 verify-graph buckets; it reproduced all 192 parity requests (15,360 greedy integer token IDs) of its parent on both GB10 hosts.
- The active pin `b2e11b03e` (`b2e11b03e8e367a04ccc52b1cc8335f7b0685092`) lands 4 commits atop previous pin `79c3dcb57`: fused plain8 `hc_up` + `hc_dense_mix_d2048` and exact-MMA N=4 inject tail prefill (`+9.74%` 4K / `+12.50%` 32K on GB10; `+2.39%` 4K / `+2.31%` 16K on stock RTX PRO 4500), `c=1` confidence-pruned DFlash2 tree verify enabled on `sm_121` (`152.01 tok/s` `code` `+8.32%` / `+5.94%` `c=1` mean on GB10), and pure-Zig `sm_121`-gated `c>=2` adaptive decode calibration (`+2.71%` `c=4` 4/4 ABOVE, `+1.77%` `c=8`), with `640/640` `KL=0.0` parity on both arches, `17/17` Zig tests, and `0` new `ptxas` spills ([release receipt](receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md)).
- The previous pin `79c3dcb57` (`79c3dcb57a4f1db4420d2a07064074e9aa671ddf`) landed 6 commits atop previous pin `cabb6ad1`: dual-arch `fn_attn_fused8` prefill (`+11.14%` 4K / `+8.95%` 16K on stock RTX PRO 4500 32 GB; `+4.39%` 4K / `+4.28%` 16K on GB10 `2,200 MHz` cap `stock: false`), Phase 1 `sm_120` Cold-Expert Offload (upgrading 16 GB Blackwell to `128K` default + DFlash2 `175.6 tok/s` code, `64K` `191.5 tok/s`, `256K` `168.1 tok/s` + `256K` NIAH PASS, requiring `>= 32 GB` system RAM + `TF_FLASHNEXT_PLE_HOLD=mapped`; `rtx-16gb-no-offload` preserved for 16 GB RAM hosts), and opt-in Tier-2 B2 GDN `fp8_scaled + FP32_MASK=32767` (strictly OFF by default; `1.56×` smaller state, B2 KL PASS 4/4) ([release receipt](receipts/blackwell-fitq-rc-79c3dcb57-offload-fused8-fp8s-20261209/README.md), [16 GB offload receipt](receipts/rtx5060ti-16gb-fitq-3p00-offload-dflash2-20261209/README.md)).
- The previous pin `cabb6ad1` (`cabb6ad1ec66ba842115a54a1b49deb089934205`) tunes the host-only `TF_DFLASH2_SUFFIX=1` matcher in `zig/src/families/flashnext/drafts.zig` (`WAYS=16`, `DEFAULT_MIN_MATCH=6`, `DEFAULT_MAX_MATCH=128`, 5-bucket `>=48` prior `q=0.985`, zero CUDA kernel edits, `9/9` unit tests PASS) atop `ce031fa2`. Verified on DGX Spark GB10 (`sm_121`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, `stock: false`) with `0/2,024` greedy mismatches × `7` arms (`KL=0.0`), Tier-2 exact PASS, `0%` OFF-path overhead (`+0.51%` all), `+20.43%` `structured_json_repeat` (`635.50 tok/s`, `+5.24%` vs `ce031fa2` ON), `+13.18%` `structured`, `+15.57%` `code_edit_rename` (`556.20 tok/s`), and `+1.18%` `cold_conv` recovery vs `ce031fa2` ON ([receipt](receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md)).
- The previous pin `ce031fa2` (`ce031fa2f7de1328e130b5156f2ced8bc6040b49`) adds native FITQ `--vision` support (`sm_120` + `sm_121`) atop `526fd92a` (single & multi-image HTTP 200, plain & DFlash2 byte-identical `1.72x`–`1.98x` faster, `640/640` `KL=0.0` text parity, `262,144` live auto-window headroom; [receipt](receipts/blackwell-fitq-vision-ce031fa2f-dualarch-20261209/README.md)).
- The previous pin `526fd92a` (`526fd92a0de4b7255b836afa64086a6c57b8e934`) generalizes the BF16 GDN prefill pipeline (`fn_gdn_chain_tpr_short_kh_bf16`) to `sm_120 >= 64 SMs` atop `34263ee0`. Qualified on RTX PRO 6000 (`sm_120`, 188 SMs, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`) with `4K` prefill `26,230.1 tok/s` (`-12.50%` TTFT / `+14.29%`), `32K` prefill `24,730.3 tok/s` (`-10.24%` TTFT / `+11.41%`), `128K` retrieval `5.27 s` (`-10.6%` wall), `640/640` exact parity (`KL=0.0`), `512/512` `c=64` soak (`1,115.28 tok/s`), `0` graph failures, and `0` spills / `0 B` stack across `16` touched kernels; 48-SM DGX Spark (`sm_121`) stays on the exact unchanged `fn_gdn_chain_tpr_short_kh48_bf16` kernel from `34263ee0`, and 82-SM RTX PRO 4500 (`sm_120`, stock `200 W`) was pre-verified on this kernel (`-6.33%` 4K / `-6.30%` 16K TTFT, `640/640` `KL=0`); see [Release gate](#release-gate).
- The previous pin `34263ee0` (`34263ee0df731adf1b172e9b8a43bce0558c22b0`) lands 10 commits atop `0eb16f75`, including external contributions by `@Droptops` (PRs #1–#3: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, and lossless per-stream adaptive 2-band DFlash2 drafter LM head), strict `sms > 112` `sm_120` gating (`policy=rowcost, skip_ingest=true, plain_streams=9` on RTX PRO 6000 & RTX 5090; `policy=legacy, skip_ingest=false, plain_streams=5` on 82-SM RTX PRO 4500 & 48-SM DGX Spark GB10), and opt-in default-OFF `TF_DFLASH2_SUFFIX=1` and `TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled`. Qualified across RTX PRO 6000, DGX Spark GB10, RTX PRO 4500, and RTX 5090 with exact greedy parity (`KL=0.0`), `0` spills / `0 B` stack across `102` kernels on both `sm_120a` and `sm_121`, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `0eb16f75` (`0eb16f752215f218d00e99f0331338bca3db3573`) was dual-arch release-qualified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`, vs `376c1fd8`) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 0,2200`, not stock clocks, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`, vs `ff17165d`), passing exact greedy parity (`640/640`, `KL=0.0`), `0` new spills in static `ptxas -v` audits (`584` `sm_120` / `586` `sm_121a` kernels), and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `ff17165d` (`ff17165dc2829e69693213fa4d0cb9b84dcba0fa`) was dual-arch release-qualified on RTX PRO 6000 (`sm_120`, stock `600 W / 3,090 MHz`, `4.00` bpw + pinned `DFlash2-FITQ-6.00bpw`) and DGX Spark GB10 (`sm_121a`, `2,200 MHz` GPU clock limit `nvidia-smi -lgc 300,2200`, not stock clocks; Stage 1 `4.00` bpw + Stages 2–4 `5.00` bpw `33846eb9` + pinned `DFlash2-FITQ-6.00bpw`), passing exact greedy parity with `0` mismatches, `0` spills in static `ptxas -v` audits, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `376c1fd8` (`376c1fd8d36224edcb0d0465d6f608fb21c42d81`) stacks B11 (`c=1` HC fusion + MoE `u1` inline rotations + fused `.qwen4_moe` router) on `251bf834`. Both `sm_120` (RTX PRO 6000, stock `600 W / 3,090 MHz`, `4.00` & `6.00` bpw) and `sm_121a` (DGX Spark GB10, `2,200 MHz` GPU clock limit, `4.00` bpw `out-r4096` + `DFlash2-FITQ-6.00bpw`) passed exact greedy parity with `0` mismatches, `0` new `ptxas -v` spills, and `0` graph failures; see [Release gate](#release-gate).
- The previous pin `251bf834` (`251bf834c841c1e06e90e930e3c2c1438dc12add`) stacks B10 (64-lane `round_streams`/`attn_lanes`/`PleLanes` + `vm10MaxRows=64`, VRAM-fitted multi-stream prefill chunk up to `8192`, DFlash2 default `plain_streams=5`) and B8 (48 KiB `promptCompact direct_w3` prefill on 99 KiB Blackwell GPUs) on `b17dea4a`. Both `sm_120` and `sm_121a` passed exact greedy parity with `0` mismatches, `0` new `ptxas -v` spills, and `0` graph failures.
- The previous pin `b17dea4a` (`b17dea4a8c864fee67eb439b9e57243137a7bea6`) stacks two optimizations on `0892d1ae`: B5 batched GDN 64-lane `LanesP` staging (`b9b3ce2b`) and B6 `qmmf` `sm_120` narrow8/half32 retiling, grouped shared gate+up, and side-stream HC inject overlap (`b17dea4a`). Both `sm_120` and `sm_121a` passed exact greedy parity with `0` mismatches and `0` graph failures.
- The previous pin `0892d1ae` is the `qwen4-fitq` branch head `eac0408d` plus two commits, `15cae87e` and `0892d1ae`, the QSA parity fix. Its 400-token strict panels are preserved under [Release gate](#release-gate).
- The previous pin `76055ac6` was `dd2cfe0a` plus one loader change: a pack loads without `fitq_stats.json` (a present copy is still checked for size and SHA-256; any other missing file is still refused). No CUDA changes. Against `dd2cfe0a` it gave identical greedy token IDs (8/8 prompts at c=1 and c=8, plain and DFlash2) and unchanged plain c=1 decode on DGX Spark (54.70 vs 54.60 tok/s) and RTX PRO 4500 (121.56 vs 122.47 tok/s), and it launched the README command from a pure Hugging Face download where `dd2cfe0a` refuses ([GB10 receipt](receipts/fitq-optional-stats-gb10-n2-20261205/README.md) · [RTX PRO 4500 receipt](receipts/fitq-optional-stats-rtxpro4500-sm120-20261205/README.md)).
- Exact parity: on every tier, DFlash2 output equals plain greedy output, and c=6/c=8 concurrent output equals solo output.
- All DGX Spark runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured. All runs ran under a memory guard (2.5 GiB soft / 1.0 GiB hard floor), with zero guard trips.

## Repository layout

- [`RESULTS.md`](RESULTS.md): consolidated result tables.
- [`receipts/`](receipts/): per-item server receipts with raw JSON, harness scripts and logs.
- [`ENGINE_PIN.json`](ENGINE_PIN.json): pinned engine commit, the `xgrammar` tag and commit for the grammar library, and artifact digests. Its binary SHA-256 values identify the binaries the release gates ran; they are not a check for your own build. Engine builds are not bit-reproducible (the binary embeds build paths), so a fresh build's binary hash will not match the pin's hash; check the source commit instead, then run the token check or aktor-verify.
- [`hf-model-cards/`](hf-model-cards/): the Hugging Face model cards for the six `aktor-lab` repos.
- [`assets/`](assets/): preview banner (rendered by [`scripts/render_preview_banner.py`](scripts/render_preview_banner.py)) and the vendored OFL Space Grotesk fonts.
- [`configs/`](configs/): per-card launch presets ([`presets/`](configs/presets/)), card classes and pack download status.
- [`scripts/install.sh`](scripts/install.sh), [`tools/start.sh`](tools/start.sh), [`tools/verify.sh`](tools/verify.sh): installer, launcher and benchmark step. [`tools/token_check.py`](tools/token_check.py): greedy token-ID comparison between two runs of a server.

## Credits & license

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of these quantizations, recipes, receipts and the TensorFold Qwen4 FITQ engine work.

- Recipes, model cards and quantized weights: **Apache-2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Drafter source: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (its publisher states no licence; checked 2026-12-06).
- FITQ format and converter by Morrowmake, https://github.com/Morrowmake/fitq
- Engine: [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). FITQ support in the engine builds on Morrowmake's FITQ patch series (see the NOTICE file in the recipes repo). The Qwen4 work on top, the branch [`aktor-lab/TensorFold@qwen4-fitq`](https://github.com/aktor-lab/TensorFold/tree/qwen4-fitq), is by **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, credited equally, with external contributions by **`@Droptops`** (PRs #1–#3 landed in `34263ee0`: k=256 BF16 HCN upmix & `(8192, 256)` QMMF prompt, zero-spin BF16 HC kernels, and lossless 2-band DFlash2 drafter LM head).
- Banner typeface: [Space Grotesk](https://github.com/floriankarsten/space-grotesk), SIL OFL 1.1 ([`assets/fonts/SpaceGrotesk-OFL.txt`](assets/fonts/SpaceGrotesk-OFL.txt)).
