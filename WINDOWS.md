# Windows 11 (native) support

Native Windows 11 build of the Qwen4 FITQ recipes: PowerShell installer/launcher/verifier,
Zig 0.17.0 + CUDA 13.x + MSVC toolchain, and a small patch series against the pinned TensorFold
engine. No WSL, no containers, no Linux binaries.

Developed and measured on: Windows 11 Pro (build 26300), RTX PRO 6000 Blackwell Workstation Edition
(`sm_120`, 96 GB, driver 621.14), CUDA 13.5 (V13.5.37), Visual Studio 2026 Community MSVC 19.51
(`VC\Tools\MSVC\14.51.36231`), output `tensorfold-native.exe` (108,862,464 B) + `tfgrammar.dll`
(2,848,256 B) from the pinned engine `b2e11b03e` via `patches/windows/0001-tensorfold-windows-cuda13-msvc.patch`.

## Quick start

Prerequisites (installed by you, admin rights — the scripts never elevate):

- Windows 11 x64, NVIDIA driver for Blackwell (CUDA 13.5 needs driver ≥ 580)
- CUDA 13.x toolkit (13.5 on the reference machine)
- Visual Studio 2022/2026 (or Build Tools) with **Desktop development with C++** — `nvcc` on Windows
  invokes `cl.exe` as its C++20 preprocessor (`-E`) when building `-fatbin` kernel images, so MSVC is
  required for the build, not just detected
- Git for Windows, Python 3.11+ on `PATH` as `python`, and `curl.exe` (inbox since Windows 10
  1803+; `install.ps1` uses it for the pack, Zig and the aktor-verify wheel)

```powershell
git clone https://github.com/aktor-lab/Qwen4-TensorFold-FITQ
cd Qwen4-TensorFold-FITQ
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Preset rtx-pro-6000-5bpw   # checks machine, builds engine + tfgrammar.dll, downloads + verifies pack & drafter (explicit preset: bare install auto-detects to rtx-pro-6000/4.00bpw, but bare start defaults to rtx-pro-6000-5bpw)
.\tools\start.ps1                                                 # starts the default preset (rtx-pro-6000-5bpw; auto-detect only with -Preset auto) on http://127.0.0.1:8080/v1
.\tools\verify.ps1                                                # optional, second shell: aktor-verify receipt
```

`install.ps1` mirrors `install.sh` flag-for-flag (`-Preset`, `-DryRun`, `-SkipEngine`, `-NoGrammar`,
`-EngineBin` + `-AllowUnpinnedEngine`, `-Nvcc`, `-Zig`, `-ToolchainDir`, `-NoFetchZig`, `-Gpu`,
`-IgnoreCardCheck`, `-Xgrammar`, `-AktorVerifyWheel`, `-EngineDir`, `-WeightsDir`, `-Model`,
`-Venv`, `-SkipWeights`, `-SkipAktorVerify`, `-ListPresets`; `FITQ_*` env vars work the same).
Zig 0.17.0 is fetched when missing as the official `zig-x86_64-windows-0.17.0.zip`
(SHA-256 `b5663f69…`, from ziglang.org's index) into `.\engine\toolchain`. Extra engine flags for
`start.ps1` (the `start.sh` `--` tail): `-ExtraArgs '--kv-cache','bf16'` from any shell, or — in an
interactive PowerShell session — everything after `--`. Dry-run tests: `tests\windows_dry_run_test.ps1`.

### Local defaults on this machine (diverge from upstream)

These are machine-local customisations layered on the port, not upstream behaviour; the bash tools
still default to auto-detection on port 8000:

- `start.ps1` defaults to preset `rtx-pro-6000-5bpw` (not card auto-detection; pass `-Preset auto`
  for that) bound to `127.0.0.1:8080` for Tailscale Serve, with default `--allowed-host` entries for
  `cyrag-pc` / its tailnet name and IPs. Bare `verify.ps1` uses the same preset and port defaults.
- The `rtx-pro-6000-5bpw` preset sets `serve_name = "qwen4-35b-a3b"`: the preset entry is the single
  source for the served model id (aktor-verify's `model_aliases` are only case-insensitive
  disambiguation hints for multi-model servers, so no manifest entry needs to stay in sync).
- Default serving passes `--max-tokens 262144` (capped at a smaller pinned preset `--context`);
  the engine clamps that server default to the room left in the actually-resolved window for
  requests that omit `max_tokens`, and an explicit `--max-tokens` after `--` wins.
- Both `windows-11-cuda-13.5` branches are local-only (no upstream): `main` tracks `origin/main`
  here, and the `engine\TensorFold` branch is one commit on top of `origin/qwen4-fitq`; rebase each
  explicitly after fetching (see *Pulling upstream updates*).

### Pulling upstream updates & rebuilding

Both `windows-11-cuda-13.5` branches are local-only (no upstream). `main` tracks `origin/main` in the
recipes repo; the `engine\TensorFold` branch is one commit on top of `origin/qwen4-fitq`. Fetch and
rebase each explicitly:

1. **Pull recipes repo updates (new presets / new `ENGINE_PIN.json`) & rebuild pinned:**
   ```powershell
   git switch main
   git pull                                                              # updates main from origin/main
   git switch windows-11-cuda-13.5
   git rebase main                                                       # replays the Windows commits on the new main
   git -C .\engine\TensorFold fetch origin                               # fetches origin/qwen4-fitq
   git -C .\engine\TensorFold rebase origin/qwen4-fitq                   # replays the Windows commit onto it
   powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Preset rtx-pro-6000-5bpw -SkipWeights -SkipAktorVerify
   ```
   When `engine\TensorFold`'s committed `HEAD` equals `<pinned commit> + pinned Windows patch`,
   `install.ps1` verifies it byte-for-byte via a scratch index, stays on your branch (without
   detaching), rebuilds `tensorfold-native.exe` + `tfgrammar.dll`, and writes a valid pinned stamp.
   If `ENGINE_PIN.json` bumped and rebasing `engine\TensorFold` changed patch context lines, refresh
   the patch and pin hash:
   ```powershell
   git -C .\engine\TensorFold diff <NEW_PIN_COMMIT>..HEAD --output=..\..\patches\windows\0001-tensorfold-windows-cuda13-msvc.patch
   (Get-FileHash .\patches\windows\0001-tensorfold-windows-cuda13-msvc.patch -Algorithm SHA256).Hash.ToLowerInvariant()
   # update engine.windows.patches in ENGINE_PIN.json with the new SHA-256
   ```
2. **Pull newer upstream TensorFold engine commits ahead of `ENGINE_PIN.json` & rebuild:**
   ```powershell
   git -C .\engine\TensorFold fetch origin                               # fetches the newer origin/qwen4-fitq
   git -C .\engine\TensorFold rebase origin/qwen4-fitq                   # replays windows-11-cuda-13.5 onto it
   powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -Preset rtx-pro-6000-5bpw -AllowUnpinnedEngine -SkipWeights -SkipAktorVerify
   .\tools\start.ps1 -Preset rtx-pro-6000-5bpw -AllowUnpinnedEngine
   ```
   `-AllowUnpinnedEngine` builds the checked-out `engine\TensorFold` branch directly with the MSVC +
   CUDA 13.x toolchain without detaching `HEAD`, and removes any stale pinned `.fitq-engine-stamp` so
   `start.ps1` honestly reflects an unpinned build. On non-shallow engine checkouts, `install.ps1`
   never passes `--depth 1` to `git fetch`, preserving full rebase history.

## What a straight port would have broken, and what replaced it

| Linux mechanism | Why it does not port | Windows replacement (implemented) |
|---|---|---|
| `install.sh`/`start.sh`/`verify.sh`, `sha256sum`, `stat`, `df`, `uname`, `python3` | bash/coreutils/POSIX names | `.ps1` ports; `Get-FileHash` (with the same size+mtime SHA cache), `DriveInfo`/`Get-PSDrive` for free space, CIM for RAM, `python` |
| `eval "$(fitq_presets.py resolve …)"` | shell assignments | `fitq_presets.py --format json` (`resolve`/`detect`/`pack`); bash `emit` output unchanged |
| `/usr/local/cuda/bin/nvcc`, `zig-*-linux-*.tar.xz` | paths/tarballs don't exist | `$CUDA_PATH\bin`, `…\CUDA\v13.*\bin` (newest first), then `PATH`; pinned Windows Zig zip, `Expand-Archive` |
| bare `nvcc` | `fatal: Cannot find compiler 'cl.exe' in PATH` (measured) | `vswhere` → `VsDevCmd.bat` environment imported by capturing `set` from a child `cmd` (see trap below), before every `zig build` |
| `libtfgrammar.so`, `LD_LIBRARY_PATH` | PE/DLL search rules differ | `tfgrammar.dll` in `out\native\lib` (engine finds `../lib`, its own folder, then `PATH`); the exe folder is in the standard DLL search path, so the common case needs no environment at all |
| `std.posix.mmap(ANONYMOUS)` for the 20.8 GB PLE table | no anonymous mmap; `std.posix` mmap/munmap have no UCRT symbols | `VirtualAlloc`/`VirtualFree` behind `anonymous()`/`releaseAnonymous()` in `cuda_ple_fitq.zig`; shm hold already had a non-Linux fallback (`SharedNone` → anonymous copy) |
| `std.os.linux.pread/clock_gettime`, `std.c.open/clock_gettime`, `std.DynLib.open("libcuda.so.1")`, `getauxval` | Linux-only decls fail Windows compilation (each measured as a build error) | `sys.c`/`sys.DynLib`/`sys.cuda_driver` (`nvcuda.dll`), `ReadFile`+`OVERLAPPED` positional reads, `GetProcessTimes` process-CPU clock in `win_clock.zig` — all routed through the engine's existing `platform/sys.zig` seam |
| `fn_int4.cu` explicit instantiations | EDG tolerates missing `__restrict__` with a GCC host; via MSVC's `__declspec(__global__)` path it does not ("no instance matches") | instantiations carry the same `__restrict__` as the definitions (no codegen change on Linux) |
| `/dev/shm` TP mailbox region | multi-process shared mmap + CUDA IPC design | refuses cleanly (`SharedMemoryUnavailable`) on Windows; TP2 is out of scope — every preset in this repo is single-GPU and never maps a region |
| `.venv/bin/python`, `bin/aktor-verify`, `.exe`-less names | venv layout differs | `Scripts\python.exe`, `Scripts\aktor-verify.exe`, `tensorfold-native.exe` |

Measured trap, worth knowing if you hand-run the build: `VsDevCmd.bat && set PATH=%DIR%;%PATH% && zig …`
on one `cmd /c` line expands `%PATH%` **before** VsDevCmd runs, clobbering the MSVC entries it just
added — every nvcc fatbin then fails with "Cannot find compiler cl.exe". `install.ps1` imports the
environment from a child `cmd`'s `set` output instead; call the full `zig.exe` path and never rebuild
`PATH` by string surgery in the same line.

Engine patch summary (`0001`, 19 files, +313/−68): the `__restrict__` instantiations above; `sys.*`
routing in `cuda_fitq_pipe`, `cuda_tp2_xchg`, `cuda_load_ahead`, `cuda_lanes_dflash/verify`,
`xpu_engine`, `cuda/arena` (VMM lib), `fabric/tp/mailbox_abi` (driver lib + gated region);
`VirtualAlloc(MEM_RESERVE | MEM_COMMIT)` demand-zero PLE anonymous memory in a single call
(avoiding ~2,600 per-piece VAD-lock acquisitions across 16 copy workers and failing fast on low
commit charge); per-worker and upload-pipe independent `FILE_OBJECT` handles via
`ReOpenFile(..., FILE_FLAG_SEQUENTIAL_SCAN)` (`win_c.reopenReadSequential` + `preadHandle`) so
concurrent PLE copy threads and the main FITQ upload thread never serialize on Windows' synchronous
`FILE_OBJECT->Lock`; `checkpoint.releaseExceptCache` skipping `SetProcessWorkingSetSize(-1, -1)`
when `keep.len > 0` so Windows does not evict the 20.8 GB PLE mapping right before
`cuMemHostRegister_v2` or under `PLE_HOLD=mapped`; `runtime_sha256` auxval behind a comptime Linux
guard with its startup assertion restored; `direct_io` keeps Windows on buffered reads
(`FILE_FLAG_NO_BUFFERING` cannot be cleared on a live handle and refuses a partial-sector tail,
which every pack has); `win_c` sets `_O_NOINHERIT` and refuses an append descriptor past its
tracking table; `win_lock` uses a kernel `SRWLOCK`, reuses `win_c.wide` (matching `/tmp`
translation), and falls back to a `%TEMP%` lock file keyed by the folder's own identity (volume
serial + file index, path as fallback) only on read-only/access-denied errors; `WinDynLib.open`
answers `--confidential`'s loader policy; `win_c`/`win_clock` process-CPU clock (passing non-null
`FILETIME` outputs to `GetProcessTimes` and setting `_errno()` on failure); and `cuda_ple_fitq_test` releasing anonymous memory via
`releaseAnonymous`. No CUDA kernel logic, launch bounds, or flags changed — `ptxas` still sees
identical input, so register/spill audits carry over.

## Performance: first-principles differences vs the Linux receipts

The device side is the same machine. What can differ is everything around it:

1. **SASS is identical in principle.** nvcc 13.5 compiles the same `.cu` sources to the same PTX and
   `ptxas` (same `-gencode=arch=compute_120,code=sm_120` for FITQ kernels, and `compute_120a`/`sm_120a`
   only for `.arch_specific` kernels like `ck_experts`/`hy4_index_paged`, same flags) regardless of host OS.
   Because TensorFold builds `-fatbin` device images only, MSVC (`cl.exe`) runs strictly as a C++20
   preprocessor (`-E /Zc:preprocessor`) — zero MSVC host codegen exists in `tensorfold-native.exe` or
   `tfgrammar.dll`. Kernel time — which is most of decode — is therefore not expected to systematically
   differ; compare `ptxas -v` spill/stack audits if in doubt.
2. **Host dispatch: WDDM vs the Linux driver.** Under the Windows display driver the GPU runs WDDM
   (the TCC model does not apply to a display-attached RTX PRO card): the OS scheduler preempts and
   batches submissions, adding per-launch latency versus the Linux kernel driver. How much that
   costs depends on launch *count*, not kernel time. TensorFold's decode runs under CUDA graphs
   (one submission per round), which amortizes submission to ~nothing; ungraphed eager paths
   (some prefill chunks, cold captures, and the `rtx-16gb*` Phase 1 expert-offload presets — which
   disable trunk CUDA graphs and pin ~12.24 GiB via `cuMemHostAlloc`) pay it per launch. Expect:
   graph-captured decode (the receipt regimes) near parity, latency-sensitive c=1 cold paths and
   ungraphed offload presets more sensitive to WDDM latency. Measure with `token_check.py` wall times
   and `aktor-verify`, not by assumption.
3. **VRAM accounting is softer on WDDM.** Unused VRAM can page to system memory instead of failing,
   so an over-committed auto-window would not OOM — it would silently crawl. The desktop compositor
   also reserves VRAM that a headless Linux receipt does not. The presets keep their
   `TENSORFOLD_MEMORY_RESERVE_GIB` reserve for exactly this; do not lower it on Windows to chase a
   bigger window without a needle/soak check.
4. **Clocks and power.** Windows defaults to driver-managed performance states; locking clocks
   (`nvidia-smi -lgc`) needs elevation. Until you lock them (elevated shell) or confirm boost
   behaviour, report `stock: true` only if clocks were actually unmanipulated — same disclosure
   rule as the Linux receipts.
5. **Host memory: page cache vs standby list.** `TF_FLASHNEXT_PLE_HOLD=mapped` keeps the 20.8 GB
   PLE table in OS cache on Linux. On Windows the engine's file-backed reads ride the standby
   list, which is trimmed more aggressively under memory pressure from other desktop workloads;
   the `anon` hold (private committed pages, `VirtualAlloc`) has the opposite profile. With
   ≥48 GiB RAM neither matters much; on 32 GiB hosts prefer `mapped` and watch load times.
6. **Cold start: NTFS + Defender.** A fresh 40 GB `model.fitq` write is real-time-scanned file by
   file and the 108 MB exe / DLLs on first launch. Add the `weights\` and `engine\` folders to
   Defender exclusions (manually — the installer changes no settings) if first-load times sag.
7. **Paths.** Zig cache paths are hashed and short, but nvcc command lines carry `-I` and `-MF`
   paths: keep the checkout root short (this checkout root is 46 chars). On deeper roots,
   enable long paths (`LongPathsEnabled=1`) or junction the folder to a short path.
8. **Timer and sleep granularity.** The engine's Windows clock already uses
   `QueryPerformanceCounter` and high-resolution waitable timers, so the classic 15.6 ms tick
   rounding does not apply to its pacing loops; HTTP streaming over Winsock loopback is orders of
   magnitude below token rates. Neither needs a porting workaround.
9. **DLL surface.** The exe imports only inbox UCRT/KERNEL32/ADVAPI32/WS2_32/CRYPT32/ntdll and loads
   `nvcuda.dll` dynamically; `tfgrammar.dll` imports UCRT/KERNEL32 (libc++ is statically linked by
   Zig). No VC++ redistributable, no cudart DLL to redistribute.

## Performance self-review (first principles)

Where the time actually goes, in order: (1) GPU kernel execution — memory-bandwidth-bound decode
kernels, milliseconds per token; (2) host submission — CUDA-graph launches per round, microseconds;
(3) weight load — disk → pinned staging ring → H2D copies, once per startup; (4) host-side gathers
and HTTP — CPU memcpy and loopback sockets, far below token rates. The port was audited against
that order: an optimization only matters if it touches (1)–(3), and each candidate below is judged
by measured cost on this machine, not by analogy to Linux.

| Component | Linux | Windows port | Verdict |
|---|---|---|---|
| Kernel SASS | nvcc 13.x → `sm_120` (`sm_120a` for `.arch_specific`) fatbins | nvcc 13.5, same flags; `cl.exe` runs only as C++20 preprocessor (`-E`) | **Parity by construction.** Sampled fatbins from this build (`fitq_dec` 211 functions, `qmmf` 142, `flashnext_hc` 68): `host = windows` ELF containers, max 255 REG, small single-digit % of functions with any stack frame (local arrays, as on Linux). Full `ptxas -v` spill audit remains part of the serve gate (method as in receipts); the only variable vs Linux gates is the CUDA minor version itself. |
| Host codegen | Zig/LLVM | Zig/LLVM identical (`cl.exe` emits no host objects for `-fatbin`) | **Parity.** Zig is the compiler for all host code on both OSes (`tensorfold-native.exe` and `tfgrammar.dll`); MSVC's role is strictly nvcc's `-E` preprocessing step. Grammar (`tfgrammar.dll`) is built by Zig's clang/libc++ exactly as on Linux — building it with `cl` would add a CMake/xgrammar MSVC project for zero measurable gain on a once-per-request mask computation. |
| Optimization level | `-Doptimize=safe` (ReleaseSafe server) | same | **Parity deliberately kept.** ReleaseFast might shave host dispatch, but changing it would break comparability with every Linux receipt; it is not a Windows-specific optimization. |
| Graph submission | Linux driver | WDDM driver (confirmed on this machine: `Driver Model: WDDM`) | **Small, bounded cost.** Submission latency is higher, but decode submits one graph per round, so the delta is amortized over milliseconds of GPU work. Exposure is cold/eager paths (first capture, some prefill chunks, `rtx-16gb*` ungraphed offload) and tail-latency jitter from desktop preemption — see Limits. `TF_CUDA_SCHED=spin` and HAGS A/B below can measure the remaining sync/submission delta. |
| Timers | vDSO `clock_gettime` | `QueryPerformanceCounter` via `win_clock` | **Measured parity; a "fix" was rejected.** QPC-only ≈ 14.8 ns/call, QPC+QPF ≈ 16.0 ns/call on this machine (20M-call loops) — `QueryPerformanceFrequency` is kernel-cached, so re-querying it costs ~1 ns. All hot-path uses are either env-gated logs (`TF_FLASHNEXT_DEPTH_LOG=2`), load-time staging timestamps, or `std.Io.Clock` (Zig's own QPC path). No change made. |
| PLE table hold | `mmap` anonymous + `MADV_HUGEPAGE`, or `/dev/shm` shared | `VirtualAlloc(MEM_RESERVE \| MEM_COMMIT)` once (demand-zero); copied via per-worker `ReOpenFile(FILE_FLAG_SEQUENTIAL_SCAN)` handles; `releaseExceptCache` skips `EmptyWorkingSet` when `keep.len > 0`; shm falls back to anonymous | **Parity except huge pages** (ranked below). Single reservation+commit avoids ~2,600 per-piece VAD lock acquisitions across 16 workers and fails fast on low commit charge; 4 KiB pages, not 2 MiB. |
| Load IO | `pread` into pinned ring, page-cache reads | `ReadFile`+`OVERLAPPED` positional reads over independent `ReOpenFile(FILE_FLAG_SEQUENTIAL_SCAN)` handles (`win_c.preadHandle`); Windows reads through the page cache because `FILE_FLAG_NO_BUFFERING` cannot be cleared on a live handle and refuses a partial-sector tail | **Parity.** Independent `FILE_OBJECT` handles remove Windows synchronous `FILE_OBJECT->Lock` serialization between the upload pipe and the 16 PLE workers. Cold-load speed is disk + Defender bound on both OSes (exclusion note above). |
| Pinned transfers | `cuMemHostAlloc` PORTABLE | same driver API, same flags | **Parity.** PORTABLE pinned memory is non-pageable on WDDM too. |
| HTTP / threading | epoll-class std server, native threads | Winsock std server, native threads; engine already uses high-resolution waitable timers (no 15.6 ms tick rounding) | **Parity at token rates.** Loopback streaming at ≤ ~1,600 tok/s is three orders below either stack's capacity. |
| Launcher/installer overhead | bash + `sha256sum` coreutils | PowerShell + .NET `Get-FileHash` (mtime-cached), CIM RAM query | Startup-only costs (~0.1–1 s, SHA cache after first run). No decode-path presence. |

**Ranked remaining optimizations** (expected magnitude × evidence needed; none implemented blind):

1. **Large pages for the registered PLE table** — the one genuine Linux advantage left: THP backs the
   20.8 GB table with 2 MiB pages, which also reduces GPU TLB pressure when the card gathers n-gram
   rows from the registered mapping. Windows equivalent: `VirtualAlloc(MEM_LARGE_PAGES)` after
   enabling `SeLockMemoryPrivilege`, 4K fallback. Expected gain: 0% if device-ngram gather is
   bandwidth-bound (likely), a few % of *host-gather* time otherwise. Measure first (device-ngram
   on/off delta on Windows vs the Linux receipt deltas); implement only if the delta is real.
2. **`TF_CUDA_SCHED=spin` and HAGS on/off A/B** — host-GPU sync and submission latency under WDDM;
   affects eager launches, ungraphed offload presets, and c=1 tail latency more than graph-captured
   throughput. `cuda_schedule.zig` leaves the driver schedule untouched when `TF_CUDA_SCHED` is
   unset (the driver's own `auto`); `yield` (`CU_CTX_SCHED_YIELD`) is an explicit option. `TF_CUDA_SCHED=spin`
   trades 100% of one CPU core for lower wakeup latency and can be A/B tested with zero code changes.
   HAGS is a registry toggle requiring a reboot; the scripts deliberately do not touch it
   (no-system-settings rule).
3. **Power/driver state during measurement** — Balanced power plan + driver-managed clocks can
   masquerade as a "Windows slowdown". Record `nvidia-smi` clocks alongside any bench; lock clocks
   only from an elevated shell and disclose it, exactly as Linux receipts disclose `-lgc`.
4. **Cold-start only:** `CUDA_MODULE_LOADING` tuning, Defender exclusions, and
   `TENSORFOLD_FITQ_CHECK_THREADS` (for restart digest verification — see caveats). Each moves
   first-token/load time, none moves steady-state tok/s.

**Verdict (expectation, not a measurement):** within the parity constraints the receipts impose
(same SASS, same optimization level, same launcher env semantics), the review expects the port to
leave no measurable performance on the table that code under our control can reclaim. The
remaining deltas are driver-model properties (WDDM submission, soft VRAM accounting, clock policy)
to be measured and disclosed — not ported around. This paragraph is a prediction from the
first-principles review; an `aktor-verify` receipt for the default 5.00bpw preset now exists
locally (see *Measured on the reference machine*, exit 0 but no expected range set there), while
the Windows `token_check.py` gate is still pending, so the cross-platform performance verdict
remains an expectation, not a measurement.
Do not quote a Windows tok/s figure against a Linux receipt without naming both platforms.

## Limits of this port

- Single-GPU only: tensor-parallel (TP2) mailbox regions refuse on Windows (see table). All
  presets in `configs/presets/` are single-GPU.
- `sm_121` (DGX Spark GB10) presets are Linux-only in practice: GB10 systems do not run Windows.
- Receipts are not interchangeable: a Windows tok/s number must never be quoted against a Linux
  receipt (or vice versa) without naming both platforms. `aktor-verify` receipts record the
  platform in the sealed JSON.

### Platform caveats (documented, not emulated)

- **FITQ digest cache is non-persistent on Windows.** `digest_key.persistent` remains `false` on
  Windows, so server restarts re-verify the `model.fitq` payload using hardware SHA-NI (`x86_64`)
  rather than reusing `~/.cache/tensorfold/file-digests/v1` (`fitq-verified/` records). This is
  intentional: NTFS `ChangeTime` has ~15.6 ms clock granularity (so same-size in-place overwrites
  with restored `mtime` within one tick defeat tamper detection), and Windows denies
  `NtQueryInformationFile` on write-only handles and timestamp updates on read-only handles.
  Use `TENSORFOLD_FITQ_CHECK_THREADS` if you want to tune verification thread count on NVMe hosts.
- **Load read-ahead is off.** `cuda_load_ahead.start()` returns null unless the OS is Linux
  (`fadvise(WILLNEED)` is the mechanism). The load still reads the pack through `direct_io`/page
  cache over independent `ReOpenFile(FILE_FLAG_SEQUENTIAL_SCAN)` handles; on Windows a
  `PrefetchVirtualMemory` port of the same `Ahead` spans is a possible future optimization, not
  implemented here. Expect cold-load time to be disks + Defender bound; add the `weights\` and
  `engine\` folders to Defender exclusions if it sags.
- **Large pages are opt-in at the OS, not the engine.** The registered PLE table uses 4 KiB pages;
  the 2 MiB THP advantage on Linux has no automatic Windows equivalent. `MEM_LARGE_PAGES` requires
  `SeLockMemoryPrivilege` and an explicit allocation path; it is listed as a ranked optimization,
  not enabled by this patch.
- **No NVMe session/pager tier.** Any Linux-only session tier (e.g. `sessions/disk.zig` and the
  NVMe-backed recall paths) is outside this port; the Windows presets do not request it. Engine
  findings already present in the pinned Linux code are documented here rather than rewritten in
  the patch series, to keep the patch reviewable and the pin honest.
- **`--confidential` is refused on Windows.** `hardenWith` returns `error.Unsupported` before
  `load_policy.confine()` runs, because the Windows port has no core-limit/undumpable/ptrace
  equivalent. The loader policy is still answered by `WinDynLib.open` so the two platforms cannot
  drift; `tfgrammar.dll` and `nvcuda.dll` load normally without `--confidential`.
- **Access control is ACL-based, not mode-bit-based.** `fchmodat` succeeds and changes nothing
  (`win_c.fchmodat`), and `stat` reports synthesized mode bits. `install.ps1` therefore never
  relies on POSIX permissions; it creates folders and files with the user's default ACLs. A model
  folder made read-only for the user still serves: the directory lease falls back to a
  `%TEMP%` lock file keyed by the folder's identity (volume serial + file index), so every spelling
  or alias of that folder meets the same lock; the path bytes are only the fallback key. `%TEMP%`
  is per user, so the fallback serializes the processes of one Windows account (the normal case for
  a service or a single desktop user); a folder writable by the user keeps the in-folder lock file
  and is serialized across accounts.
- **Case-insensitive paths and reserved names.** NTFS is case-insensitive and reserves names such
  as `CON`, `NUL`, `AUX`; engine path handling follows Win32 APIs (`CreateFileW`), so a checkpoint
  name that collides after case-folding behaves as Windows defines it. None of the preset packs
  use such names.

## Measured on the reference machine

Filled in from the bring-up run (greedy `/v1/chat/completions` against a cold `--bench` server,
then `verify.ps1`; the Linux receipt protocol's `token_check.py` exact-ID gate is still pending):

| Check | Result |
|---|---|
| Engine build (CUDA 13.5 + MSVC 19.51, `sm_120`) | `tensorfold-native.exe` + `tfgrammar.dll` built; `--help` reports "RTX PRO 6000 Blackwell Workstation Edition 96 GiB (sm_120), Windows 11 (build 26300)"; `scripts\install.ps1 -SkipWeights -SkipAktorVerify -NoGrammar` verifies committed branch parity against `b2e11b03e`, rebuilds, and stamps it: exit 0 (stamp `2c17bd94…`, patch `db6bc6ed…`) |
| Live smoke test (5.00 bpw pack `547bafe7…` + FITQ-6 drafter, `rtx-pro-6000-5bpw`) | Boot + 20.8 GB PLE warm (1,398 ms on 16 threads) + CUDA register (838 ms) + DFlash2 (`policy=rowcost`, `262,144` window, `62.20 GiB` left, `16.5 GiB` device prompt cache, `structures: true`): `/v1/models` 200 + greedy `/v1/chat/completions` OK |
| `aktor-verify` (5.00 bpw manifest, default `rtx-pro-6000-5bpw` preset) | Exit 0 on 2026-12-10: sanity 8/8, weights verified, served id `qwen4-35b-a3b`, engine `b2e11b03` (local receipt `aktor-receipt-2026-12-10-e2ce577e`, gitignored and not committed under `receipts/`; the 5.00bpw manifest sets no expected range, so `expected.status` is `not set` — a sanity pass, not a tok/s range gate. The sealed recipe still lists the since-removed lowercase alias; a rerun regenerates that recipe SHA) |
