# TensorFold Engine Pointers

Engine modifications live in the public fork rather than inside this recipes repo:

- **Fork repository:** [`aktor-lab/TensorFold`](https://github.com/aktor-lab/TensorFold)
- **Active branch:** `qwen4-fitq`, pinned at `b2e11b03e8e367a04ccc52b1cc8335f7b0685092` ([`ENGINE_PIN.json`](../ENGINE_PIN.json))
- **Base upstream commit:** `ashhart/TensorFold` @ `420bd93fbec9b019e5c3b3f3b317e9169892e963` (`1.3.7`)
- **Morrowmake FITQ patch series (`0001`–`0010`):** [`Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold`](https://github.com/Morrowmake/Qwen3.8-Flash-Next-2x170HX-TensorFold) @ `c92e82da43702c7cf35d626323fe0342b22f79fc` (Apache-2.0)

Build note (`sm_120` / `sm_121`): use the README build line, `zig build native -Doptimize=safe -Dnvcc=<CUDA 13 nvcc> -Dsm=120` (or `-Dsm=121`) `-p out`, where `-Dnvcc` is the nvcc of a CUDA 13 install (check it with `<path>/nvcc --version`). `-Dtp-nvcc` only builds the tensor-parallel (`--tp`) mailbox kernel, which these single-GPU recipes do not use, so the README omits it.

## Windows 11 patch series (`windows/`)

[`0001-tensorfold-windows-cuda13-msvc.patch`](windows/0001-tensorfold-windows-cuda13-msvc.patch) is the native-Windows build and runtime fix set against the pinned engine commit: `sys.*` routing for clock/open/pread/DynLib (including `win_c.preadHandle` and `win_c.reopenReadSequential` so concurrent PLE copy workers and the FITQ upload pipe get independent `FILE_OBJECT` handles with `FILE_FLAG_SEQUENTIAL_SCAN`), single-call `VirtualAlloc(MEM_RESERVE | MEM_COMMIT)` demand-zero PLE anonymous memory, a `keep.len == 0` guard in `checkpoint.releaseExceptCache` so Windows does not evict the 20.8 GB PLE table before CUDA registration, buffered pack reads on Windows (`FILE_FLAG_NO_BUFFERING` cannot be cleared and refuses a partial-sector tail), a `SRWLOCK`-synchronized directory lease with a read-only-error-gated `%TEMP%` fallback and `/tmp` translation parity, `_O_NOINHERIT` descriptors, `_errno()` reporting on `GetProcessTimes` failure, the `--confidential` loader policy answered on Windows, `__restrict__`-complete `fn_int4` instantiations, and the TP mailbox `/dev/shm` region gated off. `scripts/install.ps1` applies it to the pinned checkout (and verifies exact byte-for-byte parity via a scratch git index), checking each patch against the SHA-256 in `ENGINE_PIN.json` and stamping the patch hashes into `.fitq-engine-stamp`; the bash installer never touches it. See [`../WINDOWS.md`](../WINDOWS.md) for the per-mechanism rationale. The series is written to be upstreamable as-is — no kernel logic changes.
Pin released engine tag/commit SHAs and binary SHA-256 checksums here when publishing a recipe version.
