# Launcher & Verification Tools

Collaborators: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

User-facing runtime tools:

- [`start.sh`](start.sh): detects the card (or takes `--preset <name>`), checks that the engine binary was built by `install.sh` from the pinned commit and the pack folders against their pinned sizes, then starts the OpenAI-compatible server with exactly the README "Quick start" flags and prints the endpoint. Install first with [`../scripts/install.sh`](../scripts/install.sh).
- [`verify.sh`](verify.sh): benchmarks the running server with the `aktor-verify` version that `install.sh` installed into `./.venv`, using this repo's manifest for the preset's pack, after one structured-output request (`Structured output OK`; a refused or schema-breaking reply stops it with exit code 2). Writes a sealed `receipt.json` and `receipt.png`.
- [`token_check.py`](token_check.py): sends six fixed prompts at temperature 0 and saves the integer token IDs; with `--reference` it compares two runs token for token. This is the launch gate for a preset: one run against the README command, one against `start.sh --preset <name>`.
- [`fitq_presets.py`](fitq_presets.py): reads `ENGINE_PIN.json` and `configs/` for the scripts above (`--format json` serves the PowerShell ports).
- [`start.ps1`](start.ps1), [`verify.ps1`](verify.ps1) and [`../scripts/install.ps1`](../scripts/install.ps1): the native Windows 11 ports (same presets, pins and exit codes) — see [`../WINDOWS.md`](../WINDOWS.md).
