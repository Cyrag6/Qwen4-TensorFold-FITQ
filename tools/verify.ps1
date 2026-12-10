<#
.SYNOPSIS
  Benchmark a running Qwen4-35B-A3B FITQ server with aktor-verify (native Windows port of tools\verify.sh).
.DESCRIPTION
  Runs the aktor-verify version that scripts\install.ps1 installed (pinned, wheel SHA-256 checked)
  against the server that tools\start.ps1 started, with this repo's manifest for the preset's pack.
  Before it, one structured-output request (response_format json_schema) must return schema-valid
  JSON; otherwise this stops with exit code 2 and does not run aktor-verify.
  Exit codes pass through: 0 ok, 1 tool error, 2 a sanity check failed, 3 below the expected range.
.PARAMETER Preset
  Preset name or auto (env FITQ_PRESET; default: rtx-pro-6000-5bpw, the same default as tools\start.ps1; auto detects the card with nvidia-smi).
.PARAMETER Url
  Full base URL instead of -Host/-Port (for example http://127.0.0.1:8080/v1).
.PARAMETER WeightsDir
  Folder holding one sub-folder per pack (env FITQ_WEIGHTS_DIR; default: .\weights).
.PARAMETER Model
  Target pack folder the server loaded (env FITQ_MODEL).
.PARAMETER Venv
  Tools environment from scripts\install.ps1 (env FITQ_VENV; default: .\.venv).
.PARAMETER DryRun
  Print the aktor-verify command and exit.
.EXAMPLE
  .\tools\verify.ps1 -Preset rtx-pro-6000
#>
[CmdletBinding()]
param(
    [string]$Preset = $env:FITQ_PRESET,
    [Alias('Host')]
    [string]$ServerHost = '127.0.0.1',
    [string]$Port = '8080',
    [string]$Url,
    [string]$WeightsDir = $env:FITQ_WEIGHTS_DIR,
    [string]$Model = $env:FITQ_MODEL,
    [string]$Venv = $env:FITQ_VENV,
    [switch]$DryRun,
    [string[]]$ExtraArgs,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = 'Continue'
$RootDir = Split-Path -Parent $PSScriptRoot
$Helper = Join-Path $PSScriptRoot 'fitq_presets.py'
$PinFile = Join-Path $RootDir 'ENGINE_PIN.json'

if (-not $Preset) { $Preset = 'rtx-pro-6000-5bpw' }
if (-not $WeightsDir) { $WeightsDir = Join-Path $RootDir 'weights' }
if (-not $Venv) { $Venv = Join-Path $RootDir '.venv' }

# Extra aktor-verify flags: -ExtraArgs '--foo,bar' (comma form), -ExtraArgs '--foo','bar' (array form;
# values may contain spaces), or (interactive sessions) everything after --
$Extra = @()
if ($ExtraArgs) {
    if ($ExtraArgs.Count -eq 1 -and $ExtraArgs[0] -match ',' -and $ExtraArgs[0] -notmatch '\s' -and $ExtraArgs[0] -notmatch '^--[^,]+=') { $Extra = @($ExtraArgs[0] -split ',' | Where-Object { $_ }) }
    else { $Extra = @($ExtraArgs) }
}
if ($RemainingArgs) {
    $rem = @($RemainingArgs)
    if ($rem.Count -gt 0 -and $rem[0] -eq '--') {
        $rem = if ($rem.Count -gt 1) { @($rem[1..($rem.Count - 1)]) } else { @() }
    }
    $Extra += $rem
}
$ExtraArgs = $Extra

function Die([string]$Msg) { Write-Error "Error: $Msg" -ErrorAction Continue; exit 1 }
$script:HelperError = ''
function Invoke-JsonHelper([string[]]$HelperArgs) {
    $errFile = [IO.Path]::GetTempFileName()
    $script:HelperError = ''
    try {
        $out = & python $Helper --pin $PinFile @HelperArgs 2>$errFile
        if ($LASTEXITCODE -ne 0) {
            $script:HelperError = ((@(Get-Content -LiteralPath $errFile -ErrorAction SilentlyContinue)) -join "`n").Trim()
            return $null
        }
        return ($out -join "`n" | ConvertFrom-Json)
    } finally { Remove-Item -LiteralPath $errFile -ErrorAction SilentlyContinue }
}
function Die-Helper([string]$What) {
    $why = if ($script:HelperError) { $script:HelperError } else { 'fitq_presets.py failed without a diagnostic message.' }
    Write-Error "Error: $What`n$why" -ErrorAction Continue
    exit 2
}
function Format-Arg([string]$A) {
    if ($A -match '[\s"]') { return '"' + ($A -replace '"', '\"') + '"' }
    return $A
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Die "python (3.11 or newer) is required." }

if ($Preset -eq 'auto') {
    $GpuCap = ''; $GpuVramMib = ''
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        $line = & nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        if ($line) {
            $parts = $line -split ','
            if ($parts.Count -ge 2) { $GpuCap = $parts[0].Trim() -replace '\s', ''; $GpuVramMib = ($parts[1] -replace '[^0-9]', '') }
        }
    }
    if (-not $GpuCap) { Die "no NVIDIA GPU visible (nvidia-smi). Pass -Preset <name>, the same as for tools\start.ps1." }
    $hArgs = @('detect', '--compute-cap', $GpuCap, '--format', 'json')
    if ($GpuVramMib) { $hArgs += @('--vram-mib', $GpuVramMib) }
    $Detect = Invoke-JsonHelper $hArgs
    if (-not $Detect) { Die-Helper "detecting the card (compute capability $GpuCap, $GpuVramMib MiB) failed." }
    if ($Detect.DETECT_STATUS -ne 'covered') {
        $label = if ($Detect.DETECT_LABEL) { $Detect.DETECT_LABEL } else { 'unknown card' }
        Die "this card has no preset yet ($label). See tools\start.ps1 -ListPresets."
    }
    $Preset = $Detect.DETECT_PRESET
}

$R = Invoke-JsonHelper @('resolve', $Preset, '--format', 'json')
if (-not $R) { Die-Helper "could not resolve preset '$Preset'." }

if (-not $Model) { $Model = Join-Path $WeightsDir $R.PACK_NAME }
if (-not $Url) { $Url = "http://$ServerHost`:$Port/v1" }
$Manifest = Join-Path $RootDir "aktor\qwen4-fitq-$($R.PACK_BPW)bpw.aktor.json"
$Tool = Join-Path $Venv 'Scripts\aktor-verify.exe'

$CmdArgs = @('--url', $Url, '--recipe', $Manifest, '--engine-version', $R.ENGINE_COMMIT.Substring(0, 8), '--weights', (Join-Path $Model $R.PACK_FILE), '--yes')
if ($ExtraArgs.Count -gt 0) { $CmdArgs += $ExtraArgs }

$StructuredCheckPy = @'
import json, sys, urllib.error, urllib.request

url = sys.argv[1].rstrip("/")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


try:
    model = call("/models")["data"][0]["id"]
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"], "additionalProperties": False}
    reply = call("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer as JSON."}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "capital", "strict": True, "schema": schema}},
    })
except urllib.error.HTTPError as e:
    print(f"[verify] FAIL structured output: HTTP {e.code}: {e.read().decode(errors='replace')[:600]}", file=sys.stderr)
    print("[verify] tfgrammar.dll is probably missing beside the server; re-run .\\scripts\\install.ps1.", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"[verify] FAIL structured output: {e}", file=sys.stderr)
    sys.exit(1)
choice = reply["choices"][0]
text = choice["message"].get("content") or ""
try:
    value = json.loads(text)
    ok = isinstance(value, dict) and isinstance(value.get("city"), str) and set(value) == {"city"}
except ValueError:
    ok = False
if not ok:
    print(f"[verify] FAIL structured output: reply does not match the schema "
          f"(finish_reason {choice.get('finish_reason')}): {text[:300]!r}", file=sys.stderr)
    sys.exit(1)
print(f"[verify] Structured output OK: {text.strip()}", file=sys.stderr)
'@

if ($DryRun) {
    Write-Host "# first: one POST $Url/chat/completions with response_format json_schema (must return schema-valid JSON)"
    $parts = @((Format-Arg $Tool))
    foreach ($a in $CmdArgs) { $parts += (Format-Arg $a) }
    Write-Host ($parts -join ' ')
    exit 0
}

if (-not (Test-Path -LiteralPath $Tool)) { Die "aktor-verify is not installed in $Venv. Run .\scripts\install.ps1 (it installs the tested version)." }
if (-not (Test-Path -LiteralPath $Manifest)) { Die "the aktor-verify manifest $Manifest is not in this checkout." }
$weightsFile = Join-Path $Model $R.PACK_FILE
if (-not (Test-Path -LiteralPath $weightsFile)) { Die "$weightsFile not found. Pass -Model with the folder the server loaded." }

Write-Host "[verify] Preset $($R.PRESET_NAME), server $Url, manifest aktor/$(Split-Path -Leaf $Manifest)" -ForegroundColor DarkYellow
$checkFile = Join-Path $env:TEMP ("fitq-structured-check-" + [guid]::NewGuid().ToString('N') + '.py')
$checkExit = 2  # Set-Content failing leaves the check unrun: refuse to benchmark, do not fall through
try {
    Set-Content -LiteralPath $checkFile -Value $StructuredCheckPy -Encoding Ascii
    & python -I $checkFile $Url
    $checkExit = $LASTEXITCODE
} finally {
    Remove-Item -LiteralPath $checkFile -ErrorAction SilentlyContinue
}
if ($checkExit -ne 0) { exit 2 }
& $Tool @CmdArgs
exit $LASTEXITCODE

