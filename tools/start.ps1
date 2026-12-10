<#
.SYNOPSIS
  Qwen4-35B-A3B FITQ launcher for TensorFold on native Windows 11.
.DESCRIPTION
  PowerShell port of tools/start.sh. Picks the preset for the detected card (or takes one by name),
  checks that the engine binary was built by scripts\install.ps1 from the commit in ENGINE_PIN.json
  (its .fitq-engine-stamp) and the pack folders against their pinned sizes, then starts
  tensorfold-native.exe serve with the flags of the preset plus the serving defaults below, and
  prints the endpoint.
  Default serving passes --max-tokens explicitly (262144, capped at the preset --context when the
  preset pins a smaller one; the reply limit, thinking included, for requests that omit max_tokens;
  an explicit --max-tokens in -ExtraArgs or in the preset's serve_args wins).
  No system settings are changed. Exit codes: 0 serving/dry-run printed, 1 a check failed,
  2 the preset helper (fitq_presets.py) failed, 3 the card has no preset yet.
.PARAMETER Preset
  Preset name or auto (env FITQ_PRESET; default: rtx-pro-6000-5bpw).
.PARAMETER EngineBin
  tensorfold-native.exe (env FITQ_ENGINE_BIN; default: .\engine\TensorFold\out\native\bin\tensorfold-native.exe).
.PARAMETER WeightsDir
  Folder holding one sub-folder per pack (env FITQ_WEIGHTS_DIR; default: .\weights).
.PARAMETER Model
  Target pack folder (env FITQ_MODEL; default: <weights-dir>\<preset pack>).
.PARAMETER Drafter
  FITQ-6 drafter folder (env FITQ_DRAFTER; default: <weights-dir>\<drafter pack>).
.PARAMETER Host
  Bind address (default: 127.0.0.1).
.PARAMETER Port
  Bind port (default: 8080).
.PARAMETER Gpu
  Serve on GPU N (sets CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N for the server process).
.PARAMETER Bench
  Append --no-thinking --prompt-cache-gib 0 for cold benchmark runs.
.PARAMETER DryRun
  Print the exact command and exit (works without a GPU when -Preset is given).
.EXAMPLE
  .\tools\start.ps1
  .\tools\start.ps1 -Preset rtx-pro-6000 -- --kv-cache bf16
#>
[CmdletBinding()]
param(
    [string]$Preset = $env:FITQ_PRESET,
    [switch]$ListPresets,
    [string]$EngineBin = $env:FITQ_ENGINE_BIN,
    [string]$WeightsDir = $env:FITQ_WEIGHTS_DIR,
    [string]$Model = $env:FITQ_MODEL,
    [string]$Drafter = $env:FITQ_DRAFTER,
    [Alias('Host')]
    [string]$ServerHost = '127.0.0.1',
    [string]$Port = '8080',
    [string[]]$AllowedHost = @('cyrag-pc', 'cyrag-pc.taild4d120.ts.net', '100.85.170.96', '[fd7a:115c:a1e0::7f39:aa60]'),
    [string]$Gpu,
    [switch]$Bench,
    [switch]$AllowUnpinnedEngine,
    [switch]$IgnoreCardCheck,
    [switch]$DryRun,
    [string[]]$ExtraArgs,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = 'Continue'
$RootDir = Split-Path -Parent $PSScriptRoot
$Helper = Join-Path $PSScriptRoot 'fitq_presets.py'
$PinFile = Join-Path $RootDir 'ENGINE_PIN.json'
$GrammarLib = 'tfgrammar.dll'

if (-not $Preset) { $Preset = 'rtx-pro-6000-5bpw' }
if (-not $EngineBin) { $EngineBin = Join-Path $RootDir 'engine\TensorFold\out\native\bin\tensorfold-native.exe' }
if (-not $WeightsDir) { $WeightsDir = Join-Path $RootDir 'weights' }

# Extra tensorfold-native flags: -ExtraArgs '--kv-cache,bf16' (the comma form from any shell),
# -ExtraArgs '--kv-cache','bf16' (array form; any value may contain spaces), or, in an interactive
# PowerShell session, everything after -- : .\tools\start.ps1 -Preset x -- --kv-cache bf16
$Extra = @()
if ($ExtraArgs) {
    # Do not split on whitespace (e.g. "C:\Program Files\x") or single "--flag=a,b" option values.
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

function Say([string]$Msg) { Write-Host "[start] $Msg" }
function Die([string]$Msg) { Write-Error "Error: $Msg" -ErrorAction Continue; exit 1 }
$script:HelperError = ''
function Invoke-JsonHelper([string[]]$HelperArgs) {
    $errFile = [IO.Path]::GetTempFileName()
    $script:HelperError = ''
    try {
        $out = & python $Helper --pin $PinFile @HelperArgs 2>$errFile
        if ($LASTEXITCODE -ne 0) {
            # Keep the helper's own message: a typo'd -Preset or a broken Python must not read as a GPU problem.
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

if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Die "python (3.11 or newer) is required." }
if (-not (Test-Path -LiteralPath $PinFile)) { Die "ENGINE_PIN.json not found at $PinFile" }
if ($ListPresets) { & python $Helper --pin $PinFile list; exit 0 }

$HostArch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }

$GpuCap = ''; $GpuName = ''; $GpuVramMib = ''
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $line = & nvidia-smi -i $(if ($Gpu) { $Gpu } else { '0' }) --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($line) {
        $parts = $line -split ','
        if ($parts.Count -ge 3) {
            $GpuName = $parts[0].Trim(); $GpuCap = $parts[1].Trim() -replace '\s', ''
            $GpuVramMib = ($parts[2] -replace '[^0-9]', '')
        }
    }
}
$Detect = $null
if ($GpuCap) {
    $hArgs = @('detect', '--compute-cap', $GpuCap, '--format', 'json')
    if ($GpuVramMib) { $hArgs += @('--vram-mib', $GpuVramMib) }
    $Detect = Invoke-JsonHelper $hArgs
    if (-not $Detect) { Die-Helper "detecting the card (compute capability $GpuCap, $GpuVramMib MiB) failed." }
}

if ($Preset -eq 'auto') {
    if (-not $GpuCap) { Die "no NVIDIA GPU visible (nvidia-smi), so the card cannot be detected. Pass -Preset <name> (see -ListPresets)." }
    switch ($Detect.DETECT_STATUS) {
        'covered' { $Preset = $Detect.DETECT_PRESET }
        'pending' {
            Say "This card is a $($Detect.DETECT_LABEL) ($GpuName). There is no preset for it yet."
            Say "$($Detect.DETECT_NOTE)"
            Say "Covered today: RTX PRO 6000 96 GB, DGX Spark (GB10), 32 GB Blackwell, and 16 GB Blackwell. See tools\start.ps1 -ListPresets."
            exit 3
        }
        default {
            $note = if ($Detect.DETECT_NOTE) { $Detect.DETECT_NOTE } else { 'no preset covers it' }
            Say "Unsupported GPU $GpuName`: $note."
            exit 3
        }
    }
}

$R = Invoke-JsonHelper @('resolve', $Preset, '--arch', $HostArch, '--format', 'json')
if (-not $R) { Die-Helper "could not resolve preset '$Preset' for $HostArch." }

if ($Detect -and $Detect.DETECT_CLASS -and $Detect.DETECT_CLASS -ne $R.PRESET_CLASS) {
    if ($IgnoreCardCheck) {
        Say "WARNING: preset $($R.PRESET_NAME) is for card class $($R.PRESET_CLASS), this card is $($Detect.DETECT_CLASS) (-IgnoreCardCheck)."
    } else {
        Die "preset $($R.PRESET_NAME) is for card class $($R.PRESET_CLASS), but this GPU is a $($Detect.DETECT_LABEL) ($GpuName). Pick the matching preset, or pass -IgnoreCardCheck."
    }
}

if (-not $Model) { $Model = Join-Path $WeightsDir $R.PACK_NAME }
$ModelDir = $Model.TrimEnd('\', '/')
$DrafterDir = ''
if ($R.DRAFTER_NAME -ne 'off') {
    $DrafterDir = if ($Drafter) { $Drafter } else { Join-Path $WeightsDir $R.DRAFTER_NAME }
}

# ---------------------------------------------------------------- pre-flight
$script:Problems = @()
function Test-Folder([string]$Label, [string]$Dir, [string]$File, [int64]$Bytes, [string]$Status, [string[]]$Companions) {
    $f = Join-Path $Dir $File
    if (-not (Test-Path -LiteralPath $f)) {
        if ($Status -eq 'not-released') {
            $script:Problems += "$Label is not released on Hugging Face, and there is no local copy at $Dir. Use a released preset (see -ListPresets), or pass -Model <folder> with your own copy."
        } else {
            $script:Problems += "$Label not found at $f. Run .\scripts\install.ps1 -Preset $($R.PRESET_NAME) first, or pass the folder explicitly."
        }
        return
    }
    $have = (Get-Item -LiteralPath $f).Length
    if ($have -ne $Bytes) { $script:Problems += "$f is $have bytes, but the pinned $Label is $Bytes bytes. Re-run .\scripts\install.ps1 (it checks the SHA-256)." }
    foreach ($c in $Companions) {
        if ($c -like '*.sha256') { continue }
        if (-not (Test-Path -LiteralPath (Join-Path $Dir $c))) { $script:Problems += "$Dir is missing $c. TensorFold loads the whole folder; re-run .\scripts\install.ps1." }
    }
}
Test-Folder $R.PACK_NAME $ModelDir $R.PACK_FILE ([int64]$R.PACK_BYTES) $R.PACK_STATUS @($R.PACK_FILES)
if ($DrafterDir) { Test-Folder $R.DRAFTER_NAME $DrafterDir $R.DRAFTER_FILE ([int64]$R.DRAFTER_BYTES) $R.DRAFTER_STATUS @($R.DRAFTER_FILES) }

$EngineNote = ''
if (-not (Test-Path -LiteralPath $EngineBin)) {
    $script:Problems += "tensorfold-native.exe not found at $EngineBin. Run .\scripts\install.ps1 first, or pass -EngineBin <path>."
} else {
    $BinSha = (Get-FileHash -LiteralPath $EngineBin -Algorithm SHA256).Hash.ToLowerInvariant()
    $Stamp = Join-Path (Split-Path -Parent $EngineBin) '.fitq-engine-stamp'
    $stampOk = $false
    if (Test-Path -LiteralPath $Stamp) {
        $stampText = Get-Content -LiteralPath $Stamp -Raw
        $stampOk = ($stampText -match "(?m)^commit=$([regex]::Escape($R.ENGINE_COMMIT))\r?$") -and
                   ($stampText -match "(?m)^sm=$([regex]::Escape([string]$R.PRESET_SM))\r?$") -and
                   ($stampText -match "(?m)^sha256=$BinSha\r?$")
        if ($stampOk) {
            $pinJson = Get-Content -LiteralPath $PinFile -Raw | ConvertFrom-Json
            $winPin = $pinJson.engine.windows
            if ($winPin -and $winPin.patches) {
                foreach ($prop in ($winPin.patches.PSObject.Properties | Sort-Object Name)) {
                    $pRel = ($prop.Name -replace '/', '\')
                    $pSha = [string]$prop.Value
                    if ($stampText -notmatch "(?m)^patch=$([regex]::Escape("$pRel`:$pSha"))\r?$") {
                        $stampOk = $false
                        break
                    }
                }
            }
        }
    }
    if ($stampOk) {
        $EngineNote = "built by scripts\install.ps1 from the pinned commit $($R.ENGINE_COMMIT) ($BinSha)"
    } elseif ($AllowUnpinnedEngine) {
        $EngineNote = "binary not built by scripts\install.ps1, source commit not checked ($BinSha, -AllowUnpinnedEngine); check it with tools\token_check.py or tools\verify.ps1"
    } else {
        $script:Problems += "$EngineBin ($BinSha) was not built by scripts\install.ps1 from commit $($R.ENGINE_COMMIT) for sm_$($R.PRESET_SM), so its source commit cannot be checked (builds are not byte-reproducible; the SHA-256 values in ENGINE_PIN.json identify the release gate binaries only). Build it with .\scripts\install.ps1, or pass -AllowUnpinnedEngine and check the running server with tools\token_check.py or tools\verify.ps1."
    }
}

# tfgrammar.dll: the loader looks in ../lib, the exe's own folder, then PATH (Windows DLL search order
# already includes the exe folder, which is the usual case).
$GrammarNote = ''
if (Test-Path -LiteralPath $EngineBin) {
    $BinDir = Split-Path -Parent $EngineBin
    $cand1 = [IO.Path]::GetFullPath((Join-Path $BinDir "..\lib\$GrammarLib"))
    $cand2 = Join-Path $BinDir $GrammarLib
    if (Test-Path -LiteralPath $cand1) { $GrammarNote = $cand1 }
    elseif (Test-Path -LiteralPath $cand2) { $GrammarNote = $cand2 }
    else {
        foreach ($d in ($env:PATH -split ';')) {
            if ($d -and (Test-Path -LiteralPath (Join-Path $d $GrammarLib))) { $GrammarNote = "$(Join-Path $d $GrammarLib) (PATH)"; break }
        }
    }
    if (-not $GrammarNote) {
        Say "WARNING: no $GrammarLib beside $EngineBin (in ..\lib or its own folder) or on PATH."
        Say "WARNING: structured output (response_format json_object or json_schema, guided_*) and tool calls with tool_choice `"required`" or a named function are refused with HTTP 400. Plain chat works."
        Say "WARNING: re-run .\scripts\install.ps1 without -NoGrammar and without -EngineBin to build it beside the engine (xgrammar $($R.XGRAMMAR_TAG))."
    }
}

if ($script:Problems.Count -gt 0) {
    if ($DryRun) { Say "Dry run: a real start would stop here:" }
    else { Say "Cannot start. Fix these first:" }
    foreach ($p in $script:Problems) { Write-Host "  - $p" }
    if (-not $DryRun) { exit 1 }
}

# ---------------------------------------------------------------- command
function Get-HostMemKiB {
    if ($env:FITQ_HOST_MEM_KIB) { return [int64]$env:FITQ_HOST_MEM_KIB }
    try {
        $total = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
        if ($total) { return [int64]($total / 1KB) }
    } catch { }
    return 0
}
$HostMemKiB = Get-HostMemKiB

$HasNoDrafts = $false
if (@($R.PRESET_ARGS) -contains '--no-drafts') { $HasNoDrafts = $true }

$EnvAssign = [ordered]@{}
$OffloadActive = ($env:TF_FITQ_EXPERT_OFFLOAD -eq '1')
foreach ($kv in @($R.PRESET_ENV)) {
    $eq = $kv.IndexOf('=')
    if ($eq -lt 0) { continue }
    $k = $kv.Substring(0, $eq); $v = $kv.Substring($eq + 1)
    if ($k -eq 'TENSORFOLD_MEMORY_RESERVE_GIB' -and $env:TENSORFOLD_MEMORY_RESERVE_GIB) { continue }
    if ($k -eq 'TF_FITQ_EXPERT_PROFILE') {
        if ($env:TF_FITQ_EXPERT_PROFILE) { continue }
        if ($v -and -not [IO.Path]::IsPathRooted($v)) { $v = Join-Path $RootDir $v }
    }
    if ($k -eq 'TF_FITQ_EXPERT_OFFLOAD' -and $v -eq '1') { $OffloadActive = $true }
    $EnvAssign[$k] = $v
}
$OffloadMinRamKiB = [int64](24 * 1024 * 1024)
if ($OffloadActive -and $env:FITQ_IGNORE_RAM_CHECK -ne '1' -and $HostMemKiB -gt 0 -and $HostMemKiB -lt $OffloadMinRamKiB) {
    $hostGiB = [math]::Floor($HostMemKiB / 1MB)
    Die "Phase 1 cold-expert offload (TF_FITQ_EXPERT_OFFLOAD=1) requires >= 32 GB system RAM (+ TF_FLASHNEXT_PLE_HOLD=mapped), but this host has ~$hostGiB GiB (< 24 GiB). Offload pins ~12.24 GiB of non-pageable host RAM for all 256 experts (invariant to --context and TF_FITQ_EXPERT_LINES) and risks OOM on 16 GB RAM hosts. On 16 GB RAM hosts, use -Preset rtx-16gb-no-offload (16K all-on-card without offload), or set FITQ_IGNORE_RAM_CHECK=1 to override."
}
$LowRamThresholdKiB = [int64](48 * 1024 * 1024)
$presetEnvHasPleHold = @($R.PRESET_ENV | Where-Object { $_ -like 'TF_FLASHNEXT_PLE_HOLD=*' }).Count -gt 0
if (-not $env:TF_FLASHNEXT_PLE_HOLD -and -not $presetEnvHasPleHold -and $HostMemKiB -gt 0 -and $HostMemKiB -lt $LowRamThresholdKiB) {
    $EnvAssign['TF_FLASHNEXT_PLE_HOLD'] = 'mapped'
    $hostGiB = [math]::Floor($HostMemKiB / 1MB)
    Say "Host RAM is ~$hostGiB GiB (< 48 GiB): setting TF_FLASHNEXT_PLE_HOLD=mapped to keep the ~20.8 GB PLE table in page cache and prevent OOM kills on 32 GB hosts (set TF_FLASHNEXT_PLE_HOLD=anon to override)."
}
if (-not $HasNoDrafts -and $R.DRAFTER_NAME -ne 'off') {
    $presetEnvHasSuffix = @($R.PRESET_ENV | Where-Object { $_ -like 'TF_DFLASH2_SUFFIX=*' }).Count -gt 0
    if (-not $env:TF_DFLASH2_SUFFIX -and -not $presetEnvHasSuffix) { $EnvAssign['TF_DFLASH2_SUFFIX'] = '1' }
}
if ($Gpu) {
    $EnvAssign['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    $EnvAssign['CUDA_VISIBLE_DEVICES'] = $Gpu
}

$HasContext = $false; $HasKvCache = $false; $HasMaxTokens = $false; $HasNoThinking = $false; $HasPromptCache = $false
foreach ($a in $ExtraArgs) {
    switch -Regex ($a) {
        '^--context(=.*)?$' { $HasContext = $true }
        '^--kv-cache(=.*)?$' { $HasKvCache = $true }
        '^--max-tokens(=.*)?$' { $HasMaxTokens = $true }
        '^--no-thinking$' { $HasNoThinking = $true }
        '^--prompt-cache-gib(=.*)?$' { $HasPromptCache = $true }
    }
}

$CmdArgs = @('serve', $ModelDir, '--backend', 'cuda')
if ($HasNoDrafts) { $CmdArgs += '--no-drafts' }
else { $CmdArgs += @('--drafter', $(if ($DrafterDir) { $DrafterDir } else { 'off' })) }
if (-not $HasContext -and $R.PRESET_CONTEXT -and "$($R.PRESET_CONTEXT)" -ne 'auto') { $CmdArgs += @('--context', "$($R.PRESET_CONTEXT)") }
$CmdArgs += @('--parallel', "$($R.PRESET_PARALLEL)")
if (-not $HasKvCache) { $CmdArgs += '--kv-cache'; $CmdArgs += 'fp8' }
$PresetHasMaxTokens = @(@($R.PRESET_ARGS) | Where-Object { $_ -match '^--max-tokens(=|$)' }).Count -gt 0
if (-not $HasMaxTokens -and -not $PresetHasMaxTokens) {
    $DefaultMaxTokens = '262144'
    $PresetCtx = "$($R.PRESET_CONTEXT)"
    if ($PresetCtx -match '^\d+$' -and [int64]$PresetCtx -lt 262144) { $DefaultMaxTokens = $PresetCtx }
    $CmdArgs += '--max-tokens'; $CmdArgs += $DefaultMaxTokens
}
foreach ($a in @($R.PRESET_ARGS)) { $CmdArgs += $a }
$CmdArgs += @('--host', $ServerHost, '--port', $Port)
foreach ($ah in @($AllowedHost)) { if ($ah) { $CmdArgs += @('--allowed-host', $ah) } }
$NameNote = ''
$modelLeaf = Split-Path -Leaf $ModelDir
$ServeName = if ($R.PRESET_SERVE_NAME) { "$($R.PRESET_SERVE_NAME)" } else { $R.PACK_NAME }
$extraHasName = @($ExtraArgs | Where-Object { $_ -match '^--name(=|$)' }).Count -gt 0
if ($modelLeaf -cne $ServeName -and -not $extraHasName) {
    $CmdArgs += @('--name', $ServeName)
    if ($ServeName -ceq $R.PACK_NAME) {
        $NameNote = "--name $ServeName (the folder is named $modelLeaf)"
    } else {
        $NameNote = "--name $ServeName (preset serve_name; the folder is named $modelLeaf)"
    }
}
if ($Bench) {
    if (-not $HasNoThinking) { $CmdArgs += '--no-thinking' }
    if (-not $HasPromptCache) { $CmdArgs += @('--prompt-cache-gib', '0') }
}
if ($ExtraArgs.Count -gt 0) { $CmdArgs += $ExtraArgs }

function Format-Arg([string]$A) {
    if ($A -match '[\s"]') { return '"' + ($A -replace '"', '\"') + '"' }
    return $A
}
function Format-Command {
    $parts = @()
    foreach ($k in $EnvAssign.Keys) { $parts += "$k=$($EnvAssign[$k])" }
    $parts += (Format-Arg $EngineBin)
    foreach ($a in $CmdArgs) { $parts += (Format-Arg $a) }
    return ($parts -join ' ')
}

if ($DryRun) {
    Write-Host (Format-Command)
    exit 0
}

$DisplayHost = if ($ServerHost -eq '0.0.0.0') { '127.0.0.1' } else { $ServerHost }
Say "Preset:   $($R.PRESET_NAME) ($($R.PRESET_TITLE))"
Say "Engine:   $EngineNote"
Say "Grammar:  $(if ($GrammarNote) { $GrammarNote } else { 'not found: structured output and required tool calls return HTTP 400' })"
Say "Model:    $ModelDir"
if ($HasNoDrafts) { Say "Drafter:  off (--no-drafts)" } else { Say "Drafter:  $(if ($DrafterDir) { $DrafterDir } else { 'off' })" }
if ($NameNote) { Say "Added so the served model id is right: $NameNote" }
if ($Bench) { Say "Benchmark mode (-Bench): --no-thinking --prompt-cache-gib 0 (TF_DFLASH2_SUFFIX=1 stays ON on DFlash2 presets unless TF_DFLASH2_SUFFIX=0 is set)" }
if ($ExtraArgs.Count -gt 0) { Say "Added to the preset command: $($ExtraArgs -join ' ')" }
Say "Command:  $(Format-Command)"
Say "OpenAI-compatible endpoint: http://$DisplayHost`:$Port/v1 (models: http://$DisplayHost`:$Port/v1/models). Loading takes a minute."
$VerifyHint = ".\tools\verify.ps1 -Preset $($R.PRESET_NAME)"
if ($ServerHost -ne '127.0.0.1') { $VerifyHint += " -Host $DisplayHost" }
if ($Port -ne '8080') { $VerifyHint += " -Port $Port" }
if ([IO.Path]::GetFullPath($WeightsDir) -ne [IO.Path]::GetFullPath((Join-Path $RootDir 'weights'))) { $VerifyHint += " -WeightsDir `"$WeightsDir`"" }
if ([IO.Path]::GetFullPath($ModelDir) -ne [IO.Path]::GetFullPath((Join-Path $WeightsDir $R.PACK_NAME))) { $VerifyHint += " -Model `"$ModelDir`"" }
Say "Benchmark it from a second shell once it is up: $VerifyHint"

# Set the preset/GPU environment only for the server process: a script runs in this PowerShell
# session, so leaving TF_*/CUDA_* behind would change the next preset's decisions (worse on a
# terminal that is reused, and wrong for a later start.ps1 that reads these variables).
$SavedEnv = @{}
foreach ($k in $EnvAssign.Keys) { $SavedEnv[$k] = [Environment]::GetEnvironmentVariable($k, 'Process') }
try {
    foreach ($k in $EnvAssign.Keys) { Set-Item -Path "env:$k" -Value $EnvAssign[$k] }
    & $EngineBin @CmdArgs
    $ServerExit = $LASTEXITCODE
} finally {
    foreach ($k in $SavedEnv.Keys) {
        if ($null -eq $SavedEnv[$k]) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue }
        else { Set-Item -Path "env:$k" -Value $SavedEnv[$k] }
    }
}
exit $ServerExit

