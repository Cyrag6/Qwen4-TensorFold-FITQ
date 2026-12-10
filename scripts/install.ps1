<#
.SYNOPSIS
  Qwen4-35B-A3B FITQ installer for TensorFold on native Windows 11 (Blackwell sm_120, CUDA 13.x + MSVC).
.DESCRIPTION
  PowerShell port of scripts/install.sh. One command from nothing to a launchable setup:
    1. checks the machine (GPU class, CUDA 13.x nvcc, MSVC via vswhere/VsDevCmd, Zig 0.17.0, git,
       Python 3.11+, disk space, Hugging Face CLI),
    2. fetches TensorFold at the exact commit in ENGINE_PIN.json, applies patches\windows\*.patch
       (the native-Windows build fixes), builds tensorfold-native.exe with the documented zig command
       inside the MSVC environment, and builds tfgrammar.dll beside it from pinned xgrammar,
    3. downloads the preset's FITQ pack and FITQ-6 DFlash2 drafter, SHA-256 verified,
    4. installs aktor-verify (pinned wheel, SHA-256 checked) into .\.venv.
  Never uses admin rights, never changes system settings, never deletes files.
  Exit codes: 0 ready, 1 a requirement is missing or a check failed, 2 the preset helper
  (fitq_presets.py) failed, 3 the preset needs a pack that is not released on Hugging Face, or the
  card has no preset yet. (Bad arguments are PowerShell's own parameter-binding error, exit 1.)
.PARAMETER Preset
  Preset name or auto (env FITQ_PRESET; default: auto).
.PARAMETER EngineDir
  TensorFold checkout (env FITQ_ENGINE_DIR; default: .\engine\TensorFold).
.PARAMETER WeightsDir
  Where packs are stored, one folder per pack (env FITQ_WEIGHTS_DIR; default: .\weights).
.PARAMETER Model
  Target pack folder (env FITQ_MODEL; default: <weights-dir>\<preset pack>).
.PARAMETER ToolchainDir
  Where Zig 0.17.0 is unpacked if missing (env FITQ_TOOLCHAIN_DIR; default: .\engine\toolchain).
.PARAMETER EngineBin
  Use an existing tensorfold-native.exe instead of building (env FITQ_ENGINE_BIN). Needs
  -AllowUnpinnedEngine because its source commit cannot be checked here.
.PARAMETER Nvcc
  nvcc from CUDA 13.x (env NVCC; default: $CUDA_PATH\bin, $CUDA_HOME\bin,
  C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*\bin, PATH).
.PARAMETER Zig
  zig 0.17.0 (env ZIG; default: PATH, then -ToolchainDir).
.PARAMETER Gpu
  GPU index to inspect (env FITQ_GPU; default: 0).
.PARAMETER Venv
  Python environment for the tools (env FITQ_VENV; default: .\.venv).
.PARAMETER Xgrammar
  xgrammar checkout at the pinned tag (env FITQ_XGRAMMAR; default: cloned into <toolchain>\xgrammar-<tag>).
.PARAMETER AktorVerifyWheel
  Install aktor-verify from this local wheel instead of downloading it (SHA-256 must still match).
.PARAMETER DryRun
  Check and print every step without cloning, building or downloading. Works without a GPU when -Preset is given.
.EXAMPLE
  .\scripts\install.ps1
  .\scripts\install.ps1 -Preset rtx-pro-6000
#>
[CmdletBinding()]
param(
    [string]$Preset = $env:FITQ_PRESET,
    [switch]$ListPresets,
    [string]$EngineDir = $env:FITQ_ENGINE_DIR,
    [string]$WeightsDir = $env:FITQ_WEIGHTS_DIR,
    [string]$Model = $env:FITQ_MODEL,
    [string]$ToolchainDir = $env:FITQ_TOOLCHAIN_DIR,
    [string]$EngineBin = $env:FITQ_ENGINE_BIN,
    [switch]$AllowUnpinnedEngine,
    [string]$Nvcc = $env:NVCC,
    [string]$Zig = $env:ZIG,
    [switch]$NoFetchZig,
    [string]$Gpu = $env:FITQ_GPU,
    [switch]$IgnoreCardCheck,
    [switch]$SkipEngine,
    [switch]$NoGrammar,
    [string]$Xgrammar = $env:FITQ_XGRAMMAR,
    [switch]$SkipWeights,
    [string]$Venv = $env:FITQ_VENV,
    [string]$AktorVerifyWheel,
    [switch]$SkipAktorVerify,
    [switch]$DryRun
)

# Native command failures are checked explicitly ($LASTEXITCODE); don't let PS5.1 stop on them.
$ErrorActionPreference = 'Continue'

$ScriptDir = $PSScriptRoot
$RootDir = Split-Path -Parent $ScriptDir
$Helper = Join-Path $RootDir 'tools\fitq_presets.py'
$PinFile = Join-Path $RootDir 'ENGINE_PIN.json'
$PatchDir = Join-Path $RootDir 'patches\windows'
$PatchDirFiles = @(Get-ChildItem -LiteralPath $PatchDir -Filter '*.patch' -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { $_.FullName })

if (-not $Preset) { $Preset = 'auto' }
if (-not $EngineDir) { $EngineDir = Join-Path $RootDir 'engine\TensorFold' }
if (-not $WeightsDir) { $WeightsDir = Join-Path $RootDir 'weights' }
if (-not $ToolchainDir) { $ToolchainDir = Join-Path $RootDir 'engine\toolchain' }
if (-not $Gpu) { $Gpu = '0' }
if (-not $Venv) { $Venv = Join-Path $RootDir '.venv' }

$ZigVersionPinned = '0.17.0'
# Official zig-x86_64-windows-0.17.0.zip, from https://ziglang.org/download/index.json (verified 2026-12-09).
$ZigSha256WindowsX64 = 'b5663f69581dcf391293fbf16c06cb80d81d806545ce618b4d0bab7f0eb8c428'
$EngineDiskGiB = 10
$AktorVerifyVersion = '0.1.6'
$AktorVerifyWheelName = "aktor_verify-$AktorVerifyVersion-py3-none-any.whl"
$AktorVerifyWheelSha256 = '00d94e8486e941b87646420fd498b87aed4160a5ea0c1579d638c24ed5464f20'
$AktorVerifyWheelUrl = "https://github.com/aktor-lab/aktor-verify/releases/download/v$AktorVerifyVersion/$AktorVerifyWheelName"
# Pinned like the rest of the tools environment: the CLI's flag surface and entry-point name move
# between releases (`huggingface-cli` -> `hf`), so an unpinned install can change this script's behaviour.
$HfCliRequirement = 'huggingface_hub[cli]==2.6.0'

function Say([string]$Msg) { Write-Host "[install] $Msg" }
function Die([string]$Msg) { Write-Error "Error: $Msg" -ErrorAction Continue; exit 1 }
$script:Problems = @()
function Problem([string]$Msg) { $script:Problems += $Msg }
function Run-Cmd([scriptblock]$Body, [string]$Print) {
    if ($DryRun) { Write-Host "[dry-run] $Print"; return 0 }
    & $Body
    return $LASTEXITCODE
}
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

if (-not (Test-Path -LiteralPath $PinFile)) { Die "ENGINE_PIN.json not found at $PinFile" }
$pyVer = & python -c 'import sys; print(sys.version_info.major * 100 + sys.version_info.minor)' 2>$null
if ($LASTEXITCODE -ne 0 -or [int]$pyVer -lt 311) { Die "python (3.11 or newer) is required. Found: $(& python --version 2>&1). Install from https://www.python.org, or put a Python 3.11+ first on PATH (the 'py' launcher works too: point PATH at its python.exe)." }
# The helper must parse before anything else reads its output (same gate as install.sh).
& python $Helper --pin $PinFile list *> $null
if ($LASTEXITCODE -ne 0) { Die "cannot read the presets (see the message above)." }

if ($ListPresets) { & python $Helper --pin $PinFile list; exit 0 }

# ---------------------------------------------------------------- machine and card
$HostArch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
$GpuName = ''; $GpuCap = ''; $GpuVramMib = ''; $GpuDriver = ''
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $line = & nvidia-smi -i $Gpu --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($line) {
        $parts = $line -split ','
        if ($parts.Count -ge 3) {
            $GpuName = $parts[0].Trim(); $GpuCap = $parts[1].Trim() -replace '\s', ''
            $digits = $parts[2] -replace '[^0-9]', ''; $GpuVramMib = $digits
            if ($parts.Count -ge 4) { $GpuDriver = $parts[3].Trim() -replace '\s', '' }
        }
    }
}
$Detect = $null
if ($GpuCap) {
    $hArgs = @('detect', '--compute-cap', $GpuCap, '--format', 'json')
    if ($GpuVramMib) { $hArgs += @('--vram-mib', $GpuVramMib) }
    $Detect = Invoke-JsonHelper $hArgs
    if (-not $Detect) { Die-Helper "detecting the card (compute capability $GpuCap, $GpuVramMib MiB) failed." }
    $memText = if ($GpuVramMib) { "$GpuVramMib MiB" } else { 'unified memory' }
    Say "GPU $Gpu`:     $GpuName (compute capability $GpuCap, $memText, driver $GpuDriver)"
    if ($Detect) { Say "Card class: $($Detect.DETECT_LABEL) ($($Detect.DETECT_STATUS))" }
    if ($GpuDriver) {
        $drvMajor = 0
        [void][int]::TryParse(($GpuDriver -split '\.')[0], [ref]$drvMajor)
        if ($drvMajor -gt 0 -and $drvMajor -lt 580) { Problem "NVIDIA driver $GpuDriver is older than 580, the minimum for the CUDA 13.5 toolkit this port builds with (see WINDOWS.md). Install a current driver, then re-run." }
    }
}

if ($Preset -eq 'auto') {
    if (-not $GpuCap) {
        if ($DryRun) { Die "no NVIDIA GPU visible (nvidia-smi). For a dry run without a GPU pass -Preset <name> (see -ListPresets)." }
        Die "no NVIDIA GPU visible: nvidia-smi is missing or shows no GPU $Gpu. Install the NVIDIA driver first, or pass -Preset <name>."
    }
    switch ($Detect.DETECT_STATUS) {
        'covered' { $Preset = $Detect.DETECT_PRESET }
        'pending' {
            Write-Host "[install] This card is a $($Detect.DETECT_LABEL). There is no preset for it yet." -ForegroundColor Yellow
            Write-Host "[install] $($Detect.DETECT_NOTE)" -ForegroundColor Yellow
            Write-Host "[install] Covered today: RTX PRO 6000 96 GB, DGX Spark (GB10), 32 GB Blackwell, and 16 GB Blackwell. See .\scripts\install.ps1 -ListPresets." -ForegroundColor Yellow
            exit 3
        }
        default {
            $note = if ($Detect.DETECT_NOTE) { $Detect.DETECT_NOTE } else { 'no preset covers it' }
            Write-Host "[install] Unsupported GPU: $note." -ForegroundColor Yellow
            exit 3
        }
    }
}

$R = Invoke-JsonHelper @('resolve', $Preset, '--arch', $HostArch, '--format', 'json')
if (-not $R) { Die-Helper "could not resolve preset '$Preset' for $HostArch." }
$EngineCommit = $R.ENGINE_COMMIT; $PresetSm = $R.PRESET_SM
$GrammarLib = $R.GRAMMAR_LIB_WINDOWS

if ($Detect -and $Detect.DETECT_CLASS -and $Detect.DETECT_CLASS -ne $R.PRESET_CLASS) {
    if ($IgnoreCardCheck) {
        Say "WARNING: preset $($R.PRESET_NAME) is for card class $($R.PRESET_CLASS), this card is $($Detect.DETECT_CLASS) (-IgnoreCardCheck)."
    } else {
        Die "preset $($R.PRESET_NAME) is for card class $($R.PRESET_CLASS), but GPU $Gpu is a $($Detect.DETECT_LABEL). Pick the matching preset, or pass -IgnoreCardCheck."
    }
}

$PackDir = if ($Model) { $Model } else { Join-Path $WeightsDir $R.PACK_NAME }
$EngineBinGiven = [bool]$EngineBin

Say "Preset:     $($R.PRESET_NAME) ($($R.PRESET_TITLE))"
Say "Engine:     $($R.ENGINE_REPO) @ $EngineCommit (branch $($R.ENGINE_BRANCH)), sm_$PresetSm"
Say "Pack:       $($R.PACK_REPO) ($($R.PACK_STATUS))"
Say "Drafter:    $(if ($R.DRAFTER_NAME -ne 'off') { "$($R.DRAFTER_REPO) ($($R.DRAFTER_STATUS))" } else { 'off' })"
Say "Engine dir: $EngineDir"
Say "Weights:    $WeightsDir"
Say "Pack dir:   $PackDir"
if (-not $Xgrammar) { $Xgrammar = Join-Path $ToolchainDir ("xgrammar-" + $R.XGRAMMAR_TAG) }
if (-not [IO.Path]::IsPathRooted($Xgrammar)) { $Xgrammar = Join-Path (Get-Location).Path $Xgrammar }
if ($SkipEngine) { }
elseif ($NoGrammar) { Say "Grammar:    skipped (-NoGrammar): structured output and required tool calls will return HTTP 400" }
elseif (-not $EngineBinGiven) { Say "Grammar:    $GrammarLib from xgrammar $($R.XGRAMMAR_TAG), built beside the engine" }

# ---------------------------------------------------------------- helpers
function Get-FreeGiB([string]$Path) {
    $p = $Path
    while ($p -and -not (Test-Path -LiteralPath $p)) { $p = Split-Path -Parent $p }
    if (-not $p) { return $null }
    # DriveInfo understands a local root ("C") and a UNC share ("\\server\share"), which Get-PSDrive does not.
    $root = Split-Path -Qualifier $p
    if ($root) {
        try {
            $di = if ($root.StartsWith('\\')) { [IO.DriveInfo]::new($root) } else { [IO.DriveInfo]::new($root.TrimEnd(':')) }
            if ($di.IsReady) { return [math]::Floor($di.AvailableFreeSpace / 1GB) }
        } catch { }
    }
    $drive = Get-PSDrive -Name ($root -replace ':$', '') -ErrorAction SilentlyContinue
    if ($drive -and $null -ne $drive.Free) { return [math]::Floor($drive.Free / 1GB) }
    return $null
}
function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Get-CachedSha256([string]$Path) {
    $cache = Join-Path $WeightsDir '.fitq-sha256-cache'
    $full = (Resolve-Path -LiteralPath $Path).Path
    $item = Get-Item -LiteralPath $Path
    $key = "$full|$($item.Length)|$($item.LastWriteTimeUtc.Ticks)"
    if (Test-Path -LiteralPath $cache) {
        $hit = ''
        foreach ($line in (Get-Content -LiteralPath $cache -Encoding UTF8 -ErrorAction SilentlyContinue)) {
            $kv = $line -split "`t", 2
            if ($kv.Count -eq 2 -and $kv[0] -eq $key) { $hit = $kv[1] }
        }
        if ($hit) { return $hit }
    }
    $actual = Get-Sha256 $Path
    try { Add-Content -LiteralPath $cache -Value "$key`t$actual" -Encoding UTF8 } catch { }
    return $actual
}
$script:HttpCode = ''; $script:HttpErr = ''
function Invoke-HttpGet([string]$Url, [string]$OutFile, [string[]]$Extra = @()) {
    $errFile = Join-Path $env:TEMP ("fitq-http-" + [guid]::NewGuid().ToString('N') + '.err')
    $script:HttpCode = ''
    foreach ($attempt in 1..3) {
        $script:HttpCode = (& curl.exe -sS -L -o $OutFile -w '%{http_code}' @Extra $Url 2>$errFile) -join ''
        $errRaw = (Get-Content -LiteralPath $errFile -Raw -ErrorAction SilentlyContinue) -join ' '
        $script:HttpErr = (($errRaw -replace '\s+', ' ')).Trim()
        if ($script:HttpCode -notin @('000', '429') -and $script:HttpCode -notmatch '^5\d\d$') { break }
        if ($attempt -lt 3) {
            Write-Host "[install] $Url`: $($script:HttpErr) HTTP $($script:HttpCode); retrying in $(2*$attempt) s (attempt $attempt of 3)" -ForegroundColor Yellow
            Start-Sleep -Seconds (2 * $attempt)
        }
        if ($LASTEXITCODE -and -not $script:HttpCode) { $script:HttpCode = '000' }
    }
    Remove-Item -LiteralPath $errFile -ErrorAction SilentlyContinue
}
function Hf-Api([string]$Repo, [string]$OutFile) { Invoke-HttpGet "https://huggingface.co/api/models/$Repo" $OutFile @('--max-time', '30') }
function Hf-ErrorText([string]$Repo) {
    if ($script:HttpCode -eq '000' -or -not $script:HttpCode) { "Could not reach Hugging Face for $Repo after 3 tries: $($script:HttpErr)." }
    else { "Hugging Face answered HTTP $($script:HttpCode) for $Repo$(if ($script:HttpErr) { " ($($script:HttpErr))" })." }
}
function Get-ZigVersion([string]$Path) {
    $v = & $Path version 2>$null | Select-Object -First 1
    if ($v) { return ($v.Trim() -replace '\s', '') }
    return ''
}
function Get-NvccRelease([string]$Path) {
    $v = & $Path --version 2>$null | Select-Object -First 6
    foreach ($line in $v) { if ($line -match 'release (\d+\.\d+)') { return $Matches[1] } }
    return ''
}
function Get-VenvPython { Join-Path $Venv 'Scripts\python.exe' }
function Get-AktorVerifyInstalled {
    $py = Get-VenvPython
    if (-not (Test-Path -LiteralPath $py)) { return '' }
    # sys.argv, not a quoted literal: PS 5.1 native-argument quoting strips inner double quotes.
    $v = & $py -c 'import importlib.metadata as m,sys; print(m.version(sys.argv[1]))' 'aktor-verify' 2>$null
    if ($LASTEXITCODE -eq 0) { return (($v | Select-Object -First 1) -join '').Trim() }
    return ''
}
function Find-VsInstall {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        foreach ($extra in @(@(), @('-prerelease'))) {
            $p = & $vswhere -latest @extra -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1
            if ($p -and (Test-Path -LiteralPath (Join-Path $p.Trim() 'Common7\Tools\VsDevCmd.bat'))) { return $p.Trim() }
        }
    }
    $roots = @('C:\Program Files\Microsoft Visual Studio', 'C:\Program Files (x86)\Microsoft Visual Studio') | Where-Object { Test-Path -LiteralPath $_ }
    $candidates = foreach ($root in $roots) {
        Get-ChildItem -LiteralPath $root -Recurse -Depth 4 -Filter 'VsDevCmd.bat' -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -like '*Common7\Tools\VsDevCmd.bat' }
    }
    $best = @($candidates | Sort-Object FullName -Descending | Select-Object -First 1)
    if ($best.Count -gt 0) {
        $toolsDir = Split-Path -Parent $best[0].FullName
        return Split-Path -Parent (Split-Path -Parent $toolsDir)
    }
    return ''
}
$script:VsPath = ''
function Save-Env {
    $h = @{}
    foreach ($e in (Get-ChildItem env:)) { $h[$e.Name] = $e.Value }
    return $h
}
function Restore-Env([hashtable]$Saved) {
    foreach ($e in (Get-ChildItem env:)) {
        if (-not $Saved.ContainsKey($e.Name)) { Remove-Item -Path "env:$($e.Name)" -ErrorAction SilentlyContinue }
    }
    foreach ($k in $Saved.Keys) { Set-Item -Path "env:$k" -Value $Saved[$k] }
}
function Import-MsvcEnv {
    # nvcc on Windows needs cl.exe (and INCLUDE/LIB) from the VS developer environment; a bare
    # `set PATH=...;%PATH%` in the same cmd line as VsDevCmd expands %PATH% before VsDevCmd runs
    # and clobbers it (measured: every fatbin then fails). Capture `set` from a child cmd instead.
    if (-not $script:VsPath) { return $false }
    $bat = Join-Path $script:VsPath 'Common7\Tools\VsDevCmd.bat'
    $tmp = Join-Path $env:TEMP ("fitq-vsenv-" + $PID + '-' + [guid]::NewGuid().ToString('N') + '.bat')
    [IO.File]::WriteAllText($tmp, "@echo off`r`nchcp 65001 >nul`r`ncall `"$bat`" -arch=x64 -host_arch=x64 >nul 2>&1`r`nset`r`n", [Text.UTF8Encoding]::new($false))
    # The outer quotes make cmd run the quoted path even when TEMP contains spaces.
    $dump = & cmd.exe /d /c "`"$tmp`""
    Remove-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
    foreach ($line in $dump) {
        if ($line -match '^([^=\s][^=]*)=(.*)$') {
            try { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] } catch { }
        }
    }
    return [bool](Get-Command cl -ErrorAction SilentlyContinue)
}
function Invoke-DryOrReal([string]$Print, [scriptblock]$Body) {
    if ($DryRun) { Write-Host "[dry-run] $Print"; return }
    & $Body | Out-Null
}

# ---------------------------------------------------------------- pinned Windows patch series
# The port is defined by the patch bytes in ENGINE_PIN.json (engine.windows.patches). A patch on
# disk that the pin does not list, a listed patch that is missing, or bytes that do not match the
# pinned SHA-256 stops the build: the stamp this script writes claims the pinned patch series.
$PinJson = Get-Content -LiteralPath $PinFile -Raw | ConvertFrom-Json
$PatchShas = @{}
$WindowsPatches = @()
$winPin = $PinJson.engine.windows
if ($winPin -and $winPin.patches) {
    foreach ($prop in $winPin.patches.PSObject.Properties) { $PatchShas[($prop.Name -replace '/', '\')] = [string]$prop.Value }
}
if ($PatchShas.Count -eq 0) {
    $WindowsPatches = @($PatchDirFiles)  # older pin: no hash list; fall back to what is on disk
} else {
    foreach ($rel in @($PatchShas.Keys | Sort-Object)) {
        $full = Join-Path $RootDir $rel
        if (-not (Test-Path -LiteralPath $full)) { Problem "ENGINE_PIN.json lists the patch $rel, but it is missing from this checkout." }
        else { $WindowsPatches += $full }
    }
    foreach ($full in $PatchDirFiles) {
        $rel = 'patches\windows\' + (Split-Path -Leaf $full)
        if (-not $PatchShas.ContainsKey($rel)) { Problem "$full is not listed in ENGINE_PIN.json (engine.windows.patches); refusing to build from unverified patch bytes." }
    }
}

# ---------------------------------------------------------------- requirement checks
if ($HostArch -ne 'x86_64' -and -not $DryRun -and -not $SkipEngine -and -not $EngineBinGiven) {
    Problem "Native Windows TensorFold builds are x86_64 only (Blackwell sm_120 cards); this host reports $HostArch."
}
switch ("$PresetSm`:$HostArch") {
    '120:x86_64' { }
    '121:aarch64' { }
    default { if (-not $DryRun) { Say "WARNING: sm_$PresetSm on a $HostArch host is not a combination this repo has receipts for." } }
}
if (-not $GpuCap -and -not $DryRun -and -not $SkipEngine) {
    Problem "No NVIDIA GPU visible to nvidia-smi (GPU $Gpu). Install the NVIDIA driver for your Blackwell card."
}
if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { Problem "curl.exe is missing (needed to reach Hugging Face and to fetch Zig). It ships with Windows 10 1803+; check PATH." }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Problem "git is missing (needed to fetch TensorFold); install Git for Windows." }

$script:NeedVenv = $false
$script:InstallHfCli = $false
$HfCli = ''

if (-not $SkipEngine) {
    if ($EngineBinGiven) {
        if (-not (Test-Path -LiteralPath $EngineBin) -and -not $DryRun) { Problem "--engine-bin $EngineBin is not an executable file." }
        if (-not $AllowUnpinnedEngine) {
            Problem "--engine-bin $EngineBin`: this script cannot tell which commit a binary it did not build comes from (builds are not byte-reproducible, so the SHA-256 values in ENGINE_PIN.json identify the release gate binaries only, not yours). Drop -EngineBin to build the pinned commit here, or add -AllowUnpinnedEngine and check the running server with tools\token_check.py or tools\verify.ps1."
        }
    } else {
        # CUDA 13.x nvcc: $CUDA_PATH, $CUDA_HOME, C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.* (newest first), then PATH.
        $nvccCandidates = @()
        if ($Nvcc) { $nvccCandidates += $Nvcc }
        else {
            if ($env:CUDA_PATH) { $nvccCandidates += (Join-Path $env:CUDA_PATH 'bin\nvcc.exe') }
            if ($env:CUDA_HOME) { $nvccCandidates += (Join-Path $env:CUDA_HOME 'bin\nvcc.exe') }
            $nvccCandidates += Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*\bin\nvcc.exe' -ErrorAction SilentlyContinue |
                Sort-Object {
                    if ($_.FullName -match '\\CUDA\\v(\d+\.\d+)\\') { [version]$Matches[1] } else { [version]'0.0' }
                } -Descending | ForEach-Object { $_.FullName }
            $onPath = Get-Command nvcc -ErrorAction SilentlyContinue
            if ($onPath) { $nvccCandidates += $onPath.Source }
        }
        $script:NvccRel = ''; $nvccSeen = @()
        if ($Nvcc) {
            if (-not (Test-Path -LiteralPath $Nvcc)) { Problem "--nvcc $Nvcc is not an executable file." }
            else {
                $script:NvccRel = Get-NvccRelease $Nvcc
                if (($script:NvccRel -split '\.')[0] -ne '13') { Problem "--nvcc $Nvcc reports CUDA $($script:NvccRel); TensorFold $($R.ENGINE_COMMIT) needs CUDA $($R.ENGINE_CUDA). Pass -Nvcc with the nvcc of a CUDA 13 toolkit (for example C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\nvcc.exe)." }
                else { Say "nvcc:       $Nvcc (CUDA $($script:NvccRel))" }
            }
        } else {
            foreach ($cand in $nvccCandidates) {
                if (-not (Test-Path -LiteralPath $cand)) { continue }
                $rel = Get-NvccRelease $cand
                if (($rel -split '\.')[0] -eq '13') { $Nvcc = $cand; $script:NvccRel = $rel; break }
                $nvccSeen += "$cand (CUDA $rel)"
            }
            if ($Nvcc) { Say "nvcc:       $Nvcc (CUDA $script:NvccRel)" }
            elseif ($nvccSeen.Count -gt 0) { Problem "No CUDA 13 nvcc found; only $($nvccSeen -join ', '). TensorFold $($R.ENGINE_COMMIT) needs CUDA $($R.ENGINE_CUDA). Install the CUDA 13 toolkit (it needs administrator rights, so this script does not do it), or pass -Nvcc with the nvcc of a CUDA 13 toolkit." }
            else { Problem "CUDA 13.x is missing: no nvcc in `$CUDA_PATH\bin, `$CUDA_HOME\bin, C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*\bin or on PATH. Install the CUDA 13 toolkit (it needs administrator rights, so this script does not do it), or pass -Nvcc <path>." }
        }
        # MSVC: nvcc's host compiler on Windows. Detected via vswhere; the build imports its environment.
        $script:VsPath = Find-VsInstall
        if (-not $script:VsPath) {
            Problem "MSVC was not found (vswhere found no Visual Studio with the VC x86/x64 tools). nvcc on Windows requires cl.exe as its host compiler. Install Visual Studio 2022/2026 (or Build Tools) with 'Desktop development with C++', or point vswhere at it."
        } else {
            $clExe = Get-ChildItem (Join-Path $script:VsPath 'VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe') -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
            if (-not $clExe) { Problem "MSVC tools were found under $script:VsPath but no cl.exe (VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe). Install the MSVC v143+ x64 build tools component." }
            else { Say "msvc:       $($clExe.FullName) (environment imported via VsDevCmd for the build)" }
        }
        # Zig 0.17.0 (Windows zip, SHA-256 pinned above).
        $zigFromToolchain = Join-Path $ToolchainDir "zig-x86_64-windows-$ZigVersionPinned\zig.exe"
        if (-not $Zig) {
            $onPath = Get-Command zig -ErrorAction SilentlyContinue
            foreach ($cand in @($(if ($onPath) { $onPath.Source }), $zigFromToolchain)) {
                if ($cand -and (Test-Path -LiteralPath $cand) -and (Get-ZigVersion $cand) -eq $ZigVersionPinned) { $Zig = $cand; break }
            }
        }
        if ($Zig) {
            $zv = Get-ZigVersion $Zig
            if ($zv -ne $ZigVersionPinned) { Problem "zig at $Zig is version $($zv); TensorFold $EngineCommit builds with Zig $ZigVersionPinned." }
            else { Say "zig:        $Zig ($zv)" }
        } elseif (-not $NoFetchZig) {
            Say "zig:        Zig $ZigVersionPinned not found; it will be fetched into $ToolchainDir (no admin)."
        } else {
            Problem "Zig $ZigVersionPinned is missing. Download it from https://ziglang.org/download/ and pass -Zig <path>, or drop -NoFetchZig."
        }
        if (-not (Test-Path -LiteralPath (Join-Path $EngineDir 'out\native\bin\tensorfold-native.exe'))) {
            $free = Get-FreeGiB $EngineDir
            if ($null -ne $free -and $free -lt $EngineDiskGiB) { Problem "Only $free GiB free for the engine build at $EngineDir; allow about $EngineDiskGiB GiB." }
            elseif ($null -eq $free) { Say "WARNING: could not determine free space for $EngineDir (network or unusual path); skipping the disk check." }
        }
        if (-not $NoGrammar -and (Test-Path -LiteralPath $Xgrammar) -and -not (Test-Path -LiteralPath (Join-Path $Xgrammar '.git'))) {
            Problem "$Xgrammar exists and is not a git checkout of xgrammar. Pass another -Xgrammar, or -NoGrammar."
        }
    }
}

# Packs: which ones must be downloaded, are they on Hugging Face, and is there room?
$DrafterDir = ''
if ($R.DRAFTER_NAME -ne 'off') { $DrafterDir = Join-Path $WeightsDir $R.DRAFTER_NAME }
$script:NeedBytes = [int64]0
$script:Downloads = @()
$script:Pending = @()
$script:SourceLines = @()   # "name`tbytes`tsha256"
$script:SourceFetch = @()
$script:SourceAbsent = @()
$HfListingDir = Join-Path $env:TEMP ("fitq-hf-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $HfListingDir | Out-Null

function Test-Pack([string]$Name, [string]$Repo, [string]$File, [int64]$Bytes, [string]$Status, [string]$Dir) {
    $f = Join-Path $Dir $File
    if (Test-Path -LiteralPath $f) {
        $have = (Get-Item -LiteralPath $f).Length
        if ($have -ne $Bytes) { Problem "$f is $have bytes, but the pinned $Name is $Bytes bytes. Move the incomplete or foreign file away and re-run." }
        return
    }
    $listing = Join-Path $HfListingDir "$Name.json"
    Hf-Api $Repo $listing
    if ($script:HttpCode -eq '200') {
        $script:Downloads += $Name
        $script:NeedBytes += $Bytes
    } elseif ($Status -eq 'not-released' -and $script:HttpCode -ne '000') {
        $script:Pending += $Name
    } else {
        Problem "$(Hf-ErrorText $Repo) Check the network and https://huggingface.co/$Repo, then re-run."
    }
}

# The pack header's meta.source_files list (size+SHA-256 per file) is what TensorFold checks;
# read it from the local file or the first bytes on Hugging Face, never hard-coded.
function Test-PackSources([string]$Name, [string]$Repo, [string]$File, [string]$Dir) {
    $hdr = Join-Path $Dir $File
    $listing = Join-Path $HfListingDir "$Name.json"
    $localHdr = $hdr
    if (-not (Test-Path -LiteralPath $hdr)) {
        if (-not (Test-Path -LiteralPath $listing)) { return }
        $localHdr = Join-Path $HfListingDir "$Name.header"
        Invoke-HttpGet "https://huggingface.co/$Repo/resolve/main/$File" $localHdr @('--max-time', '60', '-r', '0-15', '--max-filesize', '1048576')
        if ($script:HttpCode -notin @('206', '200')) { Problem "Could not read the header of $Repo/$File. $(Hf-ErrorText $Repo)"; return }
        $lenOut = & python $Helper --pin $PinFile header-length $localHdr 2>$null
        if ($LASTEXITCODE -ne 0) { Problem "$Repo/$File does not start with a FITQ header."; return }
        $len = [int64]($lenOut | Select-Object -First 1)
        Invoke-HttpGet "https://huggingface.co/$Repo/resolve/main/$File" $localHdr @('--max-time', '600', '-r', "0-$($len + 15)", '--max-filesize', "$($len + 16 + 1048576)")
        if ($script:HttpCode -notin @('206', '200')) { Problem "Could not read the header of $Repo/$File. $(Hf-ErrorText $Repo)"; return }
    }
    if (-not (Test-Path -LiteralPath $listing) -or (Get-Item -LiteralPath $listing).Length -eq 0) {
        Hf-Api $Repo $listing
        if ($script:HttpCode -ne '200') { New-Item -ItemType File -Force $listing | Out-Null }
    }
    $srcArgs = @($Helper, '--pin', $PinFile, 'sources', $localHdr)
    if ((Test-Path -LiteralPath $listing) -and (Get-Item -LiteralPath $listing).Length -gt 0) { $srcArgs += @('--hf-listing', $listing) }
    $out = & python @srcArgs 2>$null
    if ($LASTEXITCODE -ne 0) { Problem "Could not read the source file list from the header of $localHdr."; return }
    foreach ($line in $out) {
        if (-not $line) { continue }
        $t = $line -split "`t"
        if ($t.Count -lt 4) { continue }
        $n, $b, $s, $on = $t[0], $t[1], $t[2], $t[3]
        $entry = "$n`t$b`t$s"
        if (Test-Path -LiteralPath (Join-Path $Dir $n)) { $script:SourceLines += $entry }
        elseif ($on -eq '1') { $script:SourceLines += $entry; $script:SourceFetch += $n }
        elseif ($on -eq '0') { $script:SourceAbsent += $n }
        else { Problem "$Dir is missing $n, which the header of $File lists as a source file, and $Repo cannot be listed on Hugging Face to fetch it. Copy it into $Dir (sizes and SHA-256 must match the header) and re-run." }
    }
}

if (-not $SkipWeights) {
    Test-Pack $R.PACK_NAME $R.PACK_REPO $R.PACK_FILE ([int64]$R.PACK_BYTES) $R.PACK_STATUS $PackDir
    if ($DrafterDir) { Test-Pack $R.DRAFTER_NAME $R.DRAFTER_REPO $R.DRAFTER_FILE ([int64]$R.DRAFTER_BYTES) $R.DRAFTER_STATUS $DrafterDir }
    Test-PackSources $R.PACK_NAME $R.PACK_REPO $R.PACK_FILE $PackDir
    if ($script:SourceAbsent.Count -gt 0) { Say "Source files: the header also lists $($script:SourceAbsent -join ', '), which $($R.PACK_REPO) does not ship; skipped, TensorFold $($EngineCommit.Substring(0,8)) loads the pack without it." }
    if ($script:SourceFetch.Count -gt 0) { Say "Source files: the pack header also lists $($script:SourceFetch -join ', '); they are downloaded with the pack." }
    if ($script:Downloads.Count -gt 0 -or $script:SourceFetch.Count -gt 0) {
        $hfCmd = Get-Command hf -ErrorAction SilentlyContinue
        if (-not $hfCmd) { $hfCmd = Get-Command huggingface-cli -ErrorAction SilentlyContinue }
        if ($hfCmd) { $HfCli = $hfCmd.Source }
        elseif (Test-Path -LiteralPath (Join-Path $Venv 'Scripts\hf.exe')) { $HfCli = Join-Path $Venv 'Scripts\hf.exe' }
        if (-not $HfCli) {
            Say "hf:         Hugging Face CLI not found; it will be installed into $Venv (no admin)."
            $script:NeedVenv = $true; $script:InstallHfCli = $true
        }
        $needGiB = [math]::Ceiling($script:NeedBytes / 1GB) + 2
        $free = Get-FreeGiB $WeightsDir
        if ($null -ne $free -and $free -lt $needGiB) { Problem "Only $free GiB free at $WeightsDir; the download needs about $needGiB GiB ($($script:Downloads -join ', '))." }
        elseif ($null -eq $free) { Say "WARNING: could not determine free space for $WeightsDir (network or unusual path); skipping the disk check." }
    }
}

if (-not $SkipAktorVerify) {
    $script:NeedVenv = $true
    if ($AktorVerifyWheel) {
        if (-not (Test-Path -LiteralPath $AktorVerifyWheel)) { Problem "-AktorVerifyWheel $AktorVerifyWheel does not exist." }
    } elseif ((Get-AktorVerifyInstalled) -ne $AktorVerifyVersion) {
        Invoke-HttpGet $AktorVerifyWheelUrl 'NUL' @('-I', '--max-time', '30')
        if ($script:HttpCode -ne '200') {
            Problem "aktor-verify $AktorVerifyVersion, the tested version of the benchmark tool, could not be downloaded ($AktorVerifyWheelUrl`: $($script:HttpErr) HTTP $($script:HttpCode)). Check the network and re-run, pass -AktorVerifyWheel <file> with that wheel, or pass -SkipAktorVerify to install without the benchmark tool."
        }
    }
}
if ($script:NeedVenv -and -not (Test-Path -LiteralPath (Get-VenvPython))) {
    Say "venv:       python can create the tools environment at $Venv"
}

if ($script:Pending.Count -gt 0) {
    foreach ($p in $script:Pending) { Write-Host "[install] $p is not released on Hugging Face. Preset $($R.PRESET_NAME) cannot be installed from Hugging Face today." -ForegroundColor Yellow }
    Write-Host "[install] Use a released preset (see .\scripts\install.ps1 -ListPresets), or pass -Model <folder> with your own copy of the pack (or place it in $WeightsDir\<pack name>\) and re-run; its SHA-256 must match ENGINE_PIN.json." -ForegroundColor Yellow
    Remove-Item -LiteralPath $HfListingDir -Recurse -Force -ErrorAction SilentlyContinue
    exit 3
}
if ($script:Problems.Count -gt 0) {
    if ($DryRun) {
        Write-Host "[dry-run] A real run would stop here. Missing on this machine:"
        foreach ($p in $script:Problems) { Write-Host "  - $p" }
    } else {
        Write-Host "[install] Cannot continue. Fix these first:"
        foreach ($p in $script:Problems) { Write-Host "  - $p" }
        Remove-Item -LiteralPath $HfListingDir -Recurse -Force -ErrorAction SilentlyContinue
        exit 1
    }
}

# ---------------------------------------------------------------- Python environment and aktor-verify
function Ensure-Venv {
    if (-not (Test-Path -LiteralPath (Get-VenvPython))) {
        Say "Creating the tools environment $Venv"
        Invoke-DryOrReal "python -m venv `"$Venv`"" { & python -m venv $Venv; if ($LASTEXITCODE -ne 0) { Die "python -m venv failed; a venv-capable Python 3.11+ is required." } }
    }
}
if ($script:NeedVenv) { Ensure-Venv }
if ($script:InstallHfCli) {
    Say "Installing the Hugging Face CLI into $Venv"
    $pip = Join-Path $Venv 'Scripts\pip.exe'
    Invoke-DryOrReal "& `"$pip`" install --disable-pip-version-check -q `"$HfCliRequirement`"" { & $pip install --disable-pip-version-check -q $HfCliRequirement; if ($LASTEXITCODE -ne 0) { Die "pip install $HfCliRequirement failed (error above)." } }
    $HfCli = Join-Path $Venv 'Scripts\hf.exe'
}
if ($SkipAktorVerify) {
    Say "Skipping the benchmark tool (-SkipAktorVerify)."
} elseif ((Get-AktorVerifyInstalled) -eq $AktorVerifyVersion -and -not $AktorVerifyWheel) {
    Say "aktor-verify $AktorVerifyVersion already installed in $Venv"
} else {
    $wheel = $AktorVerifyWheel
    if (-not $wheel) {
        $wheelDir = Join-Path $Venv 'wheels'
        $wheel = Join-Path $wheelDir $AktorVerifyWheelName
        Say "Downloading aktor-verify $AktorVerifyVersion from $AktorVerifyWheelUrl"
        Invoke-DryOrReal "curl.exe -fL --retry 3 -o `"$wheel`" `"$AktorVerifyWheelUrl`"" {
            New-Item -ItemType Directory -Force $wheelDir | Out-Null
            & curl.exe -fL --retry 3 -o $wheel $AktorVerifyWheelUrl
            if ($LASTEXITCODE -ne 0) { Die "downloading the aktor-verify wheel failed (error above)." }
        }
    }
    if ($DryRun) {
        Write-Host "[dry-run] sha256($wheel) == $AktorVerifyWheelSha256"
    } else {
        $avSha = Get-Sha256 $wheel
        if ($avSha -ne $AktorVerifyWheelSha256) { Die "aktor-verify wheel $wheel has SHA-256 $avSha, but the tested $AktorVerifyVersion wheel is $AktorVerifyWheelSha256. Not installing it." }
        Say "aktor-verify wheel SHA-256 OK: $avSha"
    }
    $pip = Join-Path $Venv 'Scripts\pip.exe'
    Invoke-DryOrReal "& `"$pip`" install --disable-pip-version-check -q --force-reinstall `"$wheel`"" {
        & $pip install --disable-pip-version-check -q --force-reinstall $wheel
        if ($LASTEXITCODE -ne 0) { Die "pip install of the aktor-verify wheel failed (error above)." }
    }
    if (-not $DryRun) {
        if ((Get-AktorVerifyInstalled) -ne $AktorVerifyVersion) { Die "aktor-verify did not install as version $AktorVerifyVersion into $Venv." }
        Say "aktor-verify $AktorVerifyVersion installed in $Venv"
    }
}

# ---------------------------------------------------------------- engine
$StampName = '.fitq-engine-stamp'
$GrammarState = ''
$script:EngineBinActualSha = ''

function Get-GrammarLibOf([string]$Exe) {
    $d = Split-Path -Parent $Exe
    $cand1 = Join-Path $d "..\lib\$GrammarLib"
    $cand2 = Join-Path $d $GrammarLib
    foreach ($c in @($cand1, $cand2)) {
        $full = [IO.Path]::GetFullPath($c)
        if (Test-Path -LiteralPath $full) { return $full }
    }
    return ''
}
function Test-GitClean([string]$Dir) {
    $s = & git -C $Dir status --porcelain --untracked-files=no 2>$null
    return (-not $s)
}
function Assert-WindowsPatchShas {
    if ($PatchShas.Count -eq 0) { return }
    foreach ($full in $WindowsPatches) {
        $rel = 'patches\windows\' + (Split-Path -Leaf $full)
        $sha = Get-Sha256 $full
        if ($sha -ne $PatchShas[$rel]) { Die "$full has SHA-256 $sha, but ENGINE_PIN.json pins $($PatchShas[$rel]). Refusing to build from unverified patch bytes; restore the pinned patch file." }
    }
}
function Test-TreeMatchesPatched([string]$Dir, [string]$BaseRef, [switch]$CompareHead) {
    if ($WindowsPatches.Count -eq 0) { return $false }
    # Exactness check via a temporary index: apply the pinned patch series onto $BaseRef in a scratch
    # index and compare against either the working tree or HEAD without touching the real index/tree.
    $tmpIdx = Join-Path $env:TEMP ("fitq-idx-" + $PID + '-' + [guid]::NewGuid().ToString('N'))
    $prevIdx = [Environment]::GetEnvironmentVariable('GIT_INDEX_FILE', 'Process')
    try {
        $env:GIT_INDEX_FILE = $tmpIdx
        & git -C $Dir read-tree $BaseRef 2>$null
        if ($LASTEXITCODE -ne 0) { return $false }
        foreach ($patch in $WindowsPatches) {
            & git -C $Dir apply --cached $patch 2>$null
            if ($LASTEXITCODE -ne 0) { return $false }
        }
        if ($CompareHead) { & git -C $Dir diff --cached --quiet HEAD 2>$null }
        else { & git -C $Dir diff --quiet 2>$null }
        return ($LASTEXITCODE -eq 0)
    } finally {
        if ($null -eq $prevIdx) { Remove-Item -Path 'env:GIT_INDEX_FILE' -ErrorAction SilentlyContinue }
        else { $env:GIT_INDEX_FILE = $prevIdx }
        Remove-Item -LiteralPath $tmpIdx -ErrorAction SilentlyContinue
    }
}
function Test-PinnedTree([string]$Dir) {
    if (Test-GitClean $Dir) { return $true }
    # Staged changes are never part of the pinned patch state.
    & git -C $Dir diff --cached --quiet 2>$null
    if ($LASTEXITCODE -ne 0) { return $false }
    return (Test-TreeMatchesPatched $Dir 'HEAD')
}
function Test-PinnedBranch([string]$Dir, [string]$BaseCommit) {
    if (-not (Test-GitClean $Dir)) { return $false }
    & git -C $Dir diff --cached --quiet 2>$null
    if ($LASTEXITCODE -ne 0) { return $false }
    & git -C $Dir cat-file -e "$BaseCommit^{commit}" 2>$null
    if ($LASTEXITCODE -ne 0) { return $false }
    return (Test-TreeMatchesPatched $Dir $BaseCommit -CompareHead)
}
function Apply-WindowsPatches([string]$Dir) {
    if ($WindowsPatches.Count -eq 0) { return }
    Assert-WindowsPatchShas
    if (-not (Test-GitClean $Dir) -and (Test-PinnedTree $Dir)) { Say "Windows patches already applied in $Dir"; return }
    foreach ($patch in $WindowsPatches) {
        Say "Applying $(Split-Path -Leaf $patch) to the TensorFold checkout"
        Invoke-DryOrReal "git -C `"$Dir`" apply `"$patch`"" {
            & git -C $Dir apply $patch
            if ($LASTEXITCODE -ne 0) { Die "applying $patch failed (error above). The checkout may have drifted from the pinned commit; delete $Dir and re-run, or apply it by hand." }
        }
    }
}
function Fetch-Zig {
    $url = "https://ziglang.org/download/$ZigVersionPinned/zig-x86_64-windows-$ZigVersionPinned.zip"
    $zip = Join-Path $ToolchainDir "zig-x86_64-windows-$ZigVersionPinned.zip"
    Say "Fetching Zig $ZigVersionPinned from $url"
    Invoke-DryOrReal "curl.exe -fL --retry 3 -o `"$zip`" `"$url`"" {
        New-Item -ItemType Directory -Force $ToolchainDir | Out-Null
        & curl.exe -fL --retry 3 -o $zip $url
        if ($LASTEXITCODE -ne 0) { Die "downloading Zig failed (error above)." }
    }
    if (-not $DryRun) {
        if ((Get-Sha256 $zip) -ne $ZigSha256WindowsX64) { Die "Zig zip SHA-256 mismatch for $zip (expected $ZigSha256WindowsX64). Move it away and re-run." }
    }
    Invoke-DryOrReal "Expand-Archive `"$zip`" -DestinationPath `"$ToolchainDir`"" {
        Expand-Archive -Force $zip -DestinationPath $ToolchainDir
    }
    $script:Zig = Join-Path $ToolchainDir "zig-x86_64-windows-$ZigVersionPinned\zig.exe"
}
function Note-EngineBin([string]$Bin, [bool]$BuiltHere) {
    $shaText = ''
    if (-not $DryRun) {
        $script:EngineBinActualSha = Get-Sha256 $Bin
        $shaText = " (SHA-256 $($script:EngineBinActualSha))"
    }
    if ($BuiltHere) {
        Say "Engine built from the pinned commit $EngineCommit$shaText. A fresh build hashes differently from the gate binaries in ENGINE_PIN.json, which is expected; check it by running it (tools\token_check.py or tools\verify.ps1)."
    } elseif ($AllowUnpinnedEngine) {
        Say "WARNING: using $Bin$shaText as given (-AllowUnpinnedEngine). Its source commit is not checked; check the running server with tools\token_check.py or tools\verify.ps1."
    }
}
function Grammar-Fail([string]$Msg) {
    Die "$Msg (error above). $GrammarLib is what structured output and tool calls with tool_choice `"required`" or a named function need. Fix the error and re-run, or pass -NoGrammar to install without them (those requests then return HTTP 400)."
}
function Build-Grammar {
    $xg = $Xgrammar
    if (Test-Path -LiteralPath (Join-Path $xg '.git')) {
        Say "Using the xgrammar checkout $xg"
        if (-not $DryRun -and -not (Test-GitClean $xg)) { Die "$xg has local changes. Use a clean xgrammar $($R.XGRAMMAR_TAG) checkout (-Xgrammar), or -NoGrammar." }
    } else {
        Say "Fetching xgrammar $($R.XGRAMMAR_TAG) with its submodules into $xg"
        $parent = Split-Path -Parent $xg
        Invoke-DryOrReal "git clone --branch $($R.XGRAMMAR_TAG) --recurse-submodules `"$($R.XGRAMMAR_REPO)`" `"$xg`"" {
            New-Item -ItemType Directory -Force $parent | Out-Null
            & git -c advice.detachedHead=false clone --branch $R.XGRAMMAR_TAG --recurse-submodules $R.XGRAMMAR_REPO $xg
            if ($LASTEXITCODE -ne 0) { Grammar-Fail "Cloning xgrammar $($R.XGRAMMAR_TAG) failed" }
        }
    }
    if ($DryRun) {
        Write-Host "[dry-run] git -C `"$xg`" rev-parse HEAD  # must equal $($R.XGRAMMAR_COMMIT) (xgrammar $($R.XGRAMMAR_TAG))"
    } else {
        $head = (& git -C $xg rev-parse HEAD 2>$null | Select-Object -First 1)
        if ($head -ne $R.XGRAMMAR_COMMIT) { Die "$xg is at $($head), but xgrammar $($R.XGRAMMAR_TAG) is $($R.XGRAMMAR_COMMIT). Pass a checkout of that tag with -Xgrammar, or -NoGrammar." }
        & git -C $xg submodule update --init --recursive
        if ($LASTEXITCODE -ne 0) { Grammar-Fail "Fetching xgrammar's submodules failed" }
    }
    Say "Building $GrammarLib from xgrammar $($R.XGRAMMAR_TAG)"
    Invoke-DryOrReal "(cd `"$EngineDir`"; & `"$Zig`" build grammar -Doptimize=safe `"-Dnvcc=$Nvcc`" `"-Dsm=$PresetSm`" `"-Dxgrammar=$xg`" -p out)" {
        Push-Location $EngineDir
        try {
            & $Zig build grammar -Doptimize=safe "-Dnvcc=$Nvcc" "-Dsm=$PresetSm" "-Dxgrammar=$xg" -p out
            if ($LASTEXITCODE -ne 0) { Grammar-Fail "zig build grammar failed" }
        } finally { Pop-Location }
    }
    if ($DryRun) { $script:GrammarState = 'built'; return }
    $lib = Get-GrammarLibOf $EngineBin
    if (-not $lib) { Grammar-Fail "zig build grammar finished, but $EngineDir\out\native\lib\$GrammarLib is missing" }
    Say "Grammar library: $lib (xgrammar $($R.XGRAMMAR_TAG), $($R.XGRAMMAR_COMMIT), SHA-256 $(Get-Sha256 $lib))"
    $script:GrammarState = 'built'
}

if ($SkipEngine) {
    Say "Skipping the engine (-SkipEngine)."
} elseif ($EngineBinGiven) {
    Note-EngineBin $EngineBin $false
    if ($NoGrammar) { $GrammarState = 'skipped' }
    else {
        $gp = Get-GrammarLibOf $EngineBin
        if ($gp) { Say "Grammar library: $gp"; $GrammarState = 'present' }
        else {
            Say "WARNING: no $GrammarLib beside $EngineBin (in ..\lib or its own folder). This installer builds it only together with the engine: drop -EngineBin, or build it in the checkout this binary came from with: zig build grammar -Dxgrammar=<xgrammar $($R.XGRAMMAR_TAG) checkout> (same -D flags and -p as the engine build)."
            $GrammarState = 'missing'
        }
    }
} else {
    if (-not $Zig) { Fetch-Zig }
    $script:UnpinnedEngineBuild = $false
    $pinnedBranchMatch = $false
    if ((Test-Path -LiteralPath (Join-Path $EngineDir '.git'))) {
        $head = (& git -C $EngineDir rev-parse HEAD 2>$null | Select-Object -First 1)
        if ($WindowsPatches.Count -gt 0) { Assert-WindowsPatchShas }
        if ($head -ne $EngineCommit -and (Test-PinnedBranch $EngineDir $EngineCommit)) {
            $pinnedBranchMatch = $true
            Say "Verified engine branch in $EngineDir (HEAD $head equals pinned $EngineCommit + Windows patches)"
        } elseif ($AllowUnpinnedEngine) {
            $script:UnpinnedEngineBuild = $true
            Say "Building unpinned engine checkout in $EngineDir at HEAD $head (-AllowUnpinnedEngine; no pinned stamp will be written)"
        } else {
            if (-not (Test-PinnedTree $EngineDir)) {
                Die "$EngineDir has local changes that the pinned patch series does not explain. Use a clean checkout (or another -EngineDir) for a pinned build, or pass -AllowUnpinnedEngine to build this checkout as-is."
            }
            if ($head -ne $EngineCommit) {
                Say "Checking out the pinned commit $EngineCommit in $EngineDir"
                $isShallow = ((& git -C $EngineDir rev-parse --is-shallow-repository 2>$null | Select-Object -First 1) -eq 'true')
                $fetchCmd = if ($isShallow) { "git -C `"$EngineDir`" fetch --depth 1 origin $EngineCommit" } else { "git -C `"$EngineDir`" fetch origin $EngineCommit" }
                Invoke-DryOrReal "$fetchCmd; git -C `"$EngineDir`" checkout --detach $EngineCommit" {
                    if (-not (Test-GitClean $EngineDir)) {
                        # Tree is verified to be HEAD + pinned patches: reverse before switching commits so checkout succeeds.
                        for ($i = $WindowsPatches.Count - 1; $i -ge 0; $i--) {
                            & git -C $EngineDir apply --reverse $WindowsPatches[$i]
                            if ($LASTEXITCODE -ne 0) { Die "reversing $($WindowsPatches[$i]) before checkout failed (error above)." }
                        }
                    }
                    & git -C $EngineDir cat-file -e "$EngineCommit^{commit}" 2>$null
                    if ($LASTEXITCODE -ne 0) {
                        if ($isShallow) { & git -C $EngineDir fetch --depth 1 origin $EngineCommit }
                        else { & git -C $EngineDir fetch origin $EngineCommit }
                        if ($LASTEXITCODE -ne 0) { Die "git fetch of the pinned commit failed (error above)." }
                    }
                    & git -C $EngineDir checkout --detach $EngineCommit
                    if ($LASTEXITCODE -ne 0) { Die "git checkout of the pinned commit failed (error above)." }
                }
            }
        }
    } elseif (Test-Path -LiteralPath $EngineDir) {
        Die "$EngineDir exists and is not a git checkout. Pass another -EngineDir."
    } else {
        Say "Fetching $($R.ENGINE_REPO) @ $EngineCommit"
        Invoke-DryOrReal "git init/fetch/checkout of $($R.ENGINE_REPO) @ $EngineCommit into `"$EngineDir`"" {
            New-Item -ItemType Directory -Force $EngineDir | Out-Null
            & git -C $EngineDir init -q
            & git -C $EngineDir remote add origin $R.ENGINE_REPO
            & git -C $EngineDir fetch --depth 1 origin $EngineCommit
            if ($LASTEXITCODE -ne 0) { Die "git fetch of TensorFold @ $EngineCommit failed (error above)." }
            & git -C $EngineDir checkout -q --detach FETCH_HEAD
            if ($LASTEXITCODE -ne 0) { Die "git checkout of TensorFold @ $EngineCommit failed (error above)." }
        }
    }
    if (-not $pinnedBranchMatch -and -not $script:UnpinnedEngineBuild) {
        if (-not $DryRun) {
            $actual = (& git -C $EngineDir rev-parse HEAD 2>$null | Select-Object -First 1)
            if ($actual -ne $EngineCommit) { Die "pinned commit mismatch in $EngineDir`: expected $EngineCommit, got $actual." }
            Say "Verified engine commit: $actual"
        } else {
            Write-Host "[dry-run] git -C `"$EngineDir`" rev-parse HEAD  # must equal $EngineCommit"
        }
        Apply-WindowsPatches $EngineDir
    }
    Say "Building tensorfold-native.exe for sm_$PresetSm (the MSVC environment is imported first; a full build takes several minutes)"
    Invoke-DryOrReal "(cd `"$EngineDir`"; & `"$Zig`" build native -Doptimize=safe `"-Dnvcc=$Nvcc`" `"-Dsm=$PresetSm`" -p out)" {
        # Import-MsvcEnv writes into this process's environment (scripts run in the caller's
        # session). Snapshot and restore it so a later shell is not left with INCLUDE/LIB/PATH of
        # the VS developer prompt.
        $envBefore = Save-Env
        try {
            if (-not (Import-MsvcEnv)) { Die "MSVC environment import failed: cl.exe is not on PATH after VsDevCmd. Check the Visual Studio C++ tools installation under $script:VsPath." }
            Push-Location $EngineDir
            try {
                & $Zig build native -Doptimize=safe "-Dnvcc=$Nvcc" "-Dsm=$PresetSm" -p out
                if ($LASTEXITCODE -ne 0) { Die "zig build native failed (error above). On Windows every nvcc fatbin needs cl.exe on PATH - this script imports the VsDevCmd environment before building; if you run zig by hand, do the same." }
            } finally { Pop-Location }
        } finally { Restore-Env $envBefore }
    }
    $EngineBin = Join-Path $EngineDir 'out\native\bin\tensorfold-native.exe'
    if (-not $DryRun -and -not (Test-Path -LiteralPath $EngineBin)) { Die "the build finished but $EngineBin is missing." }
    Note-EngineBin $EngineBin (-not $script:UnpinnedEngineBuild)
    if (-not $DryRun) {
        $stampPath = Join-Path (Split-Path -Parent $EngineBin) $StampName
        if ($script:UnpinnedEngineBuild) {
            Remove-Item -LiteralPath $stampPath -ErrorAction SilentlyContinue
        } else {
            $stamp = "commit=$EngineCommit`nsm=$PresetSm`nsha256=$script:EngineBinActualSha`n"
            foreach ($rel in @($PatchShas.Keys | Sort-Object)) {
                $stamp += "patch=$rel`:$($PatchShas[$rel])`n"
            }
            Set-Content -LiteralPath $stampPath -Value $stamp -Encoding Ascii -NoNewline
        }
    }
    if ($NoGrammar) {
        Say "Skipping $GrammarLib (-NoGrammar)."
        $GrammarState = 'skipped'
    } else {
        Build-Grammar
    }
}

# ---------------------------------------------------------------- packs
function Download-Pack([string]$Name, [string]$Repo, [string]$Dir, [string[]]$Files) {
    Say "Downloading $Repo into $Dir"
    Invoke-DryOrReal "New-Item -ItemType Directory -Force `"$Dir`"; & `"$HfCli`" download $Repo $($Files -join ' ') --local-dir `"$Dir`"" {
        New-Item -ItemType Directory -Force $Dir | Out-Null
    }
    if ($DryRun) { return }
    foreach ($attempt in 1..3) {
        & $HfCli download $Repo @Files --local-dir $Dir
        if ($LASTEXITCODE -eq 0) { return }
        if ($attempt -lt 3) {
            Say "hf download of $Repo failed (attempt $attempt of 3, error above); retrying in $(10*$attempt) s"
            Start-Sleep -Seconds (10 * $attempt)
        }
    }
    Die "hf download of $Repo failed 3 times (error above). Check the network and re-run; finished files are kept and verified."
}
function Test-PackFile([string]$Name, [string]$File, [int64]$Bytes, [string]$Sha, [string]$Dir, [string[]]$Files) {
    $f = Join-Path $Dir $File
    if ($DryRun) {
        Write-Host "[dry-run] sha256($f) == $Sha ($Bytes bytes); companions: $($Files -join ', ')"
        return
    }
    if ((Get-Item -LiteralPath $f).Length -ne $Bytes) { Die "$f has the wrong size (expected $Bytes bytes). Move it away and re-run." }
    Say "Verifying SHA-256 of $f (cached after the first run)"
    if ((Get-CachedSha256 $f) -ne $Sha) { Die "SHA-256 mismatch for $f (expected $Sha). The file is corrupt; move it away and re-run." }
    $sidecar = "$f.sha256"
    if (Test-Path -LiteralPath $sidecar) {
        $listed = ((Get-Content -LiteralPath $sidecar -First 1) -split '\s+')[0]
        if ($listed -ne $Sha) { Die "$sidecar lists $listed, ENGINE_PIN.json pins $Sha. Report this to the maintainers." }
    }
    $missing = @($Files | Where-Object { $_ -notlike '*.sha256' -and -not (Test-Path -LiteralPath (Join-Path $Dir $_)) })
    if ($missing.Count -gt 0) { Die "$Dir is missing $($missing -join ', '). TensorFold loads the folder, not the bare .fitq file; re-run to fetch them." }
    Say "SHA-256 OK: $Name ($Sha)"
}
function Test-SourceFiles([string]$Dir) {
    if ($script:SourceLines.Count -eq 0) { return }
    foreach ($line in $script:SourceLines) {
        $t = $line -split "`t"
        $n, $b, $s = $t[0], $t[1], $t[2]
        if ($DryRun) { Write-Host "[dry-run] sha256($Dir\$n) == $s ($b bytes, from the pack header)"; continue }
        $f = Join-Path $Dir $n
        if (-not (Test-Path -LiteralPath $f)) { Die "$f is missing; the pack header lists it as a source file. Re-run to fetch it." }
        if ((Get-Item -LiteralPath $f).Length -ne [int64]$b -or (Get-Sha256 $f) -ne $s) { Die "$f differs from the pack header (expected $b bytes, SHA-256 $s). TensorFold would refuse the folder; move the file away and re-run." }
    }
    Say "Source files OK: $($script:SourceLines.Count) files match the pack header"
}
function Ensure-Pack([string]$Name, [string]$Repo, [string]$File, [int64]$Bytes, [string]$Sha, [string]$Dir, [string[]]$Files) {
    if ($script:Downloads -contains $Name) {
        Download-Pack $Name $Repo $Dir $Files
    } else {
        Say "Reusing $Dir\$File (never re-downloaded)"
        $fetch = @($Files | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Dir $_)) })
        if ($fetch.Count -gt 0) {
            Hf-Api $Repo 'NUL'
            if ($script:HttpCode -eq '200') {
                Download-Pack $Name $Repo $Dir $fetch
            }
        }
    }
    Test-PackFile $Name $File $Bytes $Sha $Dir $Files
}

if ($SkipWeights) {
    Say "Skipping packs (-SkipWeights)."
} else {
    if (-not $DryRun) { New-Item -ItemType Directory -Force $WeightsDir | Out-Null }
    $packAll = @($R.PACK_FILES)
    foreach ($line in $script:SourceLines) {
        $n = ($line -split "`t")[0]
        if ($packAll -notcontains $n) { $packAll += $n }
    }
    Ensure-Pack $R.PACK_NAME $R.PACK_REPO $R.PACK_FILE ([int64]$R.PACK_BYTES) $R.PACK_SHA256 $PackDir $packAll
    Test-SourceFiles $PackDir
    if ($DrafterDir) {
        Ensure-Pack $R.DRAFTER_NAME $R.DRAFTER_REPO $R.DRAFTER_FILE ([int64]$R.DRAFTER_BYTES) $R.DRAFTER_SHA256 $DrafterDir @($R.DRAFTER_FILES)
    }
}

Remove-Item -LiteralPath $HfListingDir -Recurse -Force -ErrorAction SilentlyContinue

$GrammarGap = ''
if ($GrammarState -in @('skipped', 'missing')) {
    $GrammarGap = "Not available on this install: structured output (response_format json_object or json_schema, guided_*) and tool calls with tool_choice `"required`" or a named function; the server refuses them with HTTP 400 until $GrammarLib sits in the engine's ..\lib. Plain chat works. Re-run without -NoGrammar (and without -EngineBin) to build it."
}

$StartCmd = ".\tools\start.ps1 -Preset $($R.PRESET_NAME)"
$DefaultEngineBin = Join-Path $RootDir 'engine\TensorFold\out\native\bin\tensorfold-native.exe'
if ($EngineBin -and ([IO.Path]::GetFullPath($EngineBin) -ne [IO.Path]::GetFullPath($DefaultEngineBin))) {
    $quotedBin = $EngineBin
    $StartCmd += " -EngineBin `"$quotedBin`""
    if ($EngineBinGiven) { $StartCmd += " -AllowUnpinnedEngine" }
}
if ($script:UnpinnedEngineBuild) { $StartCmd += " -AllowUnpinnedEngine" }
if ([IO.Path]::GetFullPath($WeightsDir) -ne [IO.Path]::GetFullPath((Join-Path $RootDir 'weights'))) { $StartCmd += " -WeightsDir `"$WeightsDir`"" }
$ModelFlag = ''
$packDirFull = [IO.Path]::GetFullPath($PackDir)
$defaultPackFull = [IO.Path]::GetFullPath((Join-Path $WeightsDir $R.PACK_NAME))
if ($packDirFull -ne $defaultPackFull) { $ModelFlag = " -Model `"$PackDir`""; $StartCmd += $ModelFlag }

if ($DryRun) {
    if ($GrammarGap) { Write-Host "[dry-run] $GrammarGap" }
    Write-Host "[dry-run] Launch: $StartCmd"
    if (-not $SkipAktorVerify) { Write-Host "[dry-run] Benchmark: .\tools\verify.ps1 -Preset $($R.PRESET_NAME)$ModelFlag" }
    exit 0
}
if ($GrammarGap) { Say "WARNING: $GrammarGap" }
Say "Ready. Start the server with: $StartCmd"
if (-not $SkipAktorVerify) {
    $verifyCmd = ".\tools\verify.ps1 -Preset $($R.PRESET_NAME)"
    if ([IO.Path]::GetFullPath($Venv) -ne [IO.Path]::GetFullPath((Join-Path $RootDir '.venv'))) { $verifyCmd += " -Venv `"$Venv`"" }
    if ([IO.Path]::GetFullPath($WeightsDir) -ne [IO.Path]::GetFullPath((Join-Path $RootDir 'weights'))) { $verifyCmd += " -WeightsDir `"$WeightsDir`"" }
    $verifyCmd += $ModelFlag
    Say "Then benchmark it from a second shell: $verifyCmd"
}
exit 0
