<#
.SYNOPSIS
  Dry-run checks for scripts\install.ps1 / tools\start.ps1 / tools\verify.ps1 on Windows.
.DESCRIPTION
  Mirror of tests\install_dry_run_test.sh + tests\start_dry_run_test.sh for the PowerShell ports.
  No GPU work, no CUDA build and (apart from optional HF listings in install cases that use
  -SkipWeights) no network needed. Run: powershell -ExecutionPolicy Bypass -File tests\windows_dry_run_test.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Continue'
$RootDir = Split-Path -Parent $PSScriptRoot
$Install = Join-Path $RootDir 'scripts\install.ps1'
$Start = Join-Path $RootDir 'tools\start.ps1'
$Verify = Join-Path $RootDir 'tools\verify.ps1'
$Helper = Join-Path $RootDir 'tools\fitq_presets.py'
$Tmp = Join-Path $env:TEMP ("fitq-win-test-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $Tmp | Out-Null

$script:Fails = 0
function Pass([string]$Name) { Write-Host "PASS $Name" }
function Fail([string]$Name, [string]$Out) {
    Write-Host "FAIL $Name"
    if ($Out) { ($Out -split "`n" | Select-Object -Last 6) | ForEach-Object { Write-Host "    $_" } }
    $script:Fails++
}
function Invoke-Script([string]$Path, [string[]]$ScriptArgs) {
    $text = & powershell -NoProfile -ExecutionPolicy Bypass -File $Path @ScriptArgs 2>&1 | Out-String
    return @{ Text = $text; Exit = $LASTEXITCODE }
}
function Clear-TfEnv {
    foreach ($k in @('TF_DFLASH2_SUFFIX', 'TF_FLASHNEXT_PLE_HOLD', 'TENSORFOLD_MEMORY_RESERVE_GIB', 'TF_FITQ_EXPERT_OFFLOAD', 'FITQ_IGNORE_RAM_CHECK')) {
        Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue
    }
}

try {
    # ---- 1. start.ps1 dry-run across all presets (high-RAM mock) ----
    $env:FITQ_HOST_MEM_KIB = "$(64 * 1024 * 1024)"
    $expect = @{
        'rtx-pro-6000'          = @('--parallel 16', 'Qwen4-35B-A3B-FITQ-4.00bpw', 'TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9', 'TF_DFLASH2_SUFFIX=1', '--drafter ')
        'rtx-pro-6000-5bpw'     = @('--parallel 8', 'Qwen4-35B-A3B-FITQ-5.00bpw', '--name qwen4-35b-a3b', 'TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=9', 'TF_DFLASH2_SUFFIX=1', '--drafter ')
        'rtx-pro-6000-quality'  = @('--parallel 14', 'Qwen4-35B-A3B-FITQ-6.00bpw', 'TF_DFLASH2_SUFFIX=1')
        'dgx-spark'             = @('--parallel 16', 'Qwen4-35B-A3B-FITQ-4.00bpw', 'TF_DFLASH2_SUFFIX=1')
        'dgx-spark-quality'     = @('--context 16384 --parallel 8', 'Qwen4-35B-A3B-FITQ-6.00bpw', 'TF_DFLASH2_SUFFIX=1')
        'rtx-32gb'              = @('--parallel 1', 'TF_DFLASH2_SUFFIX=1', '--drafter ')
        'rtx-32gb-quality'      = @('--parallel 1', 'Qwen4-35B-A3B-FITQ-5.00bpw', 'TF_DFLASH2_SUFFIX=1')
        'rtx-16gb'              = @('--context 131072 --parallel 1', 'TF_FITQ_EXPERT_OFFLOAD=1', 'TF_FITQ_EXPERT_LINES=160', 'TF_FLASHNEXT_PLE_HOLD=mapped', 'TF_DFLASH2_SUFFIX=1')
        'rtx-16gb-64k'          = @('--context 65536 --parallel 1', 'TF_FITQ_EXPERT_OFFLOAD=1', 'TF_FITQ_EXPERT_LINES=176')
        'rtx-16gb-256k'         = @('--context 262144 --parallel 1', 'TF_FITQ_EXPERT_OFFLOAD=1', 'TF_FITQ_EXPERT_LINES=128')
        'rtx-16gb-no-offload'   = @('--context 16384 --parallel 1 --kv-cache fp8 --max-tokens 16384 --no-drafts', 'Qwen4-35B-A3B-FITQ-3.00bpw')
    }
    # Default --max-tokens: 262144 (the engine window ceiling; the engine clamps the server
    # default to the room left in the actually-resolved window), capped at the preset
    # --context when the preset pins a smaller one.
    $expectMaxTokens = @{
        'rtx-pro-6000' = 262144; 'rtx-pro-6000-5bpw' = 262144; 'rtx-pro-6000-quality' = 262144
        'dgx-spark' = 262144; 'dgx-spark-quality' = 16384
        'rtx-32gb' = 262144; 'rtx-32gb-quality' = 262144
        'rtx-16gb' = 131072; 'rtx-16gb-64k' = 65536; 'rtx-16gb-256k' = 262144; 'rtx-16gb-no-offload' = 16384
    }
    foreach ($preset in $expect.Keys) {
        Clear-TfEnv
        $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', $preset)
        $ok = $r.Exit -eq 0 -and $r.Text -match '--kv-cache fp8' -and $r.Text -match "--max-tokens $($expectMaxTokens[$preset])( |$)" -and ([regex]::Matches($r.Text, '--max-tokens')).Count -eq 1 -and $r.Text -notmatch '--prompt-cache-gib' -and $r.Text -notmatch '--no-thinking'
        foreach ($needle in $expect[$preset]) { if ($r.Text -notmatch [regex]::Escape($needle)) { $ok = $false } }
        if ($preset -notin @('rtx-pro-6000', 'rtx-pro-6000-quality', 'dgx-spark') -and $r.Text -match '--parallel 16') { $ok = $false }
        if ($preset -eq 'rtx-16gb-no-offload' -and ($r.Text -match '--drafter' -or $r.Text -match 'TF_FITQ_EXPERT_OFFLOAD=1' -or $r.Text -match 'TF_DFLASH2_SUFFIX=1')) { $ok = $false }
        if ($preset -in @('rtx-pro-6000', 'rtx-pro-6000-5bpw', 'dgx-spark') -and $r.Text -match '--context \d') { $ok = $false }
        if ($preset -ne 'rtx-pro-6000-5bpw' -and $r.Text -match '--name qwen4-35b-a3b') { $ok = $false }
        if ($ok) { Pass "1.$preset default flags" } else { Fail "1.$preset default flags" $r.Text }
    }

    # ---- 2. --bench appends cold flags, keeps suffix on ----
    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-Bench')
    if ($r.Exit -eq 0 -and $r.Text -match '--no-thinking --prompt-cache-gib 0' -and $r.Text -match 'TF_DFLASH2_SUFFIX=1') { Pass "2 rtx-pro-6000 -Bench" } else { Fail "2 rtx-pro-6000 -Bench" $r.Text }

    # ---- 3. extra args (-ExtraArgs; the child-process-safe form of start.sh's `--`) override kv-cache ----
    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-ExtraArgs', '--kv-cache,bf16')
    if ($r.Exit -eq 0 -and $r.Text -match '--kv-cache bf16' -and $r.Text -notmatch '--kv-cache fp8') { Pass "3a --kv-cache bf16 override" } else { Fail "3a --kv-cache bf16 override" $r.Text }

    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-ExtraArgs', '--allowed-origin=https://a,https://b')
    if ($r.Exit -eq 0 -and $r.Text -match [regex]::Escape('--allowed-origin=https://a,https://b')) { Pass "3b --flag=a,b not comma-split" } else { Fail "3b --flag=a,b not comma-split" $r.Text }

    Clear-TfEnv
    $text3c = & powershell -NoProfile -ExecutionPolicy Bypass -Command "& '$Start' -IgnoreCardCheck -DryRun -Preset rtx-pro-6000 '--'" 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -and $text3c -notmatch ' --(\s|$)') { Pass "3c trailing -- emits no stray --" } else { Fail "3c trailing -- emits no stray --" $text3c }

    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000-5bpw', '-ExtraArgs', '--name', 'custom-name')
    if ($r.Exit -eq 0 -and $r.Text -match '--name custom-name' -and $r.Text -notmatch '--name qwen4-35b-a3b') { Pass "3d explicit --name overrides preset serve_name" } else { Fail "3d explicit --name overrides preset serve_name" $r.Text }

    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000-5bpw', '-ExtraArgs', '--max-tokens', '4096')
    if ($r.Exit -eq 0 -and $r.Text -match '--max-tokens 4096' -and $r.Text -notmatch '--max-tokens 262144' -and ([regex]::Matches($r.Text, '--max-tokens')).Count -eq 1) { Pass "3e explicit --max-tokens overrides server default 262144" } else { Fail "3e explicit --max-tokens overrides server default 262144" $r.Text }

    Clear-TfEnv
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000-5bpw', '-Model', (Join-Path $Tmp 'qwen4-35b-a3b'))
    if ($r.Exit -eq 0 -and $r.Text -notmatch '--name qwen4-35b-a3b') { Pass "3f folder named serve_name needs no --name" } else { Fail "3f folder named serve_name needs no --name" $r.Text }

    # ---- 4. low-RAM mock sets PLE_HOLD=mapped; caller anon wins; suffix 0 wins ----
    Clear-TfEnv
    $env:FITQ_HOST_MEM_KIB = "$(32 * 1024 * 1024)"
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000')
    if ($r.Exit -eq 0 -and $r.Text -match 'TF_FLASHNEXT_PLE_HOLD=mapped') { Pass "4a low-RAM PLE_HOLD=mapped" } else { Fail "4a low-RAM PLE_HOLD=mapped" $r.Text }

    Clear-TfEnv
    $env:TF_FLASHNEXT_PLE_HOLD = 'anon'
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000')
    # preset env may still print nothing for PLE_HOLD; the dry command must not contain =mapped
    if ($r.Exit -eq 0 -and $r.Text -notmatch 'TF_FLASHNEXT_PLE_HOLD=mapped') { Pass "4b caller PLE_HOLD=anon respected" } else { Fail "4b caller PLE_HOLD=anon respected" $r.Text }

    Clear-TfEnv
    $env:TF_DFLASH2_SUFFIX = '0'
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-Bench')
    if ($r.Exit -eq 0 -and $r.Text -notmatch 'TF_DFLASH2_SUFFIX=1' -and $r.Text -match '--no-thinking') { Pass "4c caller TF_DFLASH2_SUFFIX=0 respected" } else { Fail "4c caller TF_DFLASH2_SUFFIX=0 respected" $r.Text }
    Clear-TfEnv
    $env:FITQ_HOST_MEM_KIB = "$(64 * 1024 * 1024)"

    # ---- 5. offload RAM floor refuses 16 GiB, accepts realistic 32 GB Windows (~31 GiB) ----
    Clear-TfEnv
    $env:FITQ_HOST_MEM_KIB = "$(16 * 1024 * 1024)"
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-16gb')
    if ($r.Exit -ne 0 -and $r.Text -match 'rtx-16gb-no-offload' -and $r.Text -match '32 GB') { Pass "5a offload RAM floor refuses 16 GiB" } else { Fail "5a offload RAM floor refuses 16 GiB" $r.Text }

    Clear-TfEnv
    $env:FITQ_HOST_MEM_KIB = "$(31 * 1024 * 1024)"
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-16gb')
    if ($r.Exit -eq 0 -and $r.Text -match 'TF_FITQ_EXPERT_OFFLOAD=1') { Pass "5b offload RAM floor accepts 31 GiB (32 GB host)" } else { Fail "5b offload RAM floor accepts 31 GiB (32 GB host)" $r.Text }
    $env:FITQ_HOST_MEM_KIB = "$(64 * 1024 * 1024)"

    # ---- 6. install.ps1 dry-run: plain folder refused, worktree accepted ----
    Clear-TfEnv
    $src = Join-Path $Tmp 'src'; $wt = Join-Path $Tmp 'worktree'
    & git -c user.name=test -c user.email=test -c init.defaultBranch=main init -q $src
    & git -C $src commit -q --allow-empty -m init
    & git -C $src worktree add -q $wt 2>$null
    if (-not (Test-Path -LiteralPath (Join-Path $wt '.git'))) { Write-Host "setup: worktree has no .git file"; exit 1 }

    $r = Invoke-Script $Install @('-DryRun', '-Preset', 'rtx-pro-6000', '-IgnoreCardCheck', '-SkipWeights', '-SkipAktorVerify', '-NoGrammar', '-EngineDir', $wt)
    if ($r.Exit -eq 0 -and $r.Text -match 'Launch: \.\\tools\\start\.ps1 -Preset rtx-pro-6000') { Pass "6a worktree engine dir accepted" } else { Fail "6a worktree engine dir accepted" $r.Text }

    $plain = Join-Path $Tmp 'plain'; New-Item -ItemType Directory -Force $plain | Out-Null
    $r = Invoke-Script $Install @('-DryRun', '-Preset', 'rtx-pro-6000', '-IgnoreCardCheck', '-SkipWeights', '-SkipAktorVerify', '-NoGrammar', '-EngineDir', $plain)
    if ($r.Exit -ne 0 -and $r.Text -match 'is not a git checkout') { Pass "6b plain folder refused" } else { Fail "6b plain folder refused" $r.Text }

    Set-Content -LiteralPath (Join-Path $wt 'dirty.txt') -Value 'untracked-not-tracked' -Encoding Ascii
    & git -C $wt add dirty.txt
    $r = Invoke-Script $Install @('-DryRun', '-Preset', 'rtx-pro-6000', '-IgnoreCardCheck', '-SkipWeights', '-SkipAktorVerify', '-NoGrammar', '-EngineDir', $wt)
    if ($r.Exit -ne 0 -and $r.Text -match 'has local changes') { Pass "6c dirty/staged engine tree refused" } else { Fail "6c dirty/staged engine tree refused" $r.Text }

    $r = Invoke-Script $Install @('-DryRun', '-Preset', 'rtx-pro-6000', '-IgnoreCardCheck', '-SkipWeights', '-SkipAktorVerify', '-NoGrammar', '-AllowUnpinnedEngine', '-EngineDir', $wt)
    if ($r.Exit -eq 0 -and $r.Text -match 'Building unpinned engine checkout' -and $r.Text -match 'Launch: \.\\tools\\start\.ps1 -Preset rtx-pro-6000.*-AllowUnpinnedEngine') { Pass "6d -AllowUnpinnedEngine builds custom engine checkout" } else { Fail "6d -AllowUnpinnedEngine builds custom engine checkout" $r.Text }

    $realEng = Join-Path $RootDir 'engine\TensorFold'
    if (Test-Path -LiteralPath (Join-Path $realEng '.git')) {
        $realHead = (& git -C $realEng rev-parse HEAD 2>$null | Select-Object -First 1)
        $pinCommit = (Get-Content -LiteralPath (Join-Path $RootDir 'ENGINE_PIN.json') -Raw | ConvertFrom-Json).engine.commit
        if ($realHead -and $realHead -ne $pinCommit) {
            $r = Invoke-Script $Install @('-DryRun', '-Preset', 'rtx-pro-6000', '-IgnoreCardCheck', '-SkipWeights', '-SkipAktorVerify', '-NoGrammar', '-EngineDir', $realEng)
            if ($r.Exit -eq 0 -and $r.Text -match 'Verified engine branch') { Pass "6e committed Windows engine branch accepted without detaching" } else { Fail "6e committed Windows engine branch accepted without detaching" $r.Text }
        }
    }

    # ---- 7. fitq_presets.py detect (JSON) across the 5 card classes ----
    $cases = @(
        @('12.1', '', 'dgx-spark', 'covered', 'dgx-spark'),
        @('12.0', '97887', 'rtx-pro-6000', 'covered', 'rtx-pro-6000'),
        @('12.0', '32623', '32gb', 'covered', 'rtx-32gb'),
        @('12.0', '24576', '24gb', 'pending', ''),
        @('12.0', '16311', '16gb', 'covered', 'rtx-16gb')
    )
    foreach ($c in $cases) {
        $a = @($Helper, '--pin', (Join-Path $RootDir 'ENGINE_PIN.json'), 'detect', '--compute-cap', $c[0], '--format', 'json')
        if ($c[1]) { $a += @('--vram-mib', $c[1]) }
        $d = (& python @a | Out-String | ConvertFrom-Json)
        if ($d.DETECT_CLASS -eq $c[2] -and $d.DETECT_STATUS -eq $c[3] -and $d.DETECT_PRESET -eq $c[4]) { Pass "7 detect $($c[0]) $($c[1])" }
        else { Fail "7 detect $($c[0]) $($c[1])" ($d | ConvertTo-Json -Compress) }
    }

    # ---- 8. verify.ps1 dry-run names the manifest + pinned engine version ----
    Clear-TfEnv
    $pinShort = ((Get-Content -LiteralPath (Join-Path $RootDir 'ENGINE_PIN.json') -Raw | ConvertFrom-Json).engine.commit).Substring(0, 8)
    $r = Invoke-Script $Verify @('-Preset', 'rtx-pro-6000', '-DryRun')
    if ($r.Exit -eq 0 -and $r.Text -match 'qwen4-fitq-4\.00bpw\.aktor\.json' -and $r.Text -match "--engine-version $pinShort") { Pass "8 verify.ps1 dry-run" } else { Fail "8 verify.ps1 dry-run" $r.Text }

    # 8b. Bare verify.ps1 defaults match bare start.ps1: preset rtx-pro-6000-5bpw on 127.0.0.1:8080.
    $savedPresetEnv = $env:FITQ_PRESET
    Remove-Item -Path 'env:FITQ_PRESET' -ErrorAction SilentlyContinue
    try {
        $r = Invoke-Script $Verify @('-DryRun')
        if ($r.Exit -eq 0 -and $r.Text -match 'http://127\.0\.0\.1:8080/v1' -and $r.Text -match 'qwen4-fitq-5\.00bpw\.aktor\.json' -and $r.Text -match 'Qwen4-35B-A3B-FITQ-5\.00bpw') { Pass "8b verify.ps1 bare defaults match start.ps1 (rtx-pro-6000-5bpw, port 8080)" } else { Fail "8b verify.ps1 bare defaults match start.ps1 (rtx-pro-6000-5bpw, port 8080)" $r.Text }
    } finally {
        if ($null -ne $savedPresetEnv) { $env:FITQ_PRESET = $savedPresetEnv }
    }

    # ---- 9. start.ps1 stamp validation requires pinned patch hash ----
    Clear-TfEnv
    $pinObj = Get-Content -LiteralPath (Join-Path $RootDir 'ENGINE_PIN.json') -Raw | ConvertFrom-Json
    $binDir = Join-Path $Tmp 'fakebin'; New-Item -ItemType Directory -Force $binDir | Out-Null
    $fakeExe = Join-Path $binDir 'tensorfold-native.exe'
    Set-Content -LiteralPath $fakeExe -Value 'fake-binary-bytes' -Encoding Ascii -NoNewline
    $fakeSha = (Get-FileHash -LiteralPath $fakeExe -Algorithm SHA256).Hash.ToLowerInvariant()
    $stampFile = Join-Path $binDir '.fitq-engine-stamp'

    $badStamp = "commit=$($pinObj.engine.commit)`nsm=120`nsha256=$fakeSha`n"
    Set-Content -LiteralPath $stampFile -Value $badStamp -Encoding Ascii -NoNewline
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-EngineBin', $fakeExe)
    if ($r.Exit -eq 0 -and $r.Text -match 'was not built by scripts\\install\.ps1') { Pass "9a stamp missing patch hash refused" } else { Fail "9a stamp missing patch hash refused" $r.Text }

    $goodStamp = $badStamp
    foreach ($prop in ($pinObj.engine.windows.patches.PSObject.Properties | Sort-Object Name)) {
        $goodStamp += "patch=$(($prop.Name -replace '/', '\')):$($prop.Value)`n"
    }
    Set-Content -LiteralPath $stampFile -Value $goodStamp -Encoding Ascii -NoNewline
    $r = Invoke-Script $Start @('-IgnoreCardCheck', '-DryRun', '-Preset', 'rtx-pro-6000', '-EngineBin', $fakeExe)
    if ($r.Exit -eq 0 -and $r.Text -notmatch 'was not built by scripts\\install\.ps1') { Pass "9b stamp with matching patch hash accepted" } else { Fail "9b stamp with matching patch hash accepted" $r.Text }
}
finally {
    Remove-Item -LiteralPath $Tmp -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path 'env:FITQ_HOST_MEM_KIB' -ErrorAction SilentlyContinue
    Clear-TfEnv
}

if ($script:Fails -eq 0) { Write-Host "All Windows dry-run checks passed."; exit 0 }
Write-Host "$($script:Fails) Windows dry-run check(s) failed."
exit 1
