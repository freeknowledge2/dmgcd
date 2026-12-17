<#
.SYNOPSIS
  DMGCD 2.0 Phase 02: run the Kaggle stages K00, K01, K02, K03 and X00 with the Kaggle CLI only (no browser UI).

.DESCRIPTION
  Every operation is a command; nothing here reads, prints or stores the Kaggle token. Authenticate once per machine
  with `kaggle auth login` (OAuth) or per PowerShell session with $env:KAGGLE_API_TOKEN (see KAGGLE_RUNBOOK_V2.md);
  the token stays outside C:\dev\dmgcd, git, logs and reports.

  Light artefacts only go to the stage folder (default C:\dev\_kaggle_stage\dmgcd_v2): reports, logs, manifests, fold
  lists, benchmark JSON. Imagery, checkpoints and weights stay in the private notebook outputs on Kaggle.

  A stage is pushed only if the downloaded reports of all previous stages have verdict PASS ("gate"). X00 is pushed
  only with at least the X00 budget of GPU quota left and with a hard server-side timeout (kaggle kernels push -t).

.EXAMPLE
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Check -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action UploadCode -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Generate -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Push -Stage K00 -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Status -Stage K00 -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Fetch -Stage K00 -Owner myuser
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action FreezeCommit -Owner myuser    # once, after K02 PASS; then UploadCode again

  Works in Windows PowerShell 5.1 and PowerShell 7: JSON files are written as UTF-8 without BOM, and native commands
  run with ErrorActionPreference 'Continue' (their exit code decides), because 5.1 turns redirected stderr lines into
  terminating errors under 'Stop'.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Check', 'UploadCode', 'Generate', 'Push', 'Status', 'Wait', 'Fetch', 'Gate', 'Quota', 'X00Quota', 'FreezeCommit')]
    [string]$Action,
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Owner,
    [ValidateSet('K00', 'K01', 'K02', 'K03', 'X00')][string]$Stage,
    [string]$Repo = 'C:\dev\dmgcd',
    [string]$StageRoot = 'C:\dev\_kaggle_stage\dmgcd_v2',
    # Total X00 budget in quota hours, INCLUDING failed and repeated runs (ledger x00_spend.json). Owner's cap: 2.0.
    [ValidateRange(0.25, 2.0)][double]$X00QuotaHours = 2.0,
    # Quota hours charged per wall hour on "GPU T4 x2". 2.0 (worst case) until measured with -Action X00Quota.
    [double]$BillingMultiplier = 2.0,
    [string]$CodeMessage = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3.0
$MinCli = [version]'2.2.5'
$Slugs = @{ K00 = 'dmgcd-v2-k00-env'; K01 = 'dmgcd-v2-k01-data'; K02 = 'dmgcd-v2-k02-folds'; K03 = 'dmgcd-v2-k03-pipeline'; X00 = 'dmgcd-v2-x00-gpu' }
$Previous = @{ K00 = @(); K01 = @('K00'); K02 = @('K00', 'K01'); K03 = @('K00', 'K01', 'K02'); X00 = @('K00', 'K01', 'K02', 'K03') }
# Light artefacts only (no .tif / .pt / .pth); the sealed fold-B statistics are never downloaded.
$FetchPattern = '(^|/)(stage_report\.json|stage_log\.txt|env\.json|plan\.json|DATASET_MANIFEST\.json|composition\.csv|prepare_report\.json|' +
    'folds_v2_frozen\.json|fold_[TAB]\.txt|dataset_lock\.json|access_policy_frozen\.json|fold_stats_TA\.json|weights_fetch\.json|' +
    'x00_summary\.json|gpu_util\.csv|microbench_[^/]*\.json|budget_log\.jsonl|run_manifest\.json|train_summary\.json|provenance\.json|' +
    'report[^/]*\.json|per_tile_counts\.csv|eval_summary\.json|[^/]+\.yaml|logs/[^/]+\.txt)$'

$Ledger = Join-Path $StageRoot 'x00_spend.json'

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    # Windows PowerShell 5.1 'Set-Content -Encoding UTF8' writes a BOM, which Python's json.loads rejects.
    $full = [IO.Path]::GetFullPath($Path)
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($full)) | Out-Null
    [IO.File]::WriteAllText($full, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Invoke-Native {
    # Runs a native command; stdout+stderr returned as text when -Capture. The exit code is the only failure signal.
    param([string]$Exe, [string[]]$NArgs, [switch]$Capture, [switch]$AllowFail)
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        if ($Capture) { $out = (& $Exe @NArgs 2>&1 | ForEach-Object { "$_" }) -join "`n" }
        else { & $Exe @NArgs | Out-Host; $out = $null }
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($code -ne 0 -and -not $AllowFail) { throw "$Exe $($NArgs -join ' ') failed (exit $code)$(if ($out) { ":`n$out" })" }
    return [pscustomobject]@{ code = $code; out = $out }
}

function Invoke-Kaggle {
    param([string[]]$KArgs, [switch]$Capture)
    Write-Host "> kaggle $($KArgs -join ' ')" -ForegroundColor DarkGray
    $r = Invoke-Native -Exe 'kaggle' -NArgs $KArgs -Capture:$Capture
    if ($Capture) { return $r.out }
}

function Get-Ledger {
    if (-not (Test-Path $Ledger)) { return @() }
    $j = Get-Content -Raw -Encoding UTF8 $Ledger | ConvertFrom-Json
    return @($j | ForEach-Object { $_ })   # PS 5.1 emits a JSON array as one object; the pipeline enumerates it
}

function Get-X00Spent {
    # Measured quota of a run when known (-Action X00Quota), else its full reservation (worst case).
    $sum = 0.0
    foreach ($e in Get-Ledger) { $sum += $(if ($null -ne $e.measured_quota_h) { [double]$e.measured_quota_h } else { [double]$e.reserved_quota_h }) }
    return $sum
}

function Get-StageDir([string]$Name) {
    $d = Join-Path $StageRoot "reports\$Name"
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    return $d
}

function Get-Report([string]$Name) {
    $f = Get-ChildItem -Path (Get-StageDir $Name) -Recurse -Filter 'stage_report.json' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $f) { return $null }
    return Get-Content -Raw -Encoding UTF8 $f.FullName | ConvertFrom-Json
}

function Assert-Gate([string]$Name) {
    foreach ($p in $Previous[$Name]) {
        $r = Get-Report $p
        if (-not $r) { throw "GATE: no downloaded report for $p (run -Action Fetch -Stage $p first)" }
        if ($r.verdict -ne 'PASS') { throw "GATE: $p verdict is $($r.verdict); $Name may start only after $p PASS" }
        Write-Host "GATE: $p PASS (finished $($r.finished))" -ForegroundColor Green
    }
}

function Get-GpuQuota {
    $csv = Invoke-Kaggle -KArgs @('quota', '-v') -Capture
    $lines = @($csv -split "`r?`n" | Where-Object { $_ -match '^(resource,|[A-Za-z]+,)' })  # drop CLI warnings
    $rows = $lines | ConvertFrom-Csv
    $gpu = $rows | Where-Object { $_.resource -eq 'GPU' }
    if (-not $gpu) { throw "kaggle quota returned no GPU row:`n$csv" }
    return [pscustomobject]@{
        used_h = [double]($gpu.used -replace 'h', ''); remaining_h = [double]($gpu.remaining -replace 'h', '')
        total_h = [double]($gpu.total -replace 'h', ''); refresh_at = $gpu.refreshAt; taken_at = (Get-Date).ToUniversalTime().ToString('o')
    }
}

function Assert-NoSecrets([string]$Dir) {
    $bad = Get-ChildItem -Path $Dir -Recurse -File | Where-Object { $_.Name -in @('kaggle.json', 'access_token', 'access_token_cache.json', '.env') }
    if ($bad) { throw "credential-like files in ${Dir}: $($bad.FullName -join ', ')" }
    $hits = Get-ChildItem -Path $Dir -Recurse -File -Include *.py, *.json, *.yaml, *.yml, *.md, *.txt, *.ps1, *.ipynb |
        Select-String -Pattern 'KGAT_[A-Za-z0-9_\-]{16,}', '"key"\s*:\s*"[0-9a-f]{32}"' -List
    if ($hits) { throw "token-like strings found: $($hits.Path -join ', ')" }
}

switch ($Action) {
    'Check' {
        if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) { throw 'kaggle CLI not found: pipx install kaggle (or: py -m pip install --user kaggle)' }
        $v = (Invoke-Native -Exe 'kaggle' -NArgs @('--version') -Capture).out
        $m = [regex]::Match($v, '(\d+\.\d+\.\d+)')
        if (-not $m.Success -or [version]$m.Value -lt $MinCli) { throw "Kaggle CLI $($v.Trim()) < ${MinCli}: pipx upgrade kaggle" }
        Write-Host "Kaggle CLI $($m.Value) OK"
        Invoke-Kaggle -KArgs @('kernels', 'list', '-m', '--page-size', '1') | Out-Null
        Write-Host 'Authentication OK (kernels list -m)'
        Get-GpuQuota | Format-List
        Assert-NoSecrets $Repo
        Write-Host "No credential files or token-like strings in $Repo"
    }
    'UploadCode' {
        $dirty = [string](Invoke-Native -Exe 'git' -NArgs @('-C', $Repo, 'status', '--porcelain') -Capture).out
        if ($dirty.Trim()) { Write-Warning "uncommitted changes in $Repo are NOT uploaded (git archive HEAD):`n$dirty" }
        $commit = ([string](Invoke-Native -Exe 'git' -NArgs @('-C', $Repo, 'rev-parse', 'HEAD') -Capture).out).Trim()
        $dst = Join-Path $StageRoot 'code'
        if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
        New-Item -ItemType Directory -Force -Path (Join-Path $dst 'dmgcd') | Out-Null
        $zip = Join-Path $StageRoot 'code_head.zip'
        Invoke-Native -Exe 'git' -NArgs @('-C', $Repo, 'archive', '--format=zip', '-o', $zip, 'HEAD') | Out-Null
        Expand-Archive -Path $zip -DestinationPath (Join-Path $dst 'dmgcd') -Force
        Remove-Item $zip
        Write-Utf8NoBom (Join-Path $dst 'dmgcd\CODE_VERSION.json') (@{ commit = $commit; uploaded_utc = (Get-Date).ToUniversalTime().ToString('o')
                dirty_worktree_not_uploaded = [bool]$dirty.Trim() } | ConvertTo-Json)
        Assert-NoSecrets $dst
        Write-Utf8NoBom (Join-Path $dst 'dataset-metadata.json') (@{ title = 'dmgcd-code'; id = "$Owner/dmgcd-code"; licenses = @(@{ name = 'other' }) } |
                ConvertTo-Json -Depth 4)
        $msg = if ($CodeMessage) { $CodeMessage } else { "dmgcd $commit" }
        $exists = (Invoke-Native -Exe 'kaggle' -NArgs @('datasets', 'status', "$Owner/dmgcd-code") -Capture -AllowFail).code -eq 0
        if ($exists) { Invoke-Kaggle -KArgs @('datasets', 'version', '-p', $dst, '-m', $msg, '--dir-mode', 'zip') }
        else { Invoke-Kaggle -KArgs @('datasets', 'create', '-p', $dst, '--dir-mode', 'zip') }   # private unless --public
        Write-Host "uploaded $commit as $Owner/dmgcd-code (private)"
    }
    'Generate' {
        Invoke-Native -Exe 'py' -NArgs @('-3', (Join-Path $Repo 'tools\kaggle\v2\make_kernels_v2.py'), '--owner', $Owner, '--out', (Join-Path $StageRoot 'kernels')) | Out-Null
    }
    'Gate' { Assert-Gate $Stage }
    'Push' {
        if (-not $Stage) { throw '-Stage is required' }
        Assert-Gate $Stage
        $kdir = Join-Path $StageRoot "kernels\$Stage"
        $meta = Get-Content -Raw -Encoding UTF8 (Join-Path $kdir 'kernel-metadata.json') | ConvertFrom-Json
        if ($meta.is_private -ne 'true') { throw "$Stage metadata is not private; refusing to push" }
        $isGpu = $Stage -eq 'X00'
        if (($meta.enable_gpu -eq 'true') -ne $isGpu) { throw "$Stage metadata enable_gpu=$($meta.enable_gpu) is wrong for this stage" }
        $pushArgs = @('kernels', 'push', '-p', $kdir)
        if ($isGpu) {
            if ($BillingMultiplier -lt 1.0) { throw "BillingMultiplier $BillingMultiplier < 1 is not plausible for two GPUs" }
            $spent = Get-X00Spent
            $allow = [math]::Round($X00QuotaHours - $spent, 3)
            if ($allow -lt 0.25) { throw "X00 budget exhausted: $spent of $X00QuotaHours quota-h already used or reserved (ledger $Ledger)" }
            $q = Get-GpuQuota
            if ($q.remaining_h -lt $allow) { throw "only $($q.remaining_h) h GPU quota left < X00 allowance $allow h" }
            Write-Utf8NoBom (Join-Path (Get-StageDir 'X00') 'quota_before.json') ($q | ConvertTo-Json)
            $timeout = [int][math]::Floor($allow * 3600 / $BillingMultiplier)
            # the same wall limit goes into the notebook, so the script's internal deadline matches the hard stop
            Invoke-Native -Exe 'py' -NArgs @('-3', (Join-Path $Repo 'tools\kaggle\v2\make_kernels_v2.py'), '--owner', $Owner, '--out',
                (Join-Path $StageRoot 'kernels'), '--only', 'X00', '--x00-wall-s', "$timeout") | Out-Null
            $pushArgs += @('-t', "$timeout", '--accelerator', 'NvidiaTeslaT4')
            $entries = @(Get-Ledger) + @([pscustomobject]@{ pushed_utc = (Get-Date).ToUniversalTime().ToString('o'); timeout_s = $timeout
                    billing_multiplier = $BillingMultiplier; reserved_quota_h = [math]::Round($timeout * $BillingMultiplier / 3600, 3)
                    measured_quota_h = $null; quota_used_before_h = $q.used_h })
            Write-Utf8NoBom $Ledger (ConvertTo-Json -InputObject $entries -Depth 4)
            Write-Host "X00: hard timeout $timeout s = allowance $allow of $X00QuotaHours quota-h / billing x$BillingMultiplier (ledger $Ledger)" -ForegroundColor Yellow
        }
        Invoke-Kaggle -KArgs $pushArgs
        Write-Utf8NoBom (Join-Path (Get-StageDir $Stage) 'push.json') (@{ stage = $Stage; pushed_utc = (Get-Date).ToUniversalTime().ToString('o')
                args = ($pushArgs -join ' ') } | ConvertTo-Json)
    }
    'Status' { Invoke-Kaggle -KArgs @('kernels', 'status', "$Owner/$($Slugs[$Stage])") }
    'Wait' {
        while ($true) {
            $s = Invoke-Kaggle -KArgs @('kernels', 'status', "$Owner/$($Slugs[$Stage])") -Capture
            Write-Host $s.Trim()
            if ($s -match '(?i)complete|error|cancel') { break }
            Start-Sleep -Seconds 120
        }
    }
    'Fetch' {
        $d = Join-Path (Get-StageDir $Stage) 'output'
        if (Test-Path $d) { Remove-Item -Recurse -Force $d }   # never gate on a report left from an earlier run
        New-Item -ItemType Directory -Force -Path $d | Out-Null
        Invoke-Kaggle -KArgs @('kernels', 'output', "$Owner/$($Slugs[$Stage])", '-p', $d, '-o', '--file-pattern', $FetchPattern)
        $log = Invoke-Kaggle -KArgs @('kernels', 'logs', "$Owner/$($Slugs[$Stage])") -Capture
        Write-Utf8NoBom (Join-Path $d 'kaggle_kernel_log.txt') ([string]$log)
        Assert-NoSecrets $d
        $r = Get-Report $Stage
        if ($r) { Write-Host "$Stage VERDICT: $($r.verdict)" -ForegroundColor $(if ($r.verdict -eq 'PASS') { 'Green' } else { 'Red' }) }
        else { Write-Warning "$Stage stage_report.json not found in the output" }
    }
    'Quota' { Get-GpuQuota | Format-List }
    'X00Quota' {
        $d = Get-StageDir 'X00'
        $before = Get-Content -Raw -Encoding UTF8 (Join-Path $d 'quota_before.json') | ConvertFrom-Json
        $after = Get-GpuQuota
        Write-Utf8NoBom (Join-Path $d 'quota_after.json') ($after | ConvertTo-Json)
        $r = Get-Report 'X00'
        $used = [math]::Round($after.used_h - $before.used_h, 3)
        $wall = if ($r) { [double]$r.elapsed_s / 3600 } else { $null }
        $res = [ordered]@{ quota_used_h = $used; x00_budget_h = $X00QuotaHours; within_budget = ($used -le $X00QuotaHours)
            script_wall_h = $wall; billing_multiplier_upper_estimate = $(if ($wall) { [math]::Round($used / $wall, 2) } else { $null })
            note = 'quota_used_h includes container start-up and setup; the multiplier is an upper estimate (script_wall_h excludes start-up)' }
        Write-Utf8NoBom (Join-Path $d 'quota_measurement.json') ($res | ConvertTo-Json)
        $entries = @(Get-Ledger)
        if ($entries.Count -gt 0) {
            $entries[-1].measured_quota_h = $used   # replaces the reservation of the latest push in the cumulative total
            Write-Utf8NoBom $Ledger (ConvertTo-Json -InputObject $entries -Depth 4)
        }
        $res | Format-List
        Write-Host "X00 cumulative spend (ledger): $(Get-X00Spent) of $X00QuotaHours quota-h"
        if ((Get-X00Spent) -gt $X00QuotaHours) { Write-Warning "X00 cumulative spend exceeds the budget $X00QuotaHours h" }
    }
    'FreezeCommit' {
        # Once, after K02 PASS: the frozen folds become part of the code. K02 then refuses any further draw and K03 / X00
        # refuse K02 outputs that differ from this committed copy. Local commit only (no push).
        $r = Get-Report 'K02'
        if (-not $r -or $r.verdict -ne 'PASS') { throw 'FreezeCommit needs the downloaded K02 report with verdict PASS (-Action Fetch -Stage K02)' }
        $frozen = Join-Path $Repo 'configs\v2\frozen'
        if (Test-Path (Join-Path $frozen 'folds_v2_frozen.json')) { throw "$frozen already holds a frozen draw; it is never replaced" }
        New-Item -ItemType Directory -Force -Path $frozen | Out-Null
        foreach ($n in @('folds_v2_frozen.json', 'dataset_lock.json', 'access_policy_frozen.json', 'fold_T.txt', 'fold_A.txt', 'fold_B.txt')) {
            $f = Get-ChildItem -Path (Get-StageDir 'K02') -Recurse -File -Filter $n | Select-Object -First 1
            if (-not $f) { throw "K02 output $n not found under $(Get-StageDir 'K02')" }
            Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $frozen $n)
        }
        Assert-NoSecrets $frozen
        Invoke-Native -Exe 'git' -NArgs @('-C', $Repo, 'add', 'configs/v2/frozen') | Out-Null
        Invoke-Native -Exe 'git' -NArgs @('-C', $Repo, 'commit', '-m', 'v2: freeze folds from K02 (configs/v2/frozen)') | Out-Null
        Write-Host "frozen folds committed locally in $frozen; now run -Action UploadCode, then push K03" -ForegroundColor Green
    }
}
