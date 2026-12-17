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
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Check', 'UploadCode', 'Generate', 'Push', 'Status', 'Wait', 'Fetch', 'Gate', 'Quota', 'X00Quota')]
    [string]$Action,
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Owner,
    [ValidateSet('K00', 'K01', 'K02', 'K03', 'X00')][string]$Stage,
    [string]$Repo = 'C:\dev\dmgcd',
    [string]$StageRoot = 'C:\dev\_kaggle_stage\dmgcd_v2',
    [double]$X00QuotaHours = 2.0,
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

function Invoke-Kaggle {
    param([string[]]$KArgs, [switch]$Capture)
    Write-Host "> kaggle $($KArgs -join ' ')" -ForegroundColor DarkGray
    if ($Capture) {
        $out = & kaggle @KArgs 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) { throw "kaggle $($KArgs -join ' ') failed (exit $LASTEXITCODE):`n$out" }
        return $out
    }
    & kaggle @KArgs
    if ($LASTEXITCODE -ne 0) { throw "kaggle $($KArgs -join ' ') failed (exit $LASTEXITCODE)" }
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
    $rows = $csv | ConvertFrom-Csv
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
        $v = (& kaggle --version 2>&1 | Out-String)
        if ($LASTEXITCODE -ne 0) { throw 'kaggle CLI not found: pipx install kaggle (or: py -m pip install --user kaggle)' }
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
        $dirty = (& git -C $Repo status --porcelain) | Out-String
        if ($dirty.Trim()) { Write-Warning "uncommitted changes in $Repo are NOT uploaded (git archive HEAD):`n$dirty" }
        $commit = (& git -C $Repo rev-parse HEAD).Trim()
        $dst = Join-Path $StageRoot 'code'
        if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
        New-Item -ItemType Directory -Force -Path (Join-Path $dst 'dmgcd') | Out-Null
        $zip = Join-Path $StageRoot 'code_head.zip'
        & git -C $Repo archive --format=zip -o $zip HEAD
        if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
        Expand-Archive -Path $zip -DestinationPath (Join-Path $dst 'dmgcd') -Force
        Remove-Item $zip
        @{ commit = $commit; uploaded_utc = (Get-Date).ToUniversalTime().ToString('o'); dirty_worktree_not_uploaded = [bool]$dirty.Trim() } |
            ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $dst 'dmgcd\CODE_VERSION.json')
        Assert-NoSecrets $dst
        @{ title = 'dmgcd-code'; id = "$Owner/dmgcd-code"; licenses = @(@{ name = 'other' }) } | ConvertTo-Json -Depth 4 |
            Set-Content -Encoding UTF8 (Join-Path $dst 'dataset-metadata.json')
        $msg = if ($CodeMessage) { $CodeMessage } else { "dmgcd $commit" }
        & kaggle datasets status "$Owner/dmgcd-code" *> $null
        if ($LASTEXITCODE -eq 0) { Invoke-Kaggle -KArgs @('datasets', 'version', '-p', $dst, '-m', $msg, '--dir-mode', 'zip') }
        else { Invoke-Kaggle -KArgs @('datasets', 'create', '-p', $dst, '--dir-mode', 'zip') }   # private unless --public
        Write-Host "uploaded $commit as $Owner/dmgcd-code (private)"
    }
    'Generate' {
        & py -3 (Join-Path $Repo 'tools\kaggle\v2\make_kernels_v2.py') --owner $Owner --out (Join-Path $StageRoot 'kernels')
        if ($LASTEXITCODE -ne 0) { throw 'notebook generation failed' }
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
            $q = Get-GpuQuota
            if ($q.remaining_h -lt $X00QuotaHours) { throw "only $($q.remaining_h) h GPU quota left < X00 budget $X00QuotaHours h" }
            $q | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path (Get-StageDir 'X00') 'quota_before.json')
            $timeout = [int][math]::Floor($X00QuotaHours * 3600 / $BillingMultiplier)
            $pushArgs += @('-t', "$timeout", '--accelerator', 'NvidiaTeslaT4')
            Write-Host "X00: hard timeout $timeout s (budget $X00QuotaHours quota-h / billing x$BillingMultiplier)" -ForegroundColor Yellow
        }
        Invoke-Kaggle -KArgs $pushArgs
        @{ stage = $Stage; pushed_utc = (Get-Date).ToUniversalTime().ToString('o'); args = ($pushArgs -join ' ') } | ConvertTo-Json |
            Set-Content -Encoding UTF8 (Join-Path (Get-StageDir $Stage) 'push.json')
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
        $d = Get-StageDir $Stage
        Invoke-Kaggle -KArgs @('kernels', 'output', "$Owner/$($Slugs[$Stage])", '-p', $d, '-o', '--file-pattern', $FetchPattern)
        $log = Invoke-Kaggle -KArgs @('kernels', 'logs', "$Owner/$($Slugs[$Stage])") -Capture
        Set-Content -Encoding UTF8 -Path (Join-Path $d 'kaggle_kernel_log.txt') -Value $log
        Assert-NoSecrets $d
        $r = Get-Report $Stage
        if ($r) { Write-Host "$Stage VERDICT: $($r.verdict)" -ForegroundColor $(if ($r.verdict -eq 'PASS') { 'Green' } else { 'Red' }) }
        else { Write-Warning "$Stage stage_report.json not found in the output" }
    }
    'Quota' { Get-GpuQuota | Format-List }
    'X00Quota' {
        $d = Get-StageDir 'X00'
        $before = Get-Content -Raw (Join-Path $d 'quota_before.json') | ConvertFrom-Json
        $after = Get-GpuQuota
        $after | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $d 'quota_after.json')
        $r = Get-Report 'X00'
        $used = [math]::Round($after.used_h - $before.used_h, 3)
        $wall = if ($r) { [double]$r.elapsed_s / 3600 } else { $null }
        $res = [ordered]@{ quota_used_h = $used; x00_budget_h = $X00QuotaHours; within_budget = ($used -le $X00QuotaHours)
            script_wall_h = $wall; billing_multiplier_upper_estimate = $(if ($wall) { [math]::Round($used / $wall, 2) } else { $null })
            note = 'quota_used_h includes container start-up and setup; the multiplier is an upper estimate (script_wall_h excludes start-up)' }
        $res | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $d 'quota_measurement.json')
        $res | Format-List
        if ($used -gt $X00QuotaHours) { Write-Warning "X00 used $used h > budget $X00QuotaHours h" }
    }
}
