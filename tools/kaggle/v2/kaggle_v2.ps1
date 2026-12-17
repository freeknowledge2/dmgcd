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
    # X00Quota: minutes between the two quota reads that must agree before a measurement may replace a reservation.
    [ValidateRange(0, 120)][int]$SettleMinutes = 10,
    [string]$CodeMessage = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3.0
$MinCli = [version]'2.2.5'
$Slugs = @{ K00 = 'dmgcd-v2-k00-env'; K01 = 'dmgcd-v2-k01-data'; K02 = 'dmgcd-v2-k02-folds'; K03 = 'dmgcd-v2-k03-pipeline'; X00 = 'dmgcd-v2-x00-gpu' }
$Previous = @{ K00 = @(); K01 = @('K00'); K02 = @('K00', 'K01'); K03 = @('K00', 'K01', 'K02'); X00 = @('K00', 'K01', 'K02', 'K03') }
# Light artefacts only (no .tif / .pt / .pth). Label statistics never leave Kaggle (AUD-04): DATASET_MANIFEST.json and
# composition.csv (per-tile / per-event pixel and component counts) are NOT fetched, only DATASET_MANIFEST_REDACTED.json.
$FetchPattern = '(^|/)(stage_report\.json|stage_log\.txt|env\.json|plan\.json|DATASET_MANIFEST_REDACTED\.json|prepare_report\.json|' +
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

function Save-Ledger($Entries) { Write-Utf8NoBom $Ledger (ConvertTo-Json -InputObject @($Entries) -Depth 6) }

function Get-X00Spent {
    # Fail-closed (AUD-05): an entry counts with its reservation until a measurement was ACCEPTED by -Action X00Quota
    # (session finished, quota settled, same quota period, plausible delta); then measured + late billing found later.
    $sum = 0.0
    foreach ($e in Get-Ledger) {
        if ($e.state -eq 'measured') { $sum += [double]$e.measured_quota_h + [double]$e.late_billing_h }
        else { $sum += [double]$e.reserved_quota_h }
    }
    return [math]::Round($sum, 3)
}

function Get-KernelState([string]$Name) {
    # none (no such kernel / never pushed), active (queued or running), terminal (complete, error, cancelled), unknown.
    $r = Invoke-Native -Exe 'kaggle' -NArgs @('kernels', 'status', "$Owner/$($Slugs[$Name])") -Capture -AllowFail
    if ($r.code -ne 0) { return $(if ($r.out -match '(?i)404|not found') { 'none' } else { 'unknown' }) }
    if ($r.out -match '(?i)complete|error|cancel') { return 'terminal' }
    if ($r.out -match '(?i)running|queued|new') { return 'active' }
    return 'unknown'
}

function ConvertTo-Utc($Value) {
    # PowerShell 7 turns ISO strings in JSON into [datetime]; 5.1 keeps strings.
    if ($Value -is [datetime]) { return $Value.ToUniversalTime() }
    return [datetimeoffset]::Parse([string]$Value, [Globalization.CultureInfo]::InvariantCulture).UtcDateTime
}

function Update-LateBilling($Quota) {
    # Quota that appears after an accepted X00 measurement (delayed billing) is added to that run, never dropped.
    $entries = @(Get-Ledger)
    if ($entries.Count -eq 0) { return }
    $e = $entries[-1]
    if ($e.state -ne 'measured') { return }
    if ([string]$Quota.refresh_at -ne [string]$e.quota_after.refresh_at) {
        Write-Warning "quota period renewed since the X00 measurement ($($e.quota_after.refresh_at) -> $($Quota.refresh_at)): late billing cannot be checked"
        return
    }
    $extra = [math]::Round([double]$Quota.used_h - [double]$e.quota_after.used_h, 3)
    if ($extra -gt 0.005) {
        $e.late_billing_h = [math]::Round([double]$e.late_billing_h + $extra, 3)
        $e.quota_after.used_h = [double]$Quota.used_h
        Save-Ledger $entries
        Write-Warning "GPU quota grew by $extra h after the accepted X00 measurement; added to that run (late billing or other GPU use)"
    }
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
    # AUD-08: the downloaded report must be newer than our last push of that stage (no stale PASS from an earlier
    # version), carry a run id, and name as its predecessors exactly the reports held locally (one chain).
    foreach ($p in $Previous[$Name]) {
        $r = Get-Report $p
        if (-not $r) { throw "GATE: no downloaded report for $p (run -Action Fetch -Stage $p first)" }
        if ($r.schema -ne 'dmgcd.kaggle_stage_report/2' -or -not $r.run_id) { throw "GATE: $p report has schema $($r.schema) / no run_id; re-run $p with the current code" }
        if ($r.verdict -ne 'PASS') { throw "GATE: $p verdict is $($r.verdict); $Name may start only after $p PASS" }
        $pf = Join-Path (Get-StageDir $p) 'push.json'
        if (-not (Test-Path $pf)) { throw "GATE: no push record $pf for $p; cannot tell whether the report belongs to the latest push" }
        $pushed = ConvertTo-Utc ((Get-Content -Raw -Encoding UTF8 $pf | ConvertFrom-Json).pushed_utc)
        $fin = ConvertTo-Utc $r.finished
        if ($fin -le $pushed) { throw "GATE: $p report finished $fin (UTC), before the last push ${pushed}: stale report (Wait, then Fetch again)" }
        if ($r.facts -and $r.facts.PSObject.Properties['previous_stages']) {
            foreach ($q in $r.facts.previous_stages.PSObject.Properties) {
                $loc = Get-Report $q.Name
                if (-not $loc -or $loc.run_id -ne $q.Value.run_id) {
                    throw "GATE: $p was made from $($q.Name) run $($q.Value.run_id), local $($q.Name) report is run $(if ($loc) { $loc.run_id }): different chains"
                }
            }
        }
        Write-Host "GATE: $p PASS (run $($r.run_id), finished $fin UTC, after push $pushed UTC)" -ForegroundColor Green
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
        $entries = $null
        if ($isGpu) {
            if ($BillingMultiplier -lt 1.0) { throw "BillingMultiplier $BillingMultiplier < 1 is not plausible for two GPUs" }
            $ks = Get-KernelState 'X00'
            if ($ks -eq 'active' -or $ks -eq 'unknown') { throw "X00 kernel state is '$ks': no second X00 while one may still run or bill" }
            $q = Get-GpuQuota
            Update-LateBilling $q
            $spent = Get-X00Spent
            $allow = [math]::Round($X00QuotaHours - $spent, 3)
            if ($allow -lt 0.25) { throw "X00 budget exhausted: $spent of $X00QuotaHours quota-h already used or reserved (ledger $Ledger)" }
            if ($q.remaining_h -lt $allow) { throw "only $($q.remaining_h) h GPU quota left < X00 allowance $allow h" }
            Write-Utf8NoBom (Join-Path (Get-StageDir 'X00') 'quota_before.json') ($q | ConvertTo-Json)
            $timeout = [int][math]::Floor($allow * 3600 / $BillingMultiplier)
            # the same wall limit goes into the notebook, so the script's internal deadline matches the hard stop
            Invoke-Native -Exe 'py' -NArgs @('-3', (Join-Path $Repo 'tools\kaggle\v2\make_kernels_v2.py'), '--owner', $Owner, '--out',
                (Join-Path $StageRoot 'kernels'), '--only', 'X00', '--x00-wall-s', "$timeout") | Out-Null
            $pushArgs += @('-t', "$timeout", '--accelerator', 'NvidiaTeslaT4')
            # the reservation is written BEFORE the push: a push that fails or whose outcome is unknown stays reserved
            $entries = @(Get-Ledger) + @([pscustomobject]@{ id = [guid]::NewGuid().ToString('N'); pushed_utc = (Get-Date).ToUniversalTime().ToString('o')
                    timeout_s = $timeout; billing_multiplier = $BillingMultiplier; reserved_quota_h = [math]::Round($timeout * $BillingMultiplier / 3600, 3)
                    state = 'reserved'; push = 'pending'; measured_quota_h = $null; late_billing_h = 0.0
                    quota_before = [pscustomobject]@{ used_h = $q.used_h; refresh_at = [string]$q.refresh_at; taken_at = $q.taken_at }; quota_after = $null })
            Save-Ledger $entries
            Write-Host "X00: hard timeout $timeout s = allowance $allow of $X00QuotaHours quota-h / billing x$BillingMultiplier (ledger $Ledger)" -ForegroundColor Yellow
        }
        try { Invoke-Kaggle -KArgs $pushArgs }
        catch {
            if ($entries) { $entries[-1].push = 'failed_or_unknown'; Save-Ledger $entries }
            throw
        }
        if ($entries) { $entries[-1].push = 'pushed'; Save-Ledger $entries }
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
        # AUD-05 (fail-closed; a mechanism awaiting validation on the real environment): the measurement replaces the
        # reservation of the NEWEST X00 entry only if the session is finished, two quota reads $SettleMinutes apart agree,
        # the quota period did not renew, the delta is >= 0 and >= the script's own wall time, and the entry was not
        # measured before. Otherwise the reservation stays (raised if the delta is larger). Delta above the reservation
        # is always counted (other GPU use in the same window is charged to X00).
        $d = Get-StageDir 'X00'
        $entries = @(Get-Ledger)
        if ($entries.Count -eq 0) { throw "no X00 push in the ledger $Ledger" }
        $e = $entries[-1]
        if ($e.state -eq 'measured') { throw "X00 run $($e.id) was already measured ($($e.measured_quota_h) h); measuring again would double count" }
        $reasons = @()
        $ks = Get-KernelState 'X00'
        if ($ks -ne 'terminal' -and -not ($ks -eq 'none' -and $e.push -ne 'pushed')) { $reasons += "X00 session state '$ks' is not finished" }
        $r = Get-Report 'X00'
        $fresh = $r -and ((ConvertTo-Utc $r.finished) -gt (ConvertTo-Utc $e.pushed_utc))
        $wall = if ($fresh) { [double]$r.elapsed_s / 3600 } else { $null }
        if (-not $fresh -and $e.push -eq 'pushed') { $reasons += 'no X00 report newer than the push (run -Action Fetch -Stage X00)' }
        $q1 = Get-GpuQuota
        if ($SettleMinutes -gt 0) { Write-Host "waiting $SettleMinutes min for the quota to settle ..."; Start-Sleep -Seconds ($SettleMinutes * 60) }
        $q2 = Get-GpuQuota
        if ([double]$q1.used_h -ne [double]$q2.used_h) { $reasons += "quota still changing ($($q1.used_h) -> $($q2.used_h) h)" }
        if ([string]$q1.refresh_at -ne [string]$e.quota_before.refresh_at -or [string]$q2.refresh_at -ne [string]$e.quota_before.refresh_at) {
            $reasons += "quota period renewed since the push ($($e.quota_before.refresh_at) -> $($q2.refresh_at)): delta not computable"
        }
        $delta = [math]::Round([double]$q2.used_h - [double]$e.quota_before.used_h, 3)
        if ($delta -lt 0) { $reasons += "negative quota delta $delta h" }
        if ($null -ne $wall -and $delta -lt 0.9 * $wall) { $reasons += "delta $delta h < script wall time $([math]::Round($wall, 3)) h: billing not yet visible" }
        $accepted = $reasons.Count -eq 0
        if ($accepted) {
            $e.state = 'measured'; $e.measured_quota_h = $delta
            $e.quota_after = [pscustomobject]@{ used_h = $q2.used_h; refresh_at = [string]$q2.refresh_at; taken_at = $q2.taken_at }
        } elseif ($delta -gt [double]$e.reserved_quota_h) { $e.reserved_quota_h = $delta }
        $over = $delta -gt [double]$e.reserved_quota_h + 0.05
        Save-Ledger $entries
        $res = [ordered]@{ run = $e.id; accepted = $accepted; reasons = $reasons; quota_delta_h = $delta; reserved_quota_h = $e.reserved_quota_h
            exceeds_reservation = $over; kernel_state = $ks; script_wall_h = $wall
            billing_multiplier_upper_estimate = $(if ($wall) { [math]::Round($delta / $wall, 2) } else { $null })
            note = 'quota delta includes container start-up; the multiplier is an upper estimate and is NOT applied automatically' }
        Write-Utf8NoBom (Join-Path $d "quota_measurement_$($e.id).json") ($res | ConvertTo-Json)
        $res | Format-List
        $total = Get-X00Spent
        Write-Host "X00 cumulative spend (ledger, fail-closed): $total of $X00QuotaHours quota-h"
        if ($total -gt $X00QuotaHours) { Write-Warning "X00 cumulative spend $total h exceeds the budget $X00QuotaHours h: no further X00 push" }
        if (-not $accepted) { Write-Warning "measurement NOT accepted, reservation kept: $($reasons -join '; ')"; exit 3 }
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
