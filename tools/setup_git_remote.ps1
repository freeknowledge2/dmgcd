<#
.SYNOPSIS
  Attach a private remote to the local dmgcd repository and push all branches and tags (one-off backup).

.DESCRIPTION
  The repository had no remote (all commits only on this disk). This script:
    1. checks that it runs inside the dmgcd git repository and that the working tree is clean;
    2. adds the remote "origin" (or verifies it points to -RemoteUrl);
    3. pushes every branch and tag with upstream tracking.
  Create the EMPTY private repository first (GitHub web UI, or: gh repo create <name> --private), then run:
    powershell -ExecutionPolicy Bypass -File tools\setup_git_remote.ps1 -RemoteUrl https://github.com/<user>/dmgcd.git
  Nothing is pushed without -RemoteUrl; -DryRun only prints the commands. Data, runs/ and reports/ are git-ignored.

.PARAMETER RemoteUrl
  HTTPS or SSH URL of the empty private repository.

.PARAMETER DryRun
  Print the git commands without running them.
#>
param(
    [Parameter(Mandatory = $true)][string]$RemoteUrl,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"

function Invoke-Git([string[]]$GitArgs) {
    Write-Host "git $($GitArgs -join ' ')"
    if (-not $DryRun) {
        & git @GitArgs
        if ($LASTEXITCODE -ne 0) { throw "git $($GitArgs -join ' ') failed with exit code $LASTEXITCODE" }
    }
}

$root = (& git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $root) { throw "not inside a git repository" }
if (-not (Test-Path (Join-Path $root "src/dmgcd"))) { throw "$root is not the dmgcd repository (src/dmgcd missing)" }
Set-Location $root
$dirty = (& git status --porcelain)
if ($dirty) { throw "working tree not clean; commit or stash first:`n$dirty" }

$existing = (& git remote get-url origin 2>$null)
if ($LASTEXITCODE -eq 0 -and $existing) {
    if ($existing -ne $RemoteUrl) { throw "remote origin already points to $existing (expected $RemoteUrl); fix it manually" }
    Write-Host "remote origin already set to $existing"
} else {
    Invoke-Git @("remote", "add", "origin", $RemoteUrl)
}
Invoke-Git @("push", "--all", "--set-upstream", "origin")
Invoke-Git @("push", "--tags", "origin")
Invoke-Git @("remote", "-v")
Write-Host "done: $(& git rev-list --count HEAD) commits on $(& git rev-parse --abbrev-ref HEAD) backed up to $RemoteUrl"
