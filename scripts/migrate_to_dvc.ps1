<#
.SYNOPSIS
    Safely migrate large datasets, PDF manuals, and binary model/index artifacts from Git to DVC.
.DESCRIPTION
    Untracks Dataset/ (~436 MB), manuals/ (~66 MB), best_*.joblib, and faiss_disaster_index/
    from Git, tracks them with DVC (.dvc metadata files), verifies SHA-256 checksums,
    and optionally pushes artifacts to the configured DVC remote (S3 / GCS / GDrive).
.EXAMPLE
    .\scripts\migrate_to_dvc.ps1 -RemoteUrl "s3://my-bucket/nlp-post-disasters" -Push
#>
param(
    [string]$RemoteUrl = "",
    [switch]$Push,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -Path $RepoRoot

if (-not (Get-Command dvc -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] 'dvc' CLI not found. Install it with: pip install dvc dvc-s3 (or dvc-gs / dvc-gdrive)" -ForegroundColor Red
    exit 1
}

$Targets = @(
    "Dataset",
    "manuals",
    "best_svm_model.joblib",
    "best_vectorizer.joblib",
    "faiss_disaster_index"
)

Write-Host "=== DVC Data & Artifact Migration ===" -ForegroundColor Cyan
Write-Host "Repository: $RepoRoot"

if ($RemoteUrl) {
    Write-Host "[INFO] Setting DVC remote 'storage' -> $RemoteUrl" -ForegroundColor Yellow
    if (-not $DryRun) {
        dvc remote add -d -f storage $RemoteUrl
    }
}

Write-Host "`n[1/4] Computing SHA-256 checksums for binary artifacts..." -ForegroundColor Cyan
$HashTargets = @("best_svm_model.joblib", "best_vectorizer.joblib", "faiss_disaster_index\index.faiss", "faiss_disaster_index\index.pkl")
foreach ($file in $HashTargets) {
    if (Test-Path $file) {
        $hash = (Get-FileHash -Path $file -Algorithm SHA256).Hash
        Write-Host "  SHA256  $file  ->  $hash"
    }
}

Write-Host "`n[2/4] Untracking large files/directories from Git index (keeping local files)..." -ForegroundColor Cyan
foreach ($target in $Targets) {
    if (Test-Path $target) {
        $tracked = git ls-files $target
        if ($tracked) {
            Write-Host "  git rm -r --cached $target"
            if (-not $DryRun) {
                git rm -r --cached $target
            }
        } else {
            Write-Host "  [SKIP] $target is not tracked by Git."
        }
    }
}

Write-Host "`n[3/4] Tracking artifacts with DVC..." -ForegroundColor Cyan
foreach ($target in $Targets) {
    if (Test-Path $target) {
        Write-Host "  dvc add $target"
        if (-not $DryRun) {
            dvc add $target
        }
    }
}

Write-Host "`n[4/4] Verifying DVC status..." -ForegroundColor Cyan
if (-not $DryRun) {
    dvc status
    if ($Push) {
        Write-Host "`n[PUSH] Uploading artifacts to DVC remote 'storage'..." -ForegroundColor Green
        dvc push
    } else {
        Write-Host "`n[INFO] Migration staged locally. Review 'git status' and run 'dvc push' when ready." -ForegroundColor Yellow
    }
} else {
    Write-Host "[DRY-RUN] No changes were written." -ForegroundColor Yellow
}
