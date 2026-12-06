param(
    [switch]$Test,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new()

Set-Location -Path $PSScriptRoot

$dotVenvWin = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$dotVenvUnix = Join-Path $PSScriptRoot ".venv/bin/python"
$venvWin = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
$venvUnix = Join-Path $PSScriptRoot "venv/bin/python"

if (Test-Path $venvWin) {
    $pythonExe = $venvWin
} elseif (Test-Path $venvUnix) {
    $pythonExe = $venvUnix
} elseif (Test-Path $dotVenvWin) {
    $pythonExe = $dotVenvWin
} elseif (Test-Path $dotVenvUnix) {
    $pythonExe = $dotVenvUnix
} else {
    $pythonExe = "python"
}

if ($Test -or ($AppArgs -contains "--test")) {
    Write-Host "[INFO] Running unit & system integration tests..." -ForegroundColor Cyan
    & $pythonExe -W error -m unittest discover -s tests -v
    exit $LASTEXITCODE
}

if (-not (Test-Path (Join-Path $PSScriptRoot ".env"))) {
    Write-Host "[INFO] .env not found. Copy .env.example to .env and set GEMINI_API_KEY to enable Gemini RAG advice." -ForegroundColor Yellow
    Write-Host "[INFO] Continuing in local SVM classification mode..." -ForegroundColor Yellow
}

& $pythonExe -c "import fastapi, uvicorn, sklearn, joblib, pandas" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Missing required packages (fastapi, uvicorn, scikit-learn, joblib, pandas). Run: pip install -r requirements.txt" -ForegroundColor Red
    exit 1
}

& $pythonExe app.py @AppArgs
exit $LASTEXITCODE
