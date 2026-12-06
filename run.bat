@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PYTHON_EXE=venv\Scripts\python.exe"
)

if /I "%~1"=="--test" goto run_tests
if /I "%~1"=="-Test" goto run_tests

if not exist ".env" (
    echo [INFO] .env not found. Copy .env.example to .env and set GEMINI_API_KEY to enable Gemini RAG advice.
    echo [INFO] Continuing in local SVM classification mode...
)

"%PYTHON_EXE%" -c "import fastapi, uvicorn, sklearn, joblib, pandas" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Missing required packages: fastapi, uvicorn, scikit-learn, joblib, pandas. Run: pip install -r requirements.txt
    exit /b 1
)

"%PYTHON_EXE%" app.py %*
exit /b %errorlevel%

:run_tests
echo [INFO] Running unit ^& system integration tests...
"%PYTHON_EXE%" -W error -m unittest discover -s tests -v
exit /b %errorlevel%
