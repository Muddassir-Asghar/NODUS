@echo off
setlocal enabledelayedexpansion
title NODUS Launcher
color 0B

echo ================================================================================
echo    NODUS: Architecture-Aware Multi-Agent System for Repository-Level Refactoring
echo ================================================================================
echo.

cd /d "%~dp0"

:: 1. Check if WSL is available (recommended environment for NODUS)
where wsl >nul 2>nul
if %ERRORLEVEL% equ 0 (
    echo [INFO] Detected WSL Linux environment.
    echo [INFO] Launching NODUS via WSL subsystem...
    echo.
    wsl.exe bash -lic "cd \"$(wslpath '%~dp0')\" && chmod +x ./run_nodus 2>/dev/null && ./run_nodus"
    goto finish
)

:: 2. Fallback to native Windows Python if WSL is not installed
echo [WARN] WSL was not found. Attempting native Windows execution...

if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment: %~dp0venv
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment: %~dp0.venv
    call ".venv\Scripts\activate.bat"
) else (
    echo [WARN] No Windows virtual environment found in .\venv or .\.venv.
)

echo [INFO] Starting FastAPI backend on http://localhost:8000 ...
python -m uvicorn src.api.main_api:app --host 127.0.0.1 --port 8000 --reload --reload-dir src

:finish
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Process exited with error code %ERRORLEVEL%.
    pause
)
