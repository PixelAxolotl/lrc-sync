@echo off
echo Starting LRC Sync...
REM Launch lrc-sync as a single native desktop window.
set HF_ENDPOINT=https://huggingface.co
cd /d "%~dp0"

where pythonw >nul 2>nul
if errorlevel 1 (
    echo pythonw was not found on PATH.
    echo Install Python 3 with the "Add python.exe to PATH" option, then retry.
    pause
    exit /b 1
)
start "" pythonw desktop.py %*
