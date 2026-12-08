@echo off
chcp 65001 >nul
cd /d "%~dp0.."

if exist .venv\Scripts\python.exe (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Starting desktop preview (press Q in the window to quit) ...
"%PY%" main.py

echo.
echo Exited.
pause