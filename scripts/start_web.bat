@echo off
chcp 65001 >nul
cd /d "%~dp0.."

if exist .venv\Scripts\python.exe (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Starting web server on http://127.0.0.1:5000 ...
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 6; Start-Process 'http://127.0.0.1:5000'"
"%PY%" web_app.py

echo.
echo Server stopped.
pause