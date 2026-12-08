@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ============================================
echo  Campus Smoking Detection - install
echo  Requires Python 3.10.x in PATH
echo ============================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found in PATH. Install Python 3.10 and retry.
    pause
    exit /b 1
)

echo [1/4] creating virtual env .venv ...
python -m venv .venv
if errorlevel 1 (
    echo [ERROR] failed to create venv
    pause
    exit /b 1
)

echo [2/4] upgrading pip ...
call .venv\Scripts\python.exe -m pip install --upgrade pip

echo [3/4] installing requirements ...
call .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] dependency install failed, check your network
    pause
    exit /b 1
)

echo [4/4] optional: dlib prebuilt wheel for build_face_db.py ...
call .venv\Scripts\python.exe -m pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x/raw/main/dlib-19.22.99-cp310-cp310-win_amd64.whl
if errorlevel 1 (
    echo [WARN] dlib not installed. Only build_face_db.py needs it;
    echo        ArcFace path (build_face_db_arcface.py) works without dlib.
)

echo.
echo Done. Next: put yolov8s-smoke.pt into models\, then run scripts\start_web.bat
pause