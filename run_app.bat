@echo off
REM LeakLens - one-click start on Windows
cd /d "%~dp0"

REM ---- pick a Python: Anaconda first (has pip + data libraries), then the default one
set "PY="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\anaconda3\python.exe" set "PY=%LOCALAPPDATA%\anaconda3\python.exe"
if not defined PY if exist "C:\ProgramData\anaconda3\python.exe" set "PY=C:\ProgramData\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY set "PY=python"
echo Using Python: %PY%

REM ---- make sure pip exists
"%PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo pip not found - installing it...
    "%PY%" -m ensurepip --upgrade
)

echo Installing / checking requirements (first time can take a few minutes)...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Could not install the requirements. Please send a screenshot of this window.
    pause
    exit /b 1
)

echo Starting LeakLens in your browser...
"%PY%" -m streamlit run app.py
pause
