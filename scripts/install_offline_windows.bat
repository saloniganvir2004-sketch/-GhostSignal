@echo off
setlocal
cd /d "%~dp0\.."

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 is required.
    pause
    exit /b 1
)

if not exist venv (
    py -3.12 -m venv venv
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo GhostSignal installation complete.
echo Run start_ghostsignal_windows.bat
pause
