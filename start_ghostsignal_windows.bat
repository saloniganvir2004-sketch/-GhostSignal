@echo off
cd /d "%~dp0"

if not exist venv\Scripts\streamlit.exe (
    echo Run scripts\install_offline_windows.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
streamlit run frontend\app.py --server.port 8501
pause
