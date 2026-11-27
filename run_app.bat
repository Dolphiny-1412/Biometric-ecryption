@echo off
REM Launcher for the web-based Biometric Encryption GUI (Streamlit)
REM Double-click this file to start the app in your browser.

cd /d "%~dp0"

REM If you are using a virtual environment named .venv, activate it first
IF EXIST ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

echo Starting Streamlit app...
python -m streamlit run app.py

pause

