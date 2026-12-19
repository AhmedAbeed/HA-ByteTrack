@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "scripts\run_gui.py" %*
    exit /b 0
)

echo Virtual environment (.venv) not found in %~dp0
echo Please create .venv and install requirements.txt first.
pause
exit /b 1
