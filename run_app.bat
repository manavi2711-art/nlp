@echo off
rem Double-click this file on Windows to set up (first time) and start the app.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 run_app.py
) else (
    python run_app.py
)
if errorlevel 1 (
    echo.
    echo Something went wrong. If Python is not installed, get it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during installation.
)
pause
