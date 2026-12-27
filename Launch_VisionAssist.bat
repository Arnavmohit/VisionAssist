@echo off
title VisionAssist
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found.
    pause
    exit /b 1
)

echo Starting VisionAssist...
echo Loading AI models. Please wait.

"venv\Scripts\python.exe" visionassist_app.py

if errorlevel 1 (
    echo VisionAssist encountered an error.
    pause
)