@echo off
cd /d "%~dp0"
title Xyle Web
echo Starting Xyle for the browser... its link shows up once it has loaded.
"..\xyle-voice-studio\.venv\Scripts\python.exe" web.py %*
pause
