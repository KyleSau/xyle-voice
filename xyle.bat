@echo off
cd /d "%~dp0"
title Xyle
echo Starting Xyle... (wear headphones, or set barge_in = false in config.toml)
"..\xyle-voice-studio\.venv\Scripts\python.exe" xyle.py %*
pause
