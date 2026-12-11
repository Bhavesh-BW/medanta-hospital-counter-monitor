@echo off
title Harley's - Cash Counter
echo ======================================================================
echo   Harley's - Cash Counter
echo   Opening at: http://localhost:8195
echo ======================================================================
cd /d "%~dp0backend"
python counter_tracker.py
pause
