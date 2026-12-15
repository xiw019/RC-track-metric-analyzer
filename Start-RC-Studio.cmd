@echo off
setlocal
cd /d "%~dp0"
set "RC_PY=%USERPROFILE%\anaconda3\envs\rc-tracker\python.exe"
if not exist "%RC_PY%" set "RC_PY=python"
echo Opening RC Track Studio at http://127.0.0.1:8787
"%RC_PY%" -B desktop.py --open
if errorlevel 1 pause
