@echo off
cd /d "%~dp0"
py -3.10 --version >nul 2>nul
if errorlevel 1 goto useplain
py -3.10 start.py
goto end
:useplain
python start.py
:end
pause
