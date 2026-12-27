@echo off
setlocal
REM ===========================================================
REM  Camouflage Net HSI - double-click this file to start.
REM  First run sets up a private Python environment (.venv)
REM  and installs 4 small packages. Later runs start in seconds.
REM ===========================================================
cd /d "%~dp0"
title Camouflage Net HSI

if exist ".venv\Scripts\python.exe" goto run

set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PY=python"
if not defined PY goto nopython

echo First run: setting up, this takes about a minute...
%PY% -m venv .venv
if errorlevel 1 goto novenv
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto nopip

:run
echo.
echo  Starting... your browser will open by itself.
echo  Keep this window open while you use the app. Close it to stop.
echo.
".venv\Scripts\python.exe" app\server.py %*
echo.
echo The app has stopped.
pause
exit /b 0

:nopython
echo.
echo  Python 3.9 or newer was not found.
echo  1. Install it from https://www.python.org/downloads/
echo  2. On the first install screen tick "Add python.exe to PATH"
echo  3. Double-click run.bat again
echo.
pause
exit /b 1

:novenv
echo Could not create the .venv folder. Try moving this folder to your Desktop and run again.
pause
exit /b 1

:nopip
echo Package install failed. Check your internet connection, delete the .venv folder and run again.
rmdir /s /q .venv
pause
exit /b 1
