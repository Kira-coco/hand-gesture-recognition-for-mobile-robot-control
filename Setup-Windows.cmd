@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PIP_CACHE_DIR=%CD%\.cache\pip"
set "TEMP=%CD%\.cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -c "import sys; assert sys.version_info[:2] == (3,11)" >nul 2>&1
if errorlevel 1 goto try_python
py -3.11 -m venv .venv
if errorlevel 1 goto failed
goto install
:try_python
python -c "import sys; assert sys.version_info[:2] == (3,11)" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -m pip install -r requirements.lock.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
".venv\Scripts\python.exe" scripts\check_environment.py
if errorlevel 1 goto failed
echo.
echo Ready. Open Run-Webcam-Demo.cmd or Run-Landmarks-Demo.cmd.
pause
exit /b 0
:missing_python
echo Install 64-bit Python 3.11, then run this file again.
echo Python download: https://www.python.org/downloads/windows/
pause
exit /b 1
:failed
echo Setup failed. Keep the error message above for troubleshooting.
pause
exit /b 1
