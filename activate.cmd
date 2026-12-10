@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\activate.bat" (
  echo Run Setup-Windows.cmd once before starting the project.
  exit /b 1
)
call "%~dp0.venv\Scripts\activate.bat"
if errorlevel 1 exit /b 1
set "PROJECT2_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPYCACHEPREFIX=%~dp0.cache\pycache"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "MPLCONFIGDIR=%~dp0.cache\matplotlib"
set "TEMP=%~dp0.cache\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
exit /b 0
