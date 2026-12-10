@echo off
call "%~dp0activate.cmd"
if errorlevel 1 goto failure
python -u -m gesture_robot demo --method landmarks --protocol B_subject
if errorlevel 1 goto failure
exit /b 0
:failure
echo.
echo Run-Comparison.cmd must finish before using a comparison model.
pause
exit /b 1
