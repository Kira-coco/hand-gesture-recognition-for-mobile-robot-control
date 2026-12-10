@echo off
call "%~dp0activate.cmd"
if errorlevel 1 goto failure
if not exist "%~dp0models\stage1_svm.joblib" (
  echo Training the stage 1 model for the first run...
  python -u -m gesture_robot train
  if errorlevel 1 goto failure
)
python -u -m gesture_robot demo
if errorlevel 1 goto failure
exit /b 0
:failure
echo.
echo Stage 1 could not start. Please keep the error message above.
pause
exit /b 1
