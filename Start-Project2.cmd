@echo off
call "%~dp0activate.cmd"
if errorlevel 1 (
  echo Environment activation failed.
  pause
  exit /b 1
)
echo Project 2 environment is ready.
echo Check installation: python scripts\check_environment.py
echo Run the robot demo: python -m gesture_robot demo
echo Run the comparison: python -m gesture_robot compare
echo Use your webcam: python -m gesture_robot webcam
cmd /k
