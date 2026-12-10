@echo off
call "%~dp0activate.cmd"
if errorlevel 1 goto failure
echo Live camera demo. Press SPACE in its window to start control.
echo Thumb out = forward, V sign = left, fist = right, open hand = stop.
echo Press G to use a single index finger for FORWARD instead of the thumb.
echo X = emergency stop, R = reset robot, ESC = exit and release the camera.
python -u -m gesture_robot webcam %*
if errorlevel 1 goto failure
exit /b 0
:failure
echo.
echo Camera demo failed. Please keep the error above.
echo Close other camera apps or try: python -m gesture_robot webcam --camera 1
pause
exit /b 1
