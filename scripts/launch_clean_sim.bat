@echo off
set PYTHONNOUSERSITE=1
cd /d "D:\NVIDIA\IsaacSim"
call "D:\NVIDIA\IsaacSim\python.bat" "D:\NVIDIA\LeatherbackRL\scripts\clean_restart_motor_test.py"
echo.
echo Isaac Sim process exited.
pause