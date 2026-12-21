@echo off
cd /d "D:\NVIDIA\IsaacSim"
call "D:\NVIDIA\IsaacSim\python.bat" "D:\NVIDIA\LeatherbackRL\scripts\restart_existing_scene.py"
echo.
echo Isaac Sim exited with code %ERRORLEVEL%.
pause