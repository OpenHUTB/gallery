@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"

if exist "..\..\.venv\Scripts\activate.bat" (
    call "..\..\.venv\Scripts\activate.bat"
)

if not defined CARLA_ROOT (
    set "CARLA_ROOT=%USERPROFILE%\Desktop\carla\CARLA_0.9.15\WindowsNoEditor"
)

python -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',2000))==0 else 1)"
if errorlevel 1 (
    if exist "%CARLA_ROOT%\CarlaUE4.exe" (
        echo Starting CARLA server...
        start "" "%CARLA_ROOT%\CarlaUE4.exe" -windowed -ResX=1280 -ResY=720 -quality-level=Low
    ) else (
        echo [WARN] CARLA server was not found at:
        echo %CARLA_ROOT%\CarlaUE4.exe
        echo Please start CARLA manually, then rerun this script.
    )
)

python main.py %*

echo.
echo Program exited.
pause
endlocal
