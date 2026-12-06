@echo off
setlocal
py -3 -m venv .venv
if errorlevel 1 goto error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto error
python -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Setup complete. Run run_windows.bat to start the simulator.
pause
exit /b 0
:error
echo Setup failed. Check that Python 3 is installed and available as 'py'.
pause
exit /b 1
