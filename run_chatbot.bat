@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    py -3.11 -m venv .venv
    if errorlevel 1 goto fail
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m streamlit run app.py
goto end
:fail
echo Setup failed. Install Python 3.11 or 3.12 and follow README.md.
pause
:end
