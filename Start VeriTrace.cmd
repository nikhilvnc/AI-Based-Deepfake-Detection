@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project Python environment is missing. See QUICKSTART.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\doctor.py
if errorlevel 1 (
  echo Readiness check failed. See QUICKSTART.md.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 in your browser. Keep this window open.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
