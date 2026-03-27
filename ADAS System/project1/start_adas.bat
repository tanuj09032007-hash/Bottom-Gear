@echo off
echo ============================================================
echo   ADAS Perception System — Starting Up
echo ============================================================
echo.

cd /d "%~dp0"

echo Installing dependencies (if needed)...
pip install -r requirements.txt --quiet

echo.
echo Starting server on http://localhost:8000
echo Press Ctrl+C to stop.
echo.

timeout /t 2 /nobreak > nul
start http://localhost:8000

python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
