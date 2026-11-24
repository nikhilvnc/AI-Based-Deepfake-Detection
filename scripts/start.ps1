$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path '.venv/Scripts/python.exe')) { throw 'Create the Python environment first. See README.md.' }
if (-not (Test-Path 'frontend/dist/index.html')) { throw 'Build the frontend first: cd frontend; npm install; npm run build' }
& '.venv/Scripts/python.exe' scripts/doctor.py
if ($LASTEXITCODE -ne 0) { throw 'Readiness check failed. See QUICKSTART.md.' }
Write-Host 'VeriTrace: http://127.0.0.1:8000'
& '.venv/Scripts/python.exe' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
