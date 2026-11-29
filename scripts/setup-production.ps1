param([string]$PythonExe='python')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
& $PythonExe -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required.' }
if (-not (Test-Path '.venv-production/Scripts/python.exe')) {
    & $PythonExe -m venv .venv-production
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated production environment.' }
}
& $PythonExe -m pip --python .venv-production install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU runtime installation failed.' }
& $PythonExe -m pip --python .venv-production install -r requirements-production.txt -c requirements-production-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Production dependency installation failed.' }
& $PythonExe -m pip --python .venv-production check
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
foreach ($script in @('scripts/download_model.py','scripts/download_general_model.py','scripts/download_face_features.py')) {
    & '.venv-production/Scripts/python.exe' $script
    if ($LASTEXITCODE -ne 0) { throw "Model preparation failed: $script" }
}
Push-Location frontend
try {
    & npm.cmd ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend install failed.' }
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
} finally { Pop-Location }
& '.venv-production/Scripts/python.exe' -c 'from backend.model_integrity import verify_models; verify_models()'
if ($LASTEXITCODE -ne 0) { throw 'Model integrity verification failed.' }
Write-Host 'Production runtime prepared. See docs/DEPLOYMENT.md for protected hosting.'
