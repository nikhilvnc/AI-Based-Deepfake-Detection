param([string]$PythonExe = '', [switch]$SkipFrontend, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if ($CheckOnly) {
    if (-not (Test-Path '.venv/Scripts/python.exe')) { throw 'Project environment is missing. Run setup without -CheckOnly.' }
    & '.venv/Scripts/python.exe' scripts/doctor.py
    if ($LASTEXITCODE -ne 0) { throw 'Readiness check failed.' }
    exit 0
}
$taskPython = $PythonExe
if (-not $taskPython) {
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        try { $candidate = & py -3.12 -c 'import sys; print(sys.executable)' 2>$null } catch { $candidate = $null }
        if ($candidate -and $LASTEXITCODE -eq 0) { $taskPython = $candidate.Trim() }
    }
    if (-not $taskPython) {
        $bundledPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
        if (Test-Path -LiteralPath $bundledPython) { $taskPython = $bundledPython }
    }
}
if (-not $taskPython) { throw 'Python 3.12 was not found. Install it or pass -PythonExe with its full path.' }
function Invoke-TaskPython {
    param([string[]]$Arguments)
    & $taskPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python command failed: $($Arguments -join ' ')" }
}
Invoke-TaskPython -Arguments @('-c', 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"')
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    Invoke-TaskPython -Arguments @('-m','venv','--without-pip','.venv')
}
Invoke-TaskPython -Arguments @('-m','pip','--python','.venv','install','torch==2.6.0','--index-url','https://download.pytorch.org/whl/cpu')
Invoke-TaskPython -Arguments @('-m','pip','--python','.venv','install','-r','requirements-lock.txt')
& '.venv/Scripts/python.exe' scripts/download_model.py
if ($LASTEXITCODE -ne 0) { throw 'Model download failed. Check the network connection and retry setup.' }
& '.venv/Scripts/python.exe' scripts/download_general_model.py
if ($LASTEXITCODE -ne 0) { throw 'Whole-image model download failed. Check the network connection and retry setup.' }
& '.venv/Scripts/python.exe' scripts/download_face_features.py
if ($LASTEXITCODE -ne 0) { throw 'Face-landmark model download failed. Check the network connection and retry setup.' }
if (-not $SkipFrontend) {
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw 'Node.js/npm was not found. Install Node.js 22, or use -SkipFrontend with the packaged frontend build.' }
    Push-Location frontend
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}
& '.venv/Scripts/python.exe' scripts/doctor.py
if ($LASTEXITCODE -ne 0) { throw 'Setup finished with failed readiness checks.' }
Write-Host 'Setup complete. Run scripts/start.ps1 or double-click Start VeriTrace.cmd.'
