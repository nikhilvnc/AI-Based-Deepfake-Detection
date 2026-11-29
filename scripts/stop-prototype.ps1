$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
$statePath=Join-Path $projectRoot 'tmp/tunnel/processes.json'
if (-not (Test-Path -LiteralPath $statePath)) { Write-Host 'No prototype process record found.'; exit }
$state=Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
foreach ($entry in @(@{id=$state.tunnelPid;name='cloudflared.exe'},@{id=$state.backendPid;name='python.exe'})) {
    $process=Get-CimInstance Win32_Process -Filter "ProcessId=$($entry.id)" -ErrorAction SilentlyContinue
    if (-not $process) { continue }
    if ($process.Name -ne $entry.name -or -not $process.ExecutablePath.StartsWith($projectRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or $process.CreationDate -gt ([datetime]$state.startedAt).AddSeconds(2)) {
        throw "Process $($entry.id) does not match the recorded prototype. Refusing to stop it."
    }
    # The Windows venv launcher can have a Python child; stop its own process tree.
    & taskkill.exe /PID $entry.id /T /F | Out-Null
}
Write-Host 'Prototype stopped. The public backend tunnel is offline; stored history remains on disk.'
