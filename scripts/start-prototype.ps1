$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue) {
    throw 'Port 8001 is already in use. Stop the existing prototype before restarting.'
}
if (-not (Test-Path 'tmp/tunnel/cloudflared.exe')) { throw 'Install the verified official cloudflared executable at tmp/tunnel/cloudflared.exe first.' }
& '.venv-production/Scripts/python.exe' 'scripts/prototype_backend.py' --initialize
if ($LASTEXITCODE -ne 0) { throw 'Prototype initialization failed.' }
$settings=Get-Content '.env.prototype' -Raw | ConvertFrom-Json
$prototypeHost=([uri]$settings.VERITRACE_PUBLIC_ORIGIN).Host
$backend=Start-Process -FilePath '.venv-production/Scripts/python.exe' -ArgumentList 'scripts/prototype_backend.py' -WindowStyle Hidden -PassThru -RedirectStandardOutput 'tmp/tunnel/backend.log' -RedirectStandardError 'tmp/tunnel/backend-error.log'
$ready=$false
for ($i=0; $i -lt 30; $i++) {
    try { $r=Invoke-WebRequest 'http://127.0.0.1:8001/livez' -Headers @{Host=$prototypeHost} -UseBasicParsing; $ready=$r.StatusCode -eq 200 } catch {}
    if ($ready) { break }
    if ($backend.HasExited) { throw 'Backend failed to start. See tmp/tunnel/backend-error.log.' }
    Start-Sleep -Seconds 1
}
if (-not $ready) { Stop-Process -Id $backend.Id; throw 'Backend readiness timeout.' }
$tunnel=Start-Process -FilePath 'tmp/tunnel/cloudflared.exe' -ArgumentList 'tunnel','--url','http://127.0.0.1:8001','--http-host-header',$prototypeHost,'--no-autoupdate' -WindowStyle Hidden -PassThru -RedirectStandardOutput 'tmp/tunnel/tunnel.log' -RedirectStandardError 'tmp/tunnel/tunnel-error.log'
@{backendPid=$backend.Id;tunnelPid=$tunnel.Id;startedAt=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content 'tmp/tunnel/processes.json'
Write-Host 'Prototype processes started. The HTTPS URL will appear in tmp/tunnel/tunnel-error.log. Update LOCAL_BACKEND_URL in Vercel and redeploy after each tunnel restart.'
