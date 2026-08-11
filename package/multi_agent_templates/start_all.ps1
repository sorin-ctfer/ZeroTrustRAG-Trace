$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $Root "runtime"
New-Item -ItemType Directory -Force -Path $Runtime | Out-Null

$Backend = Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$Root\start_backend.ps1`"" -PassThru
$Frontend = Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$Root\start_frontend.ps1`"" -PassThru

$Backend.Id | Out-File -Encoding ascii (Join-Path $Runtime "backend.pid")
$Frontend.Id | Out-File -Encoding ascii (Join-Path $Runtime "frontend.pid")

$BackendHost = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$BackendPort = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "9001" }
$FrontendHost = if ($env:FRONTEND_HOST) { $env:FRONTEND_HOST } else { "127.0.0.1" }
$FrontendPort = if ($env:FRONTEND_PORT) { $env:FRONTEND_PORT } else { "5173" }

Write-Host "Backend:  http://${BackendHost}:${BackendPort}"
Write-Host "Frontend: http://${FrontendHost}:${FrontendPort}"
Write-Host "Runtime:  $Runtime"
