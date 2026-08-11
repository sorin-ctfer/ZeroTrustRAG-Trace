$ErrorActionPreference = "Stop"

$BackendHost = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$BackendPort = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "9001" }
$FrontendHost = if ($env:FRONTEND_HOST) { $env:FRONTEND_HOST } else { "127.0.0.1" }
$FrontendPort = if ($env:FRONTEND_PORT) { $env:FRONTEND_PORT } else { "5173" }

$Urls = @(
  "http://${BackendHost}:${BackendPort}/api/health",
  "http://${BackendHost}:${BackendPort}/api/agent/manifest",
  "http://${FrontendHost}:${FrontendPort}"
)

foreach ($Url in $Urls) {
  $Response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 10
  Write-Host "$($Response.StatusCode) $Url"
}
