$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $Root "runtime"

foreach ($Name in @("backend", "frontend")) {
  $PidFile = Join-Path $Runtime "$Name.pid"
  if (Test-Path $PidFile) {
    $ServicePid = (Get-Content $PidFile | Select-Object -First 1).Trim()
    if ($ServicePid) {
      $Process = Get-Process -Id $ServicePid -ErrorAction SilentlyContinue
      if ($Process) {
        Stop-Process -Id $ServicePid
        Write-Host "Stopped $Name ($ServicePid)"
      }
    }
    Remove-Item $PidFile -Force
  }
}
