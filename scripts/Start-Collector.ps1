param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$stateDir = Join-Path $projectRoot 'data\state'
New-Item -ItemType Directory -Force $stateDir | Out-Null
$pidFile = Join-Path $stateDir 'launcher.pid'
$scriptPath = Join-Path $PSScriptRoot 'collect.py'
if (Test-Path -LiteralPath $pidFile) {
    $previousPid = [int](Get-Content -LiteralPath $pidFile -Raw).Trim()
    $previousProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $previousPid) -ErrorAction SilentlyContinue
    if ($previousProcess -and $previousProcess.CommandLine -and $previousProcess.CommandLine.Contains($scriptPath)) {
        Write-Output ('Collector already running: PID ' + $previousPid)
        exit 0
    }
}
if ($Resume) {
    $stopFile = Join-Path $stateDir 'STOP'
    if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile }
}
if (Test-Path -LiteralPath (Join-Path $stateDir 'STOP')) { exit 0 }
$pythonPath = (Get-Command python.exe).Source
$collectorProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-u', ('"' + $scriptPath + '"'), 'all') -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $stateDir 'collector.stdout.log') -RedirectStandardError (Join-Path $stateDir 'collector.stderr.log') -PassThru
$collectorProcess.Id | Set-Content -LiteralPath (Join-Path $stateDir 'launcher.pid')
Write-Output ('Collector launched: PID ' + $collectorProcess.Id)
