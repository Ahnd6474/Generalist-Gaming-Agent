param([switch]$Refresh,[switch]$Follow,[switch]$Resume)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pidFile = Join-Path $projectRoot 'data\state\audit.pid'
$stopFile = Join-Path $projectRoot 'data\audit\STOP'
if ($Resume -and (Test-Path -LiteralPath $stopFile)) { Remove-Item -LiteralPath $stopFile }
if (Test-Path -LiteralPath $stopFile) { exit 0 }
if (Test-Path -LiteralPath $pidFile) {
    $previousPid = [int](Get-Content -LiteralPath $pidFile -Raw).Trim()
    $previousProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $previousPid) -ErrorAction SilentlyContinue
    if ($previousProcess -and $previousProcess.CommandLine -match 'audit_all.py|run_audit_pipeline.py|watch_audit.py') { Write-Output 'Audit already running'; exit 0 }
}
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$arguments = @('-u',('"' + (Join-Path $PSScriptRoot 'run_audit_pipeline.py') + '"'))
if ($Refresh) { $arguments += '--refresh' }
if ($Follow) { $arguments += '--follow' }
$process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $projectRoot 'data\state\audit-pipeline.stdout.log') -RedirectStandardError (Join-Path $projectRoot 'data\state\audit-pipeline.stderr.log') -PassThru
$process.Id | Set-Content -LiteralPath $pidFile
Write-Output ('Audit pipeline launched: ' + $process.Id)
