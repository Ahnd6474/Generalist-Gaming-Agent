$projectRoot = Split-Path $PSScriptRoot -Parent
$stateDir = Join-Path $projectRoot 'data\state'
New-Item -ItemType Directory -Force $stateDir | Out-Null
'Paused by user. Start-Collector.ps1 -Resume to continue.' | Set-Content -LiteralPath (Join-Path $stateDir 'STOP')
Write-Output 'Stop requested. Partial files are retained. Automatic login restart stays paused.'
