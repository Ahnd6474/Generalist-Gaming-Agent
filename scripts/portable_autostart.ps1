param([switch]$Enable, [switch]$Disable)
$ErrorActionPreference = 'Stop'
$package = $PSScriptRoot
$hasher = [System.Security.Cryptography.SHA256]::Create()
$identity = [BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($package))).Replace('-', '').Substring(0, 12)
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Startup')) ("GGA Portable $identity.lnk")
if ($Disable) {
    if (Test-Path -LiteralPath $shortcutPath) { Remove-Item -LiteralPath $shortcutPath }
    Write-Host 'Automatic resume disabled. Current download is unchanged.'
} elseif ($Enable) {
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($shortcutPath)
    $link.TargetPath = (Join-Path $package 'GGA-Collector.exe')
    $link.Arguments = 'start --automatic'
    $link.WorkingDirectory = $package
    $link.WindowStyle = 7
    $link.Save()
    Write-Host 'Automatic resume enabled at Windows sign-in (minimized). Stop.cmd stays paused until Start.cmd.'
} else { throw 'Choose -Enable or -Disable.' }
