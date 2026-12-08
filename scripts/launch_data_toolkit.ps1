param(
    [ValidateSet('run','collect','process','verify','status','stop','plan')][string]$Command='run',
    [switch]$Automatic,[switch]$EnableAutostart,[switch]$DisableAutostart
)
$ErrorActionPreference='Stop'
$dataRoot=Split-Path $PSScriptRoot -Parent
$projectRoot=Split-Path $dataRoot -Parent
$manifest=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'package.json') -Raw | ConvertFrom-Json
$hash=[string]$manifest.archive_sha256
if ($hash -notmatch '^[0-9a-f]{64}$') { throw 'Invalid package checksum' }
$shortcutPath=Join-Path ([Environment]::GetFolderPath('Startup')) ('GGA Toolkit '+$hash.Substring(0,12)+'.lnk')
if ($DisableAutostart) {
    if (Test-Path -LiteralPath $shortcutPath) { Remove-Item -LiteralPath $shortcutPath }
    Write-Output 'Automatic resume disabled.';exit 0
}
if ($EnableAutostart) {
    $shell=New-Object -ComObject WScript.Shell
    $link=$shell.CreateShortcut($shortcutPath)
    $link.TargetPath=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $link.Arguments='-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "'+$PSCommandPath+'" -Automatic'
    $link.WorkingDirectory=$projectRoot;$link.WindowStyle=7;$link.Save()
    Write-Output 'Automatic collection and processing resume enabled at sign-in.';exit 0
}
if ($Command -eq 'stop') {
    $state=Join-Path $dataRoot 'state'
    New-Item -ItemType Directory -Path $state -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $state 'STOP') -Value 'Stop requested by user'
    Write-Output 'Stop requested. Current processing step may need time to finish.';exit 0
}
$runtime=Join-Path $dataRoot ('.runtime\'+$hash)
$ready=Join-Path $runtime 'installed.ok'
$exe=Join-Path $runtime ($manifest.folder+'\'+$manifest.executable)
if (-not (Test-Path -LiteralPath $ready)) {
    $mutex=New-Object System.Threading.Mutex($false,('Local\GGAInstall'+$hash.Substring(0,16)))
    if (-not $mutex.WaitOne(0)) { throw 'Package installation is already running.' }
    try {
        New-Item -ItemType Directory -Path $runtime -Force | Out-Null
        $zip=Join-Path $runtime 'package.zip'
        $target=[IO.File]::Open($zip,[IO.FileMode]::Create)
        try {
            foreach ($part in $manifest.parts) {
                if ($part.name -notmatch '^GGA-Toolkit\.zip\.\d{3}$') { throw 'Invalid package part name' }
                $path=Join-Path $PSScriptRoot $part.name
                if ((Get-Item -LiteralPath $path).Length -ne $part.bytes -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $part.sha256) { throw ('Package part damaged: '+$part.name) }
                $inputStream=[IO.File]::OpenRead($path)
                try { $inputStream.CopyTo($target) } finally { $inputStream.Dispose() }
            }
        } finally { $target.Dispose() }
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash) { throw 'Package checksum mismatch' }
        Expand-Archive -LiteralPath $zip -DestinationPath $runtime -Force
        if (-not (Test-Path -LiteralPath $exe)) { throw 'Executable missing from package' }
        Set-Content -LiteralPath $ready -Value $hash
        Remove-Item -LiteralPath $zip
    } finally { $mutex.ReleaseMutex();$mutex.Dispose() }
}
$arguments=@($Command,'--root',$projectRoot)
if ($Automatic) { $arguments+='--automatic' }
& $exe @arguments
exit $LASTEXITCODE
