<#
.SYNOPSIS
Launch the GSLM2-Chat Nearfield Signal Web UI on Windows via WSL2 and open it in your browser.

.EXAMPLE
.\launch_ui.ps1
.\launch_ui.ps1 -Port 7860 -NoAdapter
#>
param(
    [string]$WslDistro = "Ubuntu",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 7860,
    [string]$Adapter = "",
    [switch]$NoAdapter,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoWin = $PSScriptRoot
$Drive = $RepoWin.Substring(0, 1).ToLower()
$Rest = $RepoWin.Substring(2).Replace("\", "/")
$RepoWsl = "/mnt/$Drive$Rest"

$Url = "http://${HostAddr}:${Port}"
Write-Host "=== GSLM2-Chat // Nearfield Signal Web UI ===" -ForegroundColor Cyan
Write-Host "Starting WSL2 server -> $Url" -ForegroundColor Gray

if (-not $NoBrowser) {
    Start-Process $Url
}

$ExtraArgs = @("--host", $HostAddr, "--port", "$Port")
if ($NoAdapter) {
    $ExtraArgs += "--no-adapter"
} elseif ($Adapter -ne "") {
    $AdDrive = $Adapter.Substring(0, 1).ToLower()
    $AdRest = $Adapter.Substring(2).Replace("\", "/")
    $ExtraArgs += @("--adapter", "/mnt/$AdDrive$AdRest")
}

& wsl -d $WslDistro -- bash "$RepoWsl/launch_ui.sh" @ExtraArgs
