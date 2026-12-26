<#
.SYNOPSIS
Launch the terminal push-to-talk GSLM2-Chat CLI on Windows (native mic + WSL2 GPU backend).
#>
param(
    [string]$WslDistro = "Ubuntu",
    [string]$Device = "",
    [string]$Adapter = "",
    [switch]$NoAdapter,
    [double]$Temperature = 1.05,
    [double]$TopP = 0.90,
    [int]$Steps = 240
)

$ErrorActionPreference = "Stop"
$CliPath = Join-Path $PSScriptRoot "gslm2_chat\cli.py"

$PyArgs = @(
    "-u", $CliPath,
    "--wsl-distro", $WslDistro,
    "--temperature", "$Temperature",
    "--top-p", "$TopP",
    "--steps", "$Steps"
)
if ($Device -ne "") { $PyArgs += @("--device", $Device) }
if ($NoAdapter) { $PyArgs += "--no-adapter" }
elseif ($Adapter -ne "") { $PyArgs += @("--adapter", $Adapter) }

& python @PyArgs
