# Manage the local tennis-data.co.uk collector tunnel (Docker locally or in WSL).
# Mirrors horse-racing-predictions/start_vpn.ps1.
[CmdletBinding()]
param(
    [ValidateSet('Up', 'Down', 'Status', 'Logs')]
    [string]$Action = 'Up',
    [string]$Distribution
)

$ErrorActionPreference = 'Stop'
$configPath = Join-Path $PSScriptRoot 'local\vpn\tennis-data.conf'
if ($Action -eq 'Up' -and -not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Missing Proton configuration: $configPath. Generate a UK WireGuard config in your Proton account and save it there. See docs/local_vpn.md."
}

$composeArgs = @('compose', '-f', 'compose.vpn.yaml')
switch ($Action) {
    'Up'    { $composeArgs += @('up', '--detach', '--wait', '--wait-timeout', '180') }
    'Down'  { $composeArgs += 'down' }
    'Status'{ $composeArgs += 'ps' }
    'Logs'  { $composeArgs += @('logs', '--tail', '80') }
}

if (-not $Distribution -and (Get-Command docker -ErrorAction SilentlyContinue)) {
    Push-Location $PSScriptRoot
    try {
        & docker @composeArgs
        $composeExitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} else {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw 'Docker or WSL is required. See docs/local_vpn.md.'
    }
    $wslArguments = @()
    if ($Distribution) { $wslArguments += @('--distribution', $Distribution) }
    $wslArguments += @('--cd', $PSScriptRoot, '--exec', 'docker')
    & wsl.exe @wslArguments @composeArgs
    $composeExitCode = $LASTEXITCODE
}
if ($composeExitCode -ne 0) {
    throw 'VPN Compose command failed. Check the output above and ensure Docker is running.'
}
if ($Action -eq 'Up') {
    Write-Host 'Tunnel started. HTTP proxy for tennis-data.co.uk: http://127.0.0.1:18884'
}
