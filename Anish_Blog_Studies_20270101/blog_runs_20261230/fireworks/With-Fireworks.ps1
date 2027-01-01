$ErrorActionPreference = 'Stop'
$base = Join-Path $env:LOCALAPPDATA "SPAR"
$python = Join-Path $base 'fw312\Scripts\python.exe'
$previousKey = $env:FIREWORKS_API_KEY
$previousTier = $env:FIREWORKS_TRAINING_TIER
$previousSession = $env:FIREWORKS_SESSION_ID
$previousSource = $env:FIREWORKS_CLIENT_SOURCE
try {
    $secret = Get-Content -Raw -LiteralPath (Join-Path $base 'fireworks-20261230.dpapi') | ConvertTo-SecureString
    $env:FIREWORKS_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    $env:FIREWORKS_TRAINING_TIER = 'free'
    $env:FIREWORKS_CLIENT_SOURCE = 'fireworks-training-skill/2.3.0'
    $env:FIREWORKS_SESSION_ID = [guid]::NewGuid().ToString()
    if ($args.Length -eq 0) { & $python -B (Join-Path $PSScriptRoot 'free_session.py') }
    else { & $python -B @args }
    if ($LASTEXITCODE -ne 0) { throw "Fireworks local process returned $LASTEXITCODE." }
} finally {
    $env:FIREWORKS_API_KEY = $previousKey
    $env:FIREWORKS_TRAINING_TIER = $previousTier
    $env:FIREWORKS_SESSION_ID = $previousSession
    $env:FIREWORKS_CLIENT_SOURCE = $previousSource
}
