$ErrorActionPreference = "Stop"

$certificateDirectory = Join-Path $PSScriptRoot "certs"
$certificatePath = Join-Path $certificateDirectory "fullchain.pem"
$privateKeyPath = Join-Path $certificateDirectory "privkey.pem"

New-Item -ItemType Directory -Force -Path $certificateDirectory | Out-Null

$mkcertCommand = Get-Command mkcert -ErrorAction SilentlyContinue
if (-not $mkcertCommand) {
    throw "mkcert is required. Install it with: winget install --id FiloSottile.mkcert -e"
}

if ((Test-Path $certificatePath) -or (Test-Path $privateKeyPath)) {
    throw "A local certificate already exists. Move nginx/certs/fullchain.pem and privkey.pem before regenerating."
}

& $mkcertCommand.Source -install
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the local mkcert CA."
}

& $mkcertCommand.Source -cert-file $certificatePath -key-file $privateKeyPath localhost 127.0.0.1 ::1

if ($LASTEXITCODE -ne 0) {
    throw "Could not generate the trusted local development certificate."
}

Write-Host "Generated a mkcert localhost certificate in nginx/certs. It is for local development only."