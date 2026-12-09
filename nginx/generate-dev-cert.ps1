$ErrorActionPreference = "Stop"

$certificateDirectory = Join-Path $PSScriptRoot "certs"
$certificatePath = Join-Path $certificateDirectory "fullchain.pem"
$privateKeyPath = Join-Path $certificateDirectory "privkey.pem"

New-Item -ItemType Directory -Force -Path $certificateDirectory | Out-Null

if ((Test-Path $certificatePath) -or (Test-Path $privateKeyPath)) {
    throw "A local certificate already exists. Remove nginx/certs first to regenerate it."
}

$mountPath = (Resolve-Path $certificateDirectory).Path
docker run --rm --mount "type=bind,source=$mountPath,target=/certs" alpine/openssl req `
    -x509 -nodes -days 365 -newkey rsa:2048 `
    -keyout /certs/privkey.pem `
    -out /certs/fullchain.pem `
    -subj "/CN=localhost" `
    -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"

if ($LASTEXITCODE -ne 0) {
    throw "Could not generate the local development certificate."
}

Write-Host "Generated a self-signed localhost certificate in nginx/certs. Do not use it in production."