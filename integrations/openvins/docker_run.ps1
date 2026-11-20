param(
    [string]$Name = "grassvio-openvins",
    [string]$Image = "grassvio-openvins:humble"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$dockerCommand = Get-Command docker -ErrorAction Stop
$docker = $dockerCommand.Source
if ($docker -match "\.bat$") {
    $docker = (Get-Item $docker).BaseName
}

& $docker info *> $null
if ($LASTEXITCODE -ne 0) {
    & $docker desktop start | Out-Null
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Seconds 2
        & $docker info *> $null
        if ($LASTEXITCODE -eq 0) {
            break
        }
    }
}
if ($LASTEXITCODE -ne 0) {
    throw "Docker Desktop did not become ready"
}

& $docker run --rm -it `
    --name $Name `
    --volume "${repo}:/workspace/grassvio" `
    --workdir /workspace/grassvio `
    $Image
