param(
    [string]$Dataset = "out/openvins/20260926_102706d",
    [double]$Speed = 0.5,
    [int]$DurationSeconds = 35,
    [string]$Image = "grassvio-openvins:humble"
)

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Dataset = $Dataset.Replace("\", "/")
$dockerCommand = Get-Command docker -ErrorAction Stop
$docker = $dockerCommand.Source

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

& $docker run --rm `
    --volume "${repo}:/workspace/grassvio" `
    --workdir /workspace/grassvio `
    $Image `
    bash "/workspace/grassvio/integrations/openvins/run_trajectory.sh" `
    "/workspace/grassvio/$Dataset" $Speed $DurationSeconds
