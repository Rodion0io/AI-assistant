$previousPythonPath = $env:PYTHONPATH
$launchArgs = @('run', '--locked', '--project', $PSScriptRoot)
$envFile = Join-Path $PSScriptRoot '.env'
if (Test-Path -LiteralPath $envFile -PathType Leaf) {
    $launchArgs += @('--env-file', $envFile.Replace('\', '/'))
}

try {
    $env:PYTHONPATH = $PSScriptRoot
    & uvx --from 'uv==0.13.12' uv @launchArgs python -P -m assistant.harness.local @args
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
