. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    Invoke-ProjectPython -PythonArguments @('-m', 'ruff', 'check', 'src', 'tests', 'scripts/verify_base.py')
    # Avoid the inaccessible system pytest temp directory on this Windows host.
    $temp = Join-Path $ProjectRoot ('artifacts\validation\pytest-' + [guid]::NewGuid().ToString('N'))
    Invoke-ProjectPython -PythonArguments @('-m', 'pytest', '-q', '--basetemp', $temp)
} finally {
    Pop-Location
}
