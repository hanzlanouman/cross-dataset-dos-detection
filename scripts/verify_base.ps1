param([switch] $SkipPipeline, [string] $Output)
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    $arguments = @('scripts/verify_base.py')
    if ($SkipPipeline) { $arguments += '--skip-pipeline' }
    if ($Output) { $arguments += @('--output', $Output) }
    Invoke-ProjectPython -PythonArguments $arguments
} finally {
    Pop-Location
}
