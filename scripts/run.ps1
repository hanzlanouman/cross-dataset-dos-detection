# Forward CLI options verbatim, including --out, which PowerShell's advanced
# parameter binder treats as an abbreviation for its own output parameters.
$cliArguments = $args
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    & (Get-ProjectPython) -m slowdos_rbf.cli @cliArguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
