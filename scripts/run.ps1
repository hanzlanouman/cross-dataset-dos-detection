param([Parameter(ValueFromRemainingArguments = $true)][string[]] $Arguments)
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    & (Get-ProjectPython) -m slowdos_rbf.cli @Arguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
