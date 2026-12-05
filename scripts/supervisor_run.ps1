param(
    [Parameter(Mandatory)][ValidateSet('freeze','score','seeds','paper')][string]$Stage,
    [Parameter(Mandatory)][string]$CicRun,
    [Parameter(Mandatory)][string]$ExternalRun,
    [string]$InputCsv,
    [string]$Destination
)
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    if ($Stage -eq 'paper') {
        if (-not $Destination) { throw 'The paper stage requires -Destination.' }
        Invoke-ProjectPython -PythonArguments @('scripts/supervisor_paper.py', $CicRun, $ExternalRun, $Destination)
    } elseif ($Stage -eq 'seeds') {
        if (-not $InputCsv) { throw 'The seeds stage requires -InputCsv.' }
        Invoke-ProjectPython -PythonArguments @('scripts/supervisor_seeds.py', $CicRun, $ExternalRun, $InputCsv)
    } else {
        $studyArgs = @('scripts/supervisor_external.py', $Stage, $CicRun, $ExternalRun)
        if ($Stage -eq 'score') {
            if (-not $InputCsv) { throw 'The score stage requires -InputCsv.' }
            $studyArgs += @('--csv', $InputCsv)
        }
        Invoke-ProjectPython -PythonArguments $studyArgs
    }
} finally { Pop-Location }
