param([Parameter(Mandatory)][ValidateSet('prepare','fit','diagnostics','corrected','sensitivity','hybrid','benchmark','report')] [string] $Stage,
      [Parameter(Mandatory)][string] $Output)
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    Invoke-ProjectPython -PythonArguments @("scripts/review_$Stage.py", $Output)
} finally { Pop-Location }
