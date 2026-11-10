$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Get-ProjectPython {
    foreach ($relative in @('.venv\Scripts\python.exe', '.venv\python.exe')) {
        $candidate = Join-Path $ProjectRoot $relative
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    throw 'Project Python is missing. Run scripts\setup.ps1 first.'
}

function Initialize-ProjectEnvironment {
    $env:PYTHONNOUSERSITE = '1'
    $env:MPLBACKEND = 'Agg'
    foreach ($name in @('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')) {
        if (-not [Environment]::GetEnvironmentVariable($name, 'Process')) {
            [Environment]::SetEnvironmentVariable($name, '4', 'Process')
        }
    }
    $prefix = Join-Path $ProjectRoot '.venv'
    $env:PATH = "$prefix;$prefix\Library\bin;$prefix\Scripts;$env:PATH"
}

function Invoke-ProjectPython {
    param([string[]] $PythonArguments)
    & (Get-ProjectPython) @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed (exit $LASTEXITCODE): $($PythonArguments -join ' ')"
    }
}
