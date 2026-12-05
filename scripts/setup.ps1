# Create an isolated Python 3.11 environment and install the tested dependency set.
param([switch] $SkipDataCheck)
. "$PSScriptRoot\common.ps1"
Push-Location $ProjectRoot
try {
    $prefix = Join-Path $ProjectRoot '.venv'
    if (-not ((Test-Path "$prefix\python.exe") -or (Test-Path "$prefix\Scripts\python.exe"))) {
        $conda = Get-Command conda -ErrorAction SilentlyContinue
        $condaPath = if ($conda) { $conda.Source } else { $null }
        if (-not $condaPath) {
            foreach ($name in @('miniconda3', 'anaconda3')) {
                $candidate = Join-Path $env:USERPROFILE "$name\Scripts\conda.exe"
                if (Test-Path $candidate) { $condaPath = $candidate; break }
            }
        }
        if ($condaPath) {
            & $condaPath create --prefix $prefix --override-channels -c conda-forge python=3.11 pip -y
        } else {
            & py -3.11 -m venv $prefix
        }
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 environment creation failed.' }
    }
    Initialize-ProjectEnvironment
    Invoke-ProjectPython -PythonArguments @('-c', 'import sys; assert sys.version_info[:2] == (3, 11), sys.version')
    $lock = Join-Path $ProjectRoot 'requirements-lock.txt'
    if (Test-Path $lock) {
        Invoke-ProjectPython -PythonArguments @('-m', 'pip', 'install', '--extra-index-url', 'https://download.pytorch.org/whl/cu124', '-r', $lock)
        Invoke-ProjectPython -PythonArguments @('-m', 'pip', 'install', '-e', '.[dev]', '-c', $lock)
    } else {
        Invoke-ProjectPython -PythonArguments @('-m', 'pip', 'install', 'torch==2.6.0+cu124', '--index-url', 'https://download.pytorch.org/whl/cu124')
        Invoke-ProjectPython -PythonArguments @('-m', 'pip', 'install', '-e', '.[dev]')
    }
    Invoke-ProjectPython -PythonArguments @('-m', 'pip', 'check')
    if (-not $SkipDataCheck) {
        Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'doctor')
    }
} finally {
    Pop-Location
}
