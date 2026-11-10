# Regenerate full research results, or use -Smoke for isolated validation.
param([switch] $Smoke)
. "$PSScriptRoot\common.ps1"
Initialize-ProjectEnvironment
Push-Location $ProjectRoot
try {
    if ($Smoke) {
        Invoke-ProjectPython -PythonArguments @('scripts/verify_base.py')
        return
    }
    Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'doctor')
    Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'prepare-data', '--config', 'configs/jcp_rbf.yaml')
    # A fresh checkout must train the baseline before dependent extension stages.
    if (-not (Test-Path 'artifacts/runs/jcp-rbf-main/models/LightGBM/model.joblib')) {
        Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'run-all', '--config', 'configs/jcp_rbf.yaml')
    }
    foreach ($config in @('configs/cicids2018_rbf.yaml', 'configs/cicids2017_2018_combined.yaml')) {
        Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'run-all', '--config', $config)
    }
    Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'evaluate-combined', '--config', 'configs/cicids2017_2018_combined.yaml')
    Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'cross-evaluate')
    foreach ($config in @('configs/jcp_rbf.yaml', 'configs/cicids2018_rbf.yaml', 'configs/cicids2017_2018_combined.yaml')) {
        Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'train-edge', '--config', $config)
        Invoke-ProjectPython -PythonArguments @('-m', 'slowdos_rbf.cli', 'benchmark-edge', '--config', $config, '--devices', 'cpu,cuda')
    }
    Write-Host 'All research results produced.' -ForegroundColor Green
} finally {
    Pop-Location
}
