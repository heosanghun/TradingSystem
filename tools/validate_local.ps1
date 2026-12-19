param([switch]$PaperReplay, [switch]$SplitReplay, [string]$ReplayName='')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$variables = @('PYTHONPATH','HF_HUB_OFFLINE','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONDONTWRITEBYTECODE','TS_RUN_ID','TS_SMOKE_RUN','PYTHONUTF8')
$prior = @{}
foreach ($name in $variables) { $prior[$name]=[Environment]::GetEnvironmentVariable($name) }
function Invoke-CheckedPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Verification failed: $args" }
}
Push-Location $root
try {
    $env:PYTHONUTF8='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:HF_HUB_OFFLINE='1'
    $env:OMP_NUM_THREADS='4'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:TS_RUN_ID=$null
    $env:TS_SMOKE_RUN=$null
    $env:PYTHONPATH="$root\src;$root"
    $python=Join-Path $root '.venv\Scripts\python.exe'
    Invoke-CheckedPython -m pytest -p no:cacheprovider -o 'addopts=' -q --tb=short tests src/ts/baselines/tests
    Invoke-CheckedPython review/verify_hourly.py
    if ($SplitReplay) { Invoke-CheckedPython tools/check_split_replay.py }
    if ($PaperReplay) { Invoke-CheckedPython tools/replay_btc_paper.py }
    Set-Location (Join-Path $root 'TradingSystem_v2')
    $env:PYTHONPATH=$PWD.Path
    $python=Join-Path $PWD '.venv\Scripts\python.exe'
    Invoke-CheckedPython -c 'import prospective; prospective.validate_protocol()'
    Invoke-CheckedPython verify.py --inputs
    Invoke-CheckedPython revision_check.py
    Invoke-CheckedPython -c 'import verify;from cross60 import RUN;from mixed60 import MIX;verify.ROOT=RUN;verify.check();verify.ROOT=MIX;verify.check()'
    Invoke-CheckedPython check_cross_run.py
    Invoke-CheckedPython recovery_status.py
    if ($ReplayName) { Invoke-CheckedPython check_replay.py $ReplayName }
    Invoke-CheckedPython -m pytest -p no:cacheprovider -o 'addopts=' -q --tb=short tests
    Write-Output 'PASS local validation'
} finally {
    Pop-Location
    foreach ($name in $variables) { [Environment]::SetEnvironmentVariable($name,$prior[$name]) }
}
