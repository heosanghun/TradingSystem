param([switch]$FetchMissing)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$OldOmp = $env:OMP_NUM_THREADS
$OldBlas = $env:OPENBLAS_NUM_THREADS
try {
    $env:OMP_NUM_THREADS = '3'
    $env:OPENBLAS_NUM_THREADS = '2'
    if ($FetchMissing) { & .\fetch_lob_months.ps1 }
    foreach ($Script in 'local_archives.py','local_history.py','lob_coverage.py','lob_quotes.py','lob_teacher_gate.py','lob_rebalance.py','lob_transfer.py','lob_followup_check.py') {
        & .\.venv\Scripts\python.exe -u $Script
        if ($LASTEXITCODE -ne 0) { throw "Failed $Script" }
    }
    & .\.venv\Scripts\python.exe -m pytest -q tests
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
} finally {
    $env:OMP_NUM_THREADS = $OldOmp
    $env:OPENBLAS_NUM_THREADS = $OldBlas
    Pop-Location
}

