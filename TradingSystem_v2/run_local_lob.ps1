# Rebuild only the separate exploratory study, without touching manuscript results.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$OldOmp = $env:OMP_NUM_THREADS
$OldBlas = $env:OPENBLAS_NUM_THREADS
try {
    $env:OMP_NUM_THREADS = '3'
    $env:OPENBLAS_NUM_THREADS = '2'
    foreach ($Script in 'local_archives.py','local_books.py','local_history.py','local_experiment.py','local_check.py') {
        & .\.venv\Scripts\python.exe -u $Script
        if ($LASTEXITCODE -ne 0) { throw "Failed $Script" }
    }
    & .\.venv\Scripts\python.exe -m pytest -q tests
    if ($LASTEXITCODE -ne 0) { throw 'Test failure' }
} finally {
    $env:OMP_NUM_THREADS = $OldOmp
    $env:OPENBLAS_NUM_THREADS = $OldBlas
    Pop-Location
}

