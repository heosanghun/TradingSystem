param([switch]$Train, [switch]$Publish)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path $python)) { throw 'Use the project virtual environment, see README.md' }
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:PYTHONUTF8 = '1'
    function Invoke-StudyPython {
        & $python @args
        if ($LASTEXITCODE -ne 0) { throw "Python failed for $args" }
    }
    if ($Train) {
        if (-not (Test-Path 'data\l2_inventory.csv')) { throw 'Missing private inputs' }
        foreach ($directory in @('artifacts','results')) {
            New-Item -ItemType Directory -Force -Path $directory | Out-Null
        }
        foreach ($file in @('lob.py','encode.py','teacher.py','study1.py','policy.py','student.py','audit.py')) {
            Invoke-StudyPython $file
        }
    }
    Invoke-StudyPython 'verify.py'
    Invoke-StudyPython 'demo.py'
    Invoke-StudyPython -m pytest -q tests
    if ($Publish) {
        foreach ($file in @('figures.py','fill_tables.py','publish.py')) {
            Invoke-StudyPython $file
        }
    }
} finally {
    Pop-Location
}
