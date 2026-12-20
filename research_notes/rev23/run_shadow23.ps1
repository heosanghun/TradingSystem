# Rev23 shadow execution probe driver (observation only; no orders, no credentials).
# Daily at 01:05 UTC (10:05 KST): klines -> plan -> public quotes -> settle.
# shadow23.py enforces the window itself (01:05-01:45 UTC, 2026-12-20 + 363 days,
# append-only, no backfill); this wrapper only sequences the four steps and logs.
# New file outside the Rev23 seal; it never writes to a sealed file.
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$expected='C:\Project\TradingSystem\research_notes\rev23'
if($root -ne $expected){throw 'Run only from the verified Rev23 project directory'}
$python='C:\Project\TradingSystem\.venv\Scripts\python.exe'
if(!(Test-Path -LiteralPath $python)){throw 'Missing project runtime'}
$log=Join-Path $root 'shadow_runs.log'
function Write-Log([string]$m){Add-Content -LiteralPath $log -Value ([DateTime]::UtcNow.ToString('u')+' '+$m)}
function Invoke-Step([string]$name,[scriptblock]$body){
    try{
        $out=(& $body 2>&1 | ForEach-Object { "$_" }) -join ' | '
        if($LASTEXITCODE){Write-Log ($name+' FAIL exit='+$LASTEXITCODE+': '+$out);exit 1}
        Write-Log ($name+' ok: '+$out)
    }catch{
        Write-Log ($name+' FAIL: '+$_.Exception.Message);exit 1
    }
}
$ErrorActionPreference='Continue'
$global:LASTEXITCODE=0
# Windows PowerShell 5.1 does not preload System.Net.Http used by recent23/quotes23.
Add-Type -AssemblyName System.Net.Http
Write-Log 'start'
# 1) Hourly klines for the plan input (folder named by the current 01:00 UTC hour).
Invoke-Step 'recent23' { & (Join-Path $root 'recent23.ps1') }
# 2) Verify the seal chain and write today's plan (phase 0) or load it (phases 1-2).
Invoke-Step 'plan' { & $python -B (Join-Path $root 'shadow23.py') }
# 3) Public depth/trades snapshots, collected only after the plan exists.
Invoke-Step 'quotes23' { & (Join-Path $root 'quotes23.ps1') }
# 4) Simulated fills against the fresh book; shadow23 requires observations < 300 s old.
Invoke-Step 'settle' { & $python -B (Join-Path $root 'shadow23.py') settle }
Write-Log 'done'
