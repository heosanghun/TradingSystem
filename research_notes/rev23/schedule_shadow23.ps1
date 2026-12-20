$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$expected='C:\Project\TradingSystem\research_notes\rev23'
if($root -ne $expected){throw 'Install only in the verified Rev23 project directory'}
$script=Join-Path $root 'run_shadow23.ps1'
if(!(Test-Path -LiteralPath $script)){throw 'Missing run_shadow23.ps1'}
$name='TradingSystem-Rev23-Shadow-20261220'
$prior=Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if($prior){throw 'An existing scheduled task with this name will not be replaced'}
# 10:05 KST = 01:05 UTC: shadow23.py only accepts 01:05-01:45 UTC, last valid day 2027-12-17.
$trigger=New-ScheduledTaskTrigger -Daily -At ([datetime]'2026-12-21T10:05:00')
$trigger.EndBoundary='2027-12-18T23:59:00'
$action=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -ExecutionPolicy Bypass -File "'+$script+'"') -WorkingDirectory $root
$settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$owner=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $owner -Description 'Observation only: Rev23 shadow execution-feasibility probe (public klines and quotes, simulated fills). Sends no orders, uses no credentials, writes no sealed file.' | Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName $name | Select-Object NextRunTime
