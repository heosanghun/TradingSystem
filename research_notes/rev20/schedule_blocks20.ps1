$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$expected='C:\Project\TradingSystem\research_notes\rev20'
if($root -ne $expected){throw 'Install only in the verified Rev20 project directory'}
$python='C:\Project\TradingSystem\.venv\Scripts\python.exe'
$script=Join-Path $root 'track_blocks20.py'
if(!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath $script)){throw 'Missing project runtime'}
$name='TradingSystem-Rev20-Blocks-20261220'
$prior=Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if($prior){throw 'An existing scheduled task with this name will not be replaced'}
# 20:40 daily: after the 18:10 main cycle has had time to finish a monthly simulation.
$trigger=New-ScheduledTaskTrigger -Daily -At ([datetime]'2027-01-01T20:40:00')
$trigger.EndBoundary='2028-01-31T23:59:00'
$action=New-ScheduledTaskAction -Execute $python -Argument ('-B "'+$script+'"') -WorkingDirectory $root
$settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$owner=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $owner -Description 'Observation only: monthly discriminating-event counts for the Rev20 forward validation. Reads outputs, sends no orders, writes no frozen file.' | Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName $name | Select-Object NextRunTime
