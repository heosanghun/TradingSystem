$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$expected='C:\Project\TradingSystem\research_notes\rev20'
if($root -ne $expected){throw 'Install only in the verified Rev20 project directory'}
$python='C:\Project\TradingSystem\.venv\Scripts\python.exe'
$script=Join-Path $root 'cycle20.py'
if(!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath $script)){throw 'Missing project runtime'}
$name='TradingSystem-Rev20-Paper-20261220'
$prior=Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if($prior){throw 'An existing scheduled task with this name will not be replaced'}
$trigger=New-ScheduledTaskTrigger -Daily -At ([datetime]'2027-01-01T18:10:00')
$trigger.EndBoundary='2028-01-31T23:59:00'
$action=New-ScheduledTaskAction -Execute $python -Argument ('-B "'+$script+'"') -WorkingDirectory $root
$settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$owner=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $owner -Description 'BTCUSDT public monthly archive verification and offline Rev20 simulation only. No orders.' | Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName $name | Select-Object NextRunTime

