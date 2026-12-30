$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$bat = Join-Path $root 'DAILY_MONITOR.bat'
if (!(Test-Path $bat)) { throw 'Missing DAILY_MONITOR.bat' }
$action = New-ScheduledTaskAction -Execute $env:ComSpec -Argument ('/d /c ""' + $bat + '""') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At 8:00AM
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'GreenLedger Daily Monitor' -Action $action -Trigger $trigger -Settings $settings -Force
