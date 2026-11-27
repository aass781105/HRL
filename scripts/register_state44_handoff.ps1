param(
    [Parameter(Mandatory)][int]$SourcePid,
    [Parameter(Mandatory)][datetime]$FirstCheck,
    [string]$Python = (Join-Path $env:USERPROFILE 'anaconda3\envs\newest_environment\python.exe')
)

$ErrorActionPreference = 'Stop'
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($account -match 'CodexSandbox') {
    throw 'Register the task as the logged-in Windows user, not the tool sandbox.'
}
if ($FirstCheck -le (Get-Date)) { throw 'FirstCheck must be in the future.' }

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$entry = Join-Path $PSScriptRoot 'run_state44_handoff.py'
$pythonw = Join-Path (Split-Path $Python) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -or
    -not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
    throw 'Python or pythonw was not found in newest_environment.'
}

$source = Get-Process -Id $SourcePid
if ($source.ProcessName -ne 'python') { throw 'SourcePid is not a Python process.' }
$started = $source.StartTime.ToUniversalTime().Ticks
$taskName = 'HLPPO-State44-L098-Handoff-' + $FirstCheck.ToString('yyyyMMdd')
$runDir = Join-Path $repo ('analysis_results/' + $taskName)
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "Task already exists: $taskName"
}

$argumentLine = ('"{0}" --source-pid {1} --source-started {2} --python "{3}" --run-dir "{4}" --task-name "{5}"' -f
    $entry, $SourcePid, $started, $Python, $runDir, $taskName)
$action = New-ScheduledTaskAction -Execute $pythonw -Argument $argumentLine -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Once -At $FirstCheck -RepetitionInterval (New-TimeSpan -Minutes 30)
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings |
    Out-Null
$job = Get-ScheduledTask -TaskName $taskName
$info = $job | Get-ScheduledTaskInfo
[pscustomobject]@{
    TaskName = $job.TaskName
    NextRunTime = $info.NextRunTime.ToString('yyyy-MM-dd HH:mm:ss')
    Repetition = $job.Triggers[0].Repetition.Interval
    RunDir = $runDir
    Principal = $job.Principal.UserId
    State = $job.State
} | Format-List
