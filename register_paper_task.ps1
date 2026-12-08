$ErrorActionPreference = "Stop"

$TaskName = "GoldQuantEvo_PaperHourly"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptPath = Join-Path $ProjectDir "run_paper_hourly.ps1"
if (-not (Test-Path -LiteralPath $ScriptPath)) {
    throw "Paper wrapper not found: $ScriptPath"
}

$NowUtc = [DateTime]::UtcNow
$NextHourUtc = $NowUtc.Date.AddHours($NowUtc.Hour + 1).AddSeconds(5)
$StartBoundary = $NextHourUtc.ToString("yyyy-MM-ddTHH:mm:ssZ", [Globalization.CultureInfo]::InvariantCulture)
$UserSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$XmlScriptPath = [System.Security.SecurityElement]::Escape($ScriptPath)
$XmlProjectDir = [System.Security.SecurityElement]::Escape($ProjectDir)

# Register it disabled. It cannot invoke the paper runner until explicitly enabled.
$TaskXml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Runs frozen gold_quant_evo v001 paper trader hourly at 00:05 UTC for a 72-hour soak. Initially disabled until Demo credentials are configured.</Description>
  </RegistrationInfo>
  <Triggers>
    <TimeTrigger>
      <Repetition>
        <Interval>PT1H</Interval>
        <Duration>P3D</Duration>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>$StartBoundary</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>$UserSid</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>false</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT5M</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>powershell.exe</Command>
      <Arguments>-NoProfile -NonInteractive -ExecutionPolicy Bypass -File &quot;$XmlScriptPath&quot;</Arguments>
      <WorkingDirectory>$XmlProjectDir</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@

Register-ScheduledTask -TaskName $TaskName -Xml $TaskXml -Force | Out-Null
$Registered = Get-ScheduledTask -TaskName $TaskName
$RegisteredXml = [xml](Export-ScheduledTask -TaskName $TaskName)
$EnabledNode = $RegisteredXml.Task.Settings.Enabled
$StartNode = $RegisteredXml.Task.Triggers.TimeTrigger.StartBoundary
if ($EnabledNode -ne "false" -or $Registered.State -ne "Disabled") {
    Disable-ScheduledTask -TaskName $TaskName | Out-Null
    $Registered = Get-ScheduledTask -TaskName $TaskName
}
if ($Registered.State -ne "Disabled") {
    throw "The task was registered but could not be kept disabled. Remove it before proceeding."
}

Write-Host "Registered disabled task: $TaskName"
Write-Host "UTC start boundary: $StartNode"
Write-Host "Enable only after confirming Demo credentials are configured: Enable-ScheduledTask -TaskName '$TaskName'"
