$ErrorActionPreference = "Stop"

$ProjectDir = "C:\Users\phyow\OneDrive\Desktop\gold_quant_evo"
$LogDir = Join-Path $ProjectDir "logs"
$PythonExe = Join-Path $ProjectDir ".venv\Scripts\python.exe"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("paper_{0}.log" -f [DateTime]::UtcNow.ToString("yyyy-MM-dd"))

Set-Location $ProjectDir
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom
$env:PYTHONIOENCODING = "utf-8"

$StartUtc = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
Add-Content -Path $LogFile -Encoding UTF8 -Value "[$StartUtc] Starting hourly paper run..."

if (-not (Test-Path -LiteralPath $PythonExe)) {
    $ExitCode = 9009
    Add-Content -Path $LogFile -Encoding UTF8 -Value "[$([DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ'))] Project venv Python was not found."
} else {
    & $PythonExe (Join-Path $ProjectDir "live_runner.py") --mode paper *>> $LogFile
    $ExitCode = $LASTEXITCODE
}

$EndUtc = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
Add-Content -Path $LogFile -Encoding UTF8 -Value "[$EndUtc] Finished with exit code $ExitCode"
exit $ExitCode
