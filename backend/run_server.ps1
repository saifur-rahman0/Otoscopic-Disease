$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = "C:\Users\Saifu\anaconda3\envs\env_py310\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}
Set-Location $ScriptDir
Write-Host "Starting EarCare Otoscopic AI Backend on http://0.0.0.0:8000 ..."
& $PythonExe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
