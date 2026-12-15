$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path $Python)) { $Python = "python" }
& $Python -m streamlit run opinion_monitor/app.py --server.port 8502
if ($LASTEXITCODE -ne 0) { throw "Streamlit startup failed" }
