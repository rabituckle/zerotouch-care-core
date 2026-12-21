$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Chua co .venv. Tao moi truong Python 3.10-3.12 va cai requirements-web.txt theo README.'
}
Write-Host 'ZeroTouch Care: http://127.0.0.1:8000 (Ctrl+C de dung)'
& $pythonPath -m zerotouch.web @args
