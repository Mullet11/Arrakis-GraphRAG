# Demo UAS: pastikan Ollama jalan, lalu nyalakan server web dan buka browser
$Host.UI.RawUI.WindowTitle = "Arrakis RAG - server"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:HF_HUB_OFFLINE = "1"          # tidak menghubungi internet saat demo
$env:TRANSFORMERS_OFFLINE = "1"
Set-Location $PSScriptRoot
& "E:\Semester 5\AI\Praktik-RAG\venv\Scripts\Activate.ps1"
if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) { Start-Process "ollama" -ArgumentList "serve" -WindowStyle Minimized; Start-Sleep 3 }
Start-Job { Start-Sleep 25; Start-Process "http://localhost:8000" } | Out-Null
python -X utf8 server.py
