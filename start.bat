@echo off
title Arrakis RAG
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Membuat venv baru di .venv ^(sekali saja, beberapa menit^) ...
    python -m venv .venv || goto :error
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126 || .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :error
    .venv\Scripts\pip install -r requirements.txt || goto :error
    .venv\Scripts\python -c "import torch; print('GPU terdeteksi:', torch.cuda.is_available())"
)

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

echo [2/3] Memeriksa Ollama ...
tasklist /fi "imagename eq ollama.exe" | find /i "ollama.exe" >nul || (
    start "Ollama" /min ollama serve
    timeout /t 3 >nul
)

echo [3/3] Menyalakan server, browser terbuka otomatis saat model siap ...
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "do { Start-Sleep 2 } until (try { Invoke-WebRequest http://localhost:8000/api/health -UseBasicParsing } catch {}); Start-Process http://localhost:8000"
.venv\Scripts\python -X utf8 server.py
pause
exit /b

:error
echo Gagal menyiapkan venv. Cek koneksi internet dan Python, lalu jalankan start.bat lagi.
rmdir /s /q .venv
pause
