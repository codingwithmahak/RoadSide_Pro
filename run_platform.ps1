# Launch Roadside Pro (FastAPI backend + Streamlit 8-screen dashboard)
$ErrorActionPreference = "Stop"

Write-Host "Starting Roadside Pro FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath ".\.venv\Scripts\uvicorn.exe" -ArgumentList "backend.api:app", "--host", "127.0.0.1", "--port", "8000" -NoNewWindow

Start-Sleep -Seconds 2
Write-Host "Starting Roadside Pro Streamlit Dashboard on http://127.0.0.1:8501 ..." -ForegroundColor Green
& ".\.venv\Scripts\streamlit.exe" run "frontend\app.py" --server.port 8501
