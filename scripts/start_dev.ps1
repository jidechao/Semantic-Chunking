# Development startup script for Windows PowerShell

Write-Host "Starting Semantic Chunking RAG Development Environment" -ForegroundColor Cyan
Write-Host "=" * 50

# Check if Milvus is running
Write-Host "`nChecking Milvus status..." -ForegroundColor Yellow
$milvusRunning = docker ps --filter "name=milvus-standalone" --format "{{.Names}}" 2>$null

if (-not $milvusRunning) {
    Write-Host "Starting Milvus..." -ForegroundColor Yellow
    docker-compose up -d etcd minio milvus
    Write-Host "Waiting for Milvus to be ready..." -ForegroundColor Yellow
    Start-Sleep -Seconds 30
} else {
    Write-Host "Milvus is already running" -ForegroundColor Green
}

# Start backend
Write-Host "`nStarting Backend..." -ForegroundColor Yellow
$backendJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD\backend
    if (-not (Test-Path "venv")) {
        python -m venv venv
        .\venv\Scripts\Activate.ps1
        pip install -r requirements.txt
    } else {
        .\venv\Scripts\Activate.ps1
    }
    uvicorn app.main:app --reload --port 8000
}

# Start frontend
Write-Host "Starting Frontend..." -ForegroundColor Yellow
$frontendJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD\frontend
    if (-not (Test-Path "node_modules")) {
        npm install
    }
    npm run dev
}

Write-Host "`n" + "=" * 50 -ForegroundColor Cyan
Write-Host "Development servers starting..." -ForegroundColor Green
Write-Host "Backend:  http://localhost:8000" -ForegroundColor White
Write-Host "Frontend: http://localhost:3000" -ForegroundColor White
Write-Host "API Docs: http://localhost:8000/docs" -ForegroundColor White
Write-Host "`nPress Ctrl+C to stop all services" -ForegroundColor Yellow

# Wait for jobs
try {
    while ($true) {
        Receive-Job $backendJob, $frontendJob
        Start-Sleep -Seconds 1
    }
} finally {
    Stop-Job $backendJob, $frontendJob
    Remove-Job $backendJob, $frontendJob
}

