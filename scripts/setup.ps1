<#
.SYNOPSIS
    Automated Windows setup script for FaceID Vision v0.1.0.
.DESCRIPTION
    Creates the Python 3.12 virtual environment, installs dependencies,
    downloads and verifies official YuNet & SFace ONNX models, and runs pytest.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) {
            python -m venv .venv
        }
    }

    Write-Host "Installing Python dependencies..." -ForegroundColor Cyan
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\pip.exe install --upgrade -r requirements.txt

    Write-Host "Verifying OpenCV, NumPy ABI, and TLS CA bundle..." -ForegroundColor Cyan
    .\.venv\Scripts\python.exe -c "import certifi, ssl, cv2, numpy; ssl.create_default_context(cafile=certifi.where()); print(f'OpenCV {cv2.__version__} + NumPy {numpy.__version__} OK')"

    Write-Host "Downloading and verifying official YuNet & SFace ONNX models..." -ForegroundColor Cyan
    .\.venv\Scripts\python.exe scripts\download_models.py

    if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
        Write-Host "Notice: .env not found. Copy .env.example to .env and add your Supabase URL + Publishable Key." -ForegroundColor Yellow
    }

    Write-Host "Running automated test suite..." -ForegroundColor Cyan
    .\.venv\Scripts\python.exe -m pytest -v

    Write-Host "`nSetup complete. Launch the application with:" -ForegroundColor Green
    Write-Host "  .\.venv\Scripts\python.exe main.py" -ForegroundColor White
}
finally {
    Pop-Location
}
