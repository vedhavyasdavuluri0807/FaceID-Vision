#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" ]]; then
  echo "Warning: scripts/setup.sh is intended for macOS (detected ${OS_NAME} ${ARCH_NAME})."
else
  if [[ "${ARCH_NAME}" == "arm64" ]]; then
    echo "Detected macOS Apple Silicon (arm64)."
  else
    echo "Detected macOS Intel (${ARCH_NAME})."
  fi
fi

# Locate Python 3.12 or 3.11
PYTHON_BIN=""
for candidate in \
  python3.12 \
  python3.11 \
  /opt/homebrew/bin/python3.12 \
  /opt/homebrew/bin/python3.11 \
  /usr/local/bin/python3.12 \
  /usr/local/bin/python3.11 \
  python3; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    VER="$("${candidate}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [[ "${VER}" == "3.12" || "${VER}" == "3.11" ]]; then
      PYTHON_BIN="$(command -v "${candidate}")"
      break
    fi
  fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Error: Python 3.11 or 3.12 is required. Install with: brew install python@3.12" >&2
  exit 1
fi

echo "Using Python interpreter: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Creating virtual environment (.venv)..."
  "${PYTHON_BIN}" -m venv .venv
fi

echo "Installing dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "Downloading and verifying official YuNet & SFace ONNX models..."
.venv/bin/python scripts/download_models.py

if [[ ! -f ".env" && -f ".env.example" ]]; then
  echo "Notice: .env not found. Copy .env.example to .env and add your Supabase URL + Publishable Key."
fi

echo "Running automated test suite..."
.venv/bin/python -m pytest -v

echo ""
echo "Setup complete."
echo "Note: On first webcam launch, allow Camera access when macOS prompts (System Settings -> Privacy & Security -> Camera)."
echo "Launch FaceID Vision with:"
echo "  ./.venv/bin/python main.py"
