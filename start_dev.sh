#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "  VisionOps CCTV AI Monitoring System - Dev Launcher"
echo "============================================================"

if [ ! -f ".env" ]; then
  echo "[Setup] Creating .env from .env.example..."
  cp .env.example .env
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if command -v python3.11 >/dev/null 2>&1; then
  PYTHON_BIN="python3.11"
fi

if [ ! -d ".venv" ]; then
  echo "[Setup] Creating Python virtual environment using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv .venv
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"
echo "[Setup] Installing Backend & Vision-Engine Python dependencies..."
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r backend/requirements.txt -r vision-engine/requirements.txt

if [ ! -d "frontend/node_modules" ]; then
  echo "[Setup] Installing Frontend npm dependencies..."
  (cd frontend && npm install)
fi

cleanup() {
  echo ""
  echo "[Shutdown] Stopping all services..."
  kill "${PIDS[@]:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

PIDS=()

echo "[Launch] Starting FastAPI Backend (http://localhost:8000)..."
(cd backend && "$VENV_PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000) &
PIDS+=($!)

sleep 2

echo "[Launch] Starting React Frontend (http://localhost:5173)..."
(cd frontend && npm run dev) &
PIDS+=($!)

echo "[Launch] Starting Hardware-Adaptive Vision Engine..."
(cd vision-engine && "$VENV_PY" -m app.main) &
PIDS+=($!)

echo ""
echo "All services running! Press Ctrl+C to stop."
echo "  Dashboard:       http://localhost:5173"
echo "  Zone Calibrator: http://localhost:5173/calibrate"
echo "  Waiter Mobile:   http://localhost:5173/waiter"
echo "  Backend API:     http://localhost:8000/docs"

wait
