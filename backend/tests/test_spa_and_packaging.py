"""Tests for single-port SPA serving on port 8000, pre-flight bootstrapper, and 1-click installer files."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def test_single_port_spa_does_not_shadow_api():
    os.environ["PYTEST_CURRENT_TEST"] = "1"
    from app.main import app

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    dist_index = REPO_ROOT / "frontend" / "dist" / "index.html"
    if dist_index.is_file():
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "<!doctype html" in r_root.text.lower() or "<html" in r_root.text.lower()
        r_missing_api = client.get("/api/does-not-exist")
        assert r_missing_api.status_code == 404


def test_bootstrap_all_models_dry_run_and_installer_scripts_present():
    required_files = [
        REPO_ROOT / "Install_VisionOps.bat",
        REPO_ROOT / "Stop_VisionOps.bat",
        REPO_ROOT / "Uninstall_VisionOps.bat",
        REPO_ROOT / "Build_Shareable_Package.bat",
        REPO_ROOT / "start_office_server.bat",
        REPO_ROOT / "update_office_pc.bat",
        REPO_ROOT / "ensure_runtime.bat",
        REPO_ROOT / "vision-engine" / "scripts" / "bootstrap_all_models.py",
    ]
    for f in required_files:
        assert f.is_file(), f"Missing installer script: {f}"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "vision-engine" / "scripts" / "bootstrap_all_models.py"), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[PreFlight] Dry-run OK" in proc.stdout
