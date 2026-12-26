"""Regression tests for client-readiness P0/P1 fixes and hardware preset APIs."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
TEST_DB_PATH = ROOT_DIR / "test_client_audit.db"

os.environ["PYTEST_CURRENT_TEST"] = "1"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH.as_posix()}"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.auto_detect import select_best_snap_candidate  # noqa: E402
from app.config import DEFAULT_SQLITE_URL, get_settings  # noqa: E402
from app.database import SessionLocal, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.middleware import validate_license_key  # noqa: E402
from app.models import AlertEvent, Camera, SystemSettings, Zone  # noqa: E402
from app.rule_engine import apply_zone_observation, compute_daily_kpis  # noqa: E402
from app.schemas import ZoneObservation  # noqa: E402


def setup_module(module):
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    get_settings.cache_clear()
    init_db()


def teardown_module(module):
    engine.dispose()
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{TEST_DB_PATH}{suffix}")
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def test_desk_zone_never_fires_unattended_or_needs_cleaning_alerts():
    db = SessionLocal()
    try:
        settings = SystemSettings(
            id=1,
            unattended_alert_seconds=5.0,
            dirty_table_alert_seconds=0.0,
            enable_waiter_call_alerts=False,
        )
        cam = Camera(name="Audit Cam", source="0", location="Office Floor", enabled=True)
        db.add(cam)
        db.flush()
        desk = Zone(
            camera_id=cam.id,
            name="Desk 1",
            zone_type="desk",
            points_json="[[0.1,0.1],[0.4,0.1],[0.4,0.4],[0.1,0.4]]",
            state="EMPTY",
        )
        db.add(desk)
        db.commit()
        db.refresh(desk)

        t0 = datetime.now(timezone.utc).replace(tzinfo=None)
        # Employee sits at desk with bottle + cup
        apply_zone_observation(
            db,
            desk,
            ZoneObservation(zone_id=desk.id, occupied_confirmed=True, occupant_count=1, dishware_count=2),
            settings,
            now=t0,
        )
        assert desk.state == "OCCUPIED"

        # 10 minutes later still occupied without staff visit -> must stay OCCUPIED (no UNATTENDED_ALERT)
        _, alerts_mid = apply_zone_observation(
            db,
            desk,
            ZoneObservation(zone_id=desk.id, occupied_confirmed=True, occupant_count=1, dishware_count=2),
            settings,
            now=t0 + timedelta(minutes=10),
        )
        assert desk.state == "OCCUPIED"
        assert alerts_mid == []

        # Employee steps away leaving water bottle/mug -> must return EMPTY (no NEEDS_CLEANING)
        _, alerts_vacate = apply_zone_observation(
            db,
            desk,
            ZoneObservation(zone_id=desk.id, occupied_confirmed=False, occupant_count=0, dishware_count=2),
            settings,
            now=t0 + timedelta(minutes=11),
        )
        assert desk.state == "EMPTY"
        assert alerts_vacate == []
    finally:
        db.close()


def test_local_midnight_kpi_cutoff_and_office_defaults():
    assert DEFAULT_SQLITE_URL.endswith("/cctv_monitor.db")
    ok_vis, _ = validate_license_key("VISIONOPS-OFFICE-2026", "VISIONOPS-OFFICE-2026")
    assert ok_vis
    assert app.title == "VisionOps Office CCTV AI"

    db = SessionLocal()
    try:
        local_mid = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        utc_mid = local_mid.astimezone(timezone.utc).replace(tzinfo=None)
        before_mid = utc_mid - timedelta(minutes=15)
        after_mid = utc_mid + timedelta(minutes=15)

        db.add(
            AlertEvent(
                zone_id=None,
                zone_name="Test Desk",
                camera_id=1,
                event_type="CALLING_WAITER",
                severity="critical",
                message="Yesterday",
                status="RESOLVED",
                created_at=before_mid,
            )
        )
        db.add(
            AlertEvent(
                zone_id=None,
                zone_name="Test Desk",
                camera_id=1,
                event_type="CALLING_WAITER",
                severity="critical",
                message="Today",
                status="RESOLVED",
                created_at=after_mid,
            )
        )
        db.commit()
        kpi = compute_daily_kpis(db)
        assert kpi.total_hand_raises == 1
    finally:
        db.close()


def test_tryon_disabled_and_hardware_preset_endpoints():
    # Default config keeps Try-On router unmounted (Waiter & Try-On hidden from Office CCTV client)
    os.environ.pop("ENABLE_TRYON_MODULE", None)
    get_settings.cache_clear()
    client = TestClient(app)
    r_tryon = client.get("/api/tryon/stores")
    assert r_tryon.status_code == 404

    r_prof = client.get("/api/hardware/profile")
    assert r_prof.status_code == 200
    preset = r_prof.json()["preset"]
    assert preset["hardware_tier"] in {"high_gpu", "intel_igpu", "balanced", "lite"}
    assert preset["target_fps"] >= 1.5

    r_apply = client.post("/api/hardware/apply-preset", json={"force": True, "hardware_tier": "lite", "target_fps": 4.5, "inference_imgsz": 480, "max_stream_width": 768})
    assert r_apply.status_code == 200
    body = r_apply.json()
    assert body["detected_hardware_tier"] == "lite"
    assert body["target_fps"] == 4.5
    assert body["inference_imgsz"] == 480
    assert body["max_stream_width"] == 768


def test_magic_snap_defaults_to_desk_zone():
    z = select_best_snap_candidate([], 0.5, 0.5, mode="group_by_table")
    assert z.zone_type == "desk"
    assert z.name == "Desk"


def test_legacy_backend_db_migrates_safely_to_repo_root(tmp_path):
    import sqlite3
    from app.database import _migrate_legacy_sqlite_if_needed

    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    legacy_db = backend_dir / "cctv_monitor.db"
    target_db = tmp_path / "cctv_monitor.db"

    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO employees (id, name) VALUES (1, 'Mitali')")
    conn.execute("INSERT INTO employees (id, name) VALUES (2, 'Pari')")
    # Pad table so size > 8 KB realistic DB
    conn.execute("CREATE TABLE pad (x TEXT)")
    conn.execute("INSERT INTO pad VALUES (?)", ("A" * 16000,))
    conn.commit()
    conn.close()

    migrated = _migrate_legacy_sqlite_if_needed(tmp_path, target_db)
    assert migrated is True
    assert target_db.is_file()
    conn2 = sqlite3.connect(str(target_db))
    rows = conn2.execute("SELECT name FROM employees ORDER BY id").fetchall()
    conn2.close()
    assert rows == [("Mitali",), ("Pari",)]
    # Second run is a clean no-op
    assert _migrate_legacy_sqlite_if_needed(tmp_path, target_db) is False
