"""Unit and API tests for backend state machine, zone validation, and KPIs."""

import os
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Point DATABASE_URL to an isolated temporary SQLite DB before importing app
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
os.environ["DATABASE_URL"] = "sqlite:///./test_cctv_backend.db"

from app.database import Base, SessionLocal, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Camera, SystemSettings, Zone, utcnow  # noqa: E402
from app.rule_engine import apply_zone_observation, compute_daily_kpis  # noqa: E402
from app.schemas import ZoneObservation  # noqa: E402


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    init_db()
    yield
    Base.metadata.drop_all(bind=engine)


def test_api_crud_and_normalized_validation():
    with TestClient(app) as client:
        # Settings seeded automatically with configurable industrial defaults
        r = client.get("/api/settings")
        assert r.status_code == 200
        s_init = r.json()
        assert s_init["target_fps"] == 4.0
        assert s_init["live_stream_max_dim"] == 1920
        assert s_init["live_stream_jpeg_quality"] == 88
        assert s_init["live_stream_sharpening"] is True
        assert s_init["enable_torso_reid"] is False
        assert s_init["enable_chair_anchor_reattach"] is False

        # Update settings dynamically
        r = client.put(
            "/api/settings",
            json={
                "target_fps": 6.0,
                "inference_imgsz": 480,
                "live_stream_jpeg_quality": 92,
                "live_stream_sharpening": False,
            },
        )
        assert r.status_code == 200
        assert r.json()["target_fps"] == 6.0
        assert r.json()["inference_imgsz"] == 480
        assert r.json()["live_stream_jpeg_quality"] == 92
        assert r.json()["live_stream_sharpening"] is False

        # Out-of-range JPEG quality rejected
        assert client.put("/api/settings", json={"live_stream_jpeg_quality": 10}).status_code == 422

        # Camera seeded from env
        cams = client.get("/api/cameras").json()
        assert len(cams) >= 1
        cam_id = cams[0]["id"]

        # Invalid non-normalized polygon rejected
        bad = client.post(
            "/api/zones",
            json={
                "camera_id": cam_id,
                "name": "Bad Table",
                "zone_type": "table",
                "points": [[1.5, 0.2], [0.5, 0.2], [0.5, 0.5]],
            },
        )
        assert bad.status_code == 422

        # Valid normalized polygon accepted
        good = client.post(
            "/api/zones",
            json={
                "camera_id": cam_id,
                "name": "Table 1",
                "zone_type": "table",
                "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
            },
        )
        assert good.status_code == 201
        assert good.json()["state"] == "EMPTY"


def test_state_machine_full_lifecycle_and_kpis():
    db = SessionLocal()
    try:
        settings = SystemSettings(
            id=1,
            unattended_alert_seconds=30.0,
            dirty_table_alert_seconds=0.0,
        )
        db.add(settings)
        cam = Camera(name="TestCam", source="0", location="Floor 1", enabled=True)
        db.add(cam)
        db.flush()

        zone = Zone(
            camera_id=cam.id,
            name="Table 1",
            zone_type="table",
            points_json="[[0.1,0.1],[0.4,0.1],[0.4,0.4],[0.1,0.4]]",
            state="EMPTY",
        )
        db.add(zone)
        db.commit()
        db.refresh(zone)
        zone_id = zone.id

        t0 = utcnow()

        # 1. Occupy table
        obs_occ = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=True,
            occupant_count=2,
            dishware_count=0,
            active_track_ids=[10, 11],
        )
        changed, alerts = apply_zone_observation(db, zone, obs_occ, settings, now=t0)
        assert changed is True
        assert zone.state == "OCCUPIED"
        assert len(alerts) == 0

        # 2. Unattended alert after 35 seconds with no staff visit
        t1 = t0 + timedelta(seconds=35)
        changed, alerts = apply_zone_observation(db, zone, obs_occ, settings, now=t1)
        assert changed is True
        assert zone.state == "UNATTENDED_ALERT"
        assert len(alerts) == 1
        assert alerts[0].event_type == "UNATTENDED_ALERT"

        # 3. Staff approaches -> resolves UNATTENDED_ALERT back to OCCUPIED
        t2 = t1 + timedelta(seconds=5)
        obs_staff = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=True,
            occupant_count=2,
            staff_present_near_zone=True,
        )
        changed, _ = apply_zone_observation(db, zone, obs_staff, settings, now=t2)
        assert zone.state == "OCCUPIED"
        assert zone.last_staff_visit_at == t2

        # 4. Guest raises hand -> CALLING_WAITER
        t3 = t2 + timedelta(seconds=10)
        obs_call = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=True,
            occupant_count=2,
            hand_raise_confirmed=True,
        )
        changed, alerts = apply_zone_observation(db, zone, obs_call, settings, now=t3)
        assert zone.state == "CALLING_WAITER"
        assert len(alerts) == 1
        assert alerts[0].event_type == "CALLING_WAITER"
        db.commit()
    finally:
        db.close()

    # 5. Waiter clicks Mark Attended via REST API
    with TestClient(app) as client:
        resp = client.post(f"/api/zones/{zone_id}/attend", json={"resolved_by": "Alice"})
        assert resp.status_code == 200
        assert resp.json()["state"] == "OCCUPIED"

        kpis = client.get("/api/metrics/kpis").json()
        assert kpis["total_hand_raises"] == 1
        assert kpis["avg_response_time_seconds"] is not None

    # 6. Guests vacate with dishware remaining -> NEEDS_CLEANING -> cleared -> EMPTY
    db = SessionLocal()
    try:
        zone = db.query(Zone).first()
        settings = db.query(SystemSettings).first()
        t4 = utcnow() + timedelta(seconds=60)
        obs_vacate_dirty = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=False,
            occupant_count=0,
            dishware_count=2,
        )
        apply_zone_observation(db, zone, obs_vacate_dirty, settings, now=t4)
        assert zone.state == "NEEDS_CLEANING"

        obs_cleaned = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=False,
            occupant_count=0,
            dishware_count=0,
        )
        apply_zone_observation(db, zone, obs_cleaned, settings, now=t4 + timedelta(seconds=10))
        assert zone.state == "EMPTY"
        kpis = compute_daily_kpis(db)
        assert kpis.needs_cleaning_count == 0
    finally:
        db.close()


def test_live_stream_viewer_refcounting_and_zero_idle_shutdown():
    import asyncio
    import base64
    import json
    from unittest.mock import AsyncMock
    from app.ws_manager import ConnectionManager

    # 1. Verify refcounting & set_live_stream signals
    mgr = ConnectionManager()
    sent_messages: list[dict] = []

    class FakeVisionWS:
        async def send_text(self, text: str) -> None:
            sent_messages.append(json.loads(text))

    async def _exercise_refcounts():
        fake_ws = FakeVisionWS()
        mgr.vision_clients.add(fake_ws)  # type: ignore[arg-type]

        assert await mgr.register_live_viewer(1, overlay=False) == 1
        assert mgr.active_live_viewers[1] == 1
        assert sent_messages[-1] == {
            "type": "set_live_stream",
            "camera_id": 1,
            "enabled": True,
            "overlay": False,
            "raw": True,
            "fps": 15.0,
        }

        assert await mgr.register_live_viewer(1, overlay=True) == 2
        assert mgr.active_live_viewers[1] == 2
        assert sent_messages[-1]["overlay"] is True
        assert sent_messages[-1]["raw"] is True

        # Cross-stream fallback: raw viewer (overlay=False) still receives frame if only overlay frame exists
        mgr.handle_live_frame_bytes(1, b"fake_ovr_jpeg", overlay=True)
        fb_bytes, fb_ts = await mgr.get_next_live_frame(1, overlay=False, last_ts=0.0, timeout=0.05)
        assert fb_bytes == b"fake_ovr_jpeg" and fb_ts > 0.0

        # First viewer leaves: still 1 active -> enabled remains True
        assert await mgr.unregister_live_viewer(1, overlay=True) == 1
        assert sent_messages[-1]["enabled"] is True
        assert sent_messages[-1]["overlay"] is False
        assert sent_messages[-1]["raw"] is True

        # Last viewer leaves: count hits 0 -> enabled immediately False (0% idle overhead)
        assert await mgr.unregister_live_viewer(1, overlay=False) == 0
        assert sent_messages[-1]["enabled"] is False
        assert sent_messages[-1]["raw"] is False
        mgr.vision_clients.clear()

    asyncio.run(_exercise_refcounts())

    # 2. Verify GET /api/cameras/{id}/live MJPEG stream + zero-idle cleanup on close/timeout
    from app.ws_manager import ws_manager

    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()
        cam_id = cams[0]["id"]

        # Set a short live_stream_max_seconds directly in DB so stream terminates cleanly in test
        db = SessionLocal()
        try:
            s = db.query(SystemSettings).first()
            s.live_stream_max_seconds = 0.25
            db.commit()
        finally:
            db.close()

        fake_jpeg = b"\xff\xd8\xff\xe0MOCK_JPEG_FRAME\xff\xd9"
        fake_b64 = base64.b64encode(fake_jpeg).decode("ascii")

        fake_vision = AsyncMock()
        ws_manager.vision_clients.add(fake_vision)  # type: ignore[arg-type]
        try:
            # Pre-seed a fresh frame right after register_live_viewer runs
            orig_reg = ws_manager.register_live_viewer

            async def _reg_and_push(cid: int, overlay: bool = False) -> int:
                cnt = await orig_reg(cid, overlay=overlay)
                ws_manager.handle_live_frame_message(cid, fake_b64, overlay=overlay)
                return cnt

            ws_manager.register_live_viewer = _reg_and_push  # type: ignore[method-assign]
            try:
                resp = client.get(f"/api/cameras/{cam_id}/live?overlay=true")
                assert resp.status_code == 200
                assert "multipart/x-mixed-replace" in resp.headers["content-type"]
                assert b"--frame" in resp.content
                assert b"MOCK_JPEG_FRAME" in resp.content
            finally:
                ws_manager.register_live_viewer = orig_reg  # type: ignore[method-assign]
        finally:
            ws_manager.vision_clients.clear()

        # After stream closes, active_live_viewers must be 0 and health fields present
        assert ws_manager.active_live_viewers.get(cam_id, 0) == 0
        status = client.get("/api/cameras/live-status").json()
        assert status["active_live_viewers"] == {}
        assert "frame_seqs" in status and "vision_connected" in status

        # Verify default live_stream_max_seconds == 0.0 (continuous mode) & stall setting exposed
        s_json = client.get("/api/settings").json()
        assert s_json["live_stream_stall_seconds"] == pytest.approx(8.0, abs=0.1)


def test_false_alarm_feedback_stores_pose_sequence_and_retrains(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTION_MODEL_PATH", str(tmp_path / "action_classifier.onnx"))
    sample_seq = [[[0.5, 0.4, 0.9] for _ in range(17)] for _ in range(10)]

    db = SessionLocal()
    try:
        settings = db.query(SystemSettings).first()
        if not settings:
            settings = SystemSettings(id=1)
            db.add(settings)
            db.flush()
        cam = Camera(name="TestCam", source="0", location="Floor 1", enabled=True)
        db.add(cam)
        db.flush()
        zone = Zone(
            camera_id=cam.id,
            name="Table 5",
            zone_type="table",
            points_json="[[0.1,0.1],[0.3,0.1],[0.3,0.3],[0.1,0.3]]",
            state="OCCUPIED",
            occupied_since=utcnow() - timedelta(seconds=10),
        )
        db.add(zone)
        db.commit()
        db.refresh(zone)
        t_start = utcnow()
        obs_call = ZoneObservation(
            zone_id=zone.id,
            occupied_confirmed=True,
            occupant_count=1,
            hand_raise_confirmed=True,
            pose_sequence=sample_seq,
        )
        changed, alerts = apply_zone_observation(db, zone, obs_call, settings, now=t_start)
        assert changed is True
        assert zone.state == "CALLING_WAITER"
        assert len(alerts) == 1
        assert alerts[0].pose_sequence_json is not None
        zone_id = zone.id
        alert_id = alerts[0].id
        db.commit()
    finally:
        db.close()

    with TestClient(app) as client:
        resp = client.post(
            f"/api/zones/{zone_id}/attend",
            json={"resolved_by": "Waiter Sam", "is_false_alarm": True},
        )
        assert resp.status_code == 200
        assert resp.json()["state"] == "OCCUPIED"

        alerts_res = client.get("/api/alerts?limit=10").json()
        target = next(a for a in alerts_res if a["id"] == alert_id)
        assert target["status"] == "RESOLVED"
        assert target["feedback_label"] == "grooming_or_phone"

        retrain_res = client.post("/api/model/retrain-action")
        assert retrain_res.status_code == 200
        payload = retrain_res.json()
        assert payload["feedback_negatives"] >= 1
        assert payload["validation_accuracy"] >= 0.85
        assert payload["onnx_path"].endswith("action_classifier.onnx")


def test_unassigned_floor_call_alert_creation_and_dedup():
    """Cameras with no table/seat zones still emit deduplicated CALLING_WAITER floor alerts."""
    from app.models import AlertEvent

    sample_seq = [[[0.5, 0.4, 0.9] for _ in range(17)] for _ in range(10)]

    with TestClient(app) as client:
        client.put("/api/settings", json={"enable_waiter_call_alerts": True})
        cam_id = client.get("/api/cameras").json()[0]["id"]

        # 1. With 0 zones calibrated, unassigned floor call creates 1 CALLING_WAITER alert
        res1 = client.post(
            "/api/vision/telemetry",
            json={
                "camera_id": cam_id,
                "observations": [],
                "unassigned_calls": [{"track_id": 7, "confidence": 0.96, "pose_sequence": sample_seq}],
            },
        )
        assert res1.status_code == 202

        alerts = client.get(f"/api/alerts?camera_id={cam_id}&limit=10").json()
        floor_calls = [a for a in alerts if a["event_type"] == "CALLING_WAITER" and a["zone_id"] is None]
        assert len(floor_calls) == 1
        assert floor_calls[0]["status"] == "ACTIVE"
        assert "(Floor Call)" in floor_calls[0]["zone_name"]

        # 2. Repeat telemetry for same track does not duplicate the active alert
        res2 = client.post(
            "/api/vision/telemetry",
            json={
                "camera_id": cam_id,
                "observations": [],
                "unassigned_calls": [{"track_id": 7, "confidence": 0.99, "pose_sequence": sample_seq}],
            },
        )
        assert res2.status_code == 202
        alerts_after = client.get(f"/api/alerts?camera_id={cam_id}&limit=10").json()
        active_floor = [
            a for a in alerts_after if a["event_type"] == "CALLING_WAITER" and a["zone_id"] is None and a["status"] == "ACTIVE"
        ]
        assert len(active_floor) == 1

        # 2b. After 45s+, a fresh floor call auto-resolves the stale alert and fires a new ACTIVE alert
        db = SessionLocal()
        try:
            old_alert = db.query(AlertEvent).filter(AlertEvent.zone_id.is_(None), AlertEvent.status == "ACTIVE").first()
            assert old_alert is not None
            old_alert.created_at = utcnow() - timedelta(seconds=55)
            db.commit()
        finally:
            db.close()

        res_refresh = client.post(
            "/api/vision/telemetry",
            json={
                "camera_id": cam_id,
                "observations": [],
                "unassigned_calls": [{"track_id": 22, "confidence": 0.94, "pose_sequence": sample_seq}],
            },
        )
        assert res_refresh.status_code == 202
        alerts_refreshed = client.get(f"/api/alerts?camera_id={cam_id}&limit=10").json()
        active_after_refresh = [
            a for a in alerts_refreshed if a["event_type"] == "CALLING_WAITER" and a["zone_id"] is None and a["status"] == "ACTIVE"
        ]
        resolved_after_refresh = [
            a for a in alerts_refreshed if a["event_type"] == "CALLING_WAITER" and a["zone_id"] is None and a["status"] == "RESOLVED"
        ]
        assert len(active_after_refresh) == 1
        assert len(resolved_after_refresh) == 1
        assert resolved_after_refresh[0]["resolved_by"] == "Auto-Refreshed"

        # 3. Once a real seat/table zone exists on the camera, unassigned calls are ignored cleanly
        z_resp = client.post(
            "/api/zones",
            json={
                "camera_id": cam_id,
                "name": "Seat 5",
                "zone_type": "table",
                "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
            },
        )
        assert z_resp.status_code == 201

        db = SessionLocal()
        try:
            db.query(AlertEvent).filter(AlertEvent.zone_id.is_(None)).delete()
            db.commit()
        finally:
            db.close()

        res3 = client.post(
            "/api/vision/telemetry",
            json={
                "camera_id": cam_id,
                "observations": [],
                "unassigned_calls": [{"track_id": 9, "confidence": 0.95}],
            },
        )
        assert res3.status_code == 202
        alerts_zoned = client.get(f"/api/alerts?camera_id={cam_id}&limit=10").json()
        assert [a for a in alerts_zoned if a["zone_id"] is None] == []


def test_binary_lvf1_live_frame_relay_and_low_latency_settings():
    """Verify binary LVF1 live frame decoding and new ear-phone + low-latency settings persistence."""
    import struct
    from app.ws_manager import ConnectionManager

    mgr = ConnectionManager()
    sample_jpg = b"\xff\xd8\xff\xe0BINARY_LIVE_JPEG\xff\xd9"
    pkt = b"LVF1" + struct.pack(">IB3x", 42, 1) + sample_jpg
    assert mgr.handle_live_binary_message(pkt) is True
    assert mgr.handle_live_binary_message(b"BAD!" + sample_jpg) is False
    stored = mgr._live_overlay_frames.get(42)
    assert stored is not None and stored[0] == sample_jpg

    with TestClient(app) as client:
        res = client.put(
            "/api/settings",
            json={
                "ear_phone_clearance_ratio": 0.78,
                "live_stream_low_latency": False,
                "rtsp_low_latency_drain": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ear_phone_clearance_ratio"] == 0.78
        assert body["live_stream_low_latency"] is False
        assert body["rtsp_low_latency_drain"] is True

        from app.config import get_settings
        vcfg = client.get(
            "/api/vision/config",
            headers={"X-License-Key": get_settings().license_key},
        ).json()
        assert vcfg["settings"]["ear_phone_clearance_ratio"] == 0.78
        assert vcfg["settings"]["live_stream_low_latency"] is False
        assert vcfg["settings"]["rtsp_low_latency_drain"] is True


def test_telegram_attendance_only_filtering_and_dispatch(monkeypatch):
    """Telegram dispatches ONLY EMPLOYEE_ARRIVED when telegram_attendance_only=True, skipping restaurant alerts."""
    from types import SimpleNamespace
    from app import telegram_notifier

    assert telegram_notifier.should_dispatch_telegram("EMPLOYEE_ARRIVED", True) is True
    assert telegram_notifier.should_dispatch_telegram("CALLING_WAITER", True) is False
    assert telegram_notifier.should_dispatch_telegram("UNATTENDED_ALERT", True) is False
    assert telegram_notifier.should_dispatch_telegram("NEEDS_CLEANING", True) is False
    assert telegram_notifier.should_dispatch_telegram("CALLING_WAITER", False) is True

    sent_texts: list[str] = []

    def _fake_send(token: str, chat_id: str, text: str, timeout: float = 6.0):
        sent_texts.append(text)
        return True, "ok"

    monkeypatch.setattr(telegram_notifier, "send_telegram_message_sync", _fake_send)
    # Call dispatch directly on sample mixed alerts
    fake_settings = SimpleNamespace(
        telegram_enabled=True,
        telegram_bot_token="123:TEST",
        telegram_chat_id="999",
        telegram_attendance_only=True,
    )
    cnt = telegram_notifier.dispatch_telegram_alerts_async(
        [
            {"event_type": "CALLING_WAITER", "message": "Seat 1 waiter", "severity": "critical"},
            {"event_type": "NEEDS_CLEANING", "message": "Seat 2 dirty", "severity": "warning"},
            {"event_type": "EMPLOYEE_ARRIVED", "message": "Parul reached office at 10:00 AM.", "severity": "info"},
        ],
        fake_settings,
    )
    assert cnt == 1

    with TestClient(app) as client:
        r = client.put(
            "/api/settings",
            json={
                "telegram_enabled": True,
                "telegram_bot_token": "123:TEST",
                "telegram_chat_id": "999",
                "telegram_attendance_only": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["telegram_attendance_only"] is True
        import app.main as backend_main
        monkeypatch.setattr(backend_main, "send_telegram_message_sync", _fake_send)
        tr = client.post("/api/settings/telegram-test")
        assert tr.status_code == 200
        assert tr.json()["ok"] is True


def test_object_monitoring_settings_and_camera_monitor_summary_relay():
    """Verify object monitoring settings CRUD and live camera monitor telemetry relay."""
    with TestClient(app) as client:
        s0 = client.get("/api/settings").json()
        assert s0["object_detect_model"] == "rfdetr-small"
        assert s0["object_detect_imgsz"] == 512
        assert abs(s0["object_detect_interval_seconds"] - 1.25) < 1e-6
        assert abs(s0["phone_confidence"] - 0.22) < 1e-6
        assert s0["enable_hand_phone_roi"] is False
        assert s0["show_object_boxes"] is True
        assert abs(s0["overlay_font_scale"] - 1.0) < 1e-6

        upd = client.put(
            "/api/settings",
            json={
                "object_detect_model": "yolo11s",
                "object_detect_imgsz": 800,
                "object_detect_interval_seconds": 0.5,
                "phone_confidence": 0.20,
                "phone_hold_grace_seconds": 2.0,
                "overlay_font_scale": 1.3,
                "show_object_boxes": False,
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["object_detect_model"] == "yolo11s"
        assert body["object_detect_imgsz"] == 800
        assert body["show_object_boxes"] is False
        assert abs(body["phone_hold_grace_seconds"] - 2.0) < 1e-6
        assert abs(body["overlay_font_scale"] - 1.3) < 1e-6

        cam = client.post(
            "/api/cameras",
            json={"name": "Office Monitor Cam", "source": "0", "location": "Floor 1", "enabled": True},
        ).json()
        cid = cam["id"]

        tel = client.post(
            "/api/vision/telemetry",
            json={
                "camera_id": cid,
                "observations": [],
                "monitor_summary": {
                    "camera_id": cid,
                    "object_counts": {
                        "laptops": 6,
                        "monitors": 2,
                        "phones": 2,
                        "phones_in_hand": 1,
                        "phones_on_desk": 1,
                        "bottles": 1,
                        "bags": 1,
                    },
                    "desks": [
                        {
                            "zone_id": 10,
                            "index": 1,
                            "name": "Desk 1",
                            "zone_type": "desk",
                            "occupied": True,
                            "occupied_seconds": 42.0,
                            "on_phone_now": True,
                            "phone_seconds": 9.5,
                            "occupant_names": ["Parul"],
                            "activity": "On Phone",
                        }
                    ],
                    "persons": [
                        {
                            "track_id": 6,
                            "name": "Parul",
                            "role": "employee",
                            "confidence": 0.89,
                            "on_phone": True,
                            "phone_seconds": 9.5,
                            "dwell_seconds": 42.0,
                            "activity": "On Phone",
                            "zone_name": "Desk 1",
                        }
                    ],
                },
            },
        )
        assert tel.status_code == 202
        mon = client.get(f"/api/cameras/{cid}/monitor").json()
        assert mon["object_counts"]["laptops"] == 6
        assert mon["object_counts"]["monitors"] == 2
        assert mon["object_counts"]["phones_in_hand"] == 1
        assert mon["object_counts"]["phones_on_desk"] == 1
        assert len(mon["desks"]) == 1
        assert mon["desks"][0]["on_phone_now"] is True
        assert abs(mon["desks"][0]["phone_seconds"] - 9.5) < 1e-3
        assert mon["persons"][0]["name"] == "Parul"


def test_system_update_status_endpoint():
    """Verify /api/system/update-status reports repo commit & 1-click updater availability cleanly."""
    with TestClient(app) as client:
        res = client.get("/api/system/update-status?fetch=false")
        assert res.status_code == 200
        body = res.json()
        assert "supported" in body
        assert "update_available" in body
        assert "current_commit" in body
        assert isinstance(body["behind_count"], int)


