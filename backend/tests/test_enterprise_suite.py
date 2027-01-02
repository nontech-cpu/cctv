"""Tests for Enterprise Suite features #1, #2, #6, #8, #9, #12 (zero hardcoding, real SQLite)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
os.environ["DATABASE_URL"] = "sqlite:///./test_cctv_enterprise.db"

from app.analytics_service import (  # noqa: E402
    audit_and_suggest_zones,
    compute_ai_diagnostics,
    compute_analytics_overview,
    evaluate_unknown_visitor_alerts,
    get_employee_timeline,
    get_spatial_heatmap,
    merge_spatial_heatmap_delta,
    record_activity_feedback,
    record_activity_transitions,
    render_executive_report_html,
    reset_unknown_visitor_state,
)
from app.database import Base, SessionLocal, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import (  # noqa: E402
    ActivityInterval,
    AttendanceLog,
    AttendanceSession,
    Camera,
    Employee,
    PhoneUsageSession,
    SystemSettings,
    Zone,
    utcnow,
)


@pytest.fixture(autouse=True)
def reset_db():
    from sqlalchemy import text

    reset_unknown_visitor_state()
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS schema_migrations"))
    init_db()
    yield
    reset_unknown_visitor_state()
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS schema_migrations"))


def _seed_camera_and_employees(db):
    if db.query(SystemSettings).first() is None:
        db.add(SystemSettings(id=1))
        db.flush()
    cam = Camera(name="Office Cam 1", source="0", location="Floor 1", enabled=True)
    db.add(cam)
    db.flush()

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.60
    v2[1] = 0.80  # cosine similarity with v1 = 0.60 (>= 0.45 cross-match warning!)

    emp_a = Employee(
        name="Aarav",
        role="employee",
        department="Eng",
        shift_start_time="09:00",
        shift_end_time="19:00",
        grace_minutes=15,
        active=True,
        face_embeddings_json=json.dumps([v1.tolist()]),
    )
    emp_b = Employee(
        name="Meera",
        role="employee",
        department="Ops",
        shift_start_time="09:00",
        shift_end_time="19:00",
        grace_minutes=15,
        active=True,
        face_embeddings_json=json.dumps([v2.tolist(), v2.tolist()]),
    )
    db.add_all([emp_a, emp_b])
    db.commit()
    db.refresh(cam)
    db.refresh(emp_a)
    db.refresh(emp_b)
    return cam, emp_a, emp_b


def test_activity_transitions_only_write_on_change_and_close_stale():
    db = SessionLocal()
    try:
        cam, emp_a, _ = _seed_camera_and_employees(db)
        t0 = utcnow() - timedelta(minutes=10)
        local_t0 = datetime(2026, 12, 23, 11, 0)

        # Frame 1: Aarav Laptop Work
        record_activity_transitions(
            db,
            cam.id,
            [{"employee_id": emp_a.id, "track_id": 1, "name": "Aarav", "activity": "Laptop Work", "on_phone": False}],
            now=t0,
            local_now_override=local_t0,
        )
        # Frame 2: Same state (should NOT create second row)
        record_activity_transitions(
            db,
            cam.id,
            [{"employee_id": emp_a.id, "track_id": 1, "name": "Aarav", "activity": "Laptop Work", "on_phone": False}],
            now=t0 + timedelta(seconds=30),
            local_now_override=local_t0,
        )
        # Frame 3: Open-vocab VLM label ("Drinking Water") -> closes Laptop Work and opens Drinking Water
        record_activity_transitions(
            db,
            cam.id,
            [{"employee_id": emp_a.id, "track_id": 1, "name": "Aarav", "activity": "Drinking Water", "on_phone": False, "activity_reason": "vlm:cup"}],
            now=t0 + timedelta(seconds=90),
            local_now_override=local_t0,
        )
        # Frame 4: Empty frame after 30s -> closes Drinking Water
        record_activity_transitions(
            db,
            cam.id,
            [],
            now=t0 + timedelta(seconds=120),
            local_now_override=local_t0,
            stale_close_seconds=20.0,
        )

        rows = db.query(ActivityInterval).order_by(ActivityInterval.started_at.asc()).all()
        assert len(rows) == 2
        assert rows[0].activity == "Laptop Work"
        assert rows[0].is_active is False
        assert pytest.approx(rows[0].duration_seconds, abs=0.5) == 90.0
        assert rows[1].activity == "Drinking Water"
        assert rows[1].evidence == "vlm:cup"
        assert rows[1].is_active is False
    finally:
        db.close()


def test_heatmap_merge_and_zone_audit_overlaps_cold_and_hotspot():
    db = SessionLocal()
    try:
        cam, _, _ = _seed_camera_and_employees(db)
        # Two overlapping zones (IoU > 0.25) + one cold zone
        z1 = Zone(camera_id=cam.id, name="Desk A", zone_type="desk", points_json="[[0.1,0.1],[0.4,0.1],[0.4,0.4],[0.1,0.4]]")
        z2 = Zone(camera_id=cam.id, name="Desk B", zone_type="desk", points_json="[[0.15,0.15],[0.45,0.15],[0.45,0.45],[0.15,0.45]]")
        z3 = Zone(camera_id=cam.id, name="Cold Corner", zone_type="desk", points_json="[[0.75,0.75],[0.95,0.75],[0.95,0.95],[0.75,0.95]]")
        db.add_all([z1, z2, z3])
        db.commit()

        delta1 = [0.0] * (16 * 9)
        delta1[2 * 16 + 12] = 6.0  # Uncovered hotspot at top-right!
        delta1[2 * 16 + 13] = 5.0
        merge_spatial_heatmap_delta(db, cam.id, 16, 9, delta1, sample_count=11, date_str="2026-12-23")

        delta2 = [0.0] * (16 * 9)
        delta2[2 * 16 + 12] = 4.0
        merge_spatial_heatmap_delta(db, cam.id, 16, 9, delta2, sample_count=4, date_str="2026-12-23")

        hm = get_spatial_heatmap(db, cam.id, date_str="2026-12-23")
        assert hm["sample_count"] == 15
        assert hm["max_value"] == 10.0
        assert hm["cells"][2 * 16 + 12] == 1.0

        audit = audit_and_suggest_zones(db, cam.id, date_str="2026-12-23")
        assert len(audit["overlaps"]) == 1
        assert audit["overlaps"][0]["iou"] >= 0.25
        assert any(c["name"] == "Cold Corner" for c in audit["cold_zones"])
        assert len(audit["suggestions"]) >= 1
        assert audit["suggestions"][0]["zone_type"] == "desk"
    finally:
        db.close()


def test_unknown_visitor_alert_hours_dwell_and_cooldown():
    db = SessionLocal()
    try:
        cam, emp_a, _ = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.unknown_visitor_alert_enabled = True
        settings.unknown_visitor_dwell_seconds = 10.0
        settings.unknown_visitor_cooldown_seconds = 120.0
        settings.unknown_visitor_after_hours_only = True
        settings.office_hours_start = "09:00"
        settings.office_hours_end = "19:00"
        db.commit()

        t0 = utcnow()
        # During office hours -> NO alert
        daytime = datetime(2026, 12, 23, 14, 0)
        assert (
            evaluate_unknown_visitor_alerts(
                db,
                cam.id,
                cam.name,
                [{"employee_id": None, "track_id": 77, "name": "Person 77"}],
                settings,
                now=t0,
                local_now_override=daytime,
            )
            == []
        )

        # After hours, enrolled employee -> NO alert
        after_hrs = datetime(2026, 12, 23, 21, 30)
        assert (
            evaluate_unknown_visitor_alerts(
                db,
                cam.id,
                cam.name,
                [{"employee_id": emp_a.id, "track_id": 1, "name": "Aarav"}],
                settings,
                now=t0,
                local_now_override=after_hrs,
            )
            == []
        )

        # After hours, unknown starts dwelling -> not yet at 0s, fires at 12s, suppressed by cooldown at 30s
        assert (
            evaluate_unknown_visitor_alerts(
                db,
                cam.id,
                cam.name,
                [{"employee_id": None, "track_id": 88, "name": "Person 88"}],
                settings,
                now=t0,
                local_now_override=after_hrs,
            )
            == []
        )
        fired = evaluate_unknown_visitor_alerts(
            db,
            cam.id,
            cam.name,
            [{"employee_id": None, "track_id": 88, "name": "Person 88"}],
            settings,
            now=t0 + timedelta(seconds=12),
            local_now_override=after_hrs,
        )
        assert len(fired) == 1
        assert fired[0].event_type == "UNKNOWN_VISITOR_ALERT"
        assert fired[0].severity == "critical"

        # Cooldown blocks repeat alert
        assert (
            evaluate_unknown_visitor_alerts(
                db,
                cam.id,
                cam.name,
                [{"employee_id": None, "track_id": 88, "name": "Person 88"}],
                settings,
                now=t0 + timedelta(seconds=30),
                local_now_override=after_hrs,
            )
            == []
        )
    finally:
        db.close()


def test_analytics_overview_timeline_report_and_diagnostics():
    db = SessionLocal()
    try:
        cam, emp_a, emp_b = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.focus_phone_penalty_weight = 1.5
        settings.focus_late_penalty_per_min = 0.5
        db.commit()

        today = datetime.now().strftime("%Y-%m-%d")
        t_in = utcnow() - timedelta(hours=2)
        t_out = utcnow() - timedelta(hours=1)
        att_log = AttendanceLog(
            employee_id=emp_a.id,
            camera_id=cam.id,
            date_str=today,
            first_seen_at=t_in,
            last_seen_at=t_out,
            active_session_start=t_in,
            exit_at=t_out,
            status="LATE",
            late_minutes=10,
            is_currently_present=False,
            accumulated_seconds=3600.0,
        )
        db.add(att_log)
        db.flush()
        db.add(
            AttendanceSession(
                attendance_log_id=att_log.id,
                employee_id=emp_a.id,
                camera_id=cam.id,
                date_str=today,
                in_at=t_in,
                out_at=t_out,
                duration_seconds=3600.0,
                status="CLOSED",
            )
        )
        db.add(
            PhoneUsageSession(
                employee_id=emp_a.id,
                person_key=f"emp:{emp_a.id}",
                person_name="Aarav",
                date_str=today,
                camera_id=cam.id,
                started_at=t_in + timedelta(minutes=10),
                last_phone_at=t_in + timedelta(minutes=16),
                ended_at=t_in + timedelta(minutes=16),
                duration_seconds=360.0,
                is_active=False,
            )
        )
        db.add(
            ActivityInterval(
                employee_id=emp_a.id,
                person_key=f"emp:{emp_a.id}",
                person_name="Aarav",
                date_str=today,
                camera_id=cam.id,
                activity="Whiteboard Demo",
                evidence="vlm:board",
                started_at=t_in,
                last_seen_at=t_in + timedelta(minutes=30),
                ended_at=t_in + timedelta(minutes=30),
                duration_seconds=1800.0,
                is_active=False,
            )
        )
        db.commit()

        ov = compute_analytics_overview(db, settings, start_date=today, end_date=today)
        assert ov["summary"]["total_employees_seen"] == 1
        assert ov["summary"]["total_phone_minutes"] == 6.0
        assert any(r["activity"] == "Whiteboard Demo" for r in ov["activity_breakdown"])
        lb = ov["leaderboard"][0]
        # 6 / 60 = 10% phone ratio -> 10 * 1.5 = 15 penalty; 10 late min * 0.5 = 5 penalty -> score = 80.0
        assert lb["focus_score"] == 80.0

        tl = get_employee_timeline(db, date_str=today)
        assert len(tl["lanes"]) == 1
        assert tl["lanes"][0]["segments"][0]["activity"] == "Whiteboard Demo"

        report_html = render_executive_report_html(db, settings, start_date=today, end_date=today)
        assert "Whiteboard Demo" in report_html
        assert "Aarav" in report_html

        record_activity_feedback(
            db,
            camera_id=cam.id,
            employee_id=emp_a.id,
            person_name="Aarav",
            predicted_activity="On Phone",
            corrected_activity="Laptop Work",
            evidence="phone box 0.36",
        )
        diag = compute_ai_diagnostics(db, hardware_telemetry={"fps": 4.2, "camera_health": []})
        assert diag["feedback_total"] == 1
        assert diag["top_confusions"][0]["pair"] == "On Phone → Laptop Work"
        aarav_audit = next(a for a in diag["enrollment_audit"] if a["employee_id"] == emp_a.id)
        assert aarav_audit["photo_count"] == 1
        assert aarav_audit["nearest_other_name"] == "Meera"
        assert aarav_audit["nearest_other_sim"] >= 0.45
        assert any("similarity" in msg.lower() for msg in aarav_audit["issues"])
    finally:
        db.close()


def test_all_seven_enterprise_api_endpoints():
    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()
        cam_id = cams[0]["id"]

        r_hm = client.get(f"/api/cameras/{cam_id}/heatmap")
        assert r_hm.status_code == 200
        assert r_hm.json()["grid_w"] == 16 and r_hm.json()["grid_h"] == 9

        r_za = client.get(f"/api/cameras/{cam_id}/zone-audit")
        assert r_za.status_code == 200
        assert "overlaps" in r_za.json() and "suggestions" in r_za.json()

        r_ov = client.get("/api/analytics/overview")
        assert r_ov.status_code == 200
        assert "activity_breakdown" in r_ov.json() and "leaderboard" in r_ov.json()

        r_tl = client.get("/api/analytics/timeline")
        assert r_tl.status_code == 200
        assert "lanes" in r_tl.json()

        r_rp = client.get("/api/analytics/report")
        assert r_rp.status_code == 200
        assert "text/html" in r_rp.headers.get("content-type", "")
        assert "VisionOps CCTV AI" in r_rp.text

        r_fb = client.post(
            "/api/feedback/activity",
            json={
                "camera_id": cam_id,
                "person_name": "Test User",
                "predicted_activity": "On Phone",
                "corrected_activity": "Laptop Work",
            },
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["status"] == "saved"

        r_diag = client.get("/api/diagnostics/accuracy")
        assert r_diag.status_code == 200
        assert r_diag.json()["feedback_total"] == 1

        # Settings update for the 8 new configurable fields persists cleanly
        r_set = client.put(
            "/api/settings",
            json={
                "unknown_visitor_alert_enabled": True,
                "unknown_visitor_dwell_seconds": 15.0,
                "unknown_visitor_cooldown_seconds": 90.0,
                "unknown_visitor_after_hours_only": True,
                "office_hours_start": "09:30",
                "office_hours_end": "18:30",
                "focus_phone_penalty_weight": 2.0,
                "focus_late_penalty_per_min": 0.75,
            },
        )
        assert r_set.status_code == 200
        s = r_set.json()
        assert s["unknown_visitor_alert_enabled"] is True
        assert s["office_hours_start"] == "09:30"
        assert s["focus_phone_penalty_weight"] == 2.0


def test_assign_track_endpoint_validation_and_queue():
    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()
        cam_id = cams[0]["id"]

        # Create active employee
        r_emp = client.post(
            "/api/employees",
            json={
                "name": "Sunil",
                "role": "employee",
                "department": "Ops",
                "shift_start_time": "10:00",
                "shift_end_time": "19:00",
                "grace_minutes": 15,
                "notify_owner_on_arrival": True,
            },
        )
        assert r_emp.status_code == 201
        emp_id = r_emp.json()["id"]

        # 404 on invalid camera or employee
        assert (
            client.post(
                "/api/cameras/9999/assign-track",
                json={"track_id": 4, "employee_id": emp_id},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/cameras/{cam_id}/assign-track",
                json={"track_id": 4, "employee_id": 9999},
            ).status_code
            == 404
        )

        # Valid 1-click assignment queues WS command cleanly
        r_ok = client.post(
            f"/api/cameras/{cam_id}/assign-track",
            json={"track_id": 4, "employee_id": emp_id},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "queued"
        assert body["track_id"] == 4
        assert body["employee_name"] == "Sunil"


def test_inner_door_blocks_shift_summary_and_9pm_master_report_lists_present_and_absent(monkeypatch):
    from app.shift_summary_scheduler import (
        build_daily_master_report,
        dispatch_due_daily_master_report,
        evaluate_shift_summaries,
    )
    import app.shift_summary_scheduler as ss_mod

    db = SessionLocal()
    try:
        cam, emp_a, emp_b = _seed_camera_and_employees(db)
        # Configure Main Door gate on camera
        db.add(
            Zone(
                camera_id=cam.id,
                name="Main Door",
                zone_type="entry_exit",
                points_json="[[0.4,0.05],[0.55,0.05],[0.55,0.4],[0.4,0.4]]",
            )
        )
        settings = db.query(SystemSettings).first()
        settings.telegram_enabled = True
        settings.telegram_bot_token = "tok"
        settings.telegram_chat_id = "123"
        settings.daily_report_enabled = True
        settings.daily_report_time = "21:00"
        settings.daily_report_sent_date = ""
        local_tz = datetime.now().astimezone().tzinfo
        lt_in = datetime(2026, 12, 23, 10, 0, tzinfo=local_tz)
        lt_last = datetime(2026, 12, 23, 18, 30, tzinfo=local_tz)
        lt_2105 = datetime(2026, 12, 23, 21, 5, tzinfo=local_tz)
        t_in = lt_in.astimezone(timezone.utc).replace(tzinfo=None)
        t_last = lt_last.astimezone(timezone.utc).replace(tzinfo=None)
        t_2105 = lt_2105.astimezone(timezone.utc).replace(tzinfo=None)

        # Aarav went into INNER_DOOR at 18:30 (2.5h unseen); Meera never came (ABSENT!)
        db.add(
            AttendanceLog(
                employee_id=emp_a.id,
                camera_id=cam.id,
                date_str="2026-12-23",
                first_seen_at=t_in,
                last_seen_at=t_last,
                active_session_start=t_in,
                exit_at=None,
                accumulated_seconds=0.0,
                is_currently_present=True,
                last_departure_route="INNER_DOOR",
                status="ON_TIME",
            )
        )
        db.commit()

        items, ready = evaluate_shift_summaries(db, settings, now_utc=t_2105, local_now_override=lt_2105)
        assert ready == []
        assert items[0]["status"] == "in_inner_room"

        report_text, report_data = build_daily_master_report(db, now_utc=t_2105, local_now_override=lt_2105)
        assert "Aarav" in report_text and "Inner Room" in report_text
        assert "Meera" in report_text and "Absent (1)" in report_text
        assert report_data["present_count"] == 1 and report_data["absent_count"] == 1

        sent_msgs = []
        monkeypatch.setattr(ss_mod, "send_telegram_message_sync", lambda tok, cid, txt: (sent_msgs.append(txt) or (True, "ok")))
        assert dispatch_due_daily_master_report(db, now_utc=t_2105, local_now_override=lt_2105) is True
        assert len(sent_msgs) == 1
        # Must not send twice on same day
        assert dispatch_due_daily_master_report(db, now_utc=t_2105 + timedelta(minutes=5), local_now_override=lt_2105 + timedelta(minutes=5)) is False
    finally:
        db.close()


def test_unknown_visitor_sends_photo_only_while_attendance_stays_text_only(monkeypatch):
    import app.telegram_notifier as tn

    calls = []
    monkeypatch.setattr(tn, "send_telegram_message_sync", lambda tok, cid, txt: (calls.append(("msg", txt)) or (True, "ok")))
    monkeypatch.setattr(tn, "send_telegram_photo_sync", lambda tok, cid, jpg, cap: (calls.append(("photo", cap, len(jpg))) or (True, "ok")))

    class _DummySettings:
        telegram_enabled = True
        telegram_bot_token = "tok"
        telegram_chat_id = "123"
        telegram_attendance_only = True
        telegram_phone_alerts = True
        unknown_face_telegram_enabled = True

    class _InlineThread:
        def __init__(self, target, **kwargs):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(tn.threading, "Thread", _InlineThread)

    tn.dispatch_telegram_alerts_async(
        [
            {"event_type": "EMPLOYEE_ARRIVED", "camera_id": 1, "message": "Aarav arrived at 10:00."},
            {"event_type": "UNKNOWN_VISITOR_ALERT", "camera_id": 1, "message": "Unknown person detected at 14:22:10."},
        ],
        _DummySettings(),
        snapshot_lookup=lambda cid: b"\xff\xd8\xff\xe0FAKEJPEG",
        attach_photo=False,
        attach_photo_types={"UNKNOWN_VISITOR_ALERT"},
    )
    assert len(calls) == 2
    assert calls[0][0] == "msg" and "Aarav" in calls[0][1]
    assert calls[1][0] == "msg" and "Unknown person" in calls[1][1]


def test_unknown_person_telegram_sent_only_once_per_cluster_all_day():
    db = SessionLocal()
    try:
        cam, _, _ = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.unknown_visitor_alert_enabled = False
        settings.unknown_face_telegram_enabled = True
        settings.unknown_visitor_dwell_seconds = 15.0
        settings.unknown_visitor_cooldown_seconds = 60.0
        db.commit()

        t0 = utcnow()
        lt0 = datetime(2026, 12, 25, 13, 58)
        # First sight at t=0 -> not yet (dwell 0 < 15s)
        assert (
            evaluate_unknown_visitor_alerts(
                db, cam.id, cam.name,
                [{"employee_id": None, "track_id": 256, "name": "Person 256", "unknown_cluster_id": "unk_1"}],
                settings, now=t0, local_now_override=lt0,
            )
            == []
        )
        # At +16s -> fires ONCE
        a1 = evaluate_unknown_visitor_alerts(
            db, cam.id, cam.name,
            [{"employee_id": None, "track_id": 256, "name": "Person 256", "unknown_cluster_id": "unk_1"}],
            settings, now=t0 + timedelta(seconds=16), local_now_override=lt0 + timedelta(seconds=16),
        )
        assert len(a1) == 1

        # Later at +40m, track ID changed 256 -> 299 for same unk_1 -> MUST NOT send again!
        assert (
            evaluate_unknown_visitor_alerts(
                db, cam.id, cam.name,
                [{"employee_id": None, "track_id": 299, "name": "Person 299", "unknown_cluster_id": "unk_1"}],
                settings, now=t0 + timedelta(minutes=40), local_now_override=lt0 + timedelta(minutes=40),
            )
            == []
        )
        assert (
            evaluate_unknown_visitor_alerts(
                db, cam.id, cam.name,
                [{"employee_id": None, "track_id": 299, "name": "Person 299", "unknown_cluster_id": "unk_1"}],
                settings, now=t0 + timedelta(minutes=41), local_now_override=lt0 + timedelta(minutes=41),
            )
            == []
        )
    finally:
        db.close()


def test_multi_chat_id_and_today_backfill_digest(monkeypatch):
    import app.telegram_notifier as tn
    from app.models import AlertEvent

    assert tn.parse_telegram_chat_ids("111111, 1234828592; 111111") == ["111111", "1234828592"]

    sent_batches = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok": true}'

    def _fake_urlopen(req, timeout=6.0):
        sent_batches.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr(tn.urllib.request, "urlopen", _fake_urlopen)
    ok, _ = tn.send_telegram_message_sync("bot_tok", "111111,1234828592", "Hello both")
    assert ok is True
    assert [b["chat_id"] for b in sent_batches] == ["111111", "1234828592"]

    db = SessionLocal()
    try:
        cam, _, _ = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.telegram_enabled = True
        settings.telegram_bot_token = "bot_tok"
        settings.telegram_chat_id = "111111,1234828592"
        db.add(
            AlertEvent(
                zone_id=None,
                zone_name="Employee Arrival",
                camera_id=cam.id,
                event_type="EMPLOYEE_ARRIVED",
                severity="info",
                message="Parul has reached office at 11:50 (ON TIME).",
                status="ACTIVE",
                created_at=utcnow(),
            )
        )
        db.commit()

        sent_batches.clear()
        ok_bf, _, cnt = tn.backfill_today_alerts_to_chat_sync(db, settings, "1234828592")
        assert ok_bf is True and cnt == 1
        assert len(sent_batches) == 1
        assert sent_batches[0]["chat_id"] == "1234828592"
        assert "Parul has reached office at 11:50" in sent_batches[0]["text"]
    finally:
        db.close()


def test_unknown_visitor_alert_ignores_unverified_non_human_objects():
    """Unverified non-human ghosts (human_verified=False) MUST NEVER fire UNKNOWN_VISITOR_ALERT or Telegram snapshots."""
    from app.schemas import PersonMonitorStatus

    db = SessionLocal()
    try:
        cam, _, _ = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.unknown_visitor_alert_enabled = False
        settings.unknown_face_telegram_enabled = True
        settings.unknown_visitor_dwell_seconds = 15.0
        settings.unknown_visitor_cooldown_seconds = 60.0
        db.commit()

        t0 = utcnow()
        lt0 = datetime(2026, 12, 26, 7, 42)
        # 1. Ghost chair / Christmas tree / backpack (human_verified=False) -> 0 alerts even after 60s dwell!
        ghost = [
            PersonMonitorStatus(
                track_id=4072,
                name="Person 4072",
                activity="Standing",
                dwell_seconds=90.0,
                unknown_cluster_id="unk_ghost_1",
                human_verified=False,
            )
        ]
        assert (
            evaluate_unknown_visitor_alerts(
                db, cam.id, cam.name, ghost, settings, now=t0, local_now_override=lt0
            )
            == []
        )
        alerts_ghost = evaluate_unknown_visitor_alerts(
            db, cam.id, cam.name, ghost, settings, now=t0 + timedelta(seconds=60), local_now_override=lt0 + timedelta(seconds=60)
        )
        assert alerts_ghost == [], f"Non-human ghost fired UNKNOWN alert: {alerts_ghost}"

        # 2. Genuine human stranger (human_verified=True) -> fires cleanly once after dwell!
        real_stranger = [
            PersonMonitorStatus(
                track_id=256,
                name="Person 256",
                activity="Standing",
                dwell_seconds=25.0,
                unknown_cluster_id="unk_real_1",
                human_verified=True,
            )
        ]
        evaluate_unknown_visitor_alerts(
            db, cam.id, cam.name, real_stranger, settings, now=t0 + timedelta(seconds=70), local_now_override=lt0 + timedelta(seconds=70)
        )
        alerts_real = evaluate_unknown_visitor_alerts(
            db, cam.id, cam.name, real_stranger, settings, now=t0 + timedelta(seconds=90), local_now_override=lt0 + timedelta(seconds=90)
        )
        assert len(alerts_real) == 1
        assert alerts_real[0].event_type == "UNKNOWN_VISITOR_ALERT"
    finally:
        db.close()


def test_gemini_env_sync_activates_31_flash_lite_and_respects_off(tmp_path):
    """Office PC .env GEMINI_API_KEY must auto-activate gemini-3.1-flash-lite and upgrade legacy 2.5 rows."""
    import importlib.util
    from pathlib import Path
    from sqlalchemy import text
    from app.database import _sync_gemini_env_to_settings, engine

    db = SessionLocal()
    try:
        _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        assert settings is not None
        settings.vlm_backend = "clip_fast"
        settings.vlm_model_id = "CLIP-ViT-B/32-OV"
        settings.vlm_api_key = ""
        settings.vlm_interval_seconds = 1.5
        settings.vlm_ttl_seconds = 12.0
        db.commit()

        with engine.begin() as conn:
            changed = _sync_gemini_env_to_settings(conn, "TEST_DUMMY_GEMINI_KEY_123")
        assert changed is True

        db.expire_all()
        s2 = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        assert s2.enable_vlm_activity is True
        assert s2.vlm_backend == "gemini_api"
        assert s2.vlm_model_id == "gemini-3.1-flash-lite"
        assert s2.vlm_api_key == "TEST_DUMMY_GEMINI_KEY_123"
        assert s2.vlm_interval_seconds == 3.5
        assert s2.vlm_ttl_seconds == 18.0

        # Legacy deprecated gemini-2.5-flash row must auto-upgrade even without a new env key
        s2.vlm_model_id = "gemini-2.5-flash"
        db.commit()
        with engine.begin() as conn:
            _sync_gemini_env_to_settings(conn, "")
        db.expire_all()
        s3 = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        assert s3.vlm_model_id == "gemini-3.1-flash-lite"

        # Explicit vlm_backend='off' must stay off while backfilling empty key
        s3.vlm_backend = "off"
        s3.enable_vlm_activity = False
        s3.vlm_api_key = ""
        db.commit()
        with engine.begin() as conn:
            _sync_gemini_env_to_settings(conn, "TEST_DUMMY_GEMINI_KEY_456")
        db.expire_all()
        s4 = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        assert s4.vlm_backend == "off"
        assert s4.enable_vlm_activity is False
        assert s4.vlm_api_key == "TEST_DUMMY_GEMINI_KEY_456"
    finally:
        db.close()

    # Verify configure_gemini_env.py preserves other .env keys cleanly
    helper_path = Path(__file__).resolve().parents[2] / "vision-engine" / "scripts" / "configure_gemini_env.py"
    spec = importlib.util.spec_from_file_location("configure_gemini_env", helper_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    env_file = tmp_path / ".env"
    env_file.write_text("DATABASE_URL=sqlite:///./cctv_monitor.db\nFORCE_DEVICE=auto\n", encoding="utf-8")
    assert mod.read_env_key(env_file) == ""
    mod.write_env_key(env_file, "GEMINI_API_KEY", "  \"TEST_DUMMY_KEY_789\"  ")
    assert mod.read_env_key(env_file) == "TEST_DUMMY_KEY_789"
    content = env_file.read_text(encoding="utf-8")
    assert "DATABASE_URL=sqlite:///./cctv_monitor.db" in content
    assert "GEMINI_API_KEY=TEST_DUMMY_KEY_789" in content


def test_hardware_apply_preset_never_overwrites_gemini_vlm():
    """auto_hardware_tune preset sync must NEVER reset gemini_api back to clip_fast!"""
    with TestClient(app) as client:
        r_set = client.put(
            "/api/settings",
            json={
                "enable_vlm_activity": True,
                "vlm_backend": "gemini_api",
                "vlm_model_id": "gemini-3.1-flash-lite",
                "vlm_api_key": "DUMMY_TEST_GEMINI_KEY",
                "vlm_interval_seconds": 3.0,
                "auto_hardware_tune": True,
            },
        )
        assert r_set.status_code == 200
        assert r_set.json()["vlm_backend"] == "gemini_api"

        # Simulate vision-engine startup auto_hardware_tune posting clip_fast preset
        r_pre = client.post(
            "/api/hardware/apply-preset",
            json={
                "hardware_tier": "intel_igpu",
                "target_fps": 7.0,
                "inference_imgsz": 640,
                "object_detect_model": "rfdetr-small",
                "object_detect_imgsz": 512,
                "pose_model_name": "yolo11s-pose",
                "vlm_backend": "clip_fast",
                "enable_vlm_activity": True,
                "vlm_interval_seconds": 1.5,
                "force": False,
            },
        )
        assert r_pre.status_code == 200
        body = r_pre.json()
        assert body["detected_hardware_tier"] == "intel_igpu"
        assert body["target_fps"] == 7.0
        assert body["vlm_backend"] == "gemini_api"
        assert body["vlm_model_id"] == "gemini-3.1-flash-lite"
        assert body["vlm_interval_seconds"] == 3.0


def test_daily_master_report_2100_caps_stale_presence_to_last_seen_and_retries_telegram(monkeypatch):
    """At 21:00, an employee unseen since 18:30 (not live visible) must report OUT 18:30 with true 8h 30m hours and retry Telegram."""
    import app.shift_summary_scheduler as ss_mod
    from app.shift_summary_scheduler import (
        build_daily_master_report,
        dispatch_due_daily_master_report,
    )

    db = SessionLocal()
    try:
        cam, emp, _ = _seed_camera_and_employees(db)
        settings = db.query(SystemSettings).first()
        settings.telegram_enabled = True
        settings.telegram_bot_token = "tok_9pm"
        settings.telegram_chat_id = "12345"
        settings.daily_report_enabled = True
        settings.daily_report_time = "21:00"
        settings.daily_report_sent_date = ""
        db.commit()

        local_tz = datetime.now().astimezone().tzinfo
        lt_in = datetime(2026, 12, 29, 10, 0, tzinfo=local_tz)
        lt_last = datetime(2026, 12, 29, 18, 30, tzinfo=local_tz)
        lt_2105 = datetime(2026, 12, 29, 21, 5, tzinfo=local_tz)
        t_in = lt_in.astimezone(timezone.utc).replace(tzinfo=None)
        t_last = lt_last.astimezone(timezone.utc).replace(tzinfo=None)
        t_2105 = lt_2105.astimezone(timezone.utc).replace(tzinfo=None)

        # Un-exited stale session (e.g. missed door tag), office empty since 18:30
        db.add(
            AttendanceLog(
                employee_id=emp.id,
                camera_id=cam.id,
                date_str="2026-12-29",
                first_seen_at=t_in,
                last_seen_at=t_last,
                active_session_start=t_in,
                exit_at=None,
                accumulated_seconds=0.0,
                is_currently_present=True,
                last_departure_route="",
                status="ON_TIME",
            )
        )
        db.commit()

        report_text, report_data = build_daily_master_report(
            db, now_utc=t_2105, local_now_override=lt_2105, camera_monitors={}
        )
        assert "OUT 18:30" in report_text, f"Stale presence showed fake Still In: {report_text}"
        assert "Still In" not in report_text
        assert abs(report_data["present"][0]["total_minutes"] - 510.0) < 0.5, (
            f"Worked hours inflated past 18:30: {report_data['present'][0]}"
        )

        # Simulate transient Telegram failure on attempt 1, success on attempt 2
        attempts = {"n": 0}
        monkeypatch.setattr(ss_mod.time, "sleep", lambda _s: None)

        def _flaky_send(tok, cid, txt):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return False, "temporary timeout"
            return True, "ok"

        monkeypatch.setattr(ss_mod, "send_telegram_message_sync", _flaky_send)
        assert dispatch_due_daily_master_report(db, now_utc=t_2105, local_now_override=lt_2105, camera_monitors={}) is True
        assert attempts["n"] == 2
    finally:
        db.close()


def test_9pm_master_report_overtime_extra_work_and_inner_door_empty_office_escape():
    """Verify 9 PM report prints 'Worked 11:00 – 20:30', 'Worked extra: +2h 30m', 'On Time on arrival', and empty-office INNER_DOOR escape valve."""
    from app.shift_summary_scheduler import (
        build_daily_master_report,
        dispatch_due_main_door_away_alerts,
    )

    db = SessionLocal()
    try:
        cam, emp_anil, emp_dev = _seed_camera_and_employees(db)
        emp_anil.name = "Anil"
        emp_anil.shift_start_time = "11:00"
        emp_anil.shift_end_time = "18:00"
        emp_dev.name = "Dev"
        emp_dev.shift_start_time = "11:00"
        emp_dev.shift_end_time = "19:00"
        settings = db.query(SystemSettings).first()
        settings.main_door_away_alert_minutes = 1.0
        db.commit()

        local_tz = datetime.now().astimezone().tzinfo
        lt_1100 = datetime(2026, 12, 29, 11, 0, tzinfo=local_tz)
        lt_1830 = datetime(2026, 12, 29, 18, 30, tzinfo=local_tz)
        lt_1930 = datetime(2026, 12, 29, 19, 30, tzinfo=local_tz)
        lt_2030 = datetime(2026, 12, 29, 20, 30, tzinfo=local_tz)
        lt_2100 = datetime(2026, 12, 29, 21, 0, tzinfo=local_tz)

        def _u(lt):
            return lt.astimezone(timezone.utc).replace(tzinfo=None)

        # Anil: arrived 11:00 (On Time), shift ends 18:00, stayed till 20:30 -> +2h 30m extra!
        db.add(
            AttendanceLog(
                employee_id=emp_anil.id,
                camera_id=cam.id,
                date_str="2026-12-29",
                first_seen_at=_u(lt_1100),
                last_seen_at=_u(lt_2030),
                active_session_start=_u(lt_1100),
                exit_at=_u(lt_2030),
                accumulated_seconds=9.5 * 3600.0,
                is_currently_present=False,
                last_departure_route="MAIN_EXIT",
                status="ON_TIME",
            )
        )
        # Dev: entered INNER_DOOR at 18:30 and slipped out unseen before office emptied
        db.add(
            AttendanceLog(
                employee_id=emp_dev.id,
                camera_id=cam.id,
                date_str="2026-12-29",
                first_seen_at=_u(lt_1100),
                last_seen_at=_u(lt_1830),
                active_session_start=_u(lt_1100),
                exit_at=None,
                accumulated_seconds=0.0,
                is_currently_present=True,
                last_departure_route="INNER_DOOR",
                status="ON_TIME",
            )
        )
        db.commit()

        # Sacred Rule: INNER_DOOR (Dev) NEVER fires a false mid-evening "has left the office" alert —
        # the 9:00 PM Daily Master Report handles Dev's true OUT 18:30 cleanly without false exit spam!
        dep_alerts = dispatch_due_main_door_away_alerts(
            db, now_utc=_u(lt_1930), local_now_override=lt_1930, send_telegram=False, camera_monitors={}
        )
        dev_msgs = [a.message for a in dep_alerts if "Dev" in a.message]
        assert dev_msgs == [], f"INNER_DOOR employee must NOT fire false exit alert: {dev_msgs}"

        # At 21:00: Master report shows Anil's exact 11:00 - 20:30, Worked extra +2h 30m, On Time on arrival, AND Dev capped at 18:30!
        text, data = build_daily_master_report(db, now_utc=_u(lt_2100), local_now_override=lt_2100, camera_monitors={})
        assert "Worked 11:00 – 20:30" in text, text
        assert "Worked extra: +2h 30m" in text, text
        assert "On Time on arrival" in text, text
        assert "Worked 11:00 – 18:30 (7h 30m)" in text and "Inner Room (last 18:30)" in text, text
        anil_item = next(p for p in data["present"] if p["name"] == "Anil")
        assert anil_item["overtime_minutes"] == 150
    finally:
        db.close()
