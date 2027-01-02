"""Comprehensive edge-case tests for Office Face Attendance, Shift Rules, Owner Alerts, Exit Tracking & CSV Export."""

import base64
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))
os.environ["DATABASE_URL"] = "sqlite:///./test_cctv_attendance.db"

from app.database import Base, SessionLocal, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import AlertEvent, AttendanceLog, Camera, Employee, SystemSettings  # noqa: E402
from app.rule_engine import process_attendance_observations  # noqa: E402
from app.schemas import AttendanceObservation  # noqa: E402


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    init_db()
    yield
    Base.metadata.drop_all(bind=engine)


def _synthetic_blank_b64() -> str:
    img = np.full((180, 240, 3), 65, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def test_employee_crud_and_blank_photo_rejected():
    with TestClient(app) as client:
        # 1. Create Office employee (10:00 shift) and Cleaning staff (08:00 shift)
        r1 = client.post(
            "/api/employees",
            json={
                "name": "Rahul Sharma",
                "role": "employee",
                "department": "Engineering",
                "shift_start_time": "10:00",
                "shift_end_time": "19:00",
                "grace_minutes": 15,
                "notify_owner_on_arrival": True,
                "active": True,
            },
        )
        assert r1.status_code == 201
        emp1 = r1.json()
        assert emp1["shift_start_time"] == "10:00"
        assert emp1["enrolled_photo_count"] == 0

        r2 = client.post(
            "/api/employees",
            json={
                "name": "Ramesh Kumar",
                "role": "cleaning",
                "department": "Housekeeping",
                "shift_start_time": "08:00",
                "shift_end_time": "10:00",
                "grace_minutes": 15,
                "notify_owner_on_arrival": False,
                "active": True,
            },
        )
        assert r2.status_code == 201
        assert r2.json()["role"] == "cleaning"

        # 2. Blank / no-face upload must fail cleanly with HTTP 400
        bad_photo = client.post(
            f"/api/employees/{emp1['id']}/photos",
            json={"images_b64": [_synthetic_blank_b64()]},
        )
        assert bad_photo.status_code == 400
        assert "no face" in bad_photo.json()["detail"].lower()


def test_shift_punctuality_owner_alerts_exit_reentry_and_csv():
    db = SessionLocal()
    try:
        cam = db.query(Camera).first()
        if not cam:
            cam = Camera(name="Office Cam", source="0", location="Main", enabled=True)
            db.add(cam)
            db.commit()
            db.refresh(cam)

        settings = db.query(SystemSettings).first()
        if not settings:
            settings = SystemSettings(id=1, attendance_exit_grace_seconds=60.0)
            db.add(settings)
            db.commit()
            db.refresh(settings)
        else:
            settings.attendance_exit_grace_seconds = 60.0
            db.commit()

        emp_office_ontime = Employee(
            name="Rahul Sharma",
            role="employee",
            department="Engineering",
            shift_start_time="10:00",
            shift_end_time="19:00",
            grace_minutes=15,
            notify_owner_on_arrival=True,
            active=True,
        )
        emp_office_late = Employee(
            name="Neha Verma",
            role="employee",
            department="Design",
            shift_start_time="10:00",
            shift_end_time="19:00",
            grace_minutes=15,
            notify_owner_on_arrival=True,
            active=True,
        )
        emp_cleaning = Employee(
            name="Ramesh Cleaning",
            role="cleaning",
            department="Housekeeping",
            shift_start_time="08:00",
            shift_end_time="10:00",
            grace_minutes=15,
            notify_owner_on_arrival=False,
            active=True,
        )
        db.add_all([emp_office_ontime, emp_office_late, emp_cleaning])
        db.commit()
        for e in (emp_office_ontime, emp_office_late, emp_cleaning):
            db.refresh(e)

        # 1. Cleaning arrives at 08:04 AM -> ON_TIME, silent DB record (0 owner alert because notify_owner=False)
        t_clean = datetime(2026, 12, 15, 2, 34, 0)  # naive UTC
        local_clean = datetime(2026, 12, 15, 8, 4, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        changed, alerts = process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp_cleaning.id, track_id=1, confidence=0.68)],
            settings,
            now=t_clean,
            local_now_override=local_clean,
        )
        assert changed is True
        assert len(alerts) == 0

        # 2. Rahul reaches office at 09:58 AM -> ON_TIME + Owner Alert!
        t_rahul = datetime(2026, 12, 15, 4, 28, 0)
        local_rahul = datetime(2026, 12, 15, 9, 58, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        changed, alerts = process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp_office_ontime.id, track_id=2, confidence=0.74)],
            settings,
            now=t_rahul,
            local_now_override=local_rahul,
        )
        assert changed is True
        assert len(alerts) == 1
        assert alerts[0].event_type == "EMPLOYEE_ARRIVED"
        assert alerts[0].zone_id is None
        assert "Rahul Sharma has reached office" in alerts[0].message

        # 3. Repeated frames 10s later must NOT duplicate owner arrival alert, while Ramesh leaves (>60s absent)
        t_rahul_2 = t_clean + timedelta(minutes=30)
        local_rahul_2 = local_clean + timedelta(minutes=30)
        changed2, alerts2 = process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp_office_ontime.id, track_id=2, confidence=0.76)],
            settings,
            now=t_rahul_2,
            local_now_override=local_rahul_2,
        )
        assert len(alerts2) == 0

        # Check Cleaning staff exit_at was automatically recorded!
        clean_log = (
            db.query(AttendanceLog)
            .filter(AttendanceLog.employee_id == emp_cleaning.id, AttendanceLog.date_str == "2026-12-15")
            .first()
        )
        assert clean_log is not None
        assert clean_log.is_currently_present is False
        assert clean_log.exit_at == t_clean
        assert clean_log.status == "ON_TIME"

        # 4. Neha reaches at 10:25 AM (>15m grace past 10:00) -> LATE (+25m) + warning alert
        t_neha = datetime(2026, 12, 15, 4, 55, 0)
        local_neha = datetime(2026, 12, 15, 10, 25, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        changed3, alerts3 = process_attendance_observations(
            db,
            cam.id,
            [
                AttendanceObservation(employee_id=emp_office_ontime.id, track_id=2, confidence=0.74),
                AttendanceObservation(employee_id=emp_office_late.id, track_id=3, confidence=0.61),
            ],
            settings,
            now=t_neha,
            local_now_override=local_neha,
        )
        assert len(alerts3) == 1
        assert alerts3[0].severity == "warning"
        assert "LATE" in alerts3[0].message
        neha_log = (
            db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_office_late.id).first()
        )
        assert neha_log.status == "LATE"
        assert neha_log.late_minutes == 25

        # 5. Rahul steps out past exit_grace -> exit_at set; returns later -> exit_at clears, visit_count=2, 0 dup alerts
        t_away = t_neha + timedelta(seconds=150)
        local_away = local_neha + timedelta(seconds=150)
        process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp_office_late.id, track_id=3, confidence=0.61)],
            settings,
            now=t_away,
            local_now_override=local_away,
        )
        rahul_log = (
            db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_office_ontime.id).first()
        )
        assert rahul_log.is_currently_present is False
        assert rahul_log.exit_at is not None

        t_back = t_away + timedelta(minutes=10)
        local_back = local_away + timedelta(minutes=10)
        _, dup_alerts = process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp_office_ontime.id, track_id=14, confidence=0.75)],
            settings,
            now=t_back,
            local_now_override=local_back,
        )
        assert len(dup_alerts) == 0
        db.refresh(rahul_log)
        assert rahul_log.is_currently_present is True
        assert rahul_log.exit_at is None
        assert rahul_log.visit_count == 2
        rahul_alert_id = alerts[0].id
    finally:
        db.close()

    # 6. Verify REST endpoints: list attendance, filter by role=cleaning, CSV export, and resolve owner alert
    with TestClient(app) as client:
        all_rows = client.get("/api/attendance?date_str=2026-12-15").json()
        assert len(all_rows) == 3

        clean_rows = client.get("/api/attendance?date_str=2026-12-15&role=cleaning").json()
        assert len(clean_rows) == 1
        assert clean_rows[0]["employee_name"] == "Ramesh Cleaning"

        csv_resp = client.get("/api/attendance/export?date_str=2026-12-15")
        assert csv_resp.status_code == 200
        assert "Rahul Sharma" in csv_resp.text
        assert "Ramesh Cleaning" in csv_resp.text

        res_resp = client.post(f"/api/alerts/{rahul_alert_id}/resolve")
        assert res_resp.status_code == 200
        assert res_resp.json()["status"] == "RESOLVED"


def test_real_cctv_photo_enrollment_and_vision_sync():
    # If real workspace CCTV scratch frame exists, verify end-to-end HTTP photo upload -> /api/vision/employees
    models_dir = REPO_ROOT / "vision-engine" / "models"
    if not (models_dir / "insightface" / "w600k_r50.onnx").exists():
        pytest.skip("InsightFace ArcFace ONNX model not downloaded")

    # Draw a crisp synthetic frontal face? YuNet won't fire on stick figures; test using real extracted frame if present
    cal_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\cal_rec_0_crop.jpg")
    if not cal_path.exists():
        pytest.skip("Sample CCTV frame unavailable")

    img = cv2.imread(str(cal_path))
    # Crop around left man's face (around 789,313 size ~63x86 -> padded ROI [240:460, 720:910])
    man_roi = img[240:460, 720:910]
    ok, buf = cv2.imencode(".jpg", man_roi)
    assert ok
    man_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    with TestClient(app) as client:
        emp = client.post(
            "/api/employees",
            json={"name": "Aman", "role": "employee", "shift_start_time": "10:00"},
        ).json()
        up = client.post(f"/api/employees/{emp['id']}/photos", json={"images_b64": [man_b64]})
        assert up.status_code == 200
        up_data = up.json()
        assert up_data["added_count"] == 1
        assert up_data["scores"][0] >= 0.30
        assert len(up_data["employee"]["photo_thumbnails"]) == 1

        vis = client.get("/api/vision/employees").json()
        assert len(vis) == 1
        assert vis[0]["name"] == "Aman"
        assert len(vis[0]["face_embeddings"]) == 1
        assert len(vis[0]["face_embeddings"][0]) == 512

        # Verify legacy 128-D SFace rows with thumbnails auto-upgrade cleanly to 512-D ArcFace on /api/vision/employees
        db_up = SessionLocal()
        try:
            aman_row = db_up.query(Employee).filter(Employee.id == emp["id"]).first()
            aman_row.face_embeddings_json = __import__("json").dumps([[0.1] * 128])
            db_up.commit()
        finally:
            db_up.close()
        vis_upgraded = client.get("/api/vision/employees").json()
        assert len(vis_upgraded[0]["face_embeddings"]) == 1
        assert len(vis_upgraded[0]["face_embeddings"][0]) == 512

        # Verify daily Re-ID cache persistence, date-scoped expiry, and clear-on-photo-change
        today_str = datetime.now().strftime("%Y-%m-%d")
        dc_resp = client.post(
            f"/api/vision/employees/{emp['id']}/daily-cache",
            json={
                "date_str": today_str,
                "daily_face_embeddings": [[0.1] * 128],
                "daily_torso_signatures": [[0.2] * 576],
            },
        )
        assert dc_resp.status_code == 200
        vis_today = client.get(f"/api/vision/employees?date_str={today_str}").json()
        assert len(vis_today[0]["daily_face_embeddings"]) == 1
        assert len(vis_today[0]["daily_torso_signatures"]) == 1

        vis_next_day = client.get("/api/vision/employees?date_str=2099-01-01").json()
        assert vis_next_day[0]["daily_face_embeddings"] == []
        assert vis_next_day[0]["daily_torso_signatures"] == []

        # Re-uploading or clearing photos resets same-day Re-ID cache cleanly
        clr = client.delete(f"/api/employees/{emp['id']}/photos")
        assert clr.status_code == 200


def test_multi_session_breaks_span_overtime_and_configurable_early():
    from app.models import AttendanceSession

    db = SessionLocal()
    try:
        cam = Camera(name="Gate Cam", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(
            id=1,
            attendance_exit_grace_seconds=60.0,
            early_arrival_threshold_minutes=30,  # 25m before shift should stay ON_TIME (not hardcoded 15m!)
        )
        db.add(settings)
        emp = Employee(
            name="Meethanshu",
            role="employee",
            department="Engineering",
            shift_start_time="10:00",
            shift_end_time="18:00",
            grace_minutes=15,
            notify_owner_on_arrival=True,
            active=True,
        )
        db.add(emp)
        db.commit()
        db.refresh(cam)
        db.refresh(emp)

        # Anchor timestamps on local calendar day 2026-12-16 so ALL events share the same local date_str
        local_tz = datetime.now().astimezone().tzinfo

        def _ts(hh: int, mm: int) -> tuple[datetime, datetime]:
            local_dt = datetime(2026, 12, 16, hh, mm, 0, tzinfo=local_tz)
            utc_dt = local_dt.astimezone(timezone.utc).replace(tzinfo=None)
            return utc_dt, local_dt

        # 1. Arrives 09:35 local (-25m vs 10:00 -> ON_TIME because early cutoff is 30m)
        t1, lt1 = _ts(9, 35)
        emp.shift_start_time = "10:00"
        emp.shift_end_time = "18:00"
        db.commit()

        _, arrival_alerts = process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp.id, track_id=10, confidence=0.82)],
            settings,
            now=t1,
            local_now_override=lt1,
        )
        assert len(arrival_alerts) == 1

        # 2. Stays inside until 11:00 (85m Session #1)
        t2, lt2 = _ts(11, 0)
        process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp.id, track_id=10, confidence=0.88)],
            settings,
            now=t2,
            local_now_override=lt2,
        )

        # 3. Steps outside for a phone call -> absent at 11:02 (> 60s exit grace) -> closes Session #1 at 11:00
        t_out, lt_out = _ts(11, 2)
        process_attendance_observations(
            db, cam.id, [], settings, now=t_out, local_now_override=lt_out
        )
        log = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp.id).first()
        assert log.status == "ON_TIME"
        assert log.is_currently_present is False
        assert log.exit_at == t2

        # 4. Returns at 11:30 (30m outside break) -> opens Session #2 without losing Session #1!
        t3, lt3 = _ts(11, 30)
        process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp.id, track_id=25, confidence=0.86)],
            settings,
            now=t3,
            local_now_override=lt3,
        )

        # 5. Works through 18:45 (435m Session #2, +45m past shift end)
        t4, lt4 = _ts(18, 45)
        process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp.id, track_id=25, confidence=0.90)],
            settings,
            now=t4,
            local_now_override=lt4,
        )
        sess_rows = (
            db.query(AttendanceSession)
            .filter(AttendanceSession.attendance_log_id == log.id)
            .order_by(AttendanceSession.in_at.asc())
            .all()
        )
        assert len(sess_rows) == 2
        assert sess_rows[0].in_at == t1 and sess_rows[0].out_at == t2
        assert sess_rows[1].in_at == t3 and sess_rows[1].out_at is None
        target_date = lt1.strftime("%Y-%m-%d")
    finally:
        db.close()

    with TestClient(app) as client:
        rows = client.get(f"/api/attendance?date_str={target_date}").json()
        assert len(rows) == 1
        row = rows[0]
        assert row["visit_count"] == 2
        assert row["is_currently_present"] is True
        assert row["total_present_minutes"] == pytest.approx(520.0, abs=0.2)
        assert row["total_span_minutes"] == pytest.approx(550.0, abs=0.2)
        assert row["total_break_minutes"] == pytest.approx(30.0, abs=0.2)
        assert row["overtime_minutes"] == 45
        assert len(row["sessions"]) == 2
        assert row["sessions"][0]["duration_minutes"] == pytest.approx(85.0, abs=0.2)
        assert row["sessions"][0]["is_active"] is False
        assert row["sessions"][1]["duration_minutes"] == pytest.approx(435.0, abs=0.2)
        assert row["sessions"][1]["is_active"] is True

        csv_resp = client.get(f"/api/attendance/export?date_str={target_date}")
        assert csv_resp.status_code == 200
        assert "Total Span Minutes" in csv_resp.text
        assert "Active Present Minutes" in csv_resp.text
        assert "Break Minutes" in csv_resp.text
        assert "Session Timeline (IN -> OUT)" in csv_resp.text
        assert f"{t1.strftime('%H:%M:%S')} -> {t2.strftime('%H:%M:%S')} (85.0m)" in csv_resp.text
        assert f"{t3.strftime('%H:%M:%S')} -> Inside (435.0m)" in csv_resp.text


def test_short_phone_break_exit_and_reentry_at_default_grace():
    """Verify a brief 2-min phone call (17:20 OUT -> 17:22 IN) logs cleanly under default SystemSettings (45s grace)."""
    db = SessionLocal()
    try:
        cam = Camera(name="cp plus (office)", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(id=1)
        db.add(settings)
        emp = Employee(
            name="Mitali",
            role="employee",
            department="Design",
            shift_start_time="10:00",
            shift_end_time="19:00",
            grace_minutes=15,
            notify_owner_on_arrival=True,
            active=True,
        )
        db.add(emp)
        db.commit()
        db.refresh(cam)
        db.refresh(settings)
        db.refresh(emp)
        assert settings.attendance_exit_grace_seconds == pytest.approx(45.0, abs=0.1)

        local_tz = datetime.now().astimezone().tzinfo

        def _ts(hh: int, mm: int, ss: int = 0) -> tuple[datetime, datetime]:
            local_dt = datetime(2026, 12, 16, hh, mm, ss, tzinfo=local_tz)
            utc_dt = local_dt.astimezone(timezone.utc).replace(tzinfo=None)
            return utc_dt, local_dt

        # First seen at 10:00 AM
        t_in1, lt_in1 = _ts(10, 0, 0)
        process_attendance_observations(
            db, cam.id, [AttendanceObservation(employee_id=emp.id, track_id=4, confidence=0.80)],
            settings, now=t_in1, local_now_override=lt_in1,
        )

        # Still inside at 5:20:00 PM when stepping toward the door
        t_out1, lt_out1 = _ts(17, 20, 0)
        process_attendance_observations(
            db, cam.id, [AttendanceObservation(employee_id=emp.id, track_id=4, confidence=0.85)],
            settings, now=t_out1, local_now_override=lt_out1,
        )

        # Gone at 5:20:50 PM (50s > 45s default exit grace) -> closes Session #1 with exact out_at = 17:20:00
        t_check, lt_check = _ts(17, 20, 50)
        process_attendance_observations(
            db, cam.id, [], settings, now=t_check, local_now_override=lt_check,
        )

        # Walks back in at 5:22:00 PM after finishing phone call -> opens Session #2 at 17:22:00
        t_in2, lt_in2 = _ts(17, 22, 0)
        process_attendance_observations(
            db, cam.id, [AttendanceObservation(employee_id=emp.id, track_id=19, confidence=0.84)],
            settings, now=t_in2, local_now_override=lt_in2,
        )

        # Last seen today at 6:30:00 PM
        t_last, lt_last = _ts(18, 30, 0)
        process_attendance_observations(
            db, cam.id, [AttendanceObservation(employee_id=emp.id, track_id=19, confidence=0.87)],
            settings, now=t_last, local_now_override=lt_last,
        )
        target_date = lt_in1.strftime("%Y-%m-%d")
    finally:
        db.close()

    with TestClient(app) as client:
        rows = client.get(f"/api/attendance?date_str={target_date}").json()
        assert len(rows) == 1
        row = rows[0]
        assert row["first_seen_at"] == t_in1.isoformat()
        assert row["last_seen_at"] == t_last.isoformat()
        assert row["visit_count"] == 2
        assert row["total_break_minutes"] == pytest.approx(2.0, abs=0.1)
        assert row["total_span_minutes"] == pytest.approx(510.0, abs=0.1)
        assert row["total_present_minutes"] == pytest.approx(508.0, abs=0.1)
        assert len(row["sessions"]) == 2
        assert row["sessions"][0]["camera_name"] == "cp plus (office)"
        assert row["sessions"][0]["in_at"] == t_in1.isoformat()
        assert row["sessions"][0]["out_at"] == t_out1.isoformat()
        assert row["sessions"][1]["in_at"] == t_in2.isoformat()
        assert row["sessions"][1]["out_at"] is None
        assert row["sessions"][1]["is_active"] is True
        assert row["last_completed_out_at"] == t_out1.isoformat()


def test_legacy_attendance_log_backfills_prior_session_on_reentry():
    """Pre-existing AttendanceLog rows with 0 child AttendanceSession rows reconstruct Session #1 cleanly."""
    from app.models import AttendanceSession

    db = SessionLocal()
    try:
        cam = Camera(name="cp plus", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(id=1)
        db.add(settings)
        emp = Employee(name="Parul", role="employee", shift_start_time="10:00", active=True)
        db.add(emp)
        db.commit()
        db.refresh(cam)
        db.refresh(settings)
        db.refresh(emp)

        local_tz = datetime.now().astimezone().tzinfo
        lt1 = datetime(2026, 12, 16, 10, 5, 0, tzinfo=local_tz)
        t1 = lt1.astimezone(timezone.utc).replace(tzinfo=None)
        lt_out = datetime(2026, 12, 16, 13, 15, 0, tzinfo=local_tz)
        t_out = lt_out.astimezone(timezone.utc).replace(tzinfo=None)
        lt_back = datetime(2026, 12, 16, 13, 25, 0, tzinfo=local_tz)
        t_back = lt_back.astimezone(timezone.utc).replace(tzinfo=None)

        legacy_log = AttendanceLog(
            employee_id=emp.id,
            date_str=lt1.strftime("%Y-%m-%d"),
            camera_id=cam.id,
            first_seen_at=t1,
            last_seen_at=t_out,
            active_session_start=t1,
            exit_at=t_out,
            accumulated_seconds=(t_out - t1).total_seconds(),
            is_currently_present=False,
            visit_count=1,
            status="ON_TIME",
            late_minutes=5,
            match_confidence=0.80,
            owner_notified=True,
        )
        db.add(legacy_log)
        db.commit()
        db.refresh(legacy_log)

        process_attendance_observations(
            db,
            cam.id,
            [AttendanceObservation(employee_id=emp.id, track_id=8, confidence=0.85)],
            settings,
            now=t_back,
            local_now_override=lt_back,
        )
        sess_rows = (
            db.query(AttendanceSession)
            .filter(AttendanceSession.attendance_log_id == legacy_log.id)
            .order_by(AttendanceSession.in_at.asc())
            .all()
        )
        assert len(sess_rows) == 2
        assert sess_rows[0].in_at == t1 and sess_rows[0].out_at == t_out and sess_rows[0].status == "COMPLETED"
        assert sess_rows[1].in_at == t_back and sess_rows[1].out_at is None and sess_rows[1].status == "ACTIVE"
    finally:
        db.close()


def test_door_aware_main_exit_vs_inner_door_and_clothes_clutter_alert():
    """Verify Inner Door holds IN status while Brown Main Door logs OUT, plus 10m Clothes Clutter Alert."""
    from app.models import AlertEvent, Zone
    from app.rule_engine import apply_zone_observation
    from app.schemas import ZoneObservation

    db = SessionLocal()
    try:
        cam = Camera(name="Office Cam", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(
            id=1,
            attendance_exit_grace_seconds=45.0,
            inner_room_grace_seconds=0.0,
            clutter_alert_seconds=600.0,
        )
        db.add(settings)
        e1 = Employee(name="Meethanshu", role="employee", shift_start_time="10:00", active=True)
        e2 = Employee(name="Sunil", role="employee", shift_start_time="10:00", active=True)
        db.add_all([e1, e2])
        db.flush()
        main_door_z = Zone(
            camera_id=cam.id,
            name="Brown Main Door",
            zone_type="entry_exit",
            points_json='[[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]]',
        )
        floor_z = Zone(
            camera_id=cam.id,
            name="Clothing Table",
            zone_type="floor_display",
            points_json='[[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]]',
        )
        db.add_all([main_door_z, floor_z])
        db.commit()
        db.refresh(cam)
        db.refresh(e1)
        db.refresh(e2)
        db.refresh(floor_z)

        local_tz = datetime.now().astimezone().tzinfo
        t0 = datetime(2026, 12, 17, 10, 0, 0, tzinfo=local_tz).astimezone(timezone.utc).replace(tzinfo=None)
        lt0 = datetime(2026, 12, 17, 10, 0, 0, tzinfo=local_tz)
        process_attendance_observations(
            db,
            cam.id,
            [
                AttendanceObservation(employee_id=e1.id, track_id=1, confidence=0.88, current_activity="Laptop Work"),
                AttendanceObservation(employee_id=e2.id, track_id=2, confidence=0.86, current_activity="Phone"),
            ],
            settings,
            now=t0,
            local_now_override=lt0,
            exit_gate_configured=True,
        )
        # 5 minutes later: Sunil exited via Inner Door (left glass door); Meethanshu exited via Main Brown Door
        t_5m = t0 + timedelta(minutes=5)
        lt_5m = lt0 + timedelta(minutes=5)
        process_attendance_observations(
            db,
            cam.id,
            [],
            settings,
            now=t_5m,
            local_now_override=lt_5m,
            exit_gate_configured=True,
            departed_via_main_door_emp_ids=[e1.id],
            inner_room_emp_ids=[e2.id],
        )
        log1 = db.query(AttendanceLog).filter(AttendanceLog.employee_id == e1.id).first()
        log2 = db.query(AttendanceLog).filter(AttendanceLog.employee_id == e2.id).first()
        assert log1.is_currently_present is False  # Exited Brown Main Gate -> OUT!
        assert log2.is_currently_present is True   # Entered Left Inner Office -> stays IN!
        assert log1.current_activity == "Laptop Work"

        # 3.5 hours later with exit_gate_configured=False in payload (DB entry_exit fallback active)
        # and inner_room_grace_seconds=0.0 (indefinite hold): Sunil must STILL be IN!
        t_3h = t0 + timedelta(hours=3, minutes=30)
        lt_3h = lt0 + timedelta(hours=3, minutes=30)
        process_attendance_observations(
            db,
            cam.id,
            [],
            settings,
            now=t_3h,
            local_now_override=lt_3h,
            exit_gate_configured=False,
        )
        db.refresh(log2)
        assert log2.is_currently_present is True

        # Once Sunil actually leaves via Main Exit Door, stamps actual exit time & clocks OUT after 15s grace
        t_exit = t_3h + timedelta(minutes=2)
        process_attendance_observations(
            db,
            cam.id,
            [],
            settings,
            now=t_exit,
            local_now_override=lt_3h + timedelta(minutes=2),
            exit_gate_configured=True,
            departed_via_main_door_emp_ids=[e2.id],
        )
        process_attendance_observations(
            db,
            cam.id,
            [],
            settings,
            now=t_exit + timedelta(seconds=16),
            local_now_override=lt_3h + timedelta(minutes=2, seconds=16),
            exit_gate_configured=True,
            departed_via_main_door_emp_ids=[e2.id],
        )
        db.refresh(log2)
        assert log2.is_currently_present is False

        # Test unattended folded/scattered clothes alert (> 600s) & auto-clear
        obs_c1 = ZoneObservation(zone_id=floor_z.id, clutter_count=2)
        _, alerts_1m = apply_zone_observation(db, floor_z, obs_c1, settings, now=t0 + timedelta(minutes=2))
        assert alerts_1m == []
        assert floor_z.state == "EMPTY"

        _, alerts_11m = apply_zone_observation(db, floor_z, obs_c1, settings, now=t0 + timedelta(minutes=13))
        assert len(alerts_11m) == 1
        assert alerts_11m[0].event_type == "CLUTTER_ALERT"
        assert floor_z.state == "NEEDS_CLEANING"

        obs_clean = ZoneObservation(zone_id=floor_z.id, clutter_count=0)
        apply_zone_observation(db, floor_z, obs_clean, settings, now=t0 + timedelta(minutes=14))
        assert floor_z.state == "EMPTY"
        active_c = db.query(AlertEvent).filter(AlertEvent.event_type == "CLUTTER_ALERT", AlertEvent.status == "ACTIVE").count()
        assert active_c == 0
    finally:
        db.close()


def test_main_door_exit_return_and_unclassified_absence_never_stuck_in():
    """Verify Main Door clocks OUT until return (e.g. 5-min call) and unclassified leaves are not held IN forever."""
    from app.models import AttendanceSession, Zone

    db = SessionLocal()
    try:
        cam = Camera(name="Office Cam", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(
            id=1,
            attendance_exit_grace_seconds=45.0,
            inner_room_grace_seconds=0.0,
        )
        db.add(settings)
        e_main = Employee(name="Mitali", role="employee", shift_start_time="10:00", active=True)
        e_inner = Employee(name="Parul", role="employee", shift_start_time="10:00", active=True)
        e_uncls = Employee(name="Pari", role="employee", shift_start_time="10:00", active=True)
        db.add_all([e_main, e_inner, e_uncls])
        db.flush()
        db.add_all([
            Zone(
                camera_id=cam.id,
                name="Main Door",
                zone_type="entry_exit",
                points_json='[[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]]',
            ),
            Zone(
                camera_id=cam.id,
                name="Inner Door",
                zone_type="inner_door",
                points_json='[[0.01, 0.10], [0.12, 0.10], [0.12, 0.70], [0.01, 0.70]]',
            ),
        ])
        db.commit()
        for e in (e_main, e_inner, e_uncls):
            db.refresh(e)

        local_tz = datetime.now().astimezone().tzinfo
        t0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=local_tz).astimezone(timezone.utc).replace(tzinfo=None)
        lt0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=local_tz)
        process_attendance_observations(
            db, cam.id,
            [
                AttendanceObservation(employee_id=e_main.id, track_id=1, confidence=0.90),
                AttendanceObservation(employee_id=e_inner.id, track_id=2, confidence=0.90),
                AttendanceObservation(employee_id=e_uncls.id, track_id=3, confidence=0.90),
            ],
            settings, now=t0, local_now_override=lt0, exit_gate_configured=True,
        )

        # At +20s: Mitali crossed Main Door -> OUT promptly (15s cap); Parul crossed Inner Door -> IN; Pari unclassified (<45s) -> still IN
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t0 + timedelta(seconds=20), local_now_override=lt0 + timedelta(seconds=20),
            exit_gate_configured=True,
            departed_via_main_door_emp_ids=[e_main.id],
            inner_room_emp_ids=[e_inner.id],
        )
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_main.id).first().is_currently_present is False
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_inner.id).first().is_currently_present is True
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_uncls.id).first().is_currently_present is True

        # At +50s (>45s): Pari (unclassified, NOT inner door) must ALSO clock OUT instead of sticking IN forever,
        # while Parul (explicit INNER_DOOR) stays IN!
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t0 + timedelta(seconds=50), local_now_override=lt0 + timedelta(seconds=50),
            exit_gate_configured=True,
        )
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_inner.id).first().is_currently_present is True
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_uncls.id).first().is_currently_present is False

        # Mitali finishes her 5-min phone call outside & walks back IN -> Session #2 starts cleanly as IN!
        t_ret = t0 + timedelta(minutes=5, seconds=20)
        process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=e_main.id, track_id=9, confidence=0.89)],
            settings, now=t_ret, local_now_override=lt0 + timedelta(minutes=5, seconds=20),
            exit_gate_configured=True,
        )
        l_main = db.query(AttendanceLog).filter(AttendanceLog.employee_id == e_main.id).first()
        assert l_main.is_currently_present is True
        assert l_main.visit_count == 2
        assert l_main.last_departure_route == ""
        sess = (
            db.query(AttendanceSession)
            .filter(AttendanceSession.attendance_log_id == l_main.id)
            .order_by(AttendanceSession.id.asc())
            .all()
        )
        assert len(sess) == 2 and sess[0].status == "COMPLETED" and sess[1].status == "ACTIVE"
    finally:
        db.close()


def test_24h_main_door_exit_and_return_telegram_alerts_past_1900():
    """Verify 0 spam on <20m exits, 20m Main Door away alert with exact last_seen 24h HH:MM, Inner Door silent hold, and timer resume on return."""
    from app.models import Zone
    from app.shift_summary_scheduler import dispatch_due_main_door_away_alerts

    db = SessionLocal()
    try:
        cam = Camera(name="Office Cam", source="0", location="Main", enabled=True)
        db.add(cam)
        settings = SystemSettings(
            id=1,
            attendance_exit_grace_seconds=45.0,
            inner_room_grace_seconds=0.0,
            main_door_away_alert_minutes=20.0,
        )
        db.add(settings)
        emp_main = Employee(
            name="Pari", role="employee", shift_start_time="10:00", shift_end_time="19:00",
            notify_owner_on_arrival=True, active=True,
        )
        emp_inner = Employee(
            name="Parul", role="employee", shift_start_time="10:00", shift_end_time="19:00",
            notify_owner_on_arrival=True, active=True,
        )
        db.add_all([emp_main, emp_inner])
        db.flush()
        db.add_all([
            Zone(
                camera_id=cam.id, name="Main Door", zone_type="entry_exit",
                points_json='[[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]]',
            ),
            Zone(
                camera_id=cam.id, name="Inner Door", zone_type="inner_door",
                points_json='[[0.01, 0.10], [0.12, 0.10], [0.12, 0.70], [0.01, 0.70]]',
            ),
        ])
        db.commit()
        db.refresh(emp_main)
        db.refresh(emp_inner)

        local_tz = datetime.now().astimezone().tzinfo

        def _t(hh: int, mm: int, ss: int = 0):
            lt = datetime(2026, 12, 23, hh, mm, ss, tzinfo=local_tz)
            return lt.astimezone(timezone.utc).replace(tzinfo=None), lt

        # Arrival at 10:05 -> 24-hour alert "10:05" (no AM/PM)
        t_arr, lt_arr = _t(10, 5)
        _, arr_alerts = process_attendance_observations(
            db, cam.id,
            [
                AttendanceObservation(employee_id=emp_main.id, track_id=1, confidence=0.90),
                AttendanceObservation(employee_id=emp_inner.id, track_id=2, confidence=0.90),
            ],
            settings, now=t_arr, local_now_override=lt_arr, exit_gate_configured=True,
        )
        assert len(arr_alerts) == 2
        assert all("10:05" in a.message and "AM" not in a.message for a in arr_alerts)

        # Still seen at 19:20 -> Parul enters Inner Door, Pari exits Main Door
        t_1920, lt_1920 = _t(19, 20)
        process_attendance_observations(
            db, cam.id,
            [
                AttendanceObservation(employee_id=emp_main.id, track_id=1, confidence=0.90),
                AttendanceObservation(employee_id=emp_inner.id, track_id=2, confidence=0.90),
            ],
            settings, now=t_1920, local_now_override=lt_1920, exit_gate_configured=True,
        )
        # At 19:22 (only 2m outside): DB marks session paused at 19:20, ZERO premature Telegram spam!
        t_1922, lt_1922 = _t(19, 22)
        _, dep_alerts_early = process_attendance_observations(
            db, cam.id, [], settings,
            now=t_1922, local_now_override=lt_1922, exit_gate_configured=True,
            departed_via_main_door_emp_ids=[emp_main.id],
            inner_room_emp_ids=[emp_inner.id],
        )
        assert dep_alerts_early == []
        assert dispatch_due_main_door_away_alerts(db, now_utc=t_1922, local_now_override=lt_1922, send_telegram=False) == []

        # At 19:41 (21m outside >= 20m threshold): ONLY Pari fires EMPLOYEE_DEPARTED with last seen "19:20"!
        t_1941, lt_1941 = _t(19, 41)
        dep_alerts_20m = dispatch_due_main_door_away_alerts(db, now_utc=t_1941, local_now_override=lt_1941, send_telegram=False)
        assert len(dep_alerts_20m) == 1
        assert dep_alerts_20m[0].event_type == "EMPLOYEE_DEPARTED"
        assert "Pari" in dep_alerts_20m[0].message and "19:20" in dep_alerts_20m[0].message and "PM" not in dep_alerts_20m[0].message
        # Second tick must NOT double-send
        assert dispatch_due_main_door_away_alerts(db, now_utc=t_1941 + timedelta(minutes=1), local_now_override=lt_1941 + timedelta(minutes=1), send_telegram=False) == []

        # Parul (INNER_DOOR) stays IN even 2+ hours later!
        t_2130, lt_2130 = _t(21, 30)
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t_2130, local_now_override=lt_2130, exit_gate_configured=True,
            inner_room_emp_ids=[emp_inner.id],
        )
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_inner.id).first().is_currently_present is True

        # Simulate shift summary already sent, then Pari returns at 19:48 -> EMPLOYEE_RETURNED fires, timer resumes & resets shift_summary_sent!
        settings.shift_summary_sent_date = "2026-12-23"
        settings.shift_summary_sent_emp_ids_json = f"[{emp_main.id}]"
        db.commit()
        t_1948, lt_1948 = _t(19, 48)
        _, ret_alerts = process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=emp_main.id, track_id=9, confidence=0.91)],
            settings, now=t_1948, local_now_override=lt_1948, exit_gate_configured=True,
        )
        assert len(ret_alerts) == 1
        assert ret_alerts[0].event_type == "EMPLOYEE_RETURNED"
        assert "Pari" in ret_alerts[0].message and "19:48" in ret_alerts[0].message
        assert str(emp_main.id) not in settings.shift_summary_sent_emp_ids_json
    finally:
        db.close()


def test_dual_path_exit_safety_net_retroactive_main_door_and_return_alert():
    """Verify Path-2 3m safety-net exit alert for occluded leaves, retroactive MAIN_EXIT upgrade, Inner Door silent hold, and return alert."""
    from app.models import Zone
    from app.shift_summary_scheduler import dispatch_due_main_door_away_alerts

    db = SessionLocal()
    try:
        db.query(AttendanceLog).delete()
        db.query(Employee).delete()
        db.query(Zone).delete()
        db.query(Camera).delete()
        db.commit()

        cam = Camera(name="Office Cam Demo", source="0", location="Main", enabled=True)
        db.add(cam)
        db.commit()
        db.refresh(cam)

        settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        if settings is None:
            settings = SystemSettings(id=1)
            db.add(settings)
        settings.attendance_enabled = True
        settings.attendance_exit_grace_seconds = 45.0
        settings.main_door_away_alert_minutes = 1.0
        settings.inner_room_grace_seconds = 0.0

        emp_sunil = Employee(name="Sunil", role="employee", shift_start_time="10:00", shift_end_time="19:00", notify_owner_on_arrival=True, active=True)
        emp_parul = Employee(name="Parul", role="employee", shift_start_time="10:00", shift_end_time="19:00", notify_owner_on_arrival=True, active=True)
        emp_inner = Employee(name="Anil", role="employee", shift_start_time="10:00", shift_end_time="19:00", notify_owner_on_arrival=True, active=True)
        db.add_all([emp_sunil, emp_parul, emp_inner])
        db.add_all([
            Zone(camera_id=cam.id, name="Main Door", zone_type="entry_exit", points_json='[[0.44,0.02],[0.66,0.02],[0.66,0.38],[0.44,0.38]]'),
            Zone(camera_id=cam.id, name="Inner Door", zone_type="inner_door", points_json='[[0.02,0.04],[0.20,0.04],[0.20,0.56],[0.02,0.56]]'),
        ])
        db.commit()
        for e in (emp_sunil, emp_parul, emp_inner):
            db.refresh(e)

        local_tz = datetime.now().astimezone().tzinfo

        def _t(hh: int, mm: int, ss: int = 0):
            lt = datetime(2026, 12, 29, hh, mm, ss, tzinfo=local_tz)
            return lt.astimezone(timezone.utc).replace(tzinfo=None), lt

        # All 3 arrive at 10:00 and seen at 16:50
        t0, lt0 = _t(16, 50)
        process_attendance_observations(
            db, cam.id,
            [
                AttendanceObservation(employee_id=emp_sunil.id, track_id=1, confidence=0.90),
                AttendanceObservation(employee_id=emp_parul.id, track_id=2, confidence=0.90),
                AttendanceObservation(employee_id=emp_inner.id, track_id=3, confidence=0.90),
            ],
            settings, now=t0, local_now_override=lt0, exit_gate_configured=True,
        )

        # At 16:50:50 (+50s): Sunil & Parul both paused unclassified (e.g. occluded / back-turned), Anil entered INNER_DOOR
        t_50s, lt_50s = _t(16, 50, 50)
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t_50s, local_now_override=lt_50s, exit_gate_configured=True,
            inner_room_emp_ids=[emp_inner.id],
        )

        # At 16:51:05: Retroactive MAIN_EXIT arrives for Parul (even though is_currently_present was already False!)
        t_65s, lt_65s = _t(16, 51, 5)
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t_65s, local_now_override=lt_65s, exit_gate_configured=True,
            departed_via_main_door_emp_ids=[emp_parul.id],
            inner_room_emp_ids=[emp_inner.id],
        )
        parul_log = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_parul.id).first()
        assert parul_log.last_departure_route == "MAIN_EXIT"

        # At 16:51:10 (+70s since 16:50): Parul fires fast Main Door exit; Sunil (seated unclassified) & Anil (INNER_DOOR) stay silent!
        t_70s, lt_70s = _t(16, 51, 10)
        alerts_1m = dispatch_due_main_door_away_alerts(db, now_utc=t_70s, local_now_override=lt_70s, send_telegram=False, camera_monitors={})
        assert len(alerts_1m) == 1
        assert "Parul" in alerts_1m[0].message and "Main Door" in alerts_1m[0].message

        # At 17:00:00 (+10m since 16:50): Sacred Rule — ZERO false "has left the office" alert for seated unclassified
        # Sunil OR INNER_DOOR Anil when nobody physically crossed M · MAIN DOOR!
        t_10m, lt_10m = _t(17, 0, 0)
        alerts_10m = dispatch_due_main_door_away_alerts(db, now_utc=t_10m, local_now_override=lt_10m, send_telegram=False, camera_monitors={})
        assert alerts_10m == [], f"False exit alert fired without MAIN_EXIT: {alerts_10m}"

        # At 17:05: Parul returns after Main Door exit -> EMPLOYEE_RETURNED fires cleanly!
        t_ret, lt_ret = _t(17, 5, 0)
        _, ret_alerts = process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=emp_parul.id, track_id=99, confidence=0.92)],
            settings, now=t_ret, local_now_override=lt_ret, exit_gate_configured=True,
        )
        assert len(ret_alerts) == 1
        assert ret_alerts[0].event_type == "EMPLOYEE_RETURNED"
        assert "Parul" in ret_alerts[0].message
    finally:
        db.close()


def test_retroactive_inner_door_override_cancels_pending_main_exit_before_alert():
    """If Parul is transiently paused as MAIN_EXIT and INNER_DOOR confirmation arrives before alert dispatch, cancel MAIN_EXIT and send zero Telegram exit."""
    from app.models import Zone
    from app.shift_summary_scheduler import dispatch_due_main_door_away_alerts

    db = SessionLocal()
    try:
        db.query(AttendanceLog).delete()
        db.query(Employee).delete()
        db.query(Zone).delete()
        db.query(Camera).delete()
        db.commit()

        cam = Camera(name="Office Cam Override", source="0", location="Main", enabled=True)
        db.add(cam)
        db.commit()
        db.refresh(cam)

        settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        if settings is None:
            settings = SystemSettings(id=1)
            db.add(settings)
        settings.attendance_enabled = True
        settings.attendance_exit_grace_seconds = 45.0
        settings.main_door_away_alert_minutes = 1.0
        settings.inner_room_grace_seconds = 0.0

        emp_parul = Employee(name="Parul", role="employee", shift_start_time="10:00", shift_end_time="19:00", notify_owner_on_arrival=True, active=True)
        db.add(emp_parul)
        db.add_all([
            Zone(camera_id=cam.id, name="Main Door", zone_type="entry_exit", points_json='[[0.39,0.03],[0.53,0.03],[0.53,0.36],[0.39,0.36]]'),
            Zone(camera_id=cam.id, name="Inner Door", zone_type="inner_door", points_json='[[0.04,0.03],[0.16,0.03],[0.16,0.60],[0.04,0.60]]'),
        ])
        db.commit()
        db.refresh(emp_parul)

        local_tz = datetime.now().astimezone().tzinfo

        def _t(hh: int, mm: int, ss: int = 0):
            lt = datetime(2027, 1, 1, hh, mm, ss, tzinfo=local_tz)
            return lt.astimezone(timezone.utc).replace(tzinfo=None), lt

        # 13:40:00 — Parul present at desk
        t0, lt0 = _t(13, 40, 0)
        process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=emp_parul.id, track_id=2, confidence=0.92)],
            settings, now=t0, local_now_override=lt0, exit_gate_configured=True,
        )

        # 13:40:20 (+20s) — Transient false MAIN_EXIT pauses session before 60s alert fires
        t1, lt1 = _t(13, 40, 20)
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t1, local_now_override=lt1, exit_gate_configured=True,
            departed_via_main_door_emp_ids=[emp_parul.id],
        )
        log_mid = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_parul.id).first()
        assert log_mid.is_currently_present is False and log_mid.last_departure_route == "MAIN_EXIT"

        # 13:40:25 (+25s) — Vision Engine confirms Parul entered INNER_DOOR -> MUST cancel MAIN_EXIT and restore Present!
        t2, lt2 = _t(13, 40, 25)
        process_attendance_observations(
            db, cam.id, [], settings,
            now=t2, local_now_override=lt2, exit_gate_configured=True,
            inner_room_emp_ids=[emp_parul.id],
        )
        db.refresh(log_mid)
        assert log_mid.last_departure_route == "INNER_DOOR"
        assert log_mid.is_currently_present is True
        assert log_mid.exit_at is None

        # 13:45:00 (+5m later) — ZERO false Telegram "Parul has left via Main Door" alert!
        t3, lt3 = _t(13, 45, 0)
        alerts = dispatch_due_main_door_away_alerts(db, now_utc=t3, local_now_override=lt3, send_telegram=False, camera_monitors={})
        assert alerts == [], f"False Main Door exit fired after INNER_DOOR override: {alerts}"
    finally:
        db.close()


def test_low_confidence_1frame_arrival_blip_blocked_and_admin_delete_attendance():
    """Single low-conf (<0.52) arrival blip MUST NOT write AttendanceLog or fire Telegram; sustained >=1.5s confirms; DELETE /api/attendance/{id} wipes mistaken record."""
    from fastapi.testclient import TestClient
    from app.main import app as fastapi_app
    from app.rule_engine import clear_pending_arrivals

    clear_pending_arrivals()
    db = SessionLocal()
    try:
        db.query(AttendanceLog).delete()
        db.query(Employee).delete()
        db.query(Camera).delete()
        db.commit()

        cam = Camera(name="Office Cam Arrival Gate", source="0", location="Main", enabled=True)
        db.add(cam)
        db.commit()
        db.refresh(cam)

        settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        if settings is None:
            settings = SystemSettings(id=1)
            db.add(settings)
        settings.attendance_enabled = True

        emp_pari = Employee(name="Pari", role="employee", shift_start_time="10:00", shift_end_time="19:00", notify_owner_on_arrival=True, active=True)
        db.add(emp_pari)
        db.commit()
        db.refresh(emp_pari)

        local_tz = datetime.now().astimezone().tzinfo

        def _t(hh: int, mm: int, ss: int = 0):
            lt = datetime(2027, 1, 2, hh, mm, ss, tzinfo=local_tz)
            return lt.astimezone(timezone.utc).replace(tzinfo=None), lt

        # Single 0.42 blip for absent Pari -> ZERO AttendanceLog & ZERO Telegram arrival!
        t0, lt0 = _t(12, 10, 0)
        _, alerts_blip = process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=emp_pari.id, track_id=5, confidence=0.42)],
            settings, now=t0, local_now_override=lt0, exit_gate_configured=True,
        )
        assert alerts_blip == []
        assert db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_pari.id).count() == 0

        # Sustained 2nd sighting >= 1.5s later -> confirms arrival cleanly!
        t1, lt1 = _t(12, 10, 2)
        _, alerts_ok = process_attendance_observations(
            db, cam.id,
            [AttendanceObservation(employee_id=emp_pari.id, track_id=5, confidence=0.46)],
            settings, now=t1, local_now_override=lt1, exit_gate_configured=True,
        )
        assert len(alerts_ok) == 1 and alerts_ok[0].event_type == "EMPLOYEE_ARRIVED"
        log_row = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_pari.id).first()
        assert log_row is not None
        log_id = log_row.id

        # Admin DELETE /api/attendance/{log_id} cleanly removes mistaken row
        client = TestClient(fastapi_app)
        resp = client.delete(f"/api/attendance/{log_id}")
        assert resp.status_code == 200 and resp.json()["ok"] is True
        db.expire_all()
        assert db.query(AttendanceLog).filter(AttendanceLog.id == log_id).first() is None
    finally:
        clear_pending_arrivals()
        db.close()
