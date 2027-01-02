"""Targeted regression tests for Full-Codebase Forensic Audit fixes (Phases 1, 2 & 4)."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_isolated_db(tmp_path: Path):
    from app.database import Base
    from app.models import Camera, SystemSettings

    db_file = tmp_path / "forensic_reg.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, autoflush=False, autocommit=False)
    db = Session()
    cam1 = Camera(name="Main Office Cam", source="0", location="Main", enabled=True)
    cam2 = Camera(name="Side Cam", source="1", location="Side", enabled=True)
    settings = SystemSettings(id=1)
    db.add_all([cam1, cam2, settings])
    db.commit()
    return eng, db, settings, cam1, cam2


def test_canonical_defaults_parity_and_schema_hhmm_validation(tmp_path: Path):
    """Fresh DB defaults match canonical post-v12 settings, zero hardcoded chat IDs, and HH:MM validation rejects invalid times."""
    from app.models import SystemSettings
    from app.schemas import SystemSettingsUpdate

    _, db, settings, _, _ = _make_isolated_db(tmp_path)
    try:
        assert settings.inference_imgsz == 480
        assert abs(float(settings.pose_confidence) - 0.25) < 1e-6
        assert abs(float(settings.face_match_threshold) - 0.37) < 1e-6
        assert abs(float(settings.face_match_margin) - 0.10) < 1e-6
        assert abs(float(settings.body_reid_threshold) - 0.68) < 1e-6
        assert abs(float(settings.body_reid_margin) - 0.08) < 1e-6
        assert settings.live_stream_max_dim == 960
        assert settings.live_stream_jpeg_quality == 78
        assert settings.live_stream_sharpening is False
        assert abs(float(settings.object_detect_interval_seconds) - 2.0) < 1e-6
        assert abs(float(settings.vlm_interval_seconds) - 3.5) < 1e-6
        assert settings.shift_summary_enabled is False
        assert abs(float(settings.main_door_away_alert_minutes) - 1.0) < 1e-6
        assert settings.telegram_chat_id == ""
        assert settings.unknown_face_telegram_enabled is False

        # Valid 24h HH:MM passes
        valid_upd = SystemSettingsUpdate(
            daily_report_time="21:00",
            office_hours_start="09:30",
            office_hours_end="20:45",
        )
        assert valid_upd.daily_report_time == "21:00"

        # Invalid HH:MM strings rejected cleanly by Pydantic validator
        for bad in ("25:00", "12:60", "9pm", "ab:cd"):
            with pytest.raises(ValidationError):
                SystemSettingsUpdate(daily_report_time=bad)
    finally:
        db.close()


def test_cross_camera_and_zero_camera_idle_heartbeat_preserve_inner_door(tmp_path: Path):
    """Camera 2 telemetry and camera_id=0 idle heartbeats NEVER clock out Camera 1's INNER_DOOR staff."""
    from app.models import AttendanceLog, Employee, Zone
    from app.rule_engine import clear_pending_arrivals, process_attendance_observations
    from app.schemas import AttendanceObservation

    clear_pending_arrivals()
    _, db, settings, cam1, cam2 = _make_isolated_db(tmp_path)
    try:
        db.add(Zone(camera_id=cam1.id, name="Main Door", zone_type="entry_exit", points_json="[[0.4,0.0],[0.6,0.0],[0.6,0.3],[0.4,0.3]]"))
        db.add(Zone(camera_id=cam1.id, name="Inner Door", zone_type="inner_door", points_json="[[0.0,0.0],[0.2,0.0],[0.2,0.5],[0.0,0.5]]"))
        emp = Employee(name="Meethanshu", role="employee", shift_start_time="10:00", shift_end_time="19:00")
        db.add(emp)
        db.commit()

        ist = timezone(timedelta(hours=5, minutes=30))
        t0_loc = datetime(2027, 1, 2, 11, 0, 0, tzinfo=ist)
        t0 = t0_loc.astimezone(timezone.utc).replace(tzinfo=None)

        # Arrives on Camera 1 and enters INNER_DOOR
        process_attendance_observations(
            db, cam1.id, [AttendanceObservation(employee_id=emp.id, track_id=1, confidence=0.90)],
            settings, now=t0, local_now_override=t0_loc, exit_gate_configured=True,
        )
        process_attendance_observations(
            db, cam1.id, [], settings,
            now=t0 + timedelta(seconds=30),
            local_now_override=t0_loc + timedelta(seconds=30),
            exit_gate_configured=True,
            inner_room_emp_ids=[emp.id],
        )

        # 5 minutes later: Camera 2 (no entry_exit gate!) AND camera_id=0 idle heartbeat tick!
        t_5m = t0 + timedelta(minutes=5)
        t_5m_loc = t0_loc + timedelta(minutes=5)
        process_attendance_observations(
            db, cam2.id, [], settings, now=t_5m, local_now_override=t_5m_loc, exit_gate_configured=False,
        )
        process_attendance_observations(
            db, 0, [], settings, now=t_5m + timedelta(seconds=10), local_now_override=t_5m_loc + timedelta(seconds=10), exit_gate_configured=False,
        )

        log = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp.id).first()
        assert log is not None
        assert log.is_currently_present is True, "Cross-camera or camera_id=0 heartbeat clocked out INNER_DOOR employee!"
        assert log.last_departure_route == "INNER_DOOR"
    finally:
        db.close()


def test_phone_disconnect_split_no_45min_inflation_and_anon_promotion(tmp_path: Path):
    """A 45-minute disconnect MUST split sessions (0 inflation), anonymous tid->emp handoff keeps duration, and alert header is dynamic."""
    from app.models import Employee, PhoneUsageSession
    from app.rule_engine import process_phone_usage_sessions
    from app.telegram_notifier import format_telegram_alert

    _, db, settings, cam1, _ = _make_isolated_db(tmp_path)
    try:
        settings.phone_session_merge_seconds = 15.0
        settings.phone_alert_minutes = 3.0
        emp = Employee(name="Parul", role="employee", shift_start_time="10:00", shift_end_time="19:00")
        db.add(emp)
        db.commit()

        t0 = datetime(2027, 1, 2, 8, 0, 0)
        # 1. Anonymous track #7 starts using phone for 10s, then face-locks to Parul at t+12s
        process_phone_usage_sessions(
            db, cam1.id, [{"track_id": 7, "employee_id": None, "name": "Visitor 1", "on_phone": True}],
            settings, now=t0, local_now_override=t0 + timedelta(hours=5, minutes=30),
        )
        process_phone_usage_sessions(
            db, cam1.id, [{"track_id": 7, "employee_id": None, "name": "Visitor 1", "on_phone": True}],
            settings, now=t0 + timedelta(seconds=10), local_now_override=t0 + timedelta(hours=5, minutes=30, seconds=10),
        )
        process_phone_usage_sessions(
            db, cam1.id, [{"track_id": 7, "employee_id": emp.id, "name": "Parul", "on_phone": True}],
            settings, now=t0 + timedelta(seconds=12), local_now_override=t0 + timedelta(hours=5, minutes=30, seconds=12),
        )
        rows_1 = db.query(PhoneUsageSession).all()
        assert len(rows_1) == 1
        assert rows_1[0].employee_id == emp.id
        assert rows_1[0].person_key == f"emp:{emp.id}"
        assert abs(rows_1[0].duration_seconds - 12.0) < 0.5

        # 2. Vision Engine disconnects for 45 minutes while session was is_active=True, then reconnects on phone!
        t_45m = t0 + timedelta(minutes=45, seconds=12)
        alerts_45m = process_phone_usage_sessions(
            db, cam1.id, [{"track_id": 7, "employee_id": emp.id, "name": "Parul", "on_phone": True}],
            settings, now=t_45m, local_now_override=t_45m + timedelta(hours=5, minutes=30),
        )
        assert alerts_45m == [], "45m disconnect falsely fired phone usage alert!"
        rows_2 = db.query(PhoneUsageSession).order_by(PhoneUsageSession.started_at.asc()).all()
        assert len(rows_2) == 2
        assert rows_2[0].is_active is False and abs(rows_2[0].duration_seconds - 12.0) < 0.5
        assert rows_2[1].is_active is True and rows_2[1].duration_seconds == 0.0

        # 3. Dynamic phone threshold header
        formatted = format_telegram_alert(
            {"event_type": "PHONE_USAGE_ALERT", "message": "Parul is on phone for 3m."},
            phone_alert_minutes=3.0,
        )
        assert "(3+ min)" in formatted and "(5+ min)" not in formatted
    finally:
        db.close()


def test_post_5pm_restart_does_not_cancel_9pm_report_and_failed_exit_telegram_retries(tmp_path: Path, monkeypatch):
    """Routine restart at 17:30 (or mid-overtime restart) MUST NOT cancel 9PM report; failed exit Telegram MUST retry."""
    import app.shift_summary_scheduler as ss_mod
    from app.models import AttendanceLog, Employee
    from app.shift_summary_scheduler import (
        build_daily_master_report,
        dispatch_due_main_door_away_alerts,
        dispatch_shutdown_daily_report_if_ready,
    )

    _, db, settings, cam1, _ = _make_isolated_db(tmp_path)
    try:
        settings.telegram_enabled = True
        settings.telegram_bot_token = "tok"
        settings.telegram_chat_id = "999"
        settings.daily_report_enabled = True
        settings.daily_report_time = "21:00"
        settings.main_door_away_alert_minutes = 1.0

        emp = Employee(name="Anil", role="employee", shift_start_time="10:00", shift_end_time="18:30")
        db.add(emp)
        db.commit()

        ist = timezone(timedelta(hours=5, minutes=30))
        lt_1000 = datetime(2027, 1, 2, 10, 0, tzinfo=ist)
        lt_1725 = datetime(2027, 1, 2, 17, 25, tzinfo=ist)
        lt_1730 = datetime(2027, 1, 2, 17, 30, tzinfo=ist)
        lt_1845 = datetime(2027, 1, 2, 18, 45, tzinfo=ist)

        def _u(lt):
            return lt.astimezone(timezone.utc).replace(tzinfo=None)

        log = AttendanceLog(
            employee_id=emp.id,
            camera_id=cam1.id,
            date_str="2027-01-02",
            first_seen_at=_u(lt_1000),
            last_seen_at=_u(lt_1725),
            active_session_start=_u(lt_1000),
            accumulated_seconds=0.0,
            is_currently_present=True,
            last_departure_route="",
            status="ON_TIME",
        )
        db.add(log)
        db.commit()

        sent_calls = []
        monkeypatch.setattr(ss_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(ss_mod, "send_telegram_message_sync", lambda tok, cid, txt: (sent_calls.append(txt) or True, "ok"))

        # 1. Routine update/restart at 17:30 (before 18:30 shift end, even if camera_monitors cleared!) -> MUST NOT send!
        assert dispatch_shutdown_daily_report_if_ready(db, camera_monitors={}, now_utc=_u(lt_1730), local_now_override=lt_1730) is False
        assert sent_calls == []

        # 2. Restart at 18:45 while Anil was just seen 2 minutes ago (overtime!) -> MUST NOT send!
        log.last_seen_at = _u(lt_1845 - timedelta(minutes=2))
        db.commit()
        assert dispatch_shutdown_daily_report_if_ready(db, camera_monitors={}, now_utc=_u(lt_1845), local_now_override=lt_1845) is False
        assert sent_calls == []

        # 3. Failed Telegram on MAIN_EXIT MUST NOT set exit_alert_sent=True (so next tick retries and delivers!)
        log.is_currently_present = False
        log.last_departure_route = "MAIN_EXIT"
        log.exit_at = _u(lt_1845)
        log.exit_alert_sent = False
        db.commit()

        fail_state = {"fail": True}
        def _flaky_tg(tok, cid, txt):
            if fail_state["fail"]:
                return False, "network_down"
            sent_calls.append(txt)
            return True, "ok"

        monkeypatch.setattr(ss_mod, "send_telegram_message_sync", _flaky_tg)
        t_check = _u(lt_1845 + timedelta(minutes=2))
        lt_check = lt_1845 + timedelta(minutes=2)
        res_fail = dispatch_due_main_door_away_alerts(db, now_utc=t_check, local_now_override=lt_check, send_telegram=True, camera_monitors={})
        assert res_fail == []
        db.refresh(log)
        assert log.exit_alert_sent is False

        fail_state["fail"] = False
        res_ok = dispatch_due_main_door_away_alerts(db, now_utc=t_check + timedelta(seconds=30), local_now_override=lt_check + timedelta(seconds=30), send_telegram=True, camera_monitors={})
        assert len(res_ok) == 1
        db.refresh(log)
        assert log.exit_alert_sent is True

        # 4. Post-midnight overtime anchored cleanly to report_date_str (not next day!)
        lt_next_0030 = datetime(2027, 1, 3, 0, 30, tzinfo=ist)
        log.last_seen_at = _u(lt_next_0030)
        log.exit_at = _u(lt_next_0030)
        db.commit()
        _, rdata = build_daily_master_report(
            db,
            now_utc=_u(lt_next_0030 + timedelta(minutes=5)),
            local_now_override=lt_next_0030 + timedelta(minutes=5),
            target_date_str="2027-01-02",
        )
        assert rdata["present"][0]["overtime_minutes"] == 360  # 18:30 -> 00:30 = 6h = 360m!
    finally:
        db.close()


def test_telegram_qa_hardening_invalid_date_scope_key_isolation_and_chunking(tmp_path: Path):
    """Verify invalid dates never crash, trailing word-boundary scope gate, non-Gemini key isolation, and 4096-char chunking."""
    from app.telegram_notifier import chunk_telegram_text
    from app.telegram_qa_bot import (
        _read_gemini_key,
        _resolve_query_date,
        is_attendance_domain_query,
    )

    _, db, settings, _, _ = _make_isolated_db(tmp_path)
    try:
        ist = timezone(timedelta(hours=5, minutes=30))
        now_loc = datetime(2027, 1, 2, 16, 0, tzinfo=ist)

        # 1. Invalid calendar dates fall back cleanly without ValueError!
        assert _resolve_query_date("attendance on 2027-02-31", now_loc) == "2027-01-02"
        assert _resolve_query_date("attendance on 99/99/2027", now_loc) == "2027-01-02"
        assert _resolve_query_date("attendance on 2026-12-31", now_loc) == "2026-12-31"

        # 2. Trailing \b scope gate stops false substring hits ("category", "machine", "chocolate")
        assert is_attendance_domain_query("who is in office today?", ["Anil"]) is True
        assert is_attendance_domain_query("tell me about the coffee machine", ["Anil"]) is False
        assert is_attendance_domain_query("which chocolate category is best", ["Anil"]) is False
        assert is_attendance_domain_query("is Anil late today?", ["Anil"]) is True

        # 3. Non-Gemini vlm_api_key must NEVER be leaked as Gemini API key!
        settings.vlm_backend = "openai_compatible"
        settings.vlm_api_key = "sk-openai-secret-key"
        old_env = os.environ.pop("GEMINI_API_KEY", None)
        old_env2 = os.environ.pop("GOOGLE_API_KEY", None)
        try:
            assert _read_gemini_key(settings) != "sk-openai-secret-key"
            settings.vlm_backend = "gemini_api"
            settings.vlm_api_key = "AIza-test-gemini-key"
            assert _read_gemini_key(settings) == "AIza-test-gemini-key"
        finally:
            if old_env is not None:
                os.environ["GEMINI_API_KEY"] = old_env
            if old_env2 is not None:
                os.environ["GOOGLE_API_KEY"] = old_env2

        # 4. Telegram 4096-char message chunking preserves all lines without exceeding limit
        long_msg = "\n".join(f"• Employee {i}: Worked 10:00 – 19:00 (9h) | On Time" for i in range(120))
        assert len(long_msg) > 4096
        chunks = chunk_telegram_text(long_msg, max_len=4096)
        assert len(chunks) >= 2
        assert all(len(c) <= 4096 for c in chunks)
        assert "\n".join(chunks) == long_msg
    finally:
        db.close()
