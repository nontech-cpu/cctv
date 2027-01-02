"""Tests for persistent phone sessions, 5-min Telegram alerts, daily dwell enrichment, and shift-end summaries."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import Base
from app.models import AttendanceLog, Camera, Employee, PhoneUsageSession, SystemSettings
from app.rule_engine import enrich_monitor_summary_from_db, process_phone_usage_sessions
from app.shift_summary_scheduler import evaluate_shift_summaries
from app.telegram_notifier import should_dispatch_telegram


def _make_db(tmp_path: Path):
    db_file = tmp_path / "test_shift.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    cam = Camera(id=1, name="Office Cam", source="0", location="Main", enabled=True)
    settings = SystemSettings(
        id=1,
        telegram_enabled=True,
        telegram_bot_token="tok",
        telegram_chat_id="123",
        telegram_attendance_only=True,
        telegram_phone_alerts=True,
        phone_alert_enabled=True,
        phone_alert_minutes=5.0,
        phone_session_merge_seconds=60.0,
        shift_summary_enabled=True,
        shift_summary_absent_minutes=10.0,
    )
    db.add_all([cam, settings])
    db.commit()
    return engine, db, settings


def test_phone_session_merge_and_5min_alert_once(tmp_path: Path):
    _, db, settings = _make_db(tmp_path)
    emp = Employee(name="Mitali", role="employee", shift_start_time="10:00", shift_end_time="19:00")
    db.add(emp)
    db.commit()

    t0 = datetime(2026, 12, 21, 8, 0, 0)
    # t=0: phone starts
    alerts0 = process_phone_usage_sessions(
        db,
        1,
        [{"track_id": 11, "employee_id": emp.id, "name": "Mitali", "on_phone": True, "phone_evidence": "box_in_hand"}],
        settings,
        now=t0,
        local_now_override=t0 + timedelta(hours=5, minutes=30),
    )
    assert alerts0 == []

    # Brief 30s drop (inside 60s merge grace) -> MUST keep same session alive!
    t_drop = t0 + timedelta(seconds=30)
    process_phone_usage_sessions(
        db,
        1,
        [{"track_id": 11, "employee_id": emp.id, "name": "Mitali", "on_phone": False}],
        settings,
        now=t_drop,
        local_now_override=t_drop + timedelta(hours=5, minutes=30),
    )
    t_back = t0 + timedelta(seconds=50)
    process_phone_usage_sessions(
        db,
        1,
        [{"track_id": 12, "employee_id": emp.id, "name": "Mitali", "on_phone": True, "phone_evidence": "vlm"}],
        settings,
        now=t_back,
        local_now_override=t_back + timedelta(hours=5, minutes=30),
    )
    assert db.query(PhoneUsageSession).count() == 1

    # Stream periodic on-phone telemetry every 30s (within merge_sec=60s) up to 5m 10s of active usage
    # -> fires EXACTLY ONE PHONE_USAGE_ALERT (allowed even when attendance_only=True!)
    alerts_5m = []
    for sec in range(80, 380, 30):
        t_tick = t0 + timedelta(seconds=sec)
        alerts_5m.extend(
            process_phone_usage_sessions(
                db,
                1,
                [{"track_id": 12, "employee_id": emp.id, "name": "Mitali", "on_phone": True}],
                settings,
                now=t_tick,
                local_now_override=t_tick + timedelta(hours=5, minutes=30),
            )
        )
    t_5m = t0 + timedelta(seconds=350)
    assert len(alerts_5m) == 1
    assert alerts_5m[0].event_type == "PHONE_USAGE_ALERT"
    assert "Mitali" in alerts_5m[0].message
    assert should_dispatch_telegram("PHONE_USAGE_ALERT", attendance_only=True, phone_alerts_enabled=True) is True
    assert should_dispatch_telegram("CALLING_WAITER", attendance_only=True, phone_alerts_enabled=True) is False

    # Next frame still on phone -> NO duplicate alert!
    alerts_dup = process_phone_usage_sessions(
        db,
        1,
        [{"track_id": 12, "employee_id": emp.id, "name": "Mitali", "on_phone": True}],
        settings,
        now=t_5m + timedelta(seconds=15),
        local_now_override=t_5m + timedelta(hours=5, minutes=30, seconds=15),
    )
    assert alerts_dup == []


def test_enrich_monitor_keeps_true_daily_dwell_across_track_reset(tmp_path: Path):
    _, db, settings = _make_db(tmp_path)
    emp = Employee(name="Deepak", role="employee", shift_start_time="10:00", shift_end_time="19:00")
    db.add(emp)
    db.commit()

    first_utc = datetime(2026, 12, 21, 5, 30, 0)  # 11:00 AM IST
    now_utc = datetime(2026, 12, 21, 8, 30, 0)    # 2:00 PM IST (3 hours later!)
    att = AttendanceLog(
        employee_id=emp.id,
        date_str="2026-12-21",
        camera_id=1,
        first_seen_at=first_utc,
        last_seen_at=now_utc,
        active_session_start=first_utc,
        is_currently_present=True,
    )
    sess = PhoneUsageSession(
        employee_id=emp.id,
        person_key=f"emp:{emp.id}",
        person_name="Deepak",
        date_str="2026-12-21",
        camera_id=1,
        started_at=datetime(2026, 12, 21, 7, 50, 0),
        last_phone_at=datetime(2026, 12, 21, 7, 55, 0),
        ended_at=datetime(2026, 12, 21, 7, 55, 0),
        duration_seconds=300.0,
        is_active=False,
    )
    db.add_all([att, sess])
    db.commit()

    # Vision Engine track ID reset -> ephemeral dwell_seconds says only 242s (4m 2s)
    mon = {
        "camera_id": 1,
        "persons": [
            {
                "track_id": 99,
                "employee_id": emp.id,
                "name": "Deepak",
                "on_phone": False,
                "dwell_seconds": 242.0,
                "phone_seconds": 0.0,
                "activity": "Laptop Work",
            }
        ],
    }
    enriched = enrich_monitor_summary_from_db(
        db,
        1,
        mon,
        now=now_utc,
        local_now_override=datetime(2026, 12, 21, 14, 0, 0),
    )
    p = enriched["persons"][0]
    assert p["total_day_dwell_seconds"] == 10800.0
    assert p["dwell_seconds"] == 10800.0
    assert p["phone_seconds"] == 300.0
    assert len(p["recent_phone_sessions"]) == 1


def test_per_employee_shift_end_summary_zero_false_alerts(tmp_path: Path):
    _, db, settings = _make_db(tmp_path)
    # Devender: 11:00 - 18:00 (last seen 17:59 IST after sitting inside inner door)
    dev = Employee(name="Devender", role="employee", shift_start_time="11:00", shift_end_time="18:00")
    # Pari: 10:00 - 19:00 (still visible at 19:05 IST!)
    pari = Employee(name="Pari", role="employee", shift_start_time="10:00", shift_end_time="19:00")
    # Rohan: 10:00 - 19:00 (last seen 18:58 IST, absent at 19:10 IST)
    rohan = Employee(name="Rohan", role="employee", shift_start_time="10:00", shift_end_time="19:00")
    db.add_all([dev, pari, rohan])
    db.commit()

    def _ist_to_utc(h: int, m: int) -> datetime:
        return datetime(2026, 12, 21, h, m, 0) - timedelta(hours=5, minutes=30)

    db.add_all([
        AttendanceLog(
            employee_id=dev.id,
            date_str="2026-12-21",
            camera_id=1,
            first_seen_at=_ist_to_utc(11, 0),
            last_seen_at=_ist_to_utc(17, 59),
            active_session_start=_ist_to_utc(11, 0),
            is_currently_present=True,  # inner door keeps True internally!
        ),
        AttendanceLog(
            employee_id=pari.id,
            date_str="2026-12-21",
            camera_id=1,
            first_seen_at=_ist_to_utc(10, 0),
            last_seen_at=_ist_to_utc(19, 10),
            active_session_start=_ist_to_utc(10, 0),
            is_currently_present=True,
        ),
        AttendanceLog(
            employee_id=rohan.id,
            date_str="2026-12-21",
            camera_id=1,
            first_seen_at=_ist_to_utc(10, 0),
            last_seen_at=_ist_to_utc(18, 58),
            active_session_start=_ist_to_utc(10, 0),
            is_currently_present=False,
        ),
    ])
    db.commit()

    # Check 1: At 18:05 IST -> Devender is past 18:00 shift end, BUT only 6m absent (<10m buffer). NONE ready!
    _, ready_1805 = evaluate_shift_summaries(
        db,
        settings,
        camera_monitors={},
        now_utc=_ist_to_utc(18, 5),
        local_now_override=datetime(2026, 12, 21, 18, 5, 0),
    )
    assert ready_1805 == []

    # Check 2: At 18:10 IST -> Devender IS ready; Pari & Rohan are still waiting_shift_end (19:00)!
    items_1810, ready_1810 = evaluate_shift_summaries(
        db,
        settings,
        camera_monitors={},
        now_utc=_ist_to_utc(18, 10),
        local_now_override=datetime(2026, 12, 21, 18, 10, 0),
        mark_sent=True,
    )
    assert [eid for eid, _ in ready_1810] == [dev.id]
    assert "Devender" in ready_1810[0][1]
    assert "11:00" in ready_1810[0][1]
    assert "17:59" in ready_1810[0][1]
    by_name = {i["employee_name"]: i["status"] for i in items_1810}
    assert by_name["Pari"] == "waiting_shift_end"
    assert by_name["Rohan"] == "waiting_shift_end"

    # Check 3: At 19:12 IST, Pari is LIVE on camera (working late!) -> ONLY Rohan fires; Devender already_sent!
    live_monitors = {
        1: {
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "persons": [{"employee_id": pari.id, "track_id": 2, "name": "Pari"}],
        }
    }
    items_1912, ready_1912 = evaluate_shift_summaries(
        db,
        settings,
        camera_monitors=live_monitors,
        now_utc=_ist_to_utc(19, 12),
        local_now_override=datetime(2026, 12, 21, 19, 12, 0),
    )
    assert [eid for eid, _ in ready_1912] == [rohan.id]
    by_name_19 = {i["employee_name"]: i["status"] for i in items_1912}
    assert by_name_19["Devender"] == "already_sent"
    assert by_name_19["Pari"] == "still_present"
    assert by_name_19["Rohan"] == "ready"


def test_sqlite_wal_mode_enabled():
    os.environ.setdefault("DATABASE_URL", "sqlite:///./test_wal_check.db")
    from app.database import _build_engine

    eng = _build_engine()
    try:
        with eng.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        assert str(mode).lower() == "wal"
    finally:
        eng.dispose()
        p = Path("./test_wal_check.db")
        for suffix in ("", "-wal", "-shm"):
            f = Path(str(p) + suffix)
            if f.exists():
                f.unlink()


def test_db_restart_preserves_user_model_and_desk_occupied_exit_grace(tmp_path: Path):
    _, db, settings = _make_db(tmp_path)
    from app.database import init_db
    from app.models import Camera, Zone
    from app.rule_engine import process_attendance_observations
    from app.schemas import AttendanceObservation, ZoneObservation

    # 1. Verify init_db() does NOT reset user-configured model choices on restart
    settings.object_detect_model = "rfdetr-small"
    settings.vlm_backend = "off"
    db.commit()
    init_db()
    db.refresh(settings)
    assert settings.object_detect_model == "rfdetr-small"
    assert settings.vlm_backend == "off"

    # 2. Desk-occupied capped exit grace holds IN at 90s when desk is OCCUPIED & headcount matches,
    #    then cleanly marks OUT after 300s cap (no infinite stuck IN!).
    settings.attendance_exit_grace_seconds = 45.0
    cam = db.query(Camera).first()
    desk = Zone(
        camera_id=cam.id,
        name="Desk 1",
        zone_type="desk",
        points_json="[[0.1,0.1],[0.4,0.1],[0.4,0.4],[0.1,0.4]]",
        state="OCCUPIED",
    )
    emp = Employee(name="Anil", role="employee", gender="male", shift_start_time="10:00", shift_end_time="19:00")
    db.add_all([desk, emp])
    db.commit()
    db.refresh(desk)
    db.refresh(emp)

    t0 = datetime(2026, 12, 22, 6, 0, 0)
    z_occ = [ZoneObservation(zone_id=desk.id, occupied_confirmed=True, occupant_count=1, active_track_ids=[77])]
    process_attendance_observations(
        db,
        cam.id,
        [AttendanceObservation(employee_id=emp.id, track_id=77, confidence=0.88)],
        settings,
        now=t0,
        zone_observations=z_occ,
        active_person_count=1,
    )
    log = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp.id).first()
    assert log is not None and log.last_zone_id == desk.id and log.is_currently_present is True

    # At +90s (> 45s default, < 180s desk-occupied grace) -> stays IN!
    process_attendance_observations(
        db,
        cam.id,
        [],
        settings,
        now=t0 + timedelta(seconds=90),
        zone_observations=z_occ,
        active_person_count=1,
    )
    db.refresh(log)
    assert log.is_currently_present is True

    # At +220s (> 180s cap) -> cleanly exits OUT!
    process_attendance_observations(
        db,
        cam.id,
        [],
        settings,
        now=t0 + timedelta(seconds=220),
        zone_observations=z_occ,
        active_person_count=1,
    )
    db.refresh(log)
    assert log.is_currently_present is False

    # 3. Verify default face_match_threshold=0.37 and custom edits stay preserved across init_db()
    assert abs(float(SystemSettings.face_match_threshold.default.arg) - 0.37) < 0.005
    db.refresh(settings)
    assert abs(float(settings.face_match_threshold) - 0.37) < 0.005
    settings.face_match_threshold = 0.39
    db.commit()
    init_db()
    db.refresh(settings)
    assert abs(float(settings.face_match_threshold) - 0.39) < 0.001


def test_phone_timer_does_not_inflate_across_long_off_phone_flickers(tmp_path: Path):
    """Verify brief 2s flickers separated by 45s of normal work NEVER inflate into 40-50m phone timers."""
    _, db, settings = _make_db(tmp_path)
    emp = Employee(name="Meethanshu", role="employee", shift_start_time="10:00", shift_end_time="19:00")
    db.add(emp)
    db.commit()

    # Even with a generous 60s merge window, 2s flickers separated by 45s off-phone MUST NOT count the 45s idle gaps!
    t0 = datetime(2026, 12, 23, 7, 0, 0)
    for cycle in range(5):
        t_on = t0 + timedelta(seconds=cycle * 47)
        # 2s brief flicker ON
        process_phone_usage_sessions(
            db, 1, [{"track_id": 5, "employee_id": emp.id, "name": "Meethanshu", "on_phone": True}],
            settings, now=t_on, local_now_override=t_on + timedelta(hours=5, minutes=30),
        )
        process_phone_usage_sessions(
            db, 1, [{"track_id": 5, "employee_id": emp.id, "name": "Meethanshu", "on_phone": True}],
            settings, now=t_on + timedelta(seconds=2), local_now_override=t_on + timedelta(hours=5, minutes=30, seconds=2),
        )
        # Off-phone for 45s -> freezes immediately at last_phone_at!
        t_off = t_on + timedelta(seconds=10)
        process_phone_usage_sessions(
            db, 1, [{"track_id": 5, "employee_id": emp.id, "name": "Meethanshu", "on_phone": False}],
            settings, now=t_off, local_now_override=t_off + timedelta(hours=5, minutes=30),
        )

    # Total elapsed wall-clock is ~235s, but actual on-phone time was ~14s (NOT 235s!)
    mon_out = enrich_monitor_summary_from_db(
        db,
        1,
        {"camera_id": 1, "persons": [{"track_id": 5, "employee_id": emp.id, "name": "Meethanshu", "on_phone": False, "dwell_seconds": 60.0, "phone_seconds": 0.0}]},
        now=t0 + timedelta(seconds=235),
        local_now_override=t0 + timedelta(hours=5, minutes=30, seconds=235),
    )
    p = mon_out["persons"][0]
    assert p["phone_seconds"] < 30.0, f"Phone timer inflated across off-phone gaps: {p['phone_seconds']}"
    assert p["current_phone_started_at"] is None
    assert SystemSettings.phone_session_merge_seconds.default.arg == 15.0


def test_inner_door_to_main_exit_timestamp_and_missed_9pm_report_catchup(tmp_path: Path, monkeypatch):
    """Verify INNER_DOOR->MAIN_EXIT updates exit_at to actual exit (17:15), startup sends missed yesterday 9PM report, and evening shutdown flushes."""
    from datetime import timezone
    import app.shift_summary_scheduler as sched_mod
    from app.models import AttendanceLog, Camera, Zone
    from app.rule_engine import process_attendance_observations
    from app.schemas import AttendanceObservation
    from app.shift_summary_scheduler import (
        dispatch_missed_daily_reports,
        dispatch_shutdown_daily_report_if_ready,
    )

    _, db, settings = _make_db(tmp_path)
    settings.telegram_enabled = True
    settings.telegram_bot_token = "DUMMY_TOKEN"
    settings.telegram_chat_id = "1234828592"
    settings.daily_report_enabled = True
    settings.daily_report_time = "21:00"
    settings.daily_report_sent_date = ""
    cam = Camera(name="office", source="0", location="office", enabled=True)
    db.add(cam)
    db.flush()
    db.add(Zone(camera_id=cam.id, name="Main Door", zone_type="entry_exit", points_json="[[0.4,0.05],[0.6,0.05],[0.6,0.35],[0.4,0.35]]"))
    db.add(Zone(camera_id=cam.id, name="Inner Door", zone_type="inner_door", points_json="[[0.05,0.08],[0.2,0.08],[0.2,0.45],[0.05,0.45]]"))
    emp_a = Employee(name="Anil", role="employee", shift_start_time="10:00", shift_end_time="18:00")
    emp_b = Employee(name="Dev", role="employee", shift_start_time="10:00", shift_end_time="18:00")
    db.add_all([emp_a, emp_b])
    db.commit()

    ist = timezone(timedelta(hours=5, minutes=30))
    # 1. Dec 30: Anil arrives 10:00 IST, enters INNER_DOOR at 15:00 IST, then walks straight out MAIN_DOOR at 17:15 IST!
    t_arr_local = datetime(2026, 12, 30, 10, 0, 0, tzinfo=ist)
    t_arr_utc = t_arr_local.astimezone(timezone.utc).replace(tzinfo=None)
    process_attendance_observations(
        db, cam.id, [AttendanceObservation(employee_id=emp_a.id, track_id=1, confidence=0.85)],
        settings, now=t_arr_utc, local_now_override=t_arr_local, exit_gate_configured=True,
    )
    t_in_inner_local = datetime(2026, 12, 30, 15, 0, 0, tzinfo=ist)
    t_in_inner_utc = t_in_inner_local.astimezone(timezone.utc).replace(tzinfo=None)
    process_attendance_observations(
        db, cam.id, [AttendanceObservation(employee_id=emp_a.id, track_id=1, confidence=0.85)],
        settings, now=t_in_inner_utc, local_now_override=t_in_inner_local, exit_gate_configured=True,
    )
    process_attendance_observations(
        db, cam.id, [], settings, now=t_in_inner_utc + timedelta(seconds=30),
        local_now_override=t_in_inner_local + timedelta(seconds=30),
        exit_gate_configured=True, inner_room_emp_ids=[emp_a.id],
    )
    # 17:15 IST: Anil walks fast INNER_DOOR -> MAIN_DOOR!
    t_exit_local = datetime(2026, 12, 30, 17, 15, 0, tzinfo=ist)
    t_exit_utc = t_exit_local.astimezone(timezone.utc).replace(tzinfo=None)
    process_attendance_observations(
        db, cam.id, [], settings, now=t_exit_utc,
        local_now_override=t_exit_local,
        exit_gate_configured=True, departed_via_main_door_emp_ids=[emp_a.id],
    )
    process_attendance_observations(
        db, cam.id, [], settings, now=t_exit_utc + timedelta(seconds=20),
        local_now_override=t_exit_local + timedelta(seconds=20),
        exit_gate_configured=True, departed_via_main_door_emp_ids=[emp_a.id],
    )
    log_a = db.query(AttendanceLog).filter(AttendanceLog.employee_id == emp_a.id, AttendanceLog.date_str == "2026-12-30").first()
    assert log_a is not None and log_a.is_currently_present is False
    assert log_a.last_departure_route == "MAIN_EXIT"
    # Exit time MUST be 17:15 (NOT stale 15:00!) and worked hours ~7h 15m!
    assert abs((log_a.exit_at - t_exit_utc).total_seconds()) <= 5.0
    assert log_a.accumulated_seconds >= 7 * 3600

    # 2. PC was shut down before 21:00 on Dec 30 and turns ON at 10:00 AM on Dec 31 -> MUST deliver Dec 30 report once!
    sent_msgs: list[str] = []
    monkeypatch.setattr(sched_mod, "send_telegram_message_sync", lambda tok, cid, txt: (sent_msgs.append(txt) or True, "ok"))

    t_boot_local = datetime(2026, 12, 31, 10, 0, 0, tzinfo=ist)
    t_boot_utc = t_boot_local.astimezone(timezone.utc).replace(tzinfo=None)
    delivered = dispatch_missed_daily_reports(db, now_utc=t_boot_utc, local_now_override=t_boot_local)
    assert delivered == ["2026-12-30"]
    assert len(sent_msgs) == 1
    assert "2026-12-30" in sent_msgs[0]
    assert "Anil" in sent_msgs[0] and "OUT 17:15" in sent_msgs[0]
    assert "Dev" in sent_msgs[0]  # absent section
    # Second tick MUST NOT double-send Dec 30!
    assert dispatch_missed_daily_reports(db, now_utc=t_boot_utc, local_now_override=t_boot_local) == []

    # 3. Dec 31 evening graceful shutdown at 18:30 (office empty) flushes today's report; stays silent at 14:00 or when staff visible!
    t_arr31_local = datetime(2026, 12, 31, 10, 5, 0, tzinfo=ist)
    t_arr31_utc = t_arr31_local.astimezone(timezone.utc).replace(tzinfo=None)
    process_attendance_observations(
        db, cam.id, [AttendanceObservation(employee_id=emp_b.id, track_id=2, confidence=0.88)],
        settings, now=t_arr31_utc, local_now_override=t_arr31_local, exit_gate_configured=True,
    )
    t_1400 = datetime(2026, 12, 31, 14, 0, 0, tzinfo=ist)
    assert dispatch_shutdown_daily_report_if_ready(db, camera_monitors={}, now_utc=t_1400.astimezone(timezone.utc).replace(tzinfo=None), local_now_override=t_1400) is False
    t_1830 = datetime(2026, 12, 31, 18, 30, 0, tzinfo=ist)
    t_1830_utc = t_1830.astimezone(timezone.utc).replace(tzinfo=None)
    # Still visible on camera -> do NOT flush prematurely!
    assert dispatch_shutdown_daily_report_if_ready(
        db,
        camera_monitors={cam.id: {"timestamp": t_1830_utc.isoformat(), "persons": [{"employee_id": emp_b.id}]}},
        now_utc=t_1830_utc,
        local_now_override=t_1830,
    ) is False
    # Empty office at 18:30 shutdown -> flush cleanly!
    assert dispatch_shutdown_daily_report_if_ready(db, camera_monitors={}, now_utc=t_1830_utc, local_now_override=t_1830) is True
    assert len(sent_msgs) == 2 and "Sent at PC shutdown" in sent_msgs[1] and "Dev" in sent_msgs[1]
    # Idempotent: cannot double-send!
    assert dispatch_shutdown_daily_report_if_ready(db, camera_monitors={}, now_utc=t_1830_utc, local_now_override=t_1830) is False
