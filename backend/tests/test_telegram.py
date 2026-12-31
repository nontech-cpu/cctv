"""Unit tests for Telegram chat auto-detection and actionable 'chat not found' error hints."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.telegram_notifier import detect_telegram_chats_sync, send_telegram_message_sync  # noqa: E402


class _MockResp:
    def __init__(self, payload: dict):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_detect_telegram_chats_and_bot_username():
    def _fake_urlopen(req, timeout=6.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/getMe"):
            return _MockResp({"ok": True, "result": {"username": "MyOfficeCCTVBot"}})
        return _MockResp(
            {
                "ok": True,
                "result": [
                    {
                        "message": {
                            "chat": {"id": 7284786622, "first_name": "Neerav", "type": "private"}
                        }
                    }
                ],
            }
        )

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ok, res = detect_telegram_chats_sync("123:ABC")
    assert ok is True
    assert res["bot_username"] == "MyOfficeCCTVBot"
    assert res["chats"] == [{"id": "7284786622", "title": "Neerav", "type": "private"}]


def test_send_telegram_chat_not_found_includes_start_hint():
    def _fake_urlopen(req, timeout=6.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/sendMessage"):
            err_body = json.dumps({"ok": False, "description": "Bad Request: chat not found"}).encode("utf-8")
            raise urllib.error.HTTPError(url, 400, "Bad Request", None, io.BytesIO(err_body))
        return _MockResp({"ok": True, "result": {"username": "MyOfficeCCTVBot"}})

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ok, msg = send_telegram_message_sync("123:ABC", "7284786622", "hello")
    assert ok is False
    assert "@MyOfficeCCTVBot" in msg
    assert "/start" in msg


def test_send_telegram_photo_sync_and_door_alert_types():
    from app.telegram_notifier import (
        format_telegram_alert,
        send_telegram_photo_sync,
        should_dispatch_telegram,
    )

    assert should_dispatch_telegram("EMPLOYEE_ARRIVED", attendance_only=True) is True
    assert should_dispatch_telegram("EMPLOYEE_DEPARTED", attendance_only=True) is True
    assert should_dispatch_telegram("EMPLOYEE_RETURNED", attendance_only=True) is True
    assert "Main Door" in format_telegram_alert(
        {"event_type": "EMPLOYEE_DEPARTED", "message": "Pari exited via Main Door at 19:22 (session: 2h 10m)."}
    )
    assert "Main Door" in format_telegram_alert(
        {"event_type": "EMPLOYEE_RETURNED", "message": "Pari returned via Main Door at 19:28 (away 6m)."}
    )

    captured_urls: list[str] = []

    def _fake_urlopen(req, timeout=8.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        captured_urls.append(url)
        return _MockResp({"ok": True, "result": {"message_id": 42}})

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        ok, info = send_telegram_photo_sync(
            "123:ABC", "7284786622", b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9", "🚪 Pari exited at 19:22"
        )
    assert ok is True and "message" in info.lower()
    assert all(u.endswith("/sendMessage") for u in captured_urls)
    assert not any(u.endswith("/sendPhoto") for u in captured_urls)


def test_dispatch_telegram_alerts_text_only_no_screenshot(monkeypatch):
    from types import SimpleNamespace
    from app.telegram_notifier import dispatch_telegram_alerts_async

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "")
    settings = SimpleNamespace(
        telegram_enabled=True,
        telegram_bot_token="123:ABC",
        telegram_chat_id="7284786622",
        telegram_attendance_only=True,
        telegram_phone_alerts=True,
    )
    sent_urls: list[str] = []

    def _fake_urlopen(req, timeout=6.0):
        sent_urls.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _MockResp({"ok": True, "result": {"message_id": 99}})

    alerts = [
        {"event_type": "EMPLOYEE_ARRIVED", "camera_id": 1, "message": "Pari reached office at 10:02 (ON TIME)."},
        {"event_type": "EMPLOYEE_DEPARTED", "camera_id": 1, "message": "Pari exited via Main Door at 19:22."},
    ]
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        cnt = dispatch_telegram_alerts_async(
            alerts, settings, snapshot_lookup=lambda _cid: b"\xff\xd8\xff\xe0FAKE\xff\xd9"
        )
        assert cnt == 2
        import time as _t
        for _ in range(25):
            if len(sent_urls) >= 2:
                break
            _t.sleep(0.02)
    assert len(sent_urls) == 2
    assert all(u.endswith("/sendMessage") for u in sent_urls)
    assert not any(u.endswith("/sendPhoto") for u in sent_urls)


def test_telegram_qa_bot_real_time_attendance_and_strict_out_of_scope_refusal(tmp_path):
    """Verify real-time Telegram Q&A answers Hinglish/English attendance queries accurately & rejects all unrelated queries."""
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.database import Base
    from app.models import AttendanceLog, Camera, Employee, PhoneUsageSession, SystemSettings
    from app.telegram_qa_bot import OUT_OF_SCOPE_REPLY, answer_telegram_attendance_query

    eng = create_engine(f"sqlite:///{(tmp_path / 'qa_test.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    db = sessionmaker(bind=eng)()
    try:
        db.add(SystemSettings(id=1))
        cam = Camera(name="cp plus", source="0", location="office", enabled=True)
        db.add(cam)
        db.flush()
        emp_parul = Employee(name="Parul", role="employee", shift_start_time="10:00", shift_end_time="18:00")
        emp_anil = Employee(name="Anil", role="employee", shift_start_time="10:00", shift_end_time="18:00")
        emp_dev = Employee(name="Dev", role="employee", shift_start_time="10:00", shift_end_time="18:00")
        db.add_all([emp_parul, emp_anil, emp_dev])
        db.flush()

        ist = timezone(timedelta(hours=5, minutes=30))
        t_in_local = datetime(2026, 12, 31, 10, 5, 0, tzinfo=ist)
        t_now_local = datetime(2026, 12, 31, 16, 56, 0, tzinfo=ist)
        t_in_utc = t_in_local.astimezone(timezone.utc).replace(tzinfo=None)
        t_now_utc = t_now_local.astimezone(timezone.utc).replace(tzinfo=None)

        db.add(
            AttendanceLog(
                employee_id=emp_parul.id,
                date_str="2026-12-31",
                camera_id=cam.id,
                first_seen_at=t_in_utc,
                last_seen_at=t_now_utc,
                active_session_start=t_in_utc,
                is_currently_present=True,
                status="ON_TIME",
                late_minutes=0,
                current_activity="Laptop Work",
            )
        )
        db.add(
            AttendanceLog(
                employee_id=emp_anil.id,
                date_str="2026-12-31",
                camera_id=cam.id,
                first_seen_at=t_in_utc + timedelta(minutes=25),
                last_seen_at=t_now_utc - timedelta(minutes=20),
                active_session_start=t_in_utc + timedelta(minutes=25),
                exit_at=t_now_utc - timedelta(minutes=20),
                accumulated_seconds=22000.0,
                is_currently_present=False,
                last_departure_route="MAIN_EXIT",
                status="LATE",
                late_minutes=30,
            )
        )
        db.add(
            PhoneUsageSession(
                employee_id=emp_parul.id,
                person_key=f"emp:{emp_parul.id}",
                person_name="Parul",
                camera_id=cam.id,
                date_str="2026-12-31",
                started_at=t_in_utc + timedelta(hours=2),
                last_phone_at=t_in_utc + timedelta(hours=2, minutes=14),
                ended_at=t_in_utc + timedelta(hours=2, minutes=14),
                duration_seconds=840.0,
            )
        )
        db.commit()

        monitors = {
            cam.id: {
                "timestamp": t_now_utc.isoformat(),
                "persons": [{"employee_id": emp_parul.id, "activity": "Laptop Work", "on_phone": False, "phone_seconds": 840.0}],
            }
        }

        # 1. Exact user typo query: "attndnc kya h"
        ans_att = answer_telegram_attendance_query(db, "attndnc kya h", camera_monitors=monitors, now_utc=t_now_utc, local_now_override=t_now_local, use_gemini=False)
        assert "Present (2/3)" in ans_att and "Parul" in ans_att and "Anil" in ans_att and "Dev" in ans_att

        # 2. Employee-specific live query
        ans_parul = answer_telegram_attendance_query(db, "parul abhi office me h kya", camera_monitors=monitors, now_utc=t_now_utc, local_now_override=t_now_local, use_gemini=False)
        assert "Parul" in ans_parul and "Live on Camera" in ans_parul and "Laptop Work" in ans_parul

        # 3. Absent query
        ans_abs = answer_telegram_attendance_query(db, "kaun absent hai aaj", camera_monitors=monitors, now_utc=t_now_utc, local_now_override=t_now_local, use_gemini=False)
        assert "Dev" in ans_abs and "Parul" not in ans_abs

        # 4. Phone usage query
        ans_ph = answer_telegram_attendance_query(db, "kisne sabse jyada phone chalaya", camera_monitors=monitors, now_utc=t_now_utc, local_now_override=t_now_local, use_gemini=False)
        assert "Parul" in ans_ph and "14m" in ans_ph

        # 5. Strict out-of-scope rejection (MUST reply exact sorry sentence!)
        for bad_q in (
            "who is the prime minister of india",
            "write python code for sorting",
            "aaj ka mausam kaisa hai",
            "tell me a joke",
            "bitcoin price today",
            "chai kaise banate hai",
        ):
            assert answer_telegram_attendance_query(db, bad_q, camera_monitors=monitors, now_utc=t_now_utc, local_now_override=t_now_local, use_gemini=False) == OUT_OF_SCOPE_REPLY
    finally:
        db.close()
