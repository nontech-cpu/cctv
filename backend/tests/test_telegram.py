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
