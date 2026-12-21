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
