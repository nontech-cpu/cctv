"""Asynchronous non-blocking Telegram notification dispatcher (Attendance-focused)."""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.error
import urllib.request
from typing import Any

from app.config import get_settings

logger = logging.getLogger("backend.telegram")

# Strictly attendance-related event types sent when `telegram_attendance_only` is enabled.
ATTENDANCE_ALERT_TYPES: frozenset[str] = frozenset({"EMPLOYEE_ARRIVED"})


def resolve_telegram_config(settings: Any) -> tuple[bool, str, str, bool]:
    """Resolve Telegram config from DB settings with optional `.env` fallback."""
    db_token = (getattr(settings, "telegram_bot_token", "") or "").strip()
    db_chat = (getattr(settings, "telegram_chat_id", "") or "").strip()
    db_enabled = bool(getattr(settings, "telegram_enabled", False))
    attendance_only = bool(getattr(settings, "telegram_attendance_only", True))
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return db_enabled, db_token, db_chat, attendance_only
    cfg = get_settings()
    token = db_token or (cfg.telegram_bot_token or "").strip()
    chat_id = db_chat or (cfg.telegram_chat_id or "").strip()
    enabled = db_enabled or (bool(cfg.telegram_enabled) and bool(token) and bool(chat_id) and not db_token)
    if getattr(settings, "telegram_attendance_only", None) is None:
        attendance_only = bool(cfg.telegram_attendance_only)
    return enabled, token, chat_id, attendance_only


def should_dispatch_telegram(event_type: str, attendance_only: bool) -> bool:
    """Return True if an alert event should be forwarded to Telegram."""
    et = (event_type or "").strip().upper()
    if attendance_only:
        return et in ATTENDANCE_ALERT_TYPES
    return bool(et)


def format_telegram_alert(alert: dict[str, Any]) -> str:
    """Format a concise, readable Telegram message for an attendance or floor alert."""
    et = (alert.get("event_type") or "").strip().upper()
    sev = (alert.get("severity") or "info").strip().lower()
    msg = (alert.get("message") or "").strip()
    zone_name = (alert.get("zone_name") or "").strip()
    if et in ATTENDANCE_ALERT_TYPES:
        icon = "⚠️" if sev == "warning" else "✅"
        header = "Office Attendance Alert"
    else:
        icon = "🔔"
        header = f"Floor Alert ({zone_name})" if zone_name else "Floor Alert"
    return f"{icon} {header}\n{msg}" if msg else f"{icon} {header}"


def send_telegram_message_sync(
    bot_token: str,
    chat_id: str,
    text: str,
    timeout: float = 6.0,
) -> tuple[bool, str]:
    """Send a Telegram Bot API message synchronously with structured error handling."""
    token = (bot_token or "").strip()
    cid = (chat_id or "").strip()
    if not token or not cid:
        return False, "Bot token and chat ID are required."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": cid, "text": text}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw else {}
            if parsed.get("ok"):
                return True, "Telegram message delivered."
            return False, str(parsed.get("description") or "Telegram API rejected request.")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            detail_json = json.loads(detail)
            detail = str(detail_json.get("description") or detail)
        except Exception:
            pass
        return False, f"HTTP {exc.code}: {detail}"
    except Exception as exc:
        return False, str(exc)


def dispatch_telegram_alerts_async(alerts: list[dict[str, Any]], settings: Any) -> int:
    """Filter qualifying alerts and send them to Telegram in a daemon thread (zero request stall)."""
    if not alerts:
        return 0
    enabled, token, chat_id, attendance_only = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return 0

    selected = [
        a for a in alerts if should_dispatch_telegram(str(a.get("event_type", "")), attendance_only)
    ]
    if not selected:
        return 0

    messages = [format_telegram_alert(a) for a in selected]

    def _worker() -> None:
        for text in messages:
            ok, info = send_telegram_message_sync(token, chat_id, text)
            if not ok:
                logger.warning("Telegram delivery failed: %s", info)

    threading.Thread(target=_worker, name="telegram-notifier", daemon=True).start()
    return len(selected)
