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
ATTENDANCE_ALERT_TYPES: frozenset[str] = frozenset(
    {"EMPLOYEE_ARRIVED", "EMPLOYEE_DEPARTED", "EMPLOYEE_RETURNED"}
)
PHONE_ALERT_TYPES: frozenset[str] = frozenset({"PHONE_USAGE_ALERT"})
UNKNOWN_VISITOR_ALERT_TYPES: frozenset[str] = frozenset({"UNKNOWN_VISITOR_ALERT"})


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


def should_dispatch_telegram(
    event_type: str,
    attendance_only: bool,
    phone_alerts_enabled: bool = True,
    unknown_photo_enabled: bool = True,
) -> bool:
    """Return True if an alert event should be forwarded to Telegram."""
    et = (event_type or "").strip().upper()
    if et in UNKNOWN_VISITOR_ALERT_TYPES:
        return bool(unknown_photo_enabled)
    if et in PHONE_ALERT_TYPES:
        return bool(phone_alerts_enabled)
    if attendance_only:
        return et in ATTENDANCE_ALERT_TYPES
    return bool(et)


def format_telegram_alert(alert: dict[str, Any]) -> str:
    """Format a concise, readable 24-hour Telegram message for attendance, door IN/OUT, phone, or floor alerts."""
    et = (alert.get("event_type") or "").strip().upper()
    sev = (alert.get("severity") or "info").strip().lower()
    msg = (alert.get("message") or "").strip()
    zone_name = (alert.get("zone_name") or "").strip()
    if et == "EMPLOYEE_DEPARTED":
        icon = "🚪"
        header = "Office Exit (Main Door)"
    elif et == "EMPLOYEE_RETURNED":
        icon = "🔄"
        header = "Office Return (Main Door)"
    elif et in ATTENDANCE_ALERT_TYPES:
        icon = "⚠️" if sev == "warning" else "✅"
        header = "Office Attendance Alert"
    elif et in PHONE_ALERT_TYPES:
        icon = "📱"
        header = "Phone Usage Alert (5+ min)"
    elif et in UNKNOWN_VISITOR_ALERT_TYPES:
        icon = "🕵️"
        header = "Unknown Person Captured"
    else:
        icon = "🔔"
        header = f"Floor Alert ({zone_name})" if zone_name else "Floor Alert"
    return f"{icon} {header}\n{msg}" if msg else f"{icon} {header}"


def format_shift_summary_message(
    employee_name: str,
    first_seen_str: str,
    last_seen_str: str,
    shift_start_str: str,
    shift_end_str: str,
    span_text: str,
    phone_total_text: str = "",
    phone_sessions_text: str = "",
    overtime_minutes: int = 0,
) -> str:
    """Format a clean per-employee shift-end work summary for Telegram."""
    lines = [
        f"📋 Shift Completed — {employee_name}",
        f"Worked: {first_seen_str} – {last_seen_str} (Shift: {shift_start_str} – {shift_end_str} · Span: {span_text})",
    ]
    if overtime_minutes > 0:
        lines.append(f"Overtime: +{overtime_minutes}m past shift end")
    if phone_total_text:
        extra = f" [{phone_sessions_text}]" if phone_sessions_text else ""
        lines.append(f"📱 Phone: {phone_total_text}{extra}")
    return "\n".join(lines)


def _fetch_bot_username(token: str, timeout: float = 5.0) -> str:
    """Lookup bot @username via Telegram getMe so error hints tell the owner exactly which bot to open."""
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/getMe",
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if data.get("ok"):
                return str((data.get("result") or {}).get("username") or "").strip()
    except Exception:
        pass
    return ""


def detect_telegram_chats_sync(bot_token: str, timeout: float = 6.0) -> tuple[bool, dict[str, Any]]:
    """Query Telegram getMe + getUpdates to discover verified chat IDs that already started this bot."""
    token = (bot_token or "").strip()
    if not token:
        return False, {"detail": "Bot token is required.", "bot_username": "", "chats": []}

    bot_username = _fetch_bot_username(token, timeout=timeout)
    if not bot_username:
        return False, {
            "detail": "Invalid Bot Token (Telegram getMe failed). Please double-check the token from @BotFather.",
            "bot_username": "",
            "chats": [],
        }

    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/getUpdates?limit=50",
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return False, {"detail": f"Could not fetch updates: {exc}", "bot_username": bot_username, "chats": []}

    if not parsed.get("ok"):
        return False, {
            "detail": str(parsed.get("description") or "Telegram rejected getUpdates."),
            "bot_username": bot_username,
            "chats": [],
        }

    chats_by_id: dict[str, dict[str, str]] = {}
    for upd in parsed.get("result") or []:
        for container_key in ("message", "edited_message", "channel_post", "my_chat_member"):
            node = upd.get(container_key)
            if not isinstance(node, dict):
                continue
            chat = node.get("chat") or {}
            if not isinstance(chat, dict) or chat.get("id") is None:
                continue
            cid = str(chat["id"])
            title = str(
                chat.get("title")
                or " ".join(p for p in [str(chat.get("first_name") or ""), str(chat.get("last_name") or "")] if p)
                or chat.get("username")
                or cid
            ).strip()
            chats_by_id[cid] = {
                "id": cid,
                "title": title,
                "type": str(chat.get("type") or "private"),
            }

    chats = list(chats_by_id.values())
    if not chats:
        return True, {
            "detail": (
                f"No chats found yet for @{bot_username}. "
                f"Open Telegram, search @{bot_username}, tap Start (or send /start), then click Detect Chat ID again."
            ),
            "bot_username": bot_username,
            "chats": [],
        }
    return True, {
        "detail": f"Found {len(chats)} chat(s) for @{bot_username}.",
        "bot_username": bot_username,
        "chats": chats,
    }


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
        if exc.code == 400 and "chat not found" in detail.lower():
            bot_un = _fetch_bot_username(token, timeout=4.0)
            if bot_un:
                return (
                    False,
                    f"HTTP 400: chat not found. Open @{bot_un} in Telegram and tap Start (send /start) first — "
                    f"or click 'Detect Chat ID' after messaging @{bot_un}.",
                )
            return (
                False,
                "HTTP 400: chat not found. Open your bot in Telegram and tap Start (/start) first, "
                "or verify the Bot Token & Chat ID (group IDs start with '-' / '-100').",
            )
        return False, f"HTTP {exc.code}: {detail}"
    except Exception as exc:
        return False, str(exc)


def send_telegram_photo_sync(
    bot_token: str,
    chat_id: str,
    jpeg_bytes: bytes,
    caption: str,
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Send an in-RAM JPEG snapshot with caption via Telegram /sendPhoto (zero disk writes)."""
    token = (bot_token or "").strip()
    cid = (chat_id or "").strip()
    if not token or not cid or not jpeg_bytes:
        return send_telegram_message_sync(token, cid, caption, timeout=timeout)

    boundary = "----VisionOpsTelegramPhotoBoundary987654"
    parts: list[bytes] = []
    for field_name, field_val in (("chat_id", cid), ("caption", caption[:1024])):
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                f"{field_val}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="photo"; filename="snapshot.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        + jpeg_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw else {}
            if parsed.get("ok"):
                return True, "Telegram photo delivered."
            return send_telegram_message_sync(token, cid, caption, timeout=timeout)
    except Exception:
        return send_telegram_message_sync(token, cid, caption, timeout=timeout)


def dispatch_telegram_alerts_async(
    alerts: list[dict[str, Any]],
    settings: Any,
    snapshot_lookup: Any = None,
    attach_photo: bool = False,
    attach_photo_types: frozenset[str] | set[str] | None = None,
) -> int:
    """Filter qualifying alerts and send Telegram notifications (photos ONLY for explicit attach_photo_types, e.g. UNKNOWN_VISITOR_ALERT)."""
    if not alerts:
        return 0
    enabled, token, chat_id, attendance_only = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return 0
    phone_alerts_enabled = bool(getattr(settings, "telegram_phone_alerts", True))
    unknown_photo_enabled = bool(getattr(settings, "unknown_face_telegram_enabled", True))
    photo_types = {s.upper() for s in attach_photo_types} if attach_photo_types else set()

    selected = [
        a
        for a in alerts
        if should_dispatch_telegram(
            str(a.get("event_type", "")),
            attendance_only,
            phone_alerts_enabled=phone_alerts_enabled,
            unknown_photo_enabled=unknown_photo_enabled,
        )
    ]
    if not selected:
        return 0

    payloads: list[tuple[str, bytes | None]] = []
    for a in selected:
        text = format_telegram_alert(a)
        et_u = str(a.get("event_type", "")).strip().upper()
        want_photo = attach_photo or (et_u in photo_types)
        photo_bytes: bytes | None = None
        if want_photo and callable(snapshot_lookup) and a.get("camera_id") is not None:
            try:
                photo_bytes = snapshot_lookup(int(a["camera_id"]))
            except Exception:
                photo_bytes = None
        payloads.append((text, photo_bytes))

    def _worker() -> None:
        for text, photo_bytes in payloads:
            if photo_bytes:
                ok, info = send_telegram_photo_sync(token, chat_id, photo_bytes, text)
            else:
                ok, info = send_telegram_message_sync(token, chat_id, text)
            if not ok:
                logger.warning("Telegram delivery failed: %s", info)

    threading.Thread(target=_worker, name="telegram-notifier", daemon=True).start()
    return len(selected)
