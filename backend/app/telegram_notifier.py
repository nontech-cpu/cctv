"""Asynchronous non-blocking Telegram notification dispatcher (Attendance-focused)."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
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


def format_telegram_alert(alert: dict[str, Any], phone_alert_minutes: Optional[float] = None) -> str:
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
        if phone_alert_minutes is not None and float(phone_alert_minutes) > 0:
            pm = float(phone_alert_minutes)
            pm_txt = f"{int(pm)}" if abs(pm - round(pm)) < 0.05 else f"{pm:.1f}"
            header = f"Phone Usage Alert ({pm_txt}+ min)"
        else:
            header = "Phone Usage Alert"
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


# Shared serialization lock & seen-chat cache preventing HTTP 409 Conflict between
# run_telegram_qa_loop long-polling and Detect Chat ID button!
TELEGRAM_GETUPDATES_LOCK = threading.Lock()
_SEEN_CHATS_LOCK = threading.Lock()
_SEEN_CHATS_BY_TOKEN: dict[str, dict[str, dict[str, str]]] = {}


def record_seen_telegram_chats(bot_token: str, updates: list[dict[str, Any]]) -> None:
    """Cache chat metadata observed by background getUpdates polling so Detect Chat ID never misses /start."""
    token = (bot_token or "").strip()
    if not token or not updates:
        return
    extracted: dict[str, dict[str, str]] = {}
    for upd in updates:
        if not isinstance(upd, dict):
            continue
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
            extracted[cid] = {
                "id": cid,
                "title": title,
                "type": str(chat.get("type") or "private"),
            }
    if extracted:
        with _SEEN_CHATS_LOCK:
            bucket = _SEEN_CHATS_BY_TOKEN.setdefault(token, {})
            bucket.update(extracted)


def chunk_telegram_text(text: str, max_len: int = 3950) -> list[str]:
    """Split long Telegram texts cleanly on line boundaries so >4096 char reports never fail with HTTP 400."""
    raw = str(text or "")
    if len(raw) <= max_len:
        return [raw]
    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    for line in raw.splitlines():
        if len(line) > max_len:
            if cur_lines:
                chunks.append("\n".join(cur_lines))
                cur_lines = []
                cur_len = 0
            for start in range(0, len(line), max_len):
                chunks.append(line[start : start + max_len])
            continue
        add_len = len(line) + (1 if cur_lines else 0)
        if cur_lines and (cur_len + add_len) > max_len:
            chunks.append("\n".join(cur_lines))
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len += add_len
    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks or [raw[:max_len]]


def detect_telegram_chats_sync(bot_token: str, timeout: float = 6.0) -> tuple[bool, dict[str, Any]]:
    """Query Telegram getMe + getUpdates (serialized with QA poller + merged with seen cache) to discover chat IDs."""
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

    with _SEEN_CHATS_LOCK:
        chats_by_id: dict[str, dict[str, str]] = {
            k: dict(v) for k, v in (_SEEN_CHATS_BY_TOKEN.get(token) or {}).items()
        }

    # Acquire lock non-blockingly / with short timeout so we NEVER collide with an active 20s QA long-poll (HTTP 409)
    acquired = TELEGRAM_GETUPDATES_LOCK.acquire(timeout=2.5)
    parsed: dict[str, Any] = {}
    fetch_err: Optional[str] = None
    if acquired:
        try:
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{token}/getUpdates?limit=50&timeout=0",
                headers={"Accept": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            fetch_err = str(exc)
        finally:
            TELEGRAM_GETUPDATES_LOCK.release()

    if parsed.get("ok"):
        updates = list(parsed.get("result") or [])
        record_seen_telegram_chats(token, updates)
        with _SEEN_CHATS_LOCK:
            chats_by_id = {k: dict(v) for k, v in (_SEEN_CHATS_BY_TOKEN.get(token) or {}).items()}
    elif not chats_by_id and fetch_err:
        return False, {"detail": f"Could not fetch updates: {fetch_err}", "bot_username": bot_username, "chats": []}
    elif not chats_by_id and parsed and not parsed.get("ok"):
        return False, {
            "detail": str(parsed.get("description") or "Telegram rejected getUpdates."),
            "bot_username": bot_username,
            "chats": [],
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


def parse_telegram_chat_ids(chat_id_str: str) -> list[str]:
    """Parse one or more comma/semicolon/whitespace-separated Telegram chat IDs while preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;\s]+", (chat_id_str or "").strip()):
        cid = part.strip()
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def send_telegram_message_sync(
    bot_token: str,
    chat_id: str,
    text: str,
    timeout: float = 6.0,
) -> tuple[bool, str]:
    """Send a Telegram Bot API message synchronously to one or more comma-separated chat IDs."""
    token = (bot_token or "").strip()
    chat_ids = parse_telegram_chat_ids(chat_id)
    if not token or not chat_ids:
        return False, "Bot token and chat ID are required."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = chunk_telegram_text(text, max_len=3950)
    delivered = 0
    errors: list[str] = []
    for cid in chat_ids:
        chat_ok = True
        for chunk in chunks:
            body = json.dumps({"chat_id": cid, "text": chunk}).encode("utf-8")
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
                    if not parsed.get("ok"):
                        errors.append(f"{cid}: {parsed.get('description') or 'rejected'}")
                        chat_ok = False
                        break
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
                        errors.append(
                            f"{cid}: chat not found (open @{bot_un} in Telegram and tap /start)"
                        )
                    else:
                        errors.append(f"{cid}: HTTP 400 chat not found (tap /start on bot)")
                else:
                    errors.append(f"{cid}: HTTP {exc.code}: {detail}")
                chat_ok = False
                break
            except Exception as exc:
                errors.append(f"{cid}: {exc}")
                chat_ok = False
                break
        if chat_ok:
            delivered += 1

    if delivered > 0:
        if errors:
            return True, f"Delivered to {delivered}/{len(chat_ids)} chat(s); errors: {'; '.join(errors)}"
        return True, f"Telegram message delivered ({delivered} chat)."
    return False, "; ".join(errors) if errors else "Telegram delivery failed."


def send_telegram_photo_sync(
    bot_token: str,
    chat_id: str,
    jpeg_bytes: bytes,
    caption: str,
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Text-only guard: photo/screenshot sending is permanently disabled; always delivers text caption only."""
    del jpeg_bytes
    return send_telegram_message_sync(bot_token, chat_id, caption, timeout=timeout)


def backfill_today_alerts_to_chat_sync(
    db: Any,
    settings: Any,
    target_chat_id: str,
    local_now_override: datetime | None = None,
) -> tuple[bool, str, int]:
    """Send a clean chronological digest of all today's previous notifications to target_chat_id."""
    from app.models import AlertEvent

    enabled, token, _, _ = resolve_telegram_config(settings)
    if not enabled or not token or not (target_chat_id or "").strip():
        return False, "Telegram bot token or target chat ID missing.", 0

    local_now = local_now_override or datetime.now().astimezone()
    start_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    start_utc = start_local.astimezone(timezone.utc).replace(tzinfo=None)
    today_str = local_now.strftime("%Y-%m-%d")

    relevant_types = sorted(ATTENDANCE_ALERT_TYPES | PHONE_ALERT_TYPES | UNKNOWN_VISITOR_ALERT_TYPES)
    rows = (
        db.query(AlertEvent)
        .filter(
            AlertEvent.created_at >= start_utc,
            AlertEvent.event_type.in_(relevant_types),
        )
        .order_by(AlertEvent.created_at.asc())
        .all()
    )
    if not rows:
        return True, f"No earlier alerts recorded today ({today_str}).", 0

    lines: list[str] = [f"📜 Previous Notifications Today ({today_str}) — {len(rows)} event(s):"]
    for r in rows:
        loc_t = r.created_at.replace(tzinfo=timezone.utc).astimezone().strftime("%H:%M")
        lines.append(f"• [{loc_t}] {r.message}")

    # Chunk safely within Telegram's 4096-character limit
    chunks: list[str] = []
    cur_buf: list[str] = []
    cur_len = 0
    for ln in lines:
        if cur_len + len(ln) + 1 > 3600 and cur_buf:
            chunks.append("\n".join(cur_buf))
            cur_buf = [ln]
            cur_len = len(ln)
        else:
            cur_buf.append(ln)
            cur_len += len(ln) + 1
    if cur_buf:
        chunks.append("\n".join(cur_buf))

    for ch in chunks:
        ok, info = send_telegram_message_sync(token, target_chat_id, ch)
        if not ok:
            return False, info, 0
    return True, f"Sent {len(rows)} previous today notification(s) to {target_chat_id}.", len(rows)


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
    phone_alert_mins = float(getattr(settings, "phone_alert_minutes", 5.0) or 5.0)
    unknown_photo_enabled = bool(getattr(settings, "unknown_face_telegram_enabled", False))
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

    payloads: list[str] = []
    for a in selected:
        payloads.append(format_telegram_alert(a, phone_alert_minutes=phone_alert_mins))
    del snapshot_lookup, attach_photo, photo_types

    def _worker() -> None:
        for text in payloads:
            ok, info = send_telegram_message_sync(token, chat_id, text)
            if not ok:
                logger.warning("Telegram delivery failed: %s", info)

    threading.Thread(target=_worker, name="telegram-notifier", daemon=True).start()
    return len(selected)
