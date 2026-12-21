"""Per-employee shift-end Telegram summary scheduler (zero false alerts when still visible)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import AttendanceLog, Employee, PhoneUsageSession, SystemSettings, utcnow
from app.telegram_notifier import (
    format_shift_summary_message,
    resolve_telegram_config,
    send_telegram_message_sync,
)

logger = logging.getLogger("backend.shift_summary")


def _parse_shift_dt(hhmm: str, ref_local: datetime, fallback_hour: int = 19) -> datetime:
    try:
        hh_str, mm_str = (hhmm or "").strip().split(":")
        return ref_local.replace(
            hour=int(hh_str), minute=int(mm_str), second=0, microsecond=0
        )
    except Exception:
        return ref_local.replace(hour=fallback_hour, minute=0, second=0, microsecond=0)


def _fmt_hhmm_12h(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def _fmt_span(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins = sec // 60
    hrs, rmins = divmod(mins, 60)
    if hrs <= 0:
        return f"{mins}m"
    return f"{hrs}h {rmins}m" if rmins else f"{hrs}h"


def _load_sent_ids(settings: SystemSettings, today_str: str) -> set[int]:
    if (getattr(settings, "shift_summary_sent_date", "") or "") != today_str:
        return set()
    try:
        raw = json.loads(getattr(settings, "shift_summary_sent_emp_ids_json", "[]") or "[]")
        return {int(x) for x in raw if x is not None}
    except Exception:
        return set()


def _save_sent_ids(settings: SystemSettings, today_str: str, sent_ids: set[int]) -> None:
    settings.shift_summary_sent_date = today_str
    settings.shift_summary_sent_emp_ids_json = json.dumps(sorted(sent_ids))


def collect_live_visible_employee_ids(camera_monitors: Optional[dict[int, dict[str, Any]]]) -> set[int]:
    """Return employee IDs currently visible in any camera's live monitor snapshot."""
    visible: set[int] = set()
    if not camera_monitors:
        return visible
    now_utc = utcnow()
    for mon in camera_monitors.values():
        if not isinstance(mon, dict):
            continue
        ts_raw = mon.get("timestamp")
        if ts_raw:
            try:
                ts_dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")).replace(tzinfo=None)
                if (now_utc - ts_dt).total_seconds() > 30.0:
                    continue
            except Exception:
                pass
        for p in mon.get("persons") or []:
            eid = p.get("employee_id")
            if eid is not None:
                visible.add(int(eid))
    return visible


def evaluate_shift_summaries(
    db: Session,
    settings: SystemSettings,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    mark_sent: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Evaluate every attended employee against their own shift_end_time slot.

    Returns (preview_items, ready_to_send[(emp_id, telegram_text)]).
    Guarantees ZERO false alerts for employees currently visible past shift end!
    """
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    absent_buffer_sec = max(60.0, float(getattr(settings, "shift_summary_absent_minutes", 10.0) or 10.0) * 60.0)
    sent_ids = _load_sent_ids(settings, today_str)
    live_visible_ids = collect_live_visible_employee_ids(camera_monitors)

    rows = (
        db.query(AttendanceLog, Employee)
        .join(Employee, AttendanceLog.employee_id == Employee.id)
        .filter(AttendanceLog.date_str == today_str, Employee.active.is_(True))
        .order_by(AttendanceLog.first_seen_at.asc())
        .all()
    )
    if not rows:
        return [], []

    emp_ids = [int(emp.id) for _, emp in rows]
    phone_rows = (
        db.query(PhoneUsageSession)
        .filter(PhoneUsageSession.date_str == today_str, PhoneUsageSession.employee_id.in_(emp_ids))
        .order_by(PhoneUsageSession.started_at.asc())
        .all()
    )
    phone_by_emp: dict[int, list[PhoneUsageSession]] = {}
    for pr in phone_rows:
        if pr.employee_id is not None:
            phone_by_emp.setdefault(int(pr.employee_id), []).append(pr)

    items: list[dict[str, Any]] = []
    ready: list[tuple[int, str]] = []

    for log, emp in rows:
        eid = int(emp.id)
        first_local = log.first_seen_at.replace(tzinfo=timezone.utc).astimezone()
        last_local = log.last_seen_at.replace(tzinfo=timezone.utc).astimezone()
        ref_local = local_now if local_now.tzinfo is not None else local_now.replace(tzinfo=last_local.tzinfo)
        shift_start_dt = _parse_shift_dt(emp.shift_start_time, ref_local, fallback_hour=10)
        shift_end_dt = _parse_shift_dt(emp.shift_end_time, ref_local, fallback_hour=19)
        absent_sec = max(0.0, (now_utc - log.last_seen_at).total_seconds())
        span_sec = max(0.0, (log.last_seen_at - log.first_seen_at).total_seconds())
        overtime_mins = (
            int((last_local - shift_end_dt).total_seconds() // 60)
            if last_local > shift_end_dt
            else 0
        )

        p_list = phone_by_emp.get(eid, [])
        phone_total_sec = sum(max(0.0, float(s.duration_seconds)) for s in p_list)
        phone_sessions_parts: list[str] = []
        for s in p_list[-4:]:
            s_st = _fmt_hhmm_12h(s.started_at.replace(tzinfo=timezone.utc).astimezone())
            s_en = _fmt_hhmm_12h((s.ended_at or s.last_phone_at).replace(tzinfo=timezone.utc).astimezone())
            phone_sessions_parts.append(f"{s_st}–{s_en}")
        phone_sessions_text = ", ".join(phone_sessions_parts)
        phone_total_text = _fmt_span(phone_total_sec) if phone_total_sec >= 30.0 else ""

        msg = format_shift_summary_message(
            employee_name=emp.name,
            first_seen_str=_fmt_hhmm_12h(first_local),
            last_seen_str=_fmt_hhmm_12h(last_local),
            shift_start_str=_fmt_hhmm_12h(shift_start_dt),
            shift_end_str=_fmt_hhmm_12h(shift_end_dt),
            span_text=_fmt_span(span_sec),
            phone_total_text=phone_total_text,
            phone_sessions_text=phone_sessions_text,
            overtime_minutes=overtime_mins,
        )

        # Strict per-employee zero-false-alert state machine
        if eid in sent_ids:
            status = "already_sent"
        elif ref_local < shift_end_dt:
            status = "waiting_shift_end"
        elif eid in live_visible_ids or absent_sec < absent_buffer_sec:
            # Employee is currently visible on camera OR stepped out < absent_buffer ago!
            status = "still_present" if eid in live_visible_ids else "waiting_absent_buffer"
        else:
            status = "ready"
            ready.append((eid, msg))

        items.append(
            {
                "employee_id": eid,
                "employee_name": emp.name,
                "shift_start_time": emp.shift_start_time,
                "shift_end_time": emp.shift_end_time,
                "first_seen_at": log.first_seen_at,
                "last_seen_at": log.last_seen_at,
                "span_minutes": round(span_sec / 60.0, 1),
                "phone_minutes": round(phone_total_sec / 60.0, 1),
                "phone_sessions_text": phone_sessions_text,
                "status": status,
                "message": msg,
            }
        )

    if mark_sent and ready:
        for eid, _ in ready:
            sent_ids.add(eid)
        _save_sent_ids(settings, today_str, sent_ids)
        db.commit()

    return items, ready


def dispatch_due_shift_summaries(
    db: Session,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
) -> int:
    """Check and send Telegram summaries strictly for employees whose shift ended and who left."""
    settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not settings or not bool(getattr(settings, "shift_summary_enabled", True)):
        return 0
    enabled, token, chat_id, _ = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return 0

    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    _, ready = evaluate_shift_summaries(
        db=db,
        settings=settings,
        camera_monitors=camera_monitors,
        now_utc=now_utc,
        local_now_override=local_now,
        mark_sent=False,
    )
    if not ready:
        return 0

    sent_ids = _load_sent_ids(settings, today_str)
    delivered = 0
    for eid, text in ready:
        ok, info = send_telegram_message_sync(token, chat_id, text)
        if ok:
            sent_ids.add(eid)
            delivered += 1
            logger.info("Shift-end summary sent for employee_id=%d", eid)
        else:
            logger.warning("Shift-end summary failed for employee_id=%d: %s", eid, info)
    if delivered > 0:
        _save_sent_ids(settings, today_str, sent_ids)
        db.commit()
    return delivered


async def run_shift_summary_loop(get_camera_monitors_fn) -> None:
    """Periodic 30s background task evaluating per-employee shift_end_time departures."""
    while True:
        try:
            await asyncio.sleep(30.0)
            db = SessionLocal()
            try:
                monitors = get_camera_monitors_fn() if get_camera_monitors_fn else {}
                await asyncio.to_thread(dispatch_due_shift_summaries, db, monitors)
            finally:
                db.close()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("Shift summary scheduler tick failed: %s", exc)
