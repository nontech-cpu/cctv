"""Per-employee shift-end Telegram summary scheduler (zero false alerts when still visible)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import AlertEvent, AttendanceLog, Employee, PhoneUsageSession, SystemSettings, Zone, utcnow
from app.schemas import AlertEventOut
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


def _fmt_hhmm_24h(dt: datetime) -> str:
    return dt.strftime("%H:%M")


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


def collect_live_visible_employee_ids(
    camera_monitors: Optional[dict[int, dict[str, Any]]],
    now_utc: Optional[datetime] = None,
) -> set[int]:
    """Return employee IDs currently visible in any camera's live monitor snapshot."""
    visible: set[int] = set()
    if not camera_monitors:
        return visible
    ref_utc = now_utc or utcnow()
    for mon in camera_monitors.values():
        if not isinstance(mon, dict):
            continue
        ts_raw = mon.get("timestamp")
        if ts_raw:
            try:
                parsed = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                ts_dt = (
                    parsed.astimezone(timezone.utc).replace(tzinfo=None)
                    if parsed.tzinfo is not None
                    else parsed
                )
                if (ref_utc - ts_dt).total_seconds() > 30.0:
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
    live_visible_ids = collect_live_visible_employee_ids(camera_monitors, now_utc=now_utc)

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
            s_st = _fmt_hhmm_24h(s.started_at.replace(tzinfo=timezone.utc).astimezone())
            s_en = _fmt_hhmm_24h((s.ended_at or s.last_phone_at).replace(tzinfo=timezone.utc).astimezone())
            phone_sessions_parts.append(f"{s_st}–{s_en}")
        phone_sessions_text = ", ".join(phone_sessions_parts)
        phone_total_text = _fmt_span(phone_total_sec) if phone_total_sec >= 30.0 else ""

        msg = format_shift_summary_message(
            employee_name=emp.name,
            first_seen_str=_fmt_hhmm_24h(first_local),
            last_seen_str=_fmt_hhmm_24h(last_local),
            shift_start_str=_fmt_hhmm_24h(shift_start_dt),
            shift_end_str=_fmt_hhmm_24h(shift_end_dt),
            span_text=_fmt_span(span_sec),
            phone_total_text=phone_total_text,
            phone_sessions_text=phone_sessions_text,
            overtime_minutes=overtime_mins,
        )

        # Strict per-employee zero-false-alert state machine:
        # 1. If employee entered INNER_DOOR -> NEVER send exit/shift-end summary until seen leaving Main Door!
        # 2. If camera has an entry_exit gate -> require confirmed MAIN_EXIT before sending shift-end summary!
        dep_route = str(getattr(log, "last_departure_route", "") or "")
        cam_has_gate = (
            db.query(Zone.id)
            .filter(Zone.camera_id == log.camera_id, Zone.zone_type == "entry_exit")
            .first()
            is not None
        )
        if eid in sent_ids:
            status = "already_sent"
        elif dep_route == "INNER_DOOR":
            status = "in_inner_room"
        elif cam_has_gate and dep_route != "MAIN_EXIT" and not bool(getattr(log, "exit_alert_sent", False)):
            status = "awaiting_main_door_exit"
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


def dispatch_due_main_door_away_alerts(
    db: Session,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    send_telegram: bool = True,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
) -> list[AlertEvent]:
    """Send EMPLOYEE_DEPARTED STRICTLY after confirmed MAIN_EXIT + continuous absence >= main_door_away_alert_minutes.

    SACRED ZERO-FALSE-EXIT GUARANTEE:
    - NEVER alerts on unclassified absences (last_departure_route == '') where nobody physically crossed Main Door!
    - NEVER alerts on INNER_DOOR employees (100% silent IN until seen exiting Main Door).
    - NEVER alerts if employee is currently visible in live camera_monitors.
    """
    settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not settings:
        return []
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    yesterday_str = (local_now - timedelta(days=1)).strftime("%Y-%m-%d")
    away_thresh_min = max(1.0, float(getattr(settings, "main_door_away_alert_minutes", 1.0) or 1.0))
    away_thresh_sec = away_thresh_min * 60.0
    live_visible_ids = collect_live_visible_employee_ids(camera_monitors, now_utc=now_utc)

    rows = (
        db.query(AttendanceLog, Employee)
        .join(Employee, AttendanceLog.employee_id == Employee.id)
        .filter(
            AttendanceLog.date_str.in_([today_str, yesterday_str]),
            AttendanceLog.is_currently_present.is_(False),
            AttendanceLog.last_departure_route == "MAIN_EXIT",
            AttendanceLog.exit_alert_sent.is_(False),
            Employee.active.is_(True),
        )
        .all()
    )
    if not rows:
        return []

    enabled, token, chat_id, _ = resolve_telegram_config(settings)
    candidates: list[dict[str, Any]] = []
    for log, emp in rows:
        eid = int(emp.id)
        if eid in live_visible_ids:
            continue
        exit_dt = log.exit_at or log.last_seen_at
        away_sec = max(0.0, (now_utc - exit_dt).total_seconds())
        if away_sec < away_thresh_sec:
            continue
        candidates.append(
            {
                "log_id": int(log.id),
                "emp_id": eid,
                "emp_name": str(emp.name),
                "camera_id": int(log.camera_id),
                "notify_owner": bool(emp.notify_owner_on_arrival),
                "exit_dt": exit_dt,
                "away_sec": away_sec,
            }
        )
    if not candidates:
        return []

    created: list[AlertEvent] = []
    for cand in candidates:
        exit_dt = cand["exit_dt"]
        away_sec = cand["away_sec"]
        exit_local = exit_dt.replace(tzinfo=timezone.utc).astimezone()
        exit_time_str = _fmt_hhmm_24h(exit_local)
        away_txt = _fmt_span(away_sec)
        msg = (
            f"{cand['emp_name']} has left via Main Door at {exit_time_str} "
            f"(outside for {away_txt} — last seen {exit_time_str})."
        )
        need_telegram = bool(send_telegram and cand["notify_owner"] and enabled and token and chat_id)
        if need_telegram:
            ok, info = False, ""
            for attempt in range(2):
                ok, info = send_telegram_message_sync(token, chat_id, f"🚪 Office Exit (Main Door)\n{msg}")
                if ok:
                    break
                if attempt == 0:
                    time.sleep(1.0)
            if not ok:
                # Do NOT mark exit_alert_sent=True on delivery failure; retry cleanly on next scheduler tick.
                logger.warning("Main door exit Telegram failed for %s (will retry): %s", cand["emp_name"], info)
                continue
            # Re-read committed state in case live telemetry re-entered this employee during HTTP wait (TOCTOU guard)
            if not db.new and not db.dirty:
                db.expire_all()

        fresh_log = db.query(AttendanceLog).filter(AttendanceLog.id == cand["log_id"]).first()
        if (
            fresh_log is None
            or bool(fresh_log.is_currently_present)
            or bool(fresh_log.exit_alert_sent)
            or str(getattr(fresh_log, "last_departure_route", "") or "") != "MAIN_EXIT"
        ):
            continue

        fresh_log.exit_alert_sent = True
        alert = AlertEvent(
            zone_id=None,
            zone_name="Main Door Exit",
            camera_id=cand["camera_id"],
            event_type="EMPLOYEE_DEPARTED",
            severity="info",
            message=msg,
            status="ACTIVE",
            created_at=now_utc,
        )
        db.add(alert)
        created.append(alert)
    if created:
        db.commit()
        for a in created:
            db.refresh(a)
    return created


def _is_daily_report_sent_for_date(db: Session, settings: SystemSettings, date_str: str) -> bool:
    """Return True if the daily attendance report for date_str was already delivered."""
    if (getattr(settings, "daily_report_sent_date", "") or "") == date_str:
        return True
    try:
        db.execute(text("CREATE TABLE IF NOT EXISTS schema_migrations (key TEXT PRIMARY KEY)"))
        row = db.execute(
            text("SELECT 1 FROM schema_migrations WHERE key = :k"),
            {"k": f"daily_report_sent_{date_str}"},
        ).fetchone()
        return row is not None
    except Exception:
        return False


def _mark_daily_report_sent_for_date(db: Session, settings: SystemSettings, date_str: str) -> None:
    """Persist per-date idempotency marker (dialect-safe for SQLite & PostgreSQL)."""
    key = f"daily_report_sent_{date_str}"
    try:
        db.execute(text("CREATE TABLE IF NOT EXISTS schema_migrations (key TEXT PRIMARY KEY)"))
        exists = db.execute(
            text("SELECT 1 FROM schema_migrations WHERE key = :k"),
            {"k": key},
        ).fetchone()
        if exists is None:
            db.execute(
                text("INSERT INTO schema_migrations (key) VALUES (:k)"),
                {"k": key},
            )
    except Exception:
        pass
    prev = str(getattr(settings, "daily_report_sent_date", "") or "")
    if date_str >= prev:
        settings.daily_report_sent_date = date_str
    db.commit()


def build_daily_master_report(
    db: Session,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
    target_date_str: Optional[str] = None,
    header_note: str = "",
) -> tuple[str, dict[str, Any]]:
    """Build the consolidated daily attendance report listing ALL present & absent employees.

    Supports BOTH live 21:00 today reports AND historical missed-day catch-up reports (`target_date_str`):
    - Anchors shift_start/shift_end cleanly onto `target_date_str` so overtime math is always exact.
    - Caps worked time at `last_seen_at` whenever an employee is absent >=20m or on a completed past day.
    """
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    report_date_str = (target_date_str or "").strip() or today_str
    is_past_day = report_date_str < today_str
    live_visible_ids = set() if is_past_day else collect_live_visible_employee_ids(camera_monitors, now_utc=now_utc)

    all_emps = (
        db.query(Employee)
        .filter(Employee.active.is_(True))
        .order_by(Employee.name.asc())
        .all()
    )
    logs_by_emp = {
        int(l.employee_id): l
        for l in db.query(AttendanceLog).filter(AttendanceLog.date_str == report_date_str).all()
    }
    phone_by_emp: dict[int, float] = {}
    for pr in db.query(PhoneUsageSession).filter(PhoneUsageSession.date_str == report_date_str).all():
        if pr.employee_id is not None:
            phone_by_emp[int(pr.employee_id)] = phone_by_emp.get(int(pr.employee_id), 0.0) + max(0.0, float(pr.duration_seconds))

    present_lines: list[str] = []
    absent_lines: list[str] = []
    present_items: list[dict[str, Any]] = []
    absent_items: list[dict[str, Any]] = []

    for emp in all_emps:
        eid = int(emp.id)
        log = logs_by_emp.get(eid)
        if log is None:
            absent_lines.append(f"• {emp.name} (Shift {emp.shift_start_time}–{emp.shift_end_time})")
            absent_items.append({"employee_id": eid, "name": emp.name, "shift": f"{emp.shift_start_time}-{emp.shift_end_time}"})
            continue
        first_local = log.first_seen_at.replace(tzinfo=timezone.utc).astimezone()
        last_local = log.last_seen_at.replace(tzinfo=timezone.utc).astimezone()
        # Anchor shift boundaries onto report_date_str so post-midnight overtime calculates accurately!
        try:
            shift_ref_local = datetime.strptime(report_date_str, "%Y-%m-%d").replace(tzinfo=last_local.tzinfo)
        except Exception:
            shift_ref_local = last_local
        shift_start_dt = _parse_shift_dt(emp.shift_start_time, shift_ref_local, fallback_hour=10)
        shift_end_dt = _parse_shift_dt(emp.shift_end_time, shift_ref_local, fallback_hour=19)
        in_str = _fmt_hhmm_24h(first_local)
        last_str = _fmt_hhmm_24h(last_local)
        unseen_sec = max(0.0, (now_utc - log.last_seen_at).total_seconds())
        is_stale_present = bool(
            log.is_currently_present and (is_past_day or ((eid not in live_visible_ids) and (unseen_sec >= 1200.0)))
        )
        total_sec = float(log.accumulated_seconds)
        if log.is_currently_present:
            session_end_dt = log.last_seen_at if is_stale_present else now_utc
            total_sec += max(0.0, (session_end_dt - log.active_session_start).total_seconds())
        dep_route = str(getattr(log, "last_departure_route", "") or "")
        if is_past_day:
            out_label = f"OUT {last_str}"
        elif dep_route == "INNER_DOOR" and log.is_currently_present:
            # Never falsely mark an active INNER_DOOR employee as OUT during today!
            out_label = f"IN OFFICE · Inner Room (last {last_str})"
        elif log.is_currently_present and not is_stale_present:
            out_label = f"Still In (last {last_str})"
        else:
            out_label = f"OUT {last_str}"

        # Shift-based overtime / extra work calculation (e.g., shift ends 18:00, stayed till 20:30 -> Worked extra: +2h 30m)
        overtime_mins = int((last_local - shift_end_dt).total_seconds() // 60) if last_local > shift_end_dt else 0
        extra_txt = f" | Worked extra: +{_fmt_span(overtime_mins * 60)}" if overtime_mins >= 5 else ""

        if log.status == "LATE":
            arrival_txt = f"Late +{log.late_minutes}m on arrival"
        elif log.status == "EARLY":
            arrival_txt = "Early on arrival"
        else:
            arrival_txt = "On Time on arrival"

        phone_sec = phone_by_emp.get(eid, 0.0)
        phone_txt = f" · Phone {_fmt_span(phone_sec)}" if phone_sec >= 60.0 else ""
        present_lines.append(
            f"• {emp.name}: Worked {in_str} – {last_str} ({_fmt_span(total_sec)}) | {out_label} | Shift {_fmt_hhmm_24h(shift_start_dt)}–{_fmt_hhmm_24h(shift_end_dt)}{extra_txt} | {arrival_txt}{phone_txt}"
        )
        present_items.append(
            {
                "employee_id": eid,
                "name": emp.name,
                "in_time": in_str,
                "last_seen": last_str,
                "out_label": out_label,
                "total_minutes": round(total_sec / 60.0, 1),
                "overtime_minutes": overtime_mins,
                "shift": f"{_fmt_hhmm_24h(shift_start_dt)}-{_fmt_hhmm_24h(shift_end_dt)}",
                "arrival_status": arrival_txt,
                "status": log.status,
                "phone_minutes": round(phone_sec / 60.0, 1),
            }
        )

    note_suffix = f" ({header_note})" if header_note else f" ({_fmt_hhmm_24h(local_now)})"
    lines = [
        f"📊 Daily Attendance Report — {report_date_str}{note_suffix}",
        f"✅ Present ({len(present_items)}/{len(all_emps)}):",
        *(present_lines or ["• None"]),
        "",
        f"❌ Absent ({len(absent_items)}):",
        *(absent_lines or ["• None (Full Attendance!)"]),
    ]
    return "\n".join(lines), {
        "date_str": report_date_str,
        "generated_at": _fmt_hhmm_24h(local_now),
        "total_employees": len(all_emps),
        "present_count": len(present_items),
        "absent_count": len(absent_items),
        "present": present_items,
        "absent": absent_items,
    }


def _send_with_retry(token: str, chat_id: str, text_msg: str, attempts: int = 3) -> tuple[bool, str]:
    ok, info = False, ""
    for attempt in range(max(1, attempts)):
        ok, info = send_telegram_message_sync(token, chat_id, text_msg)
        if ok:
            return True, info
        if attempt < attempts - 1:
            time.sleep(1.5)
    return False, info


def dispatch_due_daily_master_report(
    db: Session,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
) -> bool:
    """Send the consolidated 9:00 PM (daily_report_time) Present + Absent report once per day with 3x retry."""
    settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not settings or not bool(getattr(settings, "daily_report_enabled", True)):
        return False
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    if _is_daily_report_sent_for_date(db, settings, today_str):
        return False
    report_dt = _parse_shift_dt(str(getattr(settings, "daily_report_time", "21:00") or "21:00"), local_now, fallback_hour=21)
    if local_now < report_dt:
        return False
    enabled, token, chat_id, _ = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return False
    text_msg, _ = build_daily_master_report(
        db,
        now_utc=now_utc,
        local_now_override=local_now,
        camera_monitors=camera_monitors,
        target_date_str=today_str,
    )
    ok, info = _send_with_retry(token, chat_id, text_msg, attempts=3)
    if ok:
        _mark_daily_report_sent_for_date(db, settings, today_str)
        logger.info("Daily 21:00 master attendance report delivered for %s", today_str)
        return True
    logger.warning("Daily master report delivery failed after 3 attempts: %s", info)
    return False


def dispatch_missed_daily_reports(
    db: Session,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    lookback_days: int = 3,
) -> list[str]:
    """Zero-Loss Startup Catch-Up: send any unsent past-day 9 PM attendance reports (e.g., if PC was off at 21:00)."""
    settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not settings or not bool(getattr(settings, "daily_report_enabled", True)):
        return []
    enabled, token, chat_id, _ = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return []

    report_time_label = str(getattr(settings, "daily_report_time", "21:00") or "21:00").strip() or "21:00"
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    delivered_dates: list[str] = []
    for days_ago in range(max(1, int(lookback_days)), 0, -1):
        d_str = (local_now - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        if _is_daily_report_sent_for_date(db, settings, d_str):
            continue
        has_logs = db.query(AttendanceLog.id).filter(AttendanceLog.date_str == d_str).first() is not None
        if not has_logs:
            continue
        text_msg, _ = build_daily_master_report(
            db,
            now_utc=now_utc,
            local_now_override=local_now,
            camera_monitors=None,
            target_date_str=d_str,
            header_note=f"Delayed — PC was offline at {report_time_label}",
        )
        ok, info = _send_with_retry(token, chat_id, text_msg, attempts=3)
        if ok:
            _mark_daily_report_sent_for_date(db, settings, d_str)
            delivered_dates.append(d_str)
            logger.info("Missed daily master attendance report delivered on boot for %s", d_str)
        else:
            logger.warning("Missed daily report delivery failed for %s: %s", d_str, info)
    return delivered_dates


def dispatch_shutdown_daily_report_if_ready(
    db: Session,
    camera_monitors: Optional[dict[int, dict[str, Any]]] = None,
    now_utc: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
) -> bool:
    """Graceful Evening Shutdown Flush: never cancel the 9 PM report on routine restarts!

    Only flushes today's report on shutdown if:
      (a) configured `daily_report_time` has already passed, OR
      (b) EVERY attended employee's shift has ended AND no one is live on camera
          AND every attended employee is either clocked out (`is_currently_present=False`)
          or has been absent from camera for >= 15 minutes (prevents routine post-17:00
          updates/restarts while staff are still working from cancelling the 21:00 report).
    """
    settings = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not settings or not bool(getattr(settings, "daily_report_enabled", True)):
        return False
    now_utc = now_utc or utcnow()
    local_now = local_now_override or now_utc.replace(tzinfo=timezone.utc).astimezone()
    today_str = local_now.strftime("%Y-%m-%d")
    if _is_daily_report_sent_for_date(db, settings, today_str):
        return False
    report_dt = _parse_shift_dt(
        str(getattr(settings, "daily_report_time", "21:00") or "21:00"),
        local_now,
        fallback_hour=21,
    )
    rows = (
        db.query(AttendanceLog, Employee)
        .join(Employee, AttendanceLog.employee_id == Employee.id)
        .filter(AttendanceLog.date_str == today_str, Employee.active.is_(True))
        .all()
    )
    if not rows:
        return False

    if local_now < report_dt:
        if collect_live_visible_employee_ids(camera_monitors, now_utc=now_utc):
            return False
        max_shift_end = max(
            _parse_shift_dt(emp.shift_end_time, local_now, fallback_hour=19)
            for _, emp in rows
        )
        if local_now < max_shift_end:
            return False
        for log, _ in rows:
            if bool(log.is_currently_present):
                unseen_sec = max(0.0, (now_utc - log.last_seen_at).total_seconds())
                dep_route = str(getattr(log, "last_departure_route", "") or "")
                # If someone was seen <15m ago (or stepped into Inner Room <30m ago), this is a mid-shift restart!
                min_absent = 1800.0 if dep_route == "INNER_DOOR" else 900.0
                if unseen_sec < min_absent:
                    return False

    enabled, token, chat_id, _ = resolve_telegram_config(settings)
    if not enabled or not token or not chat_id:
        return False
    text_msg, _ = build_daily_master_report(
        db,
        now_utc=now_utc,
        local_now_override=local_now,
        camera_monitors=camera_monitors,
        target_date_str=today_str,
        header_note=f"Sent at PC shutdown — {_fmt_hhmm_24h(local_now)}",
    )
    ok, info = _send_with_retry(token, chat_id, text_msg, attempts=2)
    if ok:
        _mark_daily_report_sent_for_date(db, settings, today_str)
        logger.info("Evening shutdown daily master attendance report delivered for %s", today_str)
        return True
    logger.warning("Evening shutdown daily report failed: %s", info)
    return False


def _run_isolated_scheduler_job(job_name: str, fn, *args) -> Any:
    """Execute one scheduler job in its own fresh DB session so one failure never blocks other reports."""
    db = SessionLocal()
    try:
        return fn(db, *args)
    except Exception as exc:
        logger.warning("Scheduler job '%s' failed: %s", job_name, exc)
        return None
    finally:
        db.close()


def _dispatch_main_door_away_alerts_serialized(db: Session, monitors: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    created = dispatch_due_main_door_away_alerts(db, camera_monitors=monitors)
    return [AlertEventOut.model_validate(a).model_dump(mode="json") for a in created]


async def run_shift_summary_loop(get_camera_monitors_fn, broadcast_fn=None) -> None:
    """Periodic 30s background task evaluating missed past-day reports, Main Door exits, shift summaries, and 9PM report."""
    # Immediate startup catch-up (3s delay for network/DB settle) so yesterday's unsent 9PM report delivers right away!
    try:
        await asyncio.sleep(3.0)
        await asyncio.to_thread(_run_isolated_scheduler_job, "missed_daily_reports", dispatch_missed_daily_reports)
    except asyncio.CancelledError:
        return
    except Exception as exc:
        logger.warning("Startup missed daily report catch-up failed: %s", exc)

    while True:
        try:
            await asyncio.sleep(30.0)
            monitors = get_camera_monitors_fn() if get_camera_monitors_fn else {}
            await asyncio.to_thread(_run_isolated_scheduler_job, "missed_daily_reports", dispatch_missed_daily_reports)
            away_alerts = await asyncio.to_thread(
                _run_isolated_scheduler_job,
                "main_door_exits",
                _dispatch_main_door_away_alerts_serialized,
                monitors,
            )
            if away_alerts and broadcast_fn is not None:
                try:
                    await broadcast_fn(
                        {
                            "type": "state_update",
                            "alerts": away_alerts,
                            "attendance_updated": True,
                        }
                    )
                except Exception as exc:
                    logger.warning("Failed to broadcast Main Door exit alerts: %s", exc)
            await asyncio.to_thread(_run_isolated_scheduler_job, "shift_summaries", dispatch_due_shift_summaries, monitors)
            await asyncio.to_thread(
                _run_isolated_scheduler_job,
                "daily_master_report",
                lambda db_r, mon_r: dispatch_due_daily_master_report(db_r, camera_monitors=mon_r),
                monitors,
            )
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("Shift summary scheduler tick failed: %s", exc)
