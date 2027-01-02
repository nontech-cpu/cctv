"""State-machine rule engine for zone occupancy, hand-raise calls, unattended alerts, and dirty tables."""

import json
from datetime import datetime, timezone
from typing import Any, Optional
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import (
    AlertEvent,
    AttendanceLog,
    AttendanceSession,
    Camera,
    Employee,
    PhoneUsageSession,
    SystemSettings,
    Zone,
    utcnow,
)
from app.schemas import (
    AttendanceLogOut,
    AttendanceObservation,
    AttendanceSessionOut,
    EmployeeOut,
    KPIStatsOut,
    UnassignedCallObservation,
    ZoneObservation,
    ZoneOut,
)


NON_OCCUPANCY_ZONE_TYPES = {"walkway", "entry_exit", "inner_door"}


def zone_to_out(zone: Zone) -> ZoneOut:
    """Convert ORM Zone model to ZoneOut schema."""
    try:
        points = json.loads(zone.points_json)
    except (json.JSONDecodeError, TypeError):
        points = []
    try:
        track_ids = json.loads(zone.active_track_ids_json)
    except (json.JSONDecodeError, TypeError):
        track_ids = []
    return ZoneOut(
        id=zone.id,
        camera_id=zone.camera_id,
        name=zone.name,
        zone_type=zone.zone_type,
        points=points,
        state=zone.state,
        state_changed_at=zone.state_changed_at,
        occupied_since=zone.occupied_since,
        last_staff_visit_at=zone.last_staff_visit_at,
        calling_since=zone.calling_since,
        dirty_since=zone.dirty_since,
        clutter_since=zone.clutter_since,
        occupant_count=zone.occupant_count,
        dishware_count=zone.dishware_count,
        clutter_count=int(getattr(zone, "clutter_count", 0) or 0),
        active_track_ids=track_ids,
        updated_at=zone.updated_at,
    )


def _resolve_active_alerts(
    db: Session,
    zone_id: int,
    event_types: Optional[set[str]],
    now: datetime,
    resolved_by: str,
    calling_feedback_label: Optional[str] = None,
) -> list[AlertEvent]:
    """Resolve active alerts on a zone and compute staff response time."""
    query = db.query(AlertEvent).filter(
        AlertEvent.zone_id == zone_id,
        AlertEvent.status == "ACTIVE",
    )
    if event_types:
        query = query.filter(AlertEvent.event_type.in_(list(event_types)))
    active_alerts = query.all()
    for alert in active_alerts:
        alert.status = "RESOLVED"
        alert.resolved_at = now
        alert.resolved_by = resolved_by
        alert.response_time_seconds = round(
            max(0.0, (now - alert.created_at).total_seconds()), 2
        )
        if calling_feedback_label and alert.event_type == "CALLING_WAITER":
            alert.feedback_label = calling_feedback_label
    if active_alerts:
        db.flush()
    return active_alerts


def _create_alert_if_missing(
    db: Session,
    zone: Zone,
    event_type: str,
    severity: str,
    message: str,
    now: datetime,
    pose_sequence: Optional[list[list[list[float]]]] = None,
) -> Optional[AlertEvent]:
    """Create a new ACTIVE alert if one of the same type is not already active on this zone."""
    existing = (
        db.query(AlertEvent)
        .filter(
            AlertEvent.zone_id == zone.id,
            AlertEvent.event_type == event_type,
            AlertEvent.status == "ACTIVE",
        )
        .first()
    )
    if existing:
        return None
    alert = AlertEvent(
        zone_id=zone.id,
        zone_name=zone.name,
        camera_id=zone.camera_id,
        event_type=event_type,
        severity=severity,
        message=message,
        status="ACTIVE",
        created_at=now,
        pose_sequence_json=json.dumps(pose_sequence) if pose_sequence is not None else None,
    )
    db.add(alert)
    db.flush()
    return alert


def apply_zone_observation(
    db: Session,
    zone: Zone,
    obs: ZoneObservation,
    settings: SystemSettings,
    now: Optional[datetime] = None,
) -> tuple[bool, list[AlertEvent]]:
    """Evaluate state transitions for a single zone given vision observations.

    Returns (state_or_counts_changed, newly_created_alerts).
    """
    now = now or utcnow()
    prev_state = zone.state
    prev_occ = zone.occupant_count
    prev_dish = zone.dishware_count
    prev_clutter = int(getattr(zone, "clutter_count", 0) or 0)
    created_alerts: list[AlertEvent] = []

    if zone.zone_type in NON_OCCUPANCY_ZONE_TYPES:
        zone.occupant_count = 0
        zone.dishware_count = 0
        zone.clutter_count = 0
        zone.active_track_ids_json = "[]"
        zone.updated_at = now
        return False, []

    zone.occupant_count = 0 if zone.zone_type == "floor_display" else obs.occupant_count
    zone.dishware_count = obs.dishware_count
    zone.clutter_count = int(getattr(obs, "clutter_count", 0) or 0)
    zone.active_track_ids_json = json.dumps(obs.active_track_ids)

    # Track unattended folded/scattered clothes & clutter (default 10 minutes) across floor/desk/table zones
    if zone.clutter_count > 0:
        if zone.clutter_since is None:
            zone.clutter_since = now
        clutter_elapsed = (now - zone.clutter_since).total_seconds()
        if clutter_elapsed >= float(getattr(settings, "clutter_alert_seconds", 600.0)):
            mins = max(1, int(round(clutter_elapsed / 60.0)))
            alert = _create_alert_if_missing(
                db,
                zone,
                event_type="CLUTTER_ALERT",
                severity="warning",
                message=(
                    f"Unattended folded/scattered clothes detected in {zone.name} "
                    f"for {mins}+ min ({zone.clutter_count} item(s))."
                ),
                now=now,
            )
            if alert:
                created_alerts.append(alert)
            if zone.state == "EMPTY":
                zone.state = "NEEDS_CLEANING"
                zone.state_changed_at = now
    else:
        if zone.clutter_since is not None:
            zone.clutter_since = None
        _resolve_active_alerts(
            db, zone.id, {"CLUTTER_ALERT"}, now, resolved_by="Area Cleared"
        )

    if zone.zone_type == "floor_display":
        clutter_overdue = bool(
            zone.clutter_count > 0
            and zone.clutter_since is not None
            and (now - zone.clutter_since).total_seconds() >= float(getattr(settings, "clutter_alert_seconds", 600.0))
        )
        zone.state = "NEEDS_CLEANING" if (clutter_overdue or zone.dishware_count > 0) else "EMPTY"
        if zone.state != prev_state:
            zone.state_changed_at = now
        zone.updated_at = now
        changed = (
            zone.state != prev_state
            or zone.clutter_count != prev_clutter
            or zone.dishware_count != prev_dish
            or len(created_alerts) > 0
        )
        return changed, created_alerts

    if zone.zone_type == "desk":
        # Office workstations strictly track OCCUPIED <-> EMPTY (water bottles/mugs never fire NEEDS_CLEANING or UNATTENDED_ALERT)
        _resolve_active_alerts(
            db,
            zone.id,
            {"CALLING_WAITER", "UNATTENDED_ALERT", "NEEDS_CLEANING"},
            now,
            resolved_by="Office Desk Mode",
        )
        zone.dirty_since = None
        zone.calling_since = None
        if obs.occupied_confirmed:
            if zone.state != "OCCUPIED":
                zone.state = "OCCUPIED"
                zone.state_changed_at = now
                zone.occupied_since = zone.occupied_since or now
        else:
            if zone.state != "EMPTY":
                zone.state = "EMPTY"
                zone.state_changed_at = now
            zone.occupied_since = None
            zone.last_staff_visit_at = None

        zone.updated_at = now
        changed = (
            zone.state != prev_state
            or zone.occupant_count != prev_occ
            or zone.dishware_count != prev_dish
            or zone.clutter_count != prev_clutter
            or len(created_alerts) > 0
        )
        return changed, created_alerts

    # Track staff attendance when staff approaches an occupied dining table zone
    if obs.staff_present_near_zone and zone.state in {
        "OCCUPIED",
        "CALLING_WAITER",
        "UNATTENDED_ALERT",
    }:
        zone.last_staff_visit_at = now
        if zone.state == "UNATTENDED_ALERT":
            _resolve_active_alerts(
                db, zone.id, {"UNATTENDED_ALERT"}, now, resolved_by="Staff Auto-Detected"
            )
            zone.state = "OCCUPIED"
            zone.state_changed_at = now

    if obs.occupied_confirmed:
        # Transition EMPTY or NEEDS_CLEANING -> OCCUPIED when guests sit down
        if zone.state in {"EMPTY", "NEEDS_CLEANING"}:
            _resolve_active_alerts(
                db, zone.id, {"NEEDS_CLEANING"}, now, resolved_by="Auto-Cleared"
            )
            zone.state = "OCCUPIED"
            zone.state_changed_at = now
            zone.occupied_since = now
            zone.last_staff_visit_at = None
            zone.calling_since = None
            zone.dirty_since = None

        # Hand-raise detection inside an occupied zone
        if obs.hand_raise_confirmed and zone.state in {"OCCUPIED", "UNATTENDED_ALERT"}:
            _resolve_active_alerts(
                db, zone.id, {"UNATTENDED_ALERT"}, now, resolved_by="Escalated to Hand Raise"
            )
            zone.state = "CALLING_WAITER"
            zone.state_changed_at = now
            zone.calling_since = now
            alert = _create_alert_if_missing(
                db,
                zone,
                event_type="CALLING_WAITER",
                severity="critical",
                message=f"{zone.name} is calling for a waiter (hand raise detected).",
                now=now,
                pose_sequence=obs.pose_sequence,
            )
            if alert:
                created_alerts.append(alert)

        # Unattended table check if no STAFF tracking ID has approached since occupied
        elif zone.state == "OCCUPIED" and zone.occupied_since is not None:
            if zone.last_staff_visit_at is None:
                elapsed = (now - zone.occupied_since).total_seconds()
                if elapsed >= settings.unattended_alert_seconds:
                    zone.state = "UNATTENDED_ALERT"
                    zone.state_changed_at = now
                    alert = _create_alert_if_missing(
                        db,
                        zone,
                        event_type="UNATTENDED_ALERT",
                        severity="warning",
                        message=f"{zone.name} unattended for {int(elapsed)}s without staff visit.",
                        now=now,
                    )
                    if alert:
                        created_alerts.append(alert)

    else:
        # Zone is currently unoccupied
        if zone.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}:
            _resolve_active_alerts(
                db,
                zone.id,
                {"CALLING_WAITER", "UNATTENDED_ALERT"},
                now,
                resolved_by="Guests Vacated",
            )
            zone.occupied_since = None
            zone.last_staff_visit_at = None
            zone.calling_since = None

            if obs.dishware_count > 0:
                zone.state = "NEEDS_CLEANING"
                zone.state_changed_at = now
                zone.dirty_since = now
                if settings.dirty_table_alert_seconds <= 0:
                    alert = _create_alert_if_missing(
                        db,
                        zone,
                        event_type="NEEDS_CLEANING",
                        severity="warning",
                        message=f"{zone.name} vacated with {obs.dishware_count} dishware item(s) remaining.",
                        now=now,
                    )
                    if alert:
                        created_alerts.append(alert)
            else:
                zone.state = "EMPTY"
                zone.state_changed_at = now
                zone.dirty_since = None

        elif zone.state == "NEEDS_CLEANING":
            if obs.dishware_count == 0 and zone.clutter_count == 0:
                _resolve_active_alerts(
                    db, zone.id, {"NEEDS_CLEANING", "CLUTTER_ALERT"}, now, resolved_by="Table Cleared"
                )
                zone.state = "EMPTY"
                zone.state_changed_at = now
                zone.dirty_since = None
            elif zone.dirty_since is not None:
                dirty_elapsed = (now - zone.dirty_since).total_seconds()
                if dirty_elapsed >= settings.dirty_table_alert_seconds:
                    alert = _create_alert_if_missing(
                        db,
                        zone,
                        event_type="NEEDS_CLEANING",
                        severity="warning",
                        message=f"{zone.name} has needed cleaning for {int(dirty_elapsed)}s ({obs.dishware_count} items).",
                        now=now,
                    )
                    if alert:
                        created_alerts.append(alert)

    zone.updated_at = now
    changed = (
        zone.state != prev_state
        or zone.occupant_count != prev_occ
        or zone.dishware_count != prev_dish
        or zone.clutter_count != prev_clutter
        or len(created_alerts) > 0
    )
    return changed, created_alerts


def mark_zone_attended(
    db: Session,
    zone: Zone,
    resolved_by: str = "Waiter",
    now: Optional[datetime] = None,
    is_false_alarm: bool = False,
) -> tuple[Zone, list[AlertEvent]]:
    """Mark a zone as attended/cleaned or flagged as false alarm for active learning."""
    now = now or utcnow()
    feedback_label = "grooming_or_phone" if is_false_alarm else "calling_waiter"
    resolved_label = f"{resolved_by} (False Alarm)" if is_false_alarm else resolved_by
    resolved = _resolve_active_alerts(
        db,
        zone.id,
        None,
        now,
        resolved_by=resolved_label,
        calling_feedback_label=feedback_label,
    )

    if zone.state == "NEEDS_CLEANING":
        zone.state = "EMPTY"
        zone.dirty_since = None
        zone.clutter_since = None
        zone.dishware_count = 0
        zone.clutter_count = 0
    elif zone.state in {"CALLING_WAITER", "UNATTENDED_ALERT"}:
        zone.state = "OCCUPIED" if zone.occupant_count > 0 else "EMPTY"
        if not is_false_alarm:
            zone.last_staff_visit_at = now
        zone.calling_since = None
    elif zone.state == "OCCUPIED" and not is_false_alarm:
        zone.last_staff_visit_at = now
        zone.clutter_since = None
        zone.clutter_count = 0

    zone.state_changed_at = now
    zone.updated_at = now
    db.commit()
    db.refresh(zone)
    return zone, resolved


def compute_daily_kpis(db: Session) -> KPIStatsOut:
    """Compute today's operational KPIs from persisted zones and alerts (using local midnight)."""
    local_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    today_start = local_midnight.astimezone(timezone.utc).replace(tzinfo=None)

    total_hand_raises = (
        db.query(func.count(AlertEvent.id))
        .filter(
            AlertEvent.event_type == "CALLING_WAITER",
            AlertEvent.created_at >= today_start,
            (AlertEvent.feedback_label.is_(None) | (AlertEvent.feedback_label != "grooming_or_phone")),
        )
        .scalar()
        or 0
    )

    avg_resp, max_resp = (
        db.query(
            func.avg(AlertEvent.response_time_seconds),
            func.max(AlertEvent.response_time_seconds),
        )
        .filter(
            AlertEvent.status == "RESOLVED",
            AlertEvent.response_time_seconds.isnot(None),
            AlertEvent.created_at >= today_start,
        )
        .one()
    )

    active_alerts_count = (
        db.query(func.count(AlertEvent.id))
        .filter(AlertEvent.status == "ACTIVE")
        .scalar()
        or 0
    )

    zones = db.query(Zone).filter(~Zone.zone_type.in_(list(NON_OCCUPANCY_ZONE_TYPES))).all()
    total_zones_count = len(zones)
    occupied_zones_count = sum(
        1 for z in zones if z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}
    )
    needs_cleaning_count = sum(1 for z in zones if z.state == "NEEDS_CLEANING")

    return KPIStatsOut(
        total_hand_raises=int(total_hand_raises),
        avg_response_time_seconds=round(float(avg_resp), 2) if avg_resp is not None else None,
        slowest_response_time_seconds=round(float(max_resp), 2) if max_resp is not None else None,
        active_alerts_count=int(active_alerts_count),
        occupied_zones_count=occupied_zones_count,
        total_zones_count=total_zones_count,
        needs_cleaning_count=needs_cleaning_count,
    )


def employee_to_out(emp: Employee) -> EmployeeOut:
    try:
        embs = json.loads(emp.face_embeddings_json)
    except (json.JSONDecodeError, TypeError):
        embs = []
    try:
        thumbs = json.loads(emp.photo_thumbnails_json)
    except (json.JSONDecodeError, TypeError):
        thumbs = []
    return EmployeeOut(
        id=emp.id,
        name=emp.name,
        role=emp.role,
        gender=str(getattr(emp, "gender", "") or ""),
        department=emp.department,
        shift_start_time=emp.shift_start_time,
        shift_end_time=emp.shift_end_time,
        grace_minutes=emp.grace_minutes,
        notify_owner_on_arrival=emp.notify_owner_on_arrival,
        active=emp.active,
        enrolled_photo_count=len(embs),
        photo_thumbnails=thumbs,
        created_at=emp.created_at,
        updated_at=emp.updated_at,
    )


def _parse_shift_hhmm(hhmm: str, ref_local: datetime, fallback_hour: int = 10) -> datetime:
    """Parse HH:MM 24h shift boundary onto ref_local's calendar day cleanly."""
    try:
        hh_str, mm_str = hhmm.strip().split(":")
        return ref_local.replace(
            hour=int(hh_str), minute=int(mm_str), second=0, microsecond=0
        )
    except Exception:
        return ref_local.replace(hour=fallback_hour, minute=0, second=0, microsecond=0)


def attendance_to_out(
    log: AttendanceLog,
    emp: Employee,
    camera_names: Optional[dict[int, str]] = None,
) -> AttendanceLogOut:
    active_sec = (
        max(0.0, (log.last_seen_at - log.active_session_start).total_seconds())
        if log.is_currently_present
        else 0.0
    )
    total_active_sec = max(0.0, float(log.accumulated_seconds) + active_sec)
    total_mins = round(total_active_sec / 60.0, 1)

    span_sec = max(0.0, (log.last_seen_at - log.first_seen_at).total_seconds())
    total_span_mins = round(span_sec / 60.0, 1)
    total_break_mins = round(max(0.0, (span_sec - total_active_sec) / 60.0), 1)

    last_local = log.last_seen_at.replace(tzinfo=timezone.utc).astimezone()
    try:
        shift_ref_local = datetime.strptime(log.date_str, "%Y-%m-%d").replace(tzinfo=last_local.tzinfo)
    except Exception:
        shift_ref_local = last_local
    shift_end_local = _parse_shift_hhmm(emp.shift_end_time, shift_ref_local, fallback_hour=19)
    overtime_mins = (
        int((last_local - shift_end_local).total_seconds() // 60)
        if last_local > shift_end_local
        else 0
    )

    session_outs: list[AttendanceSessionOut] = []
    raw_sessions = list(getattr(log, "sessions", None) or [])
    if raw_sessions:
        for sess in sorted(raw_sessions, key=lambda s: s.in_at):
            if sess.out_at is not None:
                dur_sec = max(
                    0.0,
                    float(sess.duration_seconds)
                    if sess.duration_seconds > 0.0
                    else (sess.out_at - sess.in_at).total_seconds(),
                )
                is_active = False
            else:
                dur_sec = max(0.0, (log.last_seen_at - sess.in_at).total_seconds())
                is_active = bool(log.is_currently_present)
            session_outs.append(
                AttendanceSessionOut(
                    id=sess.id,
                    in_at=sess.in_at,
                    out_at=sess.out_at,
                    duration_minutes=round(dur_sec / 60.0, 1),
                    camera_id=sess.camera_id,
                    camera_name=(camera_names or {}).get(sess.camera_id, f"Camera #{sess.camera_id}"),
                    is_active=is_active,
                )
            )
    else:
        session_outs.append(
            AttendanceSessionOut(
                id=0,
                in_at=log.first_seen_at,
                out_at=None if log.is_currently_present else (log.exit_at or log.last_seen_at),
                duration_minutes=total_mins,
                camera_id=log.camera_id,
                camera_name=(camera_names or {}).get(log.camera_id, f"Camera #{log.camera_id}"),
                is_active=bool(log.is_currently_present),
            )
        )

    completed_outs = [s.out_at for s in session_outs if s.out_at is not None]
    last_completed_out_at = completed_outs[-1] if completed_outs else log.exit_at

    return AttendanceLogOut(
        id=log.id,
        employee_id=log.employee_id,
        employee_name=emp.name,
        employee_role=emp.role,
        department=emp.department,
        shift_start_time=emp.shift_start_time,
        shift_end_time=emp.shift_end_time,
        date_str=log.date_str,
        camera_id=log.camera_id,
        first_seen_at=log.first_seen_at,
        last_seen_at=log.last_seen_at,
        exit_at=log.exit_at,
        last_completed_out_at=last_completed_out_at,
        is_currently_present=log.is_currently_present,
        visit_count=log.visit_count,
        status=log.status,
        late_minutes=log.late_minutes,
        overtime_minutes=overtime_mins,
        total_present_minutes=total_mins,
        total_span_minutes=total_span_mins,
        total_break_minutes=total_break_mins,
        match_confidence=round(log.match_confidence, 3),
        owner_notified=log.owner_notified,
        current_activity=str(getattr(log, "current_activity", "") or ""),
        sessions=session_outs,
    )


# Pending first-arrival confirmation buffer (keyed by (date_str, emp_id) for cross-camera confirmation, pruned every sweep):
# prevents a single low-confidence (<0.52) frame blip from minting an AttendanceLog + Telegram arrival alert!
_PENDING_ARRIVALS: dict[tuple[str, int], tuple[datetime, datetime, int]] = {}


def clear_pending_arrivals() -> None:
    """Clear in-memory pending first-arrival buffer (used in tests and admin resets)."""
    _PENDING_ARRIVALS.clear()


def _prune_pending_arrivals(now: datetime, current_date_str: str) -> None:
    for pk in [
        k
        for k, (_, last_ts, _) in list(_PENDING_ARRIVALS.items())
        if k[0] != current_date_str or (now - last_ts).total_seconds() > 15.0 or (now - last_ts).total_seconds() < -5.0
    ]:
        _PENDING_ARRIVALS.pop(pk, None)


def process_attendance_observations(
    db: Session,
    camera_id: int,
    observations: list[AttendanceObservation],
    settings: SystemSettings,
    now: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    exit_gate_configured: bool = False,
    departed_via_main_door_emp_ids: Optional[list[int]] = None,
    inner_room_emp_ids: Optional[list[int]] = None,
    zone_observations: Optional[list[ZoneObservation]] = None,
    active_person_count: Optional[int] = None,
) -> tuple[bool, list[AlertEvent]]:
    """Update daily employee/cleaning arrival, continuous presence, and automatic exit logs."""
    if not settings.attendance_enabled:
        return False, []

    now = now or utcnow()
    local_now = local_now_override or now.replace(tzinfo=timezone.utc).astimezone()
    date_str = local_now.strftime("%Y-%m-%d")
    _prune_pending_arrivals(now, date_str)

    # Idle hardware heartbeat (camera_id <= 0) must NEVER run exit-timeout sweeps on active cameras!
    if int(camera_id or 0) <= 0:
        return False, []

    created_alerts: list[AlertEvent] = []
    changed = False
    seen_emp_ids: set[int] = set()

    # Map track_id -> occupied desk Zone.id for safe capped exit-grace protection
    track_to_desk_zone: dict[int, int] = {}
    if zone_observations:
        z_ids_obs = [zo.zone_id for zo in zone_observations if zo.occupied_confirmed and zo.active_track_ids]
        if z_ids_obs:
            desk_zone_ids = {
                zid
                for (zid,) in db.query(Zone.id)
                .filter(Zone.id.in_(z_ids_obs), Zone.zone_type == "desk")
                .all()
            }
            for zo in zone_observations:
                if zo.zone_id in desk_zone_ids and zo.occupied_confirmed:
                    for tid_z in zo.active_track_ids:
                        track_to_desk_zone[int(tid_z)] = zo.zone_id

    if observations:
        # Keep the MAXIMUM-confidence observation per employee in this batch (never let a weak duplicate overwrite!)
        obs_by_emp: dict[int, AttendanceObservation] = {}
        for o in observations:
            prev_o = obs_by_emp.get(o.employee_id)
            if prev_o is None or float(o.confidence) > float(prev_o.confidence):
                obs_by_emp[o.employee_id] = o
        emps_map = {
            e.id: e
            for e in db.query(Employee)
            .filter(Employee.id.in_(list(obs_by_emp.keys())), Employee.active.is_(True))
            .all()
        }
        existing_logs = {
            row.employee_id: row
            for row in db.query(AttendanceLog)
            .filter(
                AttendanceLog.date_str == date_str,
                AttendanceLog.employee_id.in_(list(emps_map.keys())),
            )
            .all()
        }

        for emp_id, obs in obs_by_emp.items():
            emp = emps_map.get(emp_id)
            if emp is None:
                continue
            log = existing_logs.get(emp_id)

            if log is None:
                # Zero-False-Arrival Confirmation Gate:
                # - High-confidence Tier-1 frontal biometric match (>=0.52) confirms immediately.
                # - Lower-confidence (<0.52) brand-new arrival MUST be sustained across >=2 consecutive
                #   sightings spanning >=1.5s (gap <=8s) before writing AttendanceLog & firing Telegram alert!
                p_key = (date_str, emp_id)
                obs_conf = float(obs.confidence)
                if obs_conf < 0.52:
                    prev_p = _PENDING_ARRIVALS.get(p_key)
                    if prev_p is None or (now - prev_p[1]).total_seconds() > 8.0 or (now - prev_p[1]).total_seconds() < 0.0:
                        _PENDING_ARRIVALS[p_key] = (now, now, 1)
                        continue
                    first_p, _, hits_p = prev_p
                    new_hits = hits_p + 1
                    _PENDING_ARRIVALS[p_key] = (first_p, now, new_hits)
                    if new_hits < 2 or (now - first_p).total_seconds() < 1.5:
                        continue
                _PENDING_ARRIVALS.pop(p_key, None)
                seen_emp_ids.add(emp_id)
                shift_dt = _parse_shift_hhmm(emp.shift_start_time, local_now, fallback_hour=10)
                early_threshold = abs(int(getattr(settings, "early_arrival_threshold_minutes", 15)))

                delta_mins = int((local_now - shift_dt).total_seconds() // 60)
                if delta_mins > emp.grace_minutes:
                    status = "LATE"
                    late_mins = delta_mins
                elif delta_mins < -early_threshold:
                    status = "EARLY"
                    late_mins = 0
                else:
                    status = "ON_TIME"
                    late_mins = max(0, delta_mins)

                log = AttendanceLog(
                    employee_id=emp.id,
                    date_str=date_str,
                    camera_id=camera_id,
                    first_seen_at=now,
                    last_seen_at=now,
                    active_session_start=now,
                    exit_at=None,
                    accumulated_seconds=0.0,
                    is_currently_present=True,
                    visit_count=1,
                    status=status,
                    late_minutes=late_mins,
                    match_confidence=float(obs.confidence),
                    owner_notified=bool(emp.notify_owner_on_arrival),
                    last_zone_id=track_to_desk_zone.get(int(obs.track_id)),
                    current_activity=str(getattr(obs, "current_activity", "") or "")[:64],
                )
                db.add(log)
                db.flush()
                db.add(
                    AttendanceSession(
                        attendance_log_id=log.id,
                        employee_id=emp.id,
                        date_str=date_str,
                        camera_id=camera_id,
                        in_at=now,
                        out_at=None,
                        duration_seconds=0.0,
                        status="ACTIVE",
                    )
                )
                changed = True

                if emp.notify_owner_on_arrival:
                    time_str = local_now.strftime("%H:%M")
                    role_tag = " (Cleaning)" if emp.role == "cleaning" else ""
                    if status == "LATE":
                        msg = f"{emp.name}{role_tag} reached office LATE at {time_str} (+{late_mins}m past {emp.shift_start_time})."
                        sev = "warning"
                    else:
                        msg = f"{emp.name}{role_tag} has reached office at {time_str} ({status.replace('_', ' ')})."
                        sev = "info"
                    alert = AlertEvent(
                        zone_id=None,
                        zone_name=f"{emp.role.title()} Arrival",
                        camera_id=camera_id,
                        event_type="EMPLOYEE_ARRIVED",
                        severity=sev,
                        message=msg,
                        status="ACTIVE",
                        created_at=now,
                    )
                    db.add(alert)
                    created_alerts.append(alert)
            else:
                seen_emp_ids.add(emp_id)
                _PENDING_ARRIVALS.pop((date_str, emp_id), None)
                if not log.is_currently_present:
                    prev_dep_route = str(getattr(log, "last_departure_route", "") or "")
                    prev_exit_notified = bool(getattr(log, "exit_alert_sent", False))
                    prev_out_dt = log.exit_at or log.last_seen_at
                    existing_sess_count = (
                        db.query(AttendanceSession.id)
                        .filter(AttendanceSession.attendance_log_id == log.id)
                        .count()
                    )
                    if existing_sess_count == 0:
                        prior_out = log.exit_at or log.last_seen_at
                        db.add(
                            AttendanceSession(
                                attendance_log_id=log.id,
                                employee_id=emp.id,
                                date_str=date_str,
                                camera_id=log.camera_id,
                                in_at=log.first_seen_at,
                                out_at=prior_out,
                                duration_seconds=max(0.0, float(log.accumulated_seconds)),
                                status="COMPLETED",
                            )
                        )
                    # Close any orphaned unclosed session before opening the new re-entry session
                    open_sessions = (
                        db.query(AttendanceSession)
                        .filter(
                            AttendanceSession.attendance_log_id == log.id,
                            AttendanceSession.out_at.is_(None),
                        )
                        .all()
                    )
                    for osess in open_sessions:
                        osess.out_at = log.last_seen_at
                        osess.duration_seconds = max(0.0, (log.last_seen_at - osess.in_at).total_seconds())
                        osess.status = "COMPLETED"

                    log.is_currently_present = True
                    log.active_session_start = now
                    log.exit_at = None
                    log.exit_alert_sent = False
                    log.visit_count += 1
                    db.add(
                        AttendanceSession(
                            attendance_log_id=log.id,
                            employee_id=emp.id,
                            date_str=date_str,
                            camera_id=camera_id,
                            in_at=now,
                            out_at=None,
                            duration_seconds=0.0,
                            status="ACTIVE",
                        )
                    )
                    # Reset shift_summary_sent if employee returned after shift end (e.g. past 19:00)
                    if (getattr(settings, "shift_summary_sent_date", "") or "") == date_str:
                        try:
                            sent_list = json.loads(getattr(settings, "shift_summary_sent_emp_ids_json", "[]") or "[]")
                            if emp.id in sent_list:
                                settings.shift_summary_sent_emp_ids_json = json.dumps(
                                    [int(x) for x in sent_list if int(x) != int(emp.id)]
                                )
                        except Exception:
                            pass
                    # 24/7 Return Alert: fire whenever an exit alert was previously sent (Main Door OR 3m Safety Net!)
                    if emp.notify_owner_on_arrival and prev_exit_notified:
                        ret_time_str = local_now.strftime("%H:%M")
                        away_sec = max(0.0, (now - prev_out_dt).total_seconds()) if prev_out_dt else 0.0
                        away_txt = _fmt_duration_compact(away_sec)
                        ret_alert = AlertEvent(
                            zone_id=None,
                            zone_name="Main Door Return",
                            camera_id=camera_id,
                            event_type="EMPLOYEE_RETURNED",
                            severity="info",
                            message=f"{emp.name} returned via Main Door at {ret_time_str} (away {away_txt} — timer resumed).",
                            status="ACTIVE",
                            created_at=now,
                        )
                        db.add(ret_alert)
                        created_alerts.append(ret_alert)
                    changed = True
                log.last_seen_at = now
                log.camera_id = camera_id
                log.last_departure_route = ""
                obs_zone_id = track_to_desk_zone.get(int(obs.track_id))
                if obs_zone_id is not None:
                    log.last_zone_id = obs_zone_id
                if getattr(obs, "current_activity", ""):
                    log.current_activity = str(obs.current_activity)[:64]
                if float(obs.confidence) > log.match_confidence:
                    log.match_confidence = float(obs.confidence)
                log.updated_at = now

    # Check active present records for automatic exit (DB-verified door-aware when entry_exit gate exists)
    db_has_entry_exit = (
        db.query(Zone.id)
        .filter(Zone.camera_id == camera_id, Zone.zone_type == "entry_exit")
        .first()
        is not None
    )
    effective_exit_gate = bool(exit_gate_configured or db_has_entry_exit)
    exit_grace = max(5.0, float(settings.attendance_exit_grace_seconds))
    raw_inner_grace = float(getattr(settings, "inner_room_grace_seconds", 0.0) or 0.0)
    main_door_set = set(departed_via_main_door_emp_ids or [])
    inner_door_set = set(inner_room_emp_ids or [])
    # Strictly isolate exit sweeps to rows belonging to THIS camera_id so Camera 2 (without entry_exit)
    # can NEVER clock out Camera 1's INNER_DOOR or desk-grace employees!
    present_rows = (
        db.query(AttendanceLog)
        .filter(
            AttendanceLog.date_str == date_str,
            AttendanceLog.camera_id == camera_id,
            AttendanceLog.is_currently_present.is_(True),
        )
        .all()
    )
    occupied_desk_ids = {
        zid
        for (zid,) in db.query(Zone.id)
        .filter(Zone.camera_id == camera_id, Zone.zone_type == "desk", Zone.state == "OCCUPIED")
        .all()
    }
    # Exclude INNER_DOOR employees (invisible on main-room camera) from cam_present_count
    # so anyone in the Inner Room NEVER breaks desk-occupancy grace for seated main-room staff!
    cam_present_count = sum(
        1
        for pr in present_rows
        if str(getattr(pr, "last_departure_route", "") or "") != "INNER_DOOR"
        and pr.employee_id not in inner_door_set
    )
    for row in present_rows:
        if row.employee_id in seen_emp_ids:
            continue
        if effective_exit_gate:
            # Cross-camera isolation: only apply this camera's door tags to employees tracked on this camera
            if row.camera_id == camera_id:
                if row.employee_id in main_door_set:
                    if row.last_departure_route == "INNER_DOOR":
                        # Employee worked in Inner Room then walked straight out Main Door:
                        # stamp actual Main-Door exit time (now) so worked hours & exit time are 100% accurate!
                        row.last_seen_at = now
                    row.last_departure_route = "MAIN_EXIT"
                elif row.employee_id in inner_door_set:
                    row.last_departure_route = "INNER_DOOR"
            if row.last_departure_route == "MAIN_EXIT":
                effective_grace: Optional[float] = min(exit_grace, 15.0)
            elif row.last_departure_route == "INNER_DOOR":
                # STRICT RULE: Inner Door employees NEVER clock OUT or alert until seen leaving via Main Door!
                effective_grace = max(exit_grace, raw_inner_grace) if raw_inner_grace > 0.0 else None
            else:
                # Unclassified absence: pause DB session only after exit_grace (NEVER sends Telegram exit!)
                effective_grace = exit_grace
        else:
            effective_grace = exit_grace
        if effective_grace is None:
            continue
        if (
            row.camera_id == camera_id
            and not row.last_departure_route
            and row.last_zone_id is not None
            and row.last_zone_id in occupied_desk_ids
            and (active_person_count is not None and active_person_count >= cam_present_count)
        ):
            effective_grace = min(300.0, max(effective_grace, 180.0))
        absent_sec = (now - row.last_seen_at).total_seconds()
        if absent_sec >= effective_grace:
            row.accumulated_seconds += max(0.0, (row.last_seen_at - row.active_session_start).total_seconds())
            row.is_currently_present = False
            row.exit_at = row.last_seen_at
            row.updated_at = now
            open_sessions = (
                db.query(AttendanceSession)
                .filter(
                    AttendanceSession.attendance_log_id == row.id,
                    AttendanceSession.out_at.is_(None),
                )
                .all()
            )
            if open_sessions:
                for sess in open_sessions:
                    sess.out_at = row.last_seen_at
                    sess.duration_seconds = max(0.0, (row.last_seen_at - sess.in_at).total_seconds())
                    sess.status = "COMPLETED"
            else:
                db.add(
                    AttendanceSession(
                        attendance_log_id=row.id,
                        employee_id=row.employee_id,
                        date_str=row.date_str,
                        camera_id=row.camera_id,
                        in_at=row.active_session_start,
                        out_at=row.last_seen_at,
                        duration_seconds=max(0.0, (row.last_seen_at - row.active_session_start).total_seconds()),
                        status="COMPLETED",
                    )
                )
            # NOTE: NO instant 15s Telegram exit spam! `dispatch_due_main_door_away_alerts()` fires
            # EMPLOYEE_DEPARTED via Path 1 (MAIN_EXIT after main_door_away_alert_minutes) or Path 2 (3m safety net).
            changed = True

    # Retroactive MAIN_EXIT Upgrade: if an employee's desk track paused (>45s unclassified) right before
    # walking out Main Door, still stamp MAIN_EXIT so the fast 60s exit alert fires immediately!
    if effective_exit_gate and main_door_set:
        paused_unclassified = (
            db.query(AttendanceLog)
            .filter(
                AttendanceLog.date_str == date_str,
                AttendanceLog.camera_id == camera_id,
                AttendanceLog.is_currently_present.is_(False),
                AttendanceLog.last_departure_route == "",
                AttendanceLog.exit_alert_sent.is_(False),
                AttendanceLog.employee_id.in_(list(main_door_set)),
            )
            .all()
        )
        for prow in paused_unclassified:
            if prow.employee_id not in seen_emp_ids:
                prow.last_departure_route = "MAIN_EXIT"
                # Keep recent pause exit_at (exact departure timestamp); only reset if missing or >3m stale!
                if prow.exit_at is None or (now - prow.exit_at).total_seconds() > 180.0:
                    prow.exit_at = now
                    prow.last_seen_at = now
                prow.updated_at = now
                changed = True

    # Retroactive INNER_DOOR Override: if Vision Engine confirmed an employee entered INNER_DOOR
    # (e.g. via Physical Inner-Door Crossing Correlator after a mid-walk drop near Main Door),
    # immediately cancel any pending un-alerted MAIN_EXIT and keep them Present (zero false Telegram exit!).
    if effective_exit_gate and inner_door_set:
        inner_override_rows = (
            db.query(AttendanceLog)
            .filter(
                AttendanceLog.date_str == date_str,
                AttendanceLog.camera_id == camera_id,
                AttendanceLog.exit_alert_sent.is_(False),
                AttendanceLog.employee_id.in_(list(inner_door_set)),
            )
            .all()
        )
        for irow in inner_override_rows:
            if irow.employee_id in seen_emp_ids or irow.employee_id in main_door_set:
                continue
            if irow.last_departure_route != "INNER_DOOR" or not irow.is_currently_present:
                irow.last_departure_route = "INNER_DOOR"
                if not irow.is_currently_present:
                    # Close any orphaned unclosed session, update last_seen_at, and increment visit_count cleanly
                    orphan_sessions = (
                        db.query(AttendanceSession)
                        .filter(
                            AttendanceSession.attendance_log_id == irow.id,
                            AttendanceSession.out_at.is_(None),
                        )
                        .all()
                    )
                    for osess in orphan_sessions:
                        osess.out_at = max(osess.in_at, irow.last_seen_at)
                        osess.duration_seconds = max(0.0, (osess.out_at - osess.in_at).total_seconds())
                        osess.status = "COMPLETED"
                    irow.is_currently_present = True
                    irow.exit_at = None
                    irow.active_session_start = now
                    irow.last_seen_at = now
                    irow.visit_count = int(irow.visit_count or 0) + 1
                    db.add(
                        AttendanceSession(
                            attendance_log_id=irow.id,
                            employee_id=irow.employee_id,
                            date_str=irow.date_str,
                            camera_id=irow.camera_id,
                            in_at=now,
                            out_at=None,
                            duration_seconds=0.0,
                            status="ACTIVE",
                        )
                    )
                irow.updated_at = now
                changed = True

    if created_alerts or changed or seen_emp_ids:
        db.commit()
        for alert in created_alerts:
            db.refresh(alert)

    return changed, created_alerts


def process_unassigned_call_alerts(
    db: Session,
    camera_id: int,
    camera_name: str,
    calls: list[UnassignedCallObservation],
    now: Optional[datetime] = None,
) -> list[AlertEvent]:
    """Create a deduplicated CALLING_WAITER alert when no table zones exist on the camera."""
    if not calls:
        return []
    has_zones = (
        db.query(Zone.id)
        .filter(Zone.camera_id == camera_id, ~Zone.zone_type.in_(list(NON_OCCUPANCY_ZONE_TYPES)))
        .first()
        is not None
    )
    if has_zones:
        return []
    now = now or utcnow()
    existing = (
        db.query(AlertEvent)
        .filter(
            AlertEvent.camera_id == camera_id,
            AlertEvent.zone_id.is_(None),
            AlertEvent.event_type == "CALLING_WAITER",
            AlertEvent.status == "ACTIVE",
        )
        .order_by(AlertEvent.created_at.desc())
        .first()
    )
    if existing:
        age_sec = (now - existing.created_at).total_seconds()
        if age_sec < 45.0:
            return []
        # Auto-resolve stale un-zoned floor call (>45s old) so fresh hand raises always fire live alerts
        existing.status = "RESOLVED"
        existing.resolved_at = now
        existing.resolved_by = "Auto-Refreshed"

    call = calls[0]
    pose_json = json.dumps(call.pose_sequence) if call.pose_sequence else None
    alert = AlertEvent(
        zone_id=None,
        zone_name=f"{camera_name} (Floor Call)",
        camera_id=camera_id,
        event_type="CALLING_WAITER",
        severity="critical",
        message=f"{camera_name} detected hand raise (Track #{call.track_id}). Draw zones on /calibrate for seat names.",
        status="ACTIVE",
        pose_sequence_json=pose_json,
        created_at=now,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return [alert]


def _fmt_duration_compact(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rmins = divmod(mins, 60)
    return f"{hrs}h {rmins}m" if rmins else f"{hrs}h"


def _fmt_utc_local_24h(dt: datetime) -> str:
    loc = dt.replace(tzinfo=timezone.utc).astimezone()
    return loc.strftime("%H:%M")


def process_phone_usage_sessions(
    db: Session,
    camera_id: int,
    persons: list[Any],
    settings: SystemSettings,
    now: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
) -> list[AlertEvent]:
    """Persist per-person phone intervals in SQLite and fire PHONE_USAGE_ALERT once at >= threshold."""
    now = now or utcnow()
    local_now = local_now_override or now.replace(tzinfo=timezone.utc).astimezone()
    date_str = local_now.strftime("%Y-%m-%d")
    if int(camera_id or 0) <= 0:
        return []
    merge_sec = max(5.0, float(getattr(settings, "phone_session_merge_seconds", 15.0) or 15.0))
    alert_enabled = bool(getattr(settings, "phone_alert_enabled", True))
    alert_thresh_sec = max(10.0, float(getattr(settings, "phone_alert_minutes", 5.0) or 5.0) * 60.0)

    cam_row = db.query(Camera.name).filter(Camera.id == camera_id).first()
    cam_name = str(cam_row[0]) if cam_row else f"Camera {camera_id}"

    created_alerts: list[AlertEvent] = []
    phone_keys_now: set[str] = set()
    dirty = False

    # Load today's active/recent phone sessions once
    recent_rows = (
        db.query(PhoneUsageSession)
        .filter(
            PhoneUsageSession.date_str == date_str,
            PhoneUsageSession.camera_id == camera_id,
        )
        .order_by(PhoneUsageSession.started_at.desc())
        .all()
    )
    latest_by_key: dict[str, PhoneUsageSession] = {}
    for row in recent_rows:
        if row.person_key not in latest_by_key:
            latest_by_key[row.person_key] = row

    for p in persons:
        on_phone = bool(getattr(p, "on_phone", False) if not isinstance(p, dict) else p.get("on_phone", False))
        emp_id_raw = getattr(p, "employee_id", None) if not isinstance(p, dict) else p.get("employee_id")
        emp_id = int(emp_id_raw) if emp_id_raw is not None else None
        tid = int(getattr(p, "track_id", 0) if not isinstance(p, dict) else p.get("track_id", 0))
        pname = str((getattr(p, "name", None) if not isinstance(p, dict) else p.get("name")) or f"Person {tid}").strip()
        evidence = str((getattr(p, "phone_evidence", "") if not isinstance(p, dict) else p.get("phone_evidence", "")) or "")[:64]

        pkey = f"emp:{emp_id}" if emp_id is not None else f"tid:{camera_id}:{tid}"
        if not on_phone:
            continue
        phone_keys_now.add(pkey)

        sess = latest_by_key.get(pkey)
        if sess is None and emp_id is not None:
            # Also check cross-camera active session for recognized employee
            sess = (
                db.query(PhoneUsageSession)
                .filter(
                    PhoneUsageSession.date_str == date_str,
                    PhoneUsageSession.employee_id == emp_id,
                )
                .order_by(PhoneUsageSession.started_at.desc())
                .first()
            )
            if sess is not None:
                latest_by_key[pkey] = sess
        # Seamless anonymous->employee handoff: if this track was using a phone as `tid:{cam}:{tid}`
        # and just face-locked to `emp:{emp_id}`, promote that recent anonymous session instead of resetting to 0s!
        if emp_id is not None and (sess is None or (now - sess.last_phone_at).total_seconds() > merge_sec):
            anon_key = f"tid:{camera_id}:{tid}"
            anon_sess = latest_by_key.get(anon_key)
            if anon_sess is not None and (now - anon_sess.last_phone_at).total_seconds() <= merge_sec:
                anon_sess.employee_id = emp_id
                anon_sess.person_key = pkey
                anon_sess.person_name = pname
                latest_by_key.pop(anon_key, None)
                latest_by_key[pkey] = anon_sess
                sess = anon_sess

        gap_from_last = (now - sess.last_phone_at).total_seconds() if sess is not None else float("inf")
        if sess is not None and 0.0 <= gap_from_last <= merge_sec:
            step_dt = max(0.0, gap_from_last)
            was_paused_off_phone = sess.ended_at is not None
            sess.is_active = True
            sess.ended_at = None
            sess.last_phone_at = now
            sess.camera_id = camera_id
            sess.person_name = pname
            if evidence:
                sess.evidence = evidence
            # Never bill confirmed off-phone pause gaps as active phone usage (cap resume increment to <=1.0s)!
            # Active continuous ticks are already strictly bounded by 0 <= gap_from_last <= merge_sec.
            if was_paused_off_phone:
                sess.duration_seconds = float(sess.duration_seconds) + min(1.0, step_dt)
            else:
                sess.duration_seconds = float(sess.duration_seconds) + step_dt
            sess.updated_at = now
            dirty = True
        else:
            # Finalize any stale unclosed session from a prior disconnect/sleep before opening a fresh session
            if sess is not None and sess.is_active:
                sess.is_active = False
                sess.ended_at = sess.last_phone_at
                sess.updated_at = now
            sess = PhoneUsageSession(
                employee_id=emp_id,
                person_key=pkey,
                person_name=pname,
                date_str=date_str,
                camera_id=camera_id,
                started_at=now,
                last_phone_at=now,
                ended_at=None,
                duration_seconds=0.0,
                is_active=True,
                alert_sent=False,
                evidence=evidence,
            )
            db.add(sess)
            db.flush()
            latest_by_key[pkey] = sess
            dirty = True

        if alert_enabled and not sess.alert_sent and sess.duration_seconds >= alert_thresh_sec:
            sess.alert_sent = True
            dur_txt = _fmt_duration_compact(sess.duration_seconds)
            start_txt = _fmt_utc_local_24h(sess.started_at)
            alert = AlertEvent(
                zone_id=None,
                zone_name="Phone Monitor",
                camera_id=camera_id,
                event_type="PHONE_USAGE_ALERT",
                severity="warning",
                message=(
                    f"{pname} is on phone for {dur_txt} "
                    f"(started at {start_txt} · cam: {cam_name})."
                ),
                status="ACTIVE",
                created_at=now,
            )
            db.add(alert)
            created_alerts.append(alert)
            dirty = True

    # Freeze off-phone sessions immediately at last_phone_at and preserve updated_at as pause-start timestamp
    for row in recent_rows:
        if not row.is_active or row.person_key in phone_keys_now:
            continue
        if row.ended_at is None:
            row.ended_at = row.last_phone_at
            row.updated_at = now
            dirty = True
        if (now - row.last_phone_at).total_seconds() >= merge_sec:
            row.is_active = False
            row.ended_at = row.last_phone_at
            dirty = True

    if dirty:
        db.commit()
        for alert in created_alerts:
            db.refresh(alert)
    return created_alerts


def enrich_monitor_summary_from_db(
    db: Session,
    camera_id: int,
    mon_dict: dict[str, Any],
    now: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
) -> dict[str, Any]:
    """Replace ephemeral track-lifetime timers with true DB-backed daily dwell & exact phone logs."""
    now = now or utcnow()
    local_now = local_now_override or now.replace(tzinfo=timezone.utc).astimezone()
    date_str = local_now.strftime("%Y-%m-%d")
    persons = list(mon_dict.get("persons") or [])
    if not persons:
        return mon_dict

    emp_ids = sorted({int(p["employee_id"]) for p in persons if p.get("employee_id") is not None})
    att_by_emp: dict[int, AttendanceLog] = {}
    if emp_ids:
        for log in (
            db.query(AttendanceLog)
            .filter(AttendanceLog.date_str == date_str, AttendanceLog.employee_id.in_(emp_ids))
            .all()
        ):
            att_by_emp[int(log.employee_id)] = log

    person_keys = [
        f"emp:{int(p['employee_id'])}" if p.get("employee_id") is not None else f"tid:{camera_id}:{int(p.get('track_id', 0))}"
        for p in persons
    ]
    sess_rows = (
        db.query(PhoneUsageSession)
        .filter(
            PhoneUsageSession.date_str == date_str,
            PhoneUsageSession.person_key.in_(person_keys),
        )
        .order_by(PhoneUsageSession.started_at.desc())
        .all()
    )
    sess_by_key: dict[str, list[PhoneUsageSession]] = {}
    for s in sess_rows:
        sess_by_key.setdefault(s.person_key, []).append(s)

    for p, pkey in zip(persons, person_keys):
        emp_id_raw = p.get("employee_id")
        if emp_id_raw is not None:
            att = att_by_emp.get(int(emp_id_raw))
            if att is not None:
                p["first_seen_at"] = att.first_seen_at.isoformat()
                total_span_s = max(0.0, (now - att.first_seen_at).total_seconds())
                p["total_day_dwell_seconds"] = round(max(float(p.get("dwell_seconds", 0.0)), total_span_s), 1)
                p["dwell_seconds"] = p["total_day_dwell_seconds"]
        if not p.get("total_day_dwell_seconds"):
            p["total_day_dwell_seconds"] = round(float(p.get("dwell_seconds", 0.0)), 1)

        s_list = sess_by_key.get(pkey, [])
        if s_list:
            total_phone_s = 0.0
            active_start: Optional[datetime] = None
            active_dur = 0.0
            recent_out: list[dict[str, Any]] = []
            is_live_on_phone = bool(p.get("on_phone", False))
            for s in s_list:
                # Only tick live duration forward when the person is ACTUALLY on phone right now (not paused/idle!)
                actively_using = bool(is_live_on_phone and s.is_active and s.ended_at is None)
                dur = (
                    float(s.duration_seconds) + max(0.0, (now - s.last_phone_at).total_seconds())
                    if actively_using
                    else float(s.duration_seconds)
                )
                total_phone_s += max(0.0, dur)
                if actively_using and active_start is None:
                    active_start = s.started_at
                    active_dur = dur
                if len(recent_out) < 5:
                    recent_out.append(
                        {
                            "id": int(s.id),
                            "started_at": s.started_at.isoformat(),
                            "ended_at": s.ended_at.isoformat() if s.ended_at is not None else None,
                            "duration_seconds": round(max(0.0, dur), 1),
                            "is_active": actively_using,
                            "evidence": str(s.evidence or ""),
                        }
                    )
            p["phone_seconds"] = round(total_phone_s, 1)
            p["current_phone_started_at"] = active_start.isoformat() if active_start else None
            p["current_phone_session_seconds"] = round(active_dur, 1)
            p["recent_phone_sessions"] = list(reversed(recent_out))
    mon_dict["persons"] = persons
    return mon_dict
