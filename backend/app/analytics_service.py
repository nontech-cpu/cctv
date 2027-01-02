"""Enterprise analytics, 24h activity timelines, spatial heatmap, unknown-visitor security,
smart zone overlap/suggest audit, and AI self-diagnostics (zero hardcoding, 100% real SQLite/RAM data)."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.models import (
    ActivityFeedback,
    ActivityInterval,
    AlertEvent,
    AttendanceLog,
    AttendanceSession,
    Camera,
    Employee,
    PhoneUsageSession,
    SpatialHeatmapDay,
    SystemSettings,
    Zone,
    utcnow,
)

# In-memory dwell trackers for Unknown Visitor detection (per camera, per track_id / cluster)
_unknown_track_first_seen: dict[tuple[int, int], datetime] = {}
_unknown_track_last_seen: dict[tuple[int, int], datetime] = {}
_unknown_last_alert_at: dict[int, datetime] = {}
_unknown_alerted_tracks: set[tuple[int, int]] = set()
_unknown_alerted_clusters_by_day: set[tuple[str, int, str]] = set()


def reset_unknown_visitor_state() -> None:
    """Clear in-memory unknown visitor tracking state (useful in tests)."""
    _unknown_track_first_seen.clear()
    _unknown_track_last_seen.clear()
    _unknown_last_alert_at.clear()
    _unknown_alerted_tracks.clear()
    _unknown_alerted_clusters_by_day.clear()


def _parse_hhmm_minutes(hhmm: str, default_mins: int) -> int:
    try:
        h_s, m_s = (hhmm or "").strip().split(":")
        h, m = int(h_s), int(m_s)
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h * 60 + m
    except Exception:
        pass
    return default_mins


def is_within_office_hours(local_now: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    """Return True if local_now falls inside [start_hhmm, end_hhmm) (supports overnight windows)."""
    cur_m = local_now.hour * 60 + local_now.minute
    start_m = _parse_hhmm_minutes(start_hhmm, 9 * 60)
    end_m = _parse_hhmm_minutes(end_hhmm, 20 * 60)
    if start_m <= end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def _fmt_24h(dt: Optional[datetime]) -> str:
    if dt is None:
        return ""
    loc = dt.replace(tzinfo=timezone.utc).astimezone()
    return loc.strftime("%H:%M")


def _fmt_dur(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rmins = divmod(mins, 60)
    return f"{hrs}h {rmins}m" if rmins else f"{hrs}h"


def _person_attr(p: Any, key: str, default: Any = None) -> Any:
    return p.get(key, default) if isinstance(p, dict) else getattr(p, key, default)


# ---------------------------------------------------------------------------
# Feature #2: Transition-only ActivityInterval persistence
# ---------------------------------------------------------------------------

def record_activity_transitions(
    db: Session,
    camera_id: int,
    persons: list[Any],
    now: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
    stale_close_seconds: float = 20.0,
) -> int:
    """Persist per-person activity intervals strictly on state transitions (minimal DB writes)."""
    now = now or utcnow()
    local_now = local_now_override or now.replace(tzinfo=timezone.utc).astimezone()
    date_str = local_now.strftime("%Y-%m-%d")

    active_rows = (
        db.query(ActivityInterval)
        .filter(
            ActivityInterval.date_str == date_str,
            ActivityInterval.camera_id == camera_id,
            ActivityInterval.is_active.is_(True),
        )
        .all()
    )
    active_by_key: dict[str, ActivityInterval] = {}
    for row in active_rows:
        active_by_key[row.person_key] = row

    seen_keys: set[str] = set()
    dirty_count = 0

    for p in persons:
        emp_id_raw = _person_attr(p, "employee_id")
        emp_id = int(emp_id_raw) if emp_id_raw is not None else None
        tid = int(_person_attr(p, "track_id", 0) or 0)
        pname = str(_person_attr(p, "name") or f"Person {tid}").strip()[:120]
        act = str(_person_attr(p, "activity") or "Sitting").strip()[:64] or "Sitting"
        if bool(_person_attr(p, "on_phone", False)):
            act = "On Phone"
        evidence = str(_person_attr(p, "activity_reason") or _person_attr(p, "phone_evidence") or "").strip()[:96]
        pkey = f"emp:{emp_id}" if emp_id is not None else f"tid:{camera_id}:{tid}"
        seen_keys.add(pkey)

        cur = active_by_key.get(pkey)
        if cur is not None and cur.activity == act:
            cur.last_seen_at = now
            cur.person_name = pname
            if evidence:
                cur.evidence = evidence
            cur.duration_seconds = max(0.0, (now - cur.started_at).total_seconds())
            dirty_count += 1
        else:
            if cur is not None:
                cur.is_active = False
                cur.ended_at = now
                cur.duration_seconds = max(0.0, (now - cur.started_at).total_seconds())
            new_row = ActivityInterval(
                employee_id=emp_id,
                person_key=pkey,
                person_name=pname,
                date_str=date_str,
                camera_id=camera_id,
                activity=act,
                evidence=evidence,
                started_at=now,
                last_seen_at=now,
                ended_at=None,
                duration_seconds=0.0,
                is_active=True,
            )
            db.add(new_row)
            active_by_key[pkey] = new_row
            dirty_count += 1

    # Close stale active intervals when a person disappears from camera
    for row in active_rows:
        if row.person_key in seen_keys:
            continue
        if (now - row.last_seen_at).total_seconds() >= stale_close_seconds:
            row.is_active = False
            row.ended_at = row.last_seen_at
            row.duration_seconds = max(0.0, (row.last_seen_at - row.started_at).total_seconds())
            dirty_count += 1

    if dirty_count > 0:
        db.commit()
    return dirty_count


# ---------------------------------------------------------------------------
# Feature #1: Spatial 16x9 Thermal Heatmap Persistence & Retrieval
# ---------------------------------------------------------------------------

def merge_spatial_heatmap_delta(
    db: Session,
    camera_id: int,
    grid_w: int,
    grid_h: int,
    delta_cells: list[float],
    sample_count: int = 0,
    date_str: Optional[str] = None,
) -> Optional[SpatialHeatmapDay]:
    """Accumulate normalized 16x9 dwell delta into today's SQLite row (< 2 KB/day)."""
    expected_len = grid_w * grid_h
    if expected_len <= 0 or len(delta_cells) != expected_len:
        return None
    if sample_count <= 0 and sum(max(0.0, float(v)) for v in delta_cells) <= 0.0:
        return None

    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    row = (
        db.query(SpatialHeatmapDay)
        .filter(SpatialHeatmapDay.camera_id == camera_id, SpatialHeatmapDay.date_str == target_date)
        .first()
    )
    if row is None:
        cells = [round(max(0.0, float(v)), 3) for v in delta_cells]
        row = SpatialHeatmapDay(
            camera_id=camera_id,
            date_str=target_date,
            grid_w=grid_w,
            grid_h=grid_h,
            cells_json=json.dumps(cells),
            sample_count=max(0, int(sample_count)),
        )
        db.add(row)
    else:
        try:
            existing = json.loads(row.cells_json)
            if not isinstance(existing, list) or len(existing) != expected_len:
                existing = [0.0] * expected_len
        except Exception:
            existing = [0.0] * expected_len
        merged = [round(max(0.0, float(existing[i]) + max(0.0, float(delta_cells[i]))), 3) for i in range(expected_len)]
        row.grid_w = grid_w
        row.grid_h = grid_h
        row.cells_json = json.dumps(merged)
        row.sample_count += max(0, int(sample_count))
    db.commit()
    db.refresh(row)
    return row


def get_spatial_heatmap(
    db: Session,
    camera_id: int,
    date_str: Optional[str] = None,
) -> dict[str, Any]:
    """Return normalized [0..1] heatmap cells + raw counts for rendering on live feed / calibrator."""
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    row = (
        db.query(SpatialHeatmapDay)
        .filter(SpatialHeatmapDay.camera_id == camera_id, SpatialHeatmapDay.date_str == target_date)
        .first()
    )
    if row is None:
        return {
            "camera_id": camera_id,
            "date_str": target_date,
            "grid_w": 16,
            "grid_h": 9,
            "cells": [0.0] * (16 * 9),
            "raw_cells": [0.0] * (16 * 9),
            "max_value": 0.0,
            "sample_count": 0,
        }
    try:
        raw_cells = [max(0.0, float(v)) for v in json.loads(row.cells_json)]
    except Exception:
        raw_cells = [0.0] * (row.grid_w * row.grid_h)
    max_val = max(raw_cells, default=0.0)
    norm_cells = [round(v / max_val, 4) if max_val > 1e-6 else 0.0 for v in raw_cells]
    return {
        "camera_id": camera_id,
        "date_str": target_date,
        "grid_w": row.grid_w,
        "grid_h": row.grid_h,
        "cells": norm_cells,
        "raw_cells": [round(v, 2) for v in raw_cells],
        "max_value": round(max_val, 2),
        "sample_count": int(row.sample_count),
    }


# ---------------------------------------------------------------------------
# Feature #6: Unknown Visitor / Intruder Detection Mode (Zero Extra AI Model)
# ---------------------------------------------------------------------------

def evaluate_unknown_visitor_alerts(
    db: Session,
    camera_id: int,
    camera_name: str,
    persons: list[Any],
    settings: SystemSettings,
    now: Optional[datetime] = None,
    local_now_override: Optional[datetime] = None,
) -> list[AlertEvent]:
    """Alert when an un-enrolled person lingers >= dwell_seconds (instant Telegram photo if unknown_face_telegram_enabled)."""
    visitor_on = bool(getattr(settings, "unknown_visitor_alert_enabled", False))
    tg_photo_on = bool(getattr(settings, "unknown_face_telegram_enabled", False))
    if not visitor_on and not tg_photo_on:
        return []
    now = now or utcnow()
    local_now = local_now_override or now.replace(tzinfo=timezone.utc).astimezone()

    after_hours_only = bool(getattr(settings, "unknown_visitor_after_hours_only", False))
    start_hhmm = str(getattr(settings, "office_hours_start", "09:00") or "09:00")
    end_hhmm = str(getattr(settings, "office_hours_end", "20:00") or "20:00")
    in_office_hours = is_within_office_hours(local_now, start_hhmm, end_hhmm)
    if after_hours_only and in_office_hours:
        return []

    dwell_req = (
        max(12.0, min(20.0, float(getattr(settings, "unknown_visitor_dwell_seconds", 15.0) or 15.0)))
        if (tg_photo_on and not visitor_on)
        else max(3.0, float(getattr(settings, "unknown_visitor_dwell_seconds", 20.0) or 20.0))
    )
    cooldown_sec = max(15.0, float(getattr(settings, "unknown_visitor_cooldown_seconds", 180.0) or 180.0))
    date_str = local_now.strftime("%Y-%m-%d")

    active_unknown_keys: set[tuple[int, int]] = set()
    qualifying: list[tuple[int, str, float, str]] = []

    for p in persons:
        emp_id = _person_attr(p, "employee_id")
        if emp_id is not None:
            continue
        # Strict human authenticity gate: NEVER alert or capture Telegram snapshot for unverified static objects!
        if not bool(_person_attr(p, "human_verified", True)):
            continue
        id_reason = str(_person_attr(p, "id_reason", "") or "").strip().lower()
        if id_reason == "verifying face...":
            continue
        tid = int(_person_attr(p, "track_id", 0) or 0)
        pname = str(_person_attr(p, "name") or f"Person {tid}").strip()
        cluster_id = str(_person_attr(p, "unknown_cluster_id", "") or "").strip() or f"tid:{tid}"
        key = (camera_id, tid)
        active_unknown_keys.add(key)
        first_dt = _unknown_track_first_seen.setdefault(key, now)
        _unknown_track_last_seen[key] = now
        if key in _unknown_alerted_tracks or (date_str, camera_id, cluster_id) in _unknown_alerted_clusters_by_day:
            continue
        dwell_s = max(0.0, (now - first_dt).total_seconds())
        if dwell_s >= dwell_req:
            qualifying.append((tid, pname, dwell_s, cluster_id))

    # Prune vanished unknown tracks (> 15s unseen) — keep _unknown_alerted_clusters_by_day ALL DAY!
    for k in [k for k in list(_unknown_track_first_seen.keys()) if k[0] == camera_id and k not in active_unknown_keys]:
        last_dt = _unknown_track_last_seen.get(k, now)
        if (now - last_dt).total_seconds() > 15.0:
            _unknown_track_first_seen.pop(k, None)
            _unknown_track_last_seen.pop(k, None)
            _unknown_alerted_tracks.discard(k)

    if not qualifying:
        return []

    last_alert = _unknown_last_alert_at.get(camera_id)
    if last_alert is not None and (now - last_alert).total_seconds() < cooldown_sec:
        return []

    tid, pname, dwell_s, cluster_id = max(qualifying, key=lambda item: item[2])
    _unknown_last_alert_at[camera_id] = now
    _unknown_alerted_tracks.add((camera_id, tid))
    _unknown_alerted_clusters_by_day.add((date_str, camera_id, cluster_id))
    hhmmss = local_now.strftime("%H:%M:%S")
    mode_tag = "After-hours visitor" if not in_office_hours else "Unknown person"
    alert = AlertEvent(
        zone_id=None,
        zone_name=f"{camera_name} (Security)",
        camera_id=camera_id,
        event_type="UNKNOWN_VISITOR_ALERT",
        severity="critical" if not in_office_hours else "warning",
        message=f"{mode_tag} ({pname}) detected at {hhmmss} on {camera_name} (dwell {_fmt_dur(dwell_s)}).",
        status="ACTIVE",
        created_at=now,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return [alert]


# ---------------------------------------------------------------------------
# Feature #8: Smart Zone Overlap & Heatmap Hotspot Auto-Suggest Audit
# ---------------------------------------------------------------------------

def _poly_bbox(pts: list[list[float]]) -> Optional[tuple[float, float, float, float]]:
    if len(pts) < 3:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def audit_and_suggest_zones(
    db: Session,
    camera_id: int,
    date_str: Optional[str] = None,
) -> dict[str, Any]:
    """Detect overlapping saved zones, unused cold zones, and uncovered heatmap hotspots."""
    zones = db.query(Zone).filter(Zone.camera_id == camera_id).all()
    heatmap = get_spatial_heatmap(db, camera_id, date_str=date_str)
    gw, gh = int(heatmap["grid_w"]), int(heatmap["grid_h"])
    raw_cells = heatmap["raw_cells"]
    max_val = float(heatmap["max_value"])

    parsed_zones: list[tuple[Zone, tuple[float, float, float, float]]] = []
    for z in zones:
        try:
            pts = json.loads(z.points_json)
            bb = _poly_bbox(pts)
            if bb is not None:
                parsed_zones.append((z, bb))
        except Exception:
            continue

    overlaps: list[dict[str, Any]] = []
    for i in range(len(parsed_zones)):
        za, bba = parsed_zones[i]
        for j in range(i + 1, len(parsed_zones)):
            zb, bbb = parsed_zones[j]
            iou = _bbox_iou(bba, bbb)
            if iou >= 0.25:
                overlaps.append(
                    {
                        "zone_a_id": za.id,
                        "zone_a_name": za.name,
                        "zone_b_id": zb.id,
                        "zone_b_name": zb.name,
                        "iou": round(iou, 3),
                        "message": f"'{za.name}' overlaps '{zb.name}' ({int(round(iou * 100))}% IoU) — consider tightening boundaries.",
                    }
                )

    cold_zones: list[dict[str, Any]] = []
    if max_val > 0.0:
        for z, bb in parsed_zones:
            if z.zone_type in {"entry_exit", "inner_door"}:
                continue
            hit_sum = 0.0
            for gy in range(gh):
                cy = (gy + 0.5) / gh
                if not (bb[1] <= cy <= bb[3]):
                    continue
                for gx in range(gw):
                    cx = (gx + 0.5) / gw
                    if bb[0] <= cx <= bb[2]:
                        hit_sum += float(raw_cells[gy * gw + gx])
            if hit_sum < max(1.0, max_val * 0.08):
                cold_zones.append(
                    {
                        "zone_id": z.id,
                        "name": z.name,
                        "zone_type": z.zone_type,
                        "message": f"'{z.name}' received almost zero traffic today — verify alignment.",
                    }
                )

    suggestions: list[dict[str, Any]] = []
    if max_val >= 2.0:
        # Find top 3 uncovered hotspot clusters (normalized cells >= 35% of peak)
        visited: set[tuple[int, int]] = set()
        clusters: list[tuple[float, int, int, int, int]] = []
        thresh = max_val * 0.35
        for gy in range(gh):
            for gx in range(gw):
                if (gx, gy) in visited or float(raw_cells[gy * gw + gx]) < thresh:
                    continue
                stack = [(gx, gy)]
                visited.add((gx, gy))
                c_sum = 0.0
                min_x, max_x, min_y, max_y = gx, gx, gy, gy
                while stack:
                    cx_i, cy_i = stack.pop()
                    c_sum += float(raw_cells[cy_i * gw + cx_i])
                    min_x, max_x = min(min_x, cx_i), max(max_x, cx_i)
                    min_y, max_y = min(min_y, cy_i), max(max_y, cy_i)
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx, ny = cx_i + dx, cy_i + dy
                        if 0 <= nx < gw and 0 <= ny < gh and (nx, ny) not in visited:
                            if float(raw_cells[ny * gw + nx]) >= thresh:
                                visited.add((nx, ny))
                                stack.append((nx, ny))
                clusters.append((c_sum, min_x, min_y, max_x, max_y))
        clusters.sort(key=lambda item: item[0], reverse=True)
        for idx, (c_sum, min_x, min_y, max_x, max_y) in enumerate(clusters[:3]):
            rx1 = round(max(0.01, min_x / gw), 4)
            ry1 = round(max(0.01, min_y / gh), 4)
            rx2 = round(min(0.99, (max_x + 1) / gw), 4)
            ry2 = round(min(0.99, (max_y + 1) / gh), 4)
            s_bb = (rx1, ry1, rx2, ry2)
            if any(_bbox_iou(s_bb, z_bb) >= 0.25 for _, z_bb in parsed_zones):
                continue
            suggestions.append(
                {
                    "label": f"Suggested Hotspot {idx + 1}",
                    "zone_type": "desk",
                    "score": round(c_sum / max_val, 2),
                    "points": [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]],
                    "message": "High-dwell area not covered by any saved zone.",
                }
            )

    return {
        "camera_id": camera_id,
        "date_str": heatmap["date_str"],
        "sample_count": heatmap["sample_count"],
        "overlaps": overlaps,
        "cold_zones": cold_zones,
        "suggestions": suggestions,
    }


# ---------------------------------------------------------------------------
# Features #2 & #9: Analytics Overview, 24h Swimlane Timeline & Printable Report
# ---------------------------------------------------------------------------

def _date_list(start_date: str, end_date: str) -> list[str]:
    try:
        d0 = datetime.strptime(start_date, "%Y-%m-%d").date()
        d1 = datetime.strptime(end_date, "%Y-%m-%d").date()
    except Exception:
        today = datetime.now().date()
        return [today.strftime("%Y-%m-%d")]
    if d1 < d0:
        d0, d1 = d1, d0
    span = min(62, (d1 - d0).days)
    return [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(span + 1)]


def compute_analytics_overview(
    db: Session,
    settings: SystemSettings,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    employee_id: Optional[int] = None,
) -> dict[str, Any]:
    """Aggregate real SQLite attendance, activity intervals, phone spikes, and focus scores."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    s_date = start_date or today_str
    e_date = end_date or s_date
    dates = _date_list(s_date, e_date)
    s_date, e_date = dates[0], dates[-1]
    now_utc = utcnow()

    att_q = db.query(AttendanceLog, Employee).join(Employee, AttendanceLog.employee_id == Employee.id).filter(
        AttendanceLog.date_str.in_(dates)
    )
    if employee_id is not None:
        att_q = att_q.filter(AttendanceLog.employee_id == employee_id)
    att_rows = att_q.all()

    act_q = db.query(ActivityInterval).filter(ActivityInterval.date_str.in_(dates))
    if employee_id is not None:
        act_q = act_q.filter(ActivityInterval.employee_id == employee_id)
    act_rows = act_q.all()

    phone_q = db.query(PhoneUsageSession).filter(PhoneUsageSession.date_str.in_(dates))
    if employee_id is not None:
        phone_q = phone_q.filter(PhoneUsageSession.employee_id == employee_id)
    phone_rows = phone_q.all()

    # Dynamic Activity Split (zero hardcoded category whitelist — picks up ANY open-vocab VLM label!)
    activity_seconds: dict[str, float] = {}
    hourly_matrix = [[0.0 for _ in range(24)] for _ in range(7)]  # weekday (Mon=0..Sun=6) x hour (0..23)
    hourly_phone_mins = [0.0 for _ in range(24)]

    today_local_str = datetime.now().strftime("%Y-%m-%d")
    for ar in act_rows:
        if ar.is_active and ar.date_str == today_local_str:
            dur = max(float(ar.duration_seconds), (now_utc - ar.started_at).total_seconds())
        elif ar.is_active:
            # Past-day unclosed interval: cap at last_seen_at / stored duration, NEVER inflate with today's now_utc!
            end_cap = ar.ended_at or ar.last_seen_at or ar.started_at
            dur = max(float(ar.duration_seconds), (end_cap - ar.started_at).total_seconds())
        else:
            dur = float(ar.duration_seconds)
        dur = max(0.0, min(dur, 14 * 3600.0))
        label = (ar.activity or "Sitting").strip()
        activity_seconds[label] = activity_seconds.get(label, 0.0) + dur
        loc_dt = ar.started_at.replace(tzinfo=timezone.utc).astimezone()
        hourly_matrix[loc_dt.weekday()][loc_dt.hour] += dur / 60.0

    for pr in phone_rows:
        dur = max(0.0, float(pr.duration_seconds))
        loc_dt = pr.started_at.replace(tzinfo=timezone.utc).astimezone()
        hourly_phone_mins[loc_dt.hour] += dur / 60.0

    total_act_sec = sum(activity_seconds.values())
    activity_breakdown = [
        {
            "activity": k,
            "seconds": round(v, 1),
            "minutes": round(v / 60.0, 1),
            "percent": round((v / total_act_sec) * 100.0, 1) if total_act_sec > 0 else 0.0,
        }
        for k, v in sorted(activity_seconds.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Door traffic by hour (from AttendanceSession IN/OUT)
    sess_q = db.query(AttendanceSession).filter(AttendanceSession.date_str.in_(dates))
    if employee_id is not None:
        sess_q = sess_q.filter(AttendanceSession.employee_id == employee_id)
    hourly_in = [0 for _ in range(24)]
    hourly_out = [0 for _ in range(24)]
    for sess in sess_q.all():
        hourly_in[sess.in_at.replace(tzinfo=timezone.utc).astimezone().hour] += 1
        if sess.out_at is not None:
            hourly_out[sess.out_at.replace(tzinfo=timezone.utc).astimezone().hour] += 1

    # Employee Focus & Punctuality Leaderboard (transparent configurable formula!)
    phone_weight = float(getattr(settings, "focus_phone_penalty_weight", 1.0) or 1.0)
    late_weight = float(getattr(settings, "focus_late_penalty_per_min", 0.5) or 0.5)
    emp_stats: dict[int, dict[str, Any]] = {}
    for log, emp in att_rows:
        bucket = emp_stats.setdefault(
            int(emp.id),
            {
                "employee_id": int(emp.id),
                "name": emp.name,
                "department": emp.department,
                "days_present": 0,
                "late_days": 0,
                "total_late_minutes": 0,
                "total_present_minutes": 0.0,
                "total_phone_minutes": 0.0,
            },
        )
        bucket["days_present"] += 1
        if log.status == "LATE":
            bucket["late_days"] += 1
            bucket["total_late_minutes"] += max(0, int(log.late_minutes))
        pres_sec = float(log.accumulated_seconds)
        if log.is_currently_present:
            if log.date_str == today_local_str:
                pres_sec += max(0.0, (now_utc - log.active_session_start).total_seconds())
            else:
                # Historical unclosed log (e.g. PC powered off / Inner Room): cap at last_seen_at, NEVER inflate by days!
                pres_sec += max(0.0, (log.last_seen_at - log.active_session_start).total_seconds())
        bucket["total_present_minutes"] += max(0.0, pres_sec / 60.0)

    for pr in phone_rows:
        if pr.employee_id is not None and int(pr.employee_id) in emp_stats:
            emp_stats[int(pr.employee_id)]["total_phone_minutes"] += max(0.0, float(pr.duration_seconds) / 60.0)

    leaderboard: list[dict[str, Any]] = []
    for item in emp_stats.values():
        phone_m = round(item["total_phone_minutes"], 1)
        pres_m = round(item["total_present_minutes"], 1)
        late_m = int(item["total_late_minutes"])
        phone_ratio = (phone_m / max(1.0, pres_m)) * 100.0 if pres_m > 0 else 0.0
        penalty = phone_ratio * phone_weight + (late_m / max(1, item["days_present"])) * late_weight
        score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)
        leaderboard.append(
            {
                **item,
                "total_present_minutes": pres_m,
                "total_phone_minutes": phone_m,
                "phone_ratio_percent": round(phone_ratio, 1),
                "focus_score": score,
            }
        )
    leaderboard.sort(key=lambda x: (x["focus_score"], x["total_present_minutes"]), reverse=True)

    total_present_mins = round(sum(x["total_present_minutes"] for x in leaderboard), 1)
    total_phone_mins = round(sum(pr.duration_seconds for pr in phone_rows) / 60.0, 1)
    total_alerts = (
        db.query(AlertEvent)
        .filter(
            AlertEvent.created_at >= datetime.strptime(s_date, "%Y-%m-%d") - timedelta(days=1),
            AlertEvent.created_at <= datetime.strptime(e_date, "%Y-%m-%d") + timedelta(days=2),
        )
        .count()
    )

    return {
        "start_date": s_date,
        "end_date": e_date,
        "days_count": len(dates),
        "summary": {
            "total_employees_seen": len(leaderboard),
            "total_present_minutes": total_present_mins,
            "total_phone_minutes": total_phone_mins,
            "total_activity_minutes": round(total_act_sec / 60.0, 1),
            "total_alerts": total_alerts,
            "avg_focus_score": round(
                sum(x["focus_score"] for x in leaderboard) / len(leaderboard), 1
            )
            if leaderboard
            else 0.0,
        },
        "formula": {
            "phone_penalty_weight": phone_weight,
            "late_penalty_per_min": late_weight,
            "description": "100 - (phone_ratio_% * phone_weight) - (avg_late_min * late_weight)",
        },
        "activity_breakdown": activity_breakdown,
        "hourly_matrix": [[round(v, 1) for v in row] for row in hourly_matrix],
        "hourly_phone_minutes": [round(v, 1) for v in hourly_phone_mins],
        "hourly_door_in": hourly_in,
        "hourly_door_out": hourly_out,
        "leaderboard": leaderboard,
    }


def get_employee_timeline(
    db: Session,
    date_str: Optional[str] = None,
    employee_id: Optional[int] = None,
) -> dict[str, Any]:
    """Build 24-hour horizontal swimlane timeline per employee merging ActivityIntervals & Sessions."""
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    today_local_str = datetime.now().strftime("%Y-%m-%d")
    is_past_timeline = target_date < today_local_str
    now_utc = utcnow()

    act_q = db.query(ActivityInterval).filter(ActivityInterval.date_str == target_date).order_by(ActivityInterval.started_at.asc())
    if employee_id is not None:
        act_q = act_q.filter(ActivityInterval.employee_id == employee_id)
    act_rows = act_q.all()

    sess_q = db.query(AttendanceSession).filter(AttendanceSession.date_str == target_date).order_by(AttendanceSession.in_at.asc())
    if employee_id is not None:
        sess_q = sess_q.filter(AttendanceSession.employee_id == employee_id)
    sess_rows = sess_q.all()

    emp_map = {e.id: e.name for e in db.query(Employee).all()}
    lanes: dict[str, dict[str, Any]] = {}

    def _local_minute_of_day(dt: datetime) -> float:
        loc = dt.replace(tzinfo=timezone.utc).astimezone()
        return round(loc.hour * 60.0 + loc.minute + loc.second / 60.0, 2)

    for ar in act_rows:
        lane = lanes.setdefault(
            ar.person_key,
            {
                "person_key": ar.person_key,
                "employee_id": ar.employee_id,
                "name": emp_map.get(ar.employee_id, ar.person_name) if ar.employee_id else ar.person_name,
                "segments": [],
                "sessions": [],
            },
        )
        end_dt = (
            (ar.ended_at or ar.last_seen_at or ar.started_at)
            if is_past_timeline
            else (now_utc if (ar.is_active and ar.ended_at is None) else (ar.ended_at or ar.last_seen_at))
        )
        dur = max(0.0, (end_dt - ar.started_at).total_seconds())
        if dur < 1.0:
            continue
        lane["segments"].append(
            {
                "id": ar.id,
                "activity": ar.activity,
                "evidence": ar.evidence,
                "camera_id": ar.camera_id,
                "started_at": ar.started_at.isoformat(),
                "ended_at": end_dt.isoformat(),
                "start_label": _fmt_24h(ar.started_at),
                "end_label": _fmt_24h(end_dt),
                "start_min": _local_minute_of_day(ar.started_at),
                "end_min": max(_local_minute_of_day(ar.started_at) + 0.5, _local_minute_of_day(end_dt)),
                "duration_seconds": round(dur, 1),
                "is_active": bool(ar.is_active and ar.ended_at is None),
            }
        )

    for sr in sess_rows:
        pkey = f"emp:{sr.employee_id}"
        lane = lanes.setdefault(
            pkey,
            {
                "person_key": pkey,
                "employee_id": sr.employee_id,
                "name": emp_map.get(sr.employee_id, f"Employee {sr.employee_id}"),
                "segments": [],
                "sessions": [],
            },
        )
        if sr.out_at is not None:
            end_dt = sr.out_at
            out_lbl = _fmt_24h(sr.out_at)
        elif is_past_timeline:
            end_dt = sr.in_at + timedelta(seconds=max(0.0, float(sr.duration_seconds or 0.0)))
            out_lbl = _fmt_24h(end_dt)
        else:
            end_dt = now_utc
            out_lbl = "now"
        lane["sessions"].append(
            {
                "in_label": _fmt_24h(sr.in_at),
                "out_label": out_lbl,
                "start_min": _local_minute_of_day(sr.in_at),
                "end_min": max(_local_minute_of_day(sr.in_at) + 0.5, _local_minute_of_day(end_dt)),
                "status": sr.status,
            }
        )

    out_lanes = sorted(lanes.values(), key=lambda x: (x["employee_id"] is None, x["name"].lower()))
    return {"date_str": target_date, "lanes": out_lanes}


def render_executive_report_html(
    db: Session,
    settings: SystemSettings,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> str:
    """Render a crisp, print-to-PDF ready branded executive HTML report from real SQLite data."""
    ov = compute_analytics_overview(db, settings, start_date=start_date, end_date=end_date)
    s = ov["summary"]
    act_rows_html = "".join(
        f"<tr><td>{html.escape(r['activity'])}</td><td>{r['minutes']:.1f} min</td><td>{r['percent']:.1f}%</td></tr>"
        for r in ov["activity_breakdown"]
    ) or "<tr><td colspan='3'>No activity intervals recorded in this date range.</td></tr>"
    lb_rows_html = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{html.escape(r['department'])}</td>"
        f"<td>{r['days_present']}</td><td>{r['late_days']} ({r['total_late_minutes']}m)</td>"
        f"<td>{r['total_present_minutes']:.0f}m</td><td>{r['total_phone_minutes']:.1f}m</td>"
        f"<td><strong>{r['focus_score']:.1f}</strong></td></tr>"
        for r in ov["leaderboard"]
    ) or "<tr><td colspan='7'>No attendance records in this date range.</td></tr>"
    gen_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>VisionOps Executive Report ({html.escape(ov['start_date'])} to {html.escape(ov['end_date'])})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; margin: 32px; background: #fff; }}
  h1 {{ margin: 0 0 4px; font-size: 24px; color: #1e293b; }}
  .sub {{ color: #64748b; font-size: 13px; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; background: #f8fafc; }}
  .klabel {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
  .kval {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background: #e2e8f0; font-weight: 600; }}
  .btn {{ display: inline-block; margin-bottom: 18px; padding: 8px 16px; background: #4f46e5; color: #fff; border: 0; border-radius: 8px; cursor: pointer; font-weight: 600; }}
  @media print {{ .btn {{ display: none; }} body {{ margin: 14px; }} }}
</style>
</head>
<body>
  <button class="btn" onclick="window.print()">Print / Save as PDF</button>
  <h1>VisionOps CCTV AI — Executive Operations Report</h1>
  <div class="sub">Period: {html.escape(ov['start_date'])} to {html.escape(ov['end_date'])} · Generated: {gen_at} (24h local time)</div>
  <div class="kpis">
    <div class="card"><div class="klabel">Employees Tracked</div><div class="kval">{s['total_employees_seen']}</div></div>
    <div class="card"><div class="klabel">Total Present Time</div><div class="kval">{s['total_present_minutes']:.0f}m</div></div>
    <div class="card"><div class="klabel">Total Phone Usage</div><div class="kval">{s['total_phone_minutes']:.1f}m</div></div>
    <div class="card"><div class="klabel">Avg Focus Score</div><div class="kval">{s['avg_focus_score']:.1f}</div></div>
  </div>
  <h2>Activity Breakdown (All Observed Labels)</h2>
  <table><thead><tr><th>Activity</th><th>Total Duration</th><th>Share</th></tr></thead><tbody>{act_rows_html}</tbody></table>
  <h2>Employee Punctuality &amp; Focus Leaderboard</h2>
  <div class="sub">Formula: {html.escape(ov['formula']['description'])}</div>
  <table><thead><tr><th>Name</th><th>Dept</th><th>Days</th><th>Late</th><th>Present</th><th>Phone</th><th>Focus Score</th></tr></thead><tbody>{lb_rows_html}</tbody></table>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Feature #12: AI Self-Diagnostics & "Wrong Label?" Feedback Loop
# ---------------------------------------------------------------------------

def record_activity_feedback(
    db: Session,
    camera_id: int,
    person_name: str,
    predicted_activity: str,
    corrected_activity: str,
    employee_id: Optional[int] = None,
    evidence: str = "",
    note: str = "",
) -> ActivityFeedback:
    row = ActivityFeedback(
        camera_id=camera_id,
        employee_id=employee_id,
        person_name=person_name.strip()[:120],
        predicted_activity=predicted_activity.strip()[:64],
        corrected_activity=corrected_activity.strip()[:64],
        evidence=evidence.strip()[:96],
        note=note.strip()[:256],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def compute_ai_diagnostics(
    db: Session,
    hardware_telemetry: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Audit real employee face embedding quality, camera visual health, and recent feedback corrections."""
    emps = db.query(Employee).filter(Employee.active.is_(True)).order_by(Employee.id.asc()).all()
    parsed_mats: list[tuple[Employee, np.ndarray]] = []
    enrollment_audit: list[dict[str, Any]] = []

    for emp in emps:
        try:
            raw_embs = json.loads(emp.face_embeddings_json)
            vecs = [np.asarray(v, dtype=np.float32).reshape(-1) for v in raw_embs if isinstance(v, list) and len(v) in (128, 512)]
            vecs = [v / max(1e-6, float(np.linalg.norm(v))) for v in vecs if float(np.linalg.norm(v)) > 1e-6]
        except Exception:
            vecs = []
        if vecs:
            # Keep dominant dimension (512-D preferred)
            dom_dim = 512 if any(v.shape[0] == 512 for v in vecs) else vecs[0].shape[0]
            vecs = [v for v in vecs if v.shape[0] == dom_dim]
            parsed_mats.append((emp, np.stack(vecs, axis=0)))

    # Cross-employee similarity check + intra-profile consistency
    for emp in emps:
        mat_entry = next((m for e, m in parsed_mats if e.id == emp.id), None)
        issues: list[str] = []
        score = 100
        photo_count = 0
        consistency = 0.0
        nearest_other = ""
        nearest_sim = 0.0

        if mat_entry is None or len(mat_entry) == 0:
            score = 0
            issues.append("No enrolled face photos yet.")
        else:
            photo_count = int(len(mat_entry))
            if photo_count == 1:
                score -= 25
                issues.append("Only 1 photo enrolled — add 1–2 live CCTV angles for 360° stability.")
            if photo_count >= 2:
                sims = mat_entry @ mat_entry.T
                off_diag = sims[~np.eye(photo_count, dtype=bool)]
                consistency = float(np.mean(off_diag)) if off_diag.size else 1.0
                if consistency < 0.35:
                    score -= 30
                    issues.append(f"Low photo consistency ({consistency:.2f}) — one photo may be blurry or wrong angle.")
            for o_emp, o_mat in parsed_mats:
                if o_emp.id == emp.id or o_mat.shape[1] != mat_entry.shape[1]:
                    continue
                pk = float(np.max(mat_entry @ o_mat.T))
                if pk > nearest_sim:
                    nearest_sim = pk
                    nearest_other = o_emp.name
            if nearest_sim >= 0.45:
                score -= 35
                issues.append(f"High face similarity ({nearest_sim:.2f}) with {nearest_other} — risk of name swap!")

        enrollment_audit.append(
            {
                "employee_id": emp.id,
                "name": emp.name,
                "photo_count": photo_count,
                "consistency": round(consistency, 3),
                "nearest_other_name": nearest_other,
                "nearest_other_sim": round(nearest_sim, 3),
                "quality_score": max(0, min(100, score)),
                "issues": issues,
            }
        )

    fb_rows = db.query(ActivityFeedback).order_by(ActivityFeedback.created_at.desc()).limit(30).all()
    confusion: dict[str, int] = {}
    for fr in fb_rows:
        key = f"{fr.predicted_activity} → {fr.corrected_activity}"
        confusion[key] = confusion.get(key, 0) + 1
    top_confusions = [
        {"pair": k, "count": v}
        for k, v in sorted(confusion.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]

    return {
        "enrollment_audit": enrollment_audit,
        "camera_health": list((hardware_telemetry or {}).get("camera_health") or []),
        "pipeline_latency": {
            "fps": float((hardware_telemetry or {}).get("fps") or 0.0),
            "pose_ms": float((hardware_telemetry or {}).get("pose_latency_ms") or (hardware_telemetry or {}).get("inference_latency_ms") or 0.0),
            "obj_ms": float((hardware_telemetry or {}).get("object_latency_ms") or 0.0),
            "vlm_s": float((hardware_telemetry or {}).get("vlm_avg_seconds") or 0.0),
            "vlm_state": str((hardware_telemetry or {}).get("vlm_state") or "off"),
        },
        "feedback_total": len(fb_rows),
        "top_confusions": top_confusions,
        "recent_feedback": [
            {
                "id": r.id,
                "camera_id": r.camera_id,
                "person_name": r.person_name,
                "predicted_activity": r.predicted_activity,
                "corrected_activity": r.corrected_activity,
                "note": r.note,
                "created_at": r.created_at.isoformat(),
            }
            for r in fb_rows[:12]
        ],
    }
