"""FastAPI application entrypoint: REST API, State Machine, and WebSockets."""

import asyncio
import csv
import importlib.util
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from base64 import b64decode
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session, selectinload

from app.auto_detect import (
    cluster_furniture_to_zones,
    detect_furniture_from_jpeg_bytes,
    magic_snap_from_jpeg_bytes,
    select_best_snap_candidate,
)
from app.config import get_settings
from app.database import SessionLocal, engine, get_db, init_db
from app.middleware import LicenseCheckMiddleware, validate_license_key
from app.models import AlertEvent, AttendanceLog, AttendanceSession, Camera, Employee, PhoneUsageSession, SystemSettings, Zone, utcnow
from app.rule_engine import (
    apply_zone_observation,
    attendance_to_out,
    compute_daily_kpis,
    employee_to_out,
    enrich_monitor_summary_from_db,
    mark_zone_attended,
    process_attendance_observations,
    process_phone_usage_sessions,
    process_unassigned_call_alerts,
    zone_to_out,
)
from app.analytics_service import (
    audit_and_suggest_zones,
    compute_ai_diagnostics,
    compute_analytics_overview,
    evaluate_unknown_visitor_alerts,
    get_employee_timeline,
    get_spatial_heatmap,
    merge_spatial_heatmap_delta,
    record_activity_feedback,
    record_activity_transitions,
    render_executive_report_html,
)
from app.schemas import (
    ActivityFeedbackCreate,
    AlertEventOut,
    AlertFeedbackRequest,
    AttendanceLogOut,
    AttendRequest,
    AutoDetectRequest,
    AutoDetectResponse,
    AssignTrackRequest,
    CameraCreate,
    CameraMonitorSummary,
    CameraOut,
    CameraUpdate,
    DailyReidUpdateBody,
    EmployeeCreate,
    EmployeeOut,
    EmployeePhotoUploadOut,
    EmployeeUpdate,
    HardwareTelemetryPayload,
    KPIStatsOut,
    MagicSnapRequest,
    MagicSnapResponse,
    PhoneUsageSessionOut,
    RetrainActionResponse,
    ShiftSummaryPreviewResponse,
    SystemSettingsOut,
    SystemSettingsUpdate,
    TelegramDetectChatResponse,
    TelegramTestRequest,
    TelegramTestResponse,
    VisionConfigOut,
    VisionEmployeeOut,
    VisionTelemetryBatch,
    ZoneBatchCreate,
    ZoneCreate,
    ZoneOut,
    ZoneUpdate,
)
from app.shift_summary_scheduler import (
    build_daily_master_report,
    dispatch_shutdown_daily_report_if_ready,
    evaluate_shift_summaries,
    run_shift_summary_loop,
)
from app.telegram_notifier import (
    backfill_today_alerts_to_chat_sync,
    detect_telegram_chats_sync,
    dispatch_telegram_alerts_async,
    resolve_telegram_config,
    send_telegram_message_sync,
)
from app.telegram_qa_bot import run_telegram_qa_loop
from app.ws_manager import ws_manager


def _setup_rotating_logging() -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        log_dir = Path(__file__).resolve().parents[2] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            str(log_dir / "backend_app.log"), maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        root_logger = logging.getLogger("backend")
        if not any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers):
            root_logger.addHandler(handler)
            root_logger.setLevel(logging.INFO)
    except Exception:
        pass


_setup_rotating_logging()


def _set_windows_stay_awake(enable: bool = True) -> None:
    """Keep Windows system & network stack awake while the CCTV server runs (no admin rights required)."""
    if os.name != "nt" or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        import ctypes

        es_continuous = 0x80000000
        es_system_required = 0x00000001
        flags = (es_continuous | es_system_required) if enable else es_continuous
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


async def _sqlite_wal_checkpoint_loop() -> None:
    """Periodically checkpoint SQLite WAL and refresh OS stay-awake execution state for 24/7 PCs."""
    while True:
        await asyncio.sleep(60.0)
        _set_windows_stay_awake(True)
        try:
            if str(engine.url).startswith("sqlite"):
                with engine.connect() as conn:
                    conn.execute(text("PRAGMA wal_checkpoint(PASSIVE)"))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass


def _get_or_create_settings(db: Session) -> SystemSettings:
    row = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if not row:
        cfg = get_settings()
        init_kwargs: dict = {"id": 1}
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            if cfg.telegram_bot_token and cfg.telegram_chat_id:
                init_kwargs.update(
                    telegram_enabled=bool(cfg.telegram_enabled),
                    telegram_bot_token=cfg.telegram_bot_token.strip(),
                    telegram_chat_id=cfg.telegram_chat_id.strip(),
                    telegram_attendance_only=bool(cfg.telegram_attendance_only),
                )
            gemini_key = (cfg.gemini_api_key or "").strip().strip('"').strip("'")
            if gemini_key:
                init_kwargs.update(
                    enable_vlm_activity=True,
                    vlm_backend="gemini_api",
                    vlm_model_id="gemini-3.1-flash-lite",
                    vlm_api_key=gemini_key,
                    vlm_interval_seconds=3.0,
                    vlm_ttl_seconds=18.0,
                )
        row = SystemSettings(**init_kwargs)
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _seed_initial_data() -> None:
    """Seed default settings and initial camera from environment if DB is empty."""
    cfg = get_settings()
    db = SessionLocal()
    try:
        _get_or_create_settings(db)
        if db.query(Camera).count() == 0:
            cam = Camera(
                name=cfg.default_camera_name,
                source=cfg.default_camera_source,
                location=cfg.default_camera_location,
                enabled=True,
            )
            db.add(cam)
            db.commit()
    finally:
        db.close()


def _grab_fallback_snapshot_ram(source: str) -> Optional[bytes]:
    """Grab a single frame strictly in RAM if vision-engine is not currently connected."""
    cap_source: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        return None
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_enc:
            return None
        return buf.tobytes()
    finally:
        cap.release()


_last_attendance_push: dict[int, float] = {}


async def _process_telemetry_batch(db: Session, batch: VisionTelemetryBatch) -> None:
    """Apply vision-engine zone observations and broadcast updates to dashboards."""
    settings_row = _get_or_create_settings(db)
    now = utcnow()
    changed_zones: list[dict] = []
    new_alerts: list[dict] = []

    waiter_calls_on = bool(getattr(settings_row, "enable_waiter_call_alerts", False))
    if batch.observations:
        zone_ids = [o.zone_id for o in batch.observations]
        zones_map = {
            z.id: z for z in db.query(Zone).filter(Zone.id.in_(zone_ids)).all()
        }
        for obs in batch.observations:
            zone = zones_map.get(obs.zone_id)
            if not zone:
                continue
            if not waiter_calls_on:
                obs.hand_raise_confirmed = False
            changed, created = apply_zone_observation(db, zone, obs, settings_row, now=now)
            if changed:
                changed_zones.append(zone_to_out(zone).model_dump(mode="json"))
            for alert in created:
                new_alerts.append(AlertEventOut.model_validate(alert).model_dump(mode="json"))

        db.commit()

    active_cam_persons: Optional[int] = batch.active_person_count
    if active_cam_persons is None:
        if batch.monitor_summary is not None:
            active_cam_persons = len(batch.monitor_summary.persons)
        elif batch.observations:
            active_cam_persons = sum(max(0, int(o.occupant_count)) for o in batch.observations)

    attendance_changed, att_alerts = process_attendance_observations(
        db=db,
        camera_id=batch.camera_id,
        observations=batch.attendance_observations,
        settings=settings_row,
        now=now,
        exit_gate_configured=bool(batch.exit_gate_configured),
        departed_via_main_door_emp_ids=batch.departed_via_main_door_emp_ids,
        inner_room_emp_ids=batch.inner_room_emp_ids,
        zone_observations=batch.observations,
        active_person_count=active_cam_persons,
    )
    for alert in att_alerts:
        new_alerts.append(AlertEventOut.model_validate(alert).model_dump(mode="json"))

    now_mono = time.monotonic()
    periodic_attendance_sync = False
    if batch.attendance_observations and (now_mono - _last_attendance_push.get(batch.camera_id, 0.0)) >= 12.0:
        periodic_attendance_sync = True
    if attendance_changed or periodic_attendance_sync:
        _last_attendance_push[batch.camera_id] = now_mono

    if batch.unassigned_calls and waiter_calls_on:
        cam = db.query(Camera).filter(Camera.id == batch.camera_id).first()
        cam_name = cam.name if cam else f"Camera {batch.camera_id}"
        for alert in process_unassigned_call_alerts(
            db=db,
            camera_id=batch.camera_id,
            camera_name=cam_name,
            calls=batch.unassigned_calls,
            now=now,
        ):
            new_alerts.append(AlertEventOut.model_validate(alert).model_dump(mode="json"))

    if batch.heatmap_delta is not None:
        merge_spatial_heatmap_delta(
            db=db,
            camera_id=batch.camera_id,
            grid_w=batch.heatmap_delta.grid_w,
            grid_h=batch.heatmap_delta.grid_h,
            delta_cells=batch.heatmap_delta.cells,
            sample_count=batch.heatmap_delta.sample_count,
        )

    if batch.monitor_summary is not None:
        phone_alerts = process_phone_usage_sessions(
            db=db,
            camera_id=batch.camera_id,
            persons=list(batch.monitor_summary.persons),
            settings=settings_row,
            now=now,
        )
        for alert in phone_alerts:
            new_alerts.append(AlertEventOut.model_validate(alert).model_dump(mode="json"))

        # Feature #2: Transition-only activity intervals powering 24h timeline & analytics
        record_activity_transitions(
            db=db,
            camera_id=batch.camera_id,
            persons=list(batch.monitor_summary.persons),
            now=now,
        )

        # Feature #6: Unknown Visitor / Intruder Security Mode (zero extra AI model)
        cam_sec_row = db.query(Camera.name).filter(Camera.id == batch.camera_id).first()
        cam_sec_name = str(cam_sec_row[0]) if cam_sec_row else f"Camera {batch.camera_id}"
        sec_alerts = evaluate_unknown_visitor_alerts(
            db=db,
            camera_id=batch.camera_id,
            camera_name=cam_sec_name,
            persons=list(batch.monitor_summary.persons),
            settings=settings_row,
            now=now,
        )
        for alert in sec_alerts:
            new_alerts.append(AlertEventOut.model_validate(alert).model_dump(mode="json"))

        mon_dict = batch.monitor_summary.model_dump(mode="json")
        mon_dict["timestamp"] = now.isoformat()
        mon_dict = enrich_monitor_summary_from_db(
            db=db,
            camera_id=batch.camera_id,
            mon_dict=mon_dict,
            now=now,
        )
        ws_manager.update_camera_monitor(batch.camera_id, mon_dict)
        await ws_manager.broadcast_dashboard(
            {"type": "camera_monitor_update", "monitor": mon_dict}
        )

    if batch.hardware is not None:
        hw_dict = batch.hardware.model_dump(mode="json")
        hw_dict["timestamp"] = now.isoformat()
        ws_manager.update_hardware_telemetry(hw_dict)
        await ws_manager.broadcast_dashboard({"type": "hardware_update", "hardware": hw_dict})

    if new_alerts:
        # Text-only Telegram alerts (100% zero photo/screenshot sending across all alert types)
        dispatch_telegram_alerts_async(
            new_alerts,
            settings_row,
            snapshot_lookup=None,
            attach_photo=False,
            attach_photo_types=set(),
        )

    if changed_zones or new_alerts or attendance_changed or periodic_attendance_sync:
        kpis = compute_daily_kpis(db).model_dump(mode="json")
        await ws_manager.broadcast_dashboard(
            {
                "type": "state_update",
                "zones": changed_zones,
                "new_alerts": new_alerts,
                "kpis": kpis,
                "attendance_updated": bool(attendance_changed or periodic_attendance_sync),
            }
        )
        if changed_zones:
            await ws_manager.broadcast_vision(
                {
                    "type": "zone_states",
                    "states": {str(z["id"]): z["state"] for z in changed_zones},
                }
            )


def _auto_upgrade_legacy_face_embeddings(db: Session) -> None:
    """Re-embed stored 128-D SFace employee thumbnails to 512-D ArcFace ONNX automatically."""
    try:
        rows = db.query(Employee).all()
        needs_upgrade = []
        for emp in rows:
            try:
                embs = json.loads(emp.face_embeddings_json)
                thumbs = json.loads(emp.photo_thumbnails_json)
            except (TypeError, json.JSONDecodeError):
                continue
            if not thumbs:
                continue
            if embs and all(isinstance(v, list) and len(v) == 512 for v in embs):
                continue
            if not embs or any(isinstance(v, list) and len(v) != 512 for v in embs):
                needs_upgrade.append((emp, thumbs))
        if not needs_upgrade:
            return
        fa_mod = _load_face_attendance()
        models_dir = Path(__file__).resolve().parents[2] / "vision-engine" / "models"
        target_dim = getattr(fa_mod, "EMBEDDING_DIM", 512)
        if target_dim != 512:
            return
        updated_any = False
        for emp, thumbs in needs_upgrade:
            new_embs: list[list[float]] = []
            for b64_thumb in thumbs[-6:]:
                try:
                    raw = b64decode(str(b64_thumb).split(",", 1)[-1].strip())
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        continue
                    res = fa_mod.extract_face_embedding_from_image(img_bgr, models_dir, score_threshold=0.15, min_face_px=12)
                    if len(res.get("embedding", [])) == 512:
                        new_embs.append(res["embedding"])
                except Exception:
                    continue
            if new_embs:
                emp.face_embeddings_json = json.dumps(new_embs[-6:])
                emp.daily_reid_date = None
                emp.daily_reid_json = None
                updated_any = True
        if updated_any:
            db.commit()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    _set_windows_stay_awake(True)
    init_db()
    _seed_initial_data()
    db_up = SessionLocal()
    try:
        _auto_upgrade_legacy_face_embeddings(db_up)
    finally:
        db_up.close()
    summary_task = None
    wal_task = None
    tg_qa_task = None
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        summary_task = asyncio.create_task(
            run_shift_summary_loop(
                lambda: ws_manager.camera_monitors,
                broadcast_fn=ws_manager.broadcast_dashboard,
            )
        )
        tg_qa_task = asyncio.create_task(
            run_telegram_qa_loop(lambda: ws_manager.camera_monitors)
        )
        wal_task = asyncio.create_task(_sqlite_wal_checkpoint_loop())
    try:
        yield
    finally:
        _set_windows_stay_awake(False)
        for task in (summary_task, tg_qa_task, wal_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                db_sd = SessionLocal()
                try:
                    dispatch_shutdown_daily_report_if_ready(db_sd, camera_monitors=ws_manager.camera_monitors)
                finally:
                    db_sd.close()
            except Exception:
                pass


app = FastAPI(
    title="VisionOps Office CCTV AI",
    version="2.0.0",
    lifespan=lifespan,
)

cfg = get_settings()
origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
def _require_tryon_enabled() -> None:
    if not get_settings().enable_tryon_module:
        raise HTTPException(status_code=404, detail="Not found")


app.add_middleware(LicenseCheckMiddleware)
try:
    from app.tryon_routes import router as tryon_router

    app.include_router(
        tryon_router,
        dependencies=[Depends(_require_tryon_enabled)],
        include_in_schema=bool(cfg.enable_tryon_module),
    )
except ImportError:
    pass


_APP_GIT_REV_CACHE: Optional[str] = None


def _get_app_git_rev() -> str:
    global _APP_GIT_REV_CACHE
    if _APP_GIT_REV_CACHE is not None:
        return _APP_GIT_REV_CACHE
    try:
        git_exe = _find_git_executable()
        if git_exe:
            res = subprocess.run(
                [git_exe, "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).resolve().parents[2]),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                _APP_GIT_REV_CACHE = res.stdout.strip()
                return _APP_GIT_REV_CACHE
    except Exception:
        pass
    _APP_GIT_REV_CACHE = "unknown"
    return _APP_GIT_REV_CACHE


@app.get("/health")
def health_check():
    return {"status": "ok", "version": _get_app_git_rev(), "timestamp": utcnow().isoformat()}


def _find_git_executable() -> Optional[str]:
    found = shutil.which("git")
    if found:
        return found
    for cand in (
        r"C:\Program Files\Git\cmd\git.exe",
        os.path.expandvars(r"%LocalAppData%\Programs\Git\cmd\git.exe"),
    ):
        if cand and os.path.exists(cand):
            return cand
    return None


@app.get("/api/system/update-status")
def get_system_update_status(fetch: bool = True):
    """Check whether newer commits are available on origin/main for 1-click Office PC updates."""
    repo_root = Path(__file__).resolve().parents[2]
    updater_exists = (repo_root / "update_office_pc.bat").exists()
    git_dir_exists = (repo_root / ".git").exists()
    git_exe = _find_git_executable()
    if not git_exe or not git_dir_exists:
        return {
            "supported": updater_exists and git_dir_exists and bool(git_exe),
            "git_found": bool(git_exe),
            "current_commit": "",
            "remote_commit": "",
            "behind_count": 0,
            "update_available": False,
            "dirty": False,
            "error": "Git repository or git executable not configured on this PC.",
        }

    def _run_git(*args: str, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [git_exe, *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    cur_res = _run_git("rev-parse", "--short", "HEAD")
    cur_sha = cur_res.stdout.strip() if cur_res.returncode == 0 else ""
    st_res = _run_git("status", "--porcelain", "--untracked-files=no")
    dirty = bool(st_res.returncode == 0 and st_res.stdout.strip())
    err_msg = ""
    if fetch:
        try:
            f_res = _run_git("fetch", "origin", "main", "--quiet", timeout=6.0)
            if f_res.returncode != 0:
                err_msg = (f_res.stderr or f_res.stdout or "git fetch failed").strip()[:160]
        except subprocess.TimeoutExpired:
            err_msg = "GitHub check timed out (check internet)"
    rem_res = _run_git("rev-parse", "--short", "origin/main")
    rem_sha = rem_res.stdout.strip() if rem_res.returncode == 0 else ""
    cnt_res = _run_git("rev-list", "--count", "HEAD..origin/main")
    behind_count = int(cnt_res.stdout.strip()) if (cnt_res.returncode == 0 and cnt_res.stdout.strip().isdigit()) else 0
    return {
        "supported": updater_exists,
        "git_found": True,
        "current_commit": cur_sha,
        "remote_commit": rem_sha,
        "behind_count": behind_count,
        "update_available": behind_count > 0 or (bool(cur_sha and rem_sha) and cur_sha != rem_sha),
        "dirty": dirty,
        "error": err_msg,
    }


@app.post("/api/system/update-now")
def trigger_system_update():
    """Launch update_office_pc.bat --silent detached so Office PC updates & restarts in 1 click."""
    repo_root = Path(__file__).resolve().parents[2]
    updater = repo_root / "update_office_pc.bat"
    if not updater.exists():
        raise HTTPException(status_code=404, detail="update_office_pc.bat not found on server")
    logs_dir = repo_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "update.log"
    creation_flags = 0
    if os.name == "nt":
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
    cmd = ["cmd.exe", "/c", str(updater), "--silent"] if os.name == "nt" else ["sh", "-c", "echo unsupported"]
    with open(log_path, "ab") as log_f:
        subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            close_fds=True,
            creationflags=creation_flags,
            start_new_session=(os.name != "nt"),
        )
    return {
        "status": "updating",
        "message": "Downloading latest VisionOps update from GitHub and restarting server...",
    }


@app.get("/api/license/status")
def license_status():
    settings = get_settings()
    valid, reason = validate_license_key(settings.license_key, settings.license_key)
    return {
        "enforcement": settings.license_enforcement,
        "valid": valid,
        "reason": reason,
    }


@app.get("/api/settings", response_model=SystemSettingsOut)
def get_system_settings(db: Session = Depends(get_db)):
    return _get_or_create_settings(db)


@app.put("/api/settings", response_model=SystemSettingsOut)
async def update_system_settings(payload: SystemSettingsUpdate, db: Session = Depends(get_db)):
    row = _get_or_create_settings(db)
    update_data = payload.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        if isinstance(value, str):
            value = value.strip()
        setattr(row, field, value)
    row.updated_at = utcnow()
    db.commit()
    db.refresh(row)
    await ws_manager.notify_config_updated()
    return row


@app.post("/api/settings/telegram-test", response_model=TelegramTestResponse)
async def send_test_telegram_alert(
    payload: Optional[TelegramTestRequest] = None,
    db: Session = Depends(get_db),
):
    """Verify Telegram bot credentials by sending an immediate attendance test alert."""
    row = _get_or_create_settings(db)
    _, saved_token, saved_chat, _ = resolve_telegram_config(row)
    token = ((payload.bot_token if payload else None) or saved_token or "").strip()
    chat_id = ((payload.chat_id if payload else None) or saved_chat or "").strip()
    ok, detail = await asyncio.to_thread(
        send_telegram_message_sync,
        token,
        chat_id,
        "✅ VisionOps Office Attendance Bot Connected!\nSirf office attendance arrival alerts hi is Telegram chat par aayenge (restaurant alerts OFF hain).",
    )
    if not ok:
        raise HTTPException(status_code=400, detail=detail)
    return TelegramTestResponse(ok=True, detail=detail)


@app.post("/api/settings/telegram-detect-chat", response_model=TelegramDetectChatResponse)
async def detect_telegram_chat_id(
    payload: Optional[TelegramTestRequest] = None,
    db: Session = Depends(get_db),
):
    """Discover verified Telegram chat IDs that have already tapped /start on the configured bot."""
    row = _get_or_create_settings(db)
    _, saved_token, _, _ = resolve_telegram_config(row)
    token = ((payload.bot_token if payload else None) or saved_token or "").strip()
    ok, res = await asyncio.to_thread(detect_telegram_chats_sync, token)
    if not ok:
        raise HTTPException(status_code=400, detail=res["detail"])
    return TelegramDetectChatResponse(
        ok=True,
        detail=res["detail"],
        bot_username=res.get("bot_username", ""),
        chats=res.get("chats", []),
    )


@app.post("/api/settings/telegram-send-shift-summaries", response_model=ShiftSummaryPreviewResponse)
async def preview_or_send_shift_summaries(
    send_now: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """Preview per-employee shift-end summaries (and optionally send ready departed ones now)."""
    row = _get_or_create_settings(db)
    items, ready = evaluate_shift_summaries(
        db=db,
        settings=row,
        camera_monitors=ws_manager.camera_monitors,
        mark_sent=False,
    )
    sent_count = 0
    if send_now and ready:
        enabled, token, chat_id, _ = resolve_telegram_config(row)
        if not enabled or not token or not chat_id:
            raise HTTPException(
                status_code=400,
                detail="Telegram bot token, chat ID, and Enable toggle are required to send summaries.",
            )
        from app.shift_summary_scheduler import _load_sent_ids, _save_sent_ids
        today_str = datetime.now().strftime("%Y-%m-%d")
        sent_ids = _load_sent_ids(row, today_str)
        for eid, msg in ready:
            ok, _ = await asyncio.to_thread(send_telegram_message_sync, token, chat_id, msg)
            if ok:
                sent_ids.add(eid)
                sent_count += 1
        if sent_count > 0:
            _save_sent_ids(row, today_str, sent_ids)
            db.commit()
    if send_now:
        detail = (
            f"Sent {sent_count} ready shift summary(s). Still-present employees were skipped (zero false alerts)."
            if ready
            else "No employees are currently past shift end & absent yet (zero false alerts)."
        )
    else:
        detail = f"Evaluated {len(items)} attended employee(s): {len(ready)} ready to send."
    return ShiftSummaryPreviewResponse(ok=True, sent_count=sent_count, detail=detail, items=items)


@app.get("/api/phone-sessions", response_model=list[PhoneUsageSessionOut])
def list_phone_sessions(
    date_str: Optional[str] = Query(default=None),
    employee_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    """List persistent per-person phone usage sessions for exact clock-time logs."""
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    q = db.query(PhoneUsageSession).filter(PhoneUsageSession.date_str == target_date)
    if employee_id is not None:
        q = q.filter(PhoneUsageSession.employee_id == employee_id)
    return q.order_by(PhoneUsageSession.started_at.desc()).all()


@app.get("/api/cameras", response_model=list[CameraOut])
def list_cameras(db: Session = Depends(get_db)):
    return db.query(Camera).order_by(Camera.id.asc()).all()


@app.post("/api/cameras", response_model=CameraOut, status_code=201)
async def create_camera(payload: CameraCreate, db: Session = Depends(get_db)):
    cam = Camera(**payload.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    await ws_manager.notify_config_updated()
    return cam


@app.put("/api/cameras/{camera_id}", response_model=CameraOut)
async def update_camera(camera_id: int, payload: CameraUpdate, db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(cam, field, value)
    cam.updated_at = utcnow()
    db.commit()
    db.refresh(cam)
    await ws_manager.notify_config_updated()
    return cam


@app.delete("/api/cameras/{camera_id}", status_code=204)
async def delete_camera(camera_id: int, db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    db.delete(cam)
    db.commit()
    await ws_manager.notify_config_updated()
    return Response(status_code=204)


@app.get("/api/cameras/{camera_id}/snapshot")
async def get_camera_snapshot(camera_id: int, db: Session = Depends(get_db)):
    """Return a crisp live JPEG snapshot strictly from RAM (never written to disk)."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    jpeg_bytes = await ws_manager.request_live_snapshot(camera_id, timeout=3.0)
    if jpeg_bytes is None:
        jpeg_bytes = await asyncio.to_thread(_grab_fallback_snapshot_ram, cam.source)
    if jpeg_bytes is None:
        raise HTTPException(
            status_code=503,
            detail="Unable to capture live snapshot from camera source. Verify camera is connected.",
        )
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/cameras/{camera_id}/detected-faces")
async def detect_live_camera_faces(camera_id: int, db: Session = Depends(get_db)):
    """Detect faces directly from the live CCTV camera feed (RAM-only) for 1-click overhead enrollment."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    jpeg_bytes = await ws_manager.request_live_snapshot(camera_id, timeout=3.0)
    if jpeg_bytes is None:
        jpeg_bytes = ws_manager.get_latest_frame_for_telegram(camera_id, max_age_seconds=30.0)
    if jpeg_bytes is None:
        jpeg_bytes = await asyncio.to_thread(_grab_fallback_snapshot_ram, cam.source)
    if jpeg_bytes is None:
        raise HTTPException(
            status_code=503,
            detail="Unable to capture live frame from camera. Verify camera is connected.",
        )

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None or frame_bgr.size == 0:
        raise HTTPException(status_code=503, detail="Failed to decode live camera frame.")

    fa_mod = _load_face_attendance()
    models_dir = Path(__file__).resolve().parents[2] / "vision-engine" / "models"
    faces = await asyncio.to_thread(
        fa_mod.detect_live_faces_for_enrollment, frame_bgr, models_dir
    )
    return {"camera_id": camera_id, "camera_name": cam.name, "faces": faces}


@app.post("/api/cameras/{camera_id}/assign-track")
async def assign_camera_track_to_employee(
    camera_id: int,
    payload: AssignTrackRequest,
    db: Session = Depends(get_db),
):
    """1-click live assignment: bind an unmatched track (e.g. back-turned Person 4) to an active employee."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    emp = db.query(Employee).filter(Employee.id == payload.employee_id, Employee.active.is_(True)).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Active employee not found")
    await ws_manager.broadcast_vision(
        {
            "type": "assign_track",
            "camera_id": camera_id,
            "track_id": payload.track_id,
            "employee_id": emp.id,
        }
    )
    return {
        "status": "queued",
        "camera_id": camera_id,
        "track_id": payload.track_id,
        "employee_id": emp.id,
        "employee_name": emp.name,
    }


@app.get("/api/cameras/live-status")
def get_live_stream_status():
    """Return active live viewer counts, monotonic frame sequences, and frame ages."""
    return ws_manager.get_live_stream_health()


def _open_fallback_capture(source: str) -> cv2.VideoCapture:
    cap_source: int | str = int(source) if source.isdigit() else source
    if isinstance(cap_source, str) and cap_source.lower().startswith("rtsp://"):
        cap = cv2.VideoCapture(cap_source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(cap_source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _read_fallback_jpeg(
    cap: cv2.VideoCapture,
    is_file: bool,
    jpeg_quality: int = 88,
) -> Optional[bytes]:
    ok, frame = cap.read()
    if (not ok or frame is None) and is_file:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    if not ok or frame is None:
        return None
    q = max(50, min(98, int(jpeg_quality)))
    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return buf.tobytes() if ok_enc else None


@app.get("/api/cameras/{camera_id}/live")
async def stream_camera_live(
    camera_id: int,
    request: Request,
    overlay: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """On-demand RAM-only MJPEG live stream (zero idle overhead when no viewers connected)."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    settings_row = _get_or_create_settings(db)
    raw_max = getattr(settings_row, "live_stream_max_seconds", 0.0)
    max_seconds = max(0.0, float(raw_max)) if raw_max is not None else 0.0
    jpeg_quality = int(getattr(settings_row, "live_stream_jpeg_quality", 88) or 88)
    cam_source = cam.source
    is_file = os.path.isfile(cam_source) and not cam_source.lower().startswith("rtsp://")

    async def mjpeg_generator():
        await ws_manager.register_live_viewer(camera_id, overlay=overlay)
        started_at = time.monotonic()
        last_ts = 0.0
        cold_misses = 0
        fallback_cap: Optional[cv2.VideoCapture] = None

        try:
            while True:
                if await request.is_disconnected():
                    break
                if max_seconds > 0.0 and (time.monotonic() - started_at) >= max_seconds:
                    break

                frame_bytes: Optional[bytes] = None
                if ws_manager.vision_clients:
                    if fallback_cap is not None:
                        await asyncio.to_thread(fallback_cap.release)
                        fallback_cap = None
                    frame_bytes, last_ts = await ws_manager.get_next_live_frame(
                        camera_id=camera_id,
                        overlay=overlay,
                        last_ts=last_ts,
                        timeout=0.5,
                    )
                    if not frame_bytes and last_ts == 0.0:
                        cold_misses += 1
                        if cold_misses >= 2:
                            # Seed initial frame so <img> connects without HTTP zero-byte timeout
                            frame_bytes = await ws_manager.request_live_snapshot(
                                camera_id, timeout=1.5
                            )
                            if not frame_bytes:
                                frame_bytes = await asyncio.to_thread(
                                    _grab_fallback_snapshot_ram, cam_source
                                )
                            cold_misses = 0
                else:
                    if fallback_cap is None:
                        fallback_cap = await asyncio.to_thread(_open_fallback_capture, cam_source)
                    if fallback_cap.isOpened():
                        frame_bytes = await asyncio.to_thread(
                            _read_fallback_jpeg, fallback_cap, is_file, jpeg_quality
                        )
                    await asyncio.sleep(0.125)  # Cap fallback stream to 8 FPS

                if frame_bytes:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(frame_bytes)).encode("ascii")
                        + b"\r\n\r\n"
                        + frame_bytes
                        + b"\r\n"
                    )
        finally:
            if fallback_cap is not None:
                await asyncio.to_thread(fallback_cap.release)
            await ws_manager.unregister_live_viewer(camera_id, overlay=overlay)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/cameras/{camera_id}/auto-detect", response_model=AutoDetectResponse)
async def auto_detect_camera_zones(
    camera_id: int,
    payload: AutoDetectRequest = AutoDetectRequest(),
    db: Session = Depends(get_db),
):
    """Detect chairs (56) and dining tables (60) via yolo11n in RAM and cluster into draft zones."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    settings_row = _get_or_create_settings(db)
    padding_ratio = (
        payload.zone_padding_ratio
        if payload.zone_padding_ratio is not None
        else settings_row.zone_padding_ratio
    )
    confidence = (
        payload.confidence
        if payload.confidence is not None
        else settings_row.furniture_detect_confidence
    )

    raw_boxes = await ws_manager.request_furniture_boxes(
        camera_id=camera_id, confidence=confidence, timeout=15.0
    )

    if raw_boxes is None:
        jpeg_bytes = await ws_manager.request_live_snapshot(camera_id, timeout=3.0)
        if jpeg_bytes is None:
            jpeg_bytes = await asyncio.to_thread(_grab_fallback_snapshot_ram, cam.source)
        if jpeg_bytes is None:
            raise HTTPException(
                status_code=503,
                detail="Unable to capture live frame from camera source for auto-detection.",
            )
        try:
            raw_boxes = await asyncio.to_thread(
                detect_furniture_from_jpeg_bytes, jpeg_bytes, confidence
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Auto-detection inference failed: {exc}",
            ) from exc

    zones, raw_tables, raw_chairs = cluster_furniture_to_zones(
        raw_boxes=raw_boxes,
        mode=payload.mode,
        zone_padding_ratio=padding_ratio,
        sitting_hip_knee_ratio=settings_row.sitting_hip_knee_ratio,
    )
    return AutoDetectResponse(
        camera_id=camera_id,
        mode=payload.mode,
        zone_padding_ratio=padding_ratio,
        confidence=confidence,
        raw_tables_count=raw_tables,
        raw_chairs_count=raw_chairs,
        zones=zones,
    )


@app.post("/api/cameras/{camera_id}/magic-snap", response_model=MagicSnapResponse)
async def magic_snap_camera_zone(
    camera_id: int,
    payload: MagicSnapRequest,
    db: Session = Depends(get_db),
):
    """1-Click FastSAM + YOLOE segmentation snap around normalized click (x, y) in RAM."""
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    candidates = await ws_manager.request_magic_snap(
        camera_id=camera_id,
        x=payload.x,
        y=payload.y,
        mode=payload.mode,
        timeout=12.0,
    )
    if candidates is not None:
        zone = select_best_snap_candidate(
            candidates, payload.x, payload.y, mode=payload.mode
        )
        return MagicSnapResponse(camera_id=camera_id, mode=payload.mode, zone=zone)

    jpeg_bytes = await ws_manager.request_live_snapshot(camera_id, timeout=3.0)
    if jpeg_bytes is None:
        jpeg_bytes = await asyncio.to_thread(_grab_fallback_snapshot_ram, cam.source)
    if jpeg_bytes is None:
        raise HTTPException(
            status_code=503,
            detail="Unable to capture live frame from camera source for Magic Snap.",
        )

    zone = await asyncio.to_thread(
        magic_snap_from_jpeg_bytes, jpeg_bytes, payload.x, payload.y, payload.mode
    )
    return MagicSnapResponse(camera_id=camera_id, mode=payload.mode, zone=zone)


@app.get("/api/zones", response_model=list[ZoneOut])
def list_zones(camera_id: Optional[int] = Query(default=None), db: Session = Depends(get_db)):
    query = db.query(Zone)
    if camera_id is not None:
        query = query.filter(Zone.camera_id == camera_id)
    zones = query.order_by(Zone.id.asc()).all()
    return [zone_to_out(z) for z in zones]


@app.post("/api/zones", response_model=ZoneOut, status_code=201)
async def create_zone(payload: ZoneCreate, db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == payload.camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Target camera not found")
    zone = Zone(
        camera_id=payload.camera_id,
        name=payload.name,
        zone_type=payload.zone_type,
        points_json=json.dumps(payload.points),
        state="EMPTY",
    )
    db.add(zone)
    db.commit()
    db.refresh(zone)
    await ws_manager.notify_config_updated()
    return zone_to_out(zone)


@app.post("/api/zones/batch", response_model=list[ZoneOut], status_code=201)
async def create_zones_batch(payload: ZoneBatchCreate, db: Session = Depends(get_db)):
    """Save multiple reviewed/renamed zones atomically with a single config sync broadcast."""
    cam_ids = {z.camera_id for z in payload.zones}
    existing_cams = {
        c.id for c in db.query(Camera.id).filter(Camera.id.in_(list(cam_ids))).all()
    }
    missing = cam_ids - existing_cams
    if missing:
        raise HTTPException(status_code=404, detail=f"Target camera(s) not found: {sorted(missing)}")

    created_rows: list[Zone] = []
    for item in payload.zones:
        row = Zone(
            camera_id=item.camera_id,
            name=item.name,
            zone_type=item.zone_type,
            points_json=json.dumps(item.points),
            state="EMPTY",
        )
        db.add(row)
        created_rows.append(row)

    db.commit()
    for row in created_rows:
        db.refresh(row)

    await ws_manager.notify_config_updated()
    return [zone_to_out(row) for row in created_rows]


@app.put("/api/zones/{zone_id}", response_model=ZoneOut)
async def update_zone(zone_id: int, payload: ZoneUpdate, db: Session = Depends(get_db)):
    zone = db.query(Zone).filter(Zone.id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    if payload.name is not None:
        zone.name = payload.name
    if payload.zone_type is not None:
        zone.zone_type = payload.zone_type
    if payload.points is not None:
        zone.points_json = json.dumps(payload.points)
    zone.updated_at = utcnow()
    db.commit()
    db.refresh(zone)
    await ws_manager.notify_config_updated()
    return zone_to_out(zone)


@app.delete("/api/zones/{zone_id}", status_code=204)
async def delete_zone(zone_id: int, db: Session = Depends(get_db)):
    zone = db.query(Zone).filter(Zone.id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    db.delete(zone)
    db.commit()
    await ws_manager.notify_config_updated()
    return Response(status_code=204)


@app.post("/api/zones/{zone_id}/attend", response_model=ZoneOut)
async def attend_zone(zone_id: int, payload: AttendRequest, db: Session = Depends(get_db)):
    zone = db.query(Zone).filter(Zone.id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    updated_zone, resolved_alerts = mark_zone_attended(
        db,
        zone,
        resolved_by=payload.resolved_by,
        is_false_alarm=payload.is_false_alarm,
    )
    zone_out = zone_to_out(updated_zone)
    kpis = compute_daily_kpis(db).model_dump(mode="json")
    await ws_manager.broadcast_dashboard(
        {
            "type": "state_update",
            "zones": [zone_out.model_dump(mode="json")],
            "resolved_alerts": [
                AlertEventOut.model_validate(a).model_dump(mode="json") for a in resolved_alerts
            ],
            "kpis": kpis,
        }
    )
    await ws_manager.broadcast_vision(
        {"type": "zone_states", "states": {str(zone_out.id): zone_out.state}}
    )
    await ws_manager.broadcast_vision(
        {"type": "reset_zone_hold", "zone_id": zone_out.id, "cooldown_seconds": 5.0}
    )
    return zone_out


@app.post("/api/alerts/{alert_id}/feedback", response_model=AlertEventOut)
async def label_alert_feedback(
    alert_id: int,
    payload: AlertFeedbackRequest,
    db: Session = Depends(get_db),
):
    """Label a CALLING_WAITER alert as false alarm (`grooming_or_phone`) or verified (`calling_waiter`)."""
    alert = db.query(AlertEvent).filter(AlertEvent.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    alert.feedback_label = "grooming_or_phone" if payload.is_false_alarm else "calling_waiter"
    if alert.status == "ACTIVE":
        zone = db.query(Zone).filter(Zone.id == alert.zone_id).first()
        if zone:
            updated_zone, resolved_alerts = mark_zone_attended(
                db,
                zone,
                resolved_by=payload.resolved_by,
                is_false_alarm=payload.is_false_alarm,
            )
            zone_out = zone_to_out(updated_zone)
            kpis = compute_daily_kpis(db).model_dump(mode="json")
            await ws_manager.broadcast_dashboard(
                {
                    "type": "state_update",
                    "zones": [zone_out.model_dump(mode="json")],
                    "resolved_alerts": [
                        AlertEventOut.model_validate(a).model_dump(mode="json")
                        for a in resolved_alerts
                    ],
                    "kpis": kpis,
                }
            )
            await ws_manager.broadcast_vision(
                {"type": "zone_states", "states": {str(zone_out.id): zone_out.state}}
            )
            await ws_manager.broadcast_vision(
                {"type": "reset_zone_hold", "zone_id": zone_out.id, "cooldown_seconds": 5.0}
            )
            db.refresh(alert)
            return AlertEventOut.model_validate(alert)
        else:
            # Handle unassigned floor-call alerts (zone_id is None) cleanly so False Alarm actually resolves them!
            now_fb = utcnow()
            alert.status = "RESOLVED"
            alert.resolved_at = now_fb
            alert.resolved_by = f"{payload.resolved_by} (False Alarm)" if payload.is_false_alarm else payload.resolved_by
            alert.response_time_seconds = round(max(0.0, (now_fb - alert.created_at).total_seconds()), 2)
            db.commit()
            db.refresh(alert)
            kpis = compute_daily_kpis(db).model_dump(mode="json")
            await ws_manager.broadcast_dashboard(
                {
                    "type": "state_update",
                    "resolved_alerts": [AlertEventOut.model_validate(alert).model_dump(mode="json")],
                    "kpis": kpis,
                }
            )
            return AlertEventOut.model_validate(alert)
    db.commit()
    db.refresh(alert)
    return AlertEventOut.model_validate(alert)


def _load_action_trainer():
    repo_root = Path(__file__).resolve().parents[2]
    trainer_path = repo_root / "vision-engine" / "app" / "train_action_model.py"
    spec = importlib.util.spec_from_file_location("vision_train_action_model", str(trainer_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot locate action model trainer at {trainer_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@app.post("/api/model/retrain-action", response_model=RetrainActionResponse)
async def retrain_action_model(db: Session = Depends(get_db)):
    """
    Fine-tune and re-export `models/action_classifier.onnx` using synthetic
    priors + anonymized Waiter feedback sequences (`AlertEvent.pose_sequence_json`)
    and trigger a live hot-reload in the Vision Engine.
    """
    labeled_rows = (
        db.query(AlertEvent)
        .filter(
            AlertEvent.pose_sequence_json.isnot(None),
            AlertEvent.feedback_label.isnot(None),
        )
        .all()
    )
    feedback_samples: list[tuple[list, str]] = []
    for row in labeled_rows:
        try:
            seq = json.loads(row.pose_sequence_json)
        except (TypeError, json.JSONDecodeError):
            continue
        if seq and row.feedback_label:
            feedback_samples.append((seq, row.feedback_label))

    trainer = _load_action_trainer()
    metrics = await asyncio.to_thread(
        trainer.train_and_export_action_model,
        feedback_samples=feedback_samples,
    )
    vision_online = len(ws_manager.vision_clients) > 0
    if vision_online:
        await ws_manager.broadcast_vision({"type": "reload_action_model"})
    return RetrainActionResponse(**metrics, vision_reloaded=vision_online)


_FACE_ATTENDANCE_MOD_LOCK = threading.Lock()


def _load_face_attendance():
    existing = sys.modules.get("vision_face_attendance")
    if existing is not None:
        return existing
    with _FACE_ATTENDANCE_MOD_LOCK:
        existing = sys.modules.get("vision_face_attendance")
        if existing is not None:
            return existing
        repo_root = Path(__file__).resolve().parents[2]
        fa_path = repo_root / "vision-engine" / "app" / "face_attendance.py"
        spec = importlib.util.spec_from_file_location("vision_face_attendance", str(fa_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot locate face_attendance module at {fa_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


class EmployeePhotoUploadBody(BaseModel):
    images_b64: list[str] = Field(..., min_length=1, max_length=8)


@app.get("/api/employees", response_model=list[EmployeeOut])
def list_employees(db: Session = Depends(get_db)):
    rows = db.query(Employee).order_by(Employee.id.asc()).all()
    return [employee_to_out(e) for e in rows]


@app.post("/api/employees", response_model=EmployeeOut, status_code=201)
async def create_employee(payload: EmployeeCreate, db: Session = Depends(get_db)):
    emp = Employee(
        name=payload.name.strip(),
        role=payload.role,
        gender=str(getattr(payload, "gender", "") or "").strip(),
        department=payload.department.strip(),
        shift_start_time=payload.shift_start_time,
        shift_end_time=payload.shift_end_time,
        grace_minutes=payload.grace_minutes,
        notify_owner_on_arrival=payload.notify_owner_on_arrival,
        active=payload.active,
    )
    db.add(emp)
    db.commit()
    db.refresh(emp)
    await ws_manager.broadcast_vision({"type": "reload_employees"})
    return employee_to_out(emp)


@app.put("/api/employees/{employee_id}", response_model=EmployeeOut)
async def update_employee(
    employee_id: int, payload: EmployeeUpdate, db: Session = Depends(get_db)
):
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    for field_name, value in payload.model_dump(exclude_unset=True).items():
        if isinstance(value, str):
            value = value.strip()
        setattr(emp, field_name, value)
    db.commit()
    db.refresh(emp)
    await ws_manager.broadcast_vision({"type": "reload_employees"})
    return employee_to_out(emp)


@app.delete("/api/employees/{employee_id}", status_code=204)
async def delete_employee(employee_id: int, db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    db.delete(emp)
    db.commit()
    await ws_manager.broadcast_vision({"type": "reload_employees"})
    return Response(status_code=204)


@app.post("/api/employees/{employee_id}/photos", response_model=EmployeePhotoUploadOut)
async def upload_employee_photos(
    employee_id: int, payload: EmployeePhotoUploadBody, db: Session = Depends(get_db)
):
    """Extract 512-D ArcFace embeddings from 1-6 uploaded reference photos and sync Vision Engine."""
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")

    fa_mod = _load_face_attendance()
    models_dir = Path(__file__).resolve().parents[2] / "vision-engine" / "models"

    try:
        existing_embs: list[list[float]] = json.loads(emp.face_embeddings_json)
    except (TypeError, json.JSONDecodeError):
        existing_embs = []
    try:
        existing_thumbs: list[str] = json.loads(emp.photo_thumbnails_json)
    except (TypeError, json.JSONDecodeError):
        existing_thumbs = []

    expected_dim = getattr(fa_mod, "EMBEDDING_DIM", 512)
    # Filter existing_embs and existing_thumbs in strict lockstep so thumbnails never desync from embeddings!
    paired_embs: list[list[float]] = []
    paired_thumbs: list[str] = []
    for idx_e, emb_e in enumerate(existing_embs):
        if isinstance(emb_e, list) and len(emb_e) == expected_dim:
            paired_embs.append(emb_e)
            if idx_e < len(existing_thumbs):
                paired_thumbs.append(existing_thumbs[idx_e])
    existing_embs = paired_embs
    existing_thumbs = paired_thumbs

    added_scores: list[float] = []
    for raw_b64 in payload.images_b64:
        b64_part = raw_b64.split(",", 1)[-1].strip()
        try:
            raw_bytes = b64decode(b64_part)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image encoding: {exc}") from exc

        try:
            res = await asyncio.to_thread(
                fa_mod.extract_face_embedding_from_image, img_bgr, models_dir
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        new_vec = np.asarray(res["embedding"], dtype=np.float32)
        new_norm = float(np.linalg.norm(new_vec))
        if new_norm > 1e-6:
            new_vec = new_vec / new_norm
        if len(existing_embs) >= 2:
            prev_mat = np.asarray(existing_embs, dtype=np.float32)
            prev_norms = np.linalg.norm(prev_mat, axis=1, keepdims=True)
            prev_mat = prev_mat / np.maximum(prev_norms, 1e-6)
            best_peer_sim = float(np.max(prev_mat @ new_vec))
            if best_peer_sim < 0.22:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Face photo looks like an extreme downward angle or different person "
                        f"(match {best_peer_sim:.2f} < 0.22 vs existing photos). Please upload a clearer front/45-degree angle."
                    ),
                )

        existing_embs.append(res["embedding"])
        if res.get("thumbnail_b64"):
            existing_thumbs.append(res["thumbnail_b64"])
        added_scores.append(float(res["face_score"]))

    # Cross-employee similarity audit: warn admin if an uploaded photo looks dangerously close to another employee
    similarity_warnings: list[str] = []
    if existing_embs:
        other_emps = (
            db.query(Employee)
            .filter(Employee.id != emp.id, Employee.active.is_(True))
            .all()
        )
        new_added_vecs = existing_embs[-len(added_scores) :] if added_scores else []
        if new_added_vecs and other_emps:
            new_mat = np.asarray(new_added_vecs, dtype=np.float32)
            new_mat = new_mat / np.maximum(np.linalg.norm(new_mat, axis=1, keepdims=True), 1e-6)
            for oe in other_emps:
                try:
                    o_embs = json.loads(oe.face_embeddings_json)
                    o_embs = [e for e in o_embs if isinstance(e, list) and len(e) == expected_dim]
                except Exception:
                    o_embs = []
                if not o_embs:
                    continue
                o_mat = np.asarray(o_embs, dtype=np.float32)
                o_mat = o_mat / np.maximum(np.linalg.norm(o_mat, axis=1, keepdims=True), 1e-6)
                peak_sim = float(np.max(new_mat @ o_mat.T))
                if peak_sim >= 0.45:
                    similarity_warnings.append(
                        f"Uploaded photo closely resembles {oe.name} (similarity {peak_sim:.2f}). "
                        f"Verify photo belongs to {emp.name} or enroll a live CCTV capture."
                    )

    # Keep up to 8 photos per employee (matches EmployeePhotoUploadBody max_length=8!)
    emp.face_embeddings_json = json.dumps(existing_embs[-8:])
    emp.photo_thumbnails_json = json.dumps(existing_thumbs[-8:])
    emp.daily_reid_date = None
    emp.daily_reid_json = None
    db.commit()
    db.refresh(emp)
    await ws_manager.broadcast_vision({"type": "reload_employees"})
    return EmployeePhotoUploadOut(
        employee=employee_to_out(emp),
        added_count=len(added_scores),
        scores=added_scores,
        similarity_warnings=similarity_warnings,
    )


@app.delete("/api/employees/{employee_id}/photos", response_model=EmployeeOut)
async def clear_employee_photos(employee_id: int, db: Session = Depends(get_db)):
    emp = db.query(Employee).filter(Employee.id == employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    emp.face_embeddings_json = "[]"
    emp.photo_thumbnails_json = "[]"
    emp.daily_reid_date = None
    emp.daily_reid_json = None
    db.commit()
    db.refresh(emp)
    await ws_manager.broadcast_vision({"type": "reload_employees"})
    return employee_to_out(emp)


@app.get("/api/vision/employees", response_model=list[VisionEmployeeOut])
def get_vision_employees(date_str: Optional[str] = Query(default=None), db: Session = Depends(get_db)):
    _auto_upgrade_legacy_face_embeddings(db)
    today_str = date_str or datetime.now().strftime("%Y-%m-%d")
    rows = db.query(Employee).filter(Employee.active.is_(True)).order_by(Employee.id.asc()).all()
    out: list[VisionEmployeeOut] = []
    for emp in rows:
        try:
            embs = json.loads(emp.face_embeddings_json)
        except (TypeError, json.JSONDecodeError):
            embs = []
        if not embs:
            continue
        daily_faces: list[list[float]] = []
        daily_torsos: list[list[float]] = []
        daily_bodies: list[list[float]] = []
        last_seat_bbox: list[float] = []
        last_seat_ts: float = 0.0
        if emp.daily_reid_date == today_str and emp.daily_reid_json:
            try:
                cached = json.loads(emp.daily_reid_json)
                if isinstance(cached, dict):
                    daily_faces = list(cached.get("daily_face_embeddings") or [])[:10]
                    daily_torsos = list(cached.get("daily_torso_signatures") or [])[:6]
                    daily_bodies = list(cached.get("daily_body_embeddings") or [])[:24]
                    raw_sb = cached.get("last_seat_bbox") or []
                    if isinstance(raw_sb, list) and len(raw_sb) == 4:
                        last_seat_bbox = [float(x) for x in raw_sb]
                    last_seat_ts = float(cached.get("last_seat_ts") or 0.0)
            except (TypeError, json.JSONDecodeError, ValueError):
                pass
        out.append(
            VisionEmployeeOut(
                id=emp.id,
                name=emp.name,
                role=emp.role,
                gender=str(getattr(emp, "gender", "") or ""),
                active=emp.active,
                face_embeddings=embs,
                daily_face_embeddings=daily_faces,
                daily_torso_signatures=daily_torsos,
                daily_body_embeddings=daily_bodies,
                last_seat_bbox=last_seat_bbox,
                last_seat_ts=last_seat_ts,
            )
        )
    return out


@app.post("/api/vision/employees/{employee_id}/daily-cache", status_code=200)
def save_vision_employee_daily_cache(
    employee_id: int,
    payload: DailyReidUpdateBody,
    db: Session = Depends(get_db),
):
    """Persist today-only learned CCTV face angles, torso, OSNet 360 body & last seat across restarts."""
    emp = db.query(Employee).filter(Employee.id == employee_id, Employee.active.is_(True)).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    cache_obj = {
        "daily_face_embeddings": payload.daily_face_embeddings[-10:],
        "daily_torso_signatures": payload.daily_torso_signatures[-6:],
        "daily_body_embeddings": payload.daily_body_embeddings[-24:],
        "last_seat_bbox": [round(float(x), 4) for x in payload.last_seat_bbox[:4]] if len(payload.last_seat_bbox) == 4 else [],
        "last_seat_ts": round(float(payload.last_seat_ts or 0.0), 1),
    }
    emp.daily_reid_date = payload.date_str.strip()
    emp.daily_reid_json = json.dumps(cache_obj)
    db.commit()
    return {"status": "saved", "employee_id": emp.id, "date_str": emp.daily_reid_date}


@app.get("/api/attendance/daily-report-preview")
def preview_daily_master_report(db: Session = Depends(get_db)):
    """Preview the 21:00 (9 PM) consolidated Present + Absent Telegram report."""
    text, data = build_daily_master_report(db, camera_monitors=ws_manager.camera_monitors)
    return {"message": text, **data}


@app.get("/api/attendance", response_model=list[AttendanceLogOut])
def list_attendance_logs(
    date_str: Optional[str] = Query(default=None),
    role: Optional[str] = Query(default=None),
    employee_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    query = (
        db.query(AttendanceLog, Employee)
        .options(selectinload(AttendanceLog.sessions))
        .join(Employee, AttendanceLog.employee_id == Employee.id)
        .filter(AttendanceLog.date_str == target_date)
    )
    if role and role != "all":
        query = query.filter(Employee.role == role)
    if employee_id is not None:
        query = query.filter(AttendanceLog.employee_id == employee_id)
    rows = query.order_by(AttendanceLog.first_seen_at.asc()).all()
    camera_names = {int(cid): str(cname) for cid, cname in db.query(Camera.id, Camera.name).all()}
    return [attendance_to_out(log, emp, camera_names=camera_names) for log, emp in rows]


@app.delete("/api/attendance/{log_id}")
async def delete_attendance_log(log_id: int, db: Session = Depends(get_db)):
    """Admin cleanup: delete a mistaken attendance record, its sessions, and today's arrival alert."""
    log = db.query(AttendanceLog).filter(AttendanceLog.id == log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Attendance log not found")
    emp = db.query(Employee).filter(Employee.id == log.employee_id).first()
    emp_name = emp.name if emp else ""
    target_date = log.date_str
    db.query(AttendanceSession).filter(AttendanceSession.attendance_log_id == log.id).delete()
    if emp_name:
        # Resolve ONLY active arrival/exit alerts belonging to THIS employee (word-boundary match) on THIS target_date!
        name_pat = re.compile(rf"^{re.escape(emp_name)}(?:\s|\(|$)")
        try:
            d_local = datetime.strptime(target_date, "%Y-%m-%d").astimezone()
            d_start_utc = d_local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).replace(tzinfo=None)
            d_end_utc = (d_local.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).astimezone(timezone.utc).replace(tzinfo=None)
        except Exception:
            d_start_utc = None
            d_end_utc = None
        al_q = db.query(AlertEvent).filter(
            AlertEvent.event_type.in_(["EMPLOYEE_ARRIVED", "EMPLOYEE_DEPARTED", "EMPLOYEE_RETURNED"]),
            AlertEvent.status == "ACTIVE",
        )
        if d_start_utc is not None and d_end_utc is not None:
            al_q = al_q.filter(AlertEvent.created_at >= d_start_utc, AlertEvent.created_at < d_end_utc)
        for al in al_q.all():
            if al.message and name_pat.match(al.message):
                al.status = "RESOLVED"
                al.resolved_at = utcnow()
                al.resolved_by = "Admin Delete"
    db.delete(log)
    db.commit()
    await ws_manager.broadcast_dashboard(
        {
            "type": "state_update",
            "attendance_updated": True,
            "date_str": target_date,
            "deleted_id": log_id,
        }
    )
    return {"ok": True, "deleted_id": log_id, "employee_name": emp_name, "date_str": target_date}


@app.get("/api/attendance/export")
def export_attendance_csv(
    date_str: Optional[str] = Query(default=None),
    role: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    logs = list_attendance_logs(date_str=date_str, role=role, employee_id=None, db=db)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Date",
            "Employee Name",
            "Role",
            "Department",
            "Shift Start",
            "Shift End",
            "First Seen (UTC)",
            "Last Seen (UTC)",
            "Exit Time (UTC)",
            "Status",
            "Late Minutes",
            "Overtime Minutes",
            "Total Span Minutes",
            "Active Present Minutes",
            "Break Minutes",
            "Currently Inside",
            "Visits",
            "Session Timeline (IN -> OUT)",
            "Match Confidence",
        ]
    )
    for row in logs:
        timeline = " | ".join(
            f"{s.in_at.strftime('%H:%M:%S')} -> {s.out_at.strftime('%H:%M:%S') if s.out_at else 'Inside'} ({s.duration_minutes:.1f}m)"
            for s in row.sessions
        )
        writer.writerow(
            [
                row.date_str,
                row.employee_name,
                row.employee_role,
                row.department,
                row.shift_start_time,
                row.shift_end_time,
                row.first_seen_at.isoformat(),
                row.last_seen_at.isoformat(),
                row.exit_at.isoformat() if row.exit_at else "",
                row.status,
                row.late_minutes,
                row.overtime_minutes,
                row.total_span_minutes,
                row.total_present_minutes,
                row.total_break_minutes,
                "YES" if row.is_currently_present else "NO",
                row.visit_count,
                timeline,
                row.match_confidence,
            ]
        )
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="attendance_{target_date}.csv"'},
    )


@app.post("/api/alerts/{alert_id}/resolve", response_model=AlertEventOut)
async def resolve_alert_by_id(alert_id: int, db: Session = Depends(get_db)):
    """Resolve/acknowledge an alert directly (used for Owner arrival alerts without zones)."""
    alert = db.query(AlertEvent).filter(AlertEvent.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    now = utcnow()
    if alert.status != "RESOLVED":
        alert.status = "RESOLVED"
        alert.resolved_at = now
        alert.resolved_by = "Owner"
        alert.response_time_seconds = round(max(0.0, (now - alert.created_at).total_seconds()), 2)
        db.commit()
        db.refresh(alert)
        await ws_manager.broadcast_dashboard(
            {
                "type": "state_update",
                "zones": [],
                "new_alerts": [],
                "resolved_alerts": [AlertEventOut.model_validate(alert).model_dump(mode="json")],
                "kpis": compute_daily_kpis(db).model_dump(mode="json"),
            }
        )
    return AlertEventOut.model_validate(alert)


@app.get("/api/alerts", response_model=list[AlertEventOut])
def list_alerts(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    query = db.query(AlertEvent)
    if status:
        query = query.filter(AlertEvent.status == status.upper())
    return query.order_by(AlertEvent.created_at.desc()).limit(limit).all()


@app.get("/api/metrics/kpis", response_model=KPIStatsOut)
def get_kpis(db: Session = Depends(get_db)):
    return compute_daily_kpis(db)


class HardwarePresetApplyBody(BaseModel):
    hardware_tier: Optional[str] = Field(default=None, max_length=32)
    target_fps: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    inference_imgsz: Optional[int] = Field(default=None, ge=320, le=1280)
    object_detect_model: Optional[str] = Field(
        default=None,
        pattern="^(rfdetr-small|rfdetr-nano|rfdetr-medium|yolo11m|yolo11s|yolo11n)$",
    )
    object_detect_imgsz: Optional[int] = Field(default=None, ge=320, le=1280)
    pose_model_name: Optional[str] = Field(default=None, pattern="^(yolo11n-pose|yolo11s-pose)$")
    vlm_backend: Optional[str] = Field(default=None, pattern="^(clip_fast|gemini_api|openvino_local|openai_compatible|off)$")
    enable_vlm_activity: Optional[bool] = None
    vlm_interval_seconds: Optional[float] = Field(default=None, ge=1.5, le=30.0)
    max_stream_width: Optional[int] = Field(default=None, ge=480, le=1920)
    live_stream_jpeg_quality: Optional[int] = Field(default=None, ge=50, le=98)
    force: bool = False


def _probe_host_hardware_preset(active_cameras: int = 1) -> dict:
    """Compute PC hardware tier & recommended camera/model parameters cleanly from host specs (aligned with Vision Engine)."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_gb = round(vm.total / (1024 ** 3), 1)
        avail_ram_gb = round(vm.available / (1024 ** 3), 1)
        cpu_cores = int(os.cpu_count() or 4)
    except Exception:
        ram_gb = 16.0
        avail_ram_gb = 16.0
        cpu_cores = int(os.cpu_count() or 4)

    vram_gb = 0.0
    gpu_name = ""
    has_intel_igpu = False
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / (1024 ** 3), 1)
            gpu_name = str(props.name or "")
    except Exception:
        pass
    if vram_gb < 4.0 and ram_gb >= 12.0:
        try:
            import openvino as ov

            core = ov.Core()
            if "GPU" in [str(d).upper() for d in core.available_devices]:
                has_intel_igpu = True
                gpu_name = str(core.get_property("GPU", "FULL_DEVICE_NAME") or "Intel Integrated GPU")
        except Exception:
            pass

    cams = max(1, int(active_cameras or 1))
    low_free_ram = avail_ram_gb < 6.5
    if vram_gb >= 4.0 and ram_gb >= 12.0:
        tier = "high_gpu"
        base_fps, base_inf, base_obj = 12.0, 640, 512
        cap_w, cap_h, cap_fps = 1280, 720, 15.0
        obj_model, pose_model = "rfdetr-small", "yolo11s-pose"
        vlm_backend, vlm_on, vlm_int = "clip_fast", True, 1.5
        stream_w, jpeg_q = 1024, 82
    elif has_intel_igpu and ram_gb >= 12.0:
        tier = "intel_igpu"
        tight_ram = avail_ram_gb < 3.0
        gpu_low = (gpu_name or "").lower()
        is_uhd_igpu = ("uhd" in gpu_low) or ("hd graphics" in gpu_low)
        if is_uhd_igpu:
            base_fps, base_inf, base_obj = (5.0 if tight_ram else 6.0), 480, 512
            cap_w, cap_h, cap_fps = 1280, 720, 10.0
            obj_model = "rfdetr-small" if cams == 1 else "yolo11n"
            pose_model = "yolo11n-pose"
            vlm_backend, vlm_on, vlm_int = "clip_fast", True, 3.5
            stream_w, jpeg_q = (832 if tight_ram else 960), 78
        else:
            base_fps, base_inf, base_obj = (7.0 if tight_ram else 9.0), 640, (512 if cams == 1 else 640)
            cap_w, cap_h, cap_fps = 1280, 720, 12.0
            obj_model = "rfdetr-small" if cams == 1 else "yolo11s"
            pose_model = "yolo11n-pose" if (tight_ram or cams >= 2) else "yolo11s-pose"
            vlm_backend, vlm_on, vlm_int = "clip_fast", True, 1.5
            stream_w, jpeg_q = (832 if tight_ram else 960), 78
    elif low_free_ram:
        tier = "lite"
        base_fps, base_inf, base_obj = 4.0, 640, (512 if cams == 1 else 480)
        cap_w, cap_h, cap_fps = 1280, 720, 6.0
        obj_model, pose_model = ("rfdetr-small" if cams == 1 else "yolo11n"), "yolo11n-pose"
        vlm_backend, vlm_on, vlm_int = "clip_fast", True, 2.0
        stream_w, jpeg_q = 768, 72
    elif ram_gb >= 12.0 and cpu_cores >= 4:
        tier = "balanced"
        base_fps, base_inf, base_obj = 6.0, 640, (512 if cams == 1 else 640)
        cap_w, cap_h, cap_fps = 1280, 720, 10.0
        obj_model, pose_model = ("rfdetr-small" if cams == 1 else "yolo11n"), "yolo11n-pose"
        vlm_backend, vlm_on, vlm_int = "clip_fast", True, 1.5
        stream_w, jpeg_q = 960, 78
    else:
        tier = "lite"
        base_fps, base_inf, base_obj = 4.0, 640, (512 if cams == 1 else 480)
        cap_w, cap_h, cap_fps = 1280, 720, 6.0
        obj_model, pose_model = ("rfdetr-small" if cams == 1 else "yolo11n"), "yolo11n-pose"
        vlm_backend, vlm_on, vlm_int = "clip_fast", True, 2.0
        stream_w, jpeg_q = 768, 72

    scale = 1.0 if cams == 1 else (0.65 if cams == 2 else max(0.35, 1.4 / cams))
    rec_fps = round(max(1.5, base_fps * scale), 1)
    return {
        "hardware_tier": tier,
        "total_ram_gb": ram_gb,
        "vram_gb": vram_gb,
        "gpu_name": gpu_name,
        "cpu_cores": cpu_cores,
        "active_cameras": cams,
        "target_fps": rec_fps,
        "inference_imgsz": base_inf,
        "object_detect_model": obj_model,
        "object_detect_imgsz": base_obj,
        "pose_model_name": pose_model,
        "capture_width": cap_w,
        "capture_height": cap_h,
        "capture_fps": cap_fps,
        "recommended_capture_res": f"{cap_w}x{cap_h}@{int(cap_fps)}fps",
        "vlm_backend": vlm_backend,
        "enable_vlm_activity": vlm_on,
        "vlm_interval_seconds": round(vlm_int / min(1.0, scale), 1) if vlm_on else vlm_int,
        "max_stream_width": stream_w,
        "live_stream_jpeg_quality": jpeg_q,
    }


@app.get("/api/hardware", response_model=HardwareTelemetryPayload)
def get_hardware_status():
    return HardwareTelemetryPayload(**ws_manager.latest_hardware)


@app.get("/api/hardware/profile")
def get_hardware_profile(db: Session = Depends(get_db)):
    cams = max(1, db.query(Camera).filter(Camera.enabled.is_(True)).count())
    preset = _probe_host_hardware_preset(cams)
    return {
        "preset": preset,
        "live_hardware": ws_manager.latest_hardware,
    }


@app.post("/api/hardware/apply-preset", response_model=SystemSettingsOut)
async def apply_hardware_preset(
    payload: Optional[HardwarePresetApplyBody] = None,
    db: Session = Depends(get_db),
):
    """Apply PC hardware-recommended FPS, inference resolution, stream cap & VLM preset."""
    row = _get_or_create_settings(db)
    force = bool(payload.force) if payload else False
    if not force and not bool(getattr(row, "auto_hardware_tune", True)):
        return row

    cams = max(1, db.query(Camera).filter(Camera.enabled.is_(True)).count())
    rec = _probe_host_hardware_preset(cams)

    before_snap = (
        row.detected_hardware_tier,
        round(float(row.target_fps), 2),
        int(row.inference_imgsz),
        row.object_detect_model,
        int(row.object_detect_imgsz),
        row.pose_model_name,
        row.vlm_backend,
        bool(row.enable_vlm_activity),
        round(float(row.vlm_interval_seconds), 2),
        int(row.max_stream_width),
        int(row.live_stream_jpeg_quality),
        bool(row.auto_hardware_tune),
    )

    row.detected_hardware_tier = (payload.hardware_tier if payload and payload.hardware_tier else rec["hardware_tier"])
    row.target_fps = float(payload.target_fps if payload and payload.target_fps is not None else rec["target_fps"])
    row.inference_imgsz = int(payload.inference_imgsz if payload and payload.inference_imgsz is not None else rec["inference_imgsz"])
    row.object_detect_model = str(
        payload.object_detect_model if payload and payload.object_detect_model else rec["object_detect_model"]
    )
    row.object_detect_imgsz = int(
        payload.object_detect_imgsz if payload and payload.object_detect_imgsz is not None else rec["object_detect_imgsz"]
    )
    row.pose_model_name = str(
        payload.pose_model_name if payload and payload.pose_model_name else rec["pose_model_name"]
    )
    # Never let hardware auto-tune overwrite a user-configured cloud/open-vocab VLM or explicit opt-out
    # unless the caller explicitly forced a preset override (force=True)!
    cur_vlm_backend = str(getattr(row, "vlm_backend", "") or "").strip().lower()
    cur_vlm_key = str(getattr(row, "vlm_api_key", "") or "").strip()
    explicit_vlm_override = bool(force and payload and payload.vlm_backend)
    preserve_custom_vlm = (not explicit_vlm_override) and (
        cur_vlm_backend in {"gemini_api", "openai_compatible", "openvino_local", "off"}
        or bool(cur_vlm_key)
    )
    if not preserve_custom_vlm:
        row.vlm_backend = str(payload.vlm_backend if payload and payload.vlm_backend else rec["vlm_backend"])
        row.enable_vlm_activity = bool(
            payload.enable_vlm_activity if payload and payload.enable_vlm_activity is not None else rec["enable_vlm_activity"]
        )
        row.vlm_interval_seconds = float(
            payload.vlm_interval_seconds if payload and payload.vlm_interval_seconds is not None else rec["vlm_interval_seconds"]
        )
    row.max_stream_width = int(
        payload.max_stream_width if payload and payload.max_stream_width is not None else rec["max_stream_width"]
    )
    row.live_stream_jpeg_quality = int(
        payload.live_stream_jpeg_quality if payload and payload.live_stream_jpeg_quality is not None else rec["live_stream_jpeg_quality"]
    )
    if force:
        row.auto_hardware_tune = True

    after_snap = (
        row.detected_hardware_tier,
        round(float(row.target_fps), 2),
        int(row.inference_imgsz),
        row.object_detect_model,
        int(row.object_detect_imgsz),
        row.pose_model_name,
        row.vlm_backend,
        bool(row.enable_vlm_activity),
        round(float(row.vlm_interval_seconds), 2),
        int(row.max_stream_width),
        int(row.live_stream_jpeg_quality),
        bool(row.auto_hardware_tune),
    )
    if after_snap != before_snap:
        row.updated_at = utcnow()
        db.commit()
        db.refresh(row)
        await ws_manager.notify_config_updated()
    return row


@app.get("/api/cameras/{camera_id}/monitor", response_model=CameraMonitorSummary)
def get_camera_monitor(camera_id: int):
    cached = ws_manager.get_camera_monitor(camera_id)
    if cached is not None:
        return CameraMonitorSummary.model_validate(cached)
    return CameraMonitorSummary(camera_id=camera_id)


@app.get("/api/vision/config", response_model=VisionConfigOut)
def get_vision_config(db: Session = Depends(get_db)):
    settings_row = _get_or_create_settings(db)
    cameras = db.query(Camera).order_by(Camera.id.asc()).all()
    zones = [zone_to_out(z) for z in db.query(Zone).order_by(Zone.id.asc()).all()]
    return VisionConfigOut(
        settings=SystemSettingsOut.model_validate(settings_row),
        cameras=[CameraOut.model_validate(c) for c in cameras],
        zones=zones,
    )


@app.post("/api/vision/telemetry", status_code=202)
async def ingest_vision_telemetry(batch: VisionTelemetryBatch, db: Session = Depends(get_db)):
    await _process_telemetry_batch(db, batch)
    return {"status": "accepted"}


@app.websocket("/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket):
    await ws_manager.connect_dashboard(websocket)
    try:
        # Send immediate initial state snapshot upon connection
        db = SessionLocal()
        try:
            zones = [zone_to_out(z).model_dump(mode="json") for z in db.query(Zone).all()]
            alerts = [
                AlertEventOut.model_validate(a).model_dump(mode="json")
                for a in db.query(AlertEvent)
                .order_by(AlertEvent.created_at.desc())
                .limit(50)
                .all()
            ]
            kpis = compute_daily_kpis(db).model_dump(mode="json")
        finally:
            db.close()

        await websocket.send_text(
            json.dumps(
                {
                    "type": "initial_state",
                    "zones": zones,
                    "alerts": alerts,
                    "kpis": kpis,
                    "hardware": ws_manager.latest_hardware,
                    "camera_monitors": {
                        str(cid): mon for cid, mon in ws_manager.camera_monitors.items()
                    },
                },
                default=str,
            )
        )

        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        await ws_manager.disconnect_dashboard(websocket)
    except Exception:
        await ws_manager.disconnect_dashboard(websocket)


@app.websocket("/ws/vision")
async def vision_websocket(websocket: WebSocket):
    await ws_manager.connect_vision(websocket)
    try:
        while True:
            ws_msg = await websocket.receive()
            if ws_msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
            raw_bytes = ws_msg.get("bytes")
            if raw_bytes is not None:
                ws_manager.handle_live_binary_message(raw_bytes)
                continue
            raw_msg = ws_msg.get("text")
            if raw_msg is None:
                continue
            data = json.loads(raw_msg)
            msg_type = data.get("type")

            if msg_type == "telemetry":
                try:
                    batch = VisionTelemetryBatch.model_validate(data["payload"])
                    db = SessionLocal()
                    try:
                        await _process_telemetry_batch(db, batch)
                    finally:
                        db.close()
                except Exception as tel_exc:
                    logging.getLogger("backend.ws").warning("Telemetry batch error (kept /ws/vision alive): %s", tel_exc)
            elif msg_type == "snapshot_response":
                camera_id = int(data["camera_id"])
                jpeg_b64 = data["jpeg_b64"]
                ws_manager.handle_vision_snapshot_message(camera_id, jpeg_b64)
            elif msg_type == "auto_detect_response":
                request_id = str(data["request_id"])
                boxes = list(data.get("boxes", []))
                ws_manager.handle_vision_furniture_message(request_id, boxes)
            elif msg_type == "magic_snap_response":
                request_id = str(data["request_id"])
                candidates = list(data.get("candidates", []))
                ws_manager.handle_vision_magic_snap_message(request_id, candidates)
            elif msg_type == "live_frame":
                camera_id = int(data["camera_id"])
                jpeg_b64 = data["jpeg_b64"]
                is_overlay = bool(data.get("overlay", False))
                ws_manager.handle_live_frame_message(camera_id, jpeg_b64, overlay=is_overlay)
            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        await ws_manager.disconnect_vision(websocket)
    except Exception as ws_exc:
        logging.getLogger("backend.ws").warning("Vision WS closed: %s", ws_exc)
        await ws_manager.disconnect_vision(websocket)


@app.get("/api/cameras/{camera_id}/heatmap")
def get_camera_heatmap(
    camera_id: int,
    date_str: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return get_spatial_heatmap(db, camera_id=camera_id, date_str=date_str)


@app.get("/api/cameras/{camera_id}/zone-audit")
def get_camera_zone_audit(
    camera_id: int,
    date_str: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return audit_and_suggest_zones(db, camera_id=camera_id, date_str=date_str)


@app.get("/api/analytics/overview")
def get_analytics_overview(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    employee_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    settings_row = _get_or_create_settings(db)
    return compute_analytics_overview(
        db=db,
        settings=settings_row,
        start_date=start_date,
        end_date=end_date,
        employee_id=employee_id,
    )


@app.get("/api/analytics/timeline")
def get_analytics_timeline(
    date_str: Optional[str] = Query(default=None),
    employee_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    return get_employee_timeline(db=db, date_str=date_str, employee_id=employee_id)


@app.get("/api/analytics/report", response_class=HTMLResponse)
def get_executive_report(
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    settings_row = _get_or_create_settings(db)
    html_doc = render_executive_report_html(
        db=db,
        settings=settings_row,
        start_date=start_date,
        end_date=end_date,
    )
    return HTMLResponse(content=html_doc)


@app.post("/api/feedback/activity")
def submit_activity_feedback(
    payload: ActivityFeedbackCreate,
    db: Session = Depends(get_db),
):
    row = record_activity_feedback(
        db=db,
        camera_id=payload.camera_id,
        employee_id=payload.employee_id,
        person_name=payload.person_name,
        predicted_activity=payload.predicted_activity,
        corrected_activity=payload.corrected_activity,
        evidence=payload.evidence,
        note=payload.note,
    )
    return {"status": "saved", "id": row.id}


@app.get("/api/diagnostics/accuracy")
def get_ai_diagnostics(db: Session = Depends(get_db)):
    hw_snapshot = ws_manager.latest_hardware if isinstance(ws_manager.latest_hardware, dict) else {}
    return compute_ai_diagnostics(db=db, hardware_telemetry=hw_snapshot)


def _mount_frontend_spa(target_app: FastAPI) -> None:
    """Serve built React SPA from frontend/dist on port 8000 for 1-port production installs."""
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        return
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        target_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

    @target_app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str):
        if full_path.startswith(("api/", "ws/", "tryon_media/", "docs", "redoc", "openapi.json", "health")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
            return FileResponse(str(candidate))
        return FileResponse(str(index_html))


_mount_frontend_spa(app)
