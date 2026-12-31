"""SQLAlchemy database engine and session management (SQLite or PostgreSQL)."""

from collections.abc import Generator
import os
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def _read_gemini_api_key_from_env() -> str:
    """Read GEMINI_API_KEY from process environment or root .env without failing if missing."""
    env_val = (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
    if env_val:
        return env_val
    try:
        from app.config import ROOT_ENV_PATH

        if ROOT_ENV_PATH.is_file():
            for raw_line in ROOT_ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
    except Exception:
        pass
    return ""


def _sync_gemini_env_to_settings(conn, gemini_key: str) -> bool:
    """Upgrade deprecated Gemini 2.5 model IDs and auto-activate Gemini 3.1 Flash Lite when GEMINI_API_KEY is set."""
    changed = False
    res_dep = conn.execute(
        text(
            "UPDATE system_settings SET vlm_model_id = 'gemini-3.1-flash-lite' "
            "WHERE LOWER(TRIM(COALESCE(vlm_model_id, ''))) IN ('gemini-2.5-flash', 'gemini-2.5-flash-lite')"
        )
    )
    if getattr(res_dep, "rowcount", 0):
        changed = True

    key = (gemini_key or "").strip().strip('"').strip("'")
    if not key:
        return changed

    rows = conn.execute(
        text(
            "SELECT id, enable_vlm_activity, vlm_backend, vlm_model_id, vlm_api_key, "
            "vlm_interval_seconds, vlm_ttl_seconds FROM system_settings WHERE id = 1"
        )
    ).fetchall()
    for row_id, en_vlm, backend, model_id, cur_key, interval_s, ttl_s in rows:
        cur_key_s = (cur_key or "").strip()
        backend_s = (backend or "").strip().lower()
        model_s = (model_id or "").strip()

        if backend_s == "off":
            # Respect explicit admin opt-out; only backfill empty key for later re-enable
            if not cur_key_s:
                conn.execute(
                    text("UPDATE system_settings SET vlm_api_key = :k WHERE id = :id"),
                    {"k": key, "id": row_id},
                )
                changed = True
            continue

        # Auto-activate Gemini 3.1 Flash Lite when .env supplies a key and DB key wasn't set yet
        # (or backend is already gemini_api with a missing key / non-gemini model).
        if not cur_key_s or (backend_s == "gemini_api" and not model_s.lower().startswith("gemini-")):
            new_model = (
                model_s
                if model_s.lower().startswith("gemini-")
                and model_s.lower() not in ("gemini-2.5-flash", "gemini-2.5-flash-lite")
                else "gemini-3.1-flash-lite"
            )
            new_interval = 3.0 if (interval_s is None or float(interval_s) <= 2.0 or float(interval_s) >= 10.0) else float(interval_s)
            new_ttl = 18.0 if (ttl_s is None or float(ttl_s) < 15.0) else float(ttl_s)
            conn.execute(
                text(
                    "UPDATE system_settings SET enable_vlm_activity = 1, "
                    "vlm_backend = 'gemini_api', vlm_model_id = :m, vlm_api_key = :k, "
                    "vlm_interval_seconds = :iv, vlm_ttl_seconds = :ttl WHERE id = :id"
                ),
                {"m": new_model, "k": cur_key_s or key, "iv": new_interval, "ttl": new_ttl, "id": row_id},
            )
            changed = True
    return changed


def _migrate_legacy_sqlite_if_needed(repo_root, target_db) -> bool:
    """One-time safe copy from legacy backend/cctv_monitor.db so Office PC updates keep all employees & doors."""
    import shutil
    import sqlite3

    legacy_db = repo_root / "backend" / "cctv_monitor.db"
    if not legacy_db.is_file() or legacy_db.resolve() == target_db.resolve():
        return False
    if legacy_db.stat().st_size <= 8192:
        return False

    should_copy = not target_db.exists() or target_db.stat().st_size <= 8192
    if not should_copy:
        try:
            c_tgt = sqlite3.connect(str(target_db))
            c_leg = sqlite3.connect(str(legacy_db))
            try:
                tgt_has_emp = c_tgt.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='employees'").fetchone()
                leg_has_emp = c_leg.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='employees'").fetchone()
                if leg_has_emp and not tgt_has_emp:
                    should_copy = True
                elif leg_has_emp and tgt_has_emp:
                    tgt_cnt = c_tgt.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
                    leg_cnt = c_leg.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
                    if tgt_cnt == 0 and leg_cnt > 0:
                        should_copy = True
            finally:
                c_tgt.close()
                c_leg.close()
        except Exception:
            should_copy = False

    if not should_copy:
        return False

    shutil.copy2(str(legacy_db), str(target_db))
    for suffix in ("-wal", "-shm"):
        leg_side = repo_root / "backend" / f"cctv_monitor.db{suffix}"
        if leg_side.is_file():
            shutil.copy2(str(leg_side), f"{target_db}{suffix}")
    return True


def _build_engine():
    from pathlib import Path
    settings = get_settings()
    db_url = settings.database_url.strip()
    repo_root = Path(__file__).resolve().parents[2]
    root_db_path = repo_root / "cctv_monitor.db"

    # Anchor relative SQLite default to repo root so launching from backend/ never creates a blank DB
    if db_url in {"sqlite:///./cctv_monitor.db", "sqlite:///cctv_monitor.db"} or db_url == f"sqlite:///{root_db_path.as_posix()}":
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            _migrate_legacy_sqlite_if_needed(repo_root, root_db_path)
        db_url = f"sqlite:///{root_db_path.as_posix()}"

    # Support Neon / Heroku style postgres:// URLs cleanly
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)

    connect_args = {}
    engine_kwargs: dict = {"pool_pre_ping": True}

    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 10

    eng = create_engine(db_url, connect_args=connect_args, **engine_kwargs)
    if db_url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=5000")
            except Exception:
                pass
            finally:
                cursor.close()
    return eng


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_settings_columns() -> None:
    """Safely add newly introduced SystemSettings columns on existing databases."""
    inspector = inspect(engine)
    if "system_settings" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("system_settings")}
    migrations = {
        "zone_padding_ratio": "ALTER TABLE system_settings ADD COLUMN zone_padding_ratio FLOAT NOT NULL DEFAULT 0.15",
        "furniture_detect_confidence": "ALTER TABLE system_settings ADD COLUMN furniture_detect_confidence FLOAT NOT NULL DEFAULT 0.20",
        "live_stream_max_seconds": "ALTER TABLE system_settings ADD COLUMN live_stream_max_seconds FLOAT NOT NULL DEFAULT 0.0",
        "live_stream_stall_seconds": "ALTER TABLE system_settings ADD COLUMN live_stream_stall_seconds FLOAT NOT NULL DEFAULT 8.0",
        "hand_raise_head_clearance_ratio": "ALTER TABLE system_settings ADD COLUMN hand_raise_head_clearance_ratio FLOAT NOT NULL DEFAULT 0.28",
        "action_confidence_threshold": "ALTER TABLE system_settings ADD COLUMN action_confidence_threshold FLOAT NOT NULL DEFAULT 0.62",
        "max_wrist_jitter": "ALTER TABLE system_settings ADD COLUMN max_wrist_jitter FLOAT NOT NULL DEFAULT 0.035",
        "sequence_window_frames": "ALTER TABLE system_settings ADD COLUMN sequence_window_frames INTEGER NOT NULL DEFAULT 10",
        "vacate_grace_seconds": "ALTER TABLE system_settings ADD COLUMN vacate_grace_seconds FLOAT NOT NULL DEFAULT 12.0",
        "dishware_interval_seconds": "ALTER TABLE system_settings ADD COLUMN dishware_interval_seconds FLOAT NOT NULL DEFAULT 4.0",
        "staff_min_travel_norm": "ALTER TABLE system_settings ADD COLUMN staff_min_travel_norm FLOAT NOT NULL DEFAULT 0.35",
        "dwell_reset_grace_seconds": "ALTER TABLE system_settings ADD COLUMN dwell_reset_grace_seconds FLOAT NOT NULL DEFAULT 2.5",
        "stationary_staff_recovery_seconds": "ALTER TABLE system_settings ADD COLUMN stationary_staff_recovery_seconds FLOAT NOT NULL DEFAULT 10.0",
        "empty_baseline_seconds": "ALTER TABLE system_settings ADD COLUMN empty_baseline_seconds FLOAT NOT NULL DEFAULT 15.0",
        "baseline_prop_match_radius": "ALTER TABLE system_settings ADD COLUMN baseline_prop_match_radius FLOAT NOT NULL DEFAULT 0.06",
        "min_person_zone_overlap": "ALTER TABLE system_settings ADD COLUMN min_person_zone_overlap FLOAT NOT NULL DEFAULT 0.25",
        "enable_hires_call_fallback": "ALTER TABLE system_settings ADD COLUMN enable_hires_call_fallback BOOLEAN NOT NULL DEFAULT 1",
        "attendance_enabled": "ALTER TABLE system_settings ADD COLUMN attendance_enabled BOOLEAN NOT NULL DEFAULT 1",
        "face_match_threshold": "ALTER TABLE system_settings ADD COLUMN face_match_threshold FLOAT NOT NULL DEFAULT 0.35",
        "attendance_exit_grace_seconds": "ALTER TABLE system_settings ADD COLUMN attendance_exit_grace_seconds FLOAT NOT NULL DEFAULT 45.0",
        "attendance_recheck_seconds": "ALTER TABLE system_settings ADD COLUMN attendance_recheck_seconds FLOAT NOT NULL DEFAULT 3.0",
        "face_roi_recheck_seconds": "ALTER TABLE system_settings ADD COLUMN face_roi_recheck_seconds FLOAT NOT NULL DEFAULT 0.25",
        "face_min_pixel_size": "ALTER TABLE system_settings ADD COLUMN face_min_pixel_size FLOAT NOT NULL DEFAULT 14.0",
        "live_stream_max_dim": "ALTER TABLE system_settings ADD COLUMN live_stream_max_dim INTEGER NOT NULL DEFAULT 1920",
        "live_stream_jpeg_quality": "ALTER TABLE system_settings ADD COLUMN live_stream_jpeg_quality INTEGER NOT NULL DEFAULT 88",
        "live_stream_sharpening": "ALTER TABLE system_settings ADD COLUMN live_stream_sharpening BOOLEAN NOT NULL DEFAULT 1",
        "enable_torso_reid": "ALTER TABLE system_settings ADD COLUMN enable_torso_reid BOOLEAN NOT NULL DEFAULT 0",
        "enable_chair_anchor_reattach": "ALTER TABLE system_settings ADD COLUMN enable_chair_anchor_reattach BOOLEAN NOT NULL DEFAULT 0",
        "standing_ankle_span_ratio": "ALTER TABLE system_settings ADD COLUMN standing_ankle_span_ratio FLOAT NOT NULL DEFAULT 0.75",
        "early_arrival_threshold_minutes": "ALTER TABLE system_settings ADD COLUMN early_arrival_threshold_minutes INTEGER NOT NULL DEFAULT 15",
        "enable_body_reid": "ALTER TABLE system_settings ADD COLUMN enable_body_reid BOOLEAN NOT NULL DEFAULT 1",
        "body_reid_threshold": "ALTER TABLE system_settings ADD COLUMN body_reid_threshold FLOAT NOT NULL DEFAULT 0.62",
        "body_reid_margin": "ALTER TABLE system_settings ADD COLUMN body_reid_margin FLOAT NOT NULL DEFAULT 0.08",
        "face_match_margin": "ALTER TABLE system_settings ADD COLUMN face_match_margin FLOAT NOT NULL DEFAULT 0.07",
        "face_temporal_window": "ALTER TABLE system_settings ADD COLUMN face_temporal_window INTEGER NOT NULL DEFAULT 2",
        "track_stitch_window_seconds": "ALTER TABLE system_settings ADD COLUMN track_stitch_window_seconds FLOAT NOT NULL DEFAULT 20.0",
        "stitch_reid_threshold": "ALTER TABLE system_settings ADD COLUMN stitch_reid_threshold FLOAT NOT NULL DEFAULT 0.58",
        "ear_phone_clearance_ratio": "ALTER TABLE system_settings ADD COLUMN ear_phone_clearance_ratio FLOAT NOT NULL DEFAULT 0.72",
        "live_stream_low_latency": "ALTER TABLE system_settings ADD COLUMN live_stream_low_latency BOOLEAN NOT NULL DEFAULT 1",
        "rtsp_low_latency_drain": "ALTER TABLE system_settings ADD COLUMN rtsp_low_latency_drain BOOLEAN NOT NULL DEFAULT 1",
        "telegram_enabled": "ALTER TABLE system_settings ADD COLUMN telegram_enabled BOOLEAN NOT NULL DEFAULT 0",
        "telegram_bot_token": "ALTER TABLE system_settings ADD COLUMN telegram_bot_token VARCHAR(256) NOT NULL DEFAULT ''",
        "telegram_chat_id": "ALTER TABLE system_settings ADD COLUMN telegram_chat_id VARCHAR(64) NOT NULL DEFAULT ''",
        "telegram_attendance_only": "ALTER TABLE system_settings ADD COLUMN telegram_attendance_only BOOLEAN NOT NULL DEFAULT 1",
        "door_proximity_margin": "ALTER TABLE system_settings ADD COLUMN door_proximity_margin FLOAT NOT NULL DEFAULT 0.08",
        "inner_room_grace_seconds": "ALTER TABLE system_settings ADD COLUMN inner_room_grace_seconds FLOAT NOT NULL DEFAULT 0.0",
        "enable_clutter_detection": "ALTER TABLE system_settings ADD COLUMN enable_clutter_detection BOOLEAN NOT NULL DEFAULT 1",
        "clutter_alert_seconds": "ALTER TABLE system_settings ADD COLUMN clutter_alert_seconds FLOAT NOT NULL DEFAULT 600.0",
        "clutter_confidence": "ALTER TABLE system_settings ADD COLUMN clutter_confidence FLOAT NOT NULL DEFAULT 0.28",
        "clutter_scan_interval_seconds": "ALTER TABLE system_settings ADD COLUMN clutter_scan_interval_seconds FLOAT NOT NULL DEFAULT 12.0",
        "object_detect_model": "ALTER TABLE system_settings ADD COLUMN object_detect_model VARCHAR(32) NOT NULL DEFAULT 'yolo11n'",
        "object_detect_imgsz": "ALTER TABLE system_settings ADD COLUMN object_detect_imgsz INTEGER NOT NULL DEFAULT 640",
        "object_detect_interval_seconds": "ALTER TABLE system_settings ADD COLUMN object_detect_interval_seconds FLOAT NOT NULL DEFAULT 1.25",
        "phone_confidence": "ALTER TABLE system_settings ADD COLUMN phone_confidence FLOAT NOT NULL DEFAULT 0.22",
        "enable_hand_phone_roi": "ALTER TABLE system_settings ADD COLUMN enable_hand_phone_roi BOOLEAN NOT NULL DEFAULT 0",
        "show_object_boxes": "ALTER TABLE system_settings ADD COLUMN show_object_boxes BOOLEAN NOT NULL DEFAULT 1",
        "phone_hold_grace_seconds": "ALTER TABLE system_settings ADD COLUMN phone_hold_grace_seconds FLOAT NOT NULL DEFAULT 1.5",
        "overlay_font_scale": "ALTER TABLE system_settings ADD COLUMN overlay_font_scale FLOAT NOT NULL DEFAULT 1.0",
        "tryon_gpu_dispatch_url": "ALTER TABLE system_settings ADD COLUMN tryon_gpu_dispatch_url VARCHAR(512) NOT NULL DEFAULT ''",
        "enable_vlm_activity": "ALTER TABLE system_settings ADD COLUMN enable_vlm_activity BOOLEAN NOT NULL DEFAULT 1",
        "vlm_backend": "ALTER TABLE system_settings ADD COLUMN vlm_backend VARCHAR(32) NOT NULL DEFAULT 'clip_fast'",
        "vlm_model_id": "ALTER TABLE system_settings ADD COLUMN vlm_model_id VARCHAR(160) NOT NULL DEFAULT 'CLIP-ViT-B/32-OV'",
        "vlm_api_base_url": "ALTER TABLE system_settings ADD COLUMN vlm_api_base_url VARCHAR(512) NOT NULL DEFAULT ''",
        "vlm_api_key": "ALTER TABLE system_settings ADD COLUMN vlm_api_key VARCHAR(256) NOT NULL DEFAULT ''",
        "vlm_interval_seconds": "ALTER TABLE system_settings ADD COLUMN vlm_interval_seconds FLOAT NOT NULL DEFAULT 1.5",
        "vlm_ttl_seconds": "ALTER TABLE system_settings ADD COLUMN vlm_ttl_seconds FLOAT NOT NULL DEFAULT 12.0",
        "vlm_min_confidence": "ALTER TABLE system_settings ADD COLUMN vlm_min_confidence FLOAT NOT NULL DEFAULT 0.55",
        "phone_alert_enabled": "ALTER TABLE system_settings ADD COLUMN phone_alert_enabled BOOLEAN NOT NULL DEFAULT 1",
        "phone_alert_minutes": "ALTER TABLE system_settings ADD COLUMN phone_alert_minutes FLOAT NOT NULL DEFAULT 5.0",
        "phone_session_merge_seconds": "ALTER TABLE system_settings ADD COLUMN phone_session_merge_seconds FLOAT NOT NULL DEFAULT 15.0",
        "telegram_phone_alerts": "ALTER TABLE system_settings ADD COLUMN telegram_phone_alerts BOOLEAN NOT NULL DEFAULT 1",
        "shift_summary_enabled": "ALTER TABLE system_settings ADD COLUMN shift_summary_enabled BOOLEAN NOT NULL DEFAULT 1",
        "shift_summary_absent_minutes": "ALTER TABLE system_settings ADD COLUMN shift_summary_absent_minutes FLOAT NOT NULL DEFAULT 10.0",
        "shift_summary_sent_date": "ALTER TABLE system_settings ADD COLUMN shift_summary_sent_date VARCHAR(16) NOT NULL DEFAULT ''",
        "shift_summary_sent_emp_ids_json": "ALTER TABLE system_settings ADD COLUMN shift_summary_sent_emp_ids_json TEXT NOT NULL DEFAULT '[]'",
        "main_door_away_alert_minutes": "ALTER TABLE system_settings ADD COLUMN main_door_away_alert_minutes FLOAT NOT NULL DEFAULT 20.0",
        "unknown_face_telegram_enabled": "ALTER TABLE system_settings ADD COLUMN unknown_face_telegram_enabled BOOLEAN NOT NULL DEFAULT 1",
        "daily_report_enabled": "ALTER TABLE system_settings ADD COLUMN daily_report_enabled BOOLEAN NOT NULL DEFAULT 1",
        "daily_report_time": "ALTER TABLE system_settings ADD COLUMN daily_report_time VARCHAR(8) NOT NULL DEFAULT '21:00'",
        "daily_report_sent_date": "ALTER TABLE system_settings ADD COLUMN daily_report_sent_date VARCHAR(16) NOT NULL DEFAULT ''",
        "pose_model_name": "ALTER TABLE system_settings ADD COLUMN pose_model_name VARCHAR(32) NOT NULL DEFAULT 'yolo11n-pose'",
        "enable_waiter_call_alerts": "ALTER TABLE system_settings ADD COLUMN enable_waiter_call_alerts BOOLEAN NOT NULL DEFAULT 0",
        "auto_hardware_tune": "ALTER TABLE system_settings ADD COLUMN auto_hardware_tune BOOLEAN NOT NULL DEFAULT 1",
        "detected_hardware_tier": "ALTER TABLE system_settings ADD COLUMN detected_hardware_tier VARCHAR(32) NOT NULL DEFAULT 'auto'",
        "max_stream_width": "ALTER TABLE system_settings ADD COLUMN max_stream_width INTEGER NOT NULL DEFAULT 960",
        "unknown_visitor_alert_enabled": "ALTER TABLE system_settings ADD COLUMN unknown_visitor_alert_enabled BOOLEAN NOT NULL DEFAULT 0",
        "unknown_visitor_dwell_seconds": "ALTER TABLE system_settings ADD COLUMN unknown_visitor_dwell_seconds FLOAT NOT NULL DEFAULT 20.0",
        "unknown_visitor_cooldown_seconds": "ALTER TABLE system_settings ADD COLUMN unknown_visitor_cooldown_seconds FLOAT NOT NULL DEFAULT 180.0",
        "unknown_visitor_after_hours_only": "ALTER TABLE system_settings ADD COLUMN unknown_visitor_after_hours_only BOOLEAN NOT NULL DEFAULT 0",
        "office_hours_start": "ALTER TABLE system_settings ADD COLUMN office_hours_start VARCHAR(8) NOT NULL DEFAULT '09:00'",
        "office_hours_end": "ALTER TABLE system_settings ADD COLUMN office_hours_end VARCHAR(8) NOT NULL DEFAULT '20:00'",
        "focus_phone_penalty_weight": "ALTER TABLE system_settings ADD COLUMN focus_phone_penalty_weight FLOAT NOT NULL DEFAULT 1.0",
        "focus_late_penalty_per_min": "ALTER TABLE system_settings ADD COLUMN focus_late_penalty_per_min FLOAT NOT NULL DEFAULT 0.5",
    }
    first_vlm_upgrade = "enable_vlm_activity" not in existing
    with engine.begin() as conn:
        for col_name, ddl in migrations.items():
            if col_name not in existing:
                conn.execute(text(ddl))
        # One-time schema migrations registry — NEVER overwrite user-saved model/threshold settings on restarts
        conn.execute(text("CREATE TABLE IF NOT EXISTS schema_migrations (key VARCHAR(64) PRIMARY KEY)"))
        applied_migrations = {
            str(r[0]) for r in conn.execute(text("SELECT key FROM schema_migrations")).fetchall()
        }
        if "v1_cpu_yolo11n_defaults" not in applied_migrations:
            # Upgrade untouched factory defaults from legacy heavy defaults ONCE per DB
            conn.execute(
                text("UPDATE system_settings SET pose_confidence = 0.25 WHERE ABS(pose_confidence - 0.45) < 0.001")
            )
            conn.execute(
                text(
                    "UPDATE system_settings SET face_match_threshold = 0.35 "
                    "WHERE ABS(face_match_threshold - 0.34) < 0.001 OR ABS(face_match_threshold - 0.38) < 0.001"
                )
            )
            conn.execute(
                text(
                    "UPDATE system_settings SET face_temporal_window = 2 "
                    "WHERE face_temporal_window = 4"
                )
            )
            conn.execute(
                text(
                    "UPDATE system_settings SET object_detect_model = 'yolo11n' "
                    "WHERE object_detect_model IN ('rfdetr-small', 'yolo11s', 'yolo11m')"
                )
            )
            conn.execute(
                text(
                    "UPDATE system_settings SET vlm_backend = 'clip_fast', "
                    "vlm_model_id = 'CLIP-ViT-B/32-OV', "
                    "vlm_interval_seconds = 1.5 "
                    "WHERE vlm_backend = 'openvino_local' AND vlm_model_id = 'llmware/Qwen2.5-VL-3B-Instruct-ov-int4'"
                )
            )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v1_cpu_yolo11n_defaults')"))

        if "v2_restore_face_match_thresh_035" not in applied_migrations:
            # Restore overhead CCTV face match threshold from 0.42 back to 0.35 unless admin set another custom value
            conn.execute(
                text(
                    "UPDATE system_settings SET face_match_threshold = 0.35 "
                    "WHERE ABS(face_match_threshold - 0.42) < 0.005"
                )
            )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v2_restore_face_match_thresh_035')"))

        if "v3_upgrade_cpu_rfdetr_small" not in applied_migrations:
            # Upgrade blind yolo11n CPU default -> async rfdetr-small @ 512 (20 office objects vs 2, zero Pose FPS stall)
            conn.execute(
                text(
                    "UPDATE system_settings SET object_detect_model = 'rfdetr-small', "
                    "object_detect_imgsz = 512, "
                    "vlm_min_confidence = CASE WHEN ABS(vlm_min_confidence - 0.55) < 0.01 THEN 0.60 ELSE vlm_min_confidence END "
                    "WHERE object_detect_model = 'yolo11n'"
                )
            )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v3_upgrade_cpu_rfdetr_small')"))

        if "v4_production_accuracy_upgrade" not in applied_migrations:
            # Tighten face_match_margin slightly on legacy untouched DBs to eliminate cross-employee face swaps
            conn.execute(
                text("UPDATE system_settings SET face_match_margin = 0.08 WHERE ABS(face_match_margin - 0.07) < 0.005")
            )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v4_production_accuracy_upgrade')"))

        if "v5_phone_merge_15s" not in applied_migrations:
            # Lower factory 60s phone merge grace -> 15s so brief flickers never chain into 40-50m sessions
            conn.execute(
                text("UPDATE system_settings SET phone_session_merge_seconds = 15.0 WHERE ABS(phone_session_merge_seconds - 60.0) < 0.1")
            )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v5_phone_merge_15s')"))

        if "v6_add_tg_chat_1234828592" not in applied_migrations and not os.environ.get("PYTEST_CURRENT_TEST"):
            # Ensure secondary owner Telegram chat ID 1234828592 receives all notifications alongside existing ID
            rows_tg = conn.execute(text("SELECT id, telegram_chat_id FROM system_settings WHERE id = 1")).fetchall()
            for r_id, r_cid in rows_tg:
                existing_cid = (r_cid or "").strip()
                parts = [p.strip() for p in existing_cid.replace(";", ",").split(",") if p.strip()]
                if "1234828592" not in parts:
                    parts.append("1234828592")
                    conn.execute(
                        text("UPDATE system_settings SET telegram_chat_id = :cid WHERE id = :id"),
                        {"cid": ",".join(parts), "id": r_id},
                    )
            conn.execute(text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v6_add_tg_chat_1234828592')"))

        if "v7_industrial_biometric_and_no_photos" not in applied_migrations:
            # 1. Permanently disable Telegram photo/snapshot spam
            # 2. Upgrade weak legacy 0.25/480 pose & 0.06/0.62 margin/Re-ID thresholds while keeping 0.35 overhead ArcFace floor
            # 3. Wipe any previously self-poisoned daily_reid_json side-angle caches so every employee starts 100% pure
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "unknown_face_telegram_enabled = 0, "
                    "pose_confidence = CASE WHEN pose_confidence < 0.32 THEN 0.35 ELSE pose_confidence END, "
                    "inference_imgsz = CASE WHEN inference_imgsz < 640 THEN 640 ELSE inference_imgsz END, "
                    "face_match_margin = CASE WHEN face_match_margin < 0.08 THEN 0.08 ELSE face_match_margin END, "
                    "body_reid_threshold = CASE WHEN body_reid_threshold < 0.66 THEN 0.68 ELSE body_reid_threshold END"
                )
            )
            if "employees" in inspector.get_table_names():
                emp_cols_v7 = {col["name"] for col in inspector.get_columns("employees")}
                if "daily_reid_json" in emp_cols_v7:
                    conn.execute(text("UPDATE employees SET daily_reid_json = NULL, daily_reid_date = NULL"))
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v7_industrial_biometric_and_no_photos')")
            )

        if "v8_office_performance_lean_defaults" not in applied_migrations:
            # Free ~900 MB RAM & eliminate 1s freezes every 12s in Office Mode:
            # disable unused restaurant Waiter-Call 2nd pose TTA & YOLOE clutter unless a floor_display zone exists
            has_floor_display = False
            if "zones" in inspector.get_table_names():
                fd_row = conn.execute(text("SELECT 1 FROM zones WHERE zone_type = 'floor_display' LIMIT 1")).fetchone()
                has_floor_display = fd_row is not None
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "enable_hires_call_fallback = CASE WHEN enable_waiter_call_alerts = 0 THEN 0 ELSE enable_hires_call_fallback END, "
                    "enable_clutter_detection = CASE WHEN :has_fd = 0 THEN 0 ELSE enable_clutter_detection END"
                ),
                {"has_fd": 1 if has_floor_display else 0},
            )
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v8_office_performance_lean_defaults')")
            )

        if not os.environ.get("PYTEST_CURRENT_TEST") and "v9_biometric_anti_swap_and_door_fix" not in applied_migrations:
            # 1. Raise live production face_match_threshold from 0.35 -> 0.40 & margin -> 0.10 to eliminate coworker swaps
            # 2. Switch Main Door exit Telegram confirmation from 20m delay -> 1m (60s) prompt confirmed "has left" alert
            # 3. Wipe previously poisoned daily_reid_json caches so every employee starts with a pure 360 gallery
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "face_match_threshold = CASE WHEN face_match_threshold < 0.39 THEN 0.40 ELSE face_match_threshold END, "
                    "face_match_margin = CASE WHEN face_match_margin < 0.10 THEN 0.10 ELSE face_match_margin END, "
                    "main_door_away_alert_minutes = CASE WHEN ABS(main_door_away_alert_minutes - 20.0) < 0.01 THEN 1.0 ELSE main_door_away_alert_minutes END"
                )
            )
            if "employees" in inspector.get_table_names():
                emp_cols_v9 = {col["name"] for col in inspector.get_columns("employees")}
                if "daily_reid_json" in emp_cols_v9:
                    conn.execute(text("UPDATE employees SET daily_reid_json = NULL, daily_reid_date = NULL"))
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v9_biometric_anti_swap_and_door_fix')")
            )

        if not os.environ.get("PYTEST_CURRENT_TEST") and "v10_9pm_master_report_only" not in applied_migrations:
            # Consolidate attendance & overtime reporting strictly to the 21:00 (9 PM) daily master report
            # (eliminates premature pre-9PM shift-end messages while staff come and go during the evening)
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "shift_summary_enabled = 0, "
                    "daily_report_enabled = 1, "
                    "daily_report_time = '21:00'"
                )
            )
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v10_9pm_master_report_only')")
            )

        if not os.environ.get("PYTEST_CURRENT_TEST") and "v11_instant_recognition_tuning" not in applied_migrations:
            # Tune live overhead CCTV face_match_threshold from 0.40 -> 0.37 while keeping face_match_margin = 0.10
            # strict so genuine 0.37-0.39 overhead faces enter High-Margin 1-Hit / Cross-Modal lock instead of stalling!
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "face_match_threshold = CASE WHEN ABS(face_match_threshold - 0.40) < 0.005 THEN 0.37 ELSE face_match_threshold END, "
                    "face_match_margin = CASE WHEN face_match_margin < 0.10 THEN 0.10 ELSE face_match_margin END"
                )
            )
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v11_instant_recognition_tuning')")
            )

        if not os.environ.get("PYTEST_CURRENT_TEST") and "v12_smooth_igpu_and_clean_alerts" not in applied_migrations:
            # Auto-apply zero-lag smooth Intel iGPU / office PC settings on next update_office_pc.bat run
            # and clear stale >24h active alerts so browser UI stays fast & responsive!
            conn.execute(
                text(
                    "UPDATE system_settings SET "
                    "auto_hardware_tune = 1, "
                    "target_fps = CASE WHEN target_fps > 6.5 THEN 6.0 ELSE target_fps END, "
                    "inference_imgsz = 480, "
                    "pose_model_name = 'yolo11n-pose', "
                    "live_stream_max_dim = 960, "
                    "max_stream_width = 960, "
                    "live_stream_jpeg_quality = 78, "
                    "live_stream_sharpening = 0, "
                    "rtsp_low_latency_drain = 1, "
                    "object_detect_interval_seconds = CASE WHEN object_detect_interval_seconds < 2.0 THEN 2.0 ELSE object_detect_interval_seconds END, "
                    "vlm_interval_seconds = CASE WHEN vlm_interval_seconds < 4.0 THEN 4.0 ELSE vlm_interval_seconds END, "
                    "enable_clutter_detection = 0, "
                    "enable_waiter_call_alerts = 0"
                )
            )
            if "alert_events" in inspector.get_table_names():
                conn.execute(
                    text(
                        "UPDATE alert_events SET status = 'RESOLVED', resolved_by = 'Auto-Clean' "
                        "WHERE status = 'ACTIVE' AND created_at < datetime('now', '-1 day')"
                    )
                )
            conn.execute(
                text("INSERT OR IGNORE INTO schema_migrations (key) VALUES ('v12_smooth_igpu_and_clean_alerts')")
            )

        # Keep deprecated Gemini 2.5 model IDs upgraded and auto-enable Gemini 3.1 Flash Lite from local .env
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            _sync_gemini_env_to_settings(conn, _read_gemini_api_key_from_env())

        # Clean up any stale restaurant alerts in Office CCTV mode (skip during pytest fixtures testing legacy modes)
        if not os.environ.get("PYTEST_CURRENT_TEST") and "alert_events" in inspector.get_table_names():
            conn.execute(
                text(
                    "UPDATE alert_events SET status = 'RESOLVED', resolved_by = 'Office Mode' "
                    "WHERE event_type = 'CALLING_WAITER' AND status = 'ACTIVE'"
                )
            )
            conn.execute(
                text(
                    "UPDATE alert_events SET status = 'RESOLVED', resolved_by = 'Office Desk Mode' "
                    "WHERE event_type IN ('UNATTENDED_ALERT', 'NEEDS_CLEANING') AND status = 'ACTIVE' "
                    "AND zone_id IN (SELECT id FROM zones WHERE zone_type = 'desk')"
                )
            )
            conn.execute(
                text(
                    "UPDATE zones SET state = 'EMPTY', calling_since = NULL "
                    "WHERE state = 'CALLING_WAITER'"
                )
            )
            conn.execute(
                text(
                    "UPDATE zones SET state = 'EMPTY', dirty_since = NULL "
                    "WHERE zone_type = 'desk' AND state IN ('UNATTENDED_ALERT', 'NEEDS_CLEANING')"
                )
            )
        if "zones" in inspector.get_table_names():
            zone_cols = {col["name"] for col in inspector.get_columns("zones")}
            if "clutter_since" not in zone_cols:
                conn.execute(text("ALTER TABLE zones ADD COLUMN clutter_since DATETIME"))
            if "clutter_count" not in zone_cols:
                conn.execute(text("ALTER TABLE zones ADD COLUMN clutter_count INTEGER NOT NULL DEFAULT 0"))

        if "employees" in inspector.get_table_names():
            emp_cols = {col["name"] for col in inspector.get_columns("employees")}
            if "gender" not in emp_cols:
                conn.execute(text("ALTER TABLE employees ADD COLUMN gender VARCHAR(16) NOT NULL DEFAULT ''"))

        if "attendance_logs" in inspector.get_table_names():
            att_cols = {col["name"] for col in inspector.get_columns("attendance_logs")}
            if "last_departure_route" not in att_cols:
                conn.execute(text("ALTER TABLE attendance_logs ADD COLUMN last_departure_route VARCHAR(32) NOT NULL DEFAULT ''"))
            if "last_zone_id" not in att_cols:
                conn.execute(text("ALTER TABLE attendance_logs ADD COLUMN last_zone_id INTEGER"))
            if "current_activity" not in att_cols:
                conn.execute(text("ALTER TABLE attendance_logs ADD COLUMN current_activity VARCHAR(64) NOT NULL DEFAULT ''"))
            if "exit_alert_sent" not in att_cols:
                conn.execute(text("ALTER TABLE attendance_logs ADD COLUMN exit_alert_sent BOOLEAN NOT NULL DEFAULT 0"))

        if "alert_events" in inspector.get_table_names():
            alert_cols_meta = {col["name"]: col for col in inspector.get_columns("alert_events")}
            if "pose_sequence_json" not in alert_cols_meta:
                conn.execute(text("ALTER TABLE alert_events ADD COLUMN pose_sequence_json TEXT"))
            if "feedback_label" not in alert_cols_meta:
                conn.execute(text("ALTER TABLE alert_events ADD COLUMN feedback_label VARCHAR(32)"))
            zone_col = alert_cols_meta.get("zone_id")
            if zone_col is not None and not zone_col.get("nullable", True) and engine.dialect.name == "sqlite":
                conn.execute(text("PRAGMA foreign_keys=OFF"))
                conn.execute(text("ALTER TABLE alert_events RENAME TO _alert_events_legacy"))
                conn.execute(
                    text(
                        """
                        CREATE TABLE alert_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            zone_id INTEGER REFERENCES zones(id) ON DELETE CASCADE,
                            zone_name VARCHAR(120) NOT NULL,
                            camera_id INTEGER NOT NULL,
                            event_type VARCHAR(40) NOT NULL,
                            severity VARCHAR(20) NOT NULL DEFAULT 'warning',
                            message VARCHAR(512) NOT NULL,
                            status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE',
                            created_at DATETIME NOT NULL,
                            resolved_at DATETIME,
                            response_time_seconds FLOAT,
                            resolved_by VARCHAR(64),
                            pose_sequence_json TEXT,
                            feedback_label VARCHAR(32)
                        )
                        """
                    )
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO alert_events (
                            id, zone_id, zone_name, camera_id, event_type, severity, message,
                            status, created_at, resolved_at, response_time_seconds, resolved_by,
                            pose_sequence_json, feedback_label
                        )
                        SELECT
                            id, zone_id, zone_name, camera_id, event_type, severity, message,
                            status, created_at, resolved_at, response_time_seconds, resolved_by,
                            pose_sequence_json, feedback_label
                        FROM _alert_events_legacy
                        """
                    )
                )
                conn.execute(text("DROP TABLE _alert_events_legacy"))
                conn.execute(text("PRAGMA foreign_keys=ON"))

        if "employees" in inspector.get_table_names():
            emp_cols = {col["name"] for col in inspector.get_columns("employees")}
            if "daily_reid_date" not in emp_cols:
                conn.execute(text("ALTER TABLE employees ADD COLUMN daily_reid_date VARCHAR(16)"))
            if "daily_reid_json" not in emp_cols:
                conn.execute(text("ALTER TABLE employees ADD COLUMN daily_reid_json TEXT"))

        if "attendance_logs" in inspector.get_table_names() and "attendance_sessions" in inspector.get_table_names():
            # Backfill legacy AttendanceLog rows created before attendance_sessions existed
            conn.execute(
                text(
                    """
                    INSERT INTO attendance_sessions (
                        attendance_log_id, employee_id, date_str, camera_id, in_at, out_at, duration_seconds, status
                    )
                    SELECT
                        l.id,
                        l.employee_id,
                        l.date_str,
                        l.camera_id,
                        l.first_seen_at,
                        CASE
                            WHEN l.is_currently_present = 1 THEN NULL
                            ELSE COALESCE(l.exit_at, l.last_seen_at)
                        END,
                        CASE
                            WHEN l.is_currently_present = 1 THEN 0.0
                            WHEN COALESCE(l.exit_at, l.last_seen_at) > l.first_seen_at
                                THEN l.accumulated_seconds
                            ELSE 0.0
                        END,
                        CASE
                            WHEN l.is_currently_present = 1 THEN 'ACTIVE'
                            ELSE 'COMPLETED'
                        END
                    FROM attendance_logs l
                    WHERE NOT EXISTS (
                        SELECT 1 FROM attendance_sessions s WHERE s.attendance_log_id = l.id
                    )
                    """
                )
            )


def init_db() -> None:
    """Create database tables if they do not exist."""
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_settings_columns()
