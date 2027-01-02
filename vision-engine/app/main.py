"""Main orchestration loop for the Hardware-Adaptive Vision Engine."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import Future, ThreadPoolExecutor
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import signal
import struct
import sys
import threading
import time
from typing import Any, Optional

# Apply low-latency FFmpeg RTSP options prior to importing cv2
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000|fflags;nobuffer+discardcorrupt|flags;low_delay|max_delay;0|reorder_queue_size;0|probesize;65536|analyzeduration;100000|flush_packets;1",
)

import cv2
import numpy as np
import requests
import websockets

from app.camera_stream import CameraStream
from app.config import get_vision_settings
from app.face_attendance import FaceAttendanceMatcher
from app.furniture_vision import (
    detect_unworn_clothes_clutter,
    extract_snap_candidates_from_frame,
    run_yoloe_furniture_boxes,
)
from app.hardware_detector import AdaptiveModelManager
from app.track_identity_store import TrackIdentityStore
from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds, ZoneConfig
from app.vlm_activity import (
    DEFAULT_CLIP_FAST_MODEL,
    DEFAULT_LOCAL_VLM_MODEL,
    OPEN_VOCAB_VLM_BACKENDS,
    VLMActivityEngine,
    VLMConfig,
    extract_dual_panel_activity_crop,
    extract_person_context_crop,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
try:
    _log_dir = Path(__file__).resolve().parents[2] / "logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    # Use a distinct filename so Windows shell redirection (`>> logs\vision.log`) never locks rotation
    _rot = RotatingFileHandler(
        str(_log_dir / "vision_events.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    _rot.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    logging.getLogger().addHandler(_rot)
except Exception:
    pass
logger = logging.getLogger("vision.engine")


def _resize_for_inference(frame: np.ndarray, target_imgsz: int) -> np.ndarray:
    """Resize frame while preserving aspect ratio so max dimension equals target_imgsz."""
    h, w = frame.shape[:2]
    max_dim = max(h, w)
    if max_dim <= target_imgsz:
        return frame
    scale = target_imgsz / float(max_dim)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _sharpen_preview_frame(frame: np.ndarray) -> np.ndarray:
    """Apply lightweight edge-preserving unsharp mask strictly to browser preview frames."""
    if frame is None or frame.size == 0:
        return frame
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(frame, 1.18, blurred, -0.18, 0)


def _enhance_low_light_clahe(
    frame: np.ndarray,
    only_if_dark: bool = False,
    clip_limit: float = 2.0,
    gamma: float = 1.10,
) -> np.ndarray:
    """Apply gentle LAB L-channel CLAHE + gamma boost on dark/backlit frames and ROIs."""
    if frame is None or frame.size == 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    # Use 15th percentile so bright windows never skip contrast enhancement on backlit faces/desks
    if only_if_dark and float(np.percentile(l_chan, 15)) >= 85.0:
        return frame
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    cl = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((cl, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    if gamma and abs(gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** inv_gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        enhanced = cv2.LUT(enhanced, lut)
    return enhanced


class VisionEngineService:
    """Coordinates dynamic config sync, threaded camera streams, inference, and WS streaming."""

    def __init__(self) -> None:
        self.cfg = get_vision_settings()
        self.headers = {"X-License-Key": self.cfg.license_key}
        model_dir = self.cfg.resolved_model_cache_dir()
        self.model_manager = AdaptiveModelManager(
            force_device=self.cfg.force_device,
            model_cache_dir=model_dir,
        )
        self.thresholds = DynamicThresholds()
        self.streams: dict[int, CameraStream] = {}
        self.analyzers: dict[int, CameraZoneAnalyzer] = {}
        self.face_matchers: dict[int, FaceAttendanceMatcher] = {}
        self.identity_store = TrackIdentityStore(occlusion_hold_seconds=60.0)
        self._face_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-rec")
        self._face_futures: dict[int, Future] = {}
        # Per-track synchronized best-shot head crop buffer: (cam_id, tid) -> (crop_bgr, sharpness, ts)
        self._best_head_crops: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}
        self._object_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="obj-det")
        self._object_futures: dict[int, Future] = {}
        self.vlm_engine = VLMActivityEngine(
            model_cache_dir=model_dir,
            threads=self.model_manager.profile.threads_capped_to,
        )
        self._vlm_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-act")
        self._vlm_futures: dict[int, Future] = {}
        self._last_vlm_activities: dict[int, dict[int, dict[str, Any]]] = {}
        self._vlm_last_checked: dict[int, dict[int, float]] = {}
        self._vlm_last_state_sig: dict[tuple[int, int], tuple[str, bool, bool]] = {}
        self._clutter_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clutter-det")
        self._clutter_futures: dict[int, Future] = {}
        self._last_clutter_boxes_async: dict[int, Optional[list[dict[str, Any]]]] = {}
        self._prev_roi_motion_gray: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        self._last_logged_activity: dict[tuple[int, int], str] = {}
        self._ema_obj_ms: float = 0.0
        self._ema_vlm_s: float = 0.0
        self._enrolled_employees_cache: list[dict[str, Any]] = []
        self.zone_states: dict[int, str] = {}
        self._live_stream_prefs: dict[int, dict[str, Any]] = {}
        self._live_force_push: set[int] = set()
        self._latest_live_lock = threading.Lock()
        self._latest_live_frames: dict[tuple[int, bool], bytes | str] = {}
        self._config_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._obj_infer_lock = threading.Lock()
        self._clutter_infer_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ws_send_queue: Optional[asyncio.Queue[str]] = None
        self._live_notify: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._auto_preset_pushed_sig: Optional[tuple[str, int]] = None
        self._last_auto_preset_push: float = 0.0

    def fetch_and_apply_config(self) -> bool:
        """Pull cameras, zones, and rule thresholds dynamically from backend."""
        url = f"{self.cfg.backend_url.rstrip('/')}/api/vision/config"
        try:
            resp = requests.get(url, headers=self.headers, timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Failed to fetch config from %s: %s", url, exc)
            return False

        s = data.get("settings", {})
        new_thresholds = DynamicThresholds(
            target_fps=float(s.get("target_fps", 4.0)),
            inference_imgsz=int(s.get("inference_imgsz", 480)),
            occupancy_dwell_seconds=float(s.get("occupancy_dwell_seconds", 5.0)),
            hand_raise_hold_seconds=float(s.get("hand_raise_hold_seconds", 1.8)),
            unattended_alert_seconds=float(s.get("unattended_alert_seconds", 120.0)),
            dirty_table_alert_seconds=float(s.get("dirty_table_alert_seconds", 180.0)),
            staff_zone_visit_threshold=int(s.get("staff_zone_visit_threshold", 3)),
            staff_window_seconds=float(s.get("staff_window_seconds", 600.0)),
            sitting_hip_knee_ratio=float(s.get("sitting_hip_knee_ratio", 0.55)),
            pose_confidence=float(s.get("pose_confidence", 0.25)),
            object_confidence=float(s.get("object_confidence", 0.35)),
            staff_proximity_radius=float(s.get("staff_proximity_radius", 0.15)),
            zone_padding_ratio=float(s.get("zone_padding_ratio", 0.10)),
            furniture_detect_confidence=float(s.get("furniture_detect_confidence", 0.20)),
            hand_raise_head_clearance_ratio=float(
                s.get("hand_raise_head_clearance_ratio", 0.28)
            ),
            action_confidence_threshold=float(s.get("action_confidence_threshold", 0.62)),
            max_wrist_jitter=float(s.get("max_wrist_jitter", 0.035)),
            sequence_window_frames=int(s.get("sequence_window_frames", 10)),
            vacate_grace_seconds=float(s.get("vacate_grace_seconds", 12.0)),
            dishware_interval_seconds=float(s.get("dishware_interval_seconds", 4.0)),
            staff_min_travel_norm=float(s.get("staff_min_travel_norm", 0.35)),
            dwell_reset_grace_seconds=float(s.get("dwell_reset_grace_seconds", 2.5)),
            stationary_staff_recovery_seconds=float(
                s.get("stationary_staff_recovery_seconds", 10.0)
            ),
            empty_baseline_seconds=float(s.get("empty_baseline_seconds", 15.0)),
            baseline_prop_match_radius=float(s.get("baseline_prop_match_radius", 0.06)),
            min_person_zone_overlap=float(s.get("min_person_zone_overlap", 0.25)),
            enable_hires_call_fallback=bool(s.get("enable_hires_call_fallback", False)),
            attendance_enabled=bool(s.get("attendance_enabled", True)),
            face_match_threshold=float(s.get("face_match_threshold", 0.37)),
            attendance_exit_grace_seconds=float(s.get("attendance_exit_grace_seconds", 45.0)),
            attendance_recheck_seconds=float(s.get("attendance_recheck_seconds", 3.0)),
            face_roi_recheck_seconds=float(s.get("face_roi_recheck_seconds", 0.25)),
            face_min_pixel_size=float(s.get("face_min_pixel_size", 14.0)),
            live_stream_max_seconds=float(s.get("live_stream_max_seconds", 0.0) if s.get("live_stream_max_seconds") is not None else 0.0),
            live_stream_stall_seconds=float(s.get("live_stream_stall_seconds", 8.0)),
            live_stream_max_dim=int(s.get("live_stream_max_dim", 960)),
            live_stream_jpeg_quality=int(s.get("live_stream_jpeg_quality", 78)),
            live_stream_sharpening=bool(s.get("live_stream_sharpening", False)),
            enable_torso_reid=bool(s.get("enable_torso_reid", False)),
            enable_chair_anchor_reattach=bool(s.get("enable_chair_anchor_reattach", False)),
            standing_ankle_span_ratio=float(s.get("standing_ankle_span_ratio", 0.75)),
            enable_body_reid=bool(s.get("enable_body_reid", True)),
            body_reid_threshold=float(s.get("body_reid_threshold", 0.68)),
            body_reid_margin=float(s.get("body_reid_margin", 0.08)),
            face_match_margin=float(s.get("face_match_margin", 0.10)),
            face_temporal_window=int(s.get("face_temporal_window", 2)),
            track_stitch_window_seconds=float(s.get("track_stitch_window_seconds", 20.0)),
            stitch_reid_threshold=float(s.get("stitch_reid_threshold", 0.58)),
            ear_phone_clearance_ratio=float(s.get("ear_phone_clearance_ratio", 0.72)),
            live_stream_low_latency=bool(s.get("live_stream_low_latency", True)),
            rtsp_low_latency_drain=bool(s.get("rtsp_low_latency_drain", True)),
            door_proximity_margin=float(s.get("door_proximity_margin", 0.08)),
            inner_room_grace_seconds=float(s.get("inner_room_grace_seconds", 0.0)),
            enable_clutter_detection=bool(s.get("enable_clutter_detection", False)),
            clutter_alert_seconds=float(s.get("clutter_alert_seconds", 600.0)),
            clutter_confidence=float(s.get("clutter_confidence", 0.28)),
            clutter_scan_interval_seconds=float(s.get("clutter_scan_interval_seconds", 12.0)),
            object_detect_model=str(s.get("object_detect_model", "rfdetr-small") or "rfdetr-small"),
            object_detect_imgsz=int(s.get("object_detect_imgsz", 512)),
            object_detect_interval_seconds=float(s.get("object_detect_interval_seconds", 2.0)),
            phone_confidence=float(s.get("phone_confidence", 0.22)),
            enable_hand_phone_roi=bool(s.get("enable_hand_phone_roi", False)),
            show_object_boxes=bool(s.get("show_object_boxes", True)),
            phone_hold_grace_seconds=float(s.get("phone_hold_grace_seconds", 1.5)),
            overlay_font_scale=float(s.get("overlay_font_scale", 1.0)),
            enable_vlm_activity=bool(s.get("enable_vlm_activity", True)),
            vlm_backend=str(s.get("vlm_backend", "clip_fast") or "clip_fast"),
            vlm_model_id=str(s.get("vlm_model_id", DEFAULT_CLIP_FAST_MODEL) or DEFAULT_CLIP_FAST_MODEL),
            vlm_api_base_url=str(s.get("vlm_api_base_url", "") or ""),
            vlm_api_key=str(s.get("vlm_api_key", "") or ""),
            vlm_interval_seconds=float(s.get("vlm_interval_seconds", 3.5)),
            vlm_ttl_seconds=float(s.get("vlm_ttl_seconds", 12.0)),
            vlm_min_confidence=float(s.get("vlm_min_confidence", 0.60)),
            pose_model_name=str(s.get("pose_model_name", "yolo11n-pose") or "yolo11n-pose"),
            enable_waiter_call_alerts=bool(s.get("enable_waiter_call_alerts", False)),
            auto_hardware_tune=bool(s.get("auto_hardware_tune", True)),
            max_stream_width=int(s.get("max_stream_width", 960)),
        )

        cameras = data.get("cameras", [])
        enabled_cams_count = max(1, sum(1 for c in cameras if c.get("enabled", True)))
        hw_preset = self.model_manager.recommend_runtime_preset(num_cameras=enabled_cams_count)
        backend_tier = str(s.get("detected_hardware_tier", "auto") or "auto").lower()
        now_m = time.monotonic()
        if (
            self.cfg.auto_hardware_tune
            and new_thresholds.auto_hardware_tune
            and (
                backend_tier in {"", "auto"}
                or self._auto_preset_pushed_sig != (hw_preset.tier, enabled_cams_count)
            )
            and (now_m - self._last_auto_preset_push) > 10.0
        ):
            self._auto_preset_pushed_sig = (hw_preset.tier, enabled_cams_count)
            self._last_auto_preset_push = now_m
            # Override compute thresholds locally immediately & persist to backend settings without ping-pong.
            # CRITICAL: Never let hardware auto-tune overwrite Gemini / OpenAI / Local Qwen / explicit Off VLM!
            cur_vlm_b = str(new_thresholds.vlm_backend or "").strip().lower()
            preserve_vlm = cur_vlm_b in {"gemini_api", "openai_compatible", "openvino_local", "off"} or bool(
                (new_thresholds.vlm_api_key or "").strip()
            )
            new_thresholds.target_fps = hw_preset.target_fps
            new_thresholds.inference_imgsz = hw_preset.inference_imgsz
            new_thresholds.object_detect_model = hw_preset.object_detect_model
            new_thresholds.object_detect_imgsz = hw_preset.object_detect_imgsz
            new_thresholds.pose_model_name = hw_preset.pose_model_name
            if not preserve_vlm:
                new_thresholds.vlm_backend = hw_preset.vlm_backend
                new_thresholds.enable_vlm_activity = hw_preset.enable_vlm_activity
                new_thresholds.vlm_interval_seconds = hw_preset.vlm_interval_seconds
            new_thresholds.max_stream_width = hw_preset.stream_max_width
            new_thresholds.live_stream_jpeg_quality = hw_preset.jpeg_quality
            preset_payload: dict[str, Any] = {
                "hardware_tier": hw_preset.tier,
                "target_fps": hw_preset.target_fps,
                "inference_imgsz": hw_preset.inference_imgsz,
                "object_detect_model": hw_preset.object_detect_model,
                "object_detect_imgsz": hw_preset.object_detect_imgsz,
                "pose_model_name": hw_preset.pose_model_name,
                "max_stream_width": hw_preset.stream_max_width,
                "live_stream_jpeg_quality": hw_preset.jpeg_quality,
            }
            if not preserve_vlm:
                preset_payload["vlm_backend"] = hw_preset.vlm_backend
                preset_payload["enable_vlm_activity"] = hw_preset.enable_vlm_activity
                preset_payload["vlm_interval_seconds"] = hw_preset.vlm_interval_seconds
            try:
                requests.post(
                    f"{self.cfg.backend_url.rstrip('/')}/api/hardware/apply-preset",
                    headers=self.headers,
                    json=preset_payload,
                    timeout=3.0,
                )
            except Exception as push_exc:
                logger.debug("Auto hardware preset sync skipped: %s", push_exc)

        # Ensure models are loaded/exported for current pose & object resolutions
        self.model_manager.load_models(
            imgsz=new_thresholds.inference_imgsz,
            object_model_name=new_thresholds.object_detect_model,
            object_imgsz=new_thresholds.object_detect_imgsz,
            pose_model_name=new_thresholds.pose_model_name,
        )

        zones_raw = data.get("zones", [])
        zones_by_cam: dict[int, list[ZoneConfig]] = {}
        new_zone_states: dict[int, str] = {}
        for z in zones_raw:
            zc = ZoneConfig(
                id=int(z["id"]),
                camera_id=int(z["camera_id"]),
                name=str(z["name"]),
                zone_type=str(z.get("zone_type", "table")),
                points=z.get("points", []),
                state=str(z.get("state", "EMPTY")),
            )
            zones_by_cam.setdefault(zc.camera_id, []).append(zc)
            new_zone_states[zc.id] = zc.state

        with self._config_lock:
            self.thresholds = new_thresholds
            self.zone_states = new_zone_states

            enabled_ids = {int(c["id"]) for c in cameras if c.get("enabled", True)}
            # Stop removed or disabled cameras
            for cid in list(self.streams.keys()):
                if cid not in enabled_ids:
                    self.streams[cid].stop()
                    del self.streams[cid]
                    self.analyzers.pop(cid, None)
                    self.face_matchers.pop(cid, None)
                    self.identity_store.drop_camera(cid)
                    self._face_futures.pop(cid, None)
                    self._object_futures.pop(cid, None)
                    self._vlm_futures.pop(cid, None)
                    self._clutter_futures.pop(cid, None)
                    self._last_vlm_activities.pop(cid, None)
                    self._vlm_last_checked.pop(cid, None)
                    self._last_clutter_boxes_async.pop(cid, None)
                    self._live_stream_prefs.pop(cid, None)
                    self._live_force_push.discard(cid)
                    for k_rm in [k for k in list(self._best_head_crops.keys()) if k[0] == cid]:
                        self._best_head_crops.pop(k_rm, None)
                    for k_rm in [k for k in list(self._vlm_last_state_sig.keys()) if k[0] == cid]:
                        self._vlm_last_state_sig.pop(k_rm, None)
                    for k_rm in [k for k in list(self._prev_roi_motion_gray.keys()) if k[0] == cid]:
                        self._prev_roi_motion_gray.pop(k_rm, None)
                    for k_rm in [k for k in list(self._last_logged_activity.keys()) if k[0] == cid]:
                        self._last_logged_activity.pop(k_rm, None)
                    with self._latest_live_lock:
                        self._latest_live_frames.pop((cid, True), None)
                        self._latest_live_frames.pop((cid, False), None)

            # Add or update enabled cameras
            for c in cameras:
                if not c.get("enabled", True):
                    continue
                cid = int(c["id"])
                source = str(c["source"])
                name = str(c["name"])
                if cid not in self.streams:
                    stream = CameraStream(
                        camera_id=cid,
                        source=source,
                        name=name,
                        low_latency_drain=new_thresholds.rtsp_low_latency_drain,
                        max_width=hw_preset.capture_width,
                        max_height=hw_preset.capture_height,
                        target_capture_fps=hw_preset.capture_fps,
                    )
                    stream.start()
                    self.streams[cid] = stream
                    self.analyzers[cid] = CameraZoneAnalyzer(
                        camera_id=cid,
                        model_cache_dir=self.model_manager.model_cache_dir,
                    )
                    matcher = FaceAttendanceMatcher(model_cache_dir=self.model_manager.model_cache_dir)
                    if self._enrolled_employees_cache:
                        matcher.reload_employees(self._enrolled_employees_cache)
                    self.face_matchers[cid] = matcher
                else:
                    self.streams[cid].update_source(source=source, name=name)
                    self.streams[cid].set_low_latency_drain(new_thresholds.rtsp_low_latency_drain)
                    self.streams[cid].update_capture_profile(
                        max_width=hw_preset.capture_width,
                        max_height=hw_preset.capture_height,
                        target_capture_fps=hw_preset.capture_fps,
                    )

                cam_zones = zones_by_cam.get(cid, [])
                self.analyzers[cid].update_zones(cam_zones)
                self.analyzers[cid].update_tracker_fps(new_thresholds.target_fps)

        logger.info(
            "Config synced: %d active camera(s), %d zone(s), target_fps=%.1f, imgsz=%d",
            len(self.streams),
            len(zones_raw),
            new_thresholds.target_fps,
            new_thresholds.inference_imgsz,
        )
        self.fetch_and_apply_employees()
        return True

    def fetch_and_apply_employees(self) -> int:
        """Pull enrolled employee face embeddings from backend and reload all camera matchers."""
        url = f"{self.cfg.backend_url.rstrip('/')}/api/vision/employees"
        try:
            resp = requests.get(url, headers=self.headers, timeout=5.0)
            resp.raise_for_status()
            employees = resp.json()
        except Exception as exc:
            logger.warning("Failed to fetch employee face gallery from %s: %s", url, exc)
            return 0

        with self._config_lock:
            self._enrolled_employees_cache = list(employees)
            matchers = list(self.face_matchers.values())
        loaded = 0
        for m in matchers:
            loaded = m.reload_employees(employees)
        logger.info("Synced %d enrolled face profile(s) across %d camera(s).", loaded, len(matchers))
        return loaded

    def _sync_daily_caches_async(self, caches: list[dict[str, Any]]) -> None:
        """Persist today-only learned CCTV face & torso signatures to backend without stalling FPS."""
        if not caches:
            return
        base_url = self.cfg.backend_url.rstrip("/")
        headers = dict(self.headers)

        def _worker() -> None:
            for item in caches:
                emp_id = int(item["employee_id"])
                url = f"{base_url}/api/vision/employees/{emp_id}/daily-cache"
                try:
                    requests.post(
                        url,
                        json={
                            "date_str": item["date_str"],
                            "daily_face_embeddings": item["daily_face_embeddings"],
                            "daily_torso_signatures": item["daily_torso_signatures"],
                            "daily_body_embeddings": item.get("daily_body_embeddings", []),
                            "last_seat_bbox": item.get("last_seat_bbox", []),
                            "last_seat_ts": float(item.get("last_seat_ts", 0.0) or 0.0),
                        },
                        headers=headers,
                        timeout=3.0,
                    )
                except Exception as exc:
                    logger.debug("Daily Re-ID cache sync skipped for emp=%d: %s", emp_id, exc)

        threading.Thread(target=_worker, daemon=True).start()

    def apply_zone_states(self, states: dict[str, str]) -> None:
        with self._config_lock:
            for zid_str, st in states.items():
                zid = int(zid_str)
                self.zone_states[zid] = st
            for analyzer in self.analyzers.values():
                for z in analyzer.zones:
                    if z.id in self.zone_states:
                        z.state = self.zone_states[z.id]

    def _enqueue_ws_message(self, payload: dict[str, Any]) -> None:
        if self._loop is None or self._ws_send_queue is None:
            return
        msg = json.dumps(payload)

        def _put():
            if self._ws_send_queue is not None:
                if self._ws_send_queue.full():
                    try:
                        self._ws_send_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                self._ws_send_queue.put_nowait(msg)

        self._loop.call_soon_threadsafe(_put)

    def _enqueue_live_frame_bytes(
        self, camera_id: int, jpeg_bytes: bytes, overlay: bool = False
    ) -> None:
        """Pack a compact 12-byte LVF1 binary frame and replace any older unsent frame for (camera_id, overlay)."""
        header = b"LVF1" + struct.pack(">IB3x", int(camera_id), 1 if overlay else 0)
        with self._latest_live_lock:
            self._latest_live_frames[(int(camera_id), bool(overlay))] = header + jpeg_bytes
        if self._loop is not None and self._live_notify is not None:
            self._loop.call_soon_threadsafe(self._live_notify.set)

    def _enqueue_live_frame_message(
        self, camera_id: int, payload: dict[str, Any], overlay: bool = False
    ) -> None:
        """Keep only the single freshest serialized live JPEG per (camera_id, overlay) so WS telemetry never stalls."""
        msg = json.dumps(payload)
        with self._latest_live_lock:
            self._latest_live_frames[(int(camera_id), bool(overlay))] = msg
        if self._loop is not None and self._live_notify is not None:
            self._loop.call_soon_threadsafe(self._live_notify.set)

    def _send_telemetry_http_fallback(self, batch: dict[str, Any]) -> None:
        url = f"{self.cfg.backend_url.rstrip('/')}/api/vision/telemetry"
        try:
            requests.post(url, json=batch, headers=self.headers, timeout=2.0)
        except Exception:
            pass

    def _run_furniture_detect_sync(
        self, camera_id: int, confidence: float
    ) -> list[dict[str, Any]]:
        """Apply CLAHE+gamma and run yolo11s + yolo11s-pose @ 1280 for person(0), chair(56), table(60)."""
        stream = self.streams.get(camera_id)
        if stream is None:
            return []
        frame, _ = stream.get_latest_frame()
        if frame is None:
            return []

        autodetect_imgsz = 1280
        orig_frame = _resize_for_inference(frame, autodetect_imgsz)
        inf_frame = _enhance_low_light_clahe(orig_frame, only_if_dark=False, clip_limit=2.5, gamma=1.15)
        h, w = inf_frame.shape[:2]
        if h <= 0 or w <= 0:
            return []

        seat_conf = min(confidence, 0.16)
        target_classes = [0, 13, 56, 57, 60]
        yoloe_boxes: list[dict[str, Any]] = []
        with self._infer_lock:
            hires_model = self.model_manager.get_hires_autodetect_model(imgsz=autodetect_imgsz)
            hires_pose = self.model_manager.get_hires_pose_model(imgsz=autodetect_imgsz)
            try:
                yoloe_model = self.model_manager.get_yoloe_autodetect_model()
            except Exception as exc:
                logger.warning("YOLOE auto-detect fallback skipped: %s", exc)
                yoloe_model = None

            det_orig = hires_model.predict(
                orig_frame,
                imgsz=autodetect_imgsz,
                conf=seat_conf,
                iou=0.35,
                classes=target_classes,
                rect=True,
                device=self.model_manager.profile.device,
                half=self.model_manager.profile.use_fp16,
                verbose=False,
            )
            det_results = hires_model.predict(
                inf_frame,
                imgsz=autodetect_imgsz,
                conf=seat_conf,
                iou=0.35,
                classes=target_classes,
                rect=True,
                device=self.model_manager.profile.device,
                half=self.model_manager.profile.use_fp16,
                verbose=False,
            )
            pose_results = hires_pose.predict(
                inf_frame,
                imgsz=autodetect_imgsz,
                conf=confidence,
                iou=0.35,
                rect=True,
                device=self.model_manager.profile.device,
                half=self.model_manager.profile.use_fp16,
                verbose=False,
            )
            if yoloe_model is not None:
                yoloe_boxes.extend(
                    run_yoloe_furniture_boxes(
                        yoloe_model, orig_frame, confidence=confidence, iou=0.35, imgsz=autodetect_imgsz
                    )
                )
                yoloe_boxes.extend(
                    run_yoloe_furniture_boxes(
                        yoloe_model, inf_frame, confidence=confidence, iou=0.35, imgsz=autodetect_imgsz
                    )
                )

        out: list[dict[str, Any]] = list(yoloe_boxes)
        for d_res in (det_orig, det_results):
            if d_res and d_res[0].boxes is not None and len(d_res[0].boxes) > 0:
                boxes_xyxy = d_res[0].boxes.xyxy.cpu().numpy()
                classes = d_res[0].boxes.cls.cpu().numpy()
                confs = d_res[0].boxes.conf.cpu().numpy()
                for xyxy, cls_id, conf_val in zip(boxes_xyxy, classes, confs):
                    cid = int(cls_id)
                    if cid in {0, 60} and float(conf_val) < confidence:
                        continue
                    out.append(
                        {
                            "class_id": cid,
                            "x1": float(xyxy[0]) / w,
                            "y1": float(xyxy[1]) / h,
                            "x2": float(xyxy[2]) / w,
                            "y2": float(xyxy[3]) / h,
                            "confidence": float(conf_val),
                        }
                    )

        if pose_results and pose_results[0].boxes is not None and len(pose_results[0].boxes) > 0:
            p_boxes = pose_results[0].boxes.xyxy.cpu().numpy()
            p_confs = pose_results[0].boxes.conf.cpu().numpy()
            p_kps = (
                pose_results[0].keypoints.data.cpu().numpy()
                if pose_results[0].keypoints is not None and pose_results[0].keypoints.data is not None
                else None
            )
            for idx, (xyxy, conf_val) in enumerate(zip(p_boxes, p_confs)):
                kps_norm = None
                if p_kps is not None and idx < len(p_kps):
                    kps_norm = [
                        [float(kp[0]) / w, float(kp[1]) / h, float(kp[2])]
                        for kp in p_kps[idx]
                    ]
                out.append(
                    {
                        "class_id": 0,
                        "x1": float(xyxy[0]) / w,
                        "y1": float(xyxy[1]) / h,
                        "x2": float(xyxy[2]) / w,
                        "y2": float(xyxy[3]) / h,
                        "confidence": float(conf_val),
                        "keypoints": kps_norm,
                    }
                )
        return out

    def _run_magic_snap_sync(
        self, camera_id: int, x_norm: float, y_norm: float
    ) -> list[dict[str, Any]]:
        """Run FastSAM + YOLOE on the live RAM frame to extract snap candidates at (x_norm, y_norm)."""
        stream = self.streams.get(camera_id)
        if stream is None:
            return []
        frame, _ = stream.get_latest_frame()
        if frame is None:
            return []
        orig_frame = _resize_for_inference(frame, 1280)
        with self._infer_lock:
            try:
                fastsam_model = self.model_manager.get_fastsam_model()
            except Exception as exc:
                logger.warning("FastSAM Magic Snap load error: %s", exc)
                fastsam_model = None
            try:
                yoloe_model = self.model_manager.get_yoloe_autodetect_model()
            except Exception as exc:
                logger.warning("YOLOE Magic Snap load error: %s", exc)
                yoloe_model = None

            return extract_snap_candidates_from_frame(
                orig_frame,
                x_norm=x_norm,
                y_norm=y_norm,
                fastsam_model=fastsam_model,
                yoloe_model=yoloe_model,
            )

    def _inference_worker(self) -> None:
        """Crash-proof outer supervisor so transient frame/model errors never freeze live CV tracking."""
        while not self._stop_event.is_set():
            try:
                self._inference_worker_loop()
            except Exception as exc:
                logger.warning("Inference worker recovered from error: %s", exc, exc_info=True)
                time.sleep(0.25)

    def _inference_worker_loop(self) -> None:
        """Main CV loop running in a dedicated thread with synchronous CPU frame-lock."""
        last_processed: dict[int, float] = {}
        last_det_run: dict[int, float] = {}
        det_tick_count: dict[int, int] = {}
        last_clutter_run: dict[int, float] = {}
        last_monitor_push: dict[int, float] = {}
        last_wall_tick: dict[int, float] = {}
        ema_fps = 0.0
        ema_latency_ms = 0.0
        last_hw_push = 0.0
        last_awake_ping = 0.0

        while not self._stop_event.is_set():
            now_awake = time.monotonic()
            if (now_awake - last_awake_ping) >= 30.0:
                _set_windows_stay_awake(True)
                last_awake_ping = now_awake
            with self._config_lock:
                thresholds = self.thresholds
                cam_items = list(self.streams.items())

            if not cam_items:
                # Still report idle hardware status every 2 seconds
                now = time.monotonic()
                if now - last_hw_push >= 2.0:
                    hw = self.model_manager.collect_hardware_stats(
                        fps=0.0,
                        latency_ms=0.0,
                        active_cameras=0,
                        staff_tracks_active=0,
                        imgsz=thresholds.inference_imgsz,
                    )
                    self._enqueue_ws_message(
                        {"type": "telemetry", "payload": {"camera_id": 0, "observations": [], "hardware": hw}}
                    )
                    last_hw_push = now
                time.sleep(0.25)
                continue

            frame_interval = 1.0 / max(0.5, thresholds.target_fps)
            try:
                import psutil as _ps_loop
                if _ps_loop.virtual_memory().percent >= 88.0:
                    frame_interval = max(frame_interval * 1.5, 0.35)
            except Exception:
                pass
            did_work = False

            for cid, stream in cam_items:
                if self._stop_event.is_set():
                    break

                now = time.monotonic()
                stream.force_reconnect_if_stalled(
                    stall_seconds=max(8.0, float(thresholds.live_stream_stall_seconds or 8.0))
                )
                if now - last_processed.get(cid, 0.0) < frame_interval:
                    continue

                frame, _ = stream.get_latest_frame()
                if frame is None:
                    continue

                did_work = True
                last_processed[cid] = now

                # Dynamic inference resize while keeping original stream frame crisp in RAM
                inf_frame = _resize_for_inference(frame, thresholds.inference_imgsz)
                inf_frame = _enhance_low_light_clahe(inf_frame, only_if_dark=True)
                inf_h, inf_w = inf_frame.shape[:2]
                inf_gray = cv2.cvtColor(inf_frame, cv2.COLOR_BGR2GRAY)
                motion_small = cv2.resize(inf_gray, (160, 90), interpolation=cv2.INTER_AREA)

                with self._config_lock:
                    analyzer = self.analyzers.get(cid)
                det_model_key = str(thresholds.object_detect_model or "yolo11n").strip().lower()
                sync_cpu_det = bool(
                    self.model_manager.profile.backend in {"openvino", "pytorch_cpu"}
                    and not det_model_key.startswith("rfdetr-")
                )
                # Dedicated NVIDIA CUDA (high_gpu, <15ms) runs detector synchronously on every frame;
                # Intel Iris Xe iGPU runs rfdetr-small (186ms) asynchronously at ~3 Hz so yolo11s-pose (28ms)
                # glides smoothly at 8-10 FPS instead of stalling to 2.7-4.6 FPS!
                sync_gpu_det = bool(
                    self.model_manager.profile.backend == "pytorch_cuda"
                    and self.model_manager.profile.tier == "high_gpu"
                )
                sync_det_mode = sync_cpu_det or sync_gpu_det
                det_tick = det_tick_count.get(cid, 0)
                det_tick_count[cid] = det_tick + 1
                det_interval = max(
                    0.35,
                    min(
                        float(thresholds.object_detect_interval_seconds),
                        float(thresholds.dishware_interval_seconds),
                    ),
                )
                if self.model_manager.profile.backend == "openvino_igpu":
                    det_interval = min(det_interval, 0.35)
                elif det_model_key.startswith("rfdetr-") and self.model_manager.profile.backend in {"openvino", "pytorch_cpu"}:
                    det_interval = max(1.5, det_interval)
                immediate_check = bool(
                    analyzer is not None
                    and analyzer.wants_immediate_dishware_check(
                        now, grace_seconds=thresholds.vacate_grace_seconds
                    )
                )
                if sync_gpu_det and self.model_manager.profile.backend == "pytorch_cuda":
                    # Dedicated NVIDIA CUDA mode: run detector synchronously on EVERY frame (0ms frame skew!)
                    need_det = True
                elif sync_gpu_det or sync_cpu_det:
                    # Intel Iris Xe iGPU / CPU sync mode: run detector synchronously on exact same frame every 2nd tick (~0.25s on iGPU -> 7-8 FPS!)
                    need_det = (cid not in last_det_run) or ((det_tick % 2) == 0) or immediate_check
                else:
                    need_det = (
                        (cid not in last_det_run)
                        or ((now - last_det_run[cid]) >= det_interval)
                        or immediate_check
                    )

                # Harvest completed async object detection (+ tight wrist-ROI phone crops) when async mode is active
                det_res = None
                det_frame_shape: Optional[tuple[int, int]] = None
                extra_wrist_phones: Optional[list[tuple[float, float, float, float, float]]] = None
                pending_obj = self._object_futures.get(cid)
                if pending_obj is not None and pending_obj.done():
                    self._object_futures.pop(cid, None)
                    try:
                        det_res, det_frame_shape, extra_wrist_phones, obj_ms = pending_obj.result()
                        self._ema_obj_ms = obj_ms if self._ema_obj_ms == 0.0 else (0.75 * self._ema_obj_ms + 0.25 * obj_ms)
                    except Exception as exc:
                        logger.debug("Async object detection failed for cam %d: %s", cid, exc)

                t0 = time.perf_counter()
                pose_dev = getattr(self.model_manager.profile, "infer_device", self.model_manager.profile.device)
                # Pass low-conf (0.11) occluded rear-person candidates into tracker_logic.py so BoT-SORT
                # Stage 2 (0.10..0.18) can keep ALREADY-VERIFIED rear-seated staff alive (new births still require pose_confidence!)
                pose_raw_conf = min(0.11, float(thresholds.pose_confidence))
                with self._infer_lock:
                    try:
                        pose_results = self.model_manager.pose_model.predict(
                            inf_frame,
                            imgsz=thresholds.inference_imgsz,
                            conf=pose_raw_conf,
                            device=pose_dev,
                            half=self.model_manager.profile.use_fp16,
                            verbose=False,
                        )
                    except Exception as pose_exc:
                        if str(pose_dev).startswith("intel:"):
                            logger.warning("Intel iGPU pose predict failed (%s); falling back to CPU", pose_exc)
                            self.model_manager.profile.infer_device = "cpu"
                            self.model_manager.profile.backend = "openvino"
                            self.model_manager.profile.use_fp16 = False
                            try:
                                self.model_manager.load_detect_model(
                                    model_name=thresholds.object_detect_model,
                                    imgsz=int(thresholds.object_detect_imgsz),
                                )
                            except Exception:
                                pass
                            pose_results = self.model_manager.pose_model.predict(
                                inf_frame,
                                imgsz=thresholds.inference_imgsz,
                                conf=pose_raw_conf,
                                device="cpu",
                                half=False,
                                verbose=False,
                            )
                        else:
                            raise

                if need_det and (sync_det_mode or cid not in self._object_futures):
                    det_model_snap = self.model_manager.detect_model
                    if det_model_snap is not None:
                        det_in = _resize_for_inference(frame, int(thresholds.object_detect_imgsz))
                        det_in = _enhance_low_light_clahe(det_in, only_if_dark=True)
                        det_sz = int(thresholds.object_detect_imgsz)
                        det_conf = min(
                            float(thresholds.phone_confidence),
                            float(thresholds.object_confidence),
                            0.28,
                        )
                        dev_snap = getattr(self.model_manager.profile, "infer_device", self.model_manager.profile.device)
                        half_snap = self.model_manager.profile.use_fp16
                        # Priority-ordered + 160x90 motion-gated wrist-ROI crop spec:
                        # Strictly honor thresholds.enable_hand_phone_roi AND preserve crop owner_tid!
                        wrist_crops_spec: list[tuple[int, int, int, int, float, bool, int]] = []
                        raw_h_f, raw_w_f = frame.shape[:2]
                        if (
                            thresholds.enable_hand_phone_roi
                            and analyzer is not None
                            and analyzer.last_overlay_persons
                        ):
                            with analyzer._overlay_lock:
                                snap_persons_w = [dict(op) for op in analyzer.last_overlay_persons[:8]]
                            ordered_persons = sorted(
                                snap_persons_w,
                                key=lambda opp: (
                                    0 if bool(opp.get("phone_scan_priority", False)) else 1,
                                    0 if bool(opp.get("on_phone", False)) else 1,
                                ),
                            )
                            all_bns_w = [
                                (int(opp.get("tid", 0)), tuple(opp["bbox_norm"]))
                                for opp in snap_persons_w
                                if opp.get("bbox_norm")
                            ]
                            for op_p in ordered_persons:
                                kpn = op_p.get("kps_norm")
                                bn = op_p.get("bbox_norm")
                                if not bn:
                                    continue
                                ptid_m = int(op_p.get("tid", 0))
                                prio_m = bool(op_p.get("phone_scan_priority", False)) or bool(op_p.get("on_phone", False))
                                # 160x90 fast motion gate (<0.2ms): skip stationary wrist crop for up to 4s unless prioritized
                                mx1 = max(0, min(159, int(float(bn[0]) * 160)))
                                my1 = max(0, min(89, int(float(bn[1]) * 90)))
                                mx2 = max(mx1 + 1, min(160, int(float(bn[2]) * 160)))
                                my2 = max(my1 + 1, min(90, int(float(bn[3]) * 90)))
                                cur_patch = motion_small[my1:my2, mx1:mx2]
                                prev_entry_m = self._prev_roi_motion_gray.get((cid, ptid_m))
                                need_crop = prio_m or (prev_entry_m is None)
                                if not need_crop and prev_entry_m is not None:
                                    prev_patch, prev_ts_m = prev_entry_m
                                    if (now - prev_ts_m) >= 4.0 or prev_patch.shape != cur_patch.shape:
                                        need_crop = True
                                    else:
                                        diff_m = float(np.mean(cv2.absdiff(cur_patch, prev_patch)))
                                        if diff_m >= 5.5:
                                            need_crop = True
                                if not need_crop:
                                    continue
                                self._prev_roi_motion_gray[(cid, ptid_m)] = (cur_patch.copy(), now)
                                bx0_p = float(bn[0]) * raw_w_f
                                by0_p = float(bn[1]) * raw_h_f
                                bx1_p = float(bn[2]) * raw_w_f
                                by1_p = float(bn[3]) * raw_h_f
                                bw_px = max(40.0, bx1_p - bx0_p)
                                bh_px = max(40.0, by1_p - by0_p)
                                # Check if this rear person's lower torso is heavily occluded by a foreground neighbor
                                rear_occluded_by_fg = any(
                                    otid_w != ptid_m
                                    and float(ob_w[3]) > (float(bn[3]) + 0.04)
                                    and (min(float(ob_w[2]), float(bn[2])) - max(float(ob_w[0]), float(bn[0]))) > 0.02
                                    and (min(float(ob_w[3]), float(bn[3])) - max(float(ob_w[1]), float(bn[1]))) > 0.02
                                    for otid_w, ob_w in all_bns_w
                                )
                                w_pts_px: list[tuple[float, float]] = []
                                ear_pts_px: list[tuple[float, float]] = []
                                if kpn and len(kpn) >= 11:
                                    sh_ys_c = [float(kpn[si][1]) * raw_h_f for si in (5, 6) if float(kpn[si][2]) >= 0.22]
                                    sh_ref_c = min(sh_ys_c) if sh_ys_c else (by0_p + 0.25 * bh_px)
                                    for wi, ei in ((9, 7), (10, 8)):
                                        if float(kpn[wi][2]) >= 0.22:
                                            wx_p = float(kpn[wi][0]) * raw_w_f
                                            wy_p = float(kpn[wi][1]) * raw_h_f
                                            target_list = ear_pts_px if wy_p <= (sh_ref_c + 0.08 * bh_px) else w_pts_px
                                            target_list.append((wx_p, wy_p))
                                            if float(kpn[ei][2]) >= 0.22:
                                                ex_p = float(kpn[ei][0]) * raw_w_f
                                                ey_p = float(kpn[ei][1]) * raw_h_f
                                                target_list.append((wx_p + 0.35 * (wx_p - ex_p), wy_p + 0.35 * (wy_p - ey_p)))

                                def _add_anchor_crop(anchor_pts: list[tuple[float, float]], max_pad_frac: float, crop_prio: bool, owner_id: int) -> None:
                                    # Frame-proportional padding (resolution-independent instead of raw 96/118px!)
                                    max_pad_dyn = max(46.0, max_pad_frac * float(max(raw_w_f, raw_h_f)))
                                    pad_px = max(32.0, min(max_pad_dyn, 0.36 * max(bw_px, bh_px)))
                                    cx0 = max(0, int(min(p[0] for p in anchor_pts) - pad_px))
                                    cy0 = max(0, int(min(p[1] for p in anchor_pts) - pad_px))
                                    cx1 = min(raw_w_f, int(max(p[0] for p in anchor_pts) + pad_px))
                                    cy1 = min(raw_h_f, int(max(p[1] for p in anchor_pts) + pad_px))
                                    cw_c, ch_c = cx1 - cx0, cy1 - cy0
                                    if cw_c >= 40 and ch_c >= 40:
                                        up_sc = 2.0 if min(cw_c, ch_c) < 220 else 1.0
                                        wrist_crops_spec.append((cx0, cy0, cx1, cy1, up_sc, crop_prio, owner_id))

                                if ear_pts_px and w_pts_px:
                                    _add_anchor_crop(ear_pts_px, 0.06, prio_m, ptid_m)
                                    _add_anchor_crop(w_pts_px, 0.08, prio_m, ptid_m)
                                elif ear_pts_px:
                                    _add_anchor_crop(ear_pts_px, 0.06, prio_m, ptid_m)
                                elif w_pts_px:
                                    _add_anchor_crop(w_pts_px, 0.08, prio_m, ptid_m)
                                elif not rear_occluded_by_fg:
                                    # Only crop full chest-to-lap when NOT occluded behind a foreground neighbor
                                    # (prevents rear Parul's chest crop from scanning foreground Meethanshu's phone!)
                                    pad_x_f = 0.08 if prio_m else 0.06
                                    cx0 = max(0, int(bx0_p - pad_x_f * bw_px))
                                    cy0 = max(0, int(by0_p + 0.22 * bh_px))
                                    cx1 = min(raw_w_f, int(bx1_p + pad_x_f * bw_px))
                                    cy1 = min(raw_h_f, int(by1_p + 0.08 * bh_px))
                                    cw_c, ch_c = cx1 - cx0, cy1 - cy0
                                    if cw_c >= 40 and ch_c >= 40:
                                        up_sc = 2.0 if min(cw_c, ch_c) < 220 else 1.0
                                        is_rr_p = True if prio_m else (bool(op_p.get("laptop_attached", False)) and ((det_tick + ptid_m) % 2 == 0))
                                        wrist_crops_spec.append((cx0, cy0, cx1, cy1, up_sc, is_rr_p, ptid_m))
                        raw_crops_data = []
                        for (cx0, cy0, cx1, cy1, up_sc, is_prio, owner_tid_c) in wrist_crops_spec:
                            c_raw = frame[cy0:cy1, cx0:cx1]
                            if up_sc > 1.0:
                                c_raw = cv2.resize(c_raw, (0, 0), fx=up_sc, fy=up_sc, interpolation=cv2.INTER_CUBIC)
                            else:
                                c_raw = c_raw.copy()
                            # Unconditional gentle CLAHE on wrist ROIs to reveal dark phones behind bright window glare
                            c_raw = _enhance_low_light_clahe(c_raw, only_if_dark=False, clip_limit=2.0, gamma=1.10)
                            raw_crops_data.append((cx0, cy0, up_sc, c_raw, is_prio, owner_tid_c))
                        obj_model_name_snap = str(thresholds.object_detect_model or "rfdetr-small")
                        wrist_phone_conf_snap = max(0.15, float(thresholds.phone_confidence) - 0.08)
                        gemini_active_snap = (
                            bool(thresholds.enable_vlm_activity)
                            and str(thresholds.vlm_backend or "").strip().lower() == "gemini_api"
                        )

                        def _run_obj_job(
                            dm=det_model_snap,
                            dimg=det_in,
                            dsz=det_sz,
                            dcf=det_conf,
                            dv=dev_snap,
                            hf=half_snap,
                            wcrops=raw_crops_data,
                            rw_full=raw_w_f,
                            rh_full=raw_h_f,
                            mname=obj_model_name_snap,
                            wconf=wrist_phone_conf_snap,
                            gemini_active_w=gemini_active_snap,
                        ) -> tuple[Any, tuple[int, int], list[tuple[float, float, float, float, float, int]], float]:
                            tobj0 = time.perf_counter()
                            with self._obj_infer_lock:
                                r_list = dm.predict(
                                    dimg,
                                    imgsz=dsz,
                                    conf=dcf,
                                    device=dv,
                                    half=hf,
                                    verbose=False,
                                )
                            wrist_phones: list[tuple[float, float, float, float, float, int]] = []
                            if wcrops:
                                try:
                                    roi_m = self.model_manager.get_phone_roi_model(
                                        model_name=mname,
                                        imgsz=320,
                                    )
                                    use_rfdetr_prio = str(mname).lower().startswith("rfdetr-")
                                    rf_prio_used = 0
                                    tilted_rescue_used = False
                                    for cx0, cy0, up_sc, cimg, is_prio, owner_tid_c in wcrops:
                                        use_dm = bool(use_rfdetr_prio and is_prio and rf_prio_used < 2)
                                        if use_dm:
                                            rf_prio_used += 1
                                            with self._obj_infer_lock:
                                                wr = dm.predict(
                                                    cimg,
                                                    imgsz=dsz,
                                                    conf=max(0.18, float(wconf)),
                                                    device=dv,
                                                    half=hf,
                                                    verbose=False,
                                                )
                                        else:
                                            with self._obj_infer_lock:
                                                wr = roi_m.predict(
                                                    cimg,
                                                    imgsz=320,
                                                    conf=wconf,
                                                    classes=[67],
                                                    device=dv,
                                                    half=hf,
                                                    verbose=False,
                                                )
                                        inv_sc = 1.0 / max(1.0, float(up_sc))
                                        found_in_crop = False
                                        if wr and wr[0].boxes is not None and len(wr[0].boxes) > 0:
                                            bxy = wr[0].boxes.xyxy.cpu().numpy()
                                            bcf = wr[0].boxes.conf.cpu().numpy()
                                            bcl = wr[0].boxes.cls.cpu().numpy().astype(int)
                                            for bp, cfv, clv in zip(bxy, bcf, bcl):
                                                if clv != 67:
                                                    continue
                                                found_in_crop = True
                                                wrist_phones.append(
                                                    (
                                                        (cx0 + float(bp[0]) * inv_sc) / max(1, rw_full),
                                                        (cy0 + float(bp[1]) * inv_sc) / max(1, rh_full),
                                                        (cx0 + float(bp[2]) * inv_sc) / max(1, rw_full),
                                                        (cy0 + float(bp[3]) * inv_sc) / max(1, rh_full),
                                                        float(cfv),
                                                        int(owner_tid_c),
                                                    )
                                                )
                                        # Tilted ±25° sideways/lap phone rescue (skipped when Gemini VLM already inspects zoomed dual-panel hands!)
                                        if (not gemini_active_w) and (not found_in_crop) and is_prio and (not tilted_rescue_used):
                                            tilted_rescue_used = True
                                            ch_r, cw_r = cimg.shape[:2]
                                            angle_deg = 25.0 if (int(time.monotonic() * 2.0) % 2 == 0) else -25.0
                                            rot_m = cv2.getRotationMatrix2D((cw_r * 0.5, ch_r * 0.5), angle_deg, 1.0)
                                            rot_img = cv2.warpAffine(
                                                cimg,
                                                rot_m,
                                                (cw_r, ch_r),
                                                flags=cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_REPLICATE,
                                            )
                                            with self._obj_infer_lock:
                                                wr_rot = roi_m.predict(
                                                    rot_img,
                                                    imgsz=320,
                                                    conf=max(0.14, float(wconf)),
                                                    classes=[67],
                                                    device=dv,
                                                    half=hf,
                                                    verbose=False,
                                                )
                                            if wr_rot and wr_rot[0].boxes is not None and len(wr_rot[0].boxes) > 0:
                                                inv_rot = cv2.invertAffineTransform(rot_m)
                                                r_bxy = wr_rot[0].boxes.xyxy.cpu().numpy()
                                                r_bcf = wr_rot[0].boxes.conf.cpu().numpy()
                                                r_bcl = wr_rot[0].boxes.cls.cpu().numpy().astype(int)
                                                for bp, cfv, clv in zip(r_bxy, r_bcf, r_bcl):
                                                    if clv != 67:
                                                        continue
                                                    corners = np.array(
                                                        [
                                                            [float(bp[0]), float(bp[1]), 1.0],
                                                            [float(bp[2]), float(bp[1]), 1.0],
                                                            [float(bp[2]), float(bp[3]), 1.0],
                                                            [float(bp[0]), float(bp[3]), 1.0],
                                                        ],
                                                        dtype=np.float32,
                                                    )
                                                    orig_pts = corners @ inv_rot.T
                                                    ox1 = float(np.min(orig_pts[:, 0]))
                                                    oy1 = float(np.min(orig_pts[:, 1]))
                                                    ox2 = float(np.max(orig_pts[:, 0]))
                                                    oy2 = float(np.max(orig_pts[:, 1]))
                                                    wrist_phones.append(
                                                        (
                                                            max(0.0, (cx0 + ox1 * inv_sc) / max(1, rw_full)),
                                                            max(0.0, (cy0 + oy1 * inv_sc) / max(1, rh_full)),
                                                            min(1.0, (cx0 + ox2 * inv_sc) / max(1, rw_full)),
                                                            min(1.0, (cy0 + oy2 * inv_sc) / max(1, rh_full)),
                                                            float(cfv),
                                                            int(owner_tid_c),
                                                        )
                                                    )
                                except Exception as exc_w:
                                    logger.debug("Async wrist-ROI phone crop skipped: %s", exc_w)
                            return (
                                (r_list[0] if r_list else None),
                                (dimg.shape[0], dimg.shape[1]),
                                wrist_phones,
                                (time.perf_counter() - tobj0) * 1000.0,
                            )

                        if sync_det_mode:
                            det_res, det_frame_shape, extra_wrist_phones, obj_ms = _run_obj_job()
                            self._ema_obj_ms = obj_ms if self._ema_obj_ms == 0.0 else (0.75 * self._ema_obj_ms + 0.25 * obj_ms)
                        else:
                            self._object_futures[cid] = self._object_executor.submit(_run_obj_job)
                        last_det_run[cid] = now

                # Harvest completed async clutter scan (zero blocking on pose/tracking FPS!)
                pending_clutter = self._clutter_futures.get(cid)
                if pending_clutter is not None and pending_clutter.done():
                    self._clutter_futures.pop(cid, None)
                    try:
                        self._last_clutter_boxes_async[cid] = pending_clutter.result()
                    except Exception as exc_c:
                        logger.debug("Async clutter YOLOE scan failed on cam %d: %s", cid, exc_c)
                clutter_boxes: Optional[list[dict[str, Any]]] = self._last_clutter_boxes_async.get(cid)
                has_clutter_targets = bool(
                    analyzer is not None
                    and any(z.zone_type == "floor_display" for z in analyzer.zones)
                )
                if (
                    thresholds.enable_clutter_detection
                    and has_clutter_targets
                    and cid not in self._clutter_futures
                    and (
                        (cid not in last_clutter_run)
                        or ((now - last_clutter_run[cid]) >= max(2.0, thresholds.clutter_scan_interval_seconds))
                    )
                ):
                    pose0 = pose_results[0] if pose_results else None
                    p_boxes_px_snap = (
                        pose0.boxes.xyxy.cpu().numpy().copy()
                        if pose0 is not None and pose0.boxes is not None and len(pose0.boxes) > 0
                        else None
                    )
                    clutter_img_snap = inf_frame.copy()
                    clutter_conf_snap = float(thresholds.clutter_confidence)
                    clutter_sz_snap = min(640, max(480, int(thresholds.inference_imgsz)))

                    def _run_clutter_job(
                        c_img=clutter_img_snap,
                        p_px=p_boxes_px_snap,
                        c_conf=clutter_conf_snap,
                        c_sz=clutter_sz_snap,
                    ) -> list[dict[str, Any]]:
                        with self._clutter_infer_lock:
                            c_model = self.model_manager.get_clutter_yoloe_model()
                            return detect_unworn_clothes_clutter(
                                c_model,
                                c_img,
                                person_boxes_px=p_px,
                                confidence=c_conf,
                                imgsz=c_sz,
                            )

                    # Dedicated clutter executor so heavy YOLOE clutter scans NEVER starve phone/laptop detection!
                    self._clutter_futures[cid] = self._clutter_executor.submit(_run_clutter_job)
                    last_clutter_run[cid] = now
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                now_wall = time.monotonic()
                prev_wall = last_wall_tick.get(cid)
                last_wall_tick[cid] = now_wall
                wall_fps = (1.0 / max(0.005, now_wall - prev_wall)) if prev_wall is not None else min(thresholds.target_fps, 1000.0 / max(1.0, elapsed_ms))
                ema_latency_ms = elapsed_ms if ema_latency_ms == 0 else (0.8 * ema_latency_ms + 0.2 * elapsed_ms)
                ema_fps = wall_fps if ema_fps == 0 else (0.8 * ema_fps + 0.2 * min(thresholds.target_fps * 1.15, wall_fps))

                pose_res = pose_results[0] if pose_results else None

                def _extract_zone_crop_bounds(zone_points: list[list[float]]) -> Optional[tuple[int, int, int, int]]:
                    if not zone_points:
                        return None
                    xs = [float(p[0]) for p in zone_points]
                    ys = [float(p[1]) for p in zone_points]
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    zw = max(0.05, max_x - min_x)
                    zh = max(0.05, max_y - min_y)
                    # Extra upward padding keeps raised arms cleanly inside crop; tight bottom margin prevents foreground neighbor bleed
                    x0 = max(0, int((min_x - 0.30 * zw) * inf_w))
                    y0 = max(0, int((min_y - 0.55 * zh) * inf_h))
                    x1 = min(inf_w, int((max_x + 0.30 * zw) * inf_w))
                    y1 = min(inf_h, int((max_y + 0.10 * zh) * inf_h))
                    if (x1 - x0) < 40 or (y1 - y0) < 40:
                        return None
                    return x0, y0, x1, y1

                def _run_pose_crop(
                    model: Any,
                    crop: np.ndarray,
                    crop_imgsz: int,
                    conf: float,
                    x0: int,
                    y0: int,
                    upscale_small: bool = False,
                ) -> Optional[tuple[np.ndarray, np.ndarray]]:
                    ch, cw = crop.shape[:2]
                    scale = 2.0 if (upscale_small and max(cw, ch) < 240) else 1.0
                    in_crop = (
                        cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                        if scale != 1.0
                        else crop
                    )
                    try:
                        with self._infer_lock:
                            res_list = model.predict(
                                in_crop,
                                imgsz=crop_imgsz,
                                conf=conf,
                                device=getattr(self.model_manager.profile, "infer_device", self.model_manager.profile.device),
                                half=self.model_manager.profile.use_fp16,
                                verbose=False,
                            )
                    except Exception:
                        return None
                    if not res_list:
                        return None
                    r0 = res_list[0]
                    if (
                        r0.boxes is None
                        or len(r0.boxes) == 0
                        or r0.keypoints is None
                        or r0.keypoints.data is None
                    ):
                        return None
                    r_boxes = r0.boxes.xyxy.cpu().numpy().copy()
                    r_kps = r0.keypoints.data.cpu().numpy().copy()
                    r_cls = r0.boxes.cls.cpu().numpy() if r0.boxes.cls is not None else np.zeros(len(r_boxes))
                    p_mask = r_cls == 0
                    if not np.any(p_mask):
                        return None
                    r_boxes = r_boxes[p_mask]
                    r_kps = r_kps[p_mask]
                    if scale != 1.0:
                        r_boxes /= scale
                        r_kps[:, :, :2] /= scale
                    r_boxes[:, [0, 2]] += x0
                    r_boxes[:, [1, 3]] += y0
                    r_kps[:, :, 0] += x0
                    r_kps[:, :, 1] += y0
                    return r_boxes, r_kps

                def _roi_pose_lookup(
                    zone_points: list[list[float]],
                ) -> Optional[tuple[np.ndarray, np.ndarray]]:
                    bounds = _extract_zone_crop_bounds(zone_points)
                    if bounds is None:
                        return None
                    x0, y0, x1, y1 = bounds
                    return _run_pose_crop(
                        self.model_manager.pose_model,
                        inf_frame[y0:y1, x0:x1],
                        int(thresholds.inference_imgsz),
                        max(0.14, thresholds.pose_confidence * 0.72),
                        x0,
                        y0,
                    )

                def _extract_person_crop_bounds(
                    bbox_norm: tuple[float, float, float, float],
                ) -> Optional[tuple[int, int, int, int]]:
                    bx0, by0, bx1, by1 = bbox_norm
                    bw = max(0.06, bx1 - bx0)
                    bh = max(0.06, by1 - by0)
                    x0 = max(0, int((bx0 - 0.25 * bw) * inf_w))
                    y0 = max(0, int((by0 - 0.45 * bh) * inf_h))
                    x1 = min(inf_w, int((bx1 + 0.25 * bw) * inf_w))
                    y1 = min(inf_h, int((by1 + 0.08 * bh) * inf_h))
                    if (x1 - x0) < 36 or (y1 - y0) < 36:
                        return None
                    return x0, y0, x1, y1

                def _hires_crop_pose_with_flip(
                    bounds: Optional[tuple[int, int, int, int]],
                ) -> Optional[tuple[np.ndarray, np.ndarray]]:
                    if not thresholds.enable_hires_call_fallback or bounds is None:
                        return None
                    x0, y0, x1, y1 = bounds
                    crop = inf_frame[y0:y1, x0:x1]
                    crop_sz = 320
                    hi_model = self.model_manager.get_crop_pose_model(crop_sz)
                    hi_conf = max(0.15, thresholds.pose_confidence * 0.70)

                    primary = _run_pose_crop(hi_model, crop, crop_sz, hi_conf, x0, y0, upscale_small=True)
                    has_raised_wrist = False
                    both_wrists_clearly_down = False
                    if primary is not None:
                        for rk in primary[1]:
                            if len(rk) > 10 and rk[5, 2] >= 0.2 and rk[6, 2] >= 0.2:
                                sh_min_y = min(float(rk[5, 1]), float(rk[6, 1]))
                                sh_max_y = max(float(rk[5, 1]), float(rk[6, 1]))
                                if (rk[9, 2] >= 0.2 and rk[9, 1] < sh_min_y) or (
                                    rk[10, 2] >= 0.2 and rk[10, 1] < sh_min_y
                                ):
                                    has_raised_wrist = True
                                    break
                                sh_span_px = max(12.0, math.hypot(float(rk[5, 0] - rk[6, 0]), float(rk[5, 1] - rk[6, 1])))
                                down_margin = 0.20 * sh_span_px
                                if (
                                    rk[9, 2] >= 0.55
                                    and rk[10, 2] >= 0.55
                                    and rk[9, 1] > sh_max_y + down_margin
                                    and rk[10, 1] > sh_max_y + down_margin
                                ):
                                    both_wrists_clearly_down = True
                    if has_raised_wrist or both_wrists_clearly_down:
                        return primary

                    # Horizontal-flip TTA recovers asymmetric dark-sweater / corner left-or-right raised arms
                    cw = crop.shape[1]
                    flipped = _run_pose_crop(hi_model, cv2.flip(crop, 1), crop_sz, hi_conf, 0, y0, upscale_small=True)
                    if flipped is None:
                        return primary
                    f_boxes, f_kps = flipped
                    unflip_boxes = f_boxes.copy()
                    unflip_boxes[:, 0] = x0 + (cw - 1.0 - f_boxes[:, 2])
                    unflip_boxes[:, 2] = x0 + (cw - 1.0 - f_boxes[:, 0])
                    unflip_kps = f_kps.copy()
                    unflip_kps[:, :, 0] = x0 + (cw - 1.0 - f_kps[:, :, 0])
                    for l_idx, r_idx in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
                        tmp = unflip_kps[:, l_idx, :].copy()
                        unflip_kps[:, l_idx, :] = unflip_kps[:, r_idx, :]
                        unflip_kps[:, r_idx, :] = tmp
                    if primary is None:
                        return unflip_boxes, unflip_kps
                    return np.vstack([primary[0], unflip_boxes]), np.vstack([primary[1], unflip_kps])

                def _hires_upper_pose_lookup(
                    zone_points: list[list[float]],
                ) -> Optional[tuple[np.ndarray, np.ndarray]]:
                    return _hires_crop_pose_with_flip(_extract_zone_crop_bounds(zone_points))

                def _hires_person_pose_lookup(
                    bbox_norm: tuple[float, float, float, float],
                ) -> Optional[tuple[np.ndarray, np.ndarray]]:
                    return _hires_crop_pose_with_flip(_extract_person_crop_bounds(bbox_norm))

                def _hand_phone_roi_lookup(
                    roi_norm: tuple[float, float, float, float],
                ) -> list[tuple[float, float, float, float, float]]:
                    """Crop crisp native CCTV pixels around a candidate person's hand/lap/ear for small phones."""
                    if not thresholds.enable_hand_phone_roi:
                        return []
                    raw_h, raw_w = frame.shape[:2]
                    rx0 = max(0, int(round(roi_norm[0] * raw_w)))
                    ry0 = max(0, int(round(roi_norm[1] * raw_h)))
                    rx1 = min(raw_w, int(round(roi_norm[2] * raw_w)))
                    ry1 = min(raw_h, int(round(roi_norm[3] * raw_h)))
                    if (rx1 - rx0) < 40 or (ry1 - ry0) < 40:
                        return []
                    crop = frame[ry0:ry1, rx0:rx1]
                    roi_model = self.model_manager.get_phone_roi_model(
                        model_name=thresholds.object_detect_model,
                        imgsz=320,
                    )
                    try:
                        with self._obj_infer_lock:
                            r_list = roi_model.predict(
                                crop,
                                imgsz=320,
                                conf=max(0.24, float(thresholds.phone_confidence)),
                                classes=[67],
                                device=getattr(self.model_manager.profile, "infer_device", self.model_manager.profile.device),
                                half=self.model_manager.profile.use_fp16,
                                verbose=False,
                            )
                    except Exception:
                        return []
                    if not r_list or r_list[0].boxes is None or len(r_list[0].boxes) == 0:
                        return []
                    out_boxes: list[tuple[float, float, float, float, float]] = []
                    boxes_xyxy = r_list[0].boxes.xyxy.cpu().numpy()
                    confs = r_list[0].boxes.conf.cpu().numpy()
                    clss = r_list[0].boxes.cls.cpu().numpy().astype(int)
                    for b_px, cf_v, cl_v in zip(boxes_xyxy, confs, clss):
                        if cl_v != 67:
                            continue
                        px1 = (rx0 + float(b_px[0])) / max(1, raw_w)
                        py1 = (ry0 + float(b_px[1])) / max(1, raw_h)
                        px2 = (rx0 + float(b_px[2])) / max(1, raw_w)
                        py2 = (ry0 + float(b_px[3])) / max(1, raw_h)
                        out_boxes.append((px1, py1, px2, py2, float(cf_v)))
                    return out_boxes

                with self._config_lock:
                    analyzer = self.analyzers.get(cid)
                    face_matcher = self.face_matchers.get(cid)
                    prev_vlm_acts = dict(self._last_vlm_activities.get(cid) or {})
                prev_identities = self.identity_store.get_identities(cid)
                if analyzer is None:
                    continue
                # Harvest completed async VLM activity verdict(s) before process_frame (zero FPS stall!)
                pending_vlm = self._vlm_futures.get(cid)
                if pending_vlm is not None and pending_vlm.done():
                    self._vlm_futures.pop(cid, None)
                    try:
                        v_map, v_ts, v_dur_s = pending_vlm.result()
                        if v_dur_s > 0.0:
                            self._ema_vlm_s = v_dur_s if self._ema_vlm_s == 0.0 else (0.7 * self._ema_vlm_s + 0.3 * v_dur_s)
                        if isinstance(v_map, dict):
                            cam_store = self._last_vlm_activities.setdefault(cid, {})
                            for v_tid_k, v_res_k in v_map.items():
                                if v_res_k is not None:
                                    v_entry = dict(v_res_k)
                                    v_entry["updated_at"] = v_ts
                                    prev_vlm_acts[int(v_tid_k)] = v_entry
                                    cam_store[int(v_tid_k)] = v_entry
                    except Exception as v_exc:
                        logger.debug("Async VLM job failed for cam %d: %s", cid, v_exc)

                # Run process_frame outside _config_lock so _live_stream_worker never stalls on AI inference
                now_proc = time.monotonic()
                observations, staff_active = analyzer.process_frame(
                    frame_shape=(inf_h, inf_w),
                    pose_result=pose_res,
                    detect_result=det_res,
                    thresholds=thresholds,
                    now=now_proc,
                    frame_gray=inf_gray,
                    roi_pose_fn=_roi_pose_lookup,
                    hires_pose_fn=_hires_upper_pose_lookup if (thresholds.enable_waiter_call_alerts and thresholds.enable_hires_call_fallback) else None,
                    hires_person_pose_fn=_hires_person_pose_lookup if (thresholds.enable_waiter_call_alerts and thresholds.enable_hires_call_fallback) else None,
                    track_identities=prev_identities,
                    clutter_boxes=clutter_boxes,
                    det_frame_shape=det_frame_shape,
                    phone_roi_fn=_hand_phone_roi_lookup if (det_res is not None and thresholds.enable_hand_phone_roi) else None,
                    extra_phone_boxes=extra_wrist_phones,
                    vlm_activities=prev_vlm_acts,
                    frame_bgr=inf_frame,
                    vlm_avg_infer_seconds=self._ema_vlm_s,
                    face_confirmed_tids=self.identity_store.get_face_confirmed_tids(cid),
                    id_reasons=self.identity_store.get_id_reasons(cid),
                    unknown_clusters=self.identity_store.get_unknown_clusters(cid),
                )
                # Transparent activity-flip audit log for fast field debugging
                for op_log in analyzer.last_overlay_persons:
                    key_l = (cid, int(op_log["tid"]))
                    new_act_l = str(op_log.get("activity_tag") or "Sitting")
                    old_act_l = self._last_logged_activity.get(key_l)
                    if old_act_l is not None and old_act_l != new_act_l:
                        who_l = str(op_log.get("employee_name") or f"Person {op_log['tid']}")
                        logger.info(
                            "ACT cam=%d %s: %s -> %s (%s)",
                            cid,
                            who_l,
                            old_act_l,
                            new_act_l,
                            op_log.get("activity_reason") or "pose",
                        )
                    self._last_logged_activity[key_l] = new_act_l
                active_cam_keys = {(cid, int(opl["tid"])) for opl in analyzer.last_overlay_persons}
                for old_lk in [k for k in list(self._last_logged_activity.keys()) if k[0] == cid and k not in active_cam_keys]:
                    self._last_logged_activity.pop(old_lk, None)
                for old_mk in [k for k in list(self._prev_roi_motion_gray.keys()) if k[0] == cid and k not in active_cam_keys]:
                    self._prev_roi_motion_gray.pop(old_mk, None)

                # Submit next round-robin person crop to async VLM worker (strictly 1 person in-flight/cam)
                if (
                    cid not in self._vlm_futures
                    and thresholds.enable_vlm_activity
                    and str(thresholds.vlm_backend or "off").lower() != "off"
                    and analyzer.last_overlay_persons
                ):
                    cam_checked = self._vlm_last_checked.setdefault(cid, {})
                    vlm_cd = max(1.5, float(thresholds.vlm_interval_seconds))
                    active_p_tids = {int(p["tid"]) for p in analyzer.last_overlay_persons}
                    for old_t in [k for k in cam_checked if k not in active_p_tids]:
                        cam_checked.pop(old_t, None)
                    cam_vlm_cache = self._last_vlm_activities.get(cid)
                    if cam_vlm_cache:
                        # Retain VLM verdicts across brief 1-frame track blinks (3.0s grace instead of immediate wipe!)
                        for old_t in [
                            k
                            for k, v_old in list(cam_vlm_cache.items())
                            if k not in active_p_tids
                            and (now_proc - float(v_old.get("updated_at", 0.0))) > 3.0
                        ]:
                            cam_vlm_cache.pop(old_t, None)
                    for old_sk in [
                        k_s for k_s in list(self._vlm_last_state_sig.keys())
                        if k_s[0] == cid and k_s[1] not in active_p_tids
                    ]:
                        self._vlm_last_state_sig.pop(old_sk, None)

                    vlm_backend_low = str(thresholds.vlm_backend or "clip_fast").strip().lower()
                    is_clip_fast_mode = vlm_backend_low == "clip_fast"
                    is_open_vocab_mode = vlm_backend_low in OPEN_VOCAB_VLM_BACKENDS

                    # Fast Multi-Person Batch Tiling for Gemini 3.1 Flash Lite:
                    # Classifies up to 6 active staff in ONE ~2.2s API call every ~3.5-4.0s (5x fewer API calls!)
                    batch_dispatched = False
                    if vlm_backend_low == "gemini_api" and len(analyzer.last_overlay_persons) >= 2:
                        batch_cd = max(3.5, vlm_cd)
                        batch_rows = []
                        any_batch_due = False
                        for p in analyzer.last_overlay_persons:
                            p_tid = int(p["tid"])
                            last_ts = cam_checked.get(p_tid, 0.0)
                            p_view = str(p.get("pose_view") or "front")
                            p_sig = (p_view, bool(p.get("phone_scan_priority", False)), bool(p.get("on_phone", False)))
                            state_changed = self._vlm_last_state_sig.get((cid, p_tid)) != p_sig
                            if (now_proc - last_ts) >= batch_cd or (state_changed and (now_proc - last_ts) >= 2.0):
                                any_batch_due = True
                            prio = 0 if (bool(p.get("phone_scan_priority", False)) or state_changed) else (
                                1 if bool(p.get("on_phone", False)) else 2
                            )
                            batch_rows.append((prio, last_ts, p_tid, p, p_sig))
                        if any_batch_due and batch_rows:
                            batch_rows.sort(key=lambda item: (item[0], item[1]))
                            chosen_batch = batch_rows[:6]
                            batch_entries = [
                                {
                                    "tid": p_tid,
                                    "bbox_norm": tuple(p["bbox_norm"]),
                                    "kps_norm": p.get("kps_norm"),
                                    "pose_view": str(p.get("pose_view") or "front"),
                                }
                                for _, _, p_tid, p, _ in chosen_batch
                            ]
                            for _, _, p_tid, _, p_sig in chosen_batch:
                                cam_checked[p_tid] = now_proc
                                self._vlm_last_state_sig[(cid, p_tid)] = p_sig
                            frame_snap_b = frame.copy()
                            vlm_cfg_b = VLMConfig(
                                enabled=bool(thresholds.enable_vlm_activity),
                                backend="gemini_api",
                                model_id=str(thresholds.vlm_model_id or DEFAULT_CLIP_FAST_MODEL),
                                api_base_url=str(thresholds.vlm_api_base_url or ""),
                                api_key=str(thresholds.vlm_api_key or ""),
                                interval_seconds=float(thresholds.vlm_interval_seconds),
                                ttl_seconds=float(thresholds.vlm_ttl_seconds),
                                min_confidence=float(thresholds.vlm_min_confidence),
                            )

                            def _run_vlm_batch_job(
                                eng=self.vlm_engine,
                                fr_b=frame_snap_b,
                                ents_b=batch_entries,
                                vc_b=vlm_cfg_b,
                                cam_id_v=cid,
                            ) -> tuple[dict[int, dict[str, Any]], float, float]:
                                tv0 = time.perf_counter()
                                res_map = eng.classify_batch_persons(fr_b, ents_b, vc_b, max_persons=6)
                                v_dur = time.perf_counter() - tv0
                                if res_map:
                                    summary_txt = ", ".join(
                                        f"tid={k}:{v.get('open_activity') or v.get('activity')}({float(v.get('confidence', 0.0)):.2f})"
                                        for k, v in res_map.items()
                                    )
                                    logger.info("VLM-BATCH cam=%d [%s] (%.2fs)", cam_id_v, summary_txt, v_dur)
                                return res_map, time.monotonic(), v_dur

                            self._vlm_futures[cid] = self._vlm_executor.submit(_run_vlm_batch_job)
                            batch_dispatched = True

                    # Prevent skipped gemini_api batch mode (>= 2 persons) from falling through to single-person unbatched calls!
                    skip_single_vlm = batch_dispatched or (
                        vlm_backend_low == "gemini_api" and len(analyzer.last_overlay_persons) >= 2
                    )
                    due_candidates = []
                    steady_api_cd = max(vlm_cd, 6.0) if vlm_backend_low in {"gemini_api", "openai_compatible"} else vlm_cd
                    for p in ([] if skip_single_vlm else analyzer.last_overlay_persons):
                        p_tid = int(p["tid"])
                        last_ts = cam_checked.get(p_tid, 0.0)
                        p_view = str(p.get("pose_view") or "front")
                        p_act = str(p.get("activity_tag") or "Sitting")
                        p_sig = (p_view, bool(p.get("phone_scan_priority", False)), bool(p.get("on_phone", False)))
                        state_changed = self._vlm_last_state_sig.get((cid, p_tid)) != p_sig
                        eff_cd = vlm_cd if (state_changed or not is_open_vocab_mode) else steady_api_cd
                        if (now_proc - last_ts) < eff_cd:
                            continue
                        # Prioritize cupped-hands/phone-suspect, active On Phone, back-facing, side-facing, and state-changed tracks
                        is_urgent = (
                            bool(p.get("phone_scan_priority", False))
                            or bool(p.get("on_phone", False))
                            or state_changed
                            or (p_view in {"back", "side"})
                            or (p_act in {"Sitting", "Standing", "On Phone"})
                        )
                        # On CPU clip_fast mode, skip clear settled tracks to preserve CPU FPS
                        if is_clip_fast_mode and self.model_manager.profile.device == "cpu" and not is_urgent:
                            continue
                        prio_rank = -1 if (bool(p.get("phone_scan_priority", False)) or state_changed) else (
                            0 if (is_urgent and (now_proc - last_ts) < (eff_cd * 2.0)) else (
                                0 if (now_proc - last_ts) >= (eff_cd * 2.0) else 1
                            )
                        )
                        due_candidates.append((prio_rank, last_ts, p_tid, tuple(p["bbox_norm"]), p, p_sig))
                    if due_candidates:
                        due_candidates.sort(key=lambda item: (item[0], item[1]))
                        _, _, target_tid, target_bbox, target_p, target_sig = due_candidates[0]
                        is_clip_fast = is_clip_fast_mode
                        if is_open_vocab_mode:
                            # Dual-Panel Composite (Left=Context + Cyan Box, Right=2.5x Zoomed Hands/Head/Lap)
                            # Gives open-vocabulary VLMs equal front/side/back accuracy with ZERO hardcoded rules!
                            crop_rgb = extract_dual_panel_activity_crop(
                                frame,
                                target_bbox,
                                kps_norm=target_p.get("kps_norm"),
                                panel_size=384,
                            )
                        elif is_clip_fast and bool(target_p.get("phone_scan_priority", False)) and (
                            bool(target_p.get("laptop_attached", False))
                            or bool(target_p.get("monitor_attached", False))
                        ):
                            # Hand/lap-focused CLIP crop: zooms into hands/lower-torso/lap so an open laptop cannot
                            # dominate the 224x224 visual embedding during phone checks.
                            tx0, ty0, tx1, ty1 = target_bbox
                            th_b = max(0.06, ty1 - ty0)
                            tw_b = max(0.04, tx1 - tx0)
                            lap_crop_box = (
                                max(0.0, tx0 - 0.05 * tw_b),
                                min(0.92, ty0 + 0.24 * th_b),
                                min(1.0, tx1 + 0.05 * tw_b),
                                min(1.0, ty1 + 0.10 * th_b),
                            )
                            crop_rgb = extract_person_context_crop(
                                frame,
                                lap_crop_box,
                                max_dim=384,
                                spotlight=False,
                                pad_x_ratio=0.02,
                                pad_y_top=0.02,
                                pad_y_bottom=0.02,
                            )
                        else:
                            crop_rgb = extract_person_context_crop(
                                frame,
                                target_bbox,
                                max_dim=384,
                                spotlight=False,
                                pad_x_ratio=0.06,
                                pad_y_top=0.06,
                                pad_y_bottom=0.08,
                            )
                        if crop_rgb is not None:
                            cam_checked[target_tid] = now_proc
                            self._vlm_last_state_sig[(cid, target_tid)] = target_sig
                            # Only pass neutral viewing angle — NEVER inject biased laptop_at_desk/phone_box hints!
                            scene_ctx_snap = {
                                "pose_view": str(target_p.get("pose_view") or "front"),
                            }
                            vlm_cfg_snap = VLMConfig(
                                enabled=bool(thresholds.enable_vlm_activity),
                                backend=str(thresholds.vlm_backend or "clip_fast"),
                                model_id=str(thresholds.vlm_model_id or DEFAULT_CLIP_FAST_MODEL),
                                api_base_url=str(thresholds.vlm_api_base_url or ""),
                                api_key=str(thresholds.vlm_api_key or ""),
                                interval_seconds=float(thresholds.vlm_interval_seconds),
                                ttl_seconds=float(thresholds.vlm_ttl_seconds),
                                min_confidence=float(thresholds.vlm_min_confidence),
                            )

                            def _run_vlm_job(
                                eng=self.vlm_engine,
                                cr=crop_rgb,
                                vc=vlm_cfg_snap,
                                sc=scene_ctx_snap,
                                t_id=target_tid,
                                cam_id_v=cid,
                            ) -> tuple[dict[int, dict[str, Any]], float, float]:
                                tv0 = time.perf_counter()
                                res_v = eng.classify_person_crop(cr, vc, scene_context=sc)
                                v_dur = time.perf_counter() - tv0
                                if res_v is not None:
                                    logger.info(
                                        "VLM cam=%d tid=%d -> %s (phone=%s, conf=%.2f, %.2fs)",
                                        cam_id_v,
                                        t_id,
                                        res_v.get("open_activity") or res_v.get("activity"),
                                        res_v.get("using_phone"),
                                        float(res_v.get("confidence", 0.0)),
                                        v_dur,
                                    )
                                return ({t_id: res_v} if res_v is not None else {}), time.monotonic(), v_dur

                            self._vlm_futures[cid] = self._vlm_executor.submit(_run_vlm_job)

                attendance_observations: list[dict[str, Any]] = []
                # Harvest completed async face recognition job without blocking main YOLO/stream FPS
                pending_future = self._face_futures.get(cid)
                if pending_future is not None and pending_future.done():
                    self._face_futures.pop(cid, None)
                    try:
                        f_identities, f_att_obs, f_dirty, f_cleared_tids, f_reasons, f_unk_clusters, f_face_ok, f_retired_door_tids, f_epoch = pending_future.result()
                        if f_retired_door_tids:
                            analyzer.retire_track_ids(f_retired_door_tids)
                        act_by_tid = {
                            int(p["tid"]): str(p.get("activity_tag") or "")
                            for p in analyzer.last_overlay_persons
                        }
                        for att_item in f_att_obs:
                            att_item["current_activity"] = act_by_tid.get(int(att_item.get("track_id", 0)), "")
                        attendance_observations = f_att_obs
                        if f_dirty:
                            self._sync_daily_caches_async(f_dirty)
                            with self._config_lock:
                                peer_matchers = [fm_p for pcid, fm_p in self.face_matchers.items() if pcid != cid]
                            for peer_fm in peer_matchers:
                                try:
                                    peer_fm.ingest_peer_daily_caches(f_dirty)
                                except Exception:
                                    pass
                        active_now_tids = {int(p["tid"]) for p in analyzer.last_overlay_persons}
                        merged_ids, cleared_pairs = self.identity_store.apply_face_cycle(
                            camera_id=cid,
                            new_identities=f_identities,
                            cleared_tids=set(f_cleared_tids or ()),
                            active_now_tids=active_now_tids,
                            now=now_proc,
                            id_reasons=f_reasons,
                            unknown_clusters=f_unk_clusters,
                            face_confirmed_tids=f_face_ok,
                            retired_tids=set(f_retired_door_tids or ()),
                            expected_epoch=f_epoch,
                        )
                        for ctid_c, r_eid_c in cleared_pairs:
                            prev_rec = analyzer._recent_verified_identities.get(r_eid_c)
                            if prev_rec is not None and int(prev_rec.get("tid", -1)) == ctid_c:
                                analyzer._recent_verified_identities.pop(r_eid_c, None)
                        with analyzer._overlay_lock:
                            for p in analyzer.last_overlay_persons:
                                ptid = int(p["tid"])
                                if ptid in merged_ids:
                                    ident = merged_ids[ptid]
                                    p["employee_id"] = ident.get("employee_id")
                                    p["employee_name"] = ident["name"]
                                    p["employee_role"] = ident["role"]
                                    p["id_reason"] = ""
                                    p["unknown_cluster_id"] = ""
                                elif ptid in f_cleared_tids or ptid in f_retired_door_tids:
                                    # Only wipe explicitly cleared/retired tracks (preserve valid 0-frame carryover identities!)
                                    p["employee_id"] = None
                                    p["employee_name"] = None
                                    p["employee_role"] = None
                                    p["id_reason"] = str((f_reasons or {}).get(ptid, ""))
                                    p["unknown_cluster_id"] = str((f_unk_clusters or {}).get(ptid, ""))
                                elif p.get("employee_id") is None:
                                    p["id_reason"] = str((f_reasons or {}).get(ptid, ""))
                                    p["unknown_cluster_id"] = str((f_unk_clusters or {}).get(ptid, ""))
                    except Exception as exc:
                        logger.debug("Async face job failed for cam %d: %s", cid, exc)

                # Maintain per-track synchronized Best-Shot head crop buffer on EVERY pose frame
                # (even while _face_executor is busy!) so fast doorway walkers AND seated staff turning around later
                # capture a crisp frontal glimpse matching the EXACT frame's bbox!
                if thresholds.attendance_enabled and analyzer.last_overlay_persons:
                    fh_cur, fw_cur = frame.shape[:2]
                    active_unlocked_keys: set[tuple[int, int]] = set()
                    for p_bs in analyzer.last_overlay_persons:
                        tid_bs = int(p_bs["tid"])
                        key_bs = (cid, tid_bs)
                        if p_bs.get("employee_id") is not None:
                            self._best_head_crops.pop(key_bs, None)
                            continue
                        active_unlocked_keys.add(key_bs)
                        kps_bs = p_bs.get("kps_norm")
                        has_face_kps = bool(
                            kps_bs is not None
                            and len(kps_bs) >= 5
                            and (
                                float(kps_bs[0][2]) >= 0.35
                                or float(kps_bs[1][2]) >= 0.35
                                or float(kps_bs[2][2]) >= 0.35
                            )
                        )
                        if not has_face_kps:
                            continue
                        bx0, by0, bx1, by1 = p_bs["bbox_norm"]
                        bw_bs = max(0.02, float(bx1) - float(bx0))
                        bh_bs = max(0.02, float(by1) - float(by0))
                        hx0 = max(0, int(math.floor((float(bx0) - 0.08 * bw_bs) * fw_cur)))
                        hx1 = min(fw_cur, int(math.ceil((float(bx1) + 0.08 * bw_bs) * fw_cur)))
                        hy0 = max(0, int(math.floor((float(by0) - 0.06 * bh_bs) * fh_cur)))
                        hy1 = min(fh_cur, int(math.ceil((float(by0) + 0.56 * bh_bs) * fh_cur)))
                        if (hx1 - hx0) >= 28 and (hy1 - hy0) >= 28:
                            hcrop = frame[hy0:hy1, hx0:hx1]
                            gray_bs = cv2.cvtColor(hcrop, cv2.COLOR_BGR2GRAY)
                            small_bs = cv2.resize(gray_bs, (96, 96), interpolation=cv2.INTER_AREA)
                            sharp_bs = float(cv2.Laplacian(small_bs, cv2.CV_64F).var())
                            face_kp_conf = (
                                float(kps_bs[0][2]) + float(kps_bs[1][2]) + float(kps_bs[2][2])
                            ) / 3.0
                            quality_bs = sharp_bs * (0.5 + 1.5 * face_kp_conf)
                            prev_bs = self._best_head_crops.get(key_bs)
                            if prev_bs is None or (now_proc - prev_bs[2]) > 4.5 or quality_bs > prev_bs[1] * 1.05:
                                self._best_head_crops[key_bs] = (hcrop.copy(), quality_bs, now_proc)
                    for old_k in [
                        k for k, v in list(self._best_head_crops.items())
                        if k[0] == cid and (k not in active_unlocked_keys or (now_proc - v[2]) > 5.0)
                    ]:
                        self._best_head_crops.pop(old_k, None)

                if (
                    cid not in self._face_futures
                    and thresholds.attendance_enabled
                    and face_matcher is not None
                    and face_matcher.has_enrolled_profiles()
                    and analyzer.last_overlay_persons
                ):
                    # STRICT TEMPORAL SYNC: ALWAYS pass the EXACT current frame that produced tracked_norms/head_norms!
                    # Never swap in an older frame from get_sharpest_recent_frame() (which crops empty walls on fast walkers).
                    snap_frame = frame.copy()
                    best_head_crops_snap = {
                        int(p["tid"]): self._best_head_crops[(cid, int(p["tid"]))][0].copy()
                        for p in analyzer.last_overlay_persons
                        if p.get("employee_id") is None and (cid, int(p["tid"])) in self._best_head_crops
                    }
                    tracked_norms = [
                        (int(p["tid"]), tuple(p["bbox_norm"]))
                        for p in analyzer.last_overlay_persons
                    ]
                    head_norms = {
                        int(p["tid"]): tuple(p["head_norm"])
                        for p in analyzer.last_overlay_persons
                        if p.get("head_norm") is not None
                    }
                    kps_norms = {
                        int(p["tid"]): p["kps_norm"]
                        for p in analyzer.last_overlay_persons
                        if p.get("kps_norm") is not None
                    }
                    m_thresh = float(thresholds.face_match_threshold)
                    m_recheck = float(thresholds.attendance_recheck_seconds)
                    m_torso = bool(thresholds.enable_torso_reid)
                    m_anchor = bool(thresholds.enable_chair_anchor_reattach)
                    m_roi_cd = float(thresholds.face_roi_recheck_seconds)
                    m_min_px = float(thresholds.face_min_pixel_size)
                    m_body_reid = bool(thresholds.enable_body_reid)
                    m_body_thresh = float(thresholds.body_reid_threshold)
                    m_body_margin = float(thresholds.body_reid_margin)
                    m_face_margin = float(thresholds.face_match_margin)
                    m_face_win = int(thresholds.face_temporal_window)
                    m_stitch_win = float(thresholds.track_stitch_window_seconds)
                    m_stitch_thresh = float(thresholds.stitch_reid_threshold)
                    m_door_margin = float(thresholds.door_proximity_margin)
                    door_zones_snapshot = [
                        {"zone_type": z.zone_type, "points": z.points}
                        for z in analyzer.zones
                        if z.zone_type in {"entry_exit", "inner_door"}
                    ]
                    face_epoch_snap = self.identity_store.get_epoch(cid)

                    def _run_face_job(
                        fm=face_matcher,
                        fr=snap_frame,
                        tn=tracked_norms,
                        np_ts=now_proc,
                        mt=m_thresh,
                        mr=m_recheck,
                        hn=head_norms,
                        kn=kps_norms,
                        et=m_torso,
                        ea=m_anchor,
                        rc=m_roi_cd,
                        mp=m_min_px,
                        ebr=m_body_reid,
                        brt=m_body_thresh,
                        brm=m_body_margin,
                        fmm=m_face_margin,
                        ftw=m_face_win,
                        tsw=m_stitch_win,
                        srt=m_stitch_thresh,
                        dz=door_zones_snapshot,
                        dm=m_door_margin,
                        bhc=best_head_crops_snap,
                        f_ep=face_epoch_snap,
                    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[int], dict[int, str], dict[int, str], set[int], set[int], int]:
                        ids_out, att_out = fm.identify_tracks(
                            raw_frame_bgr=fr,
                            tracked_norms=tn,
                            now=np_ts,
                            match_threshold=mt,
                            recheck_seconds=mr,
                            head_norms=hn,
                            kps_norms=kn,
                            enable_torso_reid=et,
                            enable_chair_anchor_reattach=ea,
                            roi_recheck_seconds=rc,
                            min_face_px=mp,
                            enable_body_reid=ebr,
                            body_reid_threshold=brt,
                            body_reid_margin=brm,
                            face_match_margin=fmm,
                            face_temporal_window=ftw,
                            track_stitch_window_seconds=tsw,
                            stitch_reid_threshold=srt,
                            door_zones=dz,
                            door_proximity_margin=dm,
                            best_head_crops=bhc,
                        )
                        return ids_out, att_out, fm.pop_dirty_daily_caches(), fm.pop_recently_cleared_tids(), fm.get_track_id_reasons(), fm.get_track_unknown_clusters(), fm.get_face_confirmed_tids(), fm.pop_retired_door_tids(), f_ep

                    self._face_futures[cid] = self._face_executor.submit(_run_face_job)
                elif (
                    cid not in self._face_futures
                    and thresholds.attendance_enabled
                    and face_matcher is not None
                    and face_matcher.has_enrolled_profiles()
                    and not analyzer.last_overlay_persons
                ):
                    # Room is currently empty: still update door departure classification immediately
                    door_zones_snapshot = [
                        {"zone_type": z.zone_type, "points": z.points}
                        for z in analyzer.zones
                        if z.zone_type in {"entry_exit", "inner_door"}
                    ]
                    face_matcher.update_departures_when_empty(
                        now=now_proc,
                        door_zones=door_zones_snapshot,
                        door_proximity_margin=float(thresholds.door_proximity_margin),
                    )
                    retired_empty = face_matcher.pop_retired_door_tids()
                    if retired_empty:
                        analyzer.retire_track_ids(retired_empty)

                exit_gate_cfg = False
                main_door_emps: list[int] = []
                inner_room_emps: list[int] = []
                if face_matcher is not None:
                    exit_gate_cfg, main_door_emps, inner_room_emps = face_matcher.get_departure_summary()

                hw = self.model_manager.collect_hardware_stats(
                    fps=ema_fps,
                    latency_ms=ema_latency_ms,
                    active_cameras=sum(1 for _, s in cam_items if s.is_connected),
                    staff_tracks_active=staff_active,
                    imgsz=thresholds.inference_imgsz,
                    camera_health=[s.get_health_snapshot() for _, s in cam_items],
                )
                vlm_st = self.vlm_engine.get_status(
                    VLMConfig(
                        enabled=bool(thresholds.enable_vlm_activity),
                        backend=str(thresholds.vlm_backend or "clip_fast"),
                        model_id=str(thresholds.vlm_model_id or DEFAULT_CLIP_FAST_MODEL),
                        api_base_url=str(thresholds.vlm_api_base_url or ""),
                        api_key=str(thresholds.vlm_api_key or ""),
                    )
                )
                hw["vlm_state"] = str(vlm_st.get("state") or "off")
                hw["vlm_detail"] = str(vlm_st.get("detail") or "")
                hw["pose_latency_ms"] = round(float(ema_latency_ms), 1)
                hw["object_latency_ms"] = round(float(self._ema_obj_ms), 1)
                hw["vlm_avg_seconds"] = round(float(self._ema_vlm_s), 2)
                hw["frame_age_seconds"] = round(float(stream.get_frame_age_seconds()), 2)

                monitor_summary = None
                heatmap_delta = None
                if (now_proc - last_monitor_push.get(cid, 0.0)) >= 0.9:
                    monitor_summary = analyzer.get_live_monitor_summary(now=now_proc)
                    heatmap_delta = analyzer.pop_heatmap_delta()
                    last_monitor_push[cid] = now_proc

                batch_payload = {
                    "camera_id": cid,
                    "observations": observations,
                    "unassigned_calls": analyzer.last_unassigned_calls,
                    "attendance_observations": attendance_observations,
                    "active_person_count": len(analyzer.last_overlay_persons),
                    "exit_gate_configured": exit_gate_cfg,
                    "departed_via_main_door_emp_ids": main_door_emps,
                    "inner_room_emp_ids": inner_room_emps,
                    "heatmap_delta": heatmap_delta,
                    "monitor_summary": monitor_summary,
                    "hardware": hw,
                }
                if self._ws_send_queue is not None:
                    self._enqueue_ws_message({"type": "telemetry", "payload": batch_payload})
                else:
                    self._send_telemetry_http_fallback(batch_payload)

                # Short cooperative yield without quantizing 6.0 FPS down to 4.8 FPS
                time.sleep(0.004)

            if not did_work:
                next_due_in = min(
                    (max(0.002, frame_interval - (time.monotonic() - last_processed.get(cid_w, 0.0))) for cid_w, _ in cam_items),
                    default=0.015,
                )
                time.sleep(min(0.015, next_due_in))

    def _live_stream_worker(self) -> None:
        """Crash-proof outer supervisor for the RAM-only MJPEG live stream relay."""
        while not self._stop_event.is_set():
            try:
                self._live_stream_worker_loop()
            except Exception as exc:
                logger.warning("Live stream worker recovered from error: %s", exc, exc_info=True)
                time.sleep(0.15)

    def _live_stream_worker_loop(self) -> None:
        """On-demand RAM-only MJPEG frame sender (0% idle CPU/network when no viewers)."""
        last_sent: dict[tuple[int, bool], float] = {}
        last_seq_sent: dict[tuple[int, bool], tuple[int, bool, bool, float]] = {}

        while not self._stop_event.is_set():
            with self._config_lock:
                active = [
                    (cid, dict(pref))
                    for cid, pref in self._live_stream_prefs.items()
                    if pref.get("enabled", False)
                ]
                forced_cids = set(self._live_force_push)
                self._live_force_push.clear()

            if not active:
                last_seq_sent.clear()
                time.sleep(0.15)
                continue

            did_send = False
            low_latency_mode = False
            for cid, pref in active:
                if self._stop_event.is_set():
                    break
                try:
                    fps_cap = min(15.0, max(1.0, float(pref.get("fps", 15.0))))
                    interval = 1.0 / fps_cap
                    now = time.monotonic()
                    force_push = cid in forced_cids
                    need_overlay = bool(pref.get("overlay", False))
                    need_raw = bool(pref.get("raw", not need_overlay))
                    emit_modes: list[bool] = []
                    if need_raw or not need_overlay:
                        emit_modes.append(False)
                    if need_overlay:
                        emit_modes.append(True)

                    with self._config_lock:
                        stream = self.streams.get(cid)
                        analyzer = self.analyzers.get(cid)
                        live_max_dim = min(
                            max(480, min(2560, int(self.thresholds.live_stream_max_dim))),
                            max(480, int(self.thresholds.max_stream_width or 960)),
                        )
                        live_jpeg_quality = max(50, min(98, int(self.thresholds.live_stream_jpeg_quality)))
                        live_sharpen = bool(self.thresholds.live_stream_sharpening)
                        low_latency_mode = bool(self.thresholds.live_stream_low_latency)
                        show_obj_boxes = bool(self.thresholds.show_object_boxes)
                        overlay_font_scale = float(self.thresholds.overlay_font_scale)
                        stall_sec = max(8.0, float(self.thresholds.live_stream_stall_seconds or 8.0))
                    if stream is None:
                        continue

                    # Force-restart hung RTSP streams immediately when live viewer is open
                    stream.force_reconnect_if_stalled(stall_seconds=stall_sec)
                    frame, seq, frame_ts = stream.get_latest_frame_info()
                    if frame is None:
                        continue
                    frame_age = max(0.0, now - frame_ts) if frame_ts > 0.0 else 999.0
                    modes_to_send: list[bool] = []
                    for is_ovr in emit_modes:
                        mode_key = (cid, is_ovr)
                        if not force_push and (now - last_sent.get(mode_key, 0.0)) < interval:
                            continue
                        state_sig = (seq, is_ovr, show_obj_boxes, round(overlay_font_scale, 2))
                        if (
                            not force_push
                            and last_seq_sent.get(mode_key) == state_sig
                            and (frame_age > 3.0 or (now - last_sent.get(mode_key, 0.0)) < 2.0)
                        ):
                            continue
                        modes_to_send.append(is_ovr)
                    if not modes_to_send:
                        continue

                    preview_frame = _resize_for_inference(frame, live_max_dim)
                    # Skip heavyweight CPU Gaussian unsharp pass in low-latency mode to save ~40% MJPEG CPU
                    if live_sharpen and not low_latency_mode and preview_frame.shape[1] <= 1280:
                        preview_frame = _sharpen_preview_frame(preview_frame)

                    for is_ovr in modes_to_send:
                        mode_key = (cid, is_ovr)
                        did_send = True
                        last_sent[mode_key] = now
                        last_seq_sent[mode_key] = (seq, is_ovr, show_obj_boxes, round(overlay_font_scale, 2))
                        out_frame = (
                            analyzer.render_overlay_on_frame(
                                preview_frame,
                                show_object_boxes=show_obj_boxes,
                                font_scale_mult=overlay_font_scale,
                            )
                            if (is_ovr and analyzer is not None)
                            else preview_frame
                        )
                        enc_params = [
                            int(cv2.IMWRITE_JPEG_QUALITY),
                            live_jpeg_quality,
                        ]
                        ok_enc, buf = cv2.imencode(".jpg", out_frame, enc_params)
                        if not ok_enc:
                            continue
                        if low_latency_mode:
                            self._enqueue_live_frame_bytes(cid, buf.tobytes(), overlay=is_ovr)
                        else:
                            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                            self._enqueue_live_frame_message(
                                cid,
                                {
                                    "type": "live_frame",
                                    "camera_id": cid,
                                    "overlay": is_ovr,
                                    "jpeg_b64": b64,
                                },
                                overlay=is_ovr,
                            )
                except Exception as live_exc:
                    logger.debug("Live frame render skipped for cam %d: %s", cid, live_exc)

            if not did_send:
                time.sleep(0.025)

    async def _ws_client_loop(self) -> None:
        """Maintain persistent /ws/vision link for live config sync & snapshot requests."""
        ws_url = f"{self.cfg.backend_ws_url.rstrip('/')}/ws/vision"
        self._loop = asyncio.get_running_loop()
        self._ws_send_queue = asyncio.Queue(maxsize=32)
        self._live_notify = asyncio.Event()
        backoff = 1.0

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    ws_url,
                    max_size=8 * 1024 * 1024,
                    ping_interval=15,
                    ping_timeout=20,
                ) as ws:
                    logger.info("Connected to backend WebSocket: %s", ws_url)
                    backoff = 1.0
                    ws_send_lock = asyncio.Lock()
                    # Sync config immediately upon reconnect
                    await asyncio.to_thread(self.fetch_and_apply_config)

                    async def _sender():
                        assert self._ws_send_queue is not None
                        while not self._stop_event.is_set():
                            msg = await self._ws_send_queue.get()
                            async with ws_send_lock:
                                await ws.send(msg)

                    async def _live_sender():
                        assert self._live_notify is not None
                        while not self._stop_event.is_set():
                            await self._live_notify.wait()
                            self._live_notify.clear()
                            while not self._stop_event.is_set():
                                with self._latest_live_lock:
                                    if not self._latest_live_frames:
                                        break
                                    cid = next(iter(self._latest_live_frames))
                                    live_msg = self._latest_live_frames.pop(cid)
                                async with ws_send_lock:
                                    await ws.send(live_msg)

                    async def _receiver():
                        async for raw in ws:
                            data = json.loads(raw)
                            msg_type = data.get("type")
                            if msg_type == "config_updated":
                                logger.info("Received config_updated signal; reloading...")
                                await asyncio.to_thread(self.fetch_and_apply_config)
                            elif msg_type == "zone_states":
                                self.apply_zone_states(data.get("states", {}))
                            elif msg_type == "snapshot_request":
                                cam_id = int(data["camera_id"])
                                stream = self.streams.get(cam_id)
                                if stream:
                                    jpeg_bytes = await asyncio.to_thread(stream.get_snapshot_jpeg)
                                    if jpeg_bytes:
                                        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                                        async with ws_send_lock:
                                            await ws.send(
                                                json.dumps(
                                                    {
                                                        "type": "snapshot_response",
                                                        "camera_id": cam_id,
                                                        "jpeg_b64": b64,
                                                    }
                                                )
                                            )
                            elif msg_type == "auto_detect_request":
                                req_id = str(data["request_id"])
                                cam_id = int(data["camera_id"])
                                conf = float(data.get("confidence", 0.20))
                                boxes = await asyncio.to_thread(
                                    self._run_furniture_detect_sync, cam_id, conf
                                )
                                async with ws_send_lock:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "auto_detect_response",
                                                "request_id": req_id,
                                                "camera_id": cam_id,
                                                "boxes": boxes,
                                            }
                                        )
                                    )
                            elif msg_type == "magic_snap_request":
                                req_id = str(data["request_id"])
                                cam_id = int(data["camera_id"])
                                x_norm = float(data.get("x", 0.5))
                                y_norm = float(data.get("y", 0.5))
                                candidates = await asyncio.to_thread(
                                    self._run_magic_snap_sync, cam_id, x_norm, y_norm
                                )
                                async with ws_send_lock:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "magic_snap_response",
                                                "request_id": req_id,
                                                "camera_id": cam_id,
                                                "candidates": candidates,
                                            }
                                        )
                                    )
                            elif msg_type == "set_live_stream":
                                cam_id = int(data["camera_id"])
                                enabled = bool(data.get("enabled", False))
                                overlay = bool(data.get("overlay", False))
                                raw_mode = bool(data.get("raw", not overlay))
                                fps = min(15.0, float(data.get("fps", 15.0)))
                                with self._config_lock:
                                    if enabled:
                                        self._live_stream_prefs[cam_id] = {
                                            "enabled": True,
                                            "overlay": overlay,
                                            "raw": raw_mode,
                                            "fps": fps,
                                        }
                                        self._live_force_push.add(cam_id)
                                    else:
                                        self._live_stream_prefs.pop(cam_id, None)
                                        self._live_force_push.discard(cam_id)
                                logger.info(
                                    "Live stream camera %d -> enabled=%s overlay=%s raw=%s fps=%.1f",
                                    cam_id,
                                    enabled,
                                    overlay,
                                    raw_mode,
                                    fps,
                                )
                            elif msg_type == "reload_action_model":
                                with self._config_lock:
                                    analyzers = list(self.analyzers.values())
                                for analyzer in analyzers:
                                    await asyncio.to_thread(analyzer.reload_action_model)
                                logger.info(
                                    "Hot-reloaded action_classifier.onnx across %d analyzer(s).",
                                    len(analyzers),
                                )
                            elif msg_type == "reload_employees":
                                await asyncio.to_thread(self.fetch_and_apply_employees)
                            elif msg_type == "assign_track":
                                a_cam_id = int(data["camera_id"])
                                a_track_id = int(data["track_id"])
                                a_emp_id = int(data["employee_id"])
                                with self._config_lock:
                                    a_stream = self.streams.get(a_cam_id)
                                    a_analyzer = self.analyzers.get(a_cam_id)
                                    a_matcher = self.face_matchers.get(a_cam_id)
                                if a_matcher is not None:
                                    a_frame = a_stream.get_latest_frame()[0] if a_stream is not None else None
                                    a_bbox = None
                                    a_kps = None
                                    if a_analyzer is not None:
                                        for p_item in list(a_analyzer.last_overlay_persons):
                                            if int(p_item["tid"]) == a_track_id:
                                                a_bbox = tuple(p_item["bbox_norm"])
                                                a_kps = p_item.get("kps_norm")
                                                break
                                    assigned = await asyncio.to_thread(
                                        a_matcher.assign_track_to_employee,
                                        a_track_id,
                                        a_emp_id,
                                        a_frame,
                                        a_bbox,
                                        a_kps,
                                        time.monotonic(),
                                    )
                                    if assigned is not None:
                                        self.identity_store.manual_assign(
                                            camera_id=a_cam_id,
                                            track_id=a_track_id,
                                            employee_id=assigned["employee_id"],
                                            name=assigned["name"],
                                            role=assigned["role"],
                                            confidence=assigned["confidence"],
                                            now=time.monotonic(),
                                        )
                                        # Share newly linked body/torso vectors immediately to all peer cameras!
                                        manual_dirty = a_matcher.pop_dirty_daily_caches()
                                        if manual_dirty:
                                            self._sync_daily_caches_async(manual_dirty)
                                            with self._config_lock:
                                                peer_ms = [fm_p for pcid, fm_p in self.face_matchers.items() if pcid != a_cam_id]
                                            for pfm in peer_ms:
                                                try:
                                                    pfm.ingest_peer_daily_caches(manual_dirty)
                                                except Exception:
                                                    pass
                                        if a_analyzer is not None:
                                            with a_analyzer._overlay_lock:
                                                for p_item in a_analyzer.last_overlay_persons:
                                                    if int(p_item["tid"]) == a_track_id:
                                                        p_item["employee_id"] = assigned["employee_id"]
                                                        p_item["employee_name"] = assigned["name"]
                                                        p_item["employee_role"] = assigned["role"]
                                                        p_item["id_reason"] = ""
                                                        p_item["unknown_cluster_id"] = ""
                                                    elif p_item.get("employee_id") == a_emp_id:
                                                        p_item["employee_id"] = None
                                                        p_item["employee_name"] = None
                                                        p_item["employee_role"] = None
                            elif msg_type == "reset_zone_hold":
                                zid = int(data["zone_id"])
                                cooldown = float(data.get("cooldown_seconds", 5.0))
                                with self._config_lock:
                                    analyzers = list(self.analyzers.values())
                                for analyzer in analyzers:
                                    analyzer.apply_attend_cooldown(zid, cooldown_seconds=cooldown)

                    sender_task = asyncio.create_task(_sender())
                    live_sender_task = asyncio.create_task(_live_sender())
                    receiver_task = asyncio.create_task(_receiver())
                    done, pending = await asyncio.wait(
                        {sender_task, live_sender_task, receiver_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    for task in done:
                        exc = task.exception()
                        if exc:
                            raise exc
            except Exception as exc:
                with self._config_lock:
                    self._live_stream_prefs.clear()
                if self._stop_event.is_set():
                    break
                logger.warning("Backend WS disconnected (%s). Retrying in %.1fs...", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(15.0, backoff * 2.0)

    def run(self) -> None:
        _set_windows_stay_awake(True)
        # Wait for backend initial config before starting inference
        while not self._stop_event.is_set():
            if self.fetch_and_apply_config():
                break
            logger.info("Waiting for backend API at %s...", self.cfg.backend_url)
            time.sleep(2.0)

        if self._stop_event.is_set():
            return

        worker = threading.Thread(
            target=self._inference_worker,
            name="vision-inference-worker",
            daemon=True,
        )
        worker.start()

        live_worker = threading.Thread(
            target=self._live_stream_worker,
            name="vision-live-stream-worker",
            daemon=True,
        )
        live_worker.start()

        try:
            asyncio.run(self._ws_client_loop())
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._stop_event.set()
        _set_windows_stay_awake(False)
        for stream in list(self.streams.values()):
            stream.stop()
        self._face_executor.shutdown(wait=False)
        self._object_executor.shutdown(wait=False)
        self._vlm_executor.shutdown(wait=False)
        self._clutter_executor.shutdown(wait=False)
        logger.info("Vision Engine shut down cleanly.")


def _set_windows_stay_awake(enable: bool = True) -> None:
    """Keep Windows system & network adapter awake (no Modern Standby/Idle Wi-Fi sleep) without admin rights."""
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


def _configure_safe_process_priority() -> None:
    """Keep Windows Desktop compositor (dwm.exe) & UI flicker-free by lowering AI worker priority."""
    try:
        if os.name == "nt":
            import psutil

            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def main() -> None:
    _configure_safe_process_priority()
    service = VisionEngineService()

    def _handle_sig(*_):
        service.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    service.run()


if __name__ == "__main__":
    main()
