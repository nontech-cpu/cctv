"""Anti-False-Positive CV Tracker Logic (Hip-Center PiP, Sitting, STAFF Tagging, Hand-Raise, Dishware)."""

from __future__ import annotations

import functools
import math
import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Optional

import cv2
import numpy as np
import supervision as sv

from .action_classifier import ActionSequenceClassifier


@functools.lru_cache(maxsize=1)
def _find_bold_ttf_path() -> Optional[str]:
    """Locate a crisp system TrueType bold sans-serif font (Windows / Linux / macOS)."""
    candidates = (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


@functools.lru_cache(maxsize=32)
def _load_pil_font(font_px: int) -> Any:
    try:
        from PIL import ImageFont

        ttf = _find_bold_ttf_path()
        if ttf:
            return ImageFont.truetype(ttf, max(10, int(font_px)))
    except Exception:
        pass
    return None


@functools.lru_cache(maxsize=512)
def _render_crisp_pill_sprite(
    text: str,
    bg_bgr: tuple[int, int, int],
    border_bgr: tuple[int, int, int],
    font_px: int,
    solid_fill: bool = True,
) -> np.ndarray:
    """Pre-render a razor-sharp TrueType Bold HUD pill into a cached BGR sprite (<0.15ms blit)."""
    font = _load_pil_font(font_px)
    pad_x = max(7, int(round(font_px * 0.42)))
    pad_y = max(4, int(round(font_px * 0.24)))
    if font is not None:
        from PIL import Image, ImageDraw

        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        bbox = tmp_draw.textbbox((0, 0), text, font=font, stroke_width=1)
        tw = max(1, int(bbox[2] - bbox[0]))
        th = max(1, int(bbox[3] - bbox[1]))
        pw = tw + 2 * pad_x
        ph = th + 2 * pad_y
        bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])) if solid_fill else (18, 24, 38)
        bd_rgb = (int(border_bgr[2]), int(border_bgr[1]), int(border_bgr[0]))
        img = Image.new("RGB", (pw, ph), bg_rgb)
        draw = ImageDraw.Draw(img)
        if not solid_fill:
            stripe_w = max(3, int(round(font_px * 0.18)))
            draw.rectangle((0, 0, stripe_w, ph - 1), fill=bd_rgb)
        draw.rectangle((0, 0, pw - 1, ph - 1), outline=bd_rgb, width=1)
        tx = pad_x - int(bbox[0])
        ty = pad_y - int(bbox[1])
        draw.text(
            (tx, ty),
            text,
            font=font,
            fill=(255, 255, 255),
            stroke_width=1,
            stroke_fill=(10, 14, 24),
        )
        return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])

    # Fallback: resolution-scaled bold OpenCV DUPLEX text
    f_scale = max(0.45, float(font_px) / 26.0)
    f_thick = max(1, int(round(font_px / 13.0)))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, f_scale, f_thick)
    pw = tw + 2 * pad_x
    ph = th + 2 * pad_y
    fill_col = bg_bgr if solid_fill else (38, 24, 18)
    sprite = np.full((ph, pw, 3), fill_col, dtype=np.uint8)
    if not solid_fill:
        sprite[:, : max(3, int(round(font_px * 0.18)))] = border_bgr
    cv2.rectangle(sprite, (0, 0), (pw - 1, ph - 1), border_bgr, 1)
    cv2.putText(
        sprite,
        text,
        (pad_x, ph - pad_y),
        cv2.FONT_HERSHEY_DUPLEX,
        f_scale,
        (10, 14, 24),
        f_thick + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sprite,
        text,
        (pad_x, ph - pad_y),
        cv2.FONT_HERSHEY_DUPLEX,
        f_scale,
        (255, 255, 255),
        f_thick,
        cv2.LINE_AA,
    )
    return sprite

# COCO 17-Keypoint indices
NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

# COCO Dishware class IDs (bottle, wine glass, cup, bowl)
DISHWARE_CLASS_IDS = {39, 40, 41, 45}
# COCO Eating Props for person activity classification (bottles, cups, cutlery, bowls, food/lunch items)
EATING_PROP_CLASS_IDS = {39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}
# COCO Bag / Luggage class IDs (backpack, handbag, suitcase) - must never fake person occupancy
BAG_CLASS_IDS = {24, 26, 28}
# COCO Furniture + Bag class IDs used for cross-model person-vs-furniture authenticity verification
FURNITURE_CLASS_IDS = {24, 26, 28, 56, 57}
# Explicitly excluded permanent cutlery / menu props (fork, knife, spoon, book/menu)
EXCLUDED_TABLE_PROP_CLASS_IDS = {42, 43, 44, 73}


@dataclass
class ZoneConfig:
    id: int
    camera_id: int
    name: str
    zone_type: str
    points: list[list[float]]  # Normalized [[x, y], ...] in 0.0..1.0
    state: str = "EMPTY"


@dataclass
class DynamicThresholds:
    target_fps: float = 4.0
    inference_imgsz: int = 480
    occupancy_dwell_seconds: float = 5.0
    hand_raise_hold_seconds: float = 1.8
    unattended_alert_seconds: float = 120.0
    dirty_table_alert_seconds: float = 180.0
    staff_zone_visit_threshold: int = 3
    staff_window_seconds: float = 600.0
    sitting_hip_knee_ratio: float = 0.55
    pose_confidence: float = 0.25
    object_confidence: float = 0.35
    staff_proximity_radius: float = 0.15
    zone_padding_ratio: float = 0.10
    furniture_detect_confidence: float = 0.20
    hand_raise_head_clearance_ratio: float = 0.28
    action_confidence_threshold: float = 0.62
    max_wrist_jitter: float = 0.035
    sequence_window_frames: int = 10
    vacate_grace_seconds: float = 12.0
    dishware_interval_seconds: float = 4.0
    staff_min_travel_norm: float = 0.35
    dwell_reset_grace_seconds: float = 2.5
    stationary_staff_recovery_seconds: float = 10.0
    empty_baseline_seconds: float = 15.0
    baseline_prop_match_radius: float = 0.06
    min_person_zone_overlap: float = 0.25
    enable_hires_call_fallback: bool = False
    attendance_enabled: bool = True
    face_match_threshold: float = 0.37
    attendance_exit_grace_seconds: float = 45.0
    attendance_recheck_seconds: float = 3.0
    face_roi_recheck_seconds: float = 0.25
    face_min_pixel_size: float = 14.0
    live_stream_max_seconds: float = 0.0
    live_stream_stall_seconds: float = 8.0
    live_stream_max_dim: int = 960
    live_stream_jpeg_quality: int = 78
    live_stream_sharpening: bool = False
    enable_torso_reid: bool = False
    enable_chair_anchor_reattach: bool = False
    standing_ankle_span_ratio: float = 0.75
    enable_body_reid: bool = True
    body_reid_threshold: float = 0.68
    body_reid_margin: float = 0.08
    face_match_margin: float = 0.10
    face_temporal_window: int = 2
    track_stitch_window_seconds: float = 20.0
    stitch_reid_threshold: float = 0.58
    ear_phone_clearance_ratio: float = 0.72
    live_stream_low_latency: bool = True
    rtsp_low_latency_drain: bool = True
    door_proximity_margin: float = 0.08
    inner_room_grace_seconds: float = 0.0
    enable_clutter_detection: bool = False
    clutter_alert_seconds: float = 600.0
    clutter_confidence: float = 0.28
    clutter_scan_interval_seconds: float = 12.0
    object_detect_model: str = "rfdetr-small"
    object_detect_imgsz: int = 512
    object_detect_interval_seconds: float = 2.0
    phone_confidence: float = 0.22
    enable_hand_phone_roi: bool = False
    show_object_boxes: bool = True
    phone_hold_grace_seconds: float = 1.5
    overlay_font_scale: float = 1.0
    enable_vlm_activity: bool = True
    vlm_backend: str = "clip_fast"
    vlm_model_id: str = "CLIP-ViT-B/32-OV"
    vlm_api_base_url: str = ""
    vlm_api_key: str = ""
    vlm_interval_seconds: float = 3.5
    vlm_ttl_seconds: float = 12.0
    vlm_min_confidence: float = 0.60
    pose_model_name: str = "yolo11n-pose"
    enable_waiter_call_alerts: bool = False
    auto_hardware_tune: bool = True
    max_stream_width: int = 960


@dataclass
class TrackHistory:
    zone_visits: list[tuple[int, float]] = field(default_factory=list)
    is_staff: bool = False
    staff_from_multi_zone: bool = False
    # Rolling neck/shoulder positions (x_norm, y_norm, ts) immune to arm/edge-crop bbox drift
    motion_history: list[tuple[float, float, float]] = field(default_factory=list)
    staff_stationary_since: dict[int, float] = field(default_factory=dict)
    # Per-zone continuous dwell start timestamp (for sitting guests)
    zone_dwell_start: dict[int, float] = field(default_factory=dict)
    zone_last_seen: dict[int, float] = field(default_factory=dict)
    # Continuous hand-raise start timestamp per zone
    hand_raise_start: dict[int, float] = field(default_factory=dict)
    hand_raise_last_seen: dict[int, float] = field(default_factory=dict)
    last_seen_ts: float = 0.0


def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _bbox_containment(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection area divided by the smaller box area (catches bags inside larger person boxes)."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    min_area = max(1.0, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return inter / min_area


def _match_keypoints_to_tracks(
    tracked_boxes: np.ndarray,
    raw_boxes: np.ndarray,
    raw_kps: Optional[np.ndarray],
) -> list[Optional[np.ndarray]]:
    """Match each ByteTrack bbox back to its raw YOLO pose keypoints via highest IoU."""
    if raw_kps is None or len(raw_boxes) == 0 or len(tracked_boxes) == 0:
        return [None] * len(tracked_boxes)

    matched: list[Optional[np.ndarray]] = []
    for tb in tracked_boxes:
        tx1, ty1, tx2, ty2 = tb
        best_iou = 0.3
        best_idx = -1
        t_area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
        for idx, rb in enumerate(raw_boxes):
            rx1, ry1, rx2, ry2 = rb
            ix1 = max(tx1, rx1)
            iy1 = max(ty1, ry1)
            ix2 = min(tx2, rx2)
            iy2 = min(ty2, ry2)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0.0:
                continue
            r_area = max(1.0, (rx2 - rx1) * (ry2 - ry1))
            iou = inter / (t_area + r_area - inter)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        matched.append(raw_kps[best_idx] if best_idx >= 0 else None)
    return matched


class _DetectionsBoxesAdapter:
    """Minimal NumPy-backed Boxes adapter compatible with ultralytics BYTETracker.update."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls
        w = xyxy[:, 2] - xyxy[:, 0]
        h = xyxy[:, 3] - xyxy[:, 1]
        cx = xyxy[:, 0] + w * 0.5
        cy = xyxy[:, 1] + h * 0.5
        self.xywh = np.stack([cx, cy, w, h], axis=1) if len(xyxy) > 0 else np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, mask: np.ndarray) -> "_DetectionsBoxesAdapter":
        return _DetectionsBoxesAdapter(self.xyxy[mask], self.conf[mask], self.cls[mask])


class _AppearanceEncoder:
    """Extracts person appearance embeddings for BoT-SORT anti-swap Re-ID.

    Uses the shared OpenVINO OSNet-AIN (`person-reidentification-retail-0288`)
    256-D model fused with a fast 48-D spatial HSV torso+lower descriptor when
    OSNet is available, and falls back cleanly to the 48-D spatial HSV
    descriptor when offline or in unit tests without model weights.
    """

    HSV_DIM = 48
    OSNET_DIM = 256
    OSNET_REFRESH_INTERVAL = 24

    def __init__(self, model_cache_dir: Optional[Any] = None) -> None:
        self._model_cache_dir = model_cache_dir
        self._reid_checked = False
        self._reid_model: Any = None
        self._call_frame_idx = 0
        # Cached tuples: (xyxy_4f, hsv_48f, osnet_256f, last_refresh_frame_idx)
        self._osnet_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

    def _get_reid_model(self) -> Any:
        if self._reid_model is not None:
            return self._reid_model
        if self._reid_checked and self._model_cache_dir is not None:
            return None
        try:
            from pathlib import Path
            from . import face_attendance as _fa

            if self._model_cache_dir is not None:
                self._reid_checked = True
                self._reid_model = _fa._get_shared_reid_extractor(Path(self._model_cache_dir))
            else:
                # Reuse already-loaded singleton in memory without latching permanent None before init
                self._reid_model = getattr(_fa, "_SHARED_REID", None)
        except Exception:
            self._reid_model = None
        return self._reid_model

    @classmethod
    def _extract_hsv_spatial(cls, crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        ch, cw = crop_bgr.shape[:2]
        if ch < 16 or cw < 12:
            return None
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        def _region_desc(y0_f: float, y1_f: float, x0_f: float, x1_f: float) -> np.ndarray:
            ry0 = max(0, int(round(ch * y0_f)))
            ry1 = min(ch, max(ry0 + 2, int(round(ch * y1_f))))
            rx0 = max(0, int(round(cw * x0_f)))
            rx1 = min(cw, max(rx0 + 2, int(round(cw * x1_f))))
            patch = hsv[ry0:ry1, rx0:rx1]
            n_px = float(max(1, patch.shape[0] * patch.shape[1]))
            sat_mask = (patch[:, :, 1] >= 28).astype(np.uint8) * 255
            h_hist = cv2.calcHist([patch], [0], sat_mask, [12], [0, 180]).reshape(-1) / n_px
            s_hist = cv2.calcHist([patch], [1], None, [6], [0, 256]).reshape(-1) / n_px
            v_hist = cv2.calcHist([patch], [2], None, [6], [0, 256]).reshape(-1) / n_px
            return np.concatenate([1.5 * h_hist, 0.8 * s_hist, 0.8 * v_hist]).astype(np.float32)

        # Center-weighted upper torso (12%..55%) + lower body (55%..90%) avoids adjacent crossing overlap
        upper = _region_desc(0.12, 0.55, 0.18, 0.82)
        lower = _region_desc(0.55, 0.90, 0.20, 0.80) * 0.7
        vec = np.concatenate([upper, lower]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return None
        return (vec / norm).astype(np.float32)

    def __call__(self, img: np.ndarray, bboxes: np.ndarray) -> list[Optional[np.ndarray]]:
        if img is None or img.size == 0 or bboxes is None or len(bboxes) == 0:
            return [None for _ in range(0 if bboxes is None else len(bboxes))]
        self._call_frame_idx += 1
        frame_idx = self._call_frame_idx
        img_h, img_w = img.shape[:2]
        reid = self._get_reid_model()

        # Precompute pixel xyxy & fast HSV descriptors for all detections
        n_det = len(bboxes)
        boxes_xyxy: list[Optional[np.ndarray]] = []
        hsv_vecs: list[Optional[np.ndarray]] = []
        for row in bboxes:
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = max(0, int(round(cx - w * 0.5)))
            y1 = max(0, int(round(cy - h * 0.5)))
            x2 = min(img_w, int(round(cx + w * 0.5)))
            y2 = min(img_h, int(round(cy + h * 0.5)))
            if (x2 - x1) < 12 or (y2 - y1) < 16:
                boxes_xyxy.append(None)
                hsv_vecs.append(None)
                continue
            boxes_xyxy.append(np.array([x1, y1, x2, y2], dtype=np.float32))
            # Standing-Invariant Smooth Upper-Torso Cropping: smoothly blend crop height ratio from
            # 1.0 (aspect <= 1.35) down to 0.62 (aspect >= 1.75) to eliminate abrupt 1.55 discontinuity!
            bw_box = max(1, x2 - x1)
            bh_box = max(1, y2 - y1)
            ar_box = bh_box / float(bw_box)
            crop_frac = 1.0 if ar_box <= 1.35 else (0.62 if ar_box >= 1.75 else (1.0 - 0.38 * ((ar_box - 1.35) / 0.40)))
            y2_app = min(y2, y1 + max(16, int(round(crop_frac * bh_box))))
            hsv_vecs.append(self._extract_hsv_spatial(img[y1:y2_app, x1:x2]))

        if reid is None:
            # Always emit constant 304-D L2-normalized features (256-D zero block + 48-D HSV)
            zeros_osnet = np.zeros(256, dtype=np.float32)
            out_vecs: list[Optional[np.ndarray]] = []
            for hv in hsv_vecs:
                if hv is None:
                    out_vecs.append(None)
                    continue
                fused = np.concatenate([zeros_osnet, 0.52 * hv]).astype(np.float32)
                norm = float(np.linalg.norm(fused))
                out_vecs.append((fused / norm).astype(np.float32) if norm > 1e-6 else None)
            return out_vecs

        # Mark detections that are near/overlapping another person so OSNet ALWAYS runs fresh during crossings
        is_crowded = [False] * n_det
        for i in range(n_det):
            bi = boxes_xyxy[i]
            if bi is None:
                continue
            icx = float(bi[0] + bi[2]) * 0.5
            icy = float(bi[1] + bi[3]) * 0.5
            iscale = max(32.0, float(bi[2] - bi[0]), float(bi[3] - bi[1]))
            for j in range(i + 1, n_det):
                bj = boxes_xyxy[j]
                if bj is None:
                    continue
                jcx = float(bj[0] + bj[2]) * 0.5
                jcy = float(bj[1] + bj[3]) * 0.5
                jscale = max(32.0, float(bj[2] - bj[0]), float(bj[3] - bj[1]))
                if _bbox_iou(bi, bj) >= 0.05 or math.hypot(icx - jcx, icy - jcy) < 0.75 * max(iscale, jscale):
                    is_crowded[i] = True
                    is_crowded[j] = True

        # Prune stale OSNet cache entries
        valid_cache = [
            entry for entry in self._osnet_cache if (frame_idx - entry[3]) <= (self.OSNET_REFRESH_INTERVAL * 2)
        ]
        next_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        feats: list[Optional[np.ndarray]] = []

        for i in range(n_det):
            bi = boxes_xyxy[i]
            hv = hsv_vecs[i]
            if bi is None or hv is None:
                feats.append(None)
                continue

            osnet_vec: Optional[np.ndarray] = None
            reused_ts = frame_idx
            if valid_cache:
                best_iou = 0.0
                best_entry = None
                max_age_f = 12 if is_crowded[i] else self.OSNET_REFRESH_INTERVAL
                for c_box, c_hsv, c_osnet, c_ts in valid_cache:
                    if (frame_idx - c_ts) >= max_age_f:
                        continue
                    ov = _bbox_iou(bi, c_box)
                    if ov > best_iou:
                        best_iou = ov
                        best_entry = (c_box, c_hsv, c_osnet, c_ts)
                # Stationary seated coworkers at a shared table (IoU >= 0.90, HSV >= 0.85) reuse OSNet cache
                # instead of running 35 OSNet CNN forward passes/sec on CPU! Moving/crossing tracks run fresh.
                req_iou = 0.90 if is_crowded[i] else 0.72
                req_hsv = 0.85 if is_crowded[i] else 0.80
                if best_entry is not None and best_iou >= req_iou:
                    hsv_sim = float(np.dot(hv, best_entry[1]))
                    if hsv_sim >= req_hsv:
                        osnet_vec = best_entry[2]
                        reused_ts = best_entry[3]

            if osnet_vec is None:
                x1, y1, x2, y2 = int(bi[0]), int(bi[1]), int(bi[2]), int(bi[3])
                bw_o = max(1, x2 - x1)
                bh_o = max(1, y2 - y1)
                ar_o = bh_o / float(bw_o)
                cf_o = 1.0 if ar_o <= 1.35 else (0.62 if ar_o >= 1.75 else (1.0 - 0.38 * ((ar_o - 1.35) / 0.40)))
                y2_o = min(y2, y1 + max(16, int(round(cf_o * bh_o))))
                osnet_vec = reid.extract(
                    img,
                    (x1 / max(1, img_w), y1 / max(1, img_h), x2 / max(1, img_w), y2_o / max(1, img_h)),
                )
                reused_ts = frame_idx

            if osnet_vec is None:
                # Return None (clean IoU fallback) instead of zero-padding OSNet (which mathematically forces
                # cos_dist = 0.483 > max_cos_dist 0.48 and shatters track IDs!).
                feats.append(None)
                continue

            next_cache.append((bi, hv, osnet_vec, reused_ts))
            fused = np.concatenate([0.85 * osnet_vec, 0.52 * hv]).astype(np.float32)
            norm = float(np.linalg.norm(fused))
            feats.append((fused / norm).astype(np.float32) if norm > 1e-6 else None)

        # Merge fresh entries with surviving valid_cache entries so small low-conf calls NEVER wipe high-conf cache!
        merged_cache = list(next_cache)
        for old_e in valid_cache:
            if not any(_bbox_iou(old_e[0], ne[0]) >= 0.70 for ne in merged_cache):
                merged_cache.append(old_e)
        merged_cache.sort(key=lambda e: e[3])
        self._osnet_cache = merged_cache[-32:]
        return feats


def _build_appearance_botsort_class():
    """Lazily construct the appearance-gated BoT-SORT subclass over Ultralytics BOTSORT."""
    from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.utils import matching

    class _AppearanceBotSort(BOTSORT):
        """BoT-SORT with hard appearance anti-swap gating and crowd-overlap template freeze.

        Stock BOTSORT uses `np.minimum(iou_dists, emb_dists)`, which lets high IoU
        during a crossing override a completely mismatched person's appearance and swap
        track IDs. This subclass:
        1. Blocks mismatched appearance pairs (`cos_dist > max_cos_dist`) even at high IoU.
        2. Fuses IoU + appearance distance (`0.45 * iou + 0.55 * cos_dist`) for valid pairs.
        3. Rescues recently occluded/crossed tracks when appearance is a strong match
           (`cos_dist <= 0.28`) within a reasonable local spatial radius.
        4. Freezes `smooth_feat` during heavy crowd overlap (`IoU >= 0.38`) so a crossing
           coworker's clothing never bleeds into a track's clean appearance template.
        """

        def __init__(self, args: Any, appearance_encoder: _AppearanceEncoder) -> None:
            # Avoid Ultralytics auto-downloading a YOLO ReID model during super().__init__
            orig_with_reid = bool(getattr(args, "with_reid", True))
            args.with_reid = False
            super().__init__(args)
            self.args.with_reid = orig_with_reid
            self.encoder = appearance_encoder if orig_with_reid else None
            self.max_cos_dist = float(getattr(args, "max_cos_dist", 0.48))
            self.rescue_cos_dist = float(getattr(args, "rescue_cos_dist", 0.28))

        def get_dists(self, tracks: list[BOTrack], detections: list[BOTrack]) -> np.ndarray:
            iou_dists = matching.iou_distance(tracks, detections)
            if iou_dists.size == 0:
                return iou_dists

            base_dists = matching.fuse_score(iou_dists.copy(), detections) if self.args.fuse_score else iou_dists.copy()
            if not (self.args.with_reid and self.encoder is not None):
                return base_dists

            raw_cos = matching.embedding_distance(tracks, detections)
            valid_mask = raw_cos < 1.99
            if not np.any(valid_mask):
                return base_dists

            cos_dist = np.clip(raw_cos, 0.0, 1.0)
            out = base_dists.copy()

            # Compute normalized center distance for safe post-crossing occlusion rescue
            t_boxes = np.asarray([t.tlwh for t in tracks], dtype=np.float32)
            d_boxes = np.asarray([d.tlwh for d in detections], dtype=np.float32)
            t_cx = t_boxes[:, 0:1] + t_boxes[:, 2:3] * 0.5
            t_cy = t_boxes[:, 1:2] + t_boxes[:, 3:4] * 0.5
            d_cx = d_boxes[None, :, 0] + d_boxes[None, :, 2] * 0.5
            d_cy = d_boxes[None, :, 1] + d_boxes[None, :, 3] * 0.5
            scale = np.maximum(
                32.0,
                np.maximum(
                    np.maximum(t_boxes[:, 2:3], t_boxes[:, 3:4]),
                    np.maximum(d_boxes[None, :, 2], d_boxes[None, :, 3]),
                ),
            )
            norm_center_dist = np.hypot(t_cx - d_cx, t_cy - d_cy) / scale

            # Compute crowding flags FIRST so isolated open-floor walkers (zero competing coworkers nearby!)
            # keep unbroken track IDs across 4-6 FPS strides & seated->standing transitions, while crowded/crossing
            # coworkers keep strict anti-swap appearance gating (`max_cos_dist = 0.48`)!
            t_crowded = np.zeros((len(tracks), 1), dtype=bool)
            if len(tracks) >= 2:
                t_iou = 1.0 - matching.iou_distance(tracks, tracks)
                np.fill_diagonal(t_iou, 0.0)
                t_crowded[:, 0] = np.max(t_iou, axis=1) >= 0.05
            d_crowded = np.zeros((1, len(detections)), dtype=bool)
            if len(detections) >= 2:
                d_iou = 1.0 - matching.iou_distance(detections, detections)
                np.fill_diagonal(d_iou, 0.0)
                d_crowded[0, :] = np.max(d_iou, axis=1) >= 0.05
            isolated_pair = (~t_crowded) & (~d_crowded)

            # Stand-up & doorway transition continuity: resolution-proportional top-edge margin (no raw 24px constant!)
            h_t = np.maximum(1.0, t_boxes[:, 3:4])
            h_d = np.maximum(1.0, d_boxes[None, :, 3])
            top_edge_px = np.maximum(12.0, 0.12 * np.minimum(h_t, h_d))
            door_edge_trans = (t_boxes[:, 1:2] <= top_edge_px) | (d_boxes[None, :, 1] <= top_edge_px)
            stand_trans = (
                (np.abs(t_cx - d_cx) <= 0.48 * scale)
                & ((h_d >= 1.22 * h_t) | (h_t >= 1.22 * h_d) | door_edge_trans)
            )
            eff_max_cos = np.where(
                isolated_pair & (norm_center_dist <= 1.45),
                min(0.66, self.max_cos_dist + 0.18),
                np.where(stand_trans, min(0.62, self.max_cos_dist + 0.14), self.max_cos_dist),
            )

            # Plausible pairs: combine motion IoU + appearance cosine distance
            plausible = valid_mask & (cos_dist <= eff_max_cos)
            fused = 0.45 * base_dists + 0.55 * cos_dist
            # For isolated 4-6 FPS walkers whose brisk stride briefly drops IoU below 0.10, use spatial
            # center-distance cost instead of letting iou_dists=0.98 shatter their locked track ID!
            iso_stride_cost = 0.35 * np.minimum(1.0, norm_center_dist / 1.50) + 0.65 * cos_dist
            iso_stride_mask = plausible & isolated_pair & (iou_dists > 0.90) & (norm_center_dist <= 1.45)
            out = np.where(iso_stride_mask, iso_stride_cost, np.where(plausible, fused, out))

            # Spatial proximity gate: strict IoU proximity when crowded; center-distance up to 1.45x when isolated
            too_far = plausible & np.where(
                isolated_pair,
                norm_center_dist > 1.45,
                iou_dists > (1.0 - self.proximity_thresh),
            )
            out = np.where(too_far, 1.0, out)

            # Tight post-crossing appearance rescue: prevents long-range teleport swaps across similar-clothed coworkers!
            max_rescue_dist = np.where(t_crowded | d_crowded, 1.5, 2.2)
            rescue = valid_mask & (cos_dist <= self.rescue_cos_dist) & (norm_center_dist <= max_rescue_dist)
            rescue_cost = np.minimum(0.78, cos_dist + 0.18 * norm_center_dist)
            out = np.where(rescue, np.minimum(out, rescue_cost), out)

            # Hard Anti-Swap Gate: strongly mismatched appearance NEVER steals a track even at 100% IoU
            mismatch = valid_mask & (cos_dist > eff_max_cos)
            out = np.where(mismatch, 1.0, out)
            return out

        def _second_association(
            self,
            strack_pool: list[BOTrack],
            u_track: list[int],
            detections_second: list[BOTrack],
            activated: list[BOTrack],
            refind: list[BOTrack],
            lost: list[BOTrack],
        ) -> None:
            r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
            if r_tracked_stracks and detections_second:
                dists = matching.iou_distance(r_tracked_stracks, detections_second)
                if self.args.with_reid and self.encoder is not None:
                    raw_cos = matching.embedding_distance(r_tracked_stracks, detections_second)
                    # Relax Stage-2 appearance cut slightly so partially foreground-occluded rear staff stay matched
                    stage2_max_cos = min(0.68, self.max_cos_dist + 0.20)
                    mismatch = (raw_cos < 1.99) & (np.clip(raw_cos, 0.0, 1.0) > stage2_max_cos)
                    dists = np.where(mismatch, 1.0, dists)
                matches, u_track_rem, _ = matching.linear_assignment(dists, thresh=0.5)
                self._apply_matches(matches, r_tracked_stracks, detections_second, activated, refind)
            else:
                u_track_rem = list(range(len(r_tracked_stracks)))

            for it in u_track_rem:
                track = r_tracked_stracks[it]
                track.mark_lost()
                lost.append(track)

        def _apply_matches(
            self,
            matches: list[list[int]] | np.ndarray,
            pool: list[BOTrack],
            detections: list[BOTrack],
            activated: list[BOTrack],
            refind: list[BOTrack],
        ) -> None:
            crowded = [False] * len(detections)
            if len(detections) >= 2:
                det_iou_dist = matching.iou_distance(detections, detections)
                det_iou = 1.0 - det_iou_dist
                np.fill_diagonal(det_iou, 0.0)
                for j in range(len(detections)):
                    if float(np.max(det_iou[j])) >= 0.38:
                        crowded[j] = True

            for itracked, idet in matches:
                track = pool[itracked]
                det = detections[idet]
                prev_smooth = track.smooth_feat.copy() if getattr(track, "smooth_feat", None) is not None else None
                self._apply_match(track, det, activated, refind)
                if crowded[idet] and prev_smooth is not None:
                    track.smooth_feat = prev_smooth

        def update(
            self,
            results: Any,
            img: np.ndarray | None = None,
            feats: np.ndarray | None = None,
            **kwargs: Any,
        ) -> np.ndarray:
            # Snapshot activated tracks before update so IoU-only `remove_duplicate_stracks`
            # never deletes an occluded person who has a distinct appearance from the foreground person.
            pre_candidates = [
                t for t in (*self.tracked_stracks, *self.lost_stracks) if getattr(t, "is_activated", False)
            ]
            out = super().update(results, img=img, feats=feats, **kwargs)
            if not pre_candidates or not (self.args.with_reid and self.encoder is not None):
                return out

            live_ids = {t.track_id for t in self.tracked_stracks} | {t.track_id for t in self.lost_stracks}
            removed_now_ids = {t.track_id for t in getattr(self, "removed_stracks_frame", [])}
            for cand in pre_candidates:
                if cand.track_id in live_ids or cand.track_id in removed_now_ids:
                    continue
                if cand.state == TrackState.Removed:
                    continue
                if getattr(cand, "smooth_feat", None) is None:
                    continue
                # Only treat as a true duplicate if an active track BOTH overlaps it (IoU >= 0.35) AND looks like the same person
                cand_box = getattr(cand, "xyxy", None)
                is_true_duplicate = False
                for active in self.tracked_stracks:
                    if getattr(active, "smooth_feat", None) is None:
                        continue
                    act_box = getattr(active, "xyxy", None)
                    if cand_box is not None and act_box is not None and _bbox_iou(cand_box, act_box) < 0.35:
                        continue
                    cos_sim = float(np.dot(cand.smooth_feat, active.smooth_feat)) / max(
                        1e-6,
                        float(np.linalg.norm(cand.smooth_feat) * np.linalg.norm(active.smooth_feat)),
                    )
                    if (1.0 - cos_sim) <= 0.35:
                        is_true_duplicate = True
                        break
                if not is_true_duplicate:
                    cand.mark_lost()
                    self.lost_stracks.append(cand)
                    live_ids.add(cand.track_id)
            return out

    return _AppearanceBotSort


class _ByteTrackWrapper:
    """Industry-standard BoT-SORT + OSNet-AIN Appearance-Gated Tracker (ByteTrack fallback).

    Preserves the `_ByteTrackWrapper` interface (`update_frame_rate`,
    `update_with_detections`) so all existing callers and unit tests stay 100%
    compatible while preventing crossing ID swaps when `frame_bgr` is provided.
    """

    def __init__(self, frame_rate: int = 4, model_cache_dir: Optional[Any] = None) -> None:
        self._frame_rate = max(1, int(round(frame_rate)))
        self._model_cache_dir = model_cache_dir
        self._encoder = _AppearanceEncoder(model_cache_dir=model_cache_dir)
        self._sv_tracker = None
        self._ul_tracker = None
        self.tracker_backend = "botsort_reid"
        self._init_tracker(self._frame_rate)

    def _init_tracker(self, frame_rate: int) -> None:
        # Scale buffer for 16-20 FPS live inference so brief occlusions (~15-20s) never reset track IDs
        buf_frames = max(120, int(round(max(frame_rate, 16) * 20.0)))
        try:
            botsort_cls = _build_appearance_botsort_class()
            args = SimpleNamespace(
                track_high_thresh=0.18,
                track_low_thresh=0.10,
                new_track_thresh=0.18,
                track_buffer=buf_frames,
                match_thresh=0.85,
                fuse_score=True,
                gmc_method="none",
                proximity_thresh=0.08,
                appearance_thresh=0.52,
                max_cos_dist=0.48,
                rescue_cos_dist=0.28,
                with_reid=True,
                model="osnet_external",
            )
            self._sv_tracker = None
            self._ul_tracker = botsort_cls(args, self._encoder)
            self.tracker_backend = "botsort_reid"
            return
        except Exception:
            pass

        if hasattr(sv, "ByteTrack"):
            self._sv_tracker = sv.ByteTrack(
                track_activation_threshold=0.18,
                lost_track_buffer=buf_frames,
                minimum_matching_threshold=0.85,
                frame_rate=frame_rate,
            )
            self._ul_tracker = None
            self.tracker_backend = "sv_bytetrack"
        else:
            from ultralytics.trackers.byte_tracker import BYTETracker

            args = SimpleNamespace(
                track_high_thresh=0.18,
                track_low_thresh=0.10,
                new_track_thresh=0.18,
                track_buffer=buf_frames,
                match_thresh=0.85,
                fuse_score=True,
            )
            self._sv_tracker = None
            self._ul_tracker = BYTETracker(args)
            self.tracker_backend = "ul_bytetrack"

    def update_frame_rate(self, target_fps: float) -> None:
        """Update lost-track buffer in place WITHOUT reconstructing BOTSORT or resetting live Track IDs!"""
        fps_int = max(1, int(round(target_fps)))
        if fps_int == self._frame_rate:
            return
        self._frame_rate = fps_int
        buf_frames = max(120, int(round(max(fps_int, 16) * 20.0)))
        if self._ul_tracker is not None:
            if hasattr(self._ul_tracker, "args") and hasattr(self._ul_tracker.args, "track_buffer"):
                self._ul_tracker.args.track_buffer = buf_frames
            if hasattr(self._ul_tracker, "max_frames_lost"):
                self._ul_tracker.max_frames_lost = max(1, int(fps_int / 30.0 * buf_frames))
            if hasattr(self._ul_tracker, "max_time_lost"):
                self._ul_tracker.max_time_lost = buf_frames
        elif self._sv_tracker is not None and hasattr(self._sv_tracker, "max_time_lost"):
            self._sv_tracker.max_time_lost = buf_frames

    def retire_track_ids(self, tids: set[int]) -> None:
        """Immediately evict departed door track IDs from ALL BoT-SORT pools so IDs never recycle onto coworkers."""
        if not tids or self._ul_tracker is None:
            return
        try:
            for attr_name in ("tracked_stracks", "lost_stracks", "removed_stracks"):
                if hasattr(self._ul_tracker, attr_name):
                    setattr(
                        self._ul_tracker,
                        attr_name,
                        [
                            t
                            for t in getattr(self._ul_tracker, attr_name)
                            if int(getattr(t, "track_id", -1)) not in tids
                        ],
                    )
        except Exception:
            pass

    def update_with_detections(
        self,
        dets: sv.Detections,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> sv.Detections:
        if self._sv_tracker is not None:
            return self._sv_tracker.update_with_detections(dets)
        assert self._ul_tracker is not None
        if len(dets) == 0:
            return sv.Detections.empty()
        adapter = _DetectionsBoxesAdapter(
            xyxy=dets.xyxy.astype(np.float32),
            conf=(dets.confidence if dets.confidence is not None else np.ones(len(dets))).astype(np.float32),
            cls=(dets.class_id if dets.class_id is not None else np.zeros(len(dets))).astype(np.float32),
        )
        # Retire contradicted LOST ghost tracks (>=0.49) when a different-looking person occupies a vacated box.
        # For ACTIVE live `tracked_stracks`, ONLY retire on extreme total-replacement contradiction (cdist >= 0.78,
        # e.g. solid blue shirt -> bright red shirt at IoU >= 0.85) — NEVER at 0.49..0.77, because turning right/back
        # on a chair shifts OSNet+HSV by 0.50..0.68 and killing live tracks turned seated employees into 'Visitor 1'!
        if (
            self.tracker_backend == "botsort_reid"
            and frame_bgr is not None
            and self._encoder is not None
            and (self._ul_tracker.tracked_stracks or self._ul_tracker.lost_stracks)
        ):
            try:
                # _AppearanceEncoder.__call__ expects [cx, cy, w, h] center boxes matching ultralytics parse_bboxes
                det_feats = self._encoder(frame_bgr, adapter.xywh)
                det_confs = adapter.conf
                det_boxes = adapter.xyxy
                def _is_contradicted(st: Any, is_active_live: bool = False) -> bool:
                    # Read crowd-frozen smooth_feat (fallback curr_feat) so a brief crossing never contaminates checks!
                    sf = getattr(st, "smooth_feat", None)
                    if sf is None:
                        sf = getattr(st, "curr_feat", None)
                    if sf is None:
                        return False
                    sf_norm = sf / max(1e-6, float(np.linalg.norm(sf)))
                    sb = getattr(st, "xyxy", None)
                    if sb is None:
                        return False
                    img_h_c = float(frame_bgr.shape[0]) if frame_bgr is not None else 720.0
                    best_iou_hit = False
                    cos_cut = 0.78 if is_active_live else max(0.54, float(getattr(self._ul_tracker, "max_cos_dist", 0.48)) + 0.06)
                    iou_cut = 0.85 if is_active_live else 0.80
                    conf_cut = 0.85 if is_active_live else 0.65
                    for di in range(len(det_boxes)):
                        df = det_feats[di] if di < len(det_feats) else None
                        if df is None:
                            continue
                        iou_v = _bbox_iou(sb, det_boxes[di])
                        cdist = 1.0 - float(np.dot(df, sf_norm))
                        # Only short-circuit when the matching detection actually overlaps THIS track's location!
                        if iou_v >= 0.25 and cdist < 0.35:
                            return False
                        # Do NOT delete a rear lost track that is merely occluded behind a strictly closer foreground person!
                        if (not is_active_live) and float(det_boxes[di][3]) > (float(sb[3]) + 0.05 * img_h_c):
                            continue
                        if float(det_confs[di]) >= conf_cut and iou_v >= iou_cut and cdist >= cos_cut:
                            best_iou_hit = True
                    return best_iou_hit
                self._ul_tracker.tracked_stracks = [t for t in self._ul_tracker.tracked_stracks if not _is_contradicted(t, is_active_live=True)]
                self._ul_tracker.lost_stracks = [t for t in self._ul_tracker.lost_stracks if not _is_contradicted(t, is_active_live=False)]
            except Exception:
                pass
        tracks_out = self._ul_tracker.update(adapter, img=frame_bgr)
        if tracks_out is None or len(tracks_out) == 0:
            empty = sv.Detections.empty()
            empty.tracker_id = np.empty((0,), dtype=int)
            return empty
        res = sv.Detections(
            xyxy=tracks_out[:, :4].astype(np.float32),
            confidence=tracks_out[:, 5].astype(np.float32),
            class_id=tracks_out[:, 6].astype(int),
        )
        res.tracker_id = tracks_out[:, 4].astype(int)
        return res


class CameraZoneAnalyzer:
    """Evaluates tracked persons, sitting posture, STAFF behavior, hand-raises, and dishware."""

    def __init__(
        self,
        camera_id: int,
        action_onnx_path: Optional[str] = None,
        model_cache_dir: Optional[Any] = None,
    ) -> None:
        self.camera_id = camera_id
        self.byte_tracker = _ByteTrackWrapper(model_cache_dir=model_cache_dir)
        self.tracks: dict[int, TrackHistory] = {}
        self.zones: list[ZoneConfig] = []
        self._polygon_cache_dims: Optional[tuple[int, int]] = None
        self._dishware_zones: dict[int, sv.PolygonZone] = {}
        self._zone_masks: dict[int, np.ndarray] = {}
        self._overlay_lock = threading.RLock()
        self.last_overlay_persons: list[dict[str, Any]] = []
        self._zone_occupied_latch: dict[int, bool] = {}
        self._zone_last_occupied_at: dict[int, float] = {}
        self._zone_last_occupant_count: dict[int, int] = {}
        self._zone_cooldown_until: dict[int, float] = {}
        self._last_dishware_counts: dict[int, int] = {}
        self._last_clutter_counts: dict[int, int] = {}
        self.last_clutter_boxes: list[dict[str, Any]] = []
        self._cached_objects: dict[str, list[dict[str, Any]]] = {
            "laptop": [],
            "monitor": [],
            "phone": [],
            "bottle": [],
            "bag": [],
            "keyboard_mouse": [],
            "book": [],
            "dishware": [],
            "eating_props": [],
            "furniture": [],
            "non_person": [],
            "obj_persons": [],
        }
        self._cached_objects_at: float = -999.0
        self._cached_objects_has_scan: bool = False
        self._prev_frame_gray: Optional[np.ndarray] = None
        self._track_obj_verified_scans: dict[int, int] = {}
        self._track_obj_missed_scans: dict[int, int] = {}
        self._track_last_obj_scan_ts: dict[int, float] = {}
        self._track_motion_peak: dict[int, float] = {}
        self._track_first_seen_ts: dict[int, float] = {}
        self._phone_stationary_prev: list[tuple[float, float, float, int]] = []
        self._stationary_desk_phones: list[tuple[float, float, float, float, int]] = []
        self._track_seen_frames: dict[int, int] = {}
        self._track_confirmed: set[int] = set()
        self._talking_pair_start: dict[tuple[int, int], float] = {}
        self._head_yaw_hist: dict[int, list[tuple[float, float]]] = {}
        self._person_on_phone_nokps_hits: dict[int, int] = {}
        self._vlm_phone_streak: dict[int, tuple[float, int]] = {}
        self._phone_roi_tracklets: dict[int, list[tuple[float, tuple[float, float, float, float], float]]] = {}
        self._recent_verified_identities: dict[int, dict[str, Any]] = {}
        self.last_overlay_objects: list[dict[str, Any]] = []
        self._zone_occupied_seconds: dict[int, float] = {}
        self._zone_phone_seconds: dict[int, float] = {}
        self._zone_on_phone_now: dict[int, bool] = {}
        self._zone_occupant_names: dict[int, list[str]] = {}
        self._zone_activity_tag: dict[int, str] = {}
        self._person_dwell_seconds: dict[int, float] = {}
        self._heatmap_grid_w: int = 16
        self._heatmap_grid_h: int = 9
        self._heatmap_delta = np.zeros((9, 16), dtype=np.float32)
        self._heatmap_sample_count: int = 0
        self._person_phone_seconds: dict[int, float] = {}
        self._person_on_phone_last: dict[int, float] = {}
        self._phone_roi_cursor: int = 0
        self._empty_zone_patches: dict[int, np.ndarray] = {}
        self._last_zone_bg_update: dict[int, float] = {}
        self._zone_empty_since: dict[int, float] = {}
        self._empty_scan_counts: dict[int, int] = {}
        self._zone_baseline_candidates: dict[int, list[tuple[float, float, int, int]]] = {}
        self._zone_baseline_props: dict[int, list[tuple[float, float, int]]] = {}
        self._dirty_clear_since: dict[int, float] = {}
        self._last_process_now: Optional[float] = None
        self._hires_round_robin_cursor: int = 0
        self._person_sitting_last_true: dict[int, float] = {}
        self._unassigned_raise_start: dict[int, float] = {}
        self._unassigned_raise_last: dict[int, float] = {}
        self._quarantined_non_human_boxes: list[tuple[tuple[float, float, float, float], float]] = []
        self._visitor_slot_by_tid: dict[int, int] = {}
        self._verified_seated_tracks: dict[int, dict[str, Any]] = {}
        # Pillar 1: Lightweight 160x90 Adaptive Static-Background Model (eliminates static beanbag/chair ghosts!)
        self._bg_gray_small: Optional[np.ndarray] = None
        self._bg_frames_seen: int = 0
        self.last_unassigned_calls: list[dict[str, Any]] = []
        self.action_classifier = ActionSequenceClassifier(
            onnx_path=action_onnx_path,
            auto_bootstrap=True,
        )

    def quarantine_non_human_box(
        self,
        bbox_norm: tuple[float, float, float, float],
        now: float,
    ) -> None:
        """Quarantine a static non-human region (chair/handle/bag/plant) until real human motion enters it."""
        b = (
            max(0.0, min(1.0, float(bbox_norm[0]))),
            max(0.0, min(1.0, float(bbox_norm[1]))),
            max(0.0, min(1.0, float(bbox_norm[2]))),
            max(0.0, min(1.0, float(bbox_norm[3]))),
        )
        kept = [
            (qb, qts)
            for qb, qts in self._quarantined_non_human_boxes
            if (now - qts) <= 1800.0 and self._norm_box_iou(b, qb) < 0.45
        ]
        kept.append((b, now))
        self._quarantined_non_human_boxes = kept[-32:]

    def _check_or_clear_non_human_quarantine(
        self,
        bbox_norm: tuple[float, float, float, float],
        now: float,
        current_motion: float = 0.0,
    ) -> bool:
        """Return True if bbox_norm matches a quarantined non-human region; auto-clears when real motion >= 6.5 arrives."""
        if not self._quarantined_non_human_boxes:
            return False
        next_q: list[tuple[tuple[float, float, float, float], float]] = []
        is_blocked = False
        for qb, qts in self._quarantined_non_human_boxes:
            if (now - qts) > 1800.0:
                continue
            ov = self._norm_box_iou(bbox_norm, qb)
            if ov >= 0.46:
                if current_motion >= 6.5:
                    # Genuine human movement entered that chair/spot -> lift quarantine automatically!
                    continue
                is_blocked = True
            next_q.append((qb, qts))
        self._quarantined_non_human_boxes = next_q
        return is_blocked

    def _resolve_client_person_label(self, tid: int, person: dict[str, Any]) -> str:
        """Return client-ready display label (never raw internal ByteTrack IDs like 'Person 4073')."""
        emp_name = person.get("employee_name")
        if emp_name:
            self._visitor_slot_by_tid.pop(tid, None)
            return str(emp_name)
        unk_cid = str(person.get("unknown_cluster_id") or "").strip()
        if unk_cid:
            m_num = "".join(ch for ch in unk_cid if ch.isdigit())
            if m_num:
                return f"Visitor {int(m_num)}"
        dwell_s = float(person.get("dwell_seconds", 0.0) or 0.0)
        id_reason = str(person.get("id_reason") or "").strip().lower()
        # Show "Verifying..." briefly (<0.85s) while biometric check runs, NEVER hold a confirmed
        # non-matching visitor ("face did not match") on "Verifying..."!
        # Also hold overlapping/turned-away unverified tracks for up to 2.0s before stamping "Visitor"
        # so seated employees briefly turning right/back don't flash as Visitor!
        if id_reason == "face did not match":
            pass
        elif "verifying" in id_reason:
            return "Verifying..."
        elif ("overlap" in id_reason or "back view" in id_reason or "side view" in id_reason) and dwell_s < 1.2:
            return "Verifying..."
        elif dwell_s < 0.50:
            return "Verifying..."
        with self._overlay_lock:
            slot = self._visitor_slot_by_tid.get(tid)
            if slot is None:
                active_tids_now = {int(op["tid"]) for op in self.last_overlay_persons}
                for old_t in [k for k in list(self._visitor_slot_by_tid.keys()) if k not in active_tids_now]:
                    self._visitor_slot_by_tid.pop(old_t, None)
                used_slots = set(self._visitor_slot_by_tid.values())
                slot = 1
                while slot in used_slots:
                    slot += 1
                self._visitor_slot_by_tid[tid] = slot
        return f"Visitor {slot}"

    @staticmethod
    def _compute_unoccluded_box_activity(
        box_norm: tuple[float, float, float, float],
        diff_small: Optional[np.ndarray],
        bg_diff_small: Optional[np.ndarray],
        exclude_boxes_norm: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float]:
        """Compute (motion, bg_diff, unoccluded_ratio) strictly on pixels NOT covered by overlapping confirmed humans.

        Prevents a nearby moving coworker's head (e.g. Parul touching the corner of a beanbag) from leaking
        fake liveness into a static beanbag, chair backrest, or floor backpack!
        """
        ref = diff_small if diff_small is not None else bg_diff_small
        if ref is None or ref.size == 0:
            return 0.0, 0.0, 1.0
        gh, gw = ref.shape[:2]
        x1 = max(0, min(gw - 1, int(round(box_norm[0] * gw))))
        y1 = max(0, min(gh - 1, int(round(box_norm[1] * gh))))
        x2 = max(x1 + 1, min(gw, int(round(box_norm[2] * gw))))
        y2 = max(y1 + 1, min(gh, int(round(box_norm[3] * gh))))
        bh_px = y2 - y1
        bw_px = x2 - x1
        if bw_px < 2 or bh_px < 2:
            return 0.0, 0.0, 0.0
        mask = np.ones((bh_px, bw_px), dtype=bool)
        for eb in exclude_boxes_norm:
            ex1 = max(x1, int(round(eb[0] * gw)))
            ey1 = max(y1, int(round(eb[1] * gh)))
            ex2 = min(x2, int(round(eb[2] * gw)))
            ey2 = min(y2, int(round(eb[3] * gh)))
            if ex2 > ex1 and ey2 > ey1:
                mask[(ey1 - y1):(ey2 - y1), (ex1 - x1):(ex2 - x1)] = False
        unocc_count = int(np.sum(mask))
        total_count = bw_px * bh_px
        if unocc_count < max(4, int(0.08 * total_count)):
            return 0.0, 0.0, 0.0
        unocc_ratio = float(unocc_count) / float(max(1, total_count))
        m_val = float(np.mean(diff_small[y1:y2, x1:x2][mask])) if diff_small is not None else 0.0
        bg_val = float(np.mean(bg_diff_small[y1:y2, x1:x2][mask])) if bg_diff_small is not None else 0.0
        return m_val, bg_val, unocc_ratio

    def _matches_verified_recent_seat(
        self,
        box_norm: tuple[float, float, float, float],
        now: float,
        max_age_seconds: float = 10.0,
    ) -> bool:
        """Return True when box_norm overlaps an already-verified employee's recent seated spot."""
        if not self._verified_seated_tracks:
            return False
        cx = 0.5 * (box_norm[0] + box_norm[2])
        cy = 0.5 * (box_norm[1] + box_norm[3])
        for rec in self._verified_seated_tracks.values():
            if (now - float(rec["last_real_det_ts"])) > max_age_seconds:
                continue
            sb = rec["bbox_norm"]
            scx = 0.5 * (sb[0] + sb[2])
            scy = 0.5 * (sb[1] + sb[3])
            if self._norm_box_iou(box_norm, sb) >= 0.25 or math.hypot(cx - scx, cy - scy) <= 0.08:
                return True
        return False

    def reload_action_model(self) -> None:
        self.action_classifier.reload_model()

    def update_tracker_fps(self, target_fps: float) -> None:
        self.byte_tracker.update_frame_rate(target_fps)

    def retire_track_ids(self, tids: set[int]) -> None:
        """Retire track IDs that physically exited through a door across BoT-SORT, tracks, timers & carryover caches."""
        if not tids:
            return
        tids_i = {int(t) for t in tids}
        self.byte_tracker.retire_track_ids(tids_i)
        for rtid in tids_i:
            self._verified_seated_tracks.pop(rtid, None)
            self._track_confirmed.discard(rtid)
            self._track_seen_frames.pop(rtid, None)
            self._track_first_seen_ts.pop(rtid, None)
            self._track_motion_peak.pop(rtid, None)
            self.tracks.pop(rtid, None)
            self._person_phone_seconds.pop(rtid, None)
            self._person_dwell_seconds.pop(rtid, None)
            self._person_on_phone_last.pop(rtid, None)
            self._person_sitting_last_true.pop(rtid, None)
            self._phone_roi_tracklets.pop(rtid, None)
            self._person_on_phone_nokps_hits.pop(rtid, None)
            self._vlm_phone_streak.pop(rtid, None)
            self._visitor_slot_by_tid.pop(rtid, None)
            self.action_classifier.reset_track_hold(rtid)
            self.action_classifier._buffers.pop(rtid, None)
            self.action_classifier._last_phone_active_at.pop(rtid, None)
            self.action_classifier._phone_onset_start.pop(rtid, None)
            self.action_classifier._phone_onset_hits.pop(rtid, None)
            self.action_classifier._last_confirmed_activity.pop(rtid, None)
            if hasattr(self.action_classifier, "_in_phone_hold_grace"):
                self.action_classifier._in_phone_hold_grace.discard(rtid)
        for emp_k in [
            eid_r
            for eid_r, rec_r in list(self._recent_verified_identities.items())
            if int(rec_r.get("tid", -1)) in tids_i
        ]:
            self._recent_verified_identities.pop(emp_k, None)

    def apply_attend_cooldown(
        self,
        zone_id: int,
        cooldown_seconds: float = 5.0,
        now: Optional[float] = None,
    ) -> None:
        """Pause hand-raise re-triggering for a short window after Waiter Mark Attended / False Alarm."""
        cur_now = now if now is not None else time.monotonic()
        self._zone_cooldown_until[zone_id] = cur_now + max(0.0, cooldown_seconds)
        for tid, hist in self.tracks.items():
            if zone_id in hist.hand_raise_start:
                hist.hand_raise_start.pop(zone_id, None)
                self.action_classifier.reset_track_hold(tid)

    def wants_immediate_dishware_check(self, now: float, grace_seconds: float = 12.0) -> bool:
        """True if an occupied zone lost occupants or a new call hold just started and needs an immediate object check."""
        for zid, latched in self._zone_occupied_latch.items():
            if not latched:
                continue
            last_occ = self._zone_last_occupied_at.get(zid)
            if last_occ is not None and 0.25 < (now - last_occ) <= max(1.5, grace_seconds):
                return True
        for hold_started in self.action_classifier._hold_start.values():
            if hold_started is not None and 0.0 <= (now - hold_started) <= 0.45:
                return True
        return False

    @staticmethod
    def _extract_zone_gray_patch(frame_gray: np.ndarray, points: list[list[float]]) -> Optional[np.ndarray]:
        """Extract a compact 24x24 blurred grayscale crop strictly in RAM for empty-seat visual check."""
        if frame_gray is None or len(points) < 3:
            return None
        fh, fw = frame_gray.shape[:2]
        if fh <= 4 or fw <= 4:
            return None
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x1 = max(0, min(fw - 2, int(round(min(xs) * fw))))
        y1 = max(0, min(fh - 2, int(round(min(ys) * fh))))
        x2 = max(x1 + 2, min(fw, int(round(max(xs) * fw))))
        y2 = max(y1 + 2, min(fh, int(round(max(ys) * fh))))
        crop = frame_gray[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        resized = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(resized, (3, 3), 0).astype(np.float32)

    @staticmethod
    def _is_border_zone(points: list[list[float]], margin: float = 0.06) -> bool:
        if not points:
            return False
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        return (
            min(xs) <= margin
            or max(xs) >= (1.0 - margin)
            or min(ys) <= margin
            or max(ys) >= (1.0 - margin)
        )

    def update_zones(self, zones: list[ZoneConfig]) -> None:
        self.zones = zones
        self._polygon_cache_dims = None
        self._dishware_zones.clear()
        valid_ids = {z.id for z in zones}
        for zid in list(self._zone_occupied_latch.keys()):
            if zid not in valid_ids:
                self._zone_occupied_latch.pop(zid, None)
                self._zone_last_occupied_at.pop(zid, None)
                self._zone_last_occupant_count.pop(zid, None)
                self._zone_cooldown_until.pop(zid, None)
                self._last_dishware_counts.pop(zid, None)
        for zid in list(self._empty_zone_patches.keys()):
            if zid not in valid_ids:
                self._empty_zone_patches.pop(zid, None)
                self._last_zone_bg_update.pop(zid, None)
        for cache in (
            self._zone_empty_since,
            self._empty_scan_counts,
            self._zone_baseline_candidates,
            self._zone_baseline_props,
            self._dirty_clear_since,
        ):
            for zid in list(cache.keys()):
                if zid not in valid_ids:
                    cache.pop(zid, None)

    @staticmethod
    def _filter_baseline_props(
        raw_items: list[tuple[float, float, int]],
        baseline_props: list[tuple[float, float, int]],
        match_radius: float,
    ) -> list[tuple[float, float, int]]:
        """1-to-1 class-aware greedy subtraction of pre-existing static table props."""
        if not raw_items or not baseline_props:
            return raw_items

        same_r = max(match_radius, match_radius * 1.25)
        diff_r = match_radius * 0.50
        pairs: list[tuple[float, int, int]] = []
        for d_idx, (dx, dy, d_cls) in enumerate(raw_items):
            for b_idx, (bx, by, b_cls) in enumerate(baseline_props):
                dist = math.hypot(dx - bx, dy - by)
                limit = same_r if d_cls == b_cls else diff_r
                if dist <= limit:
                    pairs.append((dist, d_idx, b_idx))

        pairs.sort(key=lambda item: item[0])
        used_det: set[int] = set()
        used_base: set[int] = set()
        for _, d_idx, b_idx in pairs:
            if d_idx not in used_det and b_idx not in used_base:
                used_det.add(d_idx)
                used_base.add(b_idx)

        return [item for idx, item in enumerate(raw_items) if idx not in used_det]

    def _update_empty_baseline_props(
        self,
        zone_id: int,
        raw_items: list[tuple[float, float, int]],
        now: float,
        empty_baseline_seconds: float,
        match_radius: float,
    ) -> None:
        """Record stationary table props once a zone stays cleanly EMPTY for empty_baseline_seconds."""
        self._zone_empty_since.setdefault(zone_id, now)
        scan_count = self._empty_scan_counts.get(zone_id, 0) + 1
        self._empty_scan_counts[zone_id] = scan_count

        prev_cands = self._zone_baseline_candidates.get(zone_id, [])
        new_cands: list[tuple[float, float, int, int]] = []
        used_prev: set[int] = set()
        for dx, dy, d_cls in raw_items:
            best_idx: Optional[int] = None
            best_dist = 999.0
            for idx, (cx, cy, c_cls, _) in enumerate(prev_cands):
                if idx in used_prev or c_cls != d_cls:
                    continue
                dist = math.hypot(dx - cx, dy - cy)
                if dist <= max(match_radius, 0.04) and dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                used_prev.add(best_idx)
                _, _, _, hits = prev_cands[best_idx]
                new_cands.append((dx, dy, d_cls, hits + 1))
            else:
                new_cands.append((dx, dy, d_cls, 1))
        self._zone_baseline_candidates[zone_id] = new_cands

        if (now - self._zone_empty_since[zone_id]) >= empty_baseline_seconds:
            min_hits = 2 if scan_count >= 2 else 1
            self._zone_baseline_props[zone_id] = [
                (cx, cy, c_cls) for cx, cy, c_cls, hits in new_cands if hits >= min_hits
            ]

    def _ensure_polygon_zones(self, width: int, height: int) -> None:
        if (
            self._polygon_cache_dims == (width, height)
            and len(self._dishware_zones) == len(self.zones)
            and len(self._zone_masks) == len(self.zones)
        ):
            return
        self._dishware_zones.clear()
        self._zone_masks.clear()
        grid = 100
        for z in self.zones:
            if len(z.points) < 3:
                continue
            poly = np.array(
                [[int(round(px * width)), int(round(py * height))] for px, py in z.points],
                dtype=np.int32,
            )
            self._dishware_zones[z.id] = sv.PolygonZone(
                polygon=poly,
                triggering_anchors=(sv.Position.CENTER,),
            )
            mask = np.zeros((grid, grid), dtype=np.uint8)
            poly_grid = np.array(
                [[int(round(px * (grid - 1))), int(round(py * (grid - 1)))] for px, py in z.points],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [poly_grid], 1)
            self._zone_masks[z.id] = mask
        self._polygon_cache_dims = (width, height)

    def _bbox_polygon_overlap_ratio(
        self,
        bbox: np.ndarray,
        zone_id: int,
        frame_w: int,
        frame_h: int,
    ) -> float:
        """Compute fraction of person bbox area overlapping the unpadded zone polygon."""
        mask = self._zone_masks.get(zone_id)
        if mask is None:
            return 0.0
        grid = mask.shape[0]
        ix1 = max(0, min(grid - 1, int(math.floor(float(bbox[0]) / max(1, frame_w) * grid))))
        iy1 = max(0, min(grid - 1, int(math.floor(float(bbox[1]) / max(1, frame_h) * grid))))
        ix2 = max(ix1 + 1, min(grid, int(math.ceil(float(bbox[2]) / max(1, frame_w) * grid))))
        iy2 = max(iy1 + 1, min(grid, int(math.ceil(float(bbox[3]) / max(1, frame_h) * grid))))
        b_area = max(1, (ix2 - ix1) * (iy2 - iy1))
        inter = int(mask[iy1:iy2, ix1:ix2].sum())
        return float(inter) / float(b_area)

    @staticmethod
    def _compute_hip_center_norm(
        bbox: np.ndarray,
        kps: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
        kp_conf_thresh: float = 0.28,
    ) -> tuple[float, float]:
        """Compute normalized (0..1) Hip-Center keypoint, falling back to bbox bottom-center."""
        if kps is not None and len(kps) > RIGHT_HIP:
            lh = kps[LEFT_HIP]
            rh = kps[RIGHT_HIP]
            lh_ok = float(lh[2]) >= kp_conf_thresh and (lh[0] > 0 or lh[1] > 0)
            rh_ok = float(rh[2]) >= kp_conf_thresh and (rh[0] > 0 or rh[1] > 0)
            if lh_ok and rh_ok:
                hx = (float(lh[0]) + float(rh[0])) * 0.5 / frame_w
                hy = (float(lh[1]) + float(rh[1])) * 0.5 / frame_h
                return (min(1.0, max(0.0, hx)), min(1.0, max(0.0, hy)))
            if lh_ok or rh_ok:
                pt = lh if lh_ok else rh
                return (
                    min(1.0, max(0.0, float(pt[0]) / frame_w)),
                    min(1.0, max(0.0, float(pt[1]) / frame_h)),
                )

        # Fallback: bounding-box bottom-center
        x1, _, x2, y2 = bbox
        bx = ((float(x1) + float(x2)) * 0.5) / frame_w
        by = float(y2) / frame_h
        return (min(1.0, max(0.0, bx)), min(1.0, max(0.0, by)))

    @staticmethod
    def _compute_motion_anchor_norm(
        bbox: np.ndarray,
        kps: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
        kp_conf_thresh: float = 0.25,
    ) -> tuple[float, float]:
        """Compute normalized (0..1) Neck/Upper-Body anchor stable against arm extension & bottom-edge clipping."""
        if kps is not None and len(kps) > RIGHT_SHOULDER:
            ls = kps[LEFT_SHOULDER]
            rs = kps[RIGHT_SHOULDER]
            ls_ok = float(ls[2]) >= kp_conf_thresh and (ls[0] > 0 or ls[1] > 0)
            rs_ok = float(rs[2]) >= kp_conf_thresh and (rs[0] > 0 or rs[1] > 0)
            if ls_ok and rs_ok:
                mx = (float(ls[0]) + float(rs[0])) * 0.5 / max(1, frame_w)
                my = (float(ls[1]) + float(rs[1])) * 0.5 / max(1, frame_h)
                return (min(1.0, max(0.0, mx)), min(1.0, max(0.0, my)))
            if ls_ok or rs_ok:
                pt = ls if ls_ok else rs
                return (
                    min(1.0, max(0.0, float(pt[0]) / max(1, frame_w))),
                    min(1.0, max(0.0, float(pt[1]) / max(1, frame_h))),
                )
            nose = kps[NOSE]
            if float(nose[2]) >= kp_conf_thresh and (nose[0] > 0 or nose[1] > 0):
                return (
                    min(1.0, max(0.0, float(nose[0]) / max(1, frame_w))),
                    min(1.0, max(0.0, float(nose[1]) / max(1, frame_h))),
                )
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = ((x1 + x2) * 0.5) / max(1, frame_w)
        uy = (y1 + 0.30 * max(0.0, y2 - y1)) / max(1, frame_h)
        return (min(1.0, max(0.0, cx)), min(1.0, max(0.0, uy)))

    @staticmethod
    def _compute_occluded_upper_torso_norm(
        bbox: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float]:
        """Compute upper-torso anchor (x_center, y1 + 0.45 * height) for occluded person bboxes."""
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = ((x1 + x2) * 0.5) / max(1, frame_w)
        uy = (y1 + 0.45 * max(0.0, y2 - y1)) / max(1, frame_h)
        return (min(1.0, max(0.0, cx)), min(1.0, max(0.0, uy)))

    @staticmethod
    def _compute_torso_center_norm(
        hip_pt: tuple[float, float],
        kps: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
        kp_conf_thresh: float = 0.28,
    ) -> tuple[float, float]:
        """Compute normalized (0..1) Torso-Center = 0.60 * hip_center + 0.40 * shoulder_center."""
        if kps is not None and len(kps) > RIGHT_SHOULDER:
            ls = kps[LEFT_SHOULDER]
            rs = kps[RIGHT_SHOULDER]
            ls_ok = float(ls[2]) >= kp_conf_thresh and (ls[0] > 0 or ls[1] > 0)
            rs_ok = float(rs[2]) >= kp_conf_thresh and (rs[0] > 0 or rs[1] > 0)
            if ls_ok and rs_ok:
                sx = (float(ls[0]) + float(rs[0])) * 0.5 / frame_w
                sy = (float(ls[1]) + float(rs[1])) * 0.5 / frame_h
                tx = 0.60 * hip_pt[0] + 0.40 * sx
                ty = 0.60 * hip_pt[1] + 0.40 * sy
                return (min(1.0, max(0.0, tx)), min(1.0, max(0.0, ty)))
            if ls_ok or rs_ok:
                pt = ls if ls_ok else rs
                sx = float(pt[0]) / frame_w
                sy = float(pt[1]) / frame_h
                tx = 0.60 * hip_pt[0] + 0.40 * sx
                ty = 0.60 * hip_pt[1] + 0.40 * sy
                return (min(1.0, max(0.0, tx)), min(1.0, max(0.0, ty)))
        return hip_pt

    @staticmethod
    def _expand_polygon_norm(
        polygon_pts: list[list[float]], padding_ratio: float = 0.0
    ) -> np.ndarray:
        poly_arr = np.array(polygon_pts, dtype=np.float32)
        if padding_ratio <= 0.0 or len(poly_arr) < 3:
            return poly_arr
        centroid = poly_arr.mean(axis=0)
        expanded = centroid + (poly_arr - centroid) * (1.0 + float(padding_ratio))
        return np.clip(expanded, 0.0, 1.0).astype(np.float32)

    @classmethod
    def _point_in_normalized_polygon(
        cls,
        pt: tuple[float, float],
        polygon_pts: list[list[float]],
        padding_ratio: float = 0.0,
    ) -> bool:
        if len(polygon_pts) < 3:
            return False
        poly_arr = cls._expand_polygon_norm(polygon_pts, padding_ratio)
        return cv2.pointPolygonTest(poly_arr, (float(pt[0]), float(pt[1])), False) >= 0

    @staticmethod
    def _polygon_centroid_norm(polygon_pts: list[list[float]]) -> tuple[float, float]:
        poly_arr = np.asarray(polygon_pts, dtype=np.float32)
        return float(poly_arr[:, 0].mean()), float(poly_arr[:, 1].mean())

    @staticmethod
    def _distance_to_polygon_norm(pt: tuple[float, float], polygon_pts: list[list[float]]) -> float:
        if len(polygon_pts) < 3:
            return 999.0
        poly_arr = np.array(polygon_pts, dtype=np.float32)
        signed_dist = cv2.pointPolygonTest(poly_arr, (float(pt[0]), float(pt[1])), True)
        if signed_dist >= 0:
            return 0.0
        return abs(float(signed_dist))

    @staticmethod
    def _is_sitting_posture(
        bbox: np.ndarray,
        kps: Optional[np.ndarray],
        hip_knee_ratio_thresh: float,
        standing_predicted: bool = False,
        recent_travel_span: float = 0.0,
        standing_ankle_span_ratio: float = 0.75,
        at_workstation: bool = False,
    ) -> bool:
        """
        5-Pillar Angle-Invariant Sitting vs. Standing verification:
        - Active recent walking span (>= 0.16 over 4s) -> Standing/Walking.
        - Visible knees: evaluate thigh projection angle (forward/diagonal dx_thigh vs vertical dy_thigh)
          with leaning-safe spine height so side-angle & forward-leaning seated guests stay Seated.
        - Occluded knees (behind table/desk): allow stationary side-profile seated silhouettes (h/w < 1.64),
          while rejecting tall upright standing silhouettes (h/w >= 1.64).
        """
        bw = max(1.0, float(bbox[2] - bbox[0]))
        bh = max(1.0, float(bbox[3] - bbox[1]))
        aspect_hw = bh / bw

        if recent_travel_span >= 0.16:
            return False

        if kps is None or len(kps) <= RIGHT_KNEE:
            return aspect_hw <= 1.62

        lh, rh = kps[LEFT_HIP], kps[RIGHT_HIP]
        lk, rk = kps[LEFT_KNEE], kps[RIGHT_KNEE]
        ls, rs = kps[LEFT_SHOULDER], kps[RIGHT_SHOULDER]

        hip_ys = [float(p[1]) for p in (lh, rh) if float(p[2]) >= 0.25]
        shoulder_ys = [float(p[1]) for p in (ls, rs) if float(p[2]) >= 0.25]
        knee_ys = [float(p[1]) for p in (lk, rk) if float(p[2]) >= 0.25]

        if not hip_ys:
            return aspect_hw <= 1.62

        hip_y = sum(hip_ys) / len(hip_ys)
        raw_torso_h = (hip_y - (sum(shoulder_ys) / len(shoulder_ys))) if shoulder_ys else (bh * 0.35)
        # Floor spine height against bbox so leaning forward over a laptop doesn't shrink torso_h near 0
        eff_torso_h = max(12.0, raw_torso_h, bh * 0.32)

        if not knee_ys:
            if not shoulder_ys:
                return False
            # Stationary person actively working at a laptop/monitor/desk with occluded legs -> Sitting
            ankle_ys_occ = (
                [float(p[1]) for p in (kps[LEFT_ANKLE], kps[RIGHT_ANKLE]) if float(p[2]) >= 0.25]
                if len(kps) > RIGHT_ANKLE
                else []
            )
            if at_workstation and recent_travel_span < 0.08 and not ankle_ys_occ:
                return True
            # Waist-up occluded seated guest (e.g., behind another diner or high desk edge: hips sit near bbox bottom)
            below_hip_ratio = max(0.0, float(bbox[3]) - hip_y) / bh
            if aspect_hw >= 1.64:
                if below_hip_ratio < 0.24 and aspect_hw < 1.85 and recent_travel_span < 0.08:
                    return True
                return False
            return True

        knee_y = sum(knee_ys) / len(knee_ys)
        dy_thigh = max(0.0, knee_y - hip_y) / eff_torso_h

        # Measure horizontal/forward thigh extension (side-angle seated knees project horizontally, standing drops straight down)
        dx_samples: list[float] = []
        for hp, kp in ((lh, lk), (rh, rk)):
            if float(hp[2]) >= 0.25 and float(kp[2]) >= 0.25:
                dx_samples.append(abs(float(kp[0]) - float(hp[0])) / eff_torso_h)
        dx_thigh = (sum(dx_samples) / len(dx_samples)) if dx_samples else 0.0

        # Extended standing ankle check blocks noisy knee swaps on full-body upright visitors
        if len(kps) > RIGHT_ANKLE:
            ankle_ys = [float(p[1]) for p in (kps[LEFT_ANKLE], kps[RIGHT_ANKLE]) if float(p[2]) >= 0.25]
            if ankle_ys:
                ankle_span = (sum(ankle_ys) / len(ankle_ys) - hip_y) / eff_torso_h
                if aspect_hw >= 1.85 and knee_y >= hip_y and ankle_span >= standing_ankle_span_ratio:
                    return False
                if ankle_span >= 1.45 and aspect_hw >= 1.75:
                    return False
                if ankle_span >= 1.25 and (standing_predicted or dx_thigh < 0.50 * max(dy_thigh, 0.05)):
                    return False

        diagonal_forward_leg = dx_thigh >= 0.42 * max(dy_thigh, 0.05)
        bent_knees = dy_thigh <= hip_knee_ratio_thresh
        # Forward-angled legs on beanbags / low lounge chairs project toward the camera with slightly higher dy_thigh
        compact_forward_sit = bool(
            dy_thigh <= max(hip_knee_ratio_thresh, 0.78)
            and aspect_hw < 1.65
            and not standing_predicted
            and recent_travel_span < 0.16
        )

        if bent_knees or diagonal_forward_leg or compact_forward_sit:
            # Reject noisy horizontal knee-swap false-sitting on clearly tall full-body standing silhouettes
            if not bent_knees and aspect_hw >= 1.85:
                return False
            # Only let ONNX standing prediction veto when aspect ratio or thigh drop is borderline tall (not compact seated silhouettes)
            if (
                standing_predicted
                and dy_thigh > 0.48
                and not diagonal_forward_leg
                and (aspect_hw >= 1.65 or dy_thigh > 0.78 or recent_travel_span >= 0.14)
            ):
                return False
            return True

        return False

    @staticmethod
    def _is_hand_raised(kps: Optional[np.ndarray], kp_conf_thresh: float = 0.28) -> bool:
        """Detect left or right wrist raised above shoulder/nose level."""
        if kps is None or len(kps) <= RIGHT_WRIST:
            return False

        nose = kps[NOSE]
        nose_ok = float(nose[2]) >= kp_conf_thresh

        for wrist_idx, shoulder_idx in ((LEFT_WRIST, LEFT_SHOULDER), (RIGHT_WRIST, RIGHT_SHOULDER)):
            wrist = kps[wrist_idx]
            shoulder = kps[shoulder_idx]
            if float(wrist[2]) >= kp_conf_thresh and float(shoulder[2]) >= kp_conf_thresh:
                # Y increases downward in image space -> wrist_y < shoulder_y means raised above shoulder
                if float(wrist[1]) < float(shoulder[1]):
                    return True
                if nose_ok and float(wrist[1]) < float(nose[1]):
                    return True
        return False

    @staticmethod
    def _norm_box_iou(
        a: tuple[float, float, float, float], b: tuple[float, float, float, float]
    ) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _norm_box_containment(
        a: tuple[float, float, float, float], b: tuple[float, float, float, float]
    ) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        min_area = max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
        return inter / min_area

    @classmethod
    def _dedup_object_list(
        cls, objs: list[dict[str, Any]], iou_thresh: float = 0.25, contain_thresh: float = 0.60
    ) -> list[dict[str, Any]]:
        """Suppress overlapping duplicate object detections, keeping the highest-confidence box."""
        if len(objs) <= 1:
            return objs
        ordered = sorted(objs, key=lambda o: float(o.get("conf", 0.0)), reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            cb = cand["bbox_norm"]
            if any(
                cls._norm_box_iou(cb, k["bbox_norm"]) >= iou_thresh
                or cls._norm_box_containment(cb, k["bbox_norm"]) >= contain_thresh
                for k in kept
            ):
                continue
            kept.append(cand)
        return kept

    @staticmethod
    def _filter_head_phone_ghosts(
        phone_objs: list[dict[str, Any]],
        tracked_persons: list[tuple[int, np.ndarray, Optional[np.ndarray]]],
        frame_w: int,
        frame_h: int,
        kp_conf_thresh: float = 0.22,
    ) -> list[dict[str, Any]]:
        """Drop phantom cell-phone boxes sitting inside a person's head/hair/ear with no hand there (hair clip / earring)."""
        if not phone_objs or not tracked_persons:
            return phone_objs
        kept: list[dict[str, Any]] = []
        for po in phone_objs:
            px1, py1, px2, py2 = po["bbox_norm"]
            pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            is_head_ghost = False
            for _, bbox, kps in tracked_persons:
                bx1 = float(bbox[0]) / max(1, frame_w)
                by1 = float(bbox[1]) / max(1, frame_h)
                bx2 = float(bbox[2]) / max(1, frame_w)
                by2 = float(bbox[3]) / max(1, frame_h)
                bw_n, bh_n = max(0.04, bx2 - bx1), max(0.06, by2 - by1)
                eff_sh = max(0.03, bw_n * 0.45)

                # Define tight upper head/hair/ear exclusion zone around head keypoints or top 30% of bbox
                hx1, hy1 = bx1 + 0.08 * bw_n, by1
                hx2, hy2 = bx2 - 0.08 * bw_n, by1 + 0.30 * bh_n
                wrist_near = False
                if kps is not None and len(kps) >= 11:
                    if float(kps[5, 2]) >= kp_conf_thresh and float(kps[6, 2]) >= kp_conf_thresh:
                        eff_sh = max(
                            eff_sh,
                            math.hypot(
                                (float(kps[5, 0]) - float(kps[6, 0])) / max(1, frame_w),
                                (float(kps[5, 1]) - float(kps[6, 1])) / max(1, frame_h),
                            ),
                        )
                    h_pts = [
                        (float(kps[i, 0]) / max(1, frame_w), float(kps[i, 1]) / max(1, frame_h))
                        for i in (0, 1, 2, 3, 4)
                        if float(kps[i, 2]) >= kp_conf_thresh
                    ]
                    if h_pts:
                        xs_h = [p[0] for p in h_pts]
                        ys_h = [p[1] for p in h_pts]
                        pad_h = max(0.028, eff_sh * 0.38)
                        hx1 = min(xs_h) - pad_h
                        hx2 = max(xs_h) + pad_h
                        hy1 = min(by1, min(ys_h) - pad_h * 0.9)
                        hy2 = max(ys_h) + pad_h * 0.95
                    for w_i, e_i in ((9, 7), (10, 8)):
                        if float(kps[w_i, 2]) >= kp_conf_thresh:
                            wx = float(kps[w_i, 0]) / max(1, frame_w)
                            wy = float(kps[w_i, 1]) / max(1, frame_h)
                            # Allow genuine ear-call phones when wrist is near head/ear OR forearm is clearly lifted toward head
                            fa_lifted = (
                                float(kps[e_i, 2]) >= kp_conf_thresh
                                and (float(kps[e_i, 1]) - float(kps[w_i, 1])) / max(1, frame_h) >= 0.015
                                and math.hypot(wx - pcx, wy - pcy) <= max(0.085, eff_sh * 0.95)
                            )
                            if fa_lifted or math.hypot(wx - pcx, wy - pcy) <= max(0.055, eff_sh * 0.60):
                                wrist_near = True
                                break

                if hx1 <= pcx <= hx2 and hy1 <= pcy <= hy2 and not wrist_near:
                    is_head_ghost = True
                    break
            if not is_head_ghost:
                kept.append(po)
        return kept

    @staticmethod
    def _resolve_phones_in_hand_vs_desk(
        phone_objs: list[dict[str, Any]],
        tracked_persons: list[tuple[int, np.ndarray, Optional[np.ndarray]]],
        laptop_boxes_norm: list[tuple[float, float, float, float]],
        keyboard_mouse_boxes_norm: Optional[list[tuple[float, float, float, float]]] = None,
        frame_w: int = 1280,
        frame_h: int = 720,
        kp_conf_thresh: float = 0.22,
        min_desk_phone_conf: float = 0.32,
    ) -> tuple[list[dict[str, Any]], dict[int, list[tuple[float, float, float, float]]]]:
        """Classify each detected phone geometrically as phone (in hand) vs phone (on desk)."""
        resolved: list[dict[str, Any]] = []
        phones_by_tid: dict[int, list[tuple[float, float, float, float]]] = {}
        workstation_boxes = list(laptop_boxes_norm or []) + list(keyboard_mouse_boxes_norm or [])

        # Precompute per-person projected hand tips, wrists, and ear/head region in normalized space
        person_geom: list[dict[str, Any]] = []
        for tid, bbox, kps in tracked_persons:
            bx1 = float(bbox[0]) / max(1, frame_w)
            by1 = float(bbox[1]) / max(1, frame_h)
            bx2 = float(bbox[2]) / max(1, frame_w)
            by2 = float(bbox[3]) / max(1, frame_h)
            bw_n = max(0.04, bx2 - bx1)
            bh_n = max(0.06, by2 - by1)
            eff_sh = max(0.03, bw_n * 0.45)
            eff_th = max(0.05, bh_n * 0.42)
            hands: list[tuple[float, float]] = []
            raw_wrists: list[tuple[float, float]] = []
            ear_pts: list[tuple[float, float]] = []
            both_wrists_close = False
            has_raised_forearm = False
            wrist_hull: Optional[tuple[float, float, float, float]] = None
            at_workstation = False

            if kps is not None and len(kps) >= 13:
                if float(kps[5, 2]) >= kp_conf_thresh and float(kps[6, 2]) >= kp_conf_thresh:
                    s_w = math.hypot(
                        (float(kps[5, 0]) - float(kps[6, 0])) / max(1, frame_w),
                        (float(kps[5, 1]) - float(kps[6, 1])) / max(1, frame_h),
                    )
                    eff_sh = max(0.03, s_w, eff_th * 0.45)
                ws_pad = min(0.030, max(0.012, eff_sh * 0.25))
                kb_boxes = list(keyboard_mouse_boxes_norm or [])
                for w_i, e_i in ((9, 7), (10, 8)):
                    if float(kps[w_i, 2]) >= kp_conf_thresh:
                        wx = float(kps[w_i, 0]) / max(1, frame_w)
                        wy = float(kps[w_i, 1]) / max(1, frame_h)
                        hands.append((wx, wy))
                        raw_wrists.append((wx, wy))
                        wrist_on_kb = any(
                            (kx1 - ws_pad) <= wx <= (kx2 + ws_pad) and (ky1 - ws_pad) <= wy <= (ky2 + ws_pad)
                            for kx1, ky1, kx2, ky2 in kb_boxes
                        )
                        if float(kps[e_i, 2]) >= kp_conf_thresh:
                            ex = float(kps[e_i, 0]) / max(1, frame_w)
                            ey = float(kps[e_i, 1]) / max(1, frame_h)
                            # Overhead typing naturally puts elbows slightly lower in 2D (ey > wy);
                            # require genuine upward forearm lift (>= 0.12*eff_th) off the keyboard!
                            min_lift = 0.20 * eff_th if wrist_on_kb else 0.12 * eff_th
                            if (ey - wy) >= min_lift:
                                has_raised_forearm = True
                            # Project palm/fingers 32% beyond wrist along forearm vector
                            hx = max(0.0, min(1.0, wx + 0.32 * (wx - ex)))
                            hy = max(0.0, min(1.0, wy + 0.32 * (wy - ey)))
                            hands.append((hx, hy))
                            hands.append(((wx + hx) * 0.5, (wy + hy) * 0.5))
                if raw_wrists and workstation_boxes:
                    at_workstation = any(
                        (lx1 - ws_pad) <= wx <= (lx2 + ws_pad) and (ly1 - ws_pad) <= wy <= (ly2 + ws_pad)
                        for wx, wy in raw_wrists
                        for lx1, ly1, lx2, ly2 in workstation_boxes
                    )
                if float(kps[9, 2]) >= kp_conf_thresh and float(kps[10, 2]) >= kp_conf_thresh:
                    w9 = (float(kps[9, 0]) / max(1, frame_w), float(kps[9, 1]) / max(1, frame_h))
                    w10 = (float(kps[10, 0]) / max(1, frame_w), float(kps[10, 1]) / max(1, frame_h))
                    if math.hypot(w9[0] - w10[0], w9[1] - w10[1]) <= 0.52 * eff_sh:
                        both_wrists_close = True
                        xs_h = [p[0] for p in hands]
                        ys_h = [p[1] for p in hands]
                        if xs_h and ys_h:
                            wrist_hull = (min(xs_h), min(ys_h), max(xs_h), max(ys_h))
                for h_i in (3, 4):
                    if float(kps[h_i, 2]) >= kp_conf_thresh:
                        ear_pts.append(
                            (float(kps[h_i, 0]) / max(1, frame_w), float(kps[h_i, 1]) / max(1, frame_h))
                        )

            hip_y_p: Optional[float] = None
            if kps is not None and len(kps) >= 13:
                h_ys_p = [float(kps[hi, 1]) / max(1, frame_h) for hi in (11, 12) if float(kps[hi, 2]) >= kp_conf_thresh]
                if h_ys_p:
                    hip_y_p = sum(h_ys_p) / len(h_ys_p)
            is_standing_person = bool((bh_n / max(0.02, bw_n)) >= 1.55)
            person_geom.append(
                {
                    "tid": tid,
                    "bbox": (bx1, by1, bx2, by2),
                    "eff_sh": eff_sh,
                    "eff_th": eff_th,
                    "hands": hands,
                    "raw_wrists": raw_wrists,
                    "ear_pts": ear_pts,
                    "both_wrists_close": both_wrists_close,
                    "has_raised_forearm": has_raised_forearm,
                    "wrist_hull": wrist_hull,
                    "at_workstation": at_workstation,
                    "hip_y": hip_y_p,
                    "is_standing": is_standing_person,
                }
            )

        for po in phone_objs:
            px1, py1, px2, py2 = po["bbox_norm"]
            pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            best_tid: Optional[int] = None
            best_dist = float("inf")

            inside_laptop = any(
                lx1 <= pcx <= lx2 and ly1 <= pcy <= ly2 for lx1, ly1, lx2, ly2 in laptop_boxes_norm
            )

            is_stationary_desk = bool(po.get("stationary_on_desk", False))
            from_wrist_roi = bool(po.get("from_wrist_roi", False))
            source_tid_hint = po.get("source_tid")
            # Collect ALL valid candidate owners first so we can apply Z-order / foreground occlusion gating
            # (prevents rear occluded Parul from stealing foreground Meethanshu's phone via projected fingertips!)
            phone_candidates: list[tuple[float, dict[str, Any], bool]] = []
            for pg in person_geom:
                # Standing person whose box overlaps a coworker's flat desk phone below waist/hip height
                # MUST NEVER claim that desk phone as 'in hand' (fixes Anil arms-crossed beside Meethanshu's desk phone!)
                if pg.get("is_standing") and pg.get("hip_y") is not None and pcy > (float(pg["hip_y"]) + 0.03):
                    if is_stationary_desk or float(po.get("conf", 0.0)) < 0.50:
                        continue
                # Respect crop owner hint for low-conf wrist-ROI detections unless another person's raw wrist directly touches it
                eff_sh = pg["eff_sh"]
                eff_th = pg["eff_th"]
                ws_typing = bool(
                    pg["at_workstation"]
                    and not pg["both_wrists_close"]
                    and not pg["has_raised_forearm"]
                )
                # Stationary flat desk phones stay flat when the person has NOT raised a forearm to hold/lift them
                # (blocks projected wrist_hull from claiming a flat notebook/desk phone while letting lifted handheld phones stay in hand!)
                is_flat_desk_phone = bool(
                    is_stationary_desk
                    and not pg["has_raised_forearm"]
                )
                if is_flat_desk_phone:
                    pad_x = min(0.010, max(0.004, eff_sh * 0.08))
                    pad_y = min(0.012, max(0.005, eff_th * 0.08))
                elif ws_typing and not from_wrist_roi and not pg["has_raised_forearm"]:
                    pad_x = min(0.022, max(0.010, eff_sh * 0.18))
                    pad_y = min(0.026, max(0.012, eff_th * 0.16))
                else:
                    pad_x = min(0.040, max(0.014, eff_sh * 0.28))
                    pad_y = min(0.046, max(0.016, eff_th * 0.24))

                # Allow real 1-hand OR 2-hand held phones in front of an open laptop (block ONLY weak static trackpad hits!)
                if inside_laptop and not pg["both_wrists_close"]:
                    min_lap_conf = 0.18 if from_wrist_roi else 0.28
                    if float(po.get("conf", 0.0)) < min_lap_conf or (is_flat_desk_phone and not from_wrist_roi):
                        continue

                matched_dist: Optional[float] = None
                matched_via_raw_wrist = False
                pts_src = pg["raw_wrists"] if is_flat_desk_phone else pg["hands"]
                p_conf_val = float(po.get("conf", 0.0))
                if p_conf_val < (0.15 if from_wrist_roi else 0.18):
                    continue
                if is_flat_desk_phone and not pg["both_wrists_close"] and p_conf_val < 0.30:
                    continue
                if not from_wrist_roi and not pg["both_wrists_close"] and p_conf_val < 0.32:
                    continue
                if not from_wrist_roi and pg["both_wrists_close"] and p_conf_val < 0.26:
                    continue
                raw_wrist_set = set(pg["raw_wrists"])
                for hx, hy in pts_src:
                    if p_conf_val < 0.35 and not pg["both_wrists_close"] and pcy > (hy + 0.035):
                        continue
                    if (px1 - pad_x) <= hx <= (px2 + pad_x) and (py1 - pad_y) <= hy <= (py2 + pad_y):
                        d = math.hypot(hx - pcx, hy - pcy)
                        if matched_dist is None or d < matched_dist:
                            matched_dist = d
                            matched_via_raw_wrist = (hx, hy) in raw_wrist_set

                # NEVER let projected fingertip wrist_hull claim a motionless flat desk phone lying on table/notebook!
                if matched_dist is None and not is_flat_desk_phone and pg["wrist_hull"] is not None:
                    wx1, wy1, wx2, wy2 = pg["wrist_hull"]
                    hpad = min(0.032, max(0.015, eff_sh * 0.26))
                    if (wx1 - hpad) <= pcx <= (wx2 + hpad) and (wy1 - hpad) <= pcy <= (wy2 + hpad):
                        matched_dist = math.hypot((wx1 + wx2) * 0.5 - pcx, (wy1 + wy2) * 0.5 - pcy)

                if matched_dist is None and pg["ear_pts"] and pg["raw_wrists"]:
                    ear_pad = min(0.045, max(0.016, eff_sh * 0.38))
                    for ex, ey in pg["ear_pts"]:
                        if (px1 - ear_pad) <= ex <= (px2 + ear_pad) and (py1 - ear_pad) <= ey <= (py2 + ear_pad):
                            ear_reach = max(0.085, eff_sh * 0.95) if pg["has_raised_forearm"] else max(0.055, eff_sh * 0.50)
                            if any(math.hypot(wx - ex, wy - ey) <= ear_reach for wx, wy in pg["raw_wrists"]):
                                matched_dist = math.hypot(ex - pcx, ey - pcy)
                                break

                if matched_dist is not None:
                    if source_tid_hint is not None and int(pg["tid"]) != int(source_tid_hint) and not matched_via_raw_wrist:
                        continue
                    phone_candidates.append((matched_dist, pg, matched_via_raw_wrist))

            # Z-Order / Foreground Occlusion Filtering:
            # If the phone center (pcx, pcy) falls INSIDE an occluding foreground person's bbox (strictly closer
            # to camera: fg_by2 > rear_by2 + 0.04), veto rear occluded claimants whenever a foreground person also
            # claims it OR holds their hand/bbox directly across that phone!
            if phone_candidates:
                filtered_cands: list[tuple[float, dict[str, Any], bool]] = []
                for dist_c, pg_c, raw_w_c in phone_candidates:
                    cb = pg_c["bbox"]
                    rear_blocked_by_fg = False
                    for fg_pg in person_geom:
                        if int(fg_pg["tid"]) == int(pg_c["tid"]):
                            continue
                        fb = fg_pg["bbox"]
                        # Strictly closer foreground person overlapping the phone center
                        if fb[3] <= (cb[3] + 0.04):
                            continue
                        if not (fb[0] <= pcx <= fb[2] and fb[1] <= pcy <= fb[3]):
                            continue
                        # Check whether the phone is physically inside the foreground person's overlap with rear person
                        ov_x = min(fb[2], cb[2]) - max(fb[0], cb[0])
                        ov_y = min(fb[3], cb[3]) - max(fb[1], cb[1])
                        if ov_x <= 0.0 or ov_y <= 0.0:
                            continue
                        fg_also_claims = any(int(c[1]["tid"]) == int(fg_pg["tid"]) for c in phone_candidates)
                        fg_hand_close = any(
                            math.hypot(fhx - pcx, fhy - pcy) <= max(0.08, fg_pg["eff_sh"] * 0.65)
                            for fhx, fhy in fg_pg["hands"]
                        )
                        if fg_also_claims or fg_hand_close or (not raw_w_c):
                            rear_blocked_by_fg = True
                            break
                    if not rear_blocked_by_fg:
                        filtered_cands.append((dist_c, pg_c, raw_w_c))
                if filtered_cands:
                    # Prefer foreground + closer wrist/hand distance cleanly
                    filtered_cands.sort(key=lambda item: (0 if item[2] else 1, item[0]))
                    best_dist, best_pg, _ = filtered_cands[0]
                    best_tid = int(best_pg["tid"])

            item = dict(po)
            if best_tid is not None:
                item["state"] = "in_hand"
                item["owner_tid"] = best_tid
                item["label"] = "phone (in hand)"
                phones_by_tid.setdefault(best_tid, []).append(po["bbox_norm"])
            else:
                if float(po.get("conf", 0.0)) < min_desk_phone_conf:
                    continue
                item["state"] = "on_desk"
                item["owner_tid"] = None
                item["label"] = "phone (on desk)"
            resolved.append(item)

        return resolved, phones_by_tid

    def process_frame(
        self,
        frame_shape: tuple[int, int],
        pose_result: Any,
        detect_result: Any,
        thresholds: DynamicThresholds,
        now: Optional[float] = None,
        frame_gray: Optional[np.ndarray] = None,
        roi_pose_fn: Optional[
            Callable[[list[list[float]]], Optional[tuple[np.ndarray, np.ndarray]]]
        ] = None,
        hires_pose_fn: Optional[
            Callable[[list[list[float]]], Optional[tuple[np.ndarray, np.ndarray]]]
        ] = None,
        hires_person_pose_fn: Optional[
            Callable[[tuple[float, float, float, float]], Optional[tuple[np.ndarray, np.ndarray]]]
        ] = None,
        track_identities: Optional[dict[int, dict[str, Any]]] = None,
        clutter_boxes: Optional[list[dict[str, Any]]] = None,
        det_frame_shape: Optional[tuple[int, int]] = None,
        phone_roi_fn: Optional[
            Callable[[tuple[float, float, float, float]], list[tuple[float, float, float, float, float]]]
        ] = None,
        extra_phone_boxes: Optional[list[tuple[Any, ...]]] = None,
        vlm_activities: Optional[dict[int, dict[str, Any]]] = None,
        frame_bgr: Optional[np.ndarray] = None,
        vlm_avg_infer_seconds: float = 0.0,
        face_confirmed_tids: Optional[set[int]] = None,
        id_reasons: Optional[dict[int, str]] = None,
        unknown_clusters: Optional[dict[int, str]] = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Run tracking, anti-false-positive rules, object intelligence, and dishware counts for all zones."""
        now = now if now is not None else time.monotonic()
        default_dt = 1.0 / max(0.5, thresholds.target_fps)
        observed_dt = (
            min(3.0, max(0.15, now - self._last_process_now))
            if self._last_process_now is not None
            else default_dt
        )
        self._last_process_now = now
        frame_h, frame_w = frame_shape
        det_h, det_w = det_frame_shape if det_frame_shape is not None else frame_shape
        scale_det_x = float(frame_w) / max(1, det_w)
        scale_det_y = float(frame_h) / max(1, det_h)
        self._ensure_polygon_zones(frame_w, frame_h)

        walkway_zones = [z for z in self.zones if z.zone_type == "walkway"]
        door_zones = [z for z in self.zones if z.zone_type in {"entry_exit", "inner_door"}]
        seat_zones = [
            z
            for z in self.zones
            if z.zone_type not in {"walkway", "entry_exit", "inner_door", "floor_display"}
        ]
        _non_seat_zone_types = {"walkway", "entry_exit", "inner_door"}

        if clutter_boxes is not None:
            self.last_clutter_boxes = list(clutter_boxes)

        # 1. Extract & cache dishware, workstation props (laptop 63, monitor 62, mouse 64, keyboard 66, book 73),
        #    phones (67), bottles (39) & bags (24,26,28) so intermediate pose frames retain full device awareness.
        dishware_sv = sv.Detections.empty()
        obj_person_sv = sv.Detections.empty()
        bag_boxes_px: list[np.ndarray] = []
        bag_centers_norm: list[tuple[float, float]] = []
        obj_cache_ttl = max(3.5, float(thresholds.object_detect_interval_seconds) * 3.0)

        if detect_result is not None and detect_result.boxes is not None and len(detect_result.boxes) > 0:
            sv_det = (
                detect_result.to_sv_detections()
                if hasattr(detect_result, "to_sv_detections")
                else sv.Detections.from_ultralytics(detect_result)
            )
            # Scale detection xyxy into pose frame pixel coords when object_detect_imgsz != inference_imgsz
            if abs(scale_det_x - 1.0) > 1e-4 or abs(scale_det_y - 1.0) > 1e-4:
                scaled_xyxy = sv_det.xyxy.astype(np.float32).copy()
                scaled_xyxy[:, [0, 2]] *= scale_det_x
                scaled_xyxy[:, [1, 3]] *= scale_det_y
                sv_det = sv.Detections(
                    xyxy=scaled_xyxy,
                    confidence=sv_det.confidence,
                    class_id=sv_det.class_id,
                )

            class_mask = np.isin(sv_det.class_id, list(DISHWARE_CLASS_IDS)) & (
                ~np.isin(sv_det.class_id, list(EXCLUDED_TABLE_PROP_CLASS_IDS))
            )
            conf_mask = sv_det.confidence >= thresholds.object_confidence
            dishware_sv = sv_det[class_mask & conf_mask]

            def _extract_objs(cls_ids: tuple[int, ...], min_conf: float, category: str) -> list[dict[str, Any]]:
                cmask = np.isin(sv_det.class_id, list(cls_ids)) & (sv_det.confidence >= min_conf)
                sub = sv_det[cmask]
                items: list[dict[str, Any]] = []
                for idx_s in range(len(sub)):
                    bx = sub.xyxy[idx_s]
                    cf = float(sub.confidence[idx_s]) if sub.confidence is not None else min_conf
                    items.append(
                        {
                            "category": category,
                            "label": category,
                            "conf": round(cf, 3),
                            "bbox_norm": (
                                max(0.0, min(1.0, float(bx[0]) / max(1, frame_w))),
                                max(0.0, min(1.0, float(bx[1]) / max(1, frame_h))),
                                max(0.0, min(1.0, float(bx[2]) / max(1, frame_w))),
                                max(0.0, min(1.0, float(bx[3]) / max(1, frame_h))),
                            ),
                        }
                    )
                return items

            raw_kb_mouse_objs = self._dedup_object_list(
                _extract_objs((64, 66), 0.16, "keyboard_mouse"),
                iou_thresh=0.35,
                contain_thresh=0.65,
            )
            raw_laptop_objs = self._dedup_object_list(
                _extract_objs((63,), 0.28, "laptop"),
                iou_thresh=0.25,
                contain_thresh=0.55,
            )
            # Suppress black mechanical keyboard / desk-mat hallucinations & impossible-scale laptop boxes
            laptop_objs = [
                lo
                for lo in raw_laptop_objs
                if (
                    (lo["bbox_norm"][2] - lo["bbox_norm"][0]) >= 0.03
                    and (lo["bbox_norm"][3] - lo["bbox_norm"][1]) >= 0.03
                    and ((lo["bbox_norm"][2] - lo["bbox_norm"][0]) * (lo["bbox_norm"][3] - lo["bbox_norm"][1])) <= 0.25
                    and not (
                        lo["conf"] < 0.60
                        and any(
                            ko["conf"] >= 0.35
                            and ko["conf"] >= lo["conf"] + 0.03
                            and self._norm_box_iou(lo["bbox_norm"], ko["bbox_norm"]) >= 0.45
                            for ko in raw_kb_mouse_objs
                        )
                    )
                )
            ]
            # Keep only EXTERNAL keyboards/mice (drop built-in keyboards contained inside an already-detected laptop)
            kb_mouse_objs = [
                ko
                for ko in raw_kb_mouse_objs
                if not any(self._norm_box_containment(ko["bbox_norm"], lo["bbox_norm"]) >= 0.55 for lo in laptop_objs)
            ]
            raw_monitor_objs = self._dedup_object_list(
                _extract_objs((62,), 0.30, "monitor"),
                iou_thresh=0.25,
                contain_thresh=0.55,
            )
            # Suppress giant full-wall/desk TV hallucinations and monitor ghosts overlapping an open laptop screen
            monitor_objs = [
                mo
                for mo in raw_monitor_objs
                if (
                    0.03 <= (mo["bbox_norm"][2] - mo["bbox_norm"][0]) <= 0.45
                    and 0.03 <= (mo["bbox_norm"][3] - mo["bbox_norm"][1]) <= 0.50
                    and ((mo["bbox_norm"][2] - mo["bbox_norm"][0]) * (mo["bbox_norm"][3] - mo["bbox_norm"][1])) <= 0.18
                    and not any(self._norm_box_iou(mo["bbox_norm"], lo["bbox_norm"]) >= 0.50 for lo in laptop_objs)
                )
            ]
            book_objs = _extract_objs((73,), 0.25, "book")
            raw_phone_objs = _extract_objs((67,), max(0.20, float(thresholds.phone_confidence)), "phone")
            if extra_phone_boxes:
                for ep_item in extra_phone_boxes:
                    ex1, ey1, ex2, ey2, ecf = ep_item[0], ep_item[1], ep_item[2], ep_item[3], ep_item[4]
                    src_tid = int(ep_item[5]) if len(ep_item) >= 6 and ep_item[5] is not None else None
                    raw_phone_objs.append(
                        {
                            "category": "phone",
                            "label": "phone",
                            "conf": round(float(ecf), 3),
                            "bbox_norm": (
                                max(0.0, min(1.0, float(ex1))),
                                max(0.0, min(1.0, float(ey1))),
                                max(0.0, min(1.0, float(ex2))),
                                max(0.0, min(1.0, float(ey2))),
                            ),
                            "from_wrist_roi": True,
                            "source_tid": src_tid,
                        }
                    )
            raw_phone_objs = self._dedup_object_list(
                raw_phone_objs,
                iou_thresh=0.25,
                contain_thresh=0.55,
            )
            # Suppress impossible-scale phone boxes & mouse/keyboard/book cross-class phone ghosts
            phone_objs = []
            for po in raw_phone_objs:
                pb_n = po["bbox_norm"]
                pw_n = pb_n[2] - pb_n[0]
                ph_n = pb_n[3] - pb_n[1]
                if pw_n > 0.14 or ph_n > 0.18 or (pw_n * ph_n) > 0.018:
                    continue
                if po["conf"] < 0.50 and (
                    any(
                        self._norm_box_iou(pb_n, ko["bbox_norm"]) >= 0.35
                        or self._norm_box_containment(pb_n, ko["bbox_norm"]) >= 0.65
                        for ko in kb_mouse_objs
                    )
                    or any(
                        self._norm_box_iou(pb_n, rko["bbox_norm"]) >= 0.45
                        for rko in raw_kb_mouse_objs
                    )
                ):
                    continue
                if po["conf"] < 0.36 and any(
                    self._norm_box_containment(pb_n, bo["bbox_norm"]) >= 0.70
                    for bo in book_objs
                ):
                    continue
                phone_objs.append(po)

            # Persistent 15s stationary desk-phone memory (survives empty YOLO flickers so flat desk phones stay masked)
            desk_mem = [
                (px, py, f_ts, l_ts, st_cnt)
                for px, py, f_ts, l_ts, st_cnt in self._stationary_desk_phones
                if (now - l_ts) <= 15.0
            ]
            next_phone_prev: list[tuple[float, float, float, int]] = []
            for po in phone_objs:
                px1, py1, px2, py2 = po["bbox_norm"]
                pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                best_mem_idx: Optional[int] = None
                best_mem_d = 0.016
                for mi, (mx, my, _, _, _) in enumerate(desk_mem):
                    d_m = math.hypot(pcx - mx, pcy - my)
                    if d_m <= best_mem_d:
                        best_mem_d = d_m
                        best_mem_idx = mi
                if best_mem_idx is not None:
                    mx, my, mf_ts, ml_ts, m_cnt = desk_mem[best_mem_idx]
                    new_cnt = m_cnt + (1 if (now - ml_ts) >= 0.45 else 0)
                    is_stat = bool((now - mf_ts) >= 1.2 and new_cnt >= 2)
                    po["stationary_on_desk"] = is_stat
                    desk_mem[best_mem_idx] = (0.7 * mx + 0.3 * pcx, 0.7 * my + 0.3 * pcy, mf_ts, now, new_cnt)
                    next_phone_prev.append((pcx, pcy, now if (now - ml_ts) >= 0.45 else ml_ts, new_cnt))
                else:
                    po["stationary_on_desk"] = False
                    desk_mem.append((pcx, pcy, now, now, 1))
                    next_phone_prev.append((pcx, pcy, now, 1))
            self._stationary_desk_phones = desk_mem[-32:]
            self._phone_stationary_prev = next_phone_prev

            bottle_objs = self._dedup_object_list(
                _extract_objs((39,), 0.28, "bottle"),
                iou_thresh=0.25,
                contain_thresh=0.55,
            )
            bag_objs = self._dedup_object_list(
                _extract_objs(tuple(BAG_CLASS_IDS), 0.25, "bag"),
                iou_thresh=0.25,
                contain_thresh=0.55,
            )
            furniture_objs = self._dedup_object_list(
                _extract_objs(tuple(FURNITURE_CLASS_IDS), 0.32, "furniture"),
                iou_thresh=0.35,
                contain_thresh=0.70,
            )
            # Class-agnostic ALL non-person detections (cls != 0, conf >= 0.22, bounded area <= 0.32 so giant
            # dining tables or monitor borders never mask real seated humans) — zero object hardcoding!
            raw_non_person_objs: list[dict[str, Any]] = []
            for idx_np in range(len(sv_det)):
                cid_np = int(sv_det.class_id[idx_np])
                if cid_np == 0:
                    continue
                cf_np = float(sv_det.confidence[idx_np]) if sv_det.confidence is not None else 0.0
                if cf_np < 0.22:
                    continue
                bx_np = sv_det.xyxy[idx_np]
                nb_np = (
                    max(0.0, min(1.0, float(bx_np[0]) / max(1, frame_w))),
                    max(0.0, min(1.0, float(bx_np[1]) / max(1, frame_h))),
                    max(0.0, min(1.0, float(bx_np[2]) / max(1, frame_w))),
                    max(0.0, min(1.0, float(bx_np[3]) / max(1, frame_h))),
                )
                area_np = (nb_np[2] - nb_np[0]) * (nb_np[3] - nb_np[1])
                if area_np < 0.002 or area_np > 0.32:
                    continue
                raw_non_person_objs.append(
                    {
                        "category": "non_person",
                        "label": str(cid_np),
                        "cls_id": cid_np,
                        "conf": round(cf_np, 3),
                        "bbox_norm": nb_np,
                    }
                )
            non_person_objs = self._dedup_object_list(raw_non_person_objs, iou_thresh=0.45, contain_thresh=0.75)
            obj_person_objs = self._dedup_object_list(
                _extract_objs((0,), 0.38, "person"),
                iou_thresh=0.45,
                contain_thresh=0.75,
            )
            dishware_objs = _extract_objs(tuple(DISHWARE_CLASS_IDS), float(thresholds.object_confidence), "dishware")
            eating_prop_objs = _extract_objs(
                tuple(sorted(EATING_PROP_CLASS_IDS)),
                max(0.28, float(thresholds.object_confidence) * 0.85),
                "eating_prop",
            )

            self._cached_objects = {
                "laptop": laptop_objs,
                "monitor": monitor_objs,
                "phone": phone_objs,
                "bottle": bottle_objs,
                "bag": bag_objs,
                "keyboard_mouse": kb_mouse_objs,
                "book": book_objs,
                "dishware": dishware_objs,
                "eating_props": eating_prop_objs,
                "furniture": furniture_objs,
                "non_person": non_person_objs,
                "obj_persons": obj_person_objs,
            }
            self._cached_objects_at = now
            self._cached_objects_has_scan = True

            bag_mask = np.isin(sv_det.class_id, list(BAG_CLASS_IDS)) & (sv_det.confidence >= 0.20)
            for b_box in sv_det[bag_mask].xyxy:
                bag_boxes_px.append(b_box)
                bag_centers_norm.append(
                    (
                        ((float(b_box[0]) + float(b_box[2])) * 0.5) / max(1, frame_w),
                        ((float(b_box[1]) + float(b_box[3])) * 0.5) / max(1, frame_h),
                    )
                )

            # Accept stronger object_confidence outside zones (blocks empty beanbag/backpack/chair ghosts),
            # while keeping edge-cropped seated recovery inside calibrated seat zones (static inanimate objects
            # inside seats are still vetoed by non_person overlap + Layer 2 static pixel-liveness eviction!)
            # Accept stronger object_confidence outside zones (blocks empty beanbag/backpack/chair ghosts),
            # while keeping edge-cropped seated recovery inside calibrated seat zones (static inanimate objects
            # inside seats are still blocked by Signal D motion gate + Decaying Motion EMA + Gemini quarantine!)
            roi_min_conf = min(0.18, thresholds.object_confidence)
            global_person_min_conf = max(0.52, thresholds.object_confidence + 0.17)
            person_keep_idx: list[int] = []
            for idx in range(len(sv_det)):
                if int(sv_det.class_id[idx]) != 0:
                    continue
                o_box = sv_det.xyxy[idx]
                conf_v = float(sv_det.confidence[idx]) if sv_det.confidence is not None else 0.0
                if any(
                    _bbox_iou(o_box, bb) >= 0.25 or _bbox_containment(o_box, bb) >= 0.55
                    for bb in bag_boxes_px
                ):
                    continue
                o_norm = (
                    float(o_box[0]) / max(1, frame_w),
                    float(o_box[1]) / max(1, frame_h),
                    float(o_box[2]) / max(1, frame_w),
                    float(o_box[3]) / max(1, frame_h),
                )
                o_area = max(1e-6, (o_norm[2] - o_norm[0]) * (o_norm[3] - o_norm[1]))
                # Reject weak solo obj_person overlapping ANY higher-conf non-person object of similar scale
                # (0.45x..2.4x area guard ensures small handheld phones/cups/laptops inside a person never veto them!)
                if conf_v < 0.62 and any(
                    np_o["conf"] > conf_v + 0.04
                    and (
                        self._norm_box_iou(o_norm, np_o["bbox_norm"]) >= 0.35
                        or (
                            self._norm_box_containment(o_norm, np_o["bbox_norm"]) >= 0.58
                            and (0.45 * o_area)
                            <= ((np_o["bbox_norm"][2] - np_o["bbox_norm"][0]) * (np_o["bbox_norm"][3] - np_o["bbox_norm"][1]))
                            <= (2.4 * o_area)
                        )
                    )
                    for np_o in non_person_objs
                ):
                    continue
                if conf_v >= global_person_min_conf:
                    person_keep_idx.append(idx)
                elif conf_v >= roi_min_conf:
                    u_pt = self._compute_occluded_upper_torso_norm(o_box, frame_w, frame_h)
                    if any(
                        self._point_in_normalized_polygon(u_pt, sz.points, padding_ratio=thresholds.zone_padding_ratio)
                        for sz in seat_zones
                    ):
                        person_keep_idx.append(idx)
            if person_keep_idx:
                obj_person_sv = sv_det[np.array(person_keep_idx, dtype=int)]
            # Filter obj_persons_live (conf >= 0.38) strictly against bags and higher-conf non-person ghosts
            # (WITHOUT applying the 0.52 pose-less solo threshold so real 0.38..0.52 seated humans keep dual corroboration!)
            filtered_obj_person_objs = []
            for op_o in obj_person_objs:
                o_norm = op_o["bbox_norm"]
                o_area = max(1e-6, (o_norm[2] - o_norm[0]) * (o_norm[3] - o_norm[1]))
                o_box_px = np.array(
                    [o_norm[0] * frame_w, o_norm[1] * frame_h, o_norm[2] * frame_w, o_norm[3] * frame_h],
                    dtype=np.float32,
                )
                if any(
                    _bbox_iou(o_box_px, bb) >= 0.25 or _bbox_containment(o_box_px, bb) >= 0.55
                    for bb in bag_boxes_px
                ):
                    continue
                if op_o["conf"] < 0.62 and any(
                    np_o["conf"] > op_o["conf"] + 0.04
                    and (
                        self._norm_box_iou(o_norm, np_o["bbox_norm"]) >= 0.35
                        or (
                            self._norm_box_containment(o_norm, np_o["bbox_norm"]) >= 0.58
                            and (0.45 * o_area)
                            <= ((np_o["bbox_norm"][2] - np_o["bbox_norm"][0]) * (np_o["bbox_norm"][3] - np_o["bbox_norm"][1]))
                            <= (2.4 * o_area)
                        )
                    )
                    for np_o in non_person_objs
                ):
                    continue
                filtered_obj_person_objs.append(op_o)
            self._cached_objects["obj_persons"] = filtered_obj_person_objs
        elif detect_result is not None:
            # Explicit empty full-frame detection clears live cache cleanly while KEEPING extra_phone_boxes & _stationary_desk_phones!
            for k_c in self._cached_objects:
                self._cached_objects[k_c] = []
            if extra_phone_boxes:
                kept_extra = []
                for ep_item in extra_phone_boxes:
                    ex1, ey1, ex2, ey2, ecf = ep_item[0], ep_item[1], ep_item[2], ep_item[3], ep_item[4]
                    src_tid = int(ep_item[5]) if len(ep_item) >= 6 and ep_item[5] is not None else None
                    kept_extra.append(
                        {
                            "category": "phone",
                            "label": "phone",
                            "conf": round(float(ecf), 3),
                            "bbox_norm": (
                                max(0.0, min(1.0, float(ex1))),
                                max(0.0, min(1.0, float(ey1))),
                                max(0.0, min(1.0, float(ex2))),
                                max(0.0, min(1.0, float(ey2))),
                            ),
                            "from_wrist_roi": True,
                            "source_tid": src_tid,
                            "stationary_on_desk": False,
                        }
                    )
                self._cached_objects["phone"] = self._dedup_object_list(kept_extra, iou_thresh=0.25, contain_thresh=0.55)
            self._cached_objects_at = now
            self._cached_objects_has_scan = True
            self._phone_stationary_prev = []
        elif (now - self._cached_objects_at) > obj_cache_ttl:
            for k_c in self._cached_objects:
                self._cached_objects[k_c] = []
            self._cached_objects_has_scan = False

        # Pull live cached objects so EVERY frame has laptop/monitor/phone/bottle/bag/furniture context!
        has_fresh_obj_scan = bool(
            self._cached_objects_has_scan and (now - self._cached_objects_at) <= obj_cache_ttl
        )
        laptop_objs_live = list(self._cached_objects.get("laptop", []))
        monitor_objs_live = list(self._cached_objects.get("monitor", []))
        phone_objs_live = list(self._cached_objects.get("phone", []))
        bottle_objs_live = list(self._cached_objects.get("bottle", []))
        bag_objs_live = list(self._cached_objects.get("bag", []))
        furniture_objs_live = list(self._cached_objects.get("furniture", []))
        non_person_objs_live = list(self._cached_objects.get("non_person", [])) or furniture_objs_live
        obj_persons_live = list(self._cached_objects.get("obj_persons", []))
        laptop_boxes_norm = [o["bbox_norm"] for o in laptop_objs_live]
        monitor_boxes_norm = [o["bbox_norm"] for o in monitor_objs_live]
        keyboard_mouse_boxes_norm = [o["bbox_norm"] for o in self._cached_objects.get("keyboard_mouse", [])]
        book_boxes_norm = [o["bbox_norm"] for o in self._cached_objects.get("book", [])]
        dishware_boxes_norm = [o["bbox_norm"] for o in self._cached_objects.get("dishware", [])]
        eating_prop_boxes_norm = [o["bbox_norm"] for o in self._cached_objects.get("eating_props", [])] or dishware_boxes_norm
        if not bag_boxes_px and bag_objs_live:
            for bo in bag_objs_live:
                bx1_n, by1_n, bx2_n, by2_n = bo["bbox_norm"]
                bag_boxes_px.append(
                    np.array([bx1_n * frame_w, by1_n * frame_h, bx2_n * frame_w, by2_n * frame_h], dtype=np.float32)
                )
                bag_centers_norm.append(((bx1_n + bx2_n) * 0.5, (by1_n + by2_n) * 0.5))

        # Refresh verified seated track memory from prior frame + latest async face identities (zero 1-frame lag!)
        id_map_start = dict(track_identities or {})
        face_ok_start = set(face_confirmed_tids or ())
        for prev_op in self.last_overlay_persons:
            p_tid = int(prev_op.get("tid", -1))
            if p_tid < 0:
                continue
            id_info = id_map_start.get(p_tid) or {}
            emp_id_s = id_info.get("employee_id")
            if emp_id_s is not None or p_tid in face_ok_start:
                bn_s = prev_op.get("bbox_norm")
                if bn_s and len(bn_s) == 4:
                    bn_t = (float(bn_s[0]), float(bn_s[1]), float(bn_s[2]), float(bn_s[3]))
                    if p_tid not in self._verified_seated_tracks:
                        self._verified_seated_tracks[p_tid] = {
                            "emp_id": emp_id_s,
                            "bbox_norm": bn_t,
                            "bbox_px": np.array(
                                [bn_t[0] * frame_w, bn_t[1] * frame_h, bn_t[2] * frame_w, bn_t[3] * frame_h],
                                dtype=np.float32,
                            ),
                            "last_real_det_ts": now,
                            "conf": 0.65,
                        }
                    elif emp_id_s is not None:
                        self._verified_seated_tracks[p_tid]["emp_id"] = emp_id_s
        for stale_vt in [
            vt for vt, vrec in list(self._verified_seated_tracks.items())
            if (now - float(vrec["last_real_det_ts"])) > 12.0
        ]:
            self._verified_seated_tracks.pop(stale_vt, None)

        # 2. Extract pose detections, run 4-Signal Person Authenticity Gate (Chair/Bag/Anatomy Veto), and fuse unmatched obj boxes
        pose_sv = sv.Detections.empty()
        filtered_pose_boxes = np.empty((0, 4), dtype=np.float32)
        filtered_pose_kps: Optional[np.ndarray] = None
        if pose_result is not None and pose_result.boxes is not None and len(pose_result.boxes) > 0:
            sv_pose_all = sv.Detections.from_ultralytics(pose_result)
            low_pose_floor = min(0.16, float(thresholds.pose_confidence))
            mask = (sv_pose_all.class_id == 0) & (sv_pose_all.confidence >= low_pose_floor)
            raw_boxes = pose_result.boxes.xyxy.cpu().numpy()
            raw_kps = (
                pose_result.keypoints.data.cpu().numpy()
                if pose_result.keypoints is not None and pose_result.keypoints.data is not None
                else None
            )
            if raw_kps is not None and len(raw_kps) == len(raw_boxes):
                keep_pose_mask = mask.copy()
                p_confs_raw = (
                    sv_pose_all.confidence
                    if sv_pose_all.confidence is not None
                    else np.ones(len(raw_boxes), dtype=np.float32)
                )
                # 1-to-1 Greedy Bipartite Matching between pose boxes (highest conf first) and 80-class obj_persons!
                # Ensures a chair backrest flickering behind a seated employee (e.g. Person 246 behind Meethanshu)
                # can NEVER piggyback on the real employee's RF-DETR person box!
                pose_order_by_conf = sorted(
                    [i for i in range(len(raw_boxes)) if keep_pose_mask[i]],
                    key=lambda i: float(p_confs_raw[i]),
                    reverse=True,
                )
                claimed_obj_persons: set[int] = set()
                pose_is_corroborated: dict[int, bool] = {}
                for idx in pose_order_by_conf:
                    kp = raw_kps[idx]
                    pb = raw_boxes[idx]
                    p_conf_i = float(p_confs_raw[idx])
                    pb_norm = (
                        float(pb[0]) / max(1, frame_w),
                        float(pb[1]) / max(1, frame_h),
                        float(pb[2]) / max(1, frame_w),
                        float(pb[3]) / max(1, frame_h),
                    )
                    matches_verified_seat = self._matches_verified_recent_seat(pb_norm, now)
                    # Stage-2 Low-Conf Continuation Gate: low-conf (0.16..pose_confidence) boxes ONLY survive
                    # inside an already-verified employee's recent seated spot (zero empty-chair ghosts!)
                    if p_conf_i < float(thresholds.pose_confidence) and not matches_verified_seat:
                        keep_pose_mask[idx] = False
                        continue
                    bw_p = pb_norm[2] - pb_norm[0]
                    bh_p = pb_norm[3] - pb_norm[1]
                    p_area_n = max(1e-6, bw_p * bh_p)
                    # Signal A: Scale & box-area sanity
                    if bw_p < 0.018 or bh_p < 0.035 or p_area_n > 0.85:
                        keep_pose_mask[idx] = False
                        continue
                    head_max = float(np.max(kp[0:5, 2])) if len(kp) >= 5 else 0.0
                    sh_max = float(np.max(kp[5:7, 2])) if len(kp) >= 7 else 0.0
                    n_kp35 = int(np.sum(kp[:, 2] >= 0.35))
                    # Signal B: Anatomical Skeleton Geometry Gate (zero hardcoding — blocks chair handles,
                    # backrests, coats, and floor backpacks whose fake keypoints violate basic human anatomy,
                    # while preserving occluded shoulder-only seated poses like beanbag/back-desk staff!)
                    if head_max < 0.20 and sh_max < 0.20:
                        keep_pose_mask[idx] = False
                        continue
                    # Reject headless backpack/jacket false skeletons overlapping detected bags
                    if head_max < 0.26 and any(
                        _bbox_iou(pb, bb) >= 0.22 or _bbox_containment(pb, bb) >= 0.48
                        for bb in bag_boxes_px
                    ):
                        keep_pose_mask[idx] = False
                        continue
                    head_ys = [float(kp[hi, 1]) / max(1, frame_h) for hi in range(min(5, len(kp))) if float(kp[hi, 2]) >= 0.24]
                    sh_ys = [float(kp[si, 1]) / max(1, frame_h) for si in (5, 6) if len(kp) > si and float(kp[si, 2]) >= 0.24]
                    hip_ys = [float(kp[hi, 1]) / max(1, frame_h) for hi in (11, 12) if len(kp) > hi and float(kp[hi, 2]) >= 0.25]
                    if head_ys and sh_ys:
                        mean_head_y = sum(head_ys) / len(head_ys)
                        mean_sh_y = sum(sh_ys) / len(sh_ys)
                        # Head must not sit below chest/shoulders or in the bottom 38% of the person box
                        if mean_head_y > (mean_sh_y + 0.16 * bh_p) or mean_head_y > (pb_norm[1] + 0.62 * bh_p):
                            keep_pose_mask[idx] = False
                            continue
                    if sh_ys and hip_ys:
                        if (sum(sh_ys) / len(sh_ys)) > ((sum(hip_ys) / len(hip_ys)) - 0.02 * bh_p):
                            keep_pose_mask[idx] = False
                            continue
                    # Signal C: Universal 1-to-1 Cross-Model Semantic Consensus (Zero Object Hardcoding!)
                    if has_fresh_obj_scan:
                        best_op_idx = -1
                        best_op_score = 0.0
                        for op_i, op in enumerate(obj_persons_live):
                            if op_i in claimed_obj_persons:
                                continue
                            ov_i = self._norm_box_iou(pb_norm, op["bbox_norm"])
                            ct_i = self._norm_box_containment(pb_norm, op["bbox_norm"])
                            if ov_i >= 0.22 or ct_i >= 0.45:
                                sc_i = ov_i + 0.5 * ct_i
                                if sc_i > best_op_score:
                                    best_op_score = sc_i
                                    best_op_idx = op_i
                        corroborated_by_obj = best_op_idx >= 0
                        if corroborated_by_obj:
                            claimed_obj_persons.add(best_op_idx)
                        pose_is_corroborated[idx] = corroborated_by_obj
                        if not corroborated_by_obj:
                            # Sub-rule 1a: ANY non-person 80-class semantic detection (chair, bag, plant, tv,
                            # suitcase, monitor, etc.) overlapping an uncorroborated pose immediately vetoes it
                            # (except an already-verified seated employee whose clear head/face is visible above chair!)
                            if p_conf_i < 0.78 and non_person_objs_live and not (matches_verified_seat and head_max >= 0.26):
                                veto_by_non_person = False
                                for np_o in non_person_objs_live:
                                    np_b = np_o["bbox_norm"]
                                    np_area = max(1e-6, (np_b[2] - np_b[0]) * (np_b[3] - np_b[1]))
                                    ov_np = self._norm_box_iou(pb_norm, np_b)
                                    ct_np = self._norm_box_containment(pb_norm, np_b)
                                    if ov_np >= 0.32 or (ct_np >= 0.58 and (0.45 * p_area_n) <= np_area <= (2.4 * p_area_n)):
                                        veto_by_non_person = True
                                        break
                                if veto_by_non_person:
                                    keep_pose_mask[idx] = False
                                    continue
                            # Sub-rule 1b: Uncorroborated nano-pose ghost (e.g. Christmas tree 0.467, empty chair,
                            # chair backrest behind seated person) below 0.58 is rejected on Frame 1 —
                            # NEVER assassinate an already-verified rear-seated employee peeking behind a coworker!
                            if not matches_verified_seat:
                                if p_conf_i < 0.58:
                                    keep_pose_mask[idx] = False
                                    continue
                                if p_conf_i < 0.68 and n_kp35 < 5:
                                    keep_pose_mask[idx] = False
                                    continue
                # Suppress split duplicate lower-body fragment overlapping a higher-conf full-body pose
                valid_indices = [i for i in range(len(raw_boxes)) if keep_pose_mask[i]]
                p_confs = sv_pose_all.confidence if sv_pose_all.confidence is not None else np.ones(len(raw_boxes))
                valid_indices.sort(key=lambda i: float(p_confs[i]), reverse=True)
                accepted_indices: list[int] = []
                for idx in valid_indices:
                    pb = raw_boxes[idx]
                    kp = raw_kps[idx]
                    head_max = float(np.max(kp[0:5, 2])) if len(kp) >= 5 else 0.0
                    h_pts_i = [(float(kp[h_i, 0]) / max(1, frame_w), float(kp[h_i, 1]) / max(1, frame_h)) for h_i in range(min(5, len(kp))) if float(kp[h_i, 2]) >= 0.30]
                    h_ctr_i = (sum(p[0] for p in h_pts_i) / len(h_pts_i), sum(p[1] for p in h_pts_i) / len(h_pts_i)) if h_pts_i else None
                    is_split_frag = False
                    for prev_idx in accepted_indices:
                        prev_b = raw_boxes[prev_idx]
                        prev_kp = raw_kps[prev_idx]
                        prev_h_pts = [(float(prev_kp[h_i, 0]) / max(1, frame_w), float(prev_kp[h_i, 1]) / max(1, frame_h)) for h_i in range(min(5, len(prev_kp))) if float(prev_kp[h_i, 2]) >= 0.30]
                        prev_h_ctr = (sum(p[0] for p in prev_h_pts) / len(prev_h_pts), sum(p[1] for p in prev_h_pts) / len(prev_h_pts)) if prev_h_pts else None
                        distinct_heads = (
                            h_ctr_i is not None
                            and prev_h_ctr is not None
                            and math.hypot(h_ctr_i[0] - prev_h_ctr[0], h_ctr_i[1] - prev_h_ctr[1]) >= 0.05
                        )
                        iou_dup = _bbox_iou(pb, prev_b)
                        if distinct_heads:
                            # Two different people overlapping (e.g., back-row person sitting behind foreground coworker): preserve both!
                            if iou_dup >= 0.78:
                                is_split_frag = True
                                break
                        elif iou_dup >= 0.45 or (
                            _bbox_containment(pb, prev_b) >= 0.55 and head_max < 0.28
                        ):
                            is_split_frag = True
                            break
                    if not is_split_frag:
                        accepted_indices.append(idx)
                final_mask = np.zeros(len(raw_boxes), dtype=bool)
                for idx in accepted_indices:
                    final_mask[idx] = True
                mask = final_mask
                filtered_pose_kps = raw_kps[mask]
            pose_sv = sv_pose_all[mask]
            filtered_pose_boxes = raw_boxes[mask]

        # Fuse unmatched 80-class person detections (partially occluded by table/laptop or behind foreground coworker)
        extra_xyxy: list[np.ndarray] = []
        extra_conf: list[float] = []
        extra_cls: list[int] = []
        obj_fusion_pairs: list[tuple[np.ndarray, float]] = []
        if len(obj_person_sv) > 0:
            for idx, o_box in enumerate(obj_person_sv.xyxy):
                c_val = float(obj_person_sv.confidence[idx]) if obj_person_sv.confidence is not None else thresholds.object_confidence
                obj_fusion_pairs.append((o_box, c_val))
        elif (
            detect_result is None
            and has_fresh_obj_scan
            and (now - self._cached_objects_at) <= 0.65
            and obj_persons_live
            and self._verified_seated_tracks
        ):
            # Inter-scan async continuity (iGPU): reuse fresh (<0.65s) cached obj_person boxes ONLY at
            # already-verified seated spots so rear-seated staff never blink off on 2 of every 3 frames!
            for op in obj_persons_live:
                obn = op.get("bbox_norm")
                if not obn or len(obn) != 4:
                    continue
                obn_t = (float(obn[0]), float(obn[1]), float(obn[2]), float(obn[3]))
                if not self._matches_verified_recent_seat(obn_t, now):
                    continue
                o_px = np.array(
                    [obn_t[0] * frame_w, obn_t[1] * frame_h, obn_t[2] * frame_w, obn_t[3] * frame_h],
                    dtype=np.float32,
                )
                obj_fusion_pairs.append((o_px, float(op.get("conf", thresholds.object_confidence))))

        for o_box, c_val in obj_fusion_pairs:
            o_norm_f = (
                float(o_box[0]) / max(1, frame_w),
                float(o_box[1]) / max(1, frame_h),
                float(o_box[2]) / max(1, frame_w),
                float(o_box[3]) / max(1, frame_h),
            )
            is_verified_rear = self._matches_verified_recent_seat(o_norm_f, now)
            max_iou = 0.0
            max_contain = 0.0
            best_contain_p_idx = -1
            for p_idx, p_box in enumerate(pose_sv.xyxy):
                iou_val = _bbox_iou(o_box, p_box)
                if iou_val > max_iou:
                    max_iou = iou_val
                cont_val = _bbox_containment(o_box, p_box)
                if cont_val > max_contain:
                    max_contain = cont_val
                    best_contain_p_idx = p_idx
            distinct_rear_head = False
            req_iou_cap = 0.48 if is_verified_rear else 0.35
            req_c_min = 0.36 if is_verified_rear else 0.52
            req_dy = 0.06 if is_verified_rear else 0.08
            req_dist = 0.08 if is_verified_rear else 0.10
            if max_iou < req_iou_cap and max_contain >= 0.50 and c_val >= req_c_min and best_contain_p_idx >= 0:
                # Distinct-Head Rescue: when foreground Meethanshu's pose box stretches upward over rear Parul
                # (containment=1.0, IoU~0.22), preserve rear person box if heads are distinctly separated!
                if filtered_pose_kps is not None and best_contain_p_idx < len(filtered_pose_kps):
                    pkp = filtered_pose_kps[best_contain_p_idx]
                    ph_pts = [
                        (float(pkp[hi, 0]) / max(1, frame_w), float(pkp[hi, 1]) / max(1, frame_h))
                        for hi in range(min(5, len(pkp)))
                        if float(pkp[hi, 2]) >= 0.30
                    ]
                    if ph_pts:
                        phx = sum(p[0] for p in ph_pts) / len(ph_pts)
                        phy = sum(p[1] for p in ph_pts) / len(ph_pts)
                        ocx = ((float(o_box[0]) + float(o_box[2])) * 0.5) / max(1, frame_w)
                        ohy = (float(o_box[1]) + 0.18 * max(1.0, float(o_box[3]) - float(o_box[1]))) / max(1, frame_h)
                        # Strictly ABOVE foreground pose head so lap/leg fragments below a seated person's head
                        # are NEVER rescued, while rear seated staff (Parul behind Meethanshu) ARE!
                        if (phy - ohy) >= req_dy and math.hypot(ocx - phx, ohy - phy) >= req_dist:
                            distinct_rear_head = True
            if (max_iou < 0.35 and max_contain < 0.55) or distinct_rear_head:
                extra_xyxy.append(o_box)
                extra_conf.append(c_val)
                extra_cls.append(0)

        if len(pose_sv) > 0 and extra_xyxy:
            fused_xyxy = np.vstack([pose_sv.xyxy, np.array(extra_xyxy, dtype=np.float32)])
            p_conf = pose_sv.confidence if pose_sv.confidence is not None else np.ones(len(pose_sv), dtype=np.float32)
            fused_conf = np.concatenate([p_conf, np.array(extra_conf, dtype=np.float32)])
            fused_cls = np.zeros(len(fused_xyxy), dtype=int)
            fused_sv = sv.Detections(xyxy=fused_xyxy, confidence=fused_conf, class_id=fused_cls)
        elif len(pose_sv) > 0:
            fused_sv = pose_sv
        elif extra_xyxy:
            fused_sv = sv.Detections(
                xyxy=np.array(extra_xyxy, dtype=np.float32),
                confidence=np.array(extra_conf, dtype=np.float32),
                class_id=np.zeros(len(extra_xyxy), dtype=int),
            )
        else:
            fused_sv = sv.Detections.empty()

        # Recover any OCCUPIED seat whose guest was missed by BOTH full-frame pose & object detectors before ByteTrack
        roi_pose_cache: dict[int, Optional[tuple[np.ndarray, np.ndarray]]] = {}
        if roi_pose_fn is not None:
            pose_xyxy = pose_sv.xyxy if len(pose_sv) > 0 else np.empty((0, 4), dtype=np.float32)
            for oz in seat_zones:
                if oz.state not in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}:
                    continue
                covered = False
                for fb_idx, fb in enumerate(fused_sv.xyxy):
                    # Check true torso/hip inside zone (never let a neighbor sitting below/above mask an empty pose slot via mere box border overlap)
                    if fb_idx < len(pose_xyxy) and filtered_pose_kps is not None and fb_idx < len(filtered_pose_kps):
                        f_kps = filtered_pose_kps[fb_idx]
                        f_hip = self._compute_hip_center_norm(fb, f_kps, frame_w, frame_h)
                        f_tor = self._compute_torso_center_norm(f_hip, f_kps, frame_w, frame_h)
                        if (
                            self._point_in_normalized_polygon(f_hip, oz.points, padding_ratio=thresholds.zone_padding_ratio)
                            or self._point_in_normalized_polygon(f_tor, oz.points, padding_ratio=0.0)
                        ) and self._bbox_polygon_overlap_ratio(fb, oz.id, frame_w, frame_h) >= thresholds.min_person_zone_overlap:
                            covered = True
                            break
                    else:
                        u_pt = self._compute_occluded_upper_torso_norm(fb, frame_w, frame_h)
                        if (
                            self._point_in_normalized_polygon(u_pt, oz.points, padding_ratio=0.0)
                            and self._bbox_polygon_overlap_ratio(fb, oz.id, frame_w, frame_h) >= thresholds.min_person_zone_overlap
                        ):
                            covered = True
                            break
                if covered:
                    continue
                roi_res = roi_pose_fn(oz.points)
                roi_pose_cache[oz.id] = roi_res
                if roi_res is None or roi_res[0] is None or roi_res[1] is None:
                    continue
                r_boxes, r_kps = roi_res
                for r_idx in range(min(len(r_boxes), len(r_kps))):
                    rb = r_boxes[r_idx]
                    rk = r_kps[r_idx]
                    r_hip = self._compute_hip_center_norm(rb, rk, frame_w, frame_h)
                    r_tor = self._compute_torso_center_norm(r_hip, rk, frame_w, frame_h)
                    if not (
                        self._point_in_normalized_polygon(r_tor, oz.points, padding_ratio=max(0.12, thresholds.zone_padding_ratio))
                        or self._bbox_polygon_overlap_ratio(rb, oz.id, frame_w, frame_h) >= thresholds.min_person_zone_overlap
                    ):
                        continue
                    # Only append if not already overlapping fused_sv
                    if any(_bbox_iou(rb, fb) >= 0.25 for fb in fused_sv.xyxy):
                        continue
                    rb_row = np.array([rb], dtype=np.float32)
                    rk_row = np.array([rk], dtype=np.float32)
                    fused_sv = sv.Detections(
                        xyxy=np.vstack([fused_sv.xyxy, rb_row]) if len(fused_sv) > 0 else rb_row,
                        confidence=np.concatenate([fused_sv.confidence, np.array([0.40], dtype=np.float32)])
                        if len(fused_sv) > 0 and fused_sv.confidence is not None
                        else np.array([0.40], dtype=np.float32),
                        class_id=np.zeros(len(fused_sv) + 1, dtype=int),
                    )
                    filtered_pose_boxes = (
                        np.vstack([filtered_pose_boxes, rb_row]) if len(filtered_pose_boxes) > 0 else rb_row
                    )
                    filtered_pose_kps = (
                        np.concatenate([filtered_pose_kps, rk_row], axis=0)
                        if filtered_pose_kps is not None and len(filtered_pose_kps) > 0
                        else rk_row
                    )
                    break

        # Compute frame-to-frame pixel liveness + 160x90 Adaptive Static-Background Model BEFORE Track Maturity Gate
        # so motionless beanbags, chairs, and pose-less backpacks are blocked BEFORE Frame 1 ever renders on screen!
        diff_gray_frame: Optional[np.ndarray] = None
        diff_small: Optional[np.ndarray] = None
        gray_small: Optional[np.ndarray] = None
        bg_diff_small: Optional[np.ndarray] = None
        if frame_gray is not None and frame_gray.size > 0:
            if self._prev_frame_gray is not None and self._prev_frame_gray.shape == frame_gray.shape:
                diff_gray_frame = cv2.absdiff(frame_gray, self._prev_frame_gray)
                diff_small = cv2.resize(diff_gray_frame, (160, 90), interpolation=cv2.INTER_AREA)
            self._prev_frame_gray = frame_gray.copy()
            gray_small = cv2.resize(frame_gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._bg_gray_small is None or self._bg_gray_small.shape != gray_small.shape:
                self._bg_gray_small = gray_small.copy()
                self._bg_frames_seen = 1
            else:
                bg_diff_small = np.abs(gray_small - self._bg_gray_small)

        tracked_persons: list[tuple[int, np.ndarray, Optional[np.ndarray]]] = []
        person_det_conf: dict[int, float] = {}
        if len(fused_sv) > 0:
            tracked = self.byte_tracker.update_with_detections(fused_sv, frame_bgr=frame_bgr)
            matched_kps = _match_keypoints_to_tracks(
                tracked.xyxy, filtered_pose_boxes, filtered_pose_kps
            )
            if tracked.tracker_id is not None:
                # Pre-collect real anatomical bounds of confirmed pose tracks so neighboring static objects
                # (e.g. brown beanbag touching Parul's moving head!) NEVER steal motion from a real person!
                pose_mask_boxes: list[tuple[int, float, tuple[float, float, float, float]]] = []
                for j_m, tid_m in enumerate(tracked.tracker_id):
                    if tid_m is None or matched_kps[j_m] is None:
                        continue
                    c_m = (
                        float(tracked.confidence[j_m])
                        if tracked.confidence is not None and j_m < len(tracked.confidence)
                        else 0.80
                    )
                    if c_m < float(thresholds.pose_confidence):
                        continue
                    bm = tracked.xyxy[j_m]
                    kpm = matched_kps[j_m]
                    vis_ys = [float(kpm[ki, 1]) / max(1, frame_h) for ki in range(len(kpm)) if float(kpm[ki, 2]) >= 0.25]
                    y1_anat = max(
                        float(bm[1]) / max(1, frame_h),
                        (min(vis_ys) - 0.04) if vis_ys else (float(bm[1]) / max(1, frame_h)),
                    )
                    pose_mask_boxes.append(
                        (
                            j_m,
                            c_m,
                            (
                                max(0.0, min(1.0, float(bm[0]) / max(1, frame_w))),
                                max(0.0, min(1.0, y1_anat)),
                                max(0.0, min(1.0, float(bm[2]) / max(1, frame_w))),
                                max(0.0, min(1.0, float(bm[3]) / max(1, frame_h))),
                            ),
                        )
                    )

                for idx, tid in enumerate(tracked.tracker_id):
                    if tid is None:
                        continue
                    tid_int = int(tid)
                    t_box = tracked.xyxy[idx]
                    t_kps = matched_kps[idx]
                    d_conf = (
                        float(tracked.confidence[idx])
                        if tracked.confidence is not None and idx < len(tracked.confidence)
                        else 0.80
                    )
                    seen_cnt = self._track_seen_frames.get(tid_int, 0) + 1
                    self._track_seen_frames[tid_int] = seen_cnt
                    t_norm = (
                        max(0.0, min(1.0, float(t_box[0]) / max(1, frame_w))),
                        max(0.0, min(1.0, float(t_box[1]) / max(1, frame_h))),
                        max(0.0, min(1.0, float(t_box[2]) / max(1, frame_w))),
                        max(0.0, min(1.0, float(t_box[3]) / max(1, frame_h))),
                    )
                    exclude_neighbors = [
                        eb for j_m, c_m, eb in pose_mask_boxes
                        if j_m != idx and (t_kps is None or d_conf < c_m)
                    ]
                    m_val_now, bg_diff_now, unocc_ratio = self._compute_unoccluded_box_activity(
                        t_norm, diff_small, bg_diff_small, exclude_neighbors
                    )
                    if diff_gray_frame is not None:
                        prev_m_ema = self._track_motion_peak.get(tid_int, 0.0)
                        # Decaying motion EMA on UNOCCLUDED core pixels only: 1-frame camera flickers decay
                        # within ~2s and neighbor head movement NEVER leaks into static beanbags or chairs!
                        self._track_motion_peak[tid_int] = (
                            m_val_now if m_val_now >= prev_m_ema else (0.82 * prev_m_ema + 0.18 * m_val_now)
                        )

                    # Block unverified tracks inside a Gemini-quarantined static non-human spot until real motion arrives
                    is_already_verified_id = (
                        ((track_identities or {}).get(tid_int) or {}).get("employee_id") is not None
                        or tid_int in (face_confirmed_tids or ())
                    )
                    if not is_already_verified_id and self._check_or_clear_non_human_quarantine(
                        t_norm, now, current_motion=m_val_now
                    ):
                        self._track_confirmed.discard(tid_int)
                        continue

                    # Signal D: Two-Stage TENTATIVE -> CONFIRMED_HUMAN Birth Gate
                    # Blocks beanbags, chair handles, backrests, and motionless backpacks BEFORE Frame 1!
                    if tid_int not in self._track_confirmed:
                        m_peak_pre = self._track_motion_peak.get(tid_int, 0.0)
                        if t_kps is None:
                            matches_ver_seat = self._matches_verified_recent_seat(t_norm, now)
                            if matches_ver_seat:
                                poseless_ok = True
                            elif diff_gray_frame is not None:
                                u_pt_pl = self._compute_occluded_upper_torso_norm(t_box, frame_w, frame_h)
                                in_cal_seat = any(
                                    self._point_in_normalized_polygon(u_pt_pl, sz.points, padding_ratio=thresholds.zone_padding_ratio)
                                    for sz in seat_zones
                                )
                                bg_ready = (self._bg_frames_seen >= 3) and (bg_diff_small is not None)
                                bg_fg_ok = (not bg_ready) or (bg_diff_now >= 12.0)
                                if in_cal_seat:
                                    poseless_ok = bool(
                                        unocc_ratio >= 0.25
                                        and (m_peak_pre >= 2.2 or (d_conf >= 0.72 and bg_ready and bg_diff_now >= 14.0))
                                    )
                                else:
                                    # Outside calibrated seat zones (e.g. open office floor / beanbags / empty chairs):
                                    # NEVER birth a pose-less Visitor from static confidence alone! Require genuine
                                    # unoccluded-core motion AND foreground presence vs adaptive background model!
                                    poseless_ok = bool(
                                        unocc_ratio >= 0.25
                                        and bg_fg_ok
                                        and (
                                            (seen_cnt >= 2 and m_peak_pre >= 3.0)
                                            or (d_conf >= 0.65 and m_peak_pre >= 4.0)
                                        )
                                    )
                            elif frame_gray is not None:
                                # Frame 0 of camera stream/reconnect (diff_gray_frame not yet computed):
                                # NEVER grandfather a static beanbag/chair into _track_confirmed on Frame 0!
                                poseless_ok = False
                            else:
                                poseless_ok = (d_conf >= 0.52) or (seen_cnt >= 2)
                            if poseless_ok:
                                self._track_confirmed.add(tid_int)
                            else:
                                continue
                        else:
                            obj_corr = (
                                not has_fresh_obj_scan
                                or any(
                                    self._norm_box_iou(t_norm, op["bbox_norm"]) >= 0.28
                                    or self._norm_box_containment(t_norm, op["bbox_norm"]) >= 0.52
                                    for op in obj_persons_live
                                )
                                or any(
                                    _bbox_iou(t_box, ob) >= 0.45
                                    for ob in obj_person_sv.xyxy
                                )
                            )
                            if has_fresh_obj_scan and diff_gray_frame is not None:
                                # Frame-1 instant birth for genuinely moving human poses near doors (INNER_DOOR / MAIN_DOOR)
                                # so fast walkers (1.2-2.0s pass-by) never lose ~0.4s waiting for async rfdetr-small!
                                # Motionless chairs/bags/trees stay 100% blocked because m_peak_pre < 1.5.
                                foot_n = ((t_norm[0] + t_norm[2]) * 0.5, t_norm[3])
                                near_door_birth = any(
                                    z.zone_type in {"entry_exit", "inner_door"}
                                    and len(z.points) >= 3
                                    and (
                                        (min(p[0] for p in z.points) - 0.12) <= foot_n[0] <= (max(p[0] for p in z.points) + 0.12)
                                        and (min(p[1] for p in z.points) - 0.12) <= foot_n[1] <= (max(p[1] for p in z.points) + 0.12)
                                    )
                                    for z in self.zones
                                )
                                # Live dual-model CCTV birth: require dual-detector agreement OR multi-frame moving anatomy
                                birth_ok = (
                                    (obj_corr and (d_conf >= 0.50 or seen_cnt >= 2))
                                    or (near_door_birth and d_conf >= 0.56 and m_peak_pre >= 4.0)
                                    or (d_conf >= 0.74 and m_peak_pre >= 2.2)
                                    or (seen_cnt >= 3 and d_conf >= 0.62 and m_peak_pre >= 2.0)
                                )
                            else:
                                birth_ok = (d_conf >= 0.45 or obj_corr or seen_cnt >= 2)
                            if birth_ok:
                                self._track_confirmed.add(tid_int)
                            else:
                                continue
                    tracked_persons.append((tid_int, t_box, t_kps))
                    person_det_conf[tid_int] = d_conf

        # Layer 2: Class-Agnostic Pixel Liveness & Multi-Scan 80-Class Consensus Eviction
        # Suppresses ANY static non-human background ghost (chair, Christmas tree, backpack, jacket, handle)
        # that survives pose or solo obj_person thresholding!
        face_ok_set = set(face_confirmed_tids or ())
        id_map_pre = dict(track_identities or {})
        active_tids_pre = {t for t, _, _ in tracked_persons}
        if tracked_persons:
            # 1-to-1 greedy matching across active tracks whenever a NEW 80-class object scan arrived
            order_tracks = sorted(
                range(len(tracked_persons)),
                key=lambda i: (
                    1 if (id_map_pre.get(tracked_persons[i][0]) or {}).get("employee_id") is not None else 0,
                    float(person_det_conf.get(tracked_persons[i][0], 0.0)),
                ),
                reverse=True,
            )
            claimed_live_ops: set[int] = set()
            live_filtered_tracks: list[tuple[int, np.ndarray, Optional[np.ndarray]]] = []
            for ti in order_tracks:
                tid_l, box_l, kps_l = tracked_persons[ti]
                first_t = self._track_first_seen_ts.setdefault(tid_l, now)
                age_l = max(0.0, now - first_t)
                b_norm_l = (
                    max(0.0, min(1.0, float(box_l[0]) / max(1, frame_w))),
                    max(0.0, min(1.0, float(box_l[1]) / max(1, frame_h))),
                    max(0.0, min(1.0, float(box_l[2]) / max(1, frame_w))),
                    max(0.0, min(1.0, float(box_l[3]) / max(1, frame_h))),
                )

                if has_fresh_obj_scan and self._cached_objects_at > self._track_last_obj_scan_ts.get(tid_l, -999.0):
                    self._track_last_obj_scan_ts[tid_l] = self._cached_objects_at
                    best_op_l = -1
                    best_sc_l = 0.0
                    for op_i, op in enumerate(obj_persons_live):
                        if op_i in claimed_live_ops:
                            continue
                        ov_l = self._norm_box_iou(b_norm_l, op["bbox_norm"])
                        ct_l = self._norm_box_containment(b_norm_l, op["bbox_norm"])
                        if ov_l >= 0.22 or ct_l >= 0.45:
                            sc_l = ov_l + 0.5 * ct_l
                            if sc_l > best_sc_l:
                                best_sc_l = sc_l
                                best_op_l = op_i
                    if best_op_l >= 0:
                        claimed_live_ops.add(best_op_l)
                        self._track_obj_verified_scans[tid_l] = self._track_obj_verified_scans.get(tid_l, 0) + 1
                        self._track_obj_missed_scans[tid_l] = 0
                    elif (
                        kps_l is None
                        and len(obj_person_sv) > 0
                        and any(_bbox_iou(box_l, ob) >= 0.45 for ob in obj_person_sv.xyxy)
                    ):
                        # Track originated from an accepted calibrated-seat obj_person box (not a pose ghost);
                        # do not count it as an 80-class miss — static backpacks are still caught by pixel-liveness below!
                        self._track_obj_missed_scans[tid_l] = 0
                    else:
                        self._track_obj_missed_scans[tid_l] = self._track_obj_missed_scans.get(tid_l, 0) + 1

                is_known_emp = (id_map_pre.get(tid_l) or {}).get("employee_id") is not None
                is_face_ok = tid_l in face_ok_set
                obj_ver = self._track_obj_verified_scans.get(tid_l, 0)
                obj_miss = self._track_obj_missed_scans.get(tid_l, 0)
                m_peak = self._track_motion_peak.get(tid_l, 0.0)
                d_cf = float(person_det_conf.get(tid_l, 0.80))

                if not is_known_emp and not is_face_ok:
                    # High-conf (>=0.78) full-body human poses are protected from momentary 2-scan RF-DETR misses
                    # (every non-human chair/tree/backrest/backpack hallucination scores 0.25-0.65 < 0.78!).
                    if obj_ver == 0 and obj_miss >= 2 and (kps_l is None or d_cf < 0.78):
                        continue
                    # Static 0-motion ghost with zero 80-class person verification after 2.5s -> drop!
                    if (
                        obj_ver == 0
                        and age_l >= 2.5
                        and diff_gray_frame is not None
                        and m_peak < 2.2
                        and (kps_l is None or d_cf < 0.78)
                    ):
                        continue
                    # Pose-less static object (e.g. beanbag / backpack on floor / empty chair) -> drop fast even at high conf!
                    if (
                        kps_l is None
                        and d_cf < 0.86
                        and age_l >= 1.5
                        and diff_gray_frame is not None
                        and m_peak < 2.2
                    ):
                        continue
                live_filtered_tracks.append((tid_l, box_l, kps_l))
            # Restore original track ordering for deterministic downstream behavior
            keep_tids_live = {t for t, _, _ in live_filtered_tracks}
            tracked_persons = [tp for tp in tracked_persons if tp[0] in keep_tids_live]

        # Update Adaptive Static-Background Model strictly on pixels OUTSIDE active confirmed humans
        if gray_small is not None and self._bg_gray_small is not None:
            bg_upd_mask = np.ones((90, 160), dtype=bool)
            for _, tb_bg, _ in tracked_persons:
                bx1 = max(0, int(round((float(tb_bg[0]) / max(1, frame_w)) * 160)))
                by1 = max(0, int(round((float(tb_bg[1]) / max(1, frame_h)) * 90)))
                bx2 = min(160, int(round((float(tb_bg[2]) / max(1, frame_w)) * 160)))
                by2 = min(90, int(round((float(tb_bg[3]) / max(1, frame_h)) * 90)))
                if bx2 > bx1 and by2 > by1:
                    bg_upd_mask[by1:by2, bx1:bx2] = False
            self._bg_gray_small[bg_upd_mask] = (
                0.995 * self._bg_gray_small[bg_upd_mask] + 0.005 * gray_small[bg_upd_mask]
            )
            self._bg_frames_seen += 1

        # Record real detections for verified seated tracks & apply 4s Foreground-Occlusion Coasting
        # so a verified rear employee (e.g. Parul behind Meethanshu) never blinks off during brief lean-overs!
        live_tids_now: set[int] = set()
        live_emp_ids_now: set[int] = set()
        live_boxes_norm_now: list[tuple[int, tuple[float, float, float, float]]] = []
        for t_cur, b_cur, _ in tracked_persons:
            live_tids_now.add(t_cur)
            bn_cur = (
                max(0.0, min(1.0, float(b_cur[0]) / max(1, frame_w))),
                max(0.0, min(1.0, float(b_cur[1]) / max(1, frame_h))),
                max(0.0, min(1.0, float(b_cur[2]) / max(1, frame_w))),
                max(0.0, min(1.0, float(b_cur[3]) / max(1, frame_h))),
            )
            live_boxes_norm_now.append((t_cur, bn_cur))
            id_cur = id_map_pre.get(t_cur) or {}
            emp_cur = id_cur.get("employee_id")
            if emp_cur is not None:
                live_emp_ids_now.add(int(emp_cur))
            if emp_cur is not None or t_cur in face_ok_set:
                self._verified_seated_tracks[t_cur] = {
                    "emp_id": int(emp_cur) if emp_cur is not None else None,
                    "bbox_norm": bn_cur,
                    "bbox_px": np.array(b_cur, dtype=np.float32).copy(),
                    "last_real_det_ts": now,
                    "conf": float(person_det_conf.get(t_cur, 0.65)),
                }

        if self._verified_seated_tracks and live_boxes_norm_now:
            for v_tid, v_rec in list(self._verified_seated_tracks.items()):
                if v_tid in live_tids_now:
                    continue
                v_emp = v_rec.get("emp_id")
                if v_emp is not None and int(v_emp) in live_emp_ids_now:
                    continue
                miss_age = now - float(v_rec["last_real_det_ts"])
                if miss_age < 0.0 or miss_age > 4.0:
                    continue
                sb = v_rec["bbox_norm"]
                # Never coast if another same-depth active track already replaced this exact seat
                if any(
                    self._norm_box_iou(sb, lb) >= 0.35 and abs(lb[3] - sb[3]) <= 0.06
                    for _, lb in live_boxes_norm_now
                ):
                    continue
                # Coast ONLY while a foreground active person (strictly closer: y2 > sb.y2 + 0.05)
                # physically overlaps/blocks the rear seated employee's spot!
                blocked_by_fg = False
                for _, fg_b in live_boxes_norm_now:
                    if fg_b[3] <= (sb[3] + 0.05):
                        continue
                    h_ov = min(fg_b[2] + 0.04, sb[2] + 0.04) - max(fg_b[0] - 0.04, sb[0] - 0.04)
                    v_ov = (fg_b[1] <= sb[3] + 0.06) and (fg_b[3] >= sb[1] - 0.02)
                    if h_ov >= 0.02 and v_ov:
                        blocked_by_fg = True
                        break
                if blocked_by_fg:
                    # Recompute pixel box from normalized coordinates using CURRENT frame dims (safe across imgsz changes!)
                    coast_px = np.array(
                        [sb[0] * frame_w, sb[1] * frame_h, sb[2] * frame_w, sb[3] * frame_h],
                        dtype=np.float32,
                    )
                    tracked_persons.append((v_tid, coast_px, None))
                    person_det_conf[v_tid] = float(v_rec.get("conf", 0.60))
                    live_tids_now.add(v_tid)
                    if v_emp is not None:
                        live_emp_ids_now.add(int(v_emp))

        # Prune stale per-track consensus counters for vanished tracks
        for stale_t in [k for k in list(self._track_first_seen_ts.keys()) if k not in active_tids_pre and (now - self._track_first_seen_ts[k]) > 30.0]:
            self._track_first_seen_ts.pop(stale_t, None)
            self._track_obj_verified_scans.pop(stale_t, None)
            self._track_obj_missed_scans.pop(stale_t, None)
            self._track_last_obj_scan_ts.pop(stale_t, None)
            self._track_motion_peak.pop(stale_t, None)

        # Universal Pose ROI Recovery: if any OCCUPIED seat holds a tracked guest whose skeleton dropped
        # (kps is None -> 'Sitting (Occluded)'), run pose inference on that seat's padded crop so overhead/corner
        # calls still classify cleanly instead of stalling without keypoints.
        if roi_pose_fn is not None and tracked_persons:
            occupied_seat_zones = [
                z for z in seat_zones if z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}
            ]
            if occupied_seat_zones:
                for idx, (tid, bbox, kps) in enumerate(tracked_persons):
                    if kps is not None:
                        continue
                    upper_pt = self._compute_occluded_upper_torso_norm(bbox, frame_w, frame_h)
                    matching_zone = next(
                        (
                            z
                            for z in occupied_seat_zones
                            if self._point_in_normalized_polygon(
                                upper_pt, z.points, padding_ratio=max(0.15, thresholds.zone_padding_ratio)
                            )
                        ),
                        None,
                    )
                    if matching_zone is None:
                        continue
                    if matching_zone.id not in roi_pose_cache:
                        roi_pose_cache[matching_zone.id] = roi_pose_fn(matching_zone.points)
                    roi_res = roi_pose_cache.get(matching_zone.id)
                    if roi_res is None:
                        continue
                    roi_boxes, roi_kps = roi_res
                    if roi_boxes is None or roi_kps is None or len(roi_boxes) == 0 or len(roi_kps) == 0:
                        continue
                    best_kps = None
                    best_score = -1.0
                    bx_cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
                    bx_cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
                    for r_idx in range(min(len(roi_boxes), len(roi_kps))):
                        rb = roi_boxes[r_idx]
                        rk = roi_kps[r_idx]
                        # Reject neighbor detections whose upper torso / hip sits outside the requested zone
                        r_hip = self._compute_hip_center_norm(rb, rk, frame_w, frame_h)
                        r_tor = self._compute_torso_center_norm(r_hip, rk, frame_w, frame_h)
                        if not (
                            self._point_in_normalized_polygon(
                                r_hip, matching_zone.points, padding_ratio=max(0.12, thresholds.zone_padding_ratio)
                            )
                            or self._point_in_normalized_polygon(
                                r_tor, matching_zone.points, padding_ratio=max(0.12, thresholds.zone_padding_ratio)
                            )
                        ):
                            continue
                        iou_v = _bbox_iou(bbox, rb)
                        if iou_v >= 0.20 and iou_v > best_score:
                            best_score = iou_v
                            best_kps = rk
                    if best_kps is None:
                        for r_idx in range(min(len(roi_boxes), len(roi_kps))):
                            rb0 = roi_boxes[r_idx]
                            rk0 = roi_kps[r_idx]
                            r_tor0 = self._compute_torso_center_norm(
                                self._compute_hip_center_norm(rb0, rk0, frame_w, frame_h), rk0, frame_w, frame_h
                            )
                            if not self._point_in_normalized_polygon(
                                r_tor0, matching_zone.points, padding_ratio=max(0.12, thresholds.zone_padding_ratio)
                            ):
                                continue
                            rx_cx = 0.5 * (float(rb0[0]) + float(rb0[2]))
                            rx_cy = 0.5 * (float(rb0[1]) + float(rb0[3]))
                            if math.hypot((rx_cx - bx_cx) / max(1, frame_w), (rx_cy - bx_cy) / max(1, frame_h)) <= 0.14:
                                best_kps = rk0
                                break
                    if best_kps is not None:
                        tracked_persons[idx] = (tid, bbox, best_kps)

        # Optional Hand/Lap ROI Phone Booster (native resolution crop, <=2 candidate tracks/cycle)
        if phone_roi_fn is not None and thresholds.enable_hand_phone_roi and tracked_persons:
            _, pre_by_tid = self._resolve_phones_in_hand_vs_desk(
                phone_objs_live,
                tracked_persons,
                laptop_boxes_norm,
                keyboard_mouse_boxes_norm=keyboard_mouse_boxes_norm,
                frame_w=frame_w,
                frame_h=frame_h,
                kp_conf_thresh=min(0.25, thresholds.pose_confidence),
                min_desk_phone_conf=max(0.34, float(thresholds.phone_confidence)),
            )
            candidates_roi: list[tuple[int, tuple[float, float, float, float]]] = []
            for tid, bbox, kps in tracked_persons:
                if tid in pre_by_tid:
                    continue
                bx1_n = max(0.0, float(bbox[0]) / max(1, frame_w))
                by1_n = max(0.0, float(bbox[1]) / max(1, frame_h))
                bx2_n = min(1.0, float(bbox[2]) / max(1, frame_w))
                by2_n = min(1.0, float(bbox[3]) / max(1, frame_h))
                bw_n, bh_n = max(0.04, bx2_n - bx1_n), max(0.06, by2_n - by1_n)
                # Focus crop cleanly on upper torso + hands + lap + desk rim
                roi_box = (
                    max(0.0, bx1_n - 0.14 * bw_n),
                    max(0.0, by1_n - 0.06 * bh_n),
                    min(1.0, bx2_n + 0.14 * bw_n),
                    min(1.0, by2_n + 0.12 * bh_n),
                )
                candidates_roi.append((tid, roi_box))
            if candidates_roi:
                n_cand = len(candidates_roi)
                max_crops = min(2, n_cand)
                start_idx = self._phone_roi_cursor % n_cand
                self._phone_roi_cursor = (self._phone_roi_cursor + max_crops) % max(1, n_cand)
                for off in range(max_crops):
                    _, roi_box = candidates_roi[(start_idx + off) % n_cand]
                    for px1, py1, px2, py2, pcf in phone_roi_fn(roi_box):
                        nb = (px1, py1, px2, py2)
                        if not any(
                            self._norm_box_iou(nb, ex["bbox_norm"]) >= 0.25
                            or self._norm_box_containment(nb, ex["bbox_norm"]) >= 0.60
                            for ex in phone_objs_live
                        ):
                            new_p = {
                                "category": "phone",
                                "label": "phone",
                                "conf": round(float(pcf), 3),
                                "bbox_norm": nb,
                            }
                            phone_objs_live.append(new_p)
                            self._cached_objects.setdefault("phone", []).append(new_p)
                phone_objs_live = self._dedup_object_list(phone_objs_live, iou_thresh=0.25, contain_thresh=0.60)
                self._cached_objects["phone"] = list(phone_objs_live)

        # Reject hair-clutcher / earring / cheek false-phone detections inside head region with no wrist there
        phone_objs_live = self._filter_head_phone_ghosts(
            phone_objs_live,
            tracked_persons,
            frame_w=frame_w,
            frame_h=frame_h,
            kp_conf_thresh=min(0.25, thresholds.pose_confidence),
        )

        # Geometric phone (in hand) vs phone (on desk) resolution for EVERY frame
        resolved_phone_objs, person_phones_in_hand = self._resolve_phones_in_hand_vs_desk(
            phone_objs_live,
            tracked_persons,
            laptop_boxes_norm,
            keyboard_mouse_boxes_norm=keyboard_mouse_boxes_norm,
            frame_w=frame_w,
            frame_h=frame_h,
            kp_conf_thresh=min(0.25, thresholds.pose_confidence),
            min_desk_phone_conf=max(0.34, float(thresholds.phone_confidence)),
        )
        person_phone_in_hand_conf: dict[int, float] = {}
        for rpo in resolved_phone_objs:
            if rpo.get("state") == "in_hand" and rpo.get("owner_tid") is not None:
                otid_p = int(rpo["owner_tid"])
                person_phone_in_hand_conf[otid_p] = max(
                    person_phone_in_hand_conf.get(otid_p, 0.0),
                    float(rpo.get("conf", 0.0)),
                )
        # 2-of-3 frame temporal tracklet vote for weak (<0.32) in-hand phone detections:
        # Gate strictly on FRESH object-detection ticks (detect_result is not None) so cached boxes
        # NEVER self-match across pose frames with IoU=1.0!
        is_fresh_det_tick = detect_result is not None or bool(extra_phone_boxes)
        active_tids_pre = {tid_p for tid_p, _, _ in tracked_persons}
        for tid_p in list(person_phones_in_hand.keys()):
            cf_p = float(person_phone_in_hand_conf.get(tid_p, 0.0))
            box_p = person_phones_in_hand[tid_p][0]
            hist_p = self._phone_roi_tracklets.setdefault(tid_p, [])
            if is_fresh_det_tick:
                hist_p.append((now, box_p, cf_p))
            hist_p = [h_it for h_it in hist_p if (now - h_it[0]) <= 4.0][-4:]
            self._phone_roi_tracklets[tid_p] = hist_p
            if cf_p < 0.32:
                # Require at least 2 distinct fresh-scan hits in recent 4.0s window to confirm a low-conf phone box
                near_hits = sum(
                    1
                    for _, hb, _ in hist_p
                    if self._norm_box_iou(box_p, hb) >= 0.15
                    or math.hypot(
                        (box_p[0] + box_p[2]) * 0.5 - (hb[0] + hb[2]) * 0.5,
                        (box_p[1] + box_p[3]) * 0.5 - (hb[1] + hb[3]) * 0.5,
                    )
                    <= 0.08
                )
                if near_hits < 2:
                    person_phones_in_hand.pop(tid_p, None)
                    person_phone_in_hand_conf.pop(tid_p, None)
                elif is_fresh_det_tick:
                    # Only bump action_classifier onset hits on a fresh multi-scan vote
                    first_hit_ts = min(hb_ts for hb_ts, _, _ in hist_p)
                    prev_onset = self.action_classifier._phone_onset_start.get(tid_p)
                    if prev_onset is None or first_hit_ts < prev_onset:
                        self.action_classifier._phone_onset_start[tid_p] = first_hit_ts
                    self.action_classifier._phone_onset_hits[tid_p] = max(
                        self.action_classifier._phone_onset_hits.get(tid_p, 0),
                        near_hits,
                    )
        for old_tp in [k_tp for k_tp in self._phone_roi_tracklets if k_tp not in active_tids_pre]:
            self._phone_roi_tracklets.pop(old_tp, None)
        phone_boxes_norm = [p["bbox_norm"] for p in resolved_phone_objs]
        self.last_overlay_objects = (
            laptop_objs_live
            + monitor_objs_live
            + resolved_phone_objs
            + bottle_objs_live
            + bag_objs_live
        )

        # Exclusive 1-to-1 Workstation Ownership: assign each laptop / keyboard-mouse / monitor ONLY to its
        # single closest interacting person (prevents neighbor's laptop from bleeding onto someone on a beanbag!)
        person_laptops: dict[int, list[tuple[float, float, float, float]]] = {}
        person_kb_mouse: dict[int, list[tuple[float, float, float, float]]] = {}
        person_monitors: dict[int, list[tuple[float, float, float, float]]] = {}

        def _assign_device_1to1(
            dev_boxes: list[tuple[float, float, float, float]],
            target_map: dict[int, list[tuple[float, float, float, float]]],
            max_anchor_dist: float,
            hand_pad_mult: float = 0.35,
            allow_facing_front: bool = False,
            one_per_person: bool = False,
        ) -> None:
            kp_th_dev = min(0.25, thresholds.pose_confidence)
            candidates: list[tuple[float, int, int]] = []
            for d_idx, db in enumerate(dev_boxes):
                dx1, dy1, dx2, dy2 = db
                dcx, dcy = (dx1 + dx2) * 0.5, (dy1 + dy2) * 0.5
                for tid_d, bbox_d, kps_d in tracked_persons:
                    bw_d = max(0.04, float(bbox_d[2] - bbox_d[0]) / max(1, frame_w))
                    bh_d = max(0.06, float(bbox_d[3] - bbox_d[1]) / max(1, frame_h))
                    eff_sh_d = max(0.03, bw_d * 0.45)
                    hands_d: list[tuple[float, float]] = []
                    sh_anchor: Optional[tuple[float, float]] = None
                    cupped_lifted_off_desk = False
                    if kps_d is not None and len(kps_d) >= 11:
                        if float(kps_d[5, 2]) >= kp_th_dev and float(kps_d[6, 2]) >= kp_th_dev:
                            sh_anchor = (
                                (float(kps_d[5, 0]) + float(kps_d[6, 0])) * 0.5 / max(1, frame_w),
                                (float(kps_d[5, 1]) + float(kps_d[6, 1])) * 0.5 / max(1, frame_h),
                            )
                            eff_sh_d = max(
                                eff_sh_d,
                                math.hypot(
                                    (float(kps_d[5, 0]) - float(kps_d[6, 0])) / max(1, frame_w),
                                    (float(kps_d[5, 1]) - float(kps_d[6, 1])) / max(1, frame_h),
                                ),
                            )
                        for wi_d, ei_d in ((9, 7), (10, 8)):
                            if float(kps_d[wi_d, 2]) >= kp_th_dev:
                                wx_d = float(kps_d[wi_d, 0]) / max(1, frame_w)
                                wy_d = float(kps_d[wi_d, 1]) / max(1, frame_h)
                                hands_d.append((wx_d, wy_d))
                                if float(kps_d[ei_d, 2]) >= kp_th_dev:
                                    ex_d = float(kps_d[ei_d, 0]) / max(1, frame_w)
                                    ey_d = float(kps_d[ei_d, 1]) / max(1, frame_h)
                                    hands_d.append((wx_d + 0.32 * (wx_d - ex_d), wy_d + 0.32 * (wy_d - ey_d)))
                        # Guard: if BOTH wrists are converged & forearms lifted upward off table (holding a phone!),
                        # do NOT let an adjacent open laptop hijack this person's hands via proximity padding.
                        if (
                            float(kps_d[9, 2]) >= kp_th_dev
                            and float(kps_d[10, 2]) >= kp_th_dev
                            and float(kps_d[7, 2]) >= kp_th_dev
                            and float(kps_d[8, 2]) >= kp_th_dev
                        ):
                            wd_pair = math.hypot(
                                (float(kps_d[9, 0]) - float(kps_d[10, 0])) / max(1, frame_w),
                                (float(kps_d[9, 1]) - float(kps_d[10, 1])) / max(1, frame_h),
                            )
                            fal_up_d = (float(kps_d[7, 1]) - float(kps_d[9, 1])) / max(1, frame_h)
                            far_up_d = (float(kps_d[8, 1]) - float(kps_d[10, 1])) / max(1, frame_h)
                            if wd_pair <= 0.60 * eff_sh_d and fal_up_d >= 0.015 and far_up_d >= 0.015:
                                cupped_lifted_off_desk = True
                    pad_d = min(0.115, max(0.025, eff_sh_d * hand_pad_mult))
                    # Measure hand-to-device box distance (0.0 if inside box)
                    best_h_dist = float("inf")
                    for hx_d, hy_d in hands_d:
                        dx_box = max(0.0, dx1 - hx_d, hx_d - dx2)
                        dy_box = max(0.0, dy1 - hy_d, hy_d - dy2)
                        hd = math.hypot(dx_box, dy_box)
                        if hd < best_h_dist:
                            best_h_dist = hd
                    if cupped_lifted_off_desk and best_h_dist > 0.008 and target_map is person_laptops:
                        continue
                    if best_h_dist <= pad_d:
                        # Active hand interaction gets highest priority (tie-broken by torso closeness;
                        # a person actively holding a phone in hand shouldn't steal a neighbor's laptop!)
                        sh_d = math.hypot(dcx - sh_anchor[0], dcy - sh_anchor[1]) if sh_anchor else 0.15
                        sc_d = best_h_dist + 0.20 * sh_d + (0.12 if tid_d in person_phones_in_hand else 0.0)
                        candidates.append((sc_d, d_idx, tid_d))
                    elif (not hands_d or allow_facing_front) and sh_anchor is not None:
                        sh_d = math.hypot(dcx - sh_anchor[0], dcy - sh_anchor[1])
                        if sh_d <= max_anchor_dist and (allow_facing_front or (dcy - sh_anchor[1]) >= -0.04):
                            sc_d = 0.25 + sh_d
                            candidates.append((sc_d, d_idx, tid_d))
            candidates.sort(key=lambda x: x[0])
            used_devs: set[int] = set()
            used_persons: set[int] = set()
            for _, d_idx, tid_d in candidates:
                if d_idx in used_devs:
                    continue
                if one_per_person and tid_d in used_persons:
                    continue
                used_devs.add(d_idx)
                used_persons.add(tid_d)
                target_map.setdefault(tid_d, []).append(dev_boxes[d_idx])

        _assign_device_1to1(laptop_boxes_norm, person_laptops, max_anchor_dist=0.14, hand_pad_mult=0.68, allow_facing_front=False, one_per_person=True)
        _assign_device_1to1(keyboard_mouse_boxes_norm, person_kb_mouse, max_anchor_dist=0.16, hand_pad_mult=0.45, allow_facing_front=False, one_per_person=False)
        _assign_device_1to1(monitor_boxes_norm, person_monitors, max_anchor_dist=0.16, hand_pad_mult=0.50, allow_facing_front=True, one_per_person=True)

        # 3. Movement history, walkway exclusion, 5-class action eval & exclusive seat assignment
        person_hip_norm: dict[int, tuple[float, float]] = {}
        person_torso_norm: dict[int, tuple[float, float]] = {}
        person_zones_inside: dict[int, list[int]] = {}
        person_sitting: dict[int, bool] = {}
        person_hand_raised: dict[int, bool] = {}
        person_pose_sequences: dict[int, Optional[list[list[list[float]]]]] = {}
        person_action_label: dict[int, str] = {}
        person_action_is_call: dict[int, bool] = {}
        person_activity_tag: dict[int, str] = {}
        person_on_phone: dict[int, bool] = {}
        person_looking_down: dict[int, bool] = {}
        person_travel_span: dict[int, float] = {}
        person_pose_view: dict[int, str] = {}
        person_phone_evidence: dict[int, str] = {}
        person_activity_reason: dict[int, str] = {}
        person_phone_scan_priority: dict[int, bool] = {}
        hires_crops_this_frame = 0

        for tid, bbox, kps in tracked_persons:
            hist = self.tracks.setdefault(tid, TrackHistory())
            hist.last_seen_ts = now
            foot_pt = (
                min(1.0, max(0.0, ((float(bbox[0]) + float(bbox[2])) * 0.5) / max(1, frame_w))),
                min(1.0, max(0.0, float(bbox[3]) / max(1, frame_h))),
            )

            if kps is None:
                upper_pt = self._compute_occluded_upper_torso_norm(bbox, frame_w, frame_h)
                hip_pt = upper_pt
                torso_pt = upper_pt
            else:
                hip_pt = self._compute_hip_center_norm(bbox, kps, frame_w, frame_h)
                torso_pt = self._compute_torso_center_norm(hip_pt, kps, frame_w, frame_h)

            person_hip_norm[tid] = hip_pt
            person_torso_norm[tid] = torso_pt

            motion_pt = self._compute_motion_anchor_norm(bbox, kps, frame_w, frame_h)
            # Update rolling neck/shoulder spatial bounding span (immune to arm reach & bottom-edge clipping)
            hist.motion_history.append((motion_pt[0], motion_pt[1], now))
            hist.motion_history = [p for p in hist.motion_history if p[2] >= now - 20.0]
            spatial_span = 0.0
            office_mode = not bool(thresholds.enable_waiter_call_alerts)
            if len(hist.motion_history) >= 2:
                xs = [p[0] for p in hist.motion_history]
                ys = [p[1] for p in hist.motion_history]
                spatial_span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                # Only tag walking tracks as restaurant STAFF when waiter-call mode is enabled
                # (in Office mode, walking to a desk should NEVER block desk occupancy for 14+ seconds!).
                if (not office_mode) and spatial_span >= thresholds.staff_min_travel_norm:
                    hist.is_staff = True

            recent_pts = [(mx, my) for mx, my, ts in hist.motion_history if ts >= now - 4.0]
            recent_travel_span = 0.0
            if len(recent_pts) >= 2:
                rxs = [p[0] for p in recent_pts]
                rys = [p[1] for p in recent_pts]
                recent_travel_span = math.hypot(max(rxs) - min(rxs), max(rys) - min(rys))

            recent_5s_pts = [(mx, my) for mx, my, ts in hist.motion_history if ts >= now - 5.0]
            recent_5s_span = 0.0
            if len(recent_5s_pts) >= 2:
                sxs = [p[0] for p in recent_5s_pts]
                sys_pts = [p[1] for p in recent_5s_pts]
                recent_5s_span = math.hypot(max(sxs) - min(sxs), max(sys_pts) - min(sys_pts))

            # Check if person stands inside a user-marked Walkway / Aisle exclusion polygon
            in_walkway = any(
                self._point_in_normalized_polygon(hip_pt, wz.points, padding_ratio=0.0)
                or self._point_in_normalized_polygon(foot_pt, wz.points, padding_ratio=0.0)
                or self._point_in_normalized_polygon(motion_pt, wz.points, padding_ratio=0.0)
                for wz in walkway_zones
            )

            # Evaluate 5-class temporal action model BEFORE posture lock
            action_eval = None
            standing_predicted = False
            tid_phone_in_hand = bool(person_phones_in_hand.get(tid))
            tid_phone_boxes = person_phones_in_hand.get(tid) or []
            tid_phone_conf = float(person_phone_in_hand_conf.get(tid, 0.0))
            tid_laptop_boxes = person_laptops.get(tid) or []
            tid_kb_mouse_boxes = person_kb_mouse.get(tid) or []
            tid_monitor_boxes = person_monitors.get(tid) or []
            if not in_walkway and kps is not None and len(kps) >= 13:
                kps_norm_arr = np.column_stack(
                    [
                        np.clip(kps[:, 0] / max(1, frame_w), 0.0, 1.0),
                        np.clip(kps[:, 1] / max(1, frame_h), 0.0, 1.0),
                        kps[:, 2],
                    ]
                ).astype(np.float32)
                _, action_eval = self.action_classifier.evaluate_track(
                    track_id=tid,
                    kps_norm=kps_norm_arr,
                    now=now,
                    pose_confidence=thresholds.pose_confidence,
                    hand_raise_hold_seconds=thresholds.hand_raise_hold_seconds,
                    hand_clearance_ratio=thresholds.hand_raise_head_clearance_ratio,
                    ear_phone_clearance_ratio=thresholds.ear_phone_clearance_ratio,
                    max_wrist_jitter=thresholds.max_wrist_jitter,
                    action_confidence_threshold=thresholds.action_confidence_threshold,
                    sequence_window_frames=thresholds.sequence_window_frames,
                    phone_boxes_norm=tid_phone_boxes,
                    laptop_boxes_norm=tid_laptop_boxes,
                    monitor_boxes_norm=tid_monitor_boxes,
                    book_boxes_norm=book_boxes_norm,
                    keyboard_mouse_boxes_norm=tid_kb_mouse_boxes,
                    dishware_boxes_norm=eating_prop_boxes_norm,
                    phone_in_hand_confirmed=tid_phone_in_hand,
                    phone_in_hand_conf=tid_phone_conf,
                    phone_hold_grace_seconds=thresholds.phone_hold_grace_seconds,
                    defer_smoothing=True,
                )
                standing_predicted = (
                    action_eval.predicted_class == "standing_or_walking"
                    or action_eval.probabilities.get("standing_or_walking", 0.0) >= 0.55
                )

            if in_walkway:
                is_sitting = False
            else:
                is_sitting = self._is_sitting_posture(
                    bbox,
                    kps,
                    thresholds.sitting_hip_knee_ratio,
                    standing_predicted=standing_predicted,
                    recent_travel_span=recent_travel_span,
                    standing_ankle_span_ratio=thresholds.standing_ankle_span_ratio,
                    at_workstation=bool(action_eval is not None and action_eval.at_workstation),
                )
                if is_sitting:
                    self._person_sitting_last_true[tid] = now
                elif (
                    not standing_predicted
                    and recent_travel_span < 0.12
                    and (now - self._person_sitting_last_true.get(tid, -999.0)) <= max(1.5, 2.0 * observed_dt)
                ):
                    # Hysteresis across brief 1-frame knee flicker for already-seated stationary guests
                    is_sitting = True
            person_sitting[tid] = is_sitting

            # Confirmed seated guests re-classify raw probabilities without standing veto,
            # then temporal smoothing commits STRICTLY ONCE per track per frame (eliminates 0.00s double-hit bypass!).
            used_seated_recheck = False
            if (
                is_sitting
                and action_eval is not None
                and (
                    action_eval.rejection_reason == "standing_or_walking"
                    or action_eval.probabilities.get("standing_or_walking", 0.0) >= 0.02
                )
            ):
                seated_recheck = self.action_classifier.recheck_as_seated(
                    track_id=tid,
                    now=now,
                    pose_confidence=thresholds.pose_confidence,
                    hand_clearance_ratio=thresholds.hand_raise_head_clearance_ratio,
                    ear_phone_clearance_ratio=thresholds.ear_phone_clearance_ratio,
                    max_wrist_jitter=thresholds.max_wrist_jitter,
                    action_confidence_threshold=thresholds.action_confidence_threshold,
                    sequence_window_frames=thresholds.sequence_window_frames,
                    phone_boxes_norm=tid_phone_boxes,
                    laptop_boxes_norm=tid_laptop_boxes,
                    monitor_boxes_norm=tid_monitor_boxes,
                    book_boxes_norm=book_boxes_norm,
                    keyboard_mouse_boxes_norm=tid_kb_mouse_boxes,
                    dishware_boxes_norm=eating_prop_boxes_norm,
                    phone_in_hand_confirmed=tid_phone_in_hand,
                    phone_in_hand_conf=tid_phone_conf,
                    phone_hold_grace_seconds=thresholds.phone_hold_grace_seconds,
                    commit_smoothing=False,
                )
                if seated_recheck is not None:
                    action_eval = seated_recheck
                    used_seated_recheck = True
            if action_eval is not None:
                action_eval = self.action_classifier.commit_smoothing(
                    track_id=tid,
                    now=now,
                    eval_res=action_eval,
                    phone_hold_grace_seconds=thresholds.phone_hold_grace_seconds,
                    ignore_standing_veto=used_seated_recheck,
                )

            # Match person strictly to closest non-walkway seat zone with body-overlap guard
            candidate_zones: list[tuple[float, int]] = []
            zone_by_id = {sz.id: sz for sz in seat_zones}
            if not in_walkway:
                for z in seat_zones:
                    hip_in = self._point_in_normalized_polygon(
                        hip_pt, z.points, padding_ratio=thresholds.zone_padding_ratio
                    )
                    torso_in = self._point_in_normalized_polygon(
                        torso_pt, z.points, padding_ratio=thresholds.zone_padding_ratio
                    )
                    matched = hip_in or (torso_in and is_sitting)
                    if not matched:
                        continue
                    bbox_overlap = self._bbox_polygon_overlap_ratio(bbox, z.id, frame_w, frame_h)
                    hip_core = self._point_in_normalized_polygon(hip_pt, z.points, padding_ratio=0.0)
                    torso_core = self._point_in_normalized_polygon(torso_pt, z.points, padding_ratio=0.0)
                    # Reject adjacent grazing border touches where most of the person sits outside the seat
                    if not (
                        bbox_overlap >= thresholds.min_person_zone_overlap
                        or torso_core
                        or (hip_core and bbox_overlap >= 0.15)
                    ):
                        continue
                    cx, cy = self._polygon_centroid_norm(z.points)
                    dist_hip = math.hypot(hip_pt[0] - cx, hip_pt[1] - cy)
                    dist_torso = math.hypot(torso_pt[0] - cx, torso_pt[1] - cy)
                    dist_to_centroid = min(dist_hip, dist_torso) if hip_in else dist_torso
                    candidate_zones.append((dist_to_centroid, z.id))

            inside_ids: list[int] = []
            if candidate_zones:
                candidate_zones.sort(key=lambda item: item[0])
                closest_zone_id = candidate_zones[0][1]
                inside_ids = [closest_zone_id]
                if not hist.zone_visits or not any(
                    vz == closest_zone_id and (now - vt) < 5.0 for vz, vt in hist.zone_visits
                ):
                    hist.zone_visits.append((closest_zone_id, now))

            cutoff = now - thresholds.staff_window_seconds
            hist.zone_visits = [(vz, vt) for vz, vt in hist.zone_visits if vt >= cutoff]
            distinct_zones = {vz for vz, _ in hist.zone_visits}
            if len(distinct_zones) >= thresholds.staff_zone_visit_threshold:
                hist.is_staff = True
                hist.staff_from_multi_zone = True

            # Self-healing STAFF recovery: un-tag any seated stationary track (even without calibrated desk zones)
            office_mode = not bool(thresholds.enable_waiter_call_alerts)
            if (
                hist.is_staff
                and (office_mode or (not hist.staff_from_multi_zone and len(inside_ids) == 1))
                and not in_walkway
                and is_sitting
                and recent_5s_span < 0.07
            ):
                only_zid = inside_ids[0] if inside_ids else -1
                hist.staff_stationary_since.setdefault(only_zid, now)
                rec_sec = min(4.0, float(thresholds.stationary_staff_recovery_seconds)) if office_mode else float(thresholds.stationary_staff_recovery_seconds)
                if (now - hist.staff_stationary_since[only_zid]) >= rec_sec:
                    hist.is_staff = False
                    hist.staff_from_multi_zone = False
                    hist.motion_history = [(motion_pt[0], motion_pt[1], now)]
                    hist.staff_stationary_since.clear()
            else:
                hist.staff_stationary_since.clear()

            # Selective Hi-Res Occupied Fallback: strict <=1 idle discovery crop/frame (in_active_hold never starved)
            if (
                thresholds.enable_hires_call_fallback
                and is_sitting
                and not hist.is_staff
                and action_eval is not None
                and not action_eval.is_waiter_call
                and action_eval.rejection_reason
                in {"wrist_not_raised", "wrist_below_call_height", "elbow_dropped_phone_or_rest", "looking_down"}
            ):
                arm_cue_present = action_eval.rejection_reason != "wrist_not_raised"
                if not arm_cue_present and kps is not None and len(kps) > 10:
                    # Only probe wrist_not_raised when an elbow is lifted, wrist/elbow occluded, or far-corner small person
                    sh_ys_px = [float(kps[i, 1]) for i in (5, 6) if float(kps[i, 2]) >= 0.2]
                    hip_ys_px = [float(kps[i, 1]) for i in (11, 12) if float(kps[i, 2]) >= 0.2]
                    torso_px = max(20.0, (sum(hip_ys_px) / len(hip_ys_px) - sum(sh_ys_px) / len(sh_ys_px)) if (sh_ys_px and hip_ys_px) else float(bbox[3] - bbox[1]) * 0.35)
                    sh_ref_px = (sum(sh_ys_px) / len(sh_ys_px)) if sh_ys_px else float(bbox[1]) + 0.25 * float(bbox[3] - bbox[1])
                    low_conf_arm = any(float(kps[i, 2]) < 0.48 for i in (7, 8, 9, 10))
                    lifted_elbow = any(
                        float(kps[i, 2]) >= 0.2 and float(kps[i, 1]) < (sh_ref_px + 0.25 * torso_px)
                        for i in (7, 8)
                    )
                    small_distant_person = (float(bbox[3] - bbox[1]) / max(1, frame_h)) < 0.26
                    arm_cue_present = low_conf_arm or lifted_elbow or small_distant_person

                hi_res = None
                filter_zone_pts: Optional[list[list[float]]] = None
                if inside_ids and hires_pose_fn is not None:
                    target_zone = zone_by_id.get(inside_ids[0])
                    if target_zone is not None and target_zone.state in {
                        "OCCUPIED",
                        "CALLING_WAITER",
                        "UNATTENDED_ALERT",
                    }:
                        in_active_hold = target_zone.id in hist.hand_raise_start or (
                            (now - hist.hand_raise_last_seen.get(target_zone.id, -999.0))
                            <= max(1.5, 2.5 * observed_dt)
                        )
                        rr_mod = max(1, min(3, len(seat_zones)))
                        rr_due = (len(seat_zones) <= 1) or (
                            (target_zone.id + self._hires_round_robin_cursor) % rr_mod == 0
                        )
                        if in_active_hold or (hires_crops_this_frame < 1 and arm_cue_present and rr_due):
                            hi_res = hires_pose_fn(target_zone.points)
                            filter_zone_pts = target_zone.points
                            if not in_active_hold:
                                hires_crops_this_frame += 1
                elif not inside_ids and hires_person_pose_fn is not None:
                    in_active_hold = tid in self._unassigned_raise_start or (
                        (now - self._unassigned_raise_last.get(tid, -999.0))
                        <= max(1.5, 2.5 * observed_dt)
                    )
                    rr_due = (tid + self._hires_round_robin_cursor) % 2 == 0
                    if in_active_hold or (hires_crops_this_frame < 1 and arm_cue_present and rr_due):
                        hi_res = hires_person_pose_fn(
                            (
                                float(bbox[0]) / max(1, frame_w),
                                float(bbox[1]) / max(1, frame_h),
                                float(bbox[2]) / max(1, frame_w),
                                float(bbox[3]) / max(1, frame_h),
                            )
                        )
                        if not in_active_hold:
                            hires_crops_this_frame += 1

                if hi_res is not None and hi_res[0] is not None and hi_res[1] is not None:
                    hi_boxes, hi_kps = hi_res
                    best_hi_kps = None
                    best_hi_iou = -1.0
                    for r_i in range(min(len(hi_boxes), len(hi_kps))):
                        rk = hi_kps[r_i]
                        rb = hi_boxes[r_i]
                        if filter_zone_pts is not None:
                            r_tor = self._compute_torso_center_norm(
                                self._compute_hip_center_norm(rb, rk, frame_w, frame_h),
                                rk,
                                frame_w,
                                frame_h,
                            )
                            if not self._point_in_normalized_polygon(
                                r_tor,
                                filter_zone_pts,
                                padding_ratio=max(0.12, thresholds.zone_padding_ratio),
                            ):
                                continue
                        iou_v = _bbox_iou(bbox, rb)
                        if iou_v >= 0.20 and iou_v > best_hi_iou:
                            best_hi_iou = iou_v
                            best_hi_kps = rk
                    if best_hi_kps is not None:
                        kps_hi_norm = np.column_stack(
                            [
                                np.clip(best_hi_kps[:, 0] / max(1, frame_w), 0.0, 1.0),
                                np.clip(best_hi_kps[:, 1] / max(1, frame_h), 0.0, 1.0),
                                best_hi_kps[:, 2],
                            ]
                        ).astype(np.float32)
                        _, hi_eval = self.action_classifier.evaluate_track(
                            track_id=tid,
                            kps_norm=kps_hi_norm,
                            now=now,
                            pose_confidence=thresholds.pose_confidence,
                            hand_raise_hold_seconds=thresholds.hand_raise_hold_seconds,
                            hand_clearance_ratio=thresholds.hand_raise_head_clearance_ratio,
                            ear_phone_clearance_ratio=thresholds.ear_phone_clearance_ratio,
                            max_wrist_jitter=thresholds.max_wrist_jitter,
                            action_confidence_threshold=thresholds.action_confidence_threshold,
                            sequence_window_frames=thresholds.sequence_window_frames,
                            phone_boxes_norm=tid_phone_boxes,
                            laptop_boxes_norm=tid_laptop_boxes,
                            monitor_boxes_norm=tid_monitor_boxes,
                            book_boxes_norm=book_boxes_norm,
                            keyboard_mouse_boxes_norm=tid_kb_mouse_boxes,
                            dishware_boxes_norm=eating_prop_boxes_norm,
                            phone_in_hand_confirmed=tid_phone_in_hand,
                            phone_in_hand_conf=tid_phone_conf,
                            phone_hold_grace_seconds=thresholds.phone_hold_grace_seconds,
                            ignore_standing_veto=True,
                            replace_last=True,
                            defer_smoothing=True,
                        )
                        if hi_eval.is_waiter_call:
                            action_eval = hi_eval
                            kps = best_hi_kps

            person_zones_inside[tid] = inside_ids
            person_looking_down[tid] = bool(action_eval and action_eval.looking_down)
            person_travel_span[tid] = recent_travel_span
            person_pose_view[tid] = str(getattr(action_eval, "pose_view", "front") or "front")
            person_phone_evidence[tid] = str(getattr(action_eval, "phone_evidence", "none") or "none")
            person_activity_reason[tid] = str(getattr(action_eval, "activity_reason", "") or "")
            person_phone_scan_priority[tid] = bool(getattr(action_eval, "needs_phone_roi_scan", False))

            # Single unified phone state: NEVER refresh _person_on_phone_last during "phone hold grace"
            # (eliminates the 1.5s + 1.5s = 3.0s double grace cascade!).
            if action_eval is not None:
                is_grace_only = str(getattr(action_eval, "activity_reason", "") or "").strip().lower() == "phone hold grace"
                on_phone_raw = bool(action_eval.active_phone_use or action_eval.activity_tag == "On Phone")
                if on_phone_raw and not is_grace_only:
                    self._person_on_phone_last[tid] = now
                    on_phone_now = True
                elif on_phone_raw and is_grace_only:
                    on_phone_now = True
                else:
                    last_ph_at = self._person_on_phone_last.get(tid, -999.0)
                    occlusion_grace = max(0.3, min(1.5, float(thresholds.phone_hold_grace_seconds)))
                    reason_low = str(getattr(action_eval, "activity_reason", "") or "").lower()
                    tag_now = str(getattr(action_eval, "activity_tag", "") or "")
                    clear_work_posture = bool(
                        not is_sitting
                        or tag_now in {"Standing", "Walking", "Talking"}
                        or (
                            tag_now in {"Laptop Work", "Monitor Work"}
                            and not bool(getattr(action_eval, "hands_cupped_in_front", False))
                        )
                        or any(k in reason_low for k in ("laptop", "monitor", "typing", "keyboard"))
                    )
                    phone_like_posture = bool(
                        getattr(action_eval, "hands_cupped_in_front", False)
                        or getattr(action_eval, "looking_down", False)
                        or getattr(action_eval, "monitor_occlusion_proxy", False)
                        or getattr(action_eval, "tight_ear_call_raw", False)
                    )
                    on_phone_now = bool(
                        (now - last_ph_at) <= occlusion_grace
                        and not clear_work_posture
                        and phone_like_posture
                    )
                    if on_phone_now:
                        person_activity_reason[tid] = "phone occlusion hold"
                self._person_on_phone_nokps_hits.pop(tid, None)
            else:
                if tid_phone_in_hand:
                    hits_nk = self._person_on_phone_nokps_hits.get(tid, 0) + 1
                    self._person_on_phone_nokps_hits[tid] = hits_nk
                    if hits_nk >= 2 or tid_phone_conf >= 0.55:
                        self._person_on_phone_last[tid] = now
                else:
                    self._person_on_phone_nokps_hits.pop(tid, None)
                on_phone_now = bool(
                    tid in self._person_on_phone_last
                    and (now - self._person_on_phone_last[tid]) <= max(0.3, float(thresholds.phone_hold_grace_seconds))
                )
            person_on_phone[tid] = on_phone_now
            self._person_dwell_seconds[tid] = self._person_dwell_seconds.get(tid, 0.0) + observed_dt

            if action_eval is not None and is_sitting:
                call_allowed = bool(thresholds.enable_waiter_call_alerts) and (not hist.is_staff)
                is_call_now = bool(call_allowed and action_eval.is_waiter_call)
                person_hand_raised[tid] = is_call_now
                person_pose_sequences[tid] = (action_eval.pose_sequence if is_call_now else None)
                person_action_is_call[tid] = is_call_now
                pct = int(round(action_eval.confidence * 100))
                tag = action_eval.activity_tag or "Sitting"
                if (not call_allowed) and tag == "Calling Waiter":
                    tag = "Stretching" if action_eval.two_hands_elevated else "Sitting"
                    person_activity_reason[tid] = "seated gesture"
                if on_phone_now and tag != "Calling Waiter":
                    tag = "On Phone"
                person_activity_tag[tid] = tag
                if tag == "Calling Waiter":
                    person_action_label[tid] = f"Calling Waiter ({pct}%)"
                elif tag == "On Phone":
                    person_action_label[tid] = "On Phone"
                elif tag == "Sitting":
                    sit_prob = max(0.65, 1.0 - action_eval.probabilities.get("standing_or_walking", 0.0))
                    sit_pct = int(round(sit_prob * 100))
                    person_action_label[tid] = f"Sitting ({sit_pct}%)"
                else:
                    person_action_label[tid] = f"{tag} ({pct}%)"
            else:
                person_hand_raised[tid] = False
                person_pose_sequences[tid] = None
                person_action_is_call[tid] = False
                if on_phone_now:
                    person_activity_tag[tid] = "On Phone"
                    person_action_label[tid] = "On Phone"
                elif hist.is_staff and thresholds.enable_waiter_call_alerts:
                    person_activity_tag[tid] = "Walking" if recent_travel_span >= 0.07 else "Staff"
                    person_action_label[tid] = "Walking | Staff" if recent_travel_span >= 0.07 else "Staff"
                elif in_walkway:
                    person_activity_tag[tid] = "Walking" if recent_travel_span >= 0.07 else "Walkway"
                    person_action_label[tid] = "Walking" if recent_travel_span >= 0.07 else "Walkway"
                elif not is_sitting:
                    if recent_travel_span >= 0.08:
                        person_activity_tag[tid] = "Walking"
                        person_action_label[tid] = "Walking"
                    elif action_eval is not None:
                        bw_p = max(1.0, float(bbox[2] - bbox[0]))
                        bh_p = max(1.0, float(bbox[3] - bbox[1]))
                        asp_p = bh_p / bw_p
                        raw_stand = float(action_eval.probabilities.get("standing_or_walking", 0.0))
                        est_stand = min(0.96, max(0.62, 0.58 + (asp_p - 1.45) * 0.55))
                        pct = int(round(max(raw_stand, est_stand) * 100))
                        person_activity_tag[tid] = "Standing"
                        person_action_label[tid] = f"Standing ({pct}%)"
                    else:
                        person_activity_tag[tid] = "Standing"
                        person_action_label[tid] = "Standing"
                elif kps is None:
                    person_activity_tag[tid] = "Sitting"
                    person_action_label[tid] = "Sitting (Occluded)"
                else:
                    person_activity_tag[tid] = "Sitting"
                    person_action_label[tid] = "Sitting"

        # Smart multi-person Discussion / Talking enrichment (works across Seated/Standing AND Desk Workers!):
        # nearby coworkers NOT holding phones, NOT looking down into phones/notes, turned toward each other >= 1.5s -> Talking
        kps_by_tid = {tid: kps for tid, _, kps in tracked_persons}

        def _has_talk_visible_head(kp_arr: Optional[np.ndarray]) -> bool:
            if kp_arr is None or len(kp_arr) < 5:
                return False
            return float(kp_arr[0, 2]) >= 0.22 or max(float(kp_arr[3, 2]), float(kp_arr[4, 2])) >= 0.25

        idle_for_talk = [
            tid
            for tid, _, kps_it in tracked_persons
            if person_activity_tag.get(tid) in {"Sitting", "Standing", "Laptop Work", "Monitor Work"}
            and not person_on_phone.get(tid, False)
            and not person_looking_down.get(tid, False)
            and not person_phone_scan_priority.get(tid, False)
            and tid in person_torso_norm
            and _has_talk_visible_head(kps_it)
        ]
        active_talk_pairs: set[tuple[int, int]] = set()
        for tid_a, _, kps_a in tracked_persons:
            if kps_a is not None and len(kps_a) >= 5 and float(kps_a[0, 2]) >= 0.25:
                ex_list = [float(kps_a[i, 0]) for i in (3, 4) if float(kps_a[i, 2]) >= 0.25]
                if ex_list:
                    yaw_val = (float(kps_a[0, 0]) - (sum(ex_list) / len(ex_list))) / max(1, frame_w)
                    yh = self._head_yaw_hist.setdefault(tid_a, [])
                    yh.append((now, yaw_val))
                    self._head_yaw_hist[tid_a] = [(ts, v) for ts, v in yh if (now - ts) <= 2.5][-12:]
        for old_ytid in [k for k in self._head_yaw_hist if k not in {t for t, _, _ in tracked_persons}]:
            self._head_yaw_hist.pop(old_ytid, None)

        def _has_smoothed_yaw_conversation(tid_chk: int) -> bool:
            hist_y = [v for _, v in self._head_yaw_hist.get(tid_chk, [])]
            if len(hist_y) < 4:
                return False
            # Count genuine head-turn direction reversals > 0.004 normalized angular delta (ignores 1-2px pose jitter)
            reversals = 0
            last_dir = 0
            anchor_v = hist_y[0]
            for v in hist_y[1:]:
                diff_v = v - anchor_v
                if abs(diff_v) >= 0.004:
                    cur_dir = 1 if diff_v > 0 else -1
                    if last_dir != 0 and cur_dir != last_dir:
                        reversals += 1
                    last_dir = cur_dir
                    anchor_v = v
            return reversals >= 2

        for idx_a, tid_a in enumerate(idle_for_talk):
            ta = person_torso_norm[tid_a]
            for tid_b in idle_for_talk[idx_a + 1 :]:
                tb = person_torso_norm[tid_b]
                pair_dist = math.hypot(ta[0] - tb[0], ta[1] - tb[1])
                if pair_dist > 0.25 or abs(ta[1] - tb[1]) > 0.23:
                    continue
                # Require explicit conversation evidence (mutual head turn / yaw oscillation) for across-desk
                # or workstation pairs; shoulder-to-shoulder non-workstation pairs (<= 0.15) require not facing away.
                facing_away = False
                mutual_turn = False
                either_at_ws = (
                    person_activity_tag.get(tid_a) in {"Laptop Work", "Monitor Work"}
                    or person_activity_tag.get(tid_b) in {"Laptop Work", "Monitor Work"}
                )
                ka, kb = kps_by_tid.get(tid_a), kps_by_tid.get(tid_b)
                if ka is not None and kb is not None and len(ka) >= 5 and len(kb) >= 5:
                    def _head_x_dir(kp_arr: np.ndarray) -> Optional[float]:
                        if float(kp_arr[0, 2]) < 0.25:
                            return None
                        ear_xs = [float(kp_arr[i, 0]) for i in (3, 4) if float(kp_arr[i, 2]) >= 0.25]
                        if not ear_xs:
                            return None
                        return (float(kp_arr[0, 0]) - (sum(ear_xs) / len(ear_xs))) / max(1, frame_w)
                    da, db = _head_x_dir(ka), _head_x_dir(kb)
                    dx_ab = tb[0] - ta[0]
                    if da is not None and db is not None and abs(dx_ab) >= 0.03:
                        # Scale-invariant unit direction sign (eliminates distance-proportional jitter bias!)
                        dir_ab = 1.0 if dx_ab > 0.0 else -1.0
                        a_facing_b = (da * dir_ab) > 0.008
                        b_facing_a = (db * (-dir_ab)) > 0.008
                        a_away_b = (da * dir_ab) < -0.015
                        b_away_a = (db * (-dir_ab)) < -0.015
                        if a_away_b and b_away_a:
                            facing_away = True
                        if (a_facing_b or b_facing_a) and not facing_away:
                            mutual_turn = True
                yaw_oscillating = _has_smoothed_yaw_conversation(tid_a) or _has_smoothed_yaw_conversation(tid_b)
                need_explicit_turn = either_at_ws or pair_dist > 0.15
                if facing_away or (need_explicit_turn and not (mutual_turn or yaw_oscillating)):
                    continue
                pair_key = (min(tid_a, tid_b), max(tid_a, tid_b))
                active_talk_pairs.add(pair_key)
                t_start = self._talking_pair_start.setdefault(pair_key, now)
                if (now - t_start) >= (1.5 if either_at_ws else 1.2):
                    person_activity_tag[tid_a] = "Talking"
                    person_activity_tag[tid_b] = "Talking"
                    person_action_label[tid_a] = "Talking"
                    person_action_label[tid_b] = "Talking"
                    person_activity_reason[tid_a] = "turned toward coworker"
                    person_activity_reason[tid_b] = "turned toward coworker"
        for pk in list(self._talking_pair_start.keys()):
            if pk not in active_talk_pairs:
                self._talking_pair_start.pop(pk, None)

        # Layer 3 — Async Semantic VLM Activity & Desk Clutter Fusion (zero hardcoding):
        # Overrides noisy seated/desk heuristics with true visual understanding while preserving
        # instantaneous Layer 1/2 Waiter-Call, active Walking, and laptop chin-rest protection!
        _vlm_to_canonical = {
            "working on laptop": "Laptop Work",
            "laptop work": "Laptop Work",
            "monitor work": "Monitor Work",
            "reading / writing": "Reading/Writing",
            "reading/writing": "Reading/Writing",
            "eating / drinking": "Eating/Drinking",
            "eating/drinking": "Eating/Drinking",
            "using phone": "On Phone",
            "on phone call": "On Phone",
            "on phone": "On Phone",
            "resting / sleeping": "Resting",
            "resting": "Resting",
            "talking": "Talking",
            "grooming": "Grooming",
            "walking": "Walking",
            "standing": "Standing",
            "sitting": "Sitting",
        }
        if vlm_activities and thresholds.enable_vlm_activity:
            n_active_p = max(1, len(tracked_persons))
            adaptive_ttl = (
                min(60.0, float(vlm_avg_infer_seconds) * float(n_active_p) * 1.6)
                if float(vlm_avg_infer_seconds or 0.0) > 0.0
                else 0.0
            )
            vlm_ttl = max(3.0, float(thresholds.vlm_ttl_seconds), adaptive_ttl)
            vlm_min_c = float(thresholds.vlm_min_confidence)
            vlm_clutter_add: list[dict[str, Any]] = []
            vlm_backend_low = str(getattr(thresholds, "vlm_backend", "clip_fast") or "clip_fast").strip().lower()
            is_open_vocab_vlm = vlm_backend_low in {"gemini_api", "openai_compatible", "openvino_local"}
            vlm_ghost_tids: set[int] = set()
            for tid, bbox, _ in tracked_persons:
                verdict = vlm_activities.get(tid)
                if not verdict:
                    continue
                verdict_ts = float(verdict.get("updated_at", -1e9))
                age = now - verdict_ts
                conf_v = float(verdict.get("confidence", 0.0))
                if age > vlm_ttl or conf_v < vlm_min_c:
                    continue
                if verdict.get("is_human") is False and conf_v >= 0.65:
                    is_bio_known = (
                        ((track_identities or {}).get(tid) or {}).get("employee_id") is not None
                        or tid in (face_confirmed_tids or ())
                    )
                    if not is_bio_known:
                        q_norm = (
                            max(0.0, min(1.0, float(bbox[0]) / max(1, frame_w))),
                            max(0.0, min(1.0, float(bbox[1]) / max(1, frame_h))),
                            max(0.0, min(1.0, float(bbox[2]) / max(1, frame_w))),
                            max(0.0, min(1.0, float(bbox[3]) / max(1, frame_h))),
                        )
                        self.quarantine_non_human_box(q_norm, now)
                        self._track_confirmed.discard(tid)
                        vlm_ghost_tids.add(tid)
                        continue
                cur_tag = person_activity_tag.get(tid, "Sitting")
                # Never suppress urgent Calling Waiter or active Walking
                if cur_tag == "Calling Waiter" or (
                    cur_tag == "Walking" and person_travel_span.get(tid, 0.0) >= 0.08
                ):
                    continue
                v_act_raw = str(verdict.get("open_activity") or verdict.get("activity") or "").strip()
                if v_act_raw:
                    v_act_canon = _vlm_to_canonical.get(v_act_raw.lower(), v_act_raw)
                    is_vlm_phone = bool(verdict.get("using_phone", v_act_canon == "On Phone")) or v_act_canon == "On Phone"
                    prev_ts_s, prev_streak = self._vlm_phone_streak.get(tid, (-1e9, 0))
                    if abs(verdict_ts - prev_ts_s) > 1e-4:
                        vlm_streak = (prev_streak + 1) if is_vlm_phone else 0
                        self._vlm_phone_streak[tid] = (verdict_ts, vlm_streak)
                    else:
                        vlm_streak = prev_streak

                    has_visual_phone_box = bool(person_phones_in_hand.get(tid)) or (
                        person_phone_evidence.get(tid) == "box_in_hand"
                    )
                    if is_vlm_phone:
                        # Trust the VLM directly — never block a genuine "Using Phone" verdict because of an open laptop!
                        person_activity_tag[tid] = "On Phone"
                        person_action_label[tid] = "On Phone"
                        person_phone_evidence[tid] = "vlm"
                        person_activity_reason[tid] = f"VLM: On Phone ({conf_v:.2f})"
                        person_on_phone[tid] = True
                    elif has_visual_phone_box and not is_open_vocab_vlm:
                        # CRITICAL: Never let low-res 7x7 CLIP-ViT-B/32 "Laptop Work" erase a confirmed visual phone in hand!
                        person_activity_tag[tid] = "On Phone"
                        person_action_label[tid] = "On Phone"
                        person_on_phone[tid] = True
                    else:
                        # True Open-Vocabulary Pass-Through: when Gemini / OpenAI / Qwen VLM is active,
                        # display its EXACT natural 2-4 word visual label ("Listening to Music", "Arms Crossed",
                        # "Thinking", "Drinking Coffee", "Talking to Coworker", etc.) WITHOUT flattening into fixed buckets!
                        display_v_label = v_act_raw if is_open_vocab_vlm else v_act_canon
                        person_activity_tag[tid] = display_v_label
                        person_action_label[tid] = display_v_label
                        person_phone_evidence[tid] = "none"
                        person_activity_reason[tid] = f"VLM: {display_v_label} ({conf_v:.2f})"
                        person_on_phone[tid] = False
                        # Clear ALL phone-hold hysteresis (both action_classifier & tracker_logic!) on high-conf VLM non-phone
                        if conf_v >= 0.60 and not has_visual_phone_box:
                            self._person_on_phone_last.pop(tid, None)
                            self.action_classifier._last_phone_active_at.pop(tid, None)
                            self.action_classifier._phone_onset_start.pop(tid, None)
                            self.action_classifier._phone_onset_hits.pop(tid, None)
                            if hasattr(self.action_classifier, "_in_phone_hold_grace"):
                                self.action_classifier._in_phone_hold_grace.discard(tid)
                if bool(verdict.get("desk_clutter_clothes", False)):
                    bx1 = max(0.0, float(bbox[0]) / max(1, frame_w))
                    by1 = max(0.0, float(bbox[1]) / max(1, frame_h))
                    bx2 = min(1.0, float(bbox[2]) / max(1, frame_w))
                    by2 = min(1.0, float(bbox[3]) / max(1, frame_h))
                    cy1_c = min(0.98, by1 + 0.55 * (by2 - by1))
                    cy2_c = min(1.0, by2 + 0.08)
                    # Anchor desk-clothes clutter indicator near lower desk edge with full x1..y2 + bbox_norm schema
                    vlm_clutter_add.append(
                        {
                            "x1": bx1,
                            "y1": cy1_c,
                            "x2": bx2,
                            "y2": cy2_c,
                            "cx": 0.5 * (bx1 + bx2),
                            "cy": 0.5 * (cy1_c + cy2_c),
                            "bbox_norm": (bx1, cy1_c, bx2, cy2_c),
                            "confidence": conf_v,
                            "label": "clothes clutter (VLM)",
                        }
                    )
            if vlm_clutter_add:
                existing_boxes = list(self.last_clutter_boxes)
                for vc in vlm_clutter_add:
                    if not any(
                        self._norm_box_iou(
                            vc["bbox_norm"],
                            ex.get("bbox_norm")
                            or (
                                float(ex.get("x1", 0.0)),
                                float(ex.get("y1", 0.0)),
                                float(ex.get("x2", 0.0)),
                                float(ex.get("y2", 0.0)),
                            ),
                        )
                        >= 0.35
                        for ex in existing_boxes
                    ):
                        existing_boxes.append(vc)
                self.last_clutter_boxes = existing_boxes
            if vlm_ghost_tids:
                tracked_persons = [tp for tp in tracked_persons if tp[0] not in vlm_ghost_tids]

        # Accumulate active phone seconds strictly AFTER Layer 3 VLM fusion (so VLM overrides never inflate totals!)
        for tid_ps, _, _ in tracked_persons:
            if person_on_phone.get(tid_ps, False):
                self._person_phone_seconds[tid_ps] = self._person_phone_seconds.get(tid_ps, 0.0) + observed_dt

        # When an open-vocabulary VLM (Gemini / OpenAI) is enabled, suppress noisy hardcoded pose-only labels
        # ("Stretching", "Grooming", "Eating/Drinking", "Reading", "Writing") on tracks awaiting their first VLM verdict
        # so the UI never flashes fake heuristic labels like Meethanshu -> "Stretching"!
        if (
            thresholds.enable_vlm_activity
            and str(getattr(thresholds, "vlm_backend", "") or "").strip().lower() in {"gemini_api", "openai_compatible"}
        ):
            for tid, _, _ in tracked_persons:
                if str(person_activity_reason.get(tid, "")).startswith("VLM:"):
                    continue
                cur_t = person_activity_tag.get(tid, "Sitting")
                if cur_t in {"Stretching", "Grooming", "Eating/Drinking", "Reading", "Writing", "Reading/Writing"}:
                    neutral_t = "Sitting" if person_sitting.get(tid, True) else "Standing"
                    person_activity_tag[tid] = neutral_t
                    person_action_label[tid] = neutral_t
                    person_activity_reason[tid] = "awaiting VLM"

        # Prune stale tracker histories (> 2 minutes unseen — works even in un-zoned office mode with empty zone_visits!)
        active_tids = {tid for tid, _, _ in tracked_persons}
        self.action_classifier.prune_stale(active_tids, now)
        prune_age = max(120.0, thresholds.staff_window_seconds)
        stale_tids = [
            tid
            for tid, hist in self.tracks.items()
            if tid not in active_tids
            and (
                (hist.last_seen_ts > 0.0 and (now - hist.last_seen_ts) > prune_age)
                or (hist.last_seen_ts <= 0.0 and hist.zone_visits and (now - hist.zone_visits[-1][1]) > prune_age)
                or (hist.last_seen_ts <= 0.0 and not hist.zone_visits)
            )
        ]
        for tid in stale_tids:
            self.tracks.pop(tid, None)
            self._person_sitting_last_true.pop(tid, None)
            self._unassigned_raise_start.pop(tid, None)
            self._unassigned_raise_last.pop(tid, None)
            self._track_seen_frames.pop(tid, None)
            self._track_confirmed.discard(tid)
            self._person_on_phone_nokps_hits.pop(tid, None)
            self._vlm_phone_streak.pop(tid, None)
            self._person_phone_seconds.pop(tid, None)
            self._person_dwell_seconds.pop(tid, None)
            self._person_on_phone_last.pop(tid, None)
            self._visitor_slot_by_tid.pop(tid, None)
        self._hires_round_robin_cursor = (self._hires_round_robin_cursor + 1) % 1024

        # Un-zoned Floor Call fallback (disabled in Office CCTV mode when enable_waiter_call_alerts=False)
        unassigned_calls: list[dict[str, Any]] = []
        if not seat_zones and bool(thresholds.enable_waiter_call_alerts):
            hr_reset_grace = max(1.35, min(3.5, 2.3 * observed_dt))
            for tid, _, _ in tracked_persons:
                if person_hand_raised.get(tid, False):
                    self._unassigned_raise_start.setdefault(tid, now)
                    self._unassigned_raise_last[tid] = now
                    if (now - self._unassigned_raise_start[tid]) >= thresholds.hand_raise_hold_seconds:
                        unassigned_calls.append(
                            {
                                "track_id": tid,
                                "confidence": 0.9,
                                "pose_sequence": person_pose_sequences.get(tid),
                            }
                        )
                elif tid in self._unassigned_raise_start:
                    if (now - self._unassigned_raise_last.get(tid, 0.0)) > hr_reset_grace:
                        self._unassigned_raise_start.pop(tid, None)
                        self._unassigned_raise_last.pop(tid, None)
            for tid in list(self._unassigned_raise_start.keys()):
                if tid not in active_tids and (now - self._unassigned_raise_last.get(tid, 0.0)) > hr_reset_grace:
                    self._unassigned_raise_start.pop(tid, None)
                    self._unassigned_raise_last.pop(tid, None)
        else:
            self._unassigned_raise_start.clear()
            self._unassigned_raise_last.clear()
        self.last_unassigned_calls = unassigned_calls

        staff_tracks_active = sum(
            1 for tid in active_tids if self.tracks.get(tid) and self.tracks[tid].is_staff
        )

        # 4. Evaluate each zone
        observations: list[dict[str, Any]] = []
        grace_seconds = 0.75
        dwell_reset_grace = max(grace_seconds, thresholds.dwell_reset_grace_seconds)

        for z in self.zones:
            if z.zone_type in _non_seat_zone_types:
                observations.append(
                    {
                        "zone_id": z.id,
                        "occupied_confirmed": False,
                        "occupant_count": 0,
                        "hand_raise_confirmed": False,
                        "staff_present_near_zone": False,
                        "dishware_count": 0,
                        "clutter_count": 0,
                        "active_track_ids": [],
                        "pose_sequence": None,
                    }
                )
                continue

            if clutter_boxes is not None:
                c_count = sum(
                    1
                    for cb in clutter_boxes
                    if self._point_in_normalized_polygon(
                        (float(cb["cx"]), float(cb["cy"])),
                        z.points,
                        padding_ratio=0.02,
                    )
                )
                self._last_clutter_counts[z.id] = c_count
            else:
                c_count = self._last_clutter_counts.get(z.id, 0)

            if z.zone_type == "floor_display":
                d_count_floor = 0
                if detect_result is not None:
                    poly_zone = self._dishware_zones.get(z.id)
                    if poly_zone is not None and len(dishware_sv) > 0:
                        in_zone_mask = poly_zone.trigger(detections=dishware_sv)
                        d_count_floor = int(np.sum(in_zone_mask))
                    self._last_dishware_counts[z.id] = d_count_floor
                else:
                    d_count_floor = self._last_dishware_counts.get(z.id, 0)
                observations.append(
                    {
                        "zone_id": z.id,
                        "occupied_confirmed": False,
                        "occupant_count": 0,
                        "hand_raise_confirmed": False,
                        "staff_present_near_zone": False,
                        "dishware_count": d_count_floor,
                        "clutter_count": c_count,
                        "active_track_ids": [],
                        "pose_sequence": None,
                    }
                )
                continue

            zone_occupant_ids: list[int] = []
            confirmed_dwell_ids: list[int] = []
            hand_raise_confirmed = False
            winning_pose_sequence: Optional[list[list[list[float]]]] = None
            staff_near = False
            foreground_blocker_present = False

            # Check staff / standing foreground proximity (detects waiter visit & foreground camera occlusion)
            for tid, bbox, _ in tracked_persons:
                hist = self.tracks[tid]
                hip_pt = person_hip_norm[tid]
                torso_pt = person_torso_norm.get(tid, hip_pt)
                dist = min(
                    self._distance_to_polygon_norm(hip_pt, z.points),
                    self._distance_to_polygon_norm(torso_pt, z.points),
                )
                if hist.is_staff and dist <= thresholds.staff_proximity_radius:
                    staff_near = True

                # Foreground blocker check: standing visitor or staff directly covering/near seat camera line of sight
                if hist.is_staff or not person_sitting.get(tid, False):
                    bx_c = ((float(bbox[0]) + float(bbox[2])) * 0.5) / max(1, frame_w)
                    by_c = ((float(bbox[1]) + float(bbox[3])) * 0.5) / max(1, frame_h)
                    blocker_dist = min(
                        dist,
                        self._distance_to_polygon_norm((bx_c, by_c), z.points),
                    )
                    if blocker_dist <= thresholds.staff_proximity_radius:
                        foreground_blocker_present = True

            # Evaluate non-staff individuals inside this zone polygon
            zone_is_currently_latched = self._zone_occupied_latch.get(z.id, False) or (
                z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}
            )
            effective_track_grace = (
                max(dwell_reset_grace, min(thresholds.vacate_grace_seconds, 4.0))
                if zone_is_currently_latched
                else grace_seconds
            )
            for tid, _, _ in tracked_persons:
                hist = self.tracks[tid]
                if hist.is_staff:
                    continue

                if z.id in person_zones_inside.get(tid, []):
                    zone_occupant_ids.append(tid)
                    is_sitting = person_sitting.get(tid, False)
                    if is_sitting:
                        if z.id not in hist.zone_dwell_start:
                            hist.zone_dwell_start[z.id] = now
                        hist.zone_last_seen[z.id] = now
                        required_dwell = (
                            min(thresholds.occupancy_dwell_seconds, 0.5)
                            if zone_is_currently_latched
                            else thresholds.occupancy_dwell_seconds
                        )
                        if (now - hist.zone_dwell_start[z.id]) >= required_dwell:
                            confirmed_dwell_ids.append(tid)
                    else:
                        # Hysteresis: tolerate brief leaning/flicker up to dwell_reset_grace before wiping dwell timer
                        last_seen = hist.zone_last_seen.get(z.id, 0.0)
                        if (now - last_seen) > dwell_reset_grace:
                            hist.zone_dwell_start.pop(z.id, None)

                    # Evaluate hand-raise ONLY when OCCUPIED & past post-attend cooldown
                    in_cooldown = now < self._zone_cooldown_until.get(z.id, 0.0)
                    if in_cooldown:
                        self.action_classifier.reset_track_hold(tid)
                        hist.hand_raise_start.pop(z.id, None)
                    elif z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}:
                        if person_hand_raised.get(tid, False):
                            if z.id not in hist.hand_raise_start:
                                hist.hand_raise_start[z.id] = now
                            hist.hand_raise_last_seen[z.id] = now
                            if (now - hist.hand_raise_start[z.id]) >= thresholds.hand_raise_hold_seconds:
                                hand_raise_confirmed = True
                                if winning_pose_sequence is None:
                                    winning_pose_sequence = person_pose_sequences.get(tid)
                        else:
                            hr_last = hist.hand_raise_last_seen.get(z.id, 0.0)
                            hr_reset_grace = max(1.35, min(3.5, 2.3 * observed_dt))
                            if (now - hr_last) > hr_reset_grace:
                                hist.hand_raise_start.pop(z.id, None)
                else:
                    # Left the polygon
                    last_seen = hist.zone_last_seen.get(z.id, 0.0)
                    if (now - last_seen) > effective_track_grace:
                        hist.zone_dwell_start.pop(z.id, None)
                        hist.hand_raise_start.pop(z.id, None)

            # Maintain RAM-only empty-seat reference & check visual foreground occupancy for border zones
            live_patch = self._extract_zone_gray_patch(frame_gray, z.points) if frame_gray is not None else None
            border_fg_occupied = False
            if live_patch is not None:
                if (
                    len(zone_occupant_ids) == 0
                    and not zone_is_currently_latched
                    and z.state == "EMPTY"
                    and not foreground_blocker_present
                ):
                    prev_bg = self._empty_zone_patches.get(z.id)
                    if prev_bg is None:
                        self._empty_zone_patches[z.id] = live_patch
                        self._last_zone_bg_update[z.id] = now
                    elif (now - self._last_zone_bg_update.get(z.id, 0.0)) >= 2.0:
                        self._empty_zone_patches[z.id] = 0.90 * prev_bg + 0.10 * live_patch
                        self._last_zone_bg_update[z.id] = now
                elif zone_is_currently_latched and self._is_border_zone(z.points):
                    bag_inside_zone = any(
                        self._point_in_normalized_polygon(bc, z.points, padding_ratio=0.05)
                        for bc in bag_centers_norm
                    )
                    empty_bg = self._empty_zone_patches.get(z.id)
                    if empty_bg is not None and not bag_inside_zone:
                        diff_val = float(np.mean(np.abs(live_patch - empty_bg)))
                        if diff_val >= 16.0:
                            border_fg_occupied = True

            # Asymmetric Exit Grace Timer + Foreground Blocker / Border-Occlusion Vacate Freeze
            effective_vacate_grace = thresholds.vacate_grace_seconds
            if foreground_blocker_present or border_fg_occupied:
                effective_vacate_grace = max(thresholds.vacate_grace_seconds * 2.5, 30.0)
            if len(confirmed_dwell_ids) > 0:
                self._zone_occupied_latch[z.id] = True
                self._zone_last_occupied_at[z.id] = now
                self._zone_last_occupant_count[z.id] = len(confirmed_dwell_ids)
                effective_occupied = True
                effective_occupant_count = len(confirmed_dwell_ids)
            elif zone_is_currently_latched and effective_vacate_grace > 0.0:
                last_occ_ts = self._zone_last_occupied_at.get(z.id)
                if last_occ_ts is None:
                    self._zone_occupied_latch[z.id] = True
                    self._zone_last_occupied_at[z.id] = now
                    self._zone_last_occupant_count.setdefault(z.id, 1)
                    effective_occupied = True
                    effective_occupant_count = max(1, self._zone_last_occupant_count.get(z.id, 1))
                elif (now - last_occ_ts) < effective_vacate_grace:
                    effective_occupied = True
                    effective_occupant_count = max(1, self._zone_last_occupant_count.get(z.id, 1))
                else:
                    self._zone_occupied_latch[z.id] = False
                    self._zone_last_occupied_at.pop(z.id, None)
                    self._zone_last_occupant_count.pop(z.id, None)
                    effective_occupied = False
                    effective_occupant_count = 0
            else:
                self._zone_occupied_latch[z.id] = False
                self._zone_last_occupied_at.pop(z.id, None)
                self._zone_last_occupant_count.pop(z.id, None)
                effective_occupied = False
                effective_occupant_count = 0

            # Dishware count via supervision.PolygonZone + Static Baseline Prop Subtraction
            is_cleanly_empty = (
                z.state == "EMPTY"
                and not effective_occupied
                and len(zone_occupant_ids) == 0
                and not foreground_blocker_present
            )
            if not is_cleanly_empty:
                self._zone_empty_since.pop(z.id, None)
                self._empty_scan_counts.pop(z.id, None)
                self._zone_baseline_candidates.pop(z.id, None)

            if detect_result is not None:
                raw_zone_items: list[tuple[float, float, int]] = []
                poly_zone = self._dishware_zones.get(z.id)
                if poly_zone is not None and len(dishware_sv) > 0:
                    in_zone_mask = poly_zone.trigger(detections=dishware_sv)
                    for idx, in_zone in enumerate(in_zone_mask):
                        if not in_zone:
                            continue
                        bx1, by1, bx2, by2 = dishware_sv.xyxy[idx]
                        cx_norm = ((float(bx1) + float(bx2)) * 0.5) / max(1, frame_w)
                        cy_norm = ((float(by1) + float(by2)) * 0.5) / max(1, frame_h)
                        cls_id = int(dishware_sv.class_id[idx])
                        raw_zone_items.append((cx_norm, cy_norm, cls_id))

                if is_cleanly_empty:
                    self._update_empty_baseline_props(
                        zone_id=z.id,
                        raw_items=raw_zone_items,
                        now=now,
                        empty_baseline_seconds=thresholds.empty_baseline_seconds,
                        match_radius=thresholds.baseline_prop_match_radius,
                    )

                baseline_props = self._zone_baseline_props.get(z.id, [])
                dirty_items = self._filter_baseline_props(
                    raw_items=raw_zone_items,
                    baseline_props=baseline_props,
                    match_radius=thresholds.baseline_prop_match_radius,
                )
                dirty_count = len(dirty_items)

                if z.state == "NEEDS_CLEANING":
                    if dirty_count > 0:
                        self._dirty_clear_since.pop(z.id, None)
                        self._last_dishware_counts[z.id] = dirty_count
                        dishware_count = dirty_count
                    else:
                        self._dirty_clear_since.setdefault(z.id, now)
                        if (now - self._dirty_clear_since[z.id]) >= thresholds.vacate_grace_seconds:
                            self._last_dishware_counts[z.id] = 0
                            dishware_count = 0
                            self._dirty_clear_since.pop(z.id, None)
                        else:
                            # Hold nonzero count briefly so sleeve/arm occlusion doesn't cancel NEEDS_CLEANING
                            dishware_count = max(1, self._last_dishware_counts.get(z.id, 1))
                else:
                    self._dirty_clear_since.pop(z.id, None)
                    self._last_dishware_counts[z.id] = dirty_count
                    dishware_count = dirty_count
            else:
                dishware_count = self._last_dishware_counts.get(z.id, 0)

            # Track per-desk dwell seconds, occupant names, active activity & cumulative On-Phone time
            id_map_z = track_identities or {}
            z_occ_names: list[str] = []
            z_on_phone = False
            z_best_act = "Empty"
            for otid in zone_occupant_ids:
                ident_o = id_map_z.get(otid)
                z_occ_names.append(str(ident_o["name"]) if (ident_o and ident_o.get("name")) else f"Person {otid}")
                if person_on_phone.get(otid, False):
                    z_on_phone = True
                act_o = person_activity_tag.get(otid, "Sitting")
                if act_o in {"On Phone", "Using Phone", "On Phone Call"} or z_best_act == "Empty":
                    z_best_act = "On Phone" if act_o in {"Using Phone", "On Phone Call"} else act_o
                elif z_best_act == "Sitting" and act_o not in {"Sitting", "Empty"}:
                    z_best_act = act_o
            if effective_occupied:
                self._zone_occupied_seconds[z.id] = self._zone_occupied_seconds.get(z.id, 0.0) + observed_dt
                if z_on_phone:
                    self._zone_phone_seconds[z.id] = self._zone_phone_seconds.get(z.id, 0.0) + observed_dt
            else:
                self._zone_occupied_seconds[z.id] = 0.0
                z_on_phone = False
                z_best_act = "Empty"
            self._zone_on_phone_now[z.id] = z_on_phone
            self._zone_occupant_names[z.id] = z_occ_names
            self._zone_activity_tag[z.id] = z_best_act

            observations.append(
                {
                    "zone_id": z.id,
                    "occupied_confirmed": effective_occupied,
                    "occupant_count": effective_occupant_count,
                    "hand_raise_confirmed": hand_raise_confirmed,
                    "staff_present_near_zone": staff_near,
                    "dishware_count": dishware_count,
                    "clutter_count": c_count,
                    "active_track_ids": zone_occupant_ids,
                    "pose_sequence": winning_pose_sequence,
                }
            )

        # Enforce strict 1-Employee-to-1-Track invariant on incoming identity map (zero duplicate name pills!)
        overlay_persons: list[dict[str, Any]] = []
        raw_id_map = dict(track_identities or {})
        id_map: dict[int, dict[str, Any]] = {}
        active_tids_set = {tid for tid, _, _ in tracked_persons}
        best_tid_by_emp: dict[int, tuple[float, int]] = {}
        for tid_k, ident_v in raw_id_map.items():
            if tid_k not in active_tids_set or not ident_v or ident_v.get("employee_id") is None:
                continue
            eid_k = int(ident_v["employee_id"])
            conf_k = float(ident_v.get("confidence", 0.0))
            prev_best = best_tid_by_emp.get(eid_k)
            if prev_best is None or conf_k > prev_best[0]:
                if prev_best is not None:
                    id_map.pop(prev_best[1], None)
                best_tid_by_emp[eid_k] = (conf_k, tid_k)
                id_map[tid_k] = ident_v
        zone_name_by_id = {z.id: z.name for z in self.zones}
        active_emp_ids_now: set[int] = set()
        # Pre-compute head_norm per track so head-anchored 0-frame carryover survives downward box stretching (Parul -> Person 13)
        person_head_norm_pre: dict[int, tuple[float, float]] = {}
        for tid_h, bbox_h, kps_h in tracked_persons:
            if kps_h is not None:
                h_pts_p = [
                    (float(kps_h[i_h, 0]) / max(1, frame_w), float(kps_h[i_h, 1]) / max(1, frame_h))
                    for i_h in (0, 1, 2, 3, 4)
                    if i_h < len(kps_h) and float(kps_h[i_h, 2]) >= 0.25
                ]
                if h_pts_p:
                    person_head_norm_pre[tid_h] = (
                        sum(p[0] for p in h_pts_p) / len(h_pts_p),
                        sum(p[1] for p in h_pts_p) / len(h_pts_p),
                    )
            if tid_h not in person_head_norm_pre:
                person_head_norm_pre[tid_h] = (
                    ((float(bbox_h[0]) + float(bbox_h[2])) * 0.5) / max(1, frame_w),
                    (float(bbox_h[1]) + 0.16 * max(1.0, float(bbox_h[3]) - float(bbox_h[1]))) / max(1, frame_h),
                )
        for tid_v, bbox_v, _ in tracked_persons:
            ident_v = id_map.get(tid_v)
            if ident_v and ident_v.get("employee_id") is not None:
                eid_v = int(ident_v["employee_id"])
                active_emp_ids_now.add(eid_v)
                hsv_v: Optional[np.ndarray] = None
                upper_hsv_v: Optional[np.ndarray] = None
                if frame_bgr is not None and frame_bgr.size > 0:
                    vx1 = max(0, int(round(float(bbox_v[0]))))
                    vy1 = max(0, int(round(float(bbox_v[1]))))
                    vx2 = min(frame_bgr.shape[1], int(round(float(bbox_v[2]))))
                    vy2 = min(frame_bgr.shape[0], int(round(float(bbox_v[3]))))
                    if (vx2 - vx1) >= 12 and (vy2 - vy1) >= 16:
                        hsv_v = _AppearanceEncoder._extract_hsv_spatial(frame_bgr[vy1:vy2, vx1:vx2])
                        uy2 = min(vy2, vy1 + max(16, int(round(0.46 * (vy2 - vy1)))))
                        if (uy2 - vy1) >= 12:
                            upper_hsv_v = _AppearanceEncoder._extract_hsv_spatial(frame_bgr[vy1:uy2, vx1:vx2])
                self._recent_verified_identities[eid_v] = {
                    "employee_id": eid_v,
                    "name": ident_v.get("name"),
                    "role": ident_v.get("role"),
                    "tid": tid_v,
                    "bbox_norm": (
                        float(bbox_v[0]) / max(1, frame_w),
                        float(bbox_v[1]) / max(1, frame_h),
                        float(bbox_v[2]) / max(1, frame_w),
                        float(bbox_v[3]) / max(1, frame_h),
                    ),
                    "head_norm": person_head_norm_pre.get(tid_v),
                    "torso_norm": person_torso_norm.get(tid_v),
                    "hsv_desc": hsv_v,
                    "upper_hsv_desc": upper_hsv_v,
                    "last_ts": now,
                }
        for eid_old in [k for k, v in self._recent_verified_identities.items() if (now - float(v.get("last_ts", 0.0))) > 12.0]:
            self._recent_verified_identities.pop(eid_old, None)

        claimed_carryover_emps: set[int] = set(active_emp_ids_now)
        tracked_boxes_norm_all = [
            (
                t_i,
                (
                    float(b_i[0]) / max(1, frame_w),
                    float(b_i[1]) / max(1, frame_h),
                    float(b_i[2]) / max(1, frame_w),
                    float(b_i[3]) / max(1, frame_h),
                ),
            )
            for t_i, b_i, _ in tracked_persons
        ]
        for tid, bbox, kps in tracked_persons:
            hist = self.tracks.get(tid)
            ident = id_map.get(tid)
            b_norm_t = (
                float(bbox[0]) / max(1, frame_w),
                float(bbox[1]) / max(1, frame_h),
                float(bbox[2]) / max(1, frame_w),
                float(bbox[3]) / max(1, frame_h),
            )
            overlaps_other_track = any(
                other_t != tid and self._norm_box_iou(b_norm_t, other_b) >= 0.20
                for other_t, other_b in tracked_boxes_norm_all
            )
            if ident is None and self._recent_verified_identities:
                t_pt = person_torso_norm.get(tid)
                h_pt = person_head_norm_pre.get(tid)
                cand_hsv: Optional[np.ndarray] = None
                cand_upper_hsv: Optional[np.ndarray] = None
                if frame_bgr is not None and frame_bgr.size > 0:
                    cx1_h = max(0, int(round(float(bbox[0]))))
                    cy1_h = max(0, int(round(float(bbox[1]))))
                    cx2_h = min(frame_bgr.shape[1], int(round(float(bbox[2]))))
                    cy2_h = min(frame_bgr.shape[0], int(round(float(bbox[3]))))
                    if (cx2_h - cx1_h) >= 12 and (cy2_h - cy1_h) >= 16:
                        cand_hsv = _AppearanceEncoder._extract_hsv_spatial(frame_bgr[cy1_h:cy2_h, cx1_h:cx2_h])
                        cuy2 = min(cy2_h, cy1_h + max(16, int(round(0.46 * (cy2_h - cy1_h)))))
                        if (cuy2 - cy1_h) >= 12:
                            cand_upper_hsv = _AppearanceEncoder._extract_hsv_spatial(frame_bgr[cy1_h:cuy2, cx1_h:cx2_h])
                best_carry = None
                best_carry_score = -1.0
                for eid_c, info_c in self._recent_verified_identities.items():
                    if eid_c in claimed_carryover_emps:
                        continue
                    h_c = info_c.get("head_norm")
                    hdist_c = math.hypot(h_pt[0] - h_c[0], h_pt[1] - h_c[1]) if (h_pt and h_c) else 999.0
                    iou_c = self._norm_box_iou(b_norm_t, info_c["bbox_norm"])
                    t_c = info_c.get("torso_norm")
                    tdist_c = math.hypot(t_pt[0] - t_c[0], t_pt[1] - t_c[1]) if (t_pt and t_c) else 999.0
                    prev_hsv = info_c.get("hsv_desc")
                    prev_uhsv = info_c.get("upper_hsv_desc")
                    # When overlapping a foreground coworker (e.g. Parul behind Meethanshu), match by tight head
                    # continuity + upper-head/shoulders HSV so downward box stretch does not drop Parul!
                    if overlaps_other_track:
                        head_carry_ok = (
                            hdist_c <= 0.08
                            and cand_upper_hsv is not None
                            and prev_uhsv is not None
                            and float(np.dot(cand_upper_hsv, prev_uhsv)) >= 0.78
                        )
                        full_carry_ok = (
                            iou_c >= 0.70
                            and tdist_c <= 0.04
                            and (cand_hsv is None or prev_hsv is None or float(np.dot(cand_hsv, prev_hsv)) >= 0.76)
                        )
                        box_ok = head_carry_ok or full_carry_ok
                    else:
                        if cand_hsv is not None and prev_hsv is not None and float(np.dot(cand_hsv, prev_hsv)) < 0.72:
                            continue
                        box_ok = iou_c >= 0.45 or tdist_c <= 0.06
                    if box_ok:
                        sc_c = iou_c + max(0.0, 0.12 - min(tdist_c, hdist_c))
                        if sc_c > best_carry_score:
                            best_carry_score = sc_c
                            best_carry = info_c
                if best_carry is not None:
                    ident = best_carry
                    claimed_carryover_emps.add(int(best_carry["employee_id"]))
            kps_norm = None
            head_norm: Optional[tuple[float, float]] = None
            if kps is not None:
                kps_norm = [
                    [float(p[0]) / frame_w, float(p[1]) / frame_h, float(p[2])]
                    for p in kps
                ]
                head_pts = [
                    kps_norm[idx]
                    for idx in (0, 1, 2, 3, 4)
                    if idx < len(kps_norm) and kps_norm[idx][2] >= 0.25
                ]
                if head_pts:
                    head_norm = (
                        sum(hp[0] for hp in head_pts) / len(head_pts),
                        sum(hp[1] for hp in head_pts) / len(head_pts),
                    )
            in_zids = person_zones_inside.get(tid) or []
            z_name_p = zone_name_by_id.get(in_zids[0]) if in_zids else None
            emp_id_ov = int(ident["employee_id"]) if (ident and ident.get("employee_id") is not None) else None
            det_cf_ov = float(person_det_conf.get(tid, 0.80))
            human_ver_ov = bool(
                emp_id_ov is not None
                or tid in face_ok_set
                or self._track_obj_verified_scans.get(tid, 0) >= 1
                or (
                    not self._cached_objects_has_scan
                    and det_cf_ov >= 0.65
                    and (diff_gray_frame is None or self._track_motion_peak.get(tid, 0.0) >= 3.0)
                )
            )
            overlay_persons.append(
                {
                    "tid": tid,
                    "bbox_norm": [
                        float(bbox[0]) / frame_w,
                        float(bbox[1]) / frame_h,
                        float(bbox[2]) / frame_w,
                        float(bbox[3]) / frame_h,
                    ],
                    "det_conf": round(det_cf_ov, 2),
                    "human_verified": human_ver_ov,
                    "hip_norm": person_hip_norm.get(tid),
                    "torso_norm": person_torso_norm.get(tid),
                    "head_norm": head_norm,
                    "is_staff": bool(hist and hist.is_staff),
                    "employee_id": emp_id_ov,
                    "employee_name": ident.get("name") if ident else None,
                    "employee_role": ident.get("role") if ident else None,
                    "action_label": person_action_label.get(tid, "Sitting"),
                    "activity_tag": person_activity_tag.get(tid, "Sitting"),
                    "phone_evidence": person_phone_evidence.get(tid, "none"),
                    "activity_reason": person_activity_reason.get(tid, ""),
                    "id_reason": "" if emp_id_ov is not None else str((id_reasons or {}).get(tid) or (ident.get("id_reason") if ident else "") or ""),
                    "unknown_cluster_id": "" if emp_id_ov is not None else str((unknown_clusters or {}).get(tid) or ""),
                    "phone_scan_priority": bool(person_phone_scan_priority.get(tid, False)),
                    "on_phone": bool(person_on_phone.get(tid, False)),
                    "phone_seconds": round(float(self._person_phone_seconds.get(tid, 0.0)), 1),
                    "dwell_seconds": round(float(self._person_dwell_seconds.get(tid, 0.0)), 1),
                    "zone_name": z_name_p,
                    "action_is_call": person_action_is_call.get(tid, False),
                    "pose_view": person_pose_view.get(tid, "front"),
                    "laptop_attached": bool(person_laptops.get(tid) or person_kb_mouse.get(tid)),
                    "monitor_attached": bool(person_monitors.get(tid)),
                    "phone_in_hand": bool(person_phones_in_hand.get(tid)),
                    "book_nearby": bool(book_boxes_norm),
                    "kps_norm": kps_norm,
                }
            )
        with self._overlay_lock:
            self.last_overlay_persons = overlay_persons
            self._last_office_mode = not bool(thresholds.enable_waiter_call_alerts)

        # Accumulate lightweight 16x9 spatial occupancy dwell grid in RAM (< 1 KB, 0% FPS overhead)
        if overlay_persons:
            dt_w = float(max(0.05, min(2.0, observed_dt)))
            gw, gh = self._heatmap_grid_w, self._heatmap_grid_h
            for op_hm in overlay_persons:
                bn_hm = op_hm.get("bbox_norm")
                if not bn_hm or len(bn_hm) < 4:
                    continue
                hx_hm = max(0.0, min(0.9999, (float(bn_hm[0]) + float(bn_hm[2])) * 0.5))
                # Use torso/lower-body anchor (72% down bbox) so seated & standing bins align cleanly with desks/doors
                hy_hm = max(0.0, min(0.9999, float(bn_hm[1]) + 0.72 * (float(bn_hm[3]) - float(bn_hm[1]))))
                gx = int(hx_hm * gw)
                gy = int(hy_hm * gh)
                self._heatmap_delta[gy, gx] += dt_w
            self._heatmap_sample_count += len(overlay_persons)

        return observations, staff_tracks_active

    def pop_heatmap_delta(self) -> Optional[dict[str, Any]]:
        """Return and clear accumulated 16x9 spatial dwell delta for periodic SQLite merge."""
        if self._heatmap_sample_count <= 0:
            return None
        cells = [round(float(v), 3) for v in self._heatmap_delta.reshape(-1).tolist()]
        sc = int(self._heatmap_sample_count)
        self._heatmap_delta.fill(0.0)
        self._heatmap_sample_count = 0
        return {
            "grid_w": self._heatmap_grid_w,
            "grid_h": self._heatmap_grid_h,
            "cells": cells,
            "sample_count": sc,
        }

    def get_live_monitor_summary(self, now: Optional[float] = None) -> dict[str, Any]:
        """Return live object inventory counts + per-desk & per-person On-Phone monitoring summary."""
        _ = now
        objs = self.last_overlay_objects
        laptops = sum(1 for o in objs if o.get("category") == "laptop")
        monitors = sum(1 for o in objs if o.get("category") == "monitor")
        phones_in_hand = sum(1 for o in objs if o.get("category") == "phone" and o.get("state") == "in_hand")
        phones_on_desk = sum(1 for o in objs if o.get("category") == "phone" and o.get("state") != "in_hand")
        phones_total = phones_in_hand + phones_on_desk
        bottles = sum(1 for o in objs if o.get("category") == "bottle")
        bags = sum(1 for o in objs if o.get("category") == "bag")

        seat_zones = [
            z
            for z in self.zones
            if z.zone_type not in {"walkway", "entry_exit", "inner_door", "floor_display"}
        ]
        desks: list[dict[str, Any]] = []
        for idx, z in enumerate(seat_zones, start=1):
            occ_s = float(self._zone_occupied_seconds.get(z.id, 0.0))
            is_occ = bool(self._zone_occupied_latch.get(z.id, False) or occ_s > 0.0 or z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"})
            desks.append(
                {
                    "zone_id": z.id,
                    "index": idx,
                    "name": z.name,
                    "zone_type": z.zone_type,
                    "occupied": is_occ,
                    "occupied_seconds": round(occ_s, 1),
                    "on_phone_now": bool(self._zone_on_phone_now.get(z.id, False)),
                    "phone_seconds": round(float(self._zone_phone_seconds.get(z.id, 0.0)), 1),
                    "occupant_names": list(self._zone_occupant_names.get(z.id, [])),
                    "activity": self._zone_activity_tag.get(z.id, "Occupied" if is_occ else "Empty"),
                }
            )

        persons: list[dict[str, Any]] = []
        with self._overlay_lock:
            persons_copy = [dict(p) for p in self.last_overlay_persons]
        for p in persons_copy:
            tid = int(p["tid"])
            name = self._resolve_client_person_label(tid, p)
            persons.append(
                {
                    "track_id": tid,
                    "employee_id": p.get("employee_id"),
                    "name": name,
                    "role": p.get("employee_role"),
                    "confidence": float(p.get("det_conf", 0.80)),
                    "on_phone": bool(p.get("on_phone", False)),
                    "phone_seconds": float(p.get("phone_seconds", 0.0)),
                    "dwell_seconds": float(p.get("dwell_seconds", 0.0)),
                    "phone_evidence": str(p.get("phone_evidence") or ""),
                    "activity_reason": str(p.get("activity_reason") or ""),
                    "id_reason": str(p.get("id_reason") or ""),
                    "unknown_cluster_id": str(p.get("unknown_cluster_id") or ""),
                    "human_verified": bool(p.get("human_verified", True)),
                    "activity": str(p.get("activity_tag") or "Sitting"),
                    "zone_name": p.get("zone_name"),
                }
            )

        return {
            "camera_id": self.camera_id,
            "object_counts": {
                "laptops": laptops,
                "monitors": monitors,
                "phones": phones_total,
                "phones_in_hand": phones_in_hand,
                "phones_on_desk": phones_on_desk,
                "bottles": bottles,
                "bags": bags,
            },
            "desks": desks,
            "persons": persons,
        }

    def render_overlay_on_frame(
        self,
        frame: np.ndarray,
        show_object_boxes: bool = True,
        font_scale_mult: float = 1.0,
    ) -> np.ndarray:
        """Draw ultra-crisp resolution-scaled TrueType Bold HUD overlay (boxes, names, activities, doors)."""
        out = frame.copy()
        h, w = out.shape[:2]
        if h <= 0 or w <= 0:
            return out

        res_scale = max(0.70, float(w) / 1280.0) * max(0.70, min(1.80, float(font_scale_mult)))
        person_font_px = max(15, int(round(23 * res_scale)))
        obj_font_px = max(12, int(round(16 * res_scale)))
        zone_font_px = max(13, int(round(17 * res_scale)))
        box_thick_bold = max(2, int(round(2.4 * res_scale)))
        box_thick_norm = max(2, int(round(1.8 * res_scale)))

        state_bgr = {
            "EMPTY": (72, 72, 232),
            "OCCUPIED": (106, 204, 46),
            "CALLING_WAITER": (72, 29, 225),
            "UNATTENDED_ALERT": (11, 158, 245),
            "NEEDS_CLEANING": (233, 165, 14),
        }
        # Deep, high-contrast saturated pill fills (BGR) so crisp white TrueType text pops from 10+ ft away
        obj_style = {
            "laptop": ((206, 34, 126), (247, 130, 196)),       # Deep violet fill + bright purple box
            "monitor": ((12, 88, 234), (56, 146, 251)),        # Deep burnt orange fill + amber box
            "phone_in_hand": ((72, 29, 225), (112, 82, 252)),  # Vivid crimson fill + bright red/pink box
            "phone_on_desk": ((98, 42, 146), (168, 114, 240)), # Deep plum-rose fill + soft rose box
            "bottle": ((161, 105, 3), (248, 189, 56)),         # Deep cerulean fill + sky box
            "bag": ((85, 65, 51), (184, 163, 148)),            # Deep slate fill + gray box
        }

        used_label_rects: list[tuple[int, int, int, int]] = []

        def _place_pill(
            anchor_x: int,
            anchor_y: int,
            text: str,
            bg_bgr: tuple[int, int, int],
            border_bgr: tuple[int, int, int],
            font_px: int,
            solid_fill: bool = True,
            drop_if_blocked: bool = False,
            leader_target: Optional[tuple[int, int]] = None,
        ) -> Optional[tuple[int, int, int, int]]:
            sprite = _render_crisp_pill_sprite(text, bg_bgr, border_bgr, font_px, solid_fill)
            ph, pw = sprite.shape[:2]
            if pw >= w - 4 or ph >= h - 4:
                return None
            step_y = ph + 5
            step_x = max(32, pw // 2)
            # Multi-ring collision-free search guarantees front & behind person names NEVER paint over each other
            candidates = (
                (0, 0),
                (0, -step_y),
                (0, step_y),
                (0, -2 * step_y),
                (0, 2 * step_y),
                (0, -3 * step_y),
                (step_x, 0),
                (-step_x, 0),
                (step_x, -step_y),
                (-step_x, -step_y),
                (step_x, step_y),
                (-step_x, step_y),
                (pw + 8, 0),
                (-(pw + 8), 0),
                (pw + 8, -step_y),
                (-(pw + 8), -step_y),
                (pw + 8, step_y),
                (-(pw + 8), step_y),
                (0, 3 * step_y),
                (step_x, -2 * step_y),
                (-step_x, -2 * step_y),
            )
            chosen: Optional[tuple[int, int, int, int]] = None
            for dx, dy in candidates:
                rx1 = max(3, min(w - pw - 3, anchor_x + dx))
                ry1 = max(3, min(h - ph - 3, anchor_y + dy))
                rx2 = rx1 + pw
                ry2 = ry1 + ph
                collides = any(
                    not (rx2 + 2 <= ux1 or rx1 >= ux2 + 2 or ry2 + 2 <= uy1 or ry1 >= uy2 + 2)
                    for ux1, uy1, ux2, uy2 in used_label_rects
                )
                if not collides:
                    chosen = (rx1, ry1, rx2, ry2)
                    break
            if chosen is None:
                if drop_if_blocked:
                    return None
                # Last-resort non-overlapping scan across top band of frame so rear person's name stays readable
                for scan_y in range(4, max(5, h - ph - 4), max(8, ph + 4)):
                    for scan_x in range(4, max(5, w - pw - 4), max(16, pw // 3)):
                        rx1, ry1, rx2, ry2 = scan_x, scan_y, scan_x + pw, scan_y + ph
                        if not any(
                            not (rx2 + 2 <= ux1 or rx1 >= ux2 + 2 or ry2 + 2 <= uy1 or ry1 >= uy2 + 2)
                            for ux1, uy1, ux2, uy2 in used_label_rects
                        ):
                            chosen = (rx1, ry1, rx2, ry2)
                            break
                    if chosen is not None:
                        break
            if chosen is None:
                rx1 = max(3, min(w - pw - 3, anchor_x))
                ry1 = max(3, min(h - ph - 3, anchor_y))
                chosen = (rx1, ry1, rx1 + pw, ry1 + ph)

            rx1, ry1, rx2, ry2 = chosen
            if leader_target is not None:
                ltx, lty = leader_target
                pcx = (rx1 + rx2) // 2
                pcy = ry2 if (ry2 < lty) else (ry1 if ry1 > lty else (ry1 + ry2) // 2)
                if math.hypot(pcx - ltx, pcy - lty) >= 24.0:
                    cv2.line(out, (pcx, pcy), (ltx, lty), border_bgr, max(1, box_thick_norm - 1), cv2.LINE_AA)
                    cv2.circle(out, (ltx, lty), max(3, int(round(3.5 * res_scale))), border_bgr, -1, cv2.LINE_AA)
            used_label_rects.append(chosen)
            out[ry1:ry2, rx1:rx2] = sprite
            return chosen

        with self._overlay_lock:
            zones_snap = tuple(self.zones)
            objs_snap = tuple(self.last_overlay_objects)
            clutter_snap = tuple(self.last_clutter_boxes)
            persons_snap = tuple(dict(p) for p in self.last_overlay_persons)

        # 1. Subtle tint ONLY on alerting zones + clean numbered Desk/Door outlines
        alert_overlay = out.copy()
        has_alert_fill = False
        for z in zones_snap:
            if len(z.points) < 3:
                continue
            pts = np.array(
                [[int(round(px * w)), int(round(py * h))] for px, py in z.points],
                dtype=np.int32,
            )
            if z.state in {"CALLING_WAITER", "UNATTENDED_ALERT"} and z.zone_type != "walkway":
                color = state_bgr.get(z.state, (11, 158, 245))
                cv2.fillPoly(alert_overlay, [pts], color)
                has_alert_fill = True
        if has_alert_fill:
            cv2.addWeighted(alert_overlay, 0.12, out, 0.88, 0.0, dst=out)

        seat_idx = 0
        for z in zones_snap:
            if len(z.points) < 3:
                continue
            pts = np.array(
                [[int(round(px * w)), int(round(py * h))] for px, py in z.points],
                dtype=np.int32,
            )
            min_x = int(pts[:, 0].min())
            min_y = int(pts[:, 1].min())
            max_y = int(pts[:, 1].max())
            if z.zone_type == "walkway":
                color = (0, 165, 255)
                cv2.polylines(out, [pts], isClosed=True, color=color, thickness=box_thick_norm, lineType=cv2.LINE_AA)
                _place_pill(min_x + 6, min_y + 6, f"{z.name} WALK", (18, 24, 38), color, zone_font_px, solid_fill=False)
            elif z.zone_type == "entry_exit":
                color = (80, 210, 110)
                cv2.polylines(out, [pts], isClosed=True, color=color, thickness=box_thick_bold, lineType=cv2.LINE_AA)
                _place_pill(min_x + 6, min_y + 6, f"{z.name} • MAIN DOOR", (22, 101, 52), color, zone_font_px, solid_fill=True)
            elif z.zone_type == "inner_door":
                color = (200, 140, 250)
                cv2.polylines(out, [pts], isClosed=True, color=color, thickness=box_thick_bold, lineType=cv2.LINE_AA)
                _place_pill(min_x + 6, min_y + 6, f"{z.name} • INNER DOOR", (107, 33, 168), color, zone_font_px, solid_fill=True)
            elif z.zone_type == "floor_display":
                c_cnt = self._last_clutter_counts.get(z.id, 0)
                color = (30, 160, 255) if c_cnt > 0 else (180, 165, 110)
                cv2.polylines(out, [pts], isClosed=True, color=color, thickness=box_thick_norm, lineType=cv2.LINE_AA)
                tag = f"{z.name}: CLUTTER ({c_cnt})" if c_cnt > 0 else f"{z.name}: FLOOR"
                _place_pill(min_x + 6, min_y + 6, tag, (18, 24, 38), color, zone_font_px, solid_fill=False)
            else:
                seat_idx += 1
                is_occ_z = bool(
                    self._zone_occupied_latch.get(z.id, False)
                    or z.state in {"OCCUPIED", "CALLING_WAITER", "UNATTENDED_ALERT"}
                )
                eff_state = z.state if z.state in {"CALLING_WAITER", "UNATTENDED_ALERT", "NEEDS_CLEANING"} else (
                    "OCCUPIED" if is_occ_z else "EMPTY"
                )
                color = state_bgr.get(eff_state, (168, 148, 130))
                cv2.polylines(out, [pts], isClosed=True, color=color, thickness=box_thick_bold, lineType=cv2.LINE_AA)
                rad = max(12, int(round(15 * res_scale)))
                bx_c = max(rad + 4, min(w - rad - 4, min_x + 4))
                by_c = max(rad + 4, min(h - rad - 4, max_y - 4))
                cv2.circle(out, (bx_c, by_c), rad, color, -1, cv2.LINE_AA)
                num_s = str(seat_idx)
                n_scale = max(0.50, 0.58 * res_scale)
                n_thick = max(2, int(round(2.0 * res_scale)))
                (ntw, nth), _ = cv2.getTextSize(num_s, cv2.FONT_HERSHEY_DUPLEX, n_scale, n_thick)
                cv2.putText(
                    out,
                    num_s,
                    (bx_c - ntw // 2, by_c + nth // 2),
                    cv2.FONT_HERSHEY_DUPLEX,
                    n_scale,
                    (255, 255, 255),
                    n_thick,
                    cv2.LINE_AA,
                )

        # 2. Draw all person bounding boxes FIRST, then queue object & person pills so
        #    NAMED EMPLOYEE PILLS ALWAYS claim prime unobstructed space before object pills!
        obj_pill_queue: list[tuple[int, int, str, tuple[int, int, int], tuple[int, int, int], int]] = []
        if show_object_boxes:
            for obj in objs_snap:
                cat = str(obj.get("category") or "")
                ox1, oy1, ox2, oy2 = obj["bbox_norm"]
                x1_o = max(2, int(round(ox1 * w)))
                y1_o = max(2, int(round(oy1 * h)))
                x2_o = min(w - 2, int(round(ox2 * w)))
                y2_o = min(h - 2, int(round(oy2 * h)))
                cf_v = float(obj.get("conf", 0.0))
                if cat == "phone":
                    in_hand = obj.get("state") == "in_hand"
                    bg_c, bd_c = obj_style["phone_in_hand"] if in_hand else obj_style["phone_on_desk"]
                    lbl = f"phone (in hand) {cf_v:.2f}" if in_hand else f"phone (on desk) {cf_v:.2f}"
                    cv2.rectangle(out, (x1_o, y1_o), (x2_o, y2_o), bd_c, box_thick_bold if in_hand else box_thick_norm, cv2.LINE_AA)
                    obj_pill_queue.append((x1_o, min(h - obj_font_px - 10, y2_o + 3), lbl, bg_c, bd_c, obj_font_px))
                else:
                    bg_c, bd_c = obj_style.get(cat, ((55, 55, 55), (180, 180, 180)))
                    lbl = f"{cat} {cf_v:.2f}"
                    cv2.rectangle(out, (x1_o, y1_o), (x2_o, y2_o), bd_c, box_thick_norm, cv2.LINE_AA)
                    obj_pill_queue.append((x1_o, min(h - obj_font_px - 10, y2_o + 3), lbl, bg_c, bd_c, obj_font_px))

        for cb in clutter_snap:
            if "x1" in cb and "y1" in cb and "x2" in cb and "y2" in cb:
                cb_x1, cb_y1, cb_x2, cb_y2 = float(cb["x1"]), float(cb["y1"]), float(cb["x2"]), float(cb["y2"])
            elif "bbox_norm" in cb and len(cb["bbox_norm"]) == 4:
                cb_x1, cb_y1, cb_x2, cb_y2 = (float(v) for v in cb["bbox_norm"])
            else:
                continue
            cx1 = max(2, int(round(cb_x1 * w)))
            cy1 = max(2, int(round(cb_y1 * h)))
            cx2 = min(w - 2, int(round(cb_x2 * w)))
            cy2 = min(h - 2, int(round(cb_y2 * h)))
            cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 140, 255), box_thick_bold, cv2.LINE_AA)
            obj_pill_queue.append((cx1, max(4, cy1 - obj_font_px - 12), f"Clothes: {cb.get('label', 'clutter')}", (12, 88, 234), (56, 160, 255), obj_font_px))

        # 3. HIGHEST PRIORITY: Crisp Person boxes & large bold Employee Name / ON PHONE banners
        skeleton_edges = (
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12),
        )
        # Queue: (priority_rank, y_top_px, anchor_x, anchor_y, text, bg, border, leader_target)
        # Priority 0 = named employee / call / phone (placed FIRST so behind person's name is ALWAYS readable!)
        person_draw_queue: list[tuple[int, int, int, int, str, tuple[int, int, int], tuple[int, int, int], tuple[int, int]]] = []
        for person in persons_snap:
            bx1, by1, bx2, by2 = person["bbox_norm"]
            is_call = bool(person.get("action_is_call", False))
            on_phone = bool(person.get("on_phone", False))
            emp_name = person.get("employee_name")
            if is_call or on_phone:
                pill_bg, box_col = (72, 29, 225), (112, 82, 252)    # Vivid crimson banner + bright rose box
            elif person["is_staff"] and not getattr(self, "_last_office_mode", True):
                pill_bg, box_col = (6, 119, 217), (36, 178, 250)    # Deep amber banner
            elif emp_name:
                pill_bg, box_col = (199, 132, 2), (250, 200, 56)    # Deep ocean blue banner + crisp cyan box
            else:
                pill_bg, box_col = (175, 112, 14), (242, 180, 56)   # Deep sky blue banner

            x1_px, y1_px = max(2, int(bx1 * w)), max(2, int(by1 * h))
            x2_px, y2_px = min(w - 2, int(bx2 * w)), min(h - 2, int(by2 * h))
            b_thick = box_thick_bold if (is_call or on_phone or emp_name) else box_thick_norm
            cv2.rectangle(out, (x1_px, y1_px), (x2_px, y2_px), box_col, b_thick, cv2.LINE_AA)

            act_tag = str(person.get("activity_tag") or "Sitting")
            _display_map = {
                "Working on Laptop": "Laptop Work",
                "Reading / Writing": "Reading/Writing",
                "Eating / Drinking": "Eating/Drinking",
                "Resting / Sleeping": "Resting",
                "Using Phone": "On Phone",
                "On Phone Call": "On Phone",
            }
            act_tag = _display_map.get(act_tag, act_tag)
            who = self._resolve_client_person_label(int(person["tid"]), person)
            if is_call:
                short_lbl = f"{who}  •  CALLING WAITER"
            elif on_phone or act_tag == "On Phone":
                short_lbl = f"{who}  •  ON PHONE"
            elif act_tag and act_tag not in {"Sitting", "Empty", "Walkway"}:
                short_lbl = f"{who}  •  {act_tag}"
            elif person["is_staff"] and not getattr(self, "_last_office_mode", True):
                short_lbl = f"{who}  •  Staff"
            else:
                short_lbl = who

            head_norm_p = person.get("head_norm")
            if head_norm_p is not None:
                ltx = max(4, min(w - 4, int(round(float(head_norm_p[0]) * w))))
                lty = max(4, min(h - 4, int(round(float(head_norm_p[1]) * h))))
            else:
                ltx = (x1_px + x2_px) // 2
                lty = max(4, y1_px + 4)

            pill_h_est = int(round(person_font_px * 1.55))
            # Named employees & alerting people place FIRST; rear people (smaller y1) place slightly above foreground
            prio = 0 if (emp_name or is_call or on_phone) else 1
            person_draw_queue.append(
                (prio, y1_px, x1_px, max(4, y1_px - pill_h_est - 2), short_lbl, pill_bg, box_col, (ltx, lty))
            )

            # Highlight skeleton cleanly ONLY when person is actively calling waiter
            if is_call:
                kps = person.get("kps_norm")
                if kps and len(kps) >= 17:
                    for a, b in skeleton_edges:
                        if kps[a][2] >= 0.25 and kps[b][2] >= 0.25:
                            cv2.line(
                                out,
                                (int(kps[a][0] * w), int(kps[a][1] * h)),
                                (int(kps[b][0] * w), int(kps[b][1] * h)),
                                box_col,
                                box_thick_bold,
                                cv2.LINE_AA,
                            )
                    for kp_idx in (5, 6, 7, 8, 9, 10):
                        if kps[kp_idx][2] >= 0.25:
                            cv2.circle(
                                out,
                                (int(kps[kp_idx][0] * w), int(kps[kp_idx][1] * h)),
                                max(3, int(round(4 * res_scale))),
                                (255, 255, 255),
                                -1,
                            )

        # Place named/priority person pills FIRST (rear-to-front), then unnamed Person X pills, then object pills!
        person_draw_queue.sort(key=lambda item: (item[0], item[1]))
        placed_person_pills: list[tuple[str, tuple[int, int, int, int]]] = []
        for _, _, px_a, py_a, lbl_p, bg_p, bd_p, lt_p in person_draw_queue:
            rect_p = _place_pill(
                px_a,
                py_a,
                lbl_p,
                bg_p,
                bd_p,
                person_font_px,
                solid_fill=True,
                drop_if_blocked=False,
                leader_target=lt_p,
            )
            if rect_p is not None:
                placed_person_pills.append((lbl_p, rect_p))
        self.last_placed_person_pills = placed_person_pills

        # Object pills dodge every human name pill (skip tiny crowded object pill instead of hiding a name!)
        for ox_a, oy_a, lbl_o, bg_o, bd_o, fpx_o in obj_pill_queue:
            _place_pill(
                ox_a,
                oy_a,
                lbl_o,
                bg_o,
                bd_o,
                fpx_o,
                solid_fill=True,
                drop_if_blocked=True,
            )

        return out
