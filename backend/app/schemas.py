"""Pydantic v2 request and response schemas."""

from datetime import datetime
import re
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def _validate_hhmm_str(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not _HHMM_RE.match(s):
        raise ValueError("Time must be in strict 24-hour HH:MM format (00:00 to 23:59)")
    return s


ZoneState = Literal[
    "EMPTY",
    "OCCUPIED",
    "CALLING_WAITER",
    "UNATTENDED_ALERT",
    "NEEDS_CLEANING",
]


ZoneType = Literal["table", "desk", "walkway", "entry_exit", "inner_door", "floor_display"]


class SystemSettingsBase(BaseModel):
    target_fps: float = Field(default=4.0, ge=0.5, le=30.0)
    inference_imgsz: int = Field(default=480, ge=320, le=1280)
    occupancy_dwell_seconds: float = Field(default=5.0, ge=0.5, le=120.0)
    hand_raise_hold_seconds: float = Field(default=1.8, ge=0.2, le=15.0)
    unattended_alert_seconds: float = Field(default=120.0, ge=5.0, le=3600.0)
    dirty_table_alert_seconds: float = Field(default=180.0, ge=0.0, le=3600.0)
    staff_zone_visit_threshold: int = Field(default=3, ge=2, le=20)
    staff_window_seconds: float = Field(default=600.0, ge=30.0, le=7200.0)
    sitting_hip_knee_ratio: float = Field(default=0.55, ge=0.1, le=1.5)
    pose_confidence: float = Field(default=0.25, ge=0.1, le=0.95)
    object_confidence: float = Field(default=0.35, ge=0.1, le=0.95)
    staff_proximity_radius: float = Field(default=0.15, ge=0.02, le=0.6)
    zone_padding_ratio: float = Field(default=0.10, ge=0.0, le=0.6)
    furniture_detect_confidence: float = Field(default=0.20, ge=0.05, le=0.9)
    live_stream_max_seconds: float = Field(default=0.0, ge=0.0, le=86400.0)
    live_stream_stall_seconds: float = Field(default=8.0, ge=3.0, le=60.0)
    hand_raise_head_clearance_ratio: float = Field(default=0.28, ge=0.05, le=2.0)
    action_confidence_threshold: float = Field(default=0.62, ge=0.3, le=0.99)
    max_wrist_jitter: float = Field(default=0.035, ge=0.005, le=0.3)
    sequence_window_frames: int = Field(default=10, ge=4, le=30)
    vacate_grace_seconds: float = Field(default=12.0, ge=0.0, le=120.0)
    dishware_interval_seconds: float = Field(default=4.0, ge=0.5, le=30.0)
    staff_min_travel_norm: float = Field(default=0.35, ge=0.05, le=3.0)
    dwell_reset_grace_seconds: float = Field(default=2.5, ge=0.25, le=15.0)
    stationary_staff_recovery_seconds: float = Field(default=10.0, ge=2.0, le=120.0)
    empty_baseline_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    baseline_prop_match_radius: float = Field(default=0.06, ge=0.01, le=0.30)
    min_person_zone_overlap: float = Field(default=0.25, ge=0.05, le=0.85)
    enable_hires_call_fallback: bool = Field(default=False)
    attendance_enabled: bool = Field(default=True)
    face_match_threshold: float = Field(default=0.37, ge=0.15, le=0.85)
    attendance_exit_grace_seconds: float = Field(default=45.0, ge=5.0, le=3600.0)
    attendance_recheck_seconds: float = Field(default=3.0, ge=0.5, le=60.0)
    face_roi_recheck_seconds: float = Field(default=0.25, ge=0.05, le=5.0)
    face_min_pixel_size: float = Field(default=14.0, ge=8.0, le=64.0)
    live_stream_max_dim: int = Field(default=960, ge=480, le=2560)
    live_stream_jpeg_quality: int = Field(default=78, ge=50, le=98)
    live_stream_sharpening: bool = Field(default=False)
    enable_torso_reid: bool = Field(default=False)
    enable_chair_anchor_reattach: bool = Field(default=False)
    standing_ankle_span_ratio: float = Field(default=0.75, ge=0.40, le=2.0)
    early_arrival_threshold_minutes: int = Field(default=15, ge=1, le=240)
    enable_body_reid: bool = Field(default=True)
    body_reid_threshold: float = Field(default=0.68, ge=0.40, le=0.95)
    body_reid_margin: float = Field(default=0.08, ge=0.02, le=0.40)
    face_match_margin: float = Field(default=0.10, ge=0.02, le=0.25)
    face_temporal_window: int = Field(default=2, ge=1, le=8)
    track_stitch_window_seconds: float = Field(default=20.0, ge=2.0, le=60.0)
    stitch_reid_threshold: float = Field(default=0.58, ge=0.40, le=0.90)
    ear_phone_clearance_ratio: float = Field(default=0.72, ge=0.30, le=1.20)
    live_stream_low_latency: bool = True
    rtsp_low_latency_drain: bool = True
    telegram_enabled: bool = False
    telegram_bot_token: str = Field(default="", max_length=256)
    telegram_chat_id: str = Field(default="", max_length=255)
    telegram_attendance_only: bool = True
    door_proximity_margin: float = Field(default=0.08, ge=0.02, le=0.25)
    inner_room_grace_seconds: float = Field(default=0.0, ge=0.0, le=28800.0)
    enable_clutter_detection: bool = False
    clutter_alert_seconds: float = Field(default=600.0, ge=15.0, le=3600.0)
    clutter_confidence: float = Field(default=0.28, ge=0.10, le=0.85)
    clutter_scan_interval_seconds: float = Field(default=12.0, ge=2.0, le=60.0)
    object_detect_model: str = Field(
        default="rfdetr-small",
        pattern="^(rfdetr-small|rfdetr-nano|rfdetr-medium|yolo11m|yolo11s|yolo11n)$",
    )
    object_detect_imgsz: int = Field(default=512, ge=320, le=1280)
    object_detect_interval_seconds: float = Field(default=2.0, ge=0.2, le=5.0)
    phone_confidence: float = Field(default=0.22, ge=0.10, le=0.65)
    enable_hand_phone_roi: bool = False
    show_object_boxes: bool = True
    phone_hold_grace_seconds: float = Field(default=1.5, ge=0.3, le=5.0)
    overlay_font_scale: float = Field(default=1.0, ge=0.7, le=1.8)
    enable_vlm_activity: bool = True
    vlm_backend: str = Field(default="clip_fast", pattern="^(clip_fast|gemini_api|openvino_local|openai_compatible|off)$")
    vlm_model_id: str = Field(default="CLIP-ViT-B/32-OV", max_length=160)
    vlm_api_base_url: str = Field(default="", max_length=512)
    vlm_api_key: str = Field(default="", max_length=256)
    vlm_interval_seconds: float = Field(default=3.5, ge=1.5, le=30.0)
    vlm_ttl_seconds: float = Field(default=12.0, ge=4.0, le=60.0)
    vlm_min_confidence: float = Field(default=0.60, ge=0.30, le=0.95)
    phone_alert_enabled: bool = True
    phone_alert_minutes: float = Field(default=5.0, ge=0.2, le=120.0)
    phone_session_merge_seconds: float = Field(default=15.0, ge=5.0, le=300.0)
    telegram_phone_alerts: bool = True
    shift_summary_enabled: bool = False
    shift_summary_absent_minutes: float = Field(default=10.0, ge=1.0, le=120.0)
    main_door_away_alert_minutes: float = Field(default=1.0, ge=1.0, le=240.0)
    unknown_face_telegram_enabled: bool = False
    daily_report_enabled: bool = True
    daily_report_time: str = Field(default="21:00", max_length=8)
    pose_model_name: str = Field(default="yolo11n-pose", pattern="^(yolo11n-pose|yolo11s-pose)$")
    enable_waiter_call_alerts: bool = False
    auto_hardware_tune: bool = True
    detected_hardware_tier: str = Field(default="auto", max_length=32)
    max_stream_width: int = Field(default=960, ge=480, le=1920)
    unknown_visitor_alert_enabled: bool = False
    unknown_visitor_dwell_seconds: float = Field(default=20.0, ge=3.0, le=300.0)
    unknown_visitor_cooldown_seconds: float = Field(default=180.0, ge=15.0, le=3600.0)
    unknown_visitor_after_hours_only: bool = False
    office_hours_start: str = Field(default="09:00", max_length=8)
    office_hours_end: str = Field(default="20:00", max_length=8)
    focus_phone_penalty_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    focus_late_penalty_per_min: float = Field(default=0.5, ge=0.0, le=5.0)
    tryon_gpu_dispatch_url: str = Field(default="", max_length=512)

    @field_validator("daily_report_time", "office_hours_start", "office_hours_end")
    @classmethod
    def _validate_times(cls, v: str) -> str:
        return str(_validate_hhmm_str(v))


class SystemSettingsUpdate(BaseModel):
    target_fps: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    inference_imgsz: Optional[int] = Field(default=None, ge=320, le=1280)
    occupancy_dwell_seconds: Optional[float] = Field(default=None, ge=0.5, le=120.0)
    hand_raise_hold_seconds: Optional[float] = Field(default=None, ge=0.2, le=15.0)
    unattended_alert_seconds: Optional[float] = Field(default=None, ge=5.0, le=3600.0)
    dirty_table_alert_seconds: Optional[float] = Field(default=None, ge=0.0, le=3600.0)
    staff_zone_visit_threshold: Optional[int] = Field(default=None, ge=2, le=20)
    staff_window_seconds: Optional[float] = Field(default=None, ge=30.0, le=7200.0)
    sitting_hip_knee_ratio: Optional[float] = Field(default=None, ge=0.1, le=1.5)
    pose_confidence: Optional[float] = Field(default=None, ge=0.1, le=0.95)
    object_confidence: Optional[float] = Field(default=None, ge=0.1, le=0.95)
    staff_proximity_radius: Optional[float] = Field(default=None, ge=0.02, le=0.6)
    zone_padding_ratio: Optional[float] = Field(default=None, ge=0.0, le=0.6)
    furniture_detect_confidence: Optional[float] = Field(default=None, ge=0.05, le=0.9)
    live_stream_max_seconds: Optional[float] = Field(default=None, ge=0.0, le=86400.0)
    live_stream_stall_seconds: Optional[float] = Field(default=None, ge=3.0, le=60.0)
    hand_raise_head_clearance_ratio: Optional[float] = Field(default=None, ge=0.05, le=2.0)
    action_confidence_threshold: Optional[float] = Field(default=None, ge=0.3, le=0.99)
    max_wrist_jitter: Optional[float] = Field(default=None, ge=0.005, le=0.3)
    sequence_window_frames: Optional[int] = Field(default=None, ge=4, le=30)
    vacate_grace_seconds: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    dishware_interval_seconds: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    staff_min_travel_norm: Optional[float] = Field(default=None, ge=0.05, le=3.0)
    dwell_reset_grace_seconds: Optional[float] = Field(default=None, ge=0.25, le=15.0)
    stationary_staff_recovery_seconds: Optional[float] = Field(default=None, ge=2.0, le=120.0)
    empty_baseline_seconds: Optional[float] = Field(default=None, ge=1.0, le=300.0)
    baseline_prop_match_radius: Optional[float] = Field(default=None, ge=0.01, le=0.30)
    min_person_zone_overlap: Optional[float] = Field(default=None, ge=0.05, le=0.85)
    enable_hires_call_fallback: Optional[bool] = None
    attendance_enabled: Optional[bool] = None
    face_match_threshold: Optional[float] = Field(default=None, ge=0.15, le=0.85)
    attendance_exit_grace_seconds: Optional[float] = Field(default=None, ge=5.0, le=3600.0)
    attendance_recheck_seconds: Optional[float] = Field(default=None, ge=0.5, le=60.0)
    face_roi_recheck_seconds: Optional[float] = Field(default=None, ge=0.05, le=5.0)
    face_min_pixel_size: Optional[float] = Field(default=None, ge=8.0, le=64.0)
    live_stream_max_dim: Optional[int] = Field(default=None, ge=480, le=2560)
    live_stream_jpeg_quality: Optional[int] = Field(default=None, ge=50, le=98)
    live_stream_sharpening: Optional[bool] = None
    enable_torso_reid: Optional[bool] = None
    enable_chair_anchor_reattach: Optional[bool] = None
    standing_ankle_span_ratio: Optional[float] = Field(default=None, ge=0.40, le=2.0)
    early_arrival_threshold_minutes: Optional[int] = Field(default=None, ge=1, le=240)
    enable_body_reid: Optional[bool] = None
    body_reid_threshold: Optional[float] = Field(default=None, ge=0.40, le=0.95)
    body_reid_margin: Optional[float] = Field(default=None, ge=0.02, le=0.40)
    face_match_margin: Optional[float] = Field(default=None, ge=0.02, le=0.25)
    face_temporal_window: Optional[int] = Field(default=None, ge=1, le=8)
    track_stitch_window_seconds: Optional[float] = Field(default=None, ge=2.0, le=60.0)
    stitch_reid_threshold: Optional[float] = Field(default=None, ge=0.40, le=0.90)
    ear_phone_clearance_ratio: Optional[float] = Field(default=None, ge=0.30, le=1.20)
    live_stream_low_latency: Optional[bool] = None
    rtsp_low_latency_drain: Optional[bool] = None
    telegram_enabled: Optional[bool] = None
    telegram_bot_token: Optional[str] = Field(default=None, max_length=256)
    telegram_chat_id: Optional[str] = Field(default=None, max_length=255)
    telegram_attendance_only: Optional[bool] = None
    door_proximity_margin: Optional[float] = Field(default=None, ge=0.02, le=0.25)
    inner_room_grace_seconds: Optional[float] = Field(default=None, ge=0.0, le=28800.0)
    enable_clutter_detection: Optional[bool] = None
    clutter_alert_seconds: Optional[float] = Field(default=None, ge=15.0, le=3600.0)
    clutter_confidence: Optional[float] = Field(default=None, ge=0.10, le=0.85)
    clutter_scan_interval_seconds: Optional[float] = Field(default=None, ge=2.0, le=60.0)
    object_detect_model: Optional[str] = Field(
        default=None,
        pattern="^(rfdetr-small|rfdetr-nano|rfdetr-medium|yolo11m|yolo11s|yolo11n)$",
    )
    object_detect_imgsz: Optional[int] = Field(default=None, ge=320, le=1280)
    object_detect_interval_seconds: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    phone_confidence: Optional[float] = Field(default=None, ge=0.10, le=0.65)
    enable_hand_phone_roi: Optional[bool] = None
    show_object_boxes: Optional[bool] = None
    phone_hold_grace_seconds: Optional[float] = Field(default=None, ge=0.3, le=5.0)
    overlay_font_scale: Optional[float] = Field(default=None, ge=0.7, le=1.8)
    enable_vlm_activity: Optional[bool] = None
    vlm_backend: Optional[str] = Field(default=None, pattern="^(clip_fast|gemini_api|openvino_local|openai_compatible|off)$")
    vlm_model_id: Optional[str] = Field(default=None, max_length=160)
    vlm_api_base_url: Optional[str] = Field(default=None, max_length=512)
    vlm_api_key: Optional[str] = Field(default=None, max_length=256)
    vlm_interval_seconds: Optional[float] = Field(default=None, ge=1.5, le=30.0)
    vlm_ttl_seconds: Optional[float] = Field(default=None, ge=4.0, le=60.0)
    vlm_min_confidence: Optional[float] = Field(default=None, ge=0.30, le=0.95)
    phone_alert_enabled: Optional[bool] = None
    phone_alert_minutes: Optional[float] = Field(default=None, ge=0.2, le=120.0)
    phone_session_merge_seconds: Optional[float] = Field(default=None, ge=5.0, le=300.0)
    telegram_phone_alerts: Optional[bool] = None
    shift_summary_enabled: Optional[bool] = None
    shift_summary_absent_minutes: Optional[float] = Field(default=None, ge=1.0, le=120.0)
    main_door_away_alert_minutes: Optional[float] = Field(default=None, ge=1.0, le=240.0)
    unknown_face_telegram_enabled: Optional[bool] = None
    daily_report_enabled: Optional[bool] = None
    daily_report_time: Optional[str] = Field(default=None, max_length=8)
    pose_model_name: Optional[str] = Field(default=None, pattern="^(yolo11n-pose|yolo11s-pose)$")
    enable_waiter_call_alerts: Optional[bool] = None
    auto_hardware_tune: Optional[bool] = None
    detected_hardware_tier: Optional[str] = Field(default=None, max_length=32)
    max_stream_width: Optional[int] = Field(default=None, ge=480, le=1920)
    unknown_visitor_alert_enabled: Optional[bool] = None
    unknown_visitor_dwell_seconds: Optional[float] = Field(default=None, ge=3.0, le=300.0)
    unknown_visitor_cooldown_seconds: Optional[float] = Field(default=None, ge=15.0, le=3600.0)
    unknown_visitor_after_hours_only: Optional[bool] = None
    office_hours_start: Optional[str] = Field(default=None, max_length=8)
    office_hours_end: Optional[str] = Field(default=None, max_length=8)
    focus_phone_penalty_weight: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    focus_late_penalty_per_min: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    tryon_gpu_dispatch_url: Optional[str] = Field(default=None, max_length=512)

    @field_validator("daily_report_time", "office_hours_start", "office_hours_end")
    @classmethod
    def _validate_opt_times(cls, v: Optional[str]) -> Optional[str]:
        return _validate_hhmm_str(v)


class SystemSettingsOut(SystemSettingsBase):
    id: int
    updated_at: datetime

    model_config = {"from_attributes": True}


class CameraCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    source: str = Field(..., min_length=1, max_length=512)
    location: str = Field(default="Main Floor", min_length=1, max_length=120)
    enabled: bool = True


class CameraUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    source: Optional[str] = Field(default=None, min_length=1, max_length=512)
    location: Optional[str] = Field(default=None, min_length=1, max_length=120)
    enabled: Optional[bool] = None


class CameraOut(BaseModel):
    id: int
    name: str
    source: str
    location: str
    enabled: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ZoneCreate(BaseModel):
    camera_id: int
    name: str = Field(..., min_length=1, max_length=120)
    zone_type: ZoneType = "table"
    points: list[list[float]] = Field(..., min_length=3)

    @field_validator("points")
    @classmethod
    def validate_normalized_points(cls, pts: list[list[float]]) -> list[list[float]]:
        if len(pts) < 3:
            raise ValueError("Polygon must have at least 3 points")
        validated: list[list[float]] = []
        for p in pts:
            if len(p) != 2:
                raise ValueError("Each polygon point must be [x, y]")
            x, y = float(p[0]), float(p[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Polygon coordinates must be normalized between 0.0 and 1.0")
            validated.append([round(x, 6), round(y, 6)])
        return validated


class ZoneUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    zone_type: Optional[ZoneType] = None
    points: Optional[list[list[float]]] = None

    @field_validator("points")
    @classmethod
    def validate_normalized_points(cls, pts: Optional[list[list[float]]]) -> Optional[list[list[float]]]:
        if pts is None:
            return None
        return ZoneCreate.validate_normalized_points(pts)


class ZoneOut(BaseModel):
    id: int
    camera_id: int
    name: str
    zone_type: str
    points: list[list[float]]
    state: str
    state_changed_at: datetime
    occupied_since: Optional[datetime] = None
    last_staff_visit_at: Optional[datetime] = None
    calling_since: Optional[datetime] = None
    dirty_since: Optional[datetime] = None
    clutter_since: Optional[datetime] = None
    occupant_count: int
    dishware_count: int
    clutter_count: int = 0
    active_track_ids: list[int] = Field(default_factory=list)
    updated_at: datetime


class AlertEventOut(BaseModel):
    id: int
    zone_id: Optional[int] = None
    zone_name: str
    camera_id: int
    event_type: str
    severity: str
    message: str
    status: str
    created_at: datetime
    resolved_at: Optional[datetime] = None
    response_time_seconds: Optional[float] = None
    resolved_by: Optional[str] = None
    feedback_label: Optional[str] = None

    model_config = {"from_attributes": True}


class AttendRequest(BaseModel):
    resolved_by: str = Field(default="Waiter", max_length=64)
    is_false_alarm: bool = False


class AlertFeedbackRequest(BaseModel):
    is_false_alarm: bool = True
    resolved_by: str = Field(default="Waiter", max_length=64)


class ZoneObservation(BaseModel):
    zone_id: int
    occupied_confirmed: bool = False
    occupant_count: int = 0
    hand_raise_confirmed: bool = False
    staff_present_near_zone: bool = False
    dishware_count: int = 0
    clutter_count: int = 0
    active_track_ids: list[int] = Field(default_factory=list)
    pose_sequence: Optional[list[list[list[float]]]] = None


class HardwareTelemetryPayload(BaseModel):
    device_label: str = "Initializing..."
    backend: str = "unknown"
    hardware_tier: str = "auto"
    total_ram_gb: float = 0.0
    vram_gb: float = 0.0
    cpu_cores: int = 0
    recommended_fps: float = 0.0
    recommended_imgsz: int = 640
    recommended_capture_res: str = ""
    recommended_stream_width: int = 960
    recommended_vlm_backend: str = "clip_fast"
    camera_health: list[dict] = Field(default_factory=list)
    fps: float = 0.0
    inference_latency_ms: float = 0.0
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    gpu_memory_mb: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None
    active_cameras: int = 0
    staff_tracks_active: int = 0
    imgsz: int = 640
    threads_capped_to: int = 1
    vlm_state: str = "off"
    vlm_detail: str = ""
    pose_latency_ms: float = 0.0
    object_latency_ms: float = 0.0
    vlm_avg_seconds: float = 0.0
    frame_age_seconds: float = 0.0
    timestamp: Optional[datetime] = None


class AttendanceObservation(BaseModel):
    employee_id: int
    track_id: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    current_activity: str = Field(default="", max_length=64)


class UnassignedCallObservation(BaseModel):
    track_id: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    pose_sequence: Optional[list[list[list[float]]]] = None


class ObjectInventoryCounts(BaseModel):
    laptops: int = 0
    monitors: int = 0
    phones: int = 0
    phones_in_hand: int = 0
    phones_on_desk: int = 0
    bottles: int = 0
    bags: int = 0


class DeskMonitorStatus(BaseModel):
    zone_id: int
    index: int = 1
    name: str
    zone_type: str = "desk"
    occupied: bool = False
    occupied_seconds: float = 0.0
    on_phone_now: bool = False
    phone_seconds: float = 0.0
    occupant_names: list[str] = Field(default_factory=list)
    activity: str = "Empty"


class PhoneSessionSummaryOut(BaseModel):
    id: int = 0
    started_at: datetime
    ended_at: Optional[datetime] = None
    duration_seconds: float = 0.0
    is_active: bool = False
    evidence: str = ""


class PhoneUsageSessionOut(BaseModel):
    id: int
    employee_id: Optional[int] = None
    person_key: str
    person_name: str
    date_str: str
    camera_id: int
    started_at: datetime
    last_phone_at: datetime
    ended_at: Optional[datetime] = None
    duration_seconds: float
    is_active: bool
    alert_sent: bool
    evidence: str = ""

    model_config = {"from_attributes": True}


class PersonMonitorStatus(BaseModel):
    track_id: int
    employee_id: Optional[int] = None
    name: str
    role: Optional[str] = None
    confidence: float = 0.0
    on_phone: bool = False
    phone_seconds: float = 0.0
    dwell_seconds: float = 0.0
    first_seen_at: Optional[datetime] = None
    total_day_dwell_seconds: float = 0.0
    phone_evidence: str = ""
    activity_reason: str = ""
    id_reason: str = ""
    unknown_cluster_id: str = ""
    human_verified: bool = True
    current_phone_started_at: Optional[datetime] = None
    current_phone_session_seconds: float = 0.0
    recent_phone_sessions: list[PhoneSessionSummaryOut] = Field(default_factory=list)
    activity: str = "Sitting"
    zone_name: Optional[str] = None


class AssignTrackRequest(BaseModel):
    track_id: int = Field(ge=0)
    employee_id: int = Field(ge=1)


class CameraMonitorSummary(BaseModel):
    camera_id: int
    object_counts: ObjectInventoryCounts = Field(default_factory=ObjectInventoryCounts)
    desks: list[DeskMonitorStatus] = Field(default_factory=list)
    persons: list[PersonMonitorStatus] = Field(default_factory=list)
    timestamp: Optional[datetime] = None


class SpatialHeatmapDelta(BaseModel):
    grid_w: int = Field(default=16, ge=4, le=64)
    grid_h: int = Field(default=9, ge=4, le=36)
    cells: list[float] = Field(default_factory=list)
    sample_count: int = Field(default=0, ge=0)


class ActivityFeedbackCreate(BaseModel):
    camera_id: int
    employee_id: Optional[int] = None
    person_name: str = Field(min_length=1, max_length=120)
    predicted_activity: str = Field(min_length=1, max_length=64)
    corrected_activity: str = Field(min_length=1, max_length=64)
    evidence: str = Field(default="", max_length=96)
    note: str = Field(default="", max_length=256)


class VisionTelemetryBatch(BaseModel):
    camera_id: int
    observations: list[ZoneObservation] = Field(default_factory=list)
    unassigned_calls: list[UnassignedCallObservation] = Field(default_factory=list)
    attendance_observations: list[AttendanceObservation] = Field(default_factory=list)
    active_person_count: Optional[int] = None
    exit_gate_configured: bool = False
    departed_via_main_door_emp_ids: list[int] = Field(default_factory=list)
    inner_room_emp_ids: list[int] = Field(default_factory=list)
    heatmap_delta: Optional[SpatialHeatmapDelta] = None
    monitor_summary: Optional[CameraMonitorSummary] = None
    hardware: Optional[HardwareTelemetryPayload] = None


class KPIStatsOut(BaseModel):
    total_hand_raises: int
    avg_response_time_seconds: Optional[float]
    slowest_response_time_seconds: Optional[float]
    active_alerts_count: int
    occupied_zones_count: int
    total_zones_count: int
    needs_cleaning_count: int


class VisionConfigOut(BaseModel):
    settings: SystemSettingsOut
    cameras: list[CameraOut]
    zones: list[ZoneOut]


AutoDetectMode = Literal["group_by_table", "individual_chairs"]


class AutoDetectRequest(BaseModel):
    mode: AutoDetectMode = "group_by_table"
    zone_padding_ratio: Optional[float] = Field(default=None, ge=0.0, le=0.6)
    confidence: Optional[float] = Field(default=None, ge=0.05, le=0.9)


class AutoDetectedZoneOut(BaseModel):
    temp_id: str
    name: str
    zone_type: Literal["table", "desk"] = "desk"
    points: list[list[float]]
    source_class: str
    chair_count: int = 0
    confidence: float = 0.0


class AutoDetectResponse(BaseModel):
    camera_id: int
    mode: AutoDetectMode
    zone_padding_ratio: float
    confidence: float
    raw_tables_count: int
    raw_chairs_count: int
    zones: list[AutoDetectedZoneOut]


class ZoneBatchCreate(BaseModel):
    zones: list[ZoneCreate] = Field(..., min_length=1)


class MagicSnapRequest(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    mode: AutoDetectMode = "group_by_table"


class MagicSnapResponse(BaseModel):
    camera_id: int
    mode: AutoDetectMode
    zone: AutoDetectedZoneOut


class RetrainActionResponse(BaseModel):
    trained_samples: int
    feedback_positives: int
    feedback_negatives: int
    validation_accuracy: float
    onnx_path: str
    vision_reloaded: bool = False


EmployeeRole = Literal["employee", "cleaning", "manager"]


def _validate_hhmm(value: str) -> str:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError("Time must be HH:MM (24-hour format)")
    hh, mm = int(parts[0]), int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError("Hour must be 00..23 and minute 00..59")
    return f"{hh:02d}:{mm:02d}"


class EmployeeCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    role: EmployeeRole = "employee"
    gender: str = Field(default="", pattern="^(|male|female)$")
    department: str = Field(default="Office", min_length=1, max_length=80)
    shift_start_time: str = Field(default="10:00", max_length=8)
    shift_end_time: str = Field(default="19:00", max_length=8)
    grace_minutes: int = Field(default=15, ge=0, le=120)
    notify_owner_on_arrival: bool = True
    active: bool = True

    @field_validator("shift_start_time", "shift_end_time")
    @classmethod
    def check_hhmm(cls, v: str) -> str:
        return _validate_hhmm(v)


class EmployeeUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    role: Optional[EmployeeRole] = None
    gender: Optional[str] = Field(default=None, pattern="^(|male|female)$")
    department: Optional[str] = Field(default=None, min_length=1, max_length=80)
    shift_start_time: Optional[str] = Field(default=None, max_length=8)
    shift_end_time: Optional[str] = Field(default=None, max_length=8)
    grace_minutes: Optional[int] = Field(default=None, ge=0, le=120)
    notify_owner_on_arrival: Optional[bool] = None
    active: Optional[bool] = None

    @field_validator("shift_start_time", "shift_end_time")
    @classmethod
    def check_hhmm(cls, v: Optional[str]) -> Optional[str]:
        return _validate_hhmm(v) if v is not None else None


class EmployeeOut(BaseModel):
    id: int
    name: str
    role: str
    gender: str = ""
    department: str
    shift_start_time: str
    shift_end_time: str
    grace_minutes: int
    notify_owner_on_arrival: bool
    active: bool
    enrolled_photo_count: int = 0
    photo_thumbnails: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class EmployeePhotoUploadOut(BaseModel):
    employee: EmployeeOut
    added_count: int
    scores: list[float]
    similarity_warnings: list[str] = Field(default_factory=list)


class VisionEmployeeOut(BaseModel):
    id: int
    name: str
    role: str
    gender: str = ""
    active: bool
    face_embeddings: list[list[float]] = Field(default_factory=list)
    daily_face_embeddings: list[list[float]] = Field(default_factory=list)
    daily_torso_signatures: list[list[float]] = Field(default_factory=list)
    daily_body_embeddings: list[list[float]] = Field(default_factory=list)
    last_seat_bbox: list[float] = Field(default_factory=list)
    last_seat_ts: float = 0.0


class DailyReidUpdateBody(BaseModel):
    date_str: str = Field(..., min_length=8, max_length=16)
    daily_face_embeddings: list[list[float]] = Field(default_factory=list, max_length=10)
    daily_torso_signatures: list[list[float]] = Field(default_factory=list, max_length=6)
    daily_body_embeddings: list[list[float]] = Field(default_factory=list, max_length=24)
    last_seat_bbox: list[float] = Field(default_factory=list, max_length=4)
    last_seat_ts: float = 0.0


class AttendanceSessionOut(BaseModel):
    id: int
    in_at: datetime
    out_at: Optional[datetime] = None
    duration_minutes: float
    camera_id: int
    camera_name: str = ""
    is_active: bool


class TelegramTestRequest(BaseModel):
    bot_token: Optional[str] = Field(default=None, max_length=256)
    chat_id: Optional[str] = Field(default=None, max_length=64)


class TelegramTestResponse(BaseModel):
    ok: bool
    detail: str


class TelegramChatCandidate(BaseModel):
    id: str
    title: str
    type: str = "private"


class TelegramDetectChatResponse(BaseModel):
    ok: bool
    detail: str
    bot_username: str = ""
    chats: list[TelegramChatCandidate] = []


class ShiftSummaryItemOut(BaseModel):
    employee_id: int
    employee_name: str
    shift_start_time: str
    shift_end_time: str
    first_seen_at: datetime
    last_seen_at: datetime
    span_minutes: float
    phone_minutes: float
    phone_sessions_text: str = ""
    status: str = "ready"  # ready | still_present | waiting_shift_end | waiting_absent_buffer | already_sent
    message: str = ""


class ShiftSummaryPreviewResponse(BaseModel):
    ok: bool
    sent_count: int = 0
    detail: str = ""
    items: list[ShiftSummaryItemOut] = Field(default_factory=list)


class AttendanceLogOut(BaseModel):
    id: int
    employee_id: int
    employee_name: str
    employee_role: str
    department: str
    shift_start_time: str
    shift_end_time: str = "19:00"
    date_str: str
    camera_id: int
    first_seen_at: datetime
    last_seen_at: datetime
    exit_at: Optional[datetime] = None
    last_completed_out_at: Optional[datetime] = None
    is_currently_present: bool
    visit_count: int
    status: str
    late_minutes: int
    overtime_minutes: int = 0
    total_present_minutes: float
    total_span_minutes: float = 0.0
    total_break_minutes: float = 0.0
    match_confidence: float
    owner_notified: bool
    current_activity: str = ""
    sessions: list[AttendanceSessionOut] = Field(default_factory=list)
