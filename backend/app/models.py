"""SQLAlchemy ORM models for cameras, polygon zones, rule settings, and alert events."""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    """Return timezone-naive UTC datetime for cross-DB SQLite/PostgreSQL compatibility."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class SystemSettings(Base):
    """Dynamic rules and hardware inference configuration persisted in DB."""

    __tablename__ = "system_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    target_fps: Mapped[float] = mapped_column(Float, default=4.0, nullable=False)
    inference_imgsz: Mapped[int] = mapped_column(Integer, default=480, nullable=False)
    occupancy_dwell_seconds: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    hand_raise_hold_seconds: Mapped[float] = mapped_column(Float, default=1.8, nullable=False)
    unattended_alert_seconds: Mapped[float] = mapped_column(Float, default=120.0, nullable=False)
    dirty_table_alert_seconds: Mapped[float] = mapped_column(Float, default=180.0, nullable=False)
    staff_zone_visit_threshold: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    staff_window_seconds: Mapped[float] = mapped_column(Float, default=600.0, nullable=False)
    sitting_hip_knee_ratio: Mapped[float] = mapped_column(Float, default=0.55, nullable=False)
    pose_confidence: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    object_confidence: Mapped[float] = mapped_column(Float, default=0.35, nullable=False)
    staff_proximity_radius: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)
    zone_padding_ratio: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    furniture_detect_confidence: Mapped[float] = mapped_column(Float, default=0.20, nullable=False)
    live_stream_max_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    live_stream_stall_seconds: Mapped[float] = mapped_column(Float, default=8.0, nullable=False)
    hand_raise_head_clearance_ratio: Mapped[float] = mapped_column(Float, default=0.28, nullable=False)
    action_confidence_threshold: Mapped[float] = mapped_column(Float, default=0.62, nullable=False)
    max_wrist_jitter: Mapped[float] = mapped_column(Float, default=0.035, nullable=False)
    sequence_window_frames: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    vacate_grace_seconds: Mapped[float] = mapped_column(Float, default=12.0, nullable=False)
    dishware_interval_seconds: Mapped[float] = mapped_column(Float, default=4.0, nullable=False)
    staff_min_travel_norm: Mapped[float] = mapped_column(Float, default=0.35, nullable=False)
    dwell_reset_grace_seconds: Mapped[float] = mapped_column(Float, default=2.5, nullable=False)
    stationary_staff_recovery_seconds: Mapped[float] = mapped_column(Float, default=10.0, nullable=False)
    empty_baseline_seconds: Mapped[float] = mapped_column(Float, default=15.0, nullable=False)
    baseline_prop_match_radius: Mapped[float] = mapped_column(Float, default=0.06, nullable=False)
    min_person_zone_overlap: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    enable_hires_call_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    attendance_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    face_match_threshold: Mapped[float] = mapped_column(Float, default=0.37, nullable=False)
    attendance_exit_grace_seconds: Mapped[float] = mapped_column(Float, default=45.0, nullable=False)
    attendance_recheck_seconds: Mapped[float] = mapped_column(Float, default=3.0, nullable=False)
    face_roi_recheck_seconds: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    face_min_pixel_size: Mapped[float] = mapped_column(Float, default=14.0, nullable=False)
    live_stream_max_dim: Mapped[int] = mapped_column(Integer, default=960, nullable=False)
    live_stream_jpeg_quality: Mapped[int] = mapped_column(Integer, default=78, nullable=False)
    live_stream_sharpening: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_torso_reid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_chair_anchor_reattach: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    standing_ankle_span_ratio: Mapped[float] = mapped_column(Float, default=0.75, nullable=False)
    early_arrival_threshold_minutes: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    enable_body_reid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    body_reid_threshold: Mapped[float] = mapped_column(Float, default=0.68, nullable=False)
    body_reid_margin: Mapped[float] = mapped_column(Float, default=0.08, nullable=False)
    face_match_margin: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    face_temporal_window: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    track_stitch_window_seconds: Mapped[float] = mapped_column(Float, default=20.0, nullable=False)
    stitch_reid_threshold: Mapped[float] = mapped_column(Float, default=0.58, nullable=False)
    ear_phone_clearance_ratio: Mapped[float] = mapped_column(Float, default=0.72, nullable=False)
    live_stream_low_latency: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    rtsp_low_latency_drain: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    telegram_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    telegram_bot_token: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    telegram_chat_id: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    telegram_attendance_only: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    door_proximity_margin: Mapped[float] = mapped_column(Float, default=0.08, nullable=False)
    inner_room_grace_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    enable_clutter_detection: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    clutter_alert_seconds: Mapped[float] = mapped_column(Float, default=600.0, nullable=False)
    clutter_confidence: Mapped[float] = mapped_column(Float, default=0.28, nullable=False)
    clutter_scan_interval_seconds: Mapped[float] = mapped_column(Float, default=12.0, nullable=False)
    object_detect_model: Mapped[str] = mapped_column(String(32), default="rfdetr-small", nullable=False)
    object_detect_imgsz: Mapped[int] = mapped_column(Integer, default=512, nullable=False)
    object_detect_interval_seconds: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)
    phone_confidence: Mapped[float] = mapped_column(Float, default=0.22, nullable=False)
    enable_hand_phone_roi: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    show_object_boxes: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    phone_hold_grace_seconds: Mapped[float] = mapped_column(Float, default=1.5, nullable=False)
    overlay_font_scale: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    enable_vlm_activity: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    vlm_backend: Mapped[str] = mapped_column(String(32), default="clip_fast", nullable=False)
    vlm_model_id: Mapped[str] = mapped_column(
        String(160), default="CLIP-ViT-B/32-OV", nullable=False
    )
    vlm_api_base_url: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    vlm_api_key: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    vlm_interval_seconds: Mapped[float] = mapped_column(Float, default=3.5, nullable=False)
    vlm_ttl_seconds: Mapped[float] = mapped_column(Float, default=12.0, nullable=False)
    vlm_min_confidence: Mapped[float] = mapped_column(Float, default=0.60, nullable=False)
    phone_alert_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    phone_alert_minutes: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    phone_session_merge_seconds: Mapped[float] = mapped_column(Float, default=15.0, nullable=False)
    telegram_phone_alerts: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    shift_summary_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    shift_summary_absent_minutes: Mapped[float] = mapped_column(Float, default=10.0, nullable=False)
    shift_summary_sent_date: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    shift_summary_sent_emp_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    main_door_away_alert_minutes: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    unknown_face_telegram_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    daily_report_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    daily_report_time: Mapped[str] = mapped_column(String(8), default="21:00", nullable=False)
    daily_report_sent_date: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    pose_model_name: Mapped[str] = mapped_column(String(32), default="yolo11n-pose", nullable=False)
    enable_waiter_call_alerts: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auto_hardware_tune: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    detected_hardware_tier: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    max_stream_width: Mapped[int] = mapped_column(Integer, default=960, nullable=False)
    unknown_visitor_alert_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    unknown_visitor_dwell_seconds: Mapped[float] = mapped_column(Float, default=20.0, nullable=False)
    unknown_visitor_cooldown_seconds: Mapped[float] = mapped_column(Float, default=180.0, nullable=False)
    unknown_visitor_after_hours_only: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    office_hours_start: Mapped[str] = mapped_column(String(8), default="09:00", nullable=False)
    office_hours_end: Mapped[str] = mapped_column(String(8), default="20:00", nullable=False)
    focus_phone_penalty_weight: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    focus_late_penalty_per_min: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    tryon_gpu_dispatch_url: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class ActivityInterval(Base):
    """Transition-only per-person activity interval powering 24h swimlane timelines & analytics."""

    __tablename__ = "activity_intervals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("employees.id", ondelete="SET NULL"), nullable=True, index=True
    )
    person_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    person_name: Mapped[str] = mapped_column(String(120), nullable=False)
    date_str: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    activity: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evidence: Mapped[str] = mapped_column(String(96), default="", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)


class SpatialHeatmapDay(Base):
    """Daily aggregated 16x9 spatial occupancy dwell matrix per camera (< 2 KB/day)."""

    __tablename__ = "spatial_heatmap_days"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    date_str: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    grid_w: Mapped[int] = mapped_column(Integer, default=16, nullable=False)
    grid_h: Mapped[int] = mapped_column(Integer, default=9, nullable=False)
    cells_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class ActivityFeedback(Base):
    """Operator-submitted 'Wrong label?' corrections powering AI self-diagnostics & accuracy tracking."""

    __tablename__ = "activity_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    employee_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    person_name: Mapped[str] = mapped_column(String(120), nullable=False)
    predicted_activity: Mapped[str] = mapped_column(String(64), nullable=False)
    corrected_activity: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence: Mapped[str] = mapped_column(String(96), default="", nullable=False)
    note: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False, index=True)


class Camera(Base):
    """Configured video source (RTSP URL, webcam index, or video file)."""

    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    source: Mapped[str] = mapped_column(String(512), nullable=False)
    location: Mapped[str] = mapped_column(String(120), default="Main Floor", nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    zones: Mapped[list["Zone"]] = relationship(
        "Zone", back_populates="camera", cascade="all, delete-orphan"
    )


class Zone(Base):
    """Normalized polygon zone representing a dining table or office desk."""

    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(32), default="table", nullable=False)
    points_json: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="EMPTY", nullable=False, index=True)
    state_changed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    occupied_since: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_staff_visit_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    calling_since: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    dirty_since: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    clutter_since: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    occupant_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    dishware_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    clutter_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    active_track_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    camera: Mapped["Camera"] = relationship("Camera", back_populates="zones")
    alerts: Mapped[list["AlertEvent"]] = relationship(
        "AlertEvent", back_populates="zone", cascade="all, delete-orphan"
    )


class AlertEvent(Base):
    """Persisted alert and state transition log used for live feed and KPI metrics."""

    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("zones.id", ondelete="CASCADE"), nullable=True, index=True
    )
    zone_name: Mapped[str] = mapped_column(String(120), nullable=False)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(20), default="warning", nullable=False)
    message: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="ACTIVE", nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False, index=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    response_time_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    resolved_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    pose_sequence_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    feedback_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    zone: Mapped[Optional["Zone"]] = relationship("Zone", back_populates="alerts")


class Employee(Base):
    """Enrolled employee or cleaning staff member with configurable shift & SFace embeddings."""

    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="employee", nullable=False)  # employee | cleaning | manager
    gender: Mapped[str] = mapped_column(String(16), default="", nullable=False)  # "" | male | female
    department: Mapped[str] = mapped_column(String(80), default="Office", nullable=False)
    shift_start_time: Mapped[str] = mapped_column(String(8), default="10:00", nullable=False)  # HH:MM local 24h
    shift_end_time: Mapped[str] = mapped_column(String(8), default="19:00", nullable=False)
    grace_minutes: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    notify_owner_on_arrival: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    face_embeddings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    photo_thumbnails_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    daily_reid_date: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    daily_reid_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    attendance_logs: Mapped[list["AttendanceLog"]] = relationship(
        "AttendanceLog", back_populates="employee", cascade="all, delete-orphan"
    )


class AttendanceLog(Base):
    """Daily entry, presence continuity, and automatic exit record per employee."""

    __tablename__ = "attendance_logs"
    __table_args__ = (UniqueConstraint("employee_id", "date_str", name="uq_attendance_logs_emp_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.id", ondelete="CASCADE"), nullable=False, index=True
    )
    date_str: Mapped[str] = mapped_column(String(16), nullable=False, index=True)  # YYYY-MM-DD (local date)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    active_session_start: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    exit_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    accumulated_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_currently_present: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    visit_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="ON_TIME", nullable=False)  # ON_TIME | LATE | EARLY
    late_minutes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    match_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    owner_notified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    exit_alert_sent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_departure_route: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    last_zone_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    current_activity: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    employee: Mapped["Employee"] = relationship("Employee", back_populates="attendance_logs")
    sessions: Mapped[list["AttendanceSession"]] = relationship(
        "AttendanceSession",
        back_populates="attendance_log",
        order_by="AttendanceSession.in_at.asc()",
        cascade="all, delete-orphan",
    )


class AttendanceSession(Base):
    """Individual IN -> OUT presence interval inside an employee's daily AttendanceLog."""

    __tablename__ = "attendance_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    attendance_log_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("attendance_logs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    employee_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("employees.id", ondelete="CASCADE"), nullable=False, index=True
    )
    date_str: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False)
    in_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    out_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="ACTIVE", nullable=False)

    attendance_log: Mapped["AttendanceLog"] = relationship("AttendanceLog", back_populates="sessions")


class PhoneUsageSession(Base):
    """Persistent per-person phone usage interval for exact clock logs & 5-min Telegram alerts."""

    __tablename__ = "phone_usage_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("employees.id", ondelete="SET NULL"), nullable=True, index=True
    )
    person_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    person_name: Mapped[str] = mapped_column(String(120), nullable=False)
    date_str: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    camera_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    last_phone_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    alert_sent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    evidence: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class Store(Base):
    """Multi-tenant B2B retail store participating in Virtual Try-On."""

    __tablename__ = "stores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    currency: Mapped[str] = mapped_column(String(12), default="INR", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    products: Mapped[list["Product"]] = relationship(
        "Product", back_populates="store", cascade="all, delete-orphan"
    )
    tryon_sessions: Mapped[list["TryOnSession"]] = relationship(
        "TryOnSession", back_populates="store"
    )


class Product(Base):
    """Store garment catalog item supporting upper, lower, or full-body outfits."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    store_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("stores.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    brand: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    garment_category: Mapped[str] = mapped_column(String(32), default="upper_body", nullable=False)
    price_cents: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    store: Mapped["Store"] = relationship("Store", back_populates="products")
    variants: Mapped[list["ProductVariant"]] = relationship(
        "ProductVariant", back_populates="product", cascade="all, delete-orphan"
    )


class ProductVariant(Base):
    """SKU-level garment variant with live Gender, Size, stock count, and reference images."""

    __tablename__ = "product_variants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sku: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    gender: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    size: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    color_name: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    stock_quantity: Mapped[int] = mapped_column(Integer, default=0, nullable=False, index=True)
    front_image_url: Mapped[str] = mapped_column(Text, nullable=False)
    back_image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    detail_images_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    product: Mapped["Product"] = relationship("Product", back_populates="variants")
    tryon_sessions: Mapped[list["TryOnSession"]] = relationship(
        "TryOnSession", back_populates="variant"
    )


class CustomGarment(Base):
    """User-uploaded custom cloth references (photo or screenshot, unlimited images for model refinement)."""

    __tablename__ = "custom_garments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200), default="Custom Outfit", nullable=False)
    garment_category: Mapped[str] = mapped_column(String(32), default="upper_body", nullable=False)
    gender_hint: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    size_hint: Mapped[str] = mapped_column(String(24), default="", nullable=False)
    reference_images_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    tryon_sessions: Mapped[list["TryOnSession"]] = relationship(
        "TryOnSession", back_populates="custom_garment"
    )


class TryOnSession(Base):
    """Async Virtual Try-On job tracking Front, Right, Back, and Left 360-degree generated views."""

    __tablename__ = "tryon_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    store_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("stores.id", ondelete="SET NULL"), nullable=True, index=True
    )
    variant_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("product_variants.id", ondelete="SET NULL"), nullable=True, index=True
    )
    custom_garment_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("custom_garments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    source_mode: Mapped[str] = mapped_column(String(32), default="custom_upload", nullable=False)
    selected_gender: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    selected_size: Mapped[str] = mapped_column(String(24), default="", nullable=False)
    garment_category: Mapped[str] = mapped_column(String(32), default="upper_body", nullable=False)
    user_photo_url: Mapped[str] = mapped_column(Text, nullable=False)
    user_photo_type: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    cloth_reference_urls_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False, index=True)
    progress_percent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    front_result_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    right_result_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    back_result_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    left_result_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    modal_call_id: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    cart_added_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    store: Mapped[Optional["Store"]] = relationship("Store", back_populates="tryon_sessions")
    variant: Mapped[Optional["ProductVariant"]] = relationship("ProductVariant", back_populates="tryon_sessions")
    custom_garment: Mapped[Optional["CustomGarment"]] = relationship(
        "CustomGarment", back_populates="tryon_sessions"
    )

