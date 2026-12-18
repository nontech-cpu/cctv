export type ZoneState =
  | "EMPTY"
  | "OCCUPIED"
  | "CALLING_WAITER"
  | "UNATTENDED_ALERT"
  | "NEEDS_CLEANING";

export interface SystemSettings {
  id: number;
  target_fps: number;
  inference_imgsz: number;
  occupancy_dwell_seconds: number;
  hand_raise_hold_seconds: number;
  unattended_alert_seconds: number;
  dirty_table_alert_seconds: number;
  staff_zone_visit_threshold: number;
  staff_window_seconds: number;
  sitting_hip_knee_ratio: number;
  pose_confidence: number;
  object_confidence: number;
  staff_proximity_radius: number;
  zone_padding_ratio: number;
  furniture_detect_confidence: number;
  live_stream_max_seconds: number;
  live_stream_stall_seconds: number;
  hand_raise_head_clearance_ratio: number;
  action_confidence_threshold: number;
  max_wrist_jitter: number;
  sequence_window_frames: number;
  vacate_grace_seconds: number;
  dishware_interval_seconds: number;
  staff_min_travel_norm: number;
  dwell_reset_grace_seconds: number;
  stationary_staff_recovery_seconds: number;
  empty_baseline_seconds: number;
  baseline_prop_match_radius: number;
  min_person_zone_overlap: number;
  enable_hires_call_fallback: boolean;
  attendance_enabled: boolean;
  face_match_threshold: number;
  attendance_exit_grace_seconds: number;
  attendance_recheck_seconds: number;
  face_roi_recheck_seconds: number;
  face_min_pixel_size: number;
  live_stream_max_dim: number;
  live_stream_jpeg_quality: number;
  live_stream_sharpening: boolean;
  enable_torso_reid: boolean;
  enable_chair_anchor_reattach: boolean;
  standing_ankle_span_ratio: number;
  early_arrival_threshold_minutes: number;
  enable_body_reid: boolean;
  body_reid_threshold: number;
  body_reid_margin: number;
  face_match_margin: number;
  face_temporal_window: number;
  track_stitch_window_seconds: number;
  stitch_reid_threshold: number;
  ear_phone_clearance_ratio: number;
  live_stream_low_latency: boolean;
  rtsp_low_latency_drain: boolean;
  telegram_enabled: boolean;
  telegram_bot_token: string;
  telegram_chat_id: string;
  telegram_attendance_only: boolean;
  door_proximity_margin: number;
  inner_room_grace_seconds: number;
  enable_clutter_detection: boolean;
  clutter_alert_seconds: number;
  clutter_confidence: number;
  clutter_scan_interval_seconds: number;
  object_detect_model: "yolo11m" | "yolo11s" | "yolo11n";
  object_detect_imgsz: number;
  object_detect_interval_seconds: number;
  phone_confidence: number;
  enable_hand_phone_roi: boolean;
  show_object_boxes: boolean;
  phone_hold_grace_seconds: number;
  overlay_font_scale: number;
  updated_at: string;
}

export type ZoneType =
  | "table"
  | "desk"
  | "walkway"
  | "entry_exit"
  | "inner_door"
  | "floor_display";

export interface Camera {
  id: number;
  name: string;
  source: string;
  location: string;
  enabled: boolean;
  created_at: string;
  updated_at: string;
}

export interface Zone {
  id: number;
  camera_id: number;
  name: string;
  zone_type: ZoneType;
  points: [number, number][];
  state: ZoneState;
  state_changed_at: string;
  occupied_since: string | null;
  last_staff_visit_at: string | null;
  calling_since: string | null;
  dirty_since: string | null;
  clutter_since?: string | null;
  occupant_count: number;
  dishware_count: number;
  clutter_count?: number;
  active_track_ids: number[];
  updated_at: string;
}

export interface AlertEvent {
  id: number;
  zone_id: number | null;
  zone_name: string;
  camera_id: number;
  event_type: string;
  severity: string;
  message: string;
  status: "ACTIVE" | "RESOLVED";
  created_at: string;
  resolved_at: string | null;
  response_time_seconds: number | null;
  resolved_by: string | null;
  feedback_label?: string | null;
}

export interface KPIStats {
  total_hand_raises: number;
  avg_response_time_seconds: number | null;
  slowest_response_time_seconds: number | null;
  active_alerts_count: number;
  occupied_zones_count: number;
  total_zones_count: number;
  needs_cleaning_count: number;
}

export interface ObjectInventoryCounts {
  laptops: number;
  monitors: number;
  phones: number;
  phones_in_hand: number;
  phones_on_desk: number;
  bottles: number;
  bags: number;
}

export interface DeskMonitorStatus {
  zone_id: number;
  index: number;
  name: string;
  zone_type: string;
  occupied: boolean;
  occupied_seconds: number;
  on_phone_now: boolean;
  phone_seconds: number;
  occupant_names: string[];
  activity: string;
}

export interface PersonMonitorStatus {
  track_id: number;
  name: string;
  role: string | null;
  confidence: number;
  on_phone: boolean;
  phone_seconds: number;
  dwell_seconds: number;
  activity: string;
  zone_name: string | null;
}

export interface CameraMonitorSummary {
  camera_id: number;
  object_counts: ObjectInventoryCounts;
  desks: DeskMonitorStatus[];
  persons: PersonMonitorStatus[];
  timestamp?: string | null;
}

export interface HardwareTelemetry {
  device_label: string;
  backend: string;
  fps: number;
  inference_latency_ms: number;
  cpu_percent: number;
  memory_percent: number;
  gpu_memory_mb: number | null;
  gpu_utilization_percent: number | null;
  active_cameras: number;
  staff_tracks_active: number;
  imgsz: number;
  threads_capped_to: number;
  timestamp: string | null;
}

export type AutoDetectMode = "group_by_table" | "individual_chairs";

export interface AutoDetectedZone {
  temp_id: string;
  name: string;
  zone_type: "table" | "desk" | "walkway";
  points: [number, number][];
  source_class: string;
  chair_count: number;
  confidence: number;
}

export interface AutoDetectResponse {
  camera_id: number;
  mode: AutoDetectMode;
  zone_padding_ratio: number;
  confidence: number;
  raw_tables_count: number;
  raw_chairs_count: number;
  zones: AutoDetectedZone[];
}

export interface MagicSnapResponse {
  camera_id: number;
  mode: AutoDetectMode;
  zone: AutoDetectedZone;
}

export interface RetrainActionResponse {
  trained_samples: number;
  feedback_positives: number;
  feedback_negatives: number;
  validation_accuracy: number;
  onnx_path: string;
  vision_reloaded: boolean;
}

export type EmployeeRole = "employee" | "cleaning" | "manager";

export interface Employee {
  id: number;
  name: string;
  role: EmployeeRole;
  department: string;
  shift_start_time: string;
  shift_end_time: string;
  grace_minutes: number;
  notify_owner_on_arrival: boolean;
  active: boolean;
  enrolled_photo_count: number;
  photo_thumbnails: string[];
  created_at: string;
  updated_at: string;
}

export interface EmployeePhotoUploadOut {
  employee: Employee;
  added_count: number;
  scores: number[];
}

export interface AttendanceSession {
  id: number;
  in_at: string;
  out_at: string | null;
  duration_minutes: number;
  camera_id: number;
  camera_name?: string;
  is_active: boolean;
}

export interface AttendanceLog {
  id: number;
  employee_id: number;
  employee_name: string;
  employee_role: EmployeeRole;
  department: string;
  shift_start_time: string;
  shift_end_time: string;
  date_str: string;
  camera_id: number;
  first_seen_at: string;
  last_seen_at: string;
  exit_at: string | null;
  last_completed_out_at: string | null;
  is_currently_present: boolean;
  visit_count: number;
  status: "ON_TIME" | "LATE" | "EARLY" | string;
  late_minutes: number;
  overtime_minutes: number;
  total_present_minutes: number;
  total_span_minutes: number;
  total_break_minutes: number;
  match_confidence: number;
  owner_notified: boolean;
  current_activity?: string;
  sessions: AttendanceSession[];
}
