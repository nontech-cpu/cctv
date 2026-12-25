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
  object_detect_model:
    | "rfdetr-small"
    | "rfdetr-nano"
    | "rfdetr-medium"
    | "yolo11m"
    | "yolo11s"
    | "yolo11n";
  object_detect_imgsz: number;
  object_detect_interval_seconds: number;
  phone_confidence: number;
  enable_hand_phone_roi: boolean;
  show_object_boxes: boolean;
  phone_hold_grace_seconds: number;
  overlay_font_scale: number;
  enable_vlm_activity: boolean;
  vlm_backend: "clip_fast" | "gemini_api" | "openvino_local" | "openai_compatible" | "off";
  vlm_model_id: string;
  vlm_api_base_url: string;
  vlm_api_key: string;
  vlm_interval_seconds: number;
  vlm_ttl_seconds: number;
  vlm_min_confidence: number;
  phone_alert_enabled: boolean;
  phone_alert_minutes: number;
  phone_session_merge_seconds: number;
  telegram_phone_alerts: boolean;
  shift_summary_enabled: boolean;
  shift_summary_absent_minutes: number;
  main_door_away_alert_minutes?: number;
  unknown_face_telegram_enabled?: boolean;
  daily_report_enabled?: boolean;
  daily_report_time?: string;
  pose_model_name: "yolo11n-pose" | "yolo11s-pose";
  enable_waiter_call_alerts?: boolean;
  auto_hardware_tune?: boolean;
  detected_hardware_tier?: string;
  max_stream_width?: number;
  unknown_visitor_alert_enabled?: boolean;
  unknown_visitor_dwell_seconds?: number;
  unknown_visitor_cooldown_seconds?: number;
  unknown_visitor_after_hours_only?: boolean;
  office_hours_start?: string;
  office_hours_end?: string;
  focus_phone_penalty_weight?: number;
  focus_late_penalty_per_min?: number;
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

export interface PhoneSessionSummary {
  id: number;
  started_at: string;
  ended_at: string | null;
  duration_seconds: number;
  is_active: boolean;
  evidence?: string;
}

export interface ShiftSummaryItem {
  employee_id: number;
  employee_name: string;
  shift_start_time: string;
  shift_end_time: string;
  first_seen_at: string;
  last_seen_at: string;
  span_minutes: number;
  phone_minutes: number;
  phone_sessions_text: string;
  status: string;
  message: string;
}

export interface ShiftSummaryPreviewResponse {
  ok: boolean;
  sent_count: number;
  detail: string;
  items: ShiftSummaryItem[];
}

export interface PersonMonitorStatus {
  track_id: number;
  employee_id?: number | null;
  name: string;
  role: string | null;
  confidence: number;
  on_phone: boolean;
  phone_seconds: number;
  dwell_seconds: number;
  first_seen_at?: string | null;
  total_day_dwell_seconds?: number;
  phone_evidence?: string;
  activity_reason?: string;
  id_reason?: string;
  current_phone_started_at?: string | null;
  current_phone_session_seconds?: number;
  recent_phone_sessions?: PhoneSessionSummary[];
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

export interface CameraHealthTelemetry {
  camera_id: number;
  name: string;
  connected: boolean;
  reconnect_count: number;
  last_error: string;
  capture_res: string;
  measured_fps: number;
  last_frame_age_s: number;
}

export interface HardwareTelemetry {
  device_label: string;
  backend: string;
  hardware_tier?: string;
  total_ram_gb?: number;
  vram_gb?: number;
  cpu_cores?: number;
  recommended_fps?: number;
  recommended_imgsz?: number;
  recommended_capture_res?: string;
  recommended_stream_width?: number;
  recommended_vlm_backend?: string;
  camera_health?: CameraHealthTelemetry[];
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
  vlm_state?: string;
  vlm_detail?: string;
  pose_latency_ms?: number;
  object_latency_ms?: number;
  vlm_avg_seconds?: number;
  frame_age_seconds?: number;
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
  similarity_warnings?: string[];
}

export interface SpatialHeatmapResponse {
  camera_id: number;
  date_str: string;
  grid_w: number;
  grid_h: number;
  cells: number[];
  raw_cells: number[];
  max_value: number;
  sample_count: number;
}

export interface ZoneAuditOverlap {
  zone_a_id: number;
  zone_a_name: string;
  zone_b_id: number;
  zone_b_name: string;
  iou: number;
  message: string;
}

export interface ZoneAuditSuggestion {
  label: string;
  zone_type: ZoneType;
  score: number;
  points: [number, number][];
  message: string;
}

export interface ZoneAuditResponse {
  camera_id: number;
  date_str: string;
  sample_count: number;
  overlaps: ZoneAuditOverlap[];
  cold_zones: Array<{ zone_id: number; name: string; zone_type: string; message: string }>;
  suggestions: ZoneAuditSuggestion[];
}

export interface AnalyticsOverviewResponse {
  start_date: string;
  end_date: string;
  days_count: number;
  summary: {
    total_employees_seen: number;
    total_present_minutes: number;
    total_phone_minutes: number;
    total_activity_minutes: number;
    total_alerts: number;
    avg_focus_score: number;
  };
  formula: {
    phone_penalty_weight: number;
    late_penalty_per_min: number;
    description: string;
  };
  activity_breakdown: Array<{ activity: string; seconds: number; minutes: number; percent: number }>;
  hourly_matrix: number[][];
  hourly_phone_minutes: number[];
  hourly_door_in: number[];
  hourly_door_out: number[];
  leaderboard: Array<{
    employee_id: number;
    name: string;
    department: string;
    days_present: number;
    late_days: number;
    total_late_minutes: number;
    total_present_minutes: number;
    total_phone_minutes: number;
    phone_ratio_percent: number;
    focus_score: number;
  }>;
}

export interface TimelineSegment {
  id: number;
  activity: string;
  evidence: string;
  camera_id: number;
  started_at: string;
  ended_at: string;
  start_label: string;
  end_label: string;
  start_min: number;
  end_min: number;
  duration_seconds: number;
  is_active: boolean;
}

export interface EmployeeTimelineResponse {
  date_str: string;
  lanes: Array<{
    person_key: string;
    employee_id: number | null;
    name: string;
    segments: TimelineSegment[];
    sessions: Array<{ in_label: string; out_label: string; start_min: number; end_min: number; status: string }>;
  }>;
}

export interface AIDiagnosticsResponse {
  enrollment_audit: Array<{
    employee_id: number;
    name: string;
    photo_count: number;
    consistency: number;
    nearest_other_name: string;
    nearest_other_sim: number;
    quality_score: number;
    issues: string[];
  }>;
  camera_health: Array<
    CameraHealthTelemetry & { brightness?: number; glare_pct?: number; sharpness?: number }
  >;
  pipeline_latency: { fps: number; pose_ms: number; obj_ms: number; vlm_s: number; vlm_state: string };
  feedback_total: number;
  top_confusions: Array<{ pair: string; count: number }>;
  recent_feedback: Array<{
    id: number;
    camera_id: number;
    person_name: string;
    predicted_activity: string;
    corrected_activity: string;
    note: string;
    created_at: string;
  }>;
}

export interface DetectedLiveFace {
  index: number;
  bbox_norm: [number, number, number, number];
  score: number;
  width_px: number;
  height_px: number;
  crop_b64: string;
}

export interface DetectedLiveFacesResponse {
  camera_id: number;
  camera_name: string;
  faces: DetectedLiveFace[];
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

export type GarmentAngleHint = "auto" | "front" | "back" | "side" | "detail";
export type TryOnSourceMode = "custom_upload" | "store_catalog";
export type UserPhotoType = "auto" | "face_portrait" | "full_or_half_body";

export interface TryOnConfig {
  storage_mode: string;
  modal_configured: boolean;
  modal_dispatch_url_set: boolean;
  gpu_dispatch_url?: string;
  gpu_online?: boolean;
  gpu_device?: string;
  gpu_health_error?: string;
  colab_notebook_url?: string;
  max_upload_mb: number;
  max_model_upload_mb?: number;
  supported_categories: string[];
  inference_steps: number;
  guidance_scale: number;
  angles: string[];
  accepted_upload_hint: string;
}

export interface TryOnGpuHealth {
  gpu_dispatch_url: string;
  gpu_configured: boolean;
  gpu_online: boolean;
  gpu_device: string;
  gpu_health_error: string;
}

export interface TryOnStore {
  id: number;
  name: string;
  slug: string;
  description: string;
  currency: string;
  is_active: boolean;
  created_at: string;
}

export interface TryOnCatalogFilters {
  store_id: number | null;
  genders: string[];
  sizes: string[];
  categories: string[];
  total_in_stock_variants: number;
}

export interface TryOnCatalogItem {
  variant_id: number;
  product_id: number;
  store_id: number;
  store_name: string;
  currency: string;
  sku: string;
  product_name: string;
  brand: string;
  description: string;
  garment_category: string;
  price_cents: number;
  gender: string;
  size: string;
  color_name: string;
  stock_quantity: number;
  front_image_url: string;
  back_image_url: string | null;
  detail_images: string[];
}

export interface GarmentReferenceImage {
  url: string;
  angle_hint: GarmentAngleHint;
  label: string;
}

export interface TryOnUploadedAsset {
  url: string;
  object_key: string;
  width: number;
  height: number;
  size_bytes: number;
  storage_mode: string;
}

export interface TryOnSession {
  id: number;
  job_id: string;
  store_id: number | null;
  variant_id: number | null;
  custom_garment_id: number | null;
  source_mode: TryOnSourceMode;
  selected_gender: string;
  selected_size: string;
  garment_category: string;
  user_photo_url: string;
  user_photo_type: UserPhotoType;
  cloth_reference_images: GarmentReferenceImage[];
  status: "queued" | "validating" | "processing_front" | "generating_angles" | "completed" | "failed" | string;
  progress_percent: number;
  status_message: string;
  error_message: string;
  front_result_url: string | null;
  right_result_url: string | null;
  back_result_url: string | null;
  left_result_url: string | null;
  modal_call_id: string;
  cart_added_at: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}
