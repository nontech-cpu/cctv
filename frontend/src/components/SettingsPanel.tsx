import { useEffect, useState } from "react";
import { Plus, RefreshCw, Save, Send, Trash2, Video } from "lucide-react";
import { api, API_BASE_URL } from "../api";
import type { Camera, HardwareTelemetry, SystemSettings } from "../types";

interface Props {
  cameras: Camera[];
  hardware?: HardwareTelemetry | null;
  onRefresh: () => Promise<void>;
}

export function SettingsPanel({ cameras, hardware, onRefresh }: Props) {
  const [form, setForm] = useState<SystemSettings | null>(null);
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [newCamName, setNewCamName] = useState("");
  const [newCamSource, setNewCamSource] = useState("");
  const [newCamLocation, setNewCamLocation] = useState("Office Floor");
  const [addingCam, setAddingCam] = useState(false);
  const [applyingPreset, setApplyingPreset] = useState(false);
  const [testingTelegram, setTestingTelegram] = useState(false);
  const [detectingTelegram, setDetectingTelegram] = useState(false);
  const [previewingShift, setPreviewingShift] = useState(false);
  const [telegramTestStatus, setTelegramTestStatus] = useState<string | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [applyingUpdate, setApplyingUpdate] = useState(false);
  const [updateInfo, setUpdateInfo] = useState<{
    supported: boolean;
    current_commit: string;
    remote_commit: string;
    behind_count: number;
    update_available: boolean;
    dirty: boolean;
    error: string;
  } | null>(null);
  const [updateBanner, setUpdateBanner] = useState<string | null>(null);

  useEffect(() => {
    void api.getSettings().then(setForm).catch(() => {});
    void api.getUpdateStatus(false).then(setUpdateInfo).catch(() => {});
  }, []);

  const handleCheckUpdate = async () => {
    setCheckingUpdate(true);
    setUpdateBanner(null);
    try {
      const info = await api.getUpdateStatus(true);
      setUpdateInfo(info);
      if (info.error) {
        setUpdateBanner(info.error);
      } else if (info.update_available) {
        setUpdateBanner(`Update ready (${info.current_commit || "?"} -> ${info.remote_commit || "latest"}, ${info.behind_count} commit(s)).`);
      } else {
        setUpdateBanner(`Already up to date (${info.current_commit || "latest"}).`);
      }
    } catch (err) {
      setUpdateBanner(err instanceof Error ? err.message : "Could not check for updates");
    } finally {
      setCheckingUpdate(false);
    }
  };

  const handleApplyUpdate = async () => {
    setApplyingUpdate(true);
    setUpdateBanner("Downloading latest VisionOps update & restarting server (15-30s)...");
    try {
      await api.triggerSystemUpdate();
      for (let i = 0; i < 45; i++) {
        await new Promise((r) => setTimeout(r, 2000));
        if (i >= 2) {
          try {
            const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
            if (res.ok) {
              window.location.reload();
              return;
            }
          } catch {
            // server is restarting
          }
        }
      }
      setUpdateBanner("Update triggered. Refresh this page once the Office Server window finishes restarting.");
    } catch (err) {
      setUpdateBanner(err instanceof Error ? err.message : "Update trigger failed");
    } finally {
      setApplyingUpdate(false);
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!form) return;
    setSaving(true);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      const updated = await api.updateSettings({
        target_fps: form.target_fps,
        inference_imgsz: form.inference_imgsz,
        occupancy_dwell_seconds: form.occupancy_dwell_seconds,
        hand_raise_hold_seconds: form.hand_raise_hold_seconds,
        unattended_alert_seconds: form.unattended_alert_seconds,
        dirty_table_alert_seconds: form.dirty_table_alert_seconds,
        staff_zone_visit_threshold: form.staff_zone_visit_threshold,
        staff_window_seconds: form.staff_window_seconds,
        sitting_hip_knee_ratio: form.sitting_hip_knee_ratio,
        pose_confidence: form.pose_confidence,
        object_confidence: form.object_confidence,
        staff_proximity_radius: form.staff_proximity_radius,
        zone_padding_ratio: form.zone_padding_ratio,
        furniture_detect_confidence: form.furniture_detect_confidence,
        live_stream_max_seconds: form.live_stream_max_seconds,
        live_stream_stall_seconds: form.live_stream_stall_seconds,
        hand_raise_head_clearance_ratio: form.hand_raise_head_clearance_ratio,
        action_confidence_threshold: form.action_confidence_threshold,
        max_wrist_jitter: form.max_wrist_jitter,
        sequence_window_frames: form.sequence_window_frames,
        vacate_grace_seconds: form.vacate_grace_seconds,
        dishware_interval_seconds: form.dishware_interval_seconds,
        staff_min_travel_norm: form.staff_min_travel_norm,
        dwell_reset_grace_seconds: form.dwell_reset_grace_seconds,
        stationary_staff_recovery_seconds: form.stationary_staff_recovery_seconds,
        empty_baseline_seconds: form.empty_baseline_seconds,
        baseline_prop_match_radius: form.baseline_prop_match_radius,
        min_person_zone_overlap: form.min_person_zone_overlap,
        enable_hires_call_fallback: form.enable_hires_call_fallback,
        attendance_enabled: form.attendance_enabled,
        face_match_threshold: form.face_match_threshold,
        attendance_exit_grace_seconds: form.attendance_exit_grace_seconds,
        attendance_recheck_seconds: form.attendance_recheck_seconds,
        face_roi_recheck_seconds: form.face_roi_recheck_seconds,
        face_min_pixel_size: form.face_min_pixel_size,
        live_stream_max_dim: form.live_stream_max_dim,
        live_stream_jpeg_quality: form.live_stream_jpeg_quality,
        live_stream_sharpening: form.live_stream_sharpening,
        enable_torso_reid: form.enable_torso_reid,
        enable_chair_anchor_reattach: form.enable_chair_anchor_reattach,
        standing_ankle_span_ratio: form.standing_ankle_span_ratio,
        early_arrival_threshold_minutes: form.early_arrival_threshold_minutes,
        enable_body_reid: form.enable_body_reid,
        body_reid_threshold: form.body_reid_threshold,
        body_reid_margin: form.body_reid_margin,
        face_match_margin: form.face_match_margin,
        face_temporal_window: form.face_temporal_window,
        track_stitch_window_seconds: form.track_stitch_window_seconds,
        stitch_reid_threshold: form.stitch_reid_threshold,
        ear_phone_clearance_ratio: form.ear_phone_clearance_ratio,
        live_stream_low_latency: form.live_stream_low_latency,
        rtsp_low_latency_drain: form.rtsp_low_latency_drain,
        telegram_enabled: form.telegram_enabled,
        telegram_bot_token: form.telegram_bot_token,
        telegram_chat_id: form.telegram_chat_id,
        telegram_attendance_only: form.telegram_attendance_only,
        door_proximity_margin: form.door_proximity_margin,
        inner_room_grace_seconds: form.inner_room_grace_seconds,
        enable_clutter_detection: form.enable_clutter_detection,
        clutter_alert_seconds: form.clutter_alert_seconds,
        clutter_confidence: form.clutter_confidence,
        clutter_scan_interval_seconds: form.clutter_scan_interval_seconds,
        object_detect_model: form.object_detect_model,
        object_detect_imgsz: form.object_detect_imgsz,
        object_detect_interval_seconds: form.object_detect_interval_seconds,
        phone_confidence: form.phone_confidence,
        enable_hand_phone_roi: form.enable_hand_phone_roi,
        show_object_boxes: form.show_object_boxes,
        phone_hold_grace_seconds: form.phone_hold_grace_seconds,
        overlay_font_scale: form.overlay_font_scale,
        enable_vlm_activity: form.enable_vlm_activity,
        vlm_backend: form.vlm_backend,
        vlm_model_id: form.vlm_model_id,
        vlm_api_base_url: form.vlm_api_base_url,
        vlm_api_key: form.vlm_api_key,
        vlm_interval_seconds: form.vlm_interval_seconds,
        vlm_ttl_seconds: form.vlm_ttl_seconds,
        vlm_min_confidence: form.vlm_min_confidence,
        phone_alert_enabled: form.phone_alert_enabled,
        phone_alert_minutes: form.phone_alert_minutes,
        phone_session_merge_seconds: form.phone_session_merge_seconds,
        telegram_phone_alerts: form.telegram_phone_alerts,
        shift_summary_enabled: form.shift_summary_enabled,
        shift_summary_absent_minutes: form.shift_summary_absent_minutes,
        main_door_away_alert_minutes: form.main_door_away_alert_minutes,
        unknown_face_telegram_enabled: form.unknown_face_telegram_enabled,
        daily_report_enabled: form.daily_report_enabled,
        daily_report_time: form.daily_report_time,
        pose_model_name: form.pose_model_name,
        auto_hardware_tune: form.auto_hardware_tune,
        max_stream_width: form.max_stream_width,
        unknown_visitor_alert_enabled: form.unknown_visitor_alert_enabled,
        unknown_visitor_dwell_seconds: form.unknown_visitor_dwell_seconds,
        unknown_visitor_cooldown_seconds: form.unknown_visitor_cooldown_seconds,
        unknown_visitor_after_hours_only: form.unknown_visitor_after_hours_only,
        office_hours_start: form.office_hours_start,
        office_hours_end: form.office_hours_end,
        focus_phone_penalty_weight: form.focus_phone_penalty_weight,
        focus_late_penalty_per_min: form.focus_late_penalty_per_min,
      });
      setForm(updated);
      setStatusMsg(
        "Settings saved to database and synced live to the Vision Engine."
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to save settings."
      );
    } finally {
      setSaving(false);
    }
  };

  const handleAddCamera = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newCamName.trim() || !newCamSource.trim()) return;
    setAddingCam(true);
    setErrorMsg(null);
    try {
      await api.createCamera({
        name: newCamName.trim(),
        source: newCamSource.trim(),
        location: newCamLocation.trim() || "Main Floor",
        enabled: true,
      });
      setNewCamName("");
      setNewCamSource("");
      await onRefresh();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to add camera."
      );
    } finally {
      setAddingCam(false);
    }
  };

  const handleToggleCamera = async (cam: Camera) => {
    await api.updateCamera(cam.id, { enabled: !cam.enabled });
    await onRefresh();
  };

  const handleDeleteCamera = async (camId: number) => {
    await api.deleteCamera(camId);
    await onRefresh();
  };

  const numField = (
    label: string,
    key: keyof SystemSettings,
    step = "1",
    hint?: string
  ) => {
    if (!form) return null;
    return (
      <div>
        <label className="mb-1 block text-xs font-medium text-slate-300">
          {label}
        </label>
        <input
          type="number"
          step={step}
          value={Number(form[key])}
          onChange={(e) =>
            setForm((prev) =>
              prev ? { ...prev, [key]: Number(e.target.value) } : prev
            )
          }
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
        />
        {hint && <p className="mt-1 text-[11px] text-slate-500">{hint}</p>}
      </div>
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold text-white">
          Dynamic Rules &amp; Hardware Settings
        </h2>
        <p className="text-xs text-slate-400">
          All parameters are persisted in the database and dynamically pushed to
          the Vision Engine with zero restarts.
        </p>
      </div>

      {statusMsg && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-4 py-2.5 text-sm text-emerald-200">
          {statusMsg}
        </div>
      )}
      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Rule & Hardware Parameters */}
        <form
          onSubmit={(e) => void handleSaveSettings(e)}
          className="space-y-5 rounded-xl border border-slate-800 bg-slate-900 p-5"
        >
          <h3 className="text-sm font-semibold text-white">
            Inference &amp; Rule Thresholds
          </h3>

          {!form ? (
            <div className="text-sm text-slate-400">Loading settings...</div>
          ) : (
            <>
              <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/20 p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-indigo-200">
                      PC Hardware Auto-Tuner ({(hardware?.hardware_tier || form.detected_hardware_tier || "auto").toUpperCase()})
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {hardware?.total_ram_gb ? `${hardware.total_ram_gb} GB RAM` : "Auto RAM"}{" "}
                      {hardware?.cpu_cores ? `• ${hardware.cpu_cores} Threads` : ""}{" "}
                      {hardware?.recommended_capture_res ? `• Cam Cap ${hardware.recommended_capture_res}` : ""}{" "}
                      {hardware?.recommended_fps ? `• ${hardware.recommended_fps} FPS` : ""}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={applyingPreset}
                    onClick={() => {
                      setApplyingPreset(true);
                      setErrorMsg(null);
                      setStatusMsg(null);
                      void api
                        .applyHardwarePreset(true)
                        .then((res) => {
                          setForm(res);
                          setStatusMsg(
                            `Applied PC-matched profile (${(res.detected_hardware_tier || "auto").toUpperCase()}): ${res.target_fps} FPS, ${res.inference_imgsz}px, stream ${res.max_stream_width}px.`
                          );
                        })
                        .catch((err) =>
                          setErrorMsg(err instanceof Error ? err.message : "Failed to apply hardware preset.")
                        )
                        .finally(() => setApplyingPreset(false));
                    }}
                    className="rounded-lg border border-indigo-500/40 bg-indigo-600/25 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-600/40 disabled:opacity-50"
                  >
                    {applyingPreset ? "Optimizing..." : "Auto-Optimize for This PC"}
                  </button>
                </div>
                <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={form.auto_hardware_tune ?? true}
                    onChange={(e) =>
                      setForm({ ...form, auto_hardware_tune: e.target.checked })
                    }
                    className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600"
                  />
                  <span>
                    Auto-tune Camera Resolution, FPS &amp; VLM dynamically to PC specs on startup
                  </span>
                </label>
              </div>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                {numField(
                  "Target Processing FPS",
                  "target_fps",
                  "0.5",
                  "Default 4 FPS for low CPU/GPU load"
                )}
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-300">
                    Inference Resolution (imgsz)
                  </label>
                  <select
                    value={form.inference_imgsz}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        inference_imgsz: Number(e.target.value),
                      })
                    }
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                  >
                    <option value={480}>480 px (Fastest CPU/Laptop)</option>
                    <option value={640}>640 px (Balanced / High Accuracy)</option>
                  </select>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Snapshots remain full resolution in RAM
                  </p>
                </div>

                {numField(
                  "Occupancy Dwell (seconds)",
                  "occupancy_dwell_seconds",
                  "0.5",
                  "Min seated dwell time before OCCUPIED"
                )}
                {numField(
                  "Hand-Raise Hold (seconds)",
                  "hand_raise_hold_seconds",
                  "0.1",
                  "Sustained wrist > shoulder duration"
                )}
                {numField(
                  "Unattended Alert (seconds)",
                  "unattended_alert_seconds",
                  "5",
                  "Alert if no STAFF approaches seated table"
                )}
                {numField(
                  "Dirty Table Alert (seconds)",
                  "dirty_table_alert_seconds",
                  "5",
                  "Escalate if dishware stays after vacate"
                )}
              </div>

              <div className="border-t border-slate-800 pt-4">
                <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Anti-False-Positive Tuning
                </h4>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  {numField(
                    "Staff Zone Visit Threshold",
                    "staff_zone_visit_threshold",
                    "1",
                    "Distinct zones visited to tag ID as STAFF"
                  )}
                  {numField(
                    "Staff Window (seconds)",
                    "staff_window_seconds",
                    "30",
                    "Rolling movement history window (default 600s)"
                  )}
                  {numField(
                    "Sitting Hip-Knee Ratio",
                    "sitting_hip_knee_ratio",
                    "0.05",
                    "Max (knee_y - hip_y) / torso_h for sitting"
                  )}
                  {numField(
                    "Staff Proximity Radius (0-1)",
                    "staff_proximity_radius",
                    "0.02",
                    "Normalized distance to reset unattended timer"
                  )}
                  {numField(
                    "Pose Confidence",
                    "pose_confidence",
                    "0.05",
                    "Keypoint & skeleton threshold (default 0.25)"
                  )}
                  {numField(
                    "Dishware Confidence",
                    "object_confidence",
                    "0.05"
                  )}
                  {numField(
                    "Zone Padding Ratio",
                    "zone_padding_ratio",
                    "0.05",
                    "Expands table bounds (default 0.10) to catch hips tightly"
                  )}
                  {numField(
                    "Auto-Detect Confidence",
                    "furniture_detect_confidence",
                    "0.02",
                    "Low threshold (default 0.20) catches empty & tucked chairs"
                  )}
                  {numField(
                    "Live Stream Max Timeout (s)",
                    "live_stream_max_seconds",
                    "30",
                    "0 = Continuous until manually closed (or set max seconds per viewer)"
                  )}
                  {numField(
                    "Live Stream Stall Watchdog (s)",
                    "live_stream_stall_seconds",
                    "1",
                    "Auto-reconnects Watch Live feed if frames stall longer than N sec (default 8s)"
                  )}
                  {numField(
                    "Head Clearance Ratio",
                    "hand_raise_head_clearance_ratio",
                    "0.05",
                    "Min wrist distance from head/hair crown (default 0.28)"
                  )}
                  {numField(
                    "Ear-Phone Posture Guard Ratio",
                    "ear_phone_clearance_ratio",
                    "0.04",
                    "Blocks false Waiter Calls when hand is held beside ear/cheek talking on phone (default 0.72)"
                  )}
                  {numField(
                    "Action Confidence Threshold",
                    "action_confidence_threshold",
                    "0.02",
                    "ONNX temporal classifier threshold (default 0.62)"
                  )}
                  {numField(
                    "Max Wrist Jitter",
                    "max_wrist_jitter",
                    "0.005",
                    "Rejects hair fixing / scratching jitter (default 0.035)"
                  )}
                  {numField(
                    "Sequence Window (frames)",
                    "sequence_window_frames",
                    "1",
                    "Temporal sliding pose buffer length (default 10)"
                  )}
                  {numField(
                    "Vacate Grace Timer (seconds)",
                    "vacate_grace_seconds",
                    "0.5",
                    "Continuous 0-occupant hold before OCCUPIED -> EMPTY (default 12.0s)"
                  )}
                  {numField(
                    "Dishware Scan Interval (seconds)",
                    "dishware_interval_seconds",
                    "0.5",
                    "Decouples yolo11n dishware pass for ~2-3x faster FPS (default 4.0s)"
                  )}
                  {numField(
                    "Staff Walk Distance (0-1+)",
                    "staff_min_travel_norm",
                    "0.05",
                    "Neck/shoulder travel span over 20s to tag Waiter/Staff (default 0.35)"
                  )}
                  {numField(
                    "Dwell Reset Grace (seconds)",
                    "dwell_reset_grace_seconds",
                    "0.5",
                    "Leaning/flicker tolerance inside a seat without wiping dwell timer (default 2.5s)"
                  )}
                  {numField(
                    "Staff Stationary Recovery (s)",
                    "stationary_staff_recovery_seconds",
                    "1.0",
                    "Auto-clears single-zone STAFF glitch if sitting still for N sec (default 10.0s)"
                  )}
                  {numField(
                    "Empty Baseline Capture (s)",
                    "empty_baseline_seconds",
                    "1.0",
                    "Continuous EMPTY duration before locking static table props (default 15.0s)"
                  )}
                  {numField(
                    "Baseline Prop Match Radius (0-1)",
                    "baseline_prop_match_radius",
                    "0.01",
                    "Normalized radius to subtract pre-existing tissue/condiment props (default 0.06)"
                  )}
                  {numField(
                    "Min Person Zone Overlap (0-1)",
                    "min_person_zone_overlap",
                    "0.05",
                    "Min fraction of person bbox inside chair polygon to prevent adjacent-seat hijack (default 0.25)"
                  )}
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="enable-hires-call-fallback"
                      type="checkbox"
                      checked={Boolean(form.enable_hires_call_fallback)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev
                            ? { ...prev, enable_hires_call_fallback: e.target.checked }
                            : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="enable-hires-call-fallback" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Hi-Res Occupied Seat Hand-Raise Fallback (yolo11s-pose crop)
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Round-robin 320px crop verification on occupied seats when fast nano pose drops bent/OSD wrists
                      </span>
                    </label>
                  </div>
                </div>
              </div>

              <div className="border-t border-slate-800 pt-4">
                <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Office Face Attendance &amp; HD Live Feed
                </h4>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  {numField(
                    "Face Match Cosine Threshold",
                    "face_match_threshold",
                    "0.02",
                    "ArcFace 512-D similarity cutoff (default 0.34; lower = more lenient, higher = stricter)"
                  )}
                  {numField(
                    "Attendance Exit Grace (seconds)",
                    "attendance_exit_grace_seconds",
                    "5",
                    "Mark OUT at last seen timestamp after employee leaves camera view for N sec (default 45s for 2-min phone break logging)"
                  )}
                  {numField(
                    "Face Re-Check Interval (seconds)",
                    "attendance_recheck_seconds",
                    "0.5",
                    "Seconds between re-verifying already-locked tracks (default 3s)"
                  )}
                  {numField(
                    "Doorway / Unlocked ROI Cooldown (s)",
                    "face_roi_recheck_seconds",
                    "0.05",
                    "Fast head-ROI recheck interval for new/doorway tracks (default 0.25s for <1s lock)"
                  )}
                  {numField(
                    "Min Face Size (px)",
                    "face_min_pixel_size",
                    "1",
                    "Minimum face width for upscaled SCRFD + ArcFace extraction (default 14px for doorway range)"
                  )}
                  {numField(
                    "Standing Ankle Span Ratio",
                    "standing_ankle_span_ratio",
                    "0.05",
                    "Top-down ankle spread cutoff to classify tall walkers as Standing (default 0.75)"
                  )}
                  {numField(
                    "Live Stream Max Width (px)",
                    "live_stream_max_dim",
                    "80",
                    "Full HD resolution for Watch Live modal (default 1920px, max 2560px)"
                  )}
                  {numField(
                    "Live Stream JPEG Quality",
                    "live_stream_jpeg_quality",
                    "1",
                    "MJPEG encoding sharpness 50-98 (default 88 for crisp live clarity)"
                  )}
                  {numField(
                    "Early Arrival Cutoff (min)",
                    "early_arrival_threshold_minutes",
                    "1",
                    "Minutes before shift start to classify arrival as EARLY instead of ON_TIME (default 15m)"
                  )}
                  {numField(
                    "Face Coworker Margin",
                    "face_match_margin",
                    "0.01",
                    "Minimum ArcFace separation over next-best coworker for multi-frame temporal lock (default 0.06)"
                  )}
                  {numField(
                    "Temporal Face Window (frames)",
                    "face_temporal_window",
                    "1",
                    "Frames pooled into averaged biometric vector to lock far or downward-looking faces (default 4)"
                  )}
                  {numField(
                    "Track Stitch Memory (seconds)",
                    "track_stitch_window_seconds",
                    "1",
                    "Bridges dropped track IDs cleanly on Frame 1 when turning or behind monitors (default 20s)"
                  )}
                  {numField(
                    "Track Stitch Re-ID Threshold",
                    "stitch_reid_threshold",
                    "0.02",
                    "OSNet body+upper appearance similarity required to stitch a broken track (default 0.58)"
                  )}
                  {numField(
                    "360° Body Re-ID Threshold",
                    "body_reid_threshold",
                    "0.02",
                    "OSNet front/side/back body match threshold after same-day face verification (default 0.62)"
                  )}
                  {numField(
                    "360° Body Re-ID Margin",
                    "body_reid_margin",
                    "0.02",
                    "Required score gap above coworkers & un-enrolled staff before back-view lock (default 0.08)"
                  )}
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="body-reid-enabled-toggle"
                      type="checkbox"
                      checked={Boolean(form.enable_body_reid)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, enable_body_reid: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="body-reid-enabled-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable 360° Deep Body Re-ID (Back-Turned Continuity After Face Verification)
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Uses OpenVINO OSNet to keep verified employees recognized even when facing away or returning after brief occlusion
                      </span>
                    </label>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="live-stream-sharpening-toggle"
                      type="checkbox"
                      checked={Boolean(form.live_stream_sharpening)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, live_stream_sharpening: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="live-stream-sharpening-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Watch Live Crispness Filter (Edge-Preserving Unsharp Mask)
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Sharpens preview clarity in Watch Live without modifying raw AI frames
                      </span>
                    </label>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="live-stream-low-latency-toggle"
                      type="checkbox"
                      checked={Boolean(form.live_stream_low_latency)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, live_stream_low_latency: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="live-stream-low-latency-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Binary Ultra-Low-Latency Watch Live Relay
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Streams raw binary JPEG frames (zero Base64/JSON overhead) to cut Watch Live Floor Plan lag
                      </span>
                    </label>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="rtsp-low-latency-drain-toggle"
                      type="checkbox"
                      checked={Boolean(form.rtsp_low_latency_drain)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, rtsp_low_latency_drain: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="rtsp-low-latency-drain-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable RTSP Zero-Backlog Buffer Drain
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Continuously drains queued FFmpeg packets so live video stays locked to real-time motion
                      </span>
                    </label>
                  </div>
                  {numField(
                    "Door Boundary Margin (0.02-0.25)",
                    "door_proximity_margin",
                    "0.01",
                    "Proximity radius to detect leaving through calibrated Main Exit vs Inner Door (default 0.08)"
                  )}
                  {numField(
                    "Inner-Room Absence Grace (s)",
                    "inner_room_grace_seconds",
                    "60",
                    "Keeps employee marked IN when stepping into inner door or blindspot (0 = hold IN indefinitely until Main Exit Door)"
                  )}
                  {numField(
                    "Clothes Clutter Alert Delay (s)",
                    "clutter_alert_seconds",
                    "30",
                    "Continuous time unattended folded/scattered clothes must stay before alerting (default 600s = 10m)"
                  )}
                  {numField(
                    "Clutter Detection Confidence",
                    "clutter_confidence",
                    "0.02",
                    "Open-vocabulary YOLOE threshold for folded/scattered clothes (default 0.28)"
                  )}
                  {numField(
                    "Clutter Scan Interval (s)",
                    "clutter_scan_interval_seconds",
                    "1",
                    "How often YOLOE checks floors/desks for clothes clutter (default 12s)"
                  )}
                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-slate-200">
                      Pose Estimation Model
                    </label>
                    <select
                      value={form.pose_model_name || "yolo11n-pose"}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev
                            ? {
                                ...prev,
                                pose_model_name: e.target.value as SystemSettings["pose_model_name"],
                              }
                            : prev
                        )
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                    >
                      <option value="yolo11n-pose">YOLO11n-Pose (Fastest CPU)</option>
                      <option value="yolo11s-pose">YOLO11s-Pose (Sharper Wrists / Side Views)</option>
                    </select>
                    <p className="text-[11px] text-slate-500">
                      Already cached locally in OpenVINO IR; sharper hand/elbow tracking on angled CCTV
                    </p>
                  </div>
                  <div className="space-y-1">
                    <label className="block text-xs font-medium text-slate-200">
                      Object Detection Model
                    </label>
                    <select
                      value={form.object_detect_model || "rfdetr-small"}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev
                            ? {
                                ...prev,
                                object_detect_model: e.target.value as SystemSettings["object_detect_model"],
                              }
                            : prev
                        )
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                    >
                      <option value="rfdetr-small">RF-DETR Small (DINOv2 · 53.0 mAP · Recommended)</option>
                      <option value="rfdetr-nano">RF-DETR Nano (DINOv2 · 48.4 mAP · Fast CPU)</option>
                      <option value="rfdetr-medium">RF-DETR Medium (DINOv2 · 54.8 mAP · Max Accuracy)</option>
                      <option value="yolo11m">YOLO11m (Legacy CNN Detector)</option>
                      <option value="yolo11s">YOLO11s (Legacy Balanced CNN)</option>
                      <option value="yolo11n">YOLO11n (Legacy Ultra-Light CNN)</option>
                    </select>
                    <p className="text-[11px] text-slate-500">
                      RF-DETR uses NMS-free DINOv2 global attention &amp; auto-exports to Intel OpenVINO IR on CPU
                    </p>
                  </div>
                  {numField(
                    "Object Detection Resolution (imgsz)",
                    "object_detect_imgsz",
                    "32",
                    "Dedicated resolution for laptops, monitors & small phones (default 640; 800 for wide rooms)"
                  )}
                  {numField(
                    "Object Scan Interval (s)",
                    "object_detect_interval_seconds",
                    "0.1",
                    "Background async refresh interval for objects without slowing Pose FPS (default 1.25s)"
                  )}
                  {numField(
                    "Phone Detection Confidence",
                    "phone_confidence",
                    "0.02",
                    "Minimum confidence for phones in hand (default 0.22; unattached desk phones require >= 0.34)"
                  )}
                  {numField(
                    "Phone Hold Grace (s)",
                    "phone_hold_grace_seconds",
                    "0.2",
                    "Smooths brief finger occlusion so On Phone timer stays rock-solid (default 1.5s)"
                  )}
                  {numField(
                    "Overlay Label Size Scale (0.7–1.8)",
                    "overlay_font_scale",
                    "0.1",
                    "Scales bold TrueType employee names & object labels on Watch Live (default 1.0; use 1.2–1.5 for wall TVs)"
                  )}
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="hand-phone-roi-toggle"
                      type="checkbox"
                      checked={Boolean(form.enable_hand_phone_roi)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, enable_hand_phone_roi: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="hand-phone-roi-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Hand/Lap Native-Res ROI Phone Booster
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Crops native CCTV pixels around hands &amp; laps to catch small phones on wide-angle cameras
                      </span>
                    </label>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="show-object-boxes-toggle"
                      type="checkbox"
                      checked={Boolean(form.show_object_boxes)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, show_object_boxes: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="show-object-boxes-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Draw Live Color-Coded Object Boxes on Watch Live Overlay
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Displays laptop, monitor, phone (in hand / on desk), bottle &amp; bag boxes with confidence scores
                      </span>
                    </label>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="clutter-detection-toggle"
                      type="checkbox"
                      checked={Boolean(form.enable_clutter_detection)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, enable_clutter_detection: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="clutter-detection-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Unattended Clothes &amp; Clutter Detection (Floor / Desk 10-Min Alert)
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Uses YOLOE open-vocabulary garment recognition with person-wearer exclusion
                      </span>
                    </label>
                  </div>

                  {/* Layer 3 — Semantic VLM Activity & Desk Clutter Engine */}
                  <div className="space-y-3 rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-3.5 sm:col-span-2">
                    <div className="flex items-start gap-2.5">
                      <input
                        id="vlm-activity-toggle"
                        type="checkbox"
                        checked={Boolean(form.enable_vlm_activity)}
                        onChange={(e) =>
                          setForm((prev) =>
                            prev ? { ...prev, enable_vlm_activity: e.target.checked } : prev
                          )
                        }
                        className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                      />
                      <label htmlFor="vlm-activity-toggle" className="cursor-pointer">
                        <span className="block text-xs font-semibold text-indigo-200">
                          Semantic VLM Activity Engine (Async Zero-Lag Behavior Intelligence)
                        </span>
                        <span className="block text-[11px] text-slate-400">
                          Open-vocabulary real-world action understanding (zero hardcoded activity list).
                        </span>
                        {hardware?.vlm_state && (
                          <span
                            className={`mt-1 inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                              hardware.vlm_state === "ready"
                                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                                : hardware.vlm_state === "loading"
                                ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                                : hardware.vlm_state === "error" || hardware.vlm_state === "missing"
                                ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                                : "border-slate-600/40 bg-slate-800/60 text-slate-300"
                            }`}
                          >
                            {hardware.vlm_detail || `VLM: ${hardware.vlm_state}`}
                          </span>
                        )}
                      </label>
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="space-y-1">
                        <label className="block text-xs font-medium text-slate-200">
                          VLM Backend
                        </label>
                        <select
                          value={form.vlm_backend || "clip_fast"}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev
                                ? {
                                    ...prev,
                                    vlm_backend: e.target.value as SystemSettings["vlm_backend"],
                                    vlm_model_id:
                                      e.target.value === "clip_fast"
                                        ? "CLIP-ViT-B/32-OV"
                                        : e.target.value === "gemini_api"
                                        ? "gemini-3.1-flash-lite"
                                        : e.target.value === "openvino_local" &&
                                          (!prev.vlm_model_id ||
                                            prev.vlm_model_id === "CLIP-ViT-B/32-OV" ||
                                            prev.vlm_model_id === "gemini-2.5-flash" ||
                                            prev.vlm_model_id === "gemini-3.1-flash-lite")
                                        ? "llmware/Qwen2.5-VL-3B-Instruct-ov-int4"
                                        : prev.vlm_model_id,
                                  }
                                : prev
                            )
                          }
                          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                        >
                          <option value="gemini_api">Gemini Vision API (Zero Hardcoding — Open-Vocab, 0% CPU Load, Recommended)</option>
                          <option value="clip_fast">Fast CLIP ViT-B/32 (Offline Local OpenVINO / CUDA — 122 ms CPU)</option>
                          <option value="openvino_local">Heavy Local VLM (Qwen2.5-VL-3B INT4 — 2.8 GB Offline)</option>
                          <option value="openai_compatible">OpenAI-Compatible Endpoint (Ollama / Cloud API)</option>
                          <option value="off">Off (Use RF-DETR + Pose Only)</option>
                        </select>
                      </div>

                      <div className="space-y-1">
                        <label className="block text-xs font-medium text-slate-200">
                          VLM Model ID
                        </label>
                        <input
                          type="text"
                          value={form.vlm_model_id || ""}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, vlm_model_id: e.target.value } : prev
                            )
                          }
                          placeholder={
                            form.vlm_backend === "gemini_api"
                              ? "gemini-3.1-flash-lite"
                              : "CLIP-ViT-B/32-OV"
                          }
                          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                        />
                      </div>

                      {form.vlm_backend === "gemini_api" && (
                        <div className="space-y-1 sm:col-span-2">
                          <label className="block text-xs font-medium text-slate-200">
                            Gemini API Key (AI Studio)
                          </label>
                          <input
                            type="password"
                            value={form.vlm_api_key || ""}
                            onChange={(e) =>
                              setForm((prev) =>
                                prev ? { ...prev, vlm_api_key: e.target.value } : prev
                              )
                            }
                            placeholder="AIza..."
                            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                          />
                          <p className="text-[11px] text-slate-400">
                            Uses dual-panel zoomed hand + context crops for true open-vocabulary front/side/back recognition with zero hardcoded labels.
                          </p>
                        </div>
                      )}

                      {form.vlm_backend === "openai_compatible" && (
                        <>
                          <div className="space-y-1">
                            <label className="block text-xs font-medium text-slate-200">
                              VLM API Base URL
                            </label>
                            <input
                              type="text"
                              value={form.vlm_api_base_url || ""}
                              onChange={(e) =>
                                setForm((prev) =>
                                  prev ? { ...prev, vlm_api_base_url: e.target.value } : prev
                                )
                              }
                              placeholder="http://localhost:11434/v1"
                              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                            />
                          </div>
                          <div className="space-y-1">
                            <label className="block text-xs font-medium text-slate-200">
                              VLM API Key (Optional for Ollama)
                            </label>
                            <input
                              type="password"
                              value={form.vlm_api_key || ""}
                              onChange={(e) =>
                                setForm((prev) =>
                                  prev ? { ...prev, vlm_api_key: e.target.value } : prev
                                )
                              }
                              placeholder="sk-..."
                              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                            />
                          </div>
                        </>
                      )}

                      {numField(
                        "VLM Scan Interval per Person (s)",
                        "vlm_interval_seconds",
                        "0.5",
                        "Background round-robin refresh per tracked person (default 1.5s)"
                      )}
                      {numField(
                        "VLM Verdict Hold TTL (s)",
                        "vlm_ttl_seconds",
                        "1",
                        "How long a VLM activity verdict holds before falling back to pose (default 12s)"
                      )}
                      {numField(
                        "VLM Minimum Confidence",
                        "vlm_min_confidence",
                        "0.05",
                        "Minimum confidence required for VLM override (default 0.55)"
                      )}
                    </div>
                  </div>
                  <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:col-span-2">
                    <input
                      id="attendance-enabled-toggle"
                      type="checkbox"
                      checked={Boolean(form.attendance_enabled)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, attendance_enabled: e.target.checked } : prev
                        )
                      }
                      className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
                    />
                    <label htmlFor="attendance-enabled-toggle" className="cursor-pointer">
                      <span className="block text-xs font-medium text-slate-200">
                        Enable Real-Time Face Attendance &amp; Owner Arrival Alerts
                      </span>
                      <span className="block text-[11px] text-slate-500">
                        Matches enrolled team &amp; cleaning photos against live CCTV via InsightFace SCRFD + ArcFace 512-D ONNX
                      </span>
                    </label>
                  </div>

                  {/* Telegram Phone Alert Configuration (Attendance-Only Option) */}
                  <div className="space-y-3 rounded-lg border border-sky-500/25 bg-slate-950/80 p-3.5 sm:col-span-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="block text-xs font-semibold text-sky-300">
                          Telegram Mobile Notifications (FREE)
                        </span>
                        <span className="block text-[11px] text-slate-400">
                          Receive instant arrival alerts directly on your phone via Telegram Bot
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={detectingTelegram || !form.telegram_bot_token}
                          onClick={() => {
                            setDetectingTelegram(true);
                            setTelegramTestStatus(null);
                            void api
                              .detectTelegramChat({ bot_token: form.telegram_bot_token })
                              .then((res) => {
                                if (res.chats.length > 0) {
                                  const first = res.chats[0];
                                  setForm((prev) =>
                                    prev ? { ...prev, telegram_chat_id: first.id } : prev
                                  );
                                  setTelegramTestStatus(
                                    `Detected: ${first.title} (${first.id}) for @${res.bot_username}. Click "Save & Sync Rules" then "Send Test Alert".`
                                  );
                                } else {
                                  setTelegramTestStatus(`Action needed: ${res.detail}`);
                                }
                              })
                              .catch((err) =>
                                setTelegramTestStatus(
                                  `Failed: ${err instanceof Error ? err.message : "Error"}`
                                )
                              )
                              .finally(() => setDetectingTelegram(false));
                          }}
                          className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-600/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-600/30 disabled:opacity-40"
                        >
                          {detectingTelegram ? "Detecting..." : "Detect Chat ID"}
                        </button>
                        <button
                          type="button"
                          disabled={testingTelegram || !form.telegram_bot_token || !form.telegram_chat_id}
                          onClick={() => {
                            setTestingTelegram(true);
                            setTelegramTestStatus(null);
                            void api
                              .sendTestTelegram({
                                bot_token: form.telegram_bot_token,
                                chat_id: form.telegram_chat_id,
                              })
                              .then((res) => setTelegramTestStatus(`Sent: ${res.detail}`))
                              .catch((err) =>
                                setTelegramTestStatus(
                                  `Failed: ${err instanceof Error ? err.message : "Error"}`
                                )
                              )
                              .finally(() => setTestingTelegram(false));
                          }}
                          className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-600/20 px-2.5 py-1 text-[11px] font-semibold text-sky-200 hover:bg-sky-600/30 disabled:opacity-40"
                        >
                          <Send className="h-3 w-3" />
                          {testingTelegram ? "Sending..." : "Send Test Alert"}
                        </button>
                      </div>
                    </div>

                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <label className="block text-xs font-medium text-slate-300">
                          Telegram Bot Token
                        </label>
                        <input
                          type="password"
                          value={form.telegram_bot_token || ""}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, telegram_bot_token: e.target.value } : prev
                            )
                          }
                          placeholder="123456:ABC..."
                          className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white focus:border-sky-500 focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-slate-300">
                          Telegram Chat ID
                        </label>
                        <input
                          type="text"
                          value={form.telegram_chat_id || ""}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, telegram_chat_id: e.target.value } : prev
                            )
                          }
                          placeholder="1234828592 (comma-separated for multiple)"
                          className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white focus:border-sky-500 focus:outline-none"
                        />
                      </div>
                    </div>

                    <div className="flex flex-col gap-2 pt-1">
                      <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                        <input
                          type="checkbox"
                          checked={Boolean(form.telegram_enabled)}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, telegram_enabled: e.target.checked } : prev
                            )
                          }
                          className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-sky-600 focus:ring-sky-500"
                        />
                        <span>Enable Telegram Phone Alerts</span>
                      </label>
                      <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                        <input
                          type="checkbox"
                          checked={Boolean(form.telegram_attendance_only)}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, telegram_attendance_only: e.target.checked } : prev
                            )
                          }
                          className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-sky-600 focus:ring-sky-500"
                        />
                        <span>
                          Attendance Alerts Only (Strictly block clutter &amp; desk idle alerts)
                        </span>
                      </label>
                      <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                        <input
                          type="checkbox"
                          checked={Boolean(form.telegram_phone_alerts)}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, telegram_phone_alerts: e.target.checked } : prev
                            )
                          }
                          className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-rose-600 focus:ring-rose-500"
                        />
                        <span>
                          Send Instant Phone Usage Alert (when anyone stays On Phone &ge; threshold min)
                        </span>
                      </label>
                      <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                        <input
                          type="checkbox"
                          checked={Boolean(form.shift_summary_enabled)}
                          onChange={(e) =>
                            setForm((prev) =>
                              prev ? { ...prev, shift_summary_enabled: e.target.checked } : prev
                            )
                          }
                          className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                        />
                        <span>
                          Per-Employee Shift-End Summary (only after each user&apos;s shift_end_time &amp; NOT seen on camera)
                        </span>
                      </label>
                    </div>

                    <div className="grid gap-3 pt-1 sm:grid-cols-3">
                      {numField(
                        "Phone Alert (min)",
                        "phone_alert_minutes",
                        "0.5",
                        "Default 5 min continuous"
                      )}
                      {numField(
                        "Phone Merge Grace (s)",
                        "phone_session_merge_seconds",
                        "5",
                        "Brief drop tolerance (15s)"
                      )}
                      {numField(
                        "Shift-End Absent Buffer (m)",
                        "shift_summary_absent_minutes",
                        "1",
                        "Wait N min absent post-shift (10m)"
                      )}
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2 text-[11px] text-slate-300">
                      <span>
                        Pipeline Latency:{" "}
                        <strong className="text-sky-300">
                          Pose {(hardware?.pose_latency_ms ?? hardware?.inference_latency_ms ?? 0).toFixed(0)}ms
                        </strong>{" "}
                        •{" "}
                        <strong className="text-violet-300">
                          Obj {(hardware?.object_latency_ms ?? 0).toFixed(0)}ms
                        </strong>{" "}
                        •{" "}
                        <strong className="text-emerald-300">
                          VLM {(hardware?.vlm_avg_seconds ?? 0).toFixed(1)}s
                        </strong>
                        {typeof hardware?.frame_age_seconds === "number" && hardware.frame_age_seconds > 0 && (
                          <>
                            {" "}• Frame Age{" "}
                            <strong className={hardware.frame_age_seconds > 5 ? "text-rose-400" : "text-slate-200"}>
                              {hardware.frame_age_seconds.toFixed(1)}s
                            </strong>
                          </>
                        )}
                      </span>
                      <button
                        type="button"
                        disabled={previewingShift}
                        onClick={() => {
                          setPreviewingShift(true);
                          setTelegramTestStatus(null);
                          void api
                            .previewShiftSummaries(false)
                            .then((res) =>
                              setTelegramTestStatus(
                                `Detected: ${res.detail} ${
                                  res.items
                                    .slice(0, 3)
                                    .map((it) => `${it.employee_name}: ${it.status}`)
                                    .join(" | ")
                                }`
                              )
                            )
                            .catch((err) =>
                              setTelegramTestStatus(
                                `Failed: ${err instanceof Error ? err.message : "Error"}`
                              )
                            )
                            .finally(() => setPreviewingShift(false));
                        }}
                        className="rounded border border-emerald-500/40 bg-emerald-600/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-600/30 disabled:opacity-40"
                      >
                        {previewingShift ? "Checking..." : "Preview Shift Summaries"}
                      </button>
                    </div>

                    {telegramTestStatus && (
                      <div
                        className={`rounded-md px-2.5 py-1.5 text-[11px] ${
                          telegramTestStatus.startsWith("Sent:") || telegramTestStatus.startsWith("Detected:")
                            ? "border border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                            : "border border-rose-500/30 bg-rose-500/10 text-rose-300"
                        }`}
                      >
                        {telegramTestStatus}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="space-y-3 rounded-lg border border-amber-500/30 bg-amber-950/15 p-3.5">
                <div>
                  <h4 className="text-xs font-semibold text-amber-200">
                    Security Mode (Unknown Visitor / After-Hours) &amp; Analytics Weights
                  </h4>
                  <p className="text-[11px] text-slate-400">
                    Zero hardcoded schedules or scores. Raises in-app alerts only when an unrecognized person lingers beyond threshold.
                  </p>
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                    <input
                      type="checkbox"
                      checked={Boolean(form.unknown_visitor_alert_enabled)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, unknown_visitor_alert_enabled: e.target.checked } : prev
                        )
                      }
                      className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-amber-500"
                    />
                    <span>Enable Unknown Visitor Alert</span>
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                    <input
                      type="checkbox"
                      checked={Boolean(form.unknown_visitor_after_hours_only)}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, unknown_visitor_after_hours_only: e.target.checked } : prev
                        )
                      }
                      className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-amber-500"
                    />
                    <span>Alert After Office Hours Only</span>
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                    <input
                      type="checkbox"
                      checked={form.unknown_face_telegram_enabled ?? true}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, unknown_face_telegram_enabled: e.target.checked } : prev
                        )
                      }
                      className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-emerald-500"
                    />
                    <span>Send Unknown Face Snapshot to Owner Telegram</span>
                  </label>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                    <input
                      type="checkbox"
                      checked={form.daily_report_enabled ?? true}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, daily_report_enabled: e.target.checked } : prev
                        )
                      }
                      className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-500"
                    />
                    <span>Daily Master Report (Present + Absent) on Telegram</span>
                  </label>
                </div>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {numField("Main Gate Away (min)", "main_door_away_alert_minutes", "1", "Telegram alert after N min outside")}
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Daily Report Time
                    </label>
                    <input
                      type="time"
                      value={form.daily_report_time || "21:00"}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, daily_report_time: e.target.value } : prev
                        )
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {numField("Dwell (s)", "unknown_visitor_dwell_seconds", "1", "Seconds before alert")}
                  {numField("Cooldown (s)", "unknown_visitor_cooldown_seconds", "10", "Min gap per camera")}
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Office Start
                    </label>
                    <input
                      type="time"
                      value={form.office_hours_start || "09:00"}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, office_hours_start: e.target.value } : prev
                        )
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Office End
                    </label>
                    <input
                      type="time"
                      value={form.office_hours_end || "19:00"}
                      onChange={(e) =>
                        setForm((prev) =>
                          prev ? { ...prev, office_hours_end: e.target.value } : prev
                        )
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  {numField(
                    "Phone Penalty Weight",
                    "focus_phone_penalty_weight",
                    "0.1",
                    "Focus Score weight on phone % (default 1.5)"
                  )}
                  {numField(
                    "Late Penalty / Min",
                    "focus_late_penalty_per_min",
                    "0.1",
                    "Points deducted per late min (default 0.5)"
                  )}
                </div>
              </div>

              <button
                type="submit"
                disabled={saving}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Save className="h-4 w-4" />
                {saving ? "Saving..." : "Save & Sync Rules"}
              </button>
            </>
          )}
        </form>

        {/* Camera Source & 1-Click Update */}
        <div className="space-y-5">
          <div className="space-y-3 rounded-xl border border-indigo-500/30 bg-slate-900 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <RefreshCw className={`h-4 w-4 text-indigo-400 ${applyingUpdate ? "animate-spin" : ""}`} />
                  One-Click Software Update (GitHub)
                </h3>
                <p className="text-[11px] text-slate-400">
                  Pull latest AI accuracy fixes without opening Command Prompt (keeps DB &amp; photos)
                </p>
              </div>
              {updateInfo?.current_commit && (
                <span className="rounded bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                  Build {updateInfo.current_commit}
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={checkingUpdate || applyingUpdate}
                onClick={() => void handleCheckUpdate()}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-50"
              >
                {checkingUpdate ? "Checking..." : "Check for Updates"}
              </button>
              <button
                type="button"
                disabled={applyingUpdate || checkingUpdate || (updateInfo !== null && !updateInfo.supported)}
                onClick={() => void handleApplyUpdate()}
                className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${applyingUpdate ? "animate-spin" : ""}`} />
                {applyingUpdate ? "Updating & Restarting..." : "Update & Restart VisionOps"}
              </button>
            </div>
            {updateBanner && (
              <div className="rounded-lg border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-200">
                {updateBanner}
              </div>
            )}
          </div>

          <form
            onSubmit={(e) => void handleAddCamera(e)}
            className="space-y-3 rounded-xl border border-slate-800 bg-slate-900 p-5"
          >
            <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Video className="h-4 w-4 text-indigo-400" />
              Add Camera / Video Source
            </h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  Camera Name
                </label>
                <input
                  type="text"
                  required
                  placeholder="Patio Cam 2"
                  value={newCamName}
                  onChange={(e) => setNewCamName(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  Location
                </label>
                <input
                  type="text"
                  placeholder="Main Floor / Office"
                  value={newCamLocation}
                  onChange={(e) => setNewCamLocation(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">
                RTSP URL, Webcam Index (0, 1), or MP4 Path
              </label>
              <input
                type="text"
                required
                placeholder="0  or  rtsp://user:pass@192.168.1.50:554/stream1  or  C:\videos\test.mp4"
                value={newCamSource}
                onChange={(e) => setNewCamSource(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={addingCam}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <Plus className="h-4 w-4" />
              {addingCam ? "Adding..." : "Add Camera Source"}
            </button>
          </form>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-5 space-y-3">
            <h3 className="text-sm font-semibold text-white">
              Configured Cameras ({cameras.length})
            </h3>
            <div className="space-y-2.5">
              {cameras.map((cam) => (
                <div
                  key={cam.id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950 p-3"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-white text-sm">
                        {cam.name}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {cam.location}
                      </span>
                    </div>
                    <div className="truncate text-xs text-slate-400">
                      Source: <code>{cam.source}</code>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleToggleCamera(cam)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium ${
                        cam.enabled
                          ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                          : "bg-slate-800 text-slate-400 border border-slate-700"
                      }`}
                    >
                      {cam.enabled ? "Enabled" : "Disabled"}
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteCamera(cam.id)}
                      className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-500/20 hover:text-rose-400"
                      title="Delete camera"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
