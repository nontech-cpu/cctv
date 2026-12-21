import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Bell,
  Box,
  CheckCircle2,
  Clock,
  Coffee,
  Eye,
  Hand,
  Maximize2,
  Minimize2,
  RefreshCw,
  Sparkles,
  Users,
  Utensils,
  Video,
  X,
} from "lucide-react";
import { api } from "../api";
import type {
  AlertEvent,
  Camera,
  CameraMonitorSummary,
  HardwareTelemetry,
  KPIStats,
  Zone,
  ZoneState,
} from "../types";

interface Props {
  zones: Zone[];
  cameras: Camera[];
  alerts: AlertEvent[];
  kpis: KPIStats;
  hardware: HardwareTelemetry;
  cameraMonitors?: Record<number, CameraMonitorSummary>;
  onRefresh: () => Promise<void>;
}

const STATE_STYLES: Record<
  ZoneState,
  {
    badge: string;
    border: string;
    bg: string;
    fill: string;
    stroke: string;
    label: string;
  }
> = {
  EMPTY: {
    badge: "bg-slate-700/80 text-slate-200",
    border: "border-slate-700",
    bg: "bg-slate-900/80",
    fill: "rgba(100, 116, 139, 0.2)",
    stroke: "#64748b",
    label: "Empty",
  },
  OCCUPIED: {
    badge: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40",
    border: "border-emerald-500/50",
    bg: "bg-emerald-950/20",
    fill: "rgba(16, 185, 129, 0.22)",
    stroke: "#10b981",
    label: "Occupied",
  },
  CALLING_WAITER: {
    badge: "bg-rose-500/25 text-rose-200 border border-rose-500/60 animate-pulse",
    border: "border-rose-500 shadow-lg shadow-rose-500/10",
    bg: "bg-rose-950/30",
    fill: "rgba(244, 63, 94, 0.3)",
    stroke: "#f43f5e",
    label: "Calling Waiter",
  },
  UNATTENDED_ALERT: {
    badge: "bg-amber-500/20 text-amber-200 border border-amber-500/50",
    border: "border-amber-500/70",
    bg: "bg-amber-950/25",
    fill: "rgba(245, 158, 11, 0.25)",
    stroke: "#f59e0b",
    label: "Unattended Alert",
  },
  NEEDS_CLEANING: {
    badge: "bg-sky-500/20 text-sky-200 border border-sky-500/50",
    border: "border-sky-500/60",
    bg: "bg-sky-950/25",
    fill: "rgba(14, 165, 233, 0.25)",
    stroke: "#0ea5e9",
    label: "Needs Cleaning",
  },
};

function formatDuration(isoTime: string | null, nowMs: number): string {
  if (!isoTime) return "—";
  const parsed = Date.parse(isoTime.endsWith("Z") ? isoTime : `${isoTime}Z`);
  if (Number.isNaN(parsed)) return "—";
  const sec = Math.max(0, Math.floor((nowMs - parsed) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function formatSeconds(val: number | null): string {
  if (val === null || val === undefined) return "—";
  if (val < 60) return `${val.toFixed(1)}s`;
  const m = Math.floor(val / 60);
  const s = Math.round(val % 60);
  return `${m}m ${s}s`;
}

function formatCompactSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function formatUtcClock(isoTime: string | null | undefined): string {
  if (!isoTime) return "";
  const normalized = isoTime.endsWith("Z") || /[+-]\d\d:\d\d$/.test(isoTime) ? isoTime : `${isoTime}Z`;
  const dt = new Date(normalized);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", hour12: true });
}

export function FloorPlanDashboard({
  zones,
  cameras,
  alerts,
  kpis,
  hardware,
  cameraMonitors = {},
  onRefresh,
}: Props) {
  const [selectedCamId, setSelectedCamId] = useState<number | "all">("all");
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [busyZoneId, setBusyZoneId] = useState<number | null>(null);

  // On-demand Watch Live modal state
  const [liveModalOpen, setLiveModalOpen] = useState(false);
  const [liveCamId, setLiveCamId] = useState<number | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [showObjectBoxes, setShowObjectBoxes] = useState(true);
  const [togglingObjects, setTogglingObjects] = useState(false);
  const [streamKey, setStreamKey] = useState(() => Date.now());
  const [streamError, setStreamError] = useState(false);
  const [streamStalled, setStreamStalled] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const liveImgRef = useRef<HTMLImageElement | null>(null);
  const lastFrameSeqRef = useRef<number>(-1);
  const lastProgressAtRef = useRef<number>(Date.now());
  const retryTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

  const closeLiveModal = () => {
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    if (liveImgRef.current) {
      liveImgRef.current.src = "";
    }
    setStreamStalled(false);
    setIsFullscreen(false);
    setLiveModalOpen(false);
  };

  const reconnectLiveStream = () => {
    lastFrameSeqRef.current = -1;
    lastProgressAtRef.current = Date.now();
    setStreamError(false);
    setStreamStalled(false);
    setStreamKey(Date.now());
  };

  const openLiveModal = () => {
    const targetId =
      selectedCamId !== "all"
        ? selectedCamId
        : cameras.find((c) => c.enabled)?.id ?? cameras[0]?.id ?? null;
    if (targetId === null) return;
    setLiveCamId(targetId);
    lastFrameSeqRef.current = -1;
    lastProgressAtRef.current = Date.now();
    setStreamError(false);
    setStreamStalled(false);
    void api
      .getSettings()
      .then((s) => setShowObjectBoxes(Boolean(s.show_object_boxes)))
      .catch(() => {});
    setStreamKey(Date.now());
    setLiveModalOpen(true);
  };

  useEffect(() => {
    if (!liveModalOpen || liveCamId === null) return;
    let active = true;
    let stallMs = 8000;
    lastFrameSeqRef.current = -1;
    lastProgressAtRef.current = Date.now();

    void api
      .getSettings()
      .then((s) => {
        if (active && typeof s.live_stream_stall_seconds === "number") {
          stallMs = Math.max(3000, s.live_stream_stall_seconds * 1000);
        }
      })
      .catch(() => {
        // Keep 8s fallback if settings lookup fails briefly
      });

    const watchdog = window.setInterval(() => {
      if (!active) return;
      void api
        .getLiveStatus()
        .then((st) => {
          if (!active) return;
          const key = String(liveCamId);
          const seq = st.frame_seqs?.[key];
          const ageSec = st.frame_age_seconds?.[key];
          const hasRecentFrame =
            typeof ageSec === "number" && ageSec * 1000 < stallMs;
          const seqAdvanced =
            typeof seq === "number" && seq > lastFrameSeqRef.current;

          if (seqAdvanced || hasRecentFrame) {
            if (typeof seq === "number") {
              lastFrameSeqRef.current = seq;
            }
            lastProgressAtRef.current = Date.now();
            setStreamStalled(false);
            return;
          }

          if (Date.now() - lastProgressAtRef.current >= stallMs) {
            setStreamStalled(true);
            lastProgressAtRef.current = Date.now();
            setStreamError(false);
            setStreamKey(Date.now());
          }
        })
        .catch(() => {
          // Ignore transient status poll error while backend/network settles
        });
    }, 2000);

    return () => {
      active = false;
      window.clearInterval(watchdog);
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
    };
  }, [liveModalOpen, liveCamId]);

  useEffect(() => {
    if (!liveModalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeLiveModal();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [liveModalOpen]);

  const filteredZones = (
    selectedCamId === "all"
      ? zones
      : zones.filter((z) => z.camera_id === selectedCamId)
  ).filter((z) => !["walkway", "entry_exit", "inner_door"].includes(z.zone_type));

  const cameraMap = new Map(cameras.map((c) => [c.id, c]));

  const handleAttend = async (zoneId: number, isFalseAlarm = false) => {
    setBusyZoneId(zoneId);
    try {
      await api.attendZone(zoneId, "Manager Dashboard", isFalseAlarm);
      await onRefresh();
    } finally {
      setBusyZoneId(null);
    }
  };

  const activeAlerts = alerts.filter((a) => a.status === "ACTIVE");
  const needsCameraSetup =
    cameras.length === 0 ||
    (hardware.active_cameras === 0 && cameras.every((c) => !c.enabled || c.source === "0"));

  return (
    <div className="space-y-6">
      {needsCameraSetup && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-500/40 bg-indigo-950/30 px-4 py-3 text-sm">
          <div className="flex items-center gap-3">
            <Video className="h-5 w-5 shrink-0 text-indigo-400" />
            <div>
              <div className="font-semibold text-white">
                Welcome to VisionOps — Connect Your CCTV Camera to Start
              </div>
              <div className="text-xs text-slate-300">
                Add your camera RTSP URL (e.g. rtsp://user:pass@192.168.1.50:554/stream1) or a local video path in Settings, then upload team photos in Attendance.
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Link
              to="/settings"
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              Configure Camera
            </Link>
            <Link
              to="/attendance"
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-800"
            >
              Add Employees
            </Link>
          </div>
        </div>
      )}

      {/* Daily KPI Row */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Occupied Zones</span>
            <Users className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {kpis.occupied_zones_count}
            <span className="text-sm font-normal text-slate-400">
              {" "}
              / {kpis.total_zones_count}
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Today Hand Raises</span>
            <Hand className="h-4 w-4 text-rose-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {kpis.total_hand_raises}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Avg Response Time</span>
            <Clock className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {formatSeconds(kpis.avg_response_time_seconds)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Slowest Response</span>
            <AlertTriangle className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {formatSeconds(kpis.slowest_response_time_seconds)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Needs Cleaning</span>
            <Sparkles className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {kpis.needs_cleaning_count}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Live Floor Plan Area */}
        <div className="space-y-4 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold text-white">
                Live Floor Plan
              </h2>
              <p className="text-xs text-slate-400">
                Real-time table &amp; desk occupancy, gesture calls, and cleaning status
              </p>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={selectedCamId}
                onChange={(e) =>
                  setSelectedCamId(
                    e.target.value === "all" ? "all" : Number(e.target.value)
                  )
                }
                className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-slate-200 focus:border-indigo-500 focus:outline-none"
              >
                <option value="all">All Cameras ({cameras.length})</option>
                {cameras.map((cam) => (
                  <option key={cam.id} value={cam.id}>
                    {cam.name} — {cam.location}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={cameras.length === 0}
                onClick={openLiveModal}
                className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
              >
                <Video className="h-4 w-4" />
                Watch Live
              </button>
              <Link
                to="/calibrate"
                className="rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-1.5 text-sm font-medium text-indigo-300 hover:bg-indigo-500/20"
              >
                + Calibrate Zones
              </Link>
            </div>
          </div>

          {/* Spatial SVG Polygon Map when zones exist for a camera */}
          {filteredZones.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
                <span>Normalized Spatial Floor Map (0.0 – 1.0)</span>
                <span>{filteredZones.length} active zone(s)</span>
              </div>
              <svg
                viewBox="0 0 1000 520"
                className="h-64 w-full rounded-lg border border-slate-800 bg-slate-950"
              >
                {/* subtle grid */}
                <defs>
                  <pattern
                    id="floorgrid"
                    width="50"
                    height="50"
                    patternUnits="userSpaceOnUse"
                  >
                    <path
                      d="M 50 0 L 0 0 0 50"
                      fill="none"
                      stroke="#1e293b"
                      strokeWidth="1"
                    />
                  </pattern>
                </defs>
                <rect width="1000" height="520" fill="url(#floorgrid)" />
                {filteredZones.map((zone) => {
                  const style = STATE_STYLES[zone.state] || STATE_STYLES.EMPTY;
                  const pts = zone.points
                    .map(([x, y]) => `${x * 1000},${y * 520}`)
                    .join(" ");
                  const cx =
                    zone.points.reduce((acc, p) => acc + p[0], 0) /
                    Math.max(1, zone.points.length);
                  const cy =
                    zone.points.reduce((acc, p) => acc + p[1], 0) /
                    Math.max(1, zone.points.length);
                  return (
                    <g key={zone.id}>
                      <polygon
                        points={pts}
                        fill={style.fill}
                        stroke={style.stroke}
                        strokeWidth={3}
                      />
                      <text
                        x={cx * 1000}
                        y={cy * 520 - 4}
                        textAnchor="middle"
                        fill="#f8fafc"
                        fontSize="14"
                        fontWeight="600"
                      >
                        {zone.name}
                      </text>
                      <text
                        x={cx * 1000}
                        y={cy * 520 + 14}
                        textAnchor="middle"
                        fill="#cbd5e1"
                        fontSize="11"
                      >
                        {style.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          )}

          {/* Zone Cards Grid */}
          {filteredZones.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/50 p-10 text-center">
              <Utensils className="mx-auto h-10 w-10 text-slate-500" />
              <h3 className="mt-3 text-base font-medium text-white">
                No zones calibrated yet
              </h3>
              <p className="mt-1 text-sm text-slate-400">
                Open the Interactive Polygon Zone Calibrator to draw tables or
                office desks on your live camera snapshot.
              </p>
              <Link
                to="/calibrate"
                className="mt-4 inline-flex items-center rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
              >
                Open Zone Calibrator
              </Link>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {filteredZones.map((zone) => {
                const style = STATE_STYLES[zone.state] || STATE_STYLES.EMPTY;
                const cam = cameraMap.get(zone.camera_id);
                const needsAction =
                  zone.state === "CALLING_WAITER" ||
                  zone.state === "UNATTENDED_ALERT" ||
                  zone.state === "NEEDS_CLEANING";

                return (
                  <div
                    key={zone.id}
                    className={`flex flex-col justify-between rounded-xl border p-4 transition-all ${style.border} ${style.bg}`}
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <h3 className="font-semibold text-white">
                            {zone.name}
                          </h3>
                          <p className="text-xs text-slate-400">
                            {cam ? cam.name : `Camera #${zone.camera_id}`} •{" "}
                            <span className="capitalize">{zone.zone_type}</span>
                          </p>
                        </div>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${style.badge}`}
                        >
                          {style.label}
                        </span>
                      </div>

                      <div className="mt-4 grid grid-cols-3 gap-2 text-xs text-slate-300">
                        <div className="rounded-lg bg-slate-950/60 px-2.5 py-1.5">
                          <div className="text-[10px] text-slate-500">
                            Guests
                          </div>
                          <div className="font-semibold text-white">
                            {zone.occupant_count}
                          </div>
                        </div>
                        <div className="rounded-lg bg-slate-950/60 px-2.5 py-1.5">
                          <div className="text-[10px] text-slate-500">
                            {zone.zone_type === "floor_display" || (zone.clutter_count ?? 0) > 0
                              ? "Clutter / Props"
                              : "Dishware"}
                          </div>
                          <div className="flex items-center gap-1 font-semibold text-white">
                            <Coffee className="h-3 w-3 text-amber-400" />
                            {zone.dishware_count + (zone.clutter_count ?? 0)}
                          </div>
                        </div>
                        <div className="rounded-lg bg-slate-950/60 px-2.5 py-1.5">
                          <div className="text-[10px] text-slate-500">
                            Timer
                          </div>
                          <div className="font-semibold text-white">
                            {formatDuration(zone.state_changed_at, nowMs)}
                          </div>
                        </div>
                      </div>
                    </div>

                    {needsAction && (
                      <div className="mt-4 flex gap-2">
                        <button
                          type="button"
                          disabled={busyZoneId === zone.id}
                          onClick={() => void handleAttend(zone.id, false)}
                          className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                        >
                          <CheckCircle2 className="h-4 w-4" />
                          {zone.state === "NEEDS_CLEANING"
                            ? "Mark Cleaned"
                            : "Mark Attended"}
                        </button>
                        {zone.state === "CALLING_WAITER" && (
                          <button
                            type="button"
                            disabled={busyZoneId === zone.id}
                            onClick={() => void handleAttend(zone.id, true)}
                            className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-xs font-semibold text-amber-300 hover:bg-amber-500/20 disabled:opacity-50"
                          >
                            False Alarm
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Live Alert Feed */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-lg font-semibold text-white">
              <Bell className="h-5 w-5 text-rose-400" />
              Live Alert Feed
            </h2>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300">
              {activeAlerts.length} Active
            </span>
          </div>

          <div className="max-h-[620px] space-y-2.5 overflow-y-auto pr-1">
            {alerts.length === 0 ? (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-sm text-slate-400">
                No alerts recorded yet. Real-time waiter calls, unattended
                notices, and cleaning alerts appear here.
              </div>
            ) : (
              alerts.map((alert) => {
                const isActive = alert.status === "ACTIVE";
                return (
                  <div
                    key={alert.id}
                    className={`rounded-xl border p-3.5 ${
                      isActive
                        ? alert.event_type === "CALLING_WAITER"
                          ? "border-rose-500/60 bg-rose-950/25"
                          : "border-amber-500/50 bg-amber-950/20"
                        : "border-slate-800 bg-slate-900/60 opacity-75"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="text-xs font-semibold uppercase tracking-wide text-slate-300">
                          {alert.zone_name} •{" "}
                          {alert.event_type.replace(/_/g, " ")}
                        </span>
                        <p className="mt-1 text-xs text-slate-300">
                          {alert.message}
                        </p>
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          isActive
                            ? "bg-rose-500 text-white"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {alert.status}
                      </span>
                    </div>

                    <div className="mt-2.5 flex items-center justify-between text-[11px] text-slate-400">
                      <span>
                        {isActive
                          ? `Waiting ${formatDuration(alert.created_at, nowMs)}`
                          : `Resolved (${formatSeconds(
                              alert.response_time_seconds
                            )}) by ${alert.resolved_by || "Staff"}`}
                      </span>
                      {isActive && (
                        <div className="flex items-center gap-1.5">
                          {alert.event_type === "CALLING_WAITER" && alert.zone_id !== null && (
                            <button
                              type="button"
                              onClick={() => void handleAttend(alert.zone_id!, true)}
                              className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[11px] font-semibold text-amber-300 hover:bg-amber-500/20"
                            >
                              False Alarm
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={async () => {
                              if (alert.zone_id !== null) {
                                await handleAttend(alert.zone_id, false);
                              } else {
                                await api.resolveAlert(alert.id);
                                await onRefresh();
                              }
                            }}
                            className="rounded bg-indigo-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-indigo-500"
                          >
                            {alert.event_type === "EMPLOYEE_ARRIVED" ? "Dismiss" : "Resolve"}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* On-Demand Watch Live Camera Modal (0% idle overhead when closed) */}
      {liveModalOpen && liveCamId !== null && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-3 backdrop-blur-sm"
          onClick={closeLiveModal}
        >
          <div
            className={`overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl transition-all ${
              isFullscreen ? "h-[96vh] w-[98vw]" : "w-[94vw] max-w-7xl"
            }`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
              <div className="flex flex-wrap items-center gap-3">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-rose-500 animate-pulse" />
                  <h3 className="text-sm font-semibold text-white">
                    Live Camera Feed
                  </h3>
                </div>
                <select
                  value={liveCamId}
                  onChange={(e) => {
                    setLiveCamId(Number(e.target.value));
                    setStreamError(false);
                    setStreamKey(Date.now());
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 focus:outline-none"
                >
                  {cameras.map((cam) => (
                    <option key={cam.id} value={cam.id}>
                      {cam.name} ({cam.location})
                    </option>
                  ))}
                </select>
                <div className="flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300">
                  <Activity className="h-3.5 w-3.5 text-emerald-400" />
                  <span>{hardware.fps.toFixed(1)} FPS</span>
                  <span className="text-slate-600">|</span>
                  <span>{hardware.inference_latency_ms.toFixed(0)} ms</span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setShowOverlay((v) => !v);
                    reconnectLiveStream();
                  }}
                  className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                    showOverlay
                      ? "border-indigo-500/60 bg-indigo-600 text-white"
                      : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" />
                  Show AI Zones &amp; Pose Overlay
                </button>
                <button
                  type="button"
                  disabled={togglingObjects || !showOverlay}
                  onClick={async () => {
                    const nextVal = !showObjectBoxes;
                    setShowObjectBoxes(nextVal);
                    setTogglingObjects(true);
                    try {
                      await api.updateSettings({ show_object_boxes: nextVal });
                      reconnectLiveStream();
                    } finally {
                      setTogglingObjects(false);
                    }
                  }}
                  title="ON: show laptop, monitor, phone, bottle & bag boxes. OFF: show only people & their activities."
                  className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-45 ${
                    showObjectBoxes && showOverlay
                      ? "border-purple-500/60 bg-purple-600/90 text-white hover:bg-purple-500"
                      : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                  }`}
                >
                  <Box className="h-3.5 w-3.5" />
                  Object Boxes: {showObjectBoxes ? "ON" : "OFF"}
                </button>
                <button
                  type="button"
                  onClick={reconnectLiveStream}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                  title="Reconnect Live Stream"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${streamStalled ? "animate-spin text-amber-400" : ""}`} />
                  Reconnect
                </button>
                <button
                  type="button"
                  onClick={() => setIsFullscreen((v) => !v)}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                  title={isFullscreen ? "Exit Fullscreen" : "Expand Fullscreen"}
                >
                  {isFullscreen ? (
                    <>
                      <Minimize2 className="h-3.5 w-3.5" />
                      Normal
                    </>
                  ) : (
                    <>
                      <Maximize2 className="h-3.5 w-3.5" />
                      Expand
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={closeLiveModal}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:bg-rose-600 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                  Close
                </button>
              </div>
            </div>

            <div className="relative flex min-h-[320px] items-center justify-center bg-black">
              {streamStalled && !streamError && (
                <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-slate-950/85 px-3 py-1 text-[11px] font-medium text-amber-300">
                  <RefreshCw className="h-3 w-3 animate-spin" />
                  Reconnecting live feed...
                </div>
              )}
              {streamError ? (
                <div className="p-8 text-center text-sm text-rose-300 space-y-2">
                  <div>Live stream connection interrupted. Auto-retrying...</div>
                  <button
                    type="button"
                    onClick={reconnectLiveStream}
                    className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                  >
                    Retry Now
                  </button>
                </div>
              ) : (
                <img
                  ref={liveImgRef}
                  key={`${liveCamId}-${showOverlay}-${streamKey}`}
                  src={api.getLiveStreamUrl(liveCamId, showOverlay, streamKey)}
                  alt="Live Camera Stream"
                  onLoad={() => {
                    setStreamStalled(false);
                    lastProgressAtRef.current = Date.now();
                  }}
                  onError={() => {
                    setStreamError(true);
                    if (retryTimerRef.current !== null) {
                      window.clearTimeout(retryTimerRef.current);
                    }
                    retryTimerRef.current = window.setTimeout(() => {
                      reconnectLiveStream();
                    }, 2000);
                  }}
                  className={
                    isFullscreen
                      ? "h-[calc(96vh-185px)] w-full object-contain"
                      : "max-h-[68vh] w-full object-contain"
                  }
                />
              )}
            </div>

            {/* Live AI Object Inventory Bar & Desk / Person On-Phone Monitoring Grid */}
            {(() => {
              const mon = cameraMonitors[liveCamId];
              const inv = mon?.object_counts ?? {
                laptops: 0,
                monitors: 0,
                phones: 0,
                phones_in_hand: 0,
                phones_on_desk: 0,
                bottles: 0,
                bags: 0,
              };
              const deskCards = mon?.desks ?? [];
              const personCards = mon?.persons ?? [];
              return (
                <div className="border-t border-slate-800 bg-slate-950/95 px-4 py-2 space-y-2">
                  {showObjectBoxes && (
                    <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                      <span className="inline-flex items-center gap-1.5 rounded-full border border-purple-500/45 bg-purple-500/10 px-3 py-1 text-purple-200">
                        <span className="h-2 w-2 rounded-full bg-purple-400" />
                        Laptops {inv.laptops}
                      </span>
                      <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/45 bg-amber-500/10 px-3 py-1 text-amber-200">
                        <span className="h-2 w-2 rounded-full bg-amber-400" />
                        Monitors {inv.monitors}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 ${
                          inv.phones_in_hand > 0
                            ? "border-rose-500/70 bg-rose-500/20 text-rose-200"
                            : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                        }`}
                        title={`In hand: ${inv.phones_in_hand} | On desk: ${inv.phones_on_desk}`}
                      >
                        <span className="h-2 w-2 rounded-full bg-rose-400" />
                        Phones {inv.phones}
                        {inv.phones_in_hand > 0 && (
                          <span className="text-[10px] font-bold text-rose-300">
                            ({inv.phones_in_hand} in hand)
                          </span>
                        )}
                      </span>
                      <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/45 bg-sky-500/10 px-3 py-1 text-sky-200">
                        <span className="h-2 w-2 rounded-full bg-sky-400" />
                        Bottles {inv.bottles}
                      </span>
                      <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-600/60 bg-slate-800/60 px-3 py-1 text-slate-200">
                        <span className="h-2 w-2 rounded-full bg-slate-400" />
                        Bags {inv.bags}
                      </span>
                    </div>
                  )}

                  {deskCards.length > 0 ? (
                    <div className="grid max-h-40 grid-cols-2 gap-2 overflow-y-auto pr-1 sm:grid-cols-3 lg:grid-cols-4">
                      {deskCards.map((d) => (
                        <div
                          key={d.zone_id}
                          className={`rounded-lg border px-3 py-2 transition-colors ${
                            d.occupied
                              ? d.on_phone_now
                                ? "border-rose-500/80 bg-rose-950/25"
                                : "border-emerald-500/60 bg-emerald-950/15"
                              : "border-rose-500/40 bg-slate-900/70"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex min-w-0 items-center gap-1.5">
                              <span
                                className={`h-2 w-2 shrink-0 rounded-full ${
                                  d.occupied ? "bg-emerald-400" : "bg-rose-500"
                                }`}
                              />
                              <span className="truncate text-xs font-semibold text-white">
                                {d.name}
                              </span>
                            </div>
                            <span className="shrink-0 text-xs font-bold text-slate-200">
                              {formatCompactSec(d.occupied_seconds)}
                            </span>
                          </div>
                          <div className="mt-1 flex items-center justify-between gap-1 text-[11px]">
                            <span
                              className={
                                d.on_phone_now
                                  ? "font-semibold text-rose-400"
                                  : "text-slate-400"
                              }
                            >
                              On phone: {formatCompactSec(d.phone_seconds)}
                            </span>
                            <span className="truncate text-[10px] text-slate-400">
                              {d.occupant_names.length > 0
                                ? `${d.occupant_names[0]} • ${d.activity}`
                                : d.activity}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : personCards.length > 0 ? (
                    <div className="grid max-h-48 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-4">
                      {personCards.map((p) => {
                        const dayDwell = Math.max(p.total_day_dwell_seconds || 0, p.dwell_seconds || 0);
                        const phoneAlertOver = p.on_phone && (p.current_phone_session_seconds || 0) >= 300;
                        const recentPhone = p.recent_phone_sessions || [];
                        const firstSeenClock = formatUtcClock(p.first_seen_at);
                        const phoneStartClock = formatUtcClock(p.current_phone_started_at);
                        return (
                          <div
                            key={p.track_id}
                            title={p.activity_reason ? `Signal: ${p.activity_reason}` : undefined}
                            className={`rounded-lg border px-3 py-2 transition-colors ${
                              p.on_phone
                                ? phoneAlertOver
                                  ? "border-rose-500 bg-rose-950/45 shadow-sm shadow-rose-500/20"
                                  : "border-rose-500/80 bg-rose-950/30"
                                : "border-emerald-500/55 bg-emerald-950/15"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex min-w-0 items-center gap-1.5">
                                <span
                                  className={`h-2 w-2 shrink-0 rounded-full ${
                                    p.on_phone ? "bg-rose-400 animate-pulse" : "bg-emerald-400"
                                  }`}
                                />
                                <span className="truncate text-xs font-semibold text-white">
                                  {p.name}
                                </span>
                                {phoneAlertOver && (
                                  <span className="shrink-0 rounded bg-rose-500/30 px-1 py-0.5 text-[9px] font-bold text-rose-200">
                                    5m+
                                  </span>
                                )}
                              </div>
                              <div className="shrink-0 text-right leading-tight">
                                <div className="text-xs font-bold text-slate-200">
                                  {formatCompactSec(dayDwell)}
                                </div>
                                {firstSeenClock && (
                                  <div className="text-[9px] text-slate-400">
                                    since {firstSeenClock}
                                  </div>
                                )}
                              </div>
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-1 text-[11px]">
                              <span
                                className={
                                  p.on_phone
                                    ? "font-semibold text-rose-400"
                                    : "text-slate-400"
                                }
                              >
                                On phone: {formatCompactSec(p.phone_seconds)}
                              </span>
                              <span
                                className={`truncate text-[10px] font-medium ${
                                  p.on_phone ? "text-rose-300" : "text-sky-300"
                                }`}
                              >
                                {p.activity}
                              </span>
                            </div>
                            {(phoneStartClock || recentPhone.length > 0 || p.activity_reason) && (
                              <div className="mt-1 space-y-0.5 border-t border-slate-800/70 pt-1 text-[10px] text-slate-400">
                                {p.on_phone && phoneStartClock ? (
                                  <div className="truncate font-medium text-rose-300/95">
                                    Active since {phoneStartClock} ({formatCompactSec(p.current_phone_session_seconds || 0)})
                                  </div>
                                ) : recentPhone.length > 0 ? (
                                  <div className="truncate">
                                    {recentPhone
                                      .slice(-2)
                                      .map((rs) => {
                                        const st = formatUtcClock(rs.started_at);
                                        const en = rs.is_active ? "now" : formatUtcClock(rs.ended_at);
                                        return `${st}–${en} (${formatCompactSec(rs.duration_seconds)})`;
                                      })
                                      .join(" • ")}
                                  </div>
                                ) : null}
                                {p.activity_reason && (
                                  <div className="truncate text-[9px] text-slate-500">
                                    {p.activity_reason}
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="text-[11px] text-slate-500">
                      Waiting for live desk &amp; employee telemetry from Vision Engine...
                    </div>
                  )}
                </div>
              );
            })()}
          </div>
        </div>
      )}
    </div>
  );
}
