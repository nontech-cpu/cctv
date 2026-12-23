import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Clock,
  FileDown,
  Printer,
  RefreshCw,
  ShieldCheck,
  Smartphone,
  Users,
} from "lucide-react";
import { api } from "../api";
import type {
  AIDiagnosticsResponse,
  AnalyticsOverviewResponse,
  EmployeeTimelineResponse,
} from "../types";

const ACTIVITY_PALETTE = [
  "#6366f1", // indigo
  "#10b981", // emerald
  "#f43f5e", // rose
  "#0ea5e9", // sky
  "#f59e0b", // amber
  "#a855f7", // purple
  "#14b8a6", // teal
  "#ec4899", // pink
  "#84cc16", // lime
  "#64748b", // slate
];

function activityColor(label: string): string {
  const low = (label || "").toLowerCase();
  if (low.includes("phone")) return "#f43f5e";
  if (low.includes("laptop") || low.includes("monitor") || low.includes("work")) return "#10b981";
  if (low.includes("talk")) return "#0ea5e9";
  if (low.includes("eat") || low.includes("drink")) return "#f59e0b";
  if (low.includes("read") || low.includes("writ")) return "#a855f7";
  if (low.includes("walk") || low.includes("stand")) return "#14b8a6";
  if (low.includes("rest") || low.includes("sleep")) return "#ec4899";
  if (low.includes("sit")) return "#475569";
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0;
  }
  return ACTIVITY_PALETTE[Math.abs(hash) % ACTIVITY_PALETTE.length];
}

function getLocalToday(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function shiftDate(isoDate: string, days: number): string {
  const d = new Date(`${isoDate}T12:00:00`);
  d.setDate(d.getDate() + days);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function fmtMins(mins: number): string {
  const m = Math.max(0, Math.round(mins));
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  const r = m % 60;
  return r > 0 ? `${h}h ${r}m` : `${h}h`;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  return fmtMins(s / 60);
}

const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

export function AnalyticsPage() {
  const today = getLocalToday();
  const [startDate, setStartDate] = useState(today);
  const [endDate, setEndDate] = useState(today);
  const [timelineDate, setTimelineDate] = useState(today);
  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [timeline, setTimeline] = useState<EmployeeTimelineResponse | null>(null);
  const [diagnostics, setDiagnostics] = useState<AIDiagnosticsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeHover, setActiveHover] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [ov, tl, dg] = await Promise.all([
        api.getAnalyticsOverview(startDate, endDate),
        api.getAnalyticsTimeline(timelineDate),
        api.getAiDiagnostics(),
      ]);
      setOverview(ov);
      setTimeline(tl);
      setDiagnostics(dg);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  }, [startDate, endDate, timelineDate]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const applyPreset = (daysBack: number) => {
    const t = getLocalToday();
    setStartDate(shiftDate(t, -daysBack));
    setEndDate(t);
    setTimelineDate(t);
  };

  const maxMatrixVal = useMemo(() => {
    if (!overview) return 1;
    let mx = 0;
    for (const row of overview.hourly_matrix) {
      for (const v of row) {
        if (v > mx) mx = v;
      }
    }
    return Math.max(1, mx);
  }, [overview]);

  // SVG Donut arcs computed dynamically from whatever activity labels exist
  const donutSlices = useMemo(() => {
    const items = overview?.activity_breakdown || [];
    const total = items.reduce((acc, it) => acc + it.seconds, 0);
    if (total <= 0) return [];
    let cum = 0;
    const radius = 56;
    const circ = 2 * Math.PI * radius;
    return items.slice(0, 8).map((it) => {
      const frac = it.seconds / total;
      const dash = frac * circ;
      const offset = -cum * circ;
      cum += frac;
      return {
        ...it,
        color: activityColor(it.activity),
        dash,
        circ,
        offset,
      };
    });
  }, [overview]);

  const maxTraffic = useMemo(() => {
    if (!overview) return 1;
    return Math.max(1, ...overview.hourly_door_in, ...overview.hourly_door_out);
  }, [overview]);

  const exportCsv = () => {
    if (!overview) return;
    const lines = [
      "Employee,Department,Days Present,Late Days,Late Minutes,Present Minutes,Phone Minutes,Phone %,Focus Score",
      ...overview.leaderboard.map((r) =>
        [
          `"${r.name.replace(/"/g, '""')}"`,
          `"${r.department.replace(/"/g, '""')}"`,
          r.days_present,
          r.late_days,
          r.total_late_minutes,
          r.total_present_minutes,
          r.total_phone_minutes,
          r.phone_ratio_percent,
          r.focus_score,
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `visionops_analytics_${overview.start_date}_to_${overview.end_date}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <BarChart3 className="h-5 w-5 text-indigo-400" />
            Executive Analytics, 24h Timeline &amp; AI Diagnostics
          </h1>
          <p className="text-xs text-slate-400">
            100% real SQLite aggregates across open-vocabulary activities, Main Door traffic, and live AI health.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => applyPreset(0)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            Today
          </button>
          <button
            type="button"
            onClick={() => applyPreset(6)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            7 Days
          </button>
          <button
            type="button"
            onClick={() => applyPreset(29)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            30 Days
          </button>
          <input
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
          />
          <span className="text-xs text-slate-500">to</span>
          <input
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
          />
          <button
            type="button"
            onClick={() => void loadAll()}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={exportCsv}
            disabled={!overview}
            className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
          >
            <FileDown className="h-3.5 w-3.5" />
            Export CSV
          </button>
          <a
            href={api.getExecutiveReportUrl(startDate, endDate)}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            <Printer className="h-3.5 w-3.5" />
            Print / PDF Report
          </a>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {/* KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Users className="h-3.5 w-3.5 text-indigo-400" />
            People Tracked
          </div>
          <div className="mt-1 text-2xl font-bold text-white">
            {overview?.summary.total_employees_seen ?? 0}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Clock className="h-3.5 w-3.5 text-emerald-400" />
            Total Present
          </div>
          <div className="mt-1 text-2xl font-bold text-emerald-300">
            {fmtMins(overview?.summary.total_present_minutes ?? 0)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Smartphone className="h-3.5 w-3.5 text-rose-400" />
            Total Phone Time
          </div>
          <div className="mt-1 text-2xl font-bold text-rose-300">
            {fmtMins(overview?.summary.total_phone_minutes ?? 0)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <Activity className="h-3.5 w-3.5 text-sky-400" />
            Avg Focus Score
          </div>
          <div className="mt-1 text-2xl font-bold text-sky-300">
            {(overview?.summary.avg_focus_score ?? 0).toFixed(1)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
            Recorded Alerts
          </div>
          <div className="mt-1 text-2xl font-bold text-amber-300">
            {overview?.summary.total_alerts ?? 0}
          </div>
        </div>
      </div>

      {/* Feature #2: 24-Hour Horizontal Employee Swimlane Timeline */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-white">
              24-Hour Visual Activity Timeline (Zero Disk Video Storage)
            </h2>
            <p className="text-xs text-slate-400">
              Color-coded state transitions reconstructed from real SQLite intervals. Hover any bar for exact HH:MM–HH:MM details.
            </p>
          </div>
          <input
            type="date"
            value={timelineDate}
            onChange={(e) => setTimelineDate(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
          />
        </div>

        {activeHover && (
          <div className="rounded-lg border border-indigo-500/40 bg-indigo-950/40 px-3 py-1.5 text-xs text-indigo-100">
            {activeHover}
          </div>
        )}

        <div className="overflow-x-auto">
          <div className="min-w-[780px] space-y-3">
            {/* Hour Axis */}
            <div className="flex items-center pl-32 text-[10px] text-slate-500">
              {[0, 3, 6, 9, 12, 15, 18, 21, 24].map((h, i) => (
                <div
                  key={h}
                  className={i === 8 ? "ml-auto" : "flex-1"}
                >
                  {String(h).padStart(2, "0")}:00
                </div>
              ))}
            </div>

            {!timeline || timeline.lanes.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-800 py-8 text-center text-xs text-slate-500">
                No activity intervals recorded yet for {timelineDate}. Once Vision Engine runs, every person&apos;s 24h lane populates live.
              </div>
            ) : (
              timeline.lanes.map((lane) => (
                <div key={lane.person_key} className="flex items-center gap-3">
                  <div className="w-28 shrink-0 truncate text-right text-xs font-semibold text-slate-200">
                    {lane.name}
                  </div>
                  <div className="relative h-7 flex-1 rounded-md border border-slate-800 bg-slate-950">
                    {/* Presence IN/OUT backdrop strip */}
                    {lane.sessions.map((ss, idx) => {
                      const left = (ss.start_min / 1440) * 100;
                      const width = Math.max(0.4, ((ss.end_min - ss.start_min) / 1440) * 100);
                      return (
                        <div
                          key={`s-${idx}`}
                          style={{ left: `${left}%`, width: `${width}%` }}
                          className="absolute inset-y-0 bg-emerald-500/15"
                          title={`Session ${ss.in_label}–${ss.out_label}`}
                        />
                      );
                    })}
                    {/* Activity transition bars */}
                    {lane.segments.map((seg) => {
                      const left = (seg.start_min / 1440) * 100;
                      const width = Math.max(0.5, ((seg.end_min - seg.start_min) / 1440) * 100);
                      const col = activityColor(seg.activity);
                      return (
                        <button
                          key={seg.id}
                          type="button"
                          onMouseEnter={() =>
                            setActiveHover(
                              `${lane.name} · ${seg.activity} · ${seg.start_label}–${seg.end_label} (${fmtSec(seg.duration_seconds)})${seg.evidence ? ` · ${seg.evidence}` : ""}`
                            )
                          }
                          onMouseLeave={() => setActiveHover(null)}
                          style={{ left: `${left}%`, width: `${width}%`, backgroundColor: col }}
                          className="absolute top-1 bottom-1 rounded-sm opacity-90 transition hover:opacity-100 hover:ring-1 hover:ring-white"
                          title={`${seg.activity} ${seg.start_label}–${seg.end_label}`}
                        />
                      );
                    })}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Activity Donut + Door Traffic Flow */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
          <h2 className="text-sm font-bold text-white">
            Dynamic Activity Breakdown (Auto-Groups Any VLM Label)
          </h2>
          {donutSlices.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              No activity data in selected date range yet.
            </div>
          ) : (
            <div className="mt-4 flex flex-wrap items-center gap-6">
              <svg width="144" height="144" viewBox="0 0 144 144" className="shrink-0">
                <circle cx="72" cy="72" r="56" fill="none" stroke="#1e293b" strokeWidth="22" />
                {donutSlices.map((sl) => (
                  <circle
                    key={sl.activity}
                    cx="72"
                    cy="72"
                    r="56"
                    fill="none"
                    stroke={sl.color}
                    strokeWidth="22"
                    strokeDasharray={`${sl.dash} ${sl.circ}`}
                    strokeDashoffset={sl.offset}
                    transform="rotate(-90 72 72)"
                  />
                ))}
                <text x="72" y="69" textAnchor="middle" className="fill-white text-sm font-bold">
                  {fmtMins(overview?.summary.total_activity_minutes ?? 0)}
                </text>
                <text x="72" y="85" textAnchor="middle" className="fill-slate-400 text-[10px]">
                  total
                </text>
              </svg>
              <div className="min-w-[180px] flex-1 space-y-2">
                {donutSlices.map((sl) => (
                  <div key={sl.activity} className="flex items-center justify-between text-xs">
                    <span className="flex items-center gap-2 text-slate-200">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: sl.color }}
                      />
                      {sl.activity}
                    </span>
                    <span className="font-semibold text-slate-300">
                      {fmtMins(sl.minutes)} ({sl.percent}%)
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
          <h2 className="text-sm font-bold text-white">
            Main Door Traffic &amp; Phone Spikes by Hour (24h)
          </h2>
          <div className="mt-4 flex h-40 items-end gap-1">
            {Array.from({ length: 24 }, (_, h) => {
              const inC = overview?.hourly_door_in[h] ?? 0;
              const outC = overview?.hourly_door_out[h] ?? 0;
              const phM = overview?.hourly_phone_minutes[h] ?? 0;
              return (
                <div
                  key={h}
                  className="flex flex-1 flex-col items-center gap-1"
                  title={`${String(h).padStart(2, "0")}:00 — IN: ${inC}, OUT: ${outC}, Phone: ${phM.toFixed(1)}m`}
                >
                  <div className="flex h-32 w-full items-end justify-center gap-[1px]">
                    <div
                      className="w-1.5 rounded-t bg-emerald-500/85"
                      style={{ height: `${Math.max(inC > 0 ? 6 : 0, (inC / maxTraffic) * 100)}%` }}
                    />
                    <div
                      className="w-1.5 rounded-t bg-rose-400/80"
                      style={{ height: `${Math.max(outC > 0 ? 6 : 0, (outC / maxTraffic) * 100)}%` }}
                    />
                  </div>
                  <span className="text-[9px] text-slate-500">
                    {h % 3 === 0 ? String(h).padStart(2, "0") : ""}
                  </span>
                </div>
              );
            })}
          </div>
          <div className="mt-2 flex items-center gap-4 text-[11px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              Entries (IN)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-rose-400" />
              Exits (OUT)
            </span>
          </div>
        </div>
      </div>

      {/* Hour x Weekday Activity Density Matrix */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
        <h2 className="text-sm font-bold text-white">Peak Occupancy Matrix (Day × Hour)</h2>
        <div className="mt-3 overflow-x-auto">
          <div className="min-w-[640px] space-y-1">
            {WEEKDAYS.map((day, dIdx) => (
              <div key={day} className="flex items-center gap-1">
                <span className="w-9 text-[10px] font-medium text-slate-400">{day}</span>
                {(overview?.hourly_matrix[dIdx] || Array(24).fill(0)).map((val, h) => {
                  const alpha = val > 0 ? Math.min(0.95, 0.14 + (val / maxMatrixVal) * 0.81) : 0;
                  return (
                    <div
                      key={h}
                      title={`${day} ${String(h).padStart(2, "0")}:00 — ${val.toFixed(1)} person-mins`}
                      style={{
                        backgroundColor: alpha > 0 ? `rgba(99, 102, 241, ${alpha})` : "#0f172a",
                      }}
                      className="h-5 flex-1 rounded-sm border border-slate-800/70"
                    />
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Leaderboard */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-white">
            Focus &amp; Punctuality Leaderboard
          </h2>
          {overview && (
            <span className="text-[11px] text-slate-400">
              Formula: {overview.formula.description}
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-3">Employee</th>
                <th className="px-3 py-2">Dept</th>
                <th className="px-3 py-2">Days</th>
                <th className="px-3 py-2">Late</th>
                <th className="px-3 py-2">Present</th>
                <th className="px-3 py-2">Phone</th>
                <th className="px-3 py-2 text-right">Focus Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-slate-200">
              {!overview || overview.leaderboard.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No attendance records in this date range yet.
                  </td>
                </tr>
              ) : (
                overview.leaderboard.map((row) => (
                  <tr key={row.employee_id}>
                    <td className="py-2 pr-3 font-semibold text-white">{row.name}</td>
                    <td className="px-3 py-2 text-slate-400">{row.department}</td>
                    <td className="px-3 py-2">{row.days_present}</td>
                    <td className="px-3 py-2">
                      {row.late_days > 0 ? (
                        <span className="text-amber-300">
                          {row.late_days}d ({row.total_late_minutes}m)
                        </span>
                      ) : (
                        <span className="text-emerald-400">On Time</span>
                      )}
                    </td>
                    <td className="px-3 py-2">{fmtMins(row.total_present_minutes)}</td>
                    <td className="px-3 py-2 text-rose-300">
                      {fmtMins(row.total_phone_minutes)} ({row.phone_ratio_percent}%)
                    </td>
                    <td className="px-3 py-2 text-right">
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-bold ${
                          row.focus_score >= 85
                            ? "bg-emerald-500/20 text-emerald-300"
                            : row.focus_score >= 65
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {row.focus_score.toFixed(1)}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature #12: AI Self-Diagnostics & Accuracy Feedback */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-3">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            Face Enrollment Quality Audit
          </h2>
          {!diagnostics || diagnostics.enrollment_audit.length === 0 ? (
            <p className="text-xs text-slate-500">No employees enrolled yet.</p>
          ) : (
            <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
              {diagnostics.enrollment_audit.map((item) => (
                <div
                  key={item.employee_id}
                  className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-white">{item.name}</span>
                    <span
                      className={`flex items-center gap-1 font-bold ${
                        item.quality_score >= 80
                          ? "text-emerald-400"
                          : item.quality_score >= 55
                          ? "text-amber-300"
                          : "text-rose-400"
                      }`}
                    >
                      {item.quality_score >= 80 ? (
                        <CheckCircle2 className="h-3.5 w-3.5" />
                      ) : (
                        <AlertTriangle className="h-3.5 w-3.5" />
                      )}
                      {item.quality_score}/100 ({item.photo_count} photos)
                    </span>
                  </div>
                  {item.issues.length > 0 && (
                    <ul className="mt-1.5 space-y-0.5 text-[11px] text-amber-300/90">
                      {item.issues.map((iss, idx) => (
                        <li key={idx}>• {iss}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-3">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <Camera className="h-4 w-4 text-sky-400" />
            Camera Visual Health &amp; Feedback Log
          </h2>
          {diagnostics && diagnostics.camera_health.length > 0 && (
            <div className="space-y-2">
              {diagnostics.camera_health.map((ch) => (
                <div
                  key={ch.camera_id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-[11px]"
                >
                  <span className="font-semibold text-slate-200">{ch.name}</span>
                  <div className="flex flex-wrap items-center gap-2 text-slate-400">
                    <span>Light: {ch.brightness ?? 0}</span>
                    <span>• Glare: {ch.glare_pct ?? 0}%</span>
                    <span>• Sharpness: {ch.sharpness ?? 0}</span>
                    <span>• Reconnects: {ch.reconnect_count}</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="border-t border-slate-800 pt-3">
            <div className="mb-2 text-xs font-semibold text-slate-300">
              Recent &quot;Wrong Label?&quot; Corrections ({diagnostics?.feedback_total ?? 0})
            </div>
            {!diagnostics || diagnostics.recent_feedback.length === 0 ? (
              <p className="text-[11px] text-slate-500">
                Use &quot;Wrong label?&quot; on live person cards to track real-world model accuracy.
              </p>
            ) : (
              <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1 text-[11px]">
                {diagnostics.recent_feedback.map((fb) => (
                  <div
                    key={fb.id}
                    className="flex items-center justify-between rounded bg-slate-950/80 px-2.5 py-1.5 text-slate-300"
                  >
                    <span>
                      <strong>{fb.person_name}</strong>: {fb.predicted_activity} →{" "}
                      <span className="text-emerald-300">{fb.corrected_activity}</span>
                    </span>
                    <span className="text-[10px] text-slate-500">{fb.note}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
