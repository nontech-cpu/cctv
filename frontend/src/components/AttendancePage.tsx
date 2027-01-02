import { Fragment, useCallback, useEffect, useState } from "react";
import {
  Bell,
  BellOff,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Download,
  RefreshCw,
  Trash2,
  UserCheck,
  UserPlus,
  Users,
} from "lucide-react";
import { api } from "../api";
import type { AttendanceLog, Employee, EmployeeRole } from "../types";

interface Props {
  attendanceVersion: number;
}

function getLocalTodayStr(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function formatUtcToLocalTime(
  isoStr: string | null,
  includeSeconds = false
): string {
  if (!isoStr) return "—";
  const parsed = new Date(isoStr.endsWith("Z") ? isoStr : `${isoStr}Z`);
  if (Number.isNaN(parsed.getTime())) return "—";
  return parsed.toLocaleTimeString(
    [],
    includeSeconds
      ? { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }
      : { hour: "2-digit", minute: "2-digit", hour12: false }
  );
}

function parseUtcMs(isoStr: string | null): number | null {
  if (!isoStr) return null;
  const parsed = new Date(isoStr.endsWith("Z") ? isoStr : `${isoStr}Z`);
  const ms = parsed.getTime();
  return Number.isNaN(ms) ? null : ms;
}

function formatMinutes(mins: number): string {
  if (mins < 60) return `${mins.toFixed(0)}m`;
  const h = Math.floor(mins / 60);
  const m = Math.round(mins % 60);
  return `${h}h ${m}m`;
}

function fileToBase64DataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

export function AttendancePage({ attendanceVersion }: Props) {
  const [activeTab, setActiveTab] = useState<"register" | "team">("register");
  const [selectedDate, setSelectedDate] = useState(getLocalTodayStr);
  const [roleFilter, setRoleFilter] = useState<string>("all");

  const [employees, setEmployees] = useState<Employee[]>([]);
  const [logs, setLogs] = useState<AttendanceLog[]>([]);
  const [expandedIds, setExpandedIds] = useState<Record<number, boolean>>({});
  const [loading, setLoading] = useState(false);
  const [uploadingId, setUploadingId] = useState<number | null>(null);
  const [liveEnrollEmp, setLiveEnrollEmp] = useState<Employee | null>(null);
  const [liveFaces, setLiveFaces] = useState<
    Array<{ index: number; score: number; width_px: number; height_px: number; crop_b64: string }>
  >([]);
  const [liveEnrollLoading, setLiveEnrollLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Add Employee form state
  const [name, setName] = useState("");
  const [role, setRole] = useState<EmployeeRole>("employee");
  const [department, setDepartment] = useState("Office");
  const [shiftStart, setShiftStart] = useState("10:00");
  const [shiftEnd, setShiftEnd] = useState("19:00");
  const [graceMins, setGraceMins] = useState(15);
  const [notifyOwner, setNotifyOwner] = useState(true);
  const [creating, setCreating] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [emps, attLogs] = await Promise.all([
        api.listEmployees(),
        api.listAttendance(selectedDate, roleFilter),
      ]);
      setEmployees(emps);
      setLogs(attLogs);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to load attendance data."
      );
    } finally {
      setLoading(false);
    }
  }, [selectedDate, roleFilter]);

  useEffect(() => {
    void loadData();
  }, [loadData, attendanceVersion]);

  // Keep today's register live (Last Seen, Span, Inside) even between IN/OUT state transitions
  useEffect(() => {
    if (activeTab !== "register" || selectedDate !== getLocalTodayStr()) return;
    const timer = window.setInterval(() => {
      void loadData();
    }, 15000);
    return () => window.clearInterval(timer);
  }, [activeTab, selectedDate, loadData]);

  const handleRoleChange = (nextRole: EmployeeRole) => {
    setRole(nextRole);
    if (nextRole === "cleaning") {
      setDepartment("Housekeeping");
      setShiftStart("08:00");
      setShiftEnd("10:00");
      setGraceMins(15);
    } else if (nextRole === "manager") {
      setDepartment("Management");
      setShiftStart("09:30");
      setShiftEnd("18:30");
      setGraceMins(15);
    } else {
      setDepartment("Office");
      setShiftStart("10:00");
      setShiftEnd("19:00");
      setGraceMins(15);
    }
  };

  const handleCreateEmployee = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const created = await api.createEmployee({
        name: name.trim(),
        role,
        department: department.trim() || "Office",
        shift_start_time: shiftStart,
        shift_end_time: shiftEnd,
        grace_minutes: graceMins,
        notify_owner_on_arrival: notifyOwner,
        active: true,
      });
      setName("");
      setStatusMsg(
        `Added "${created.name}". Now upload 2-4 clear face photos on their card for accurate CCTV recognition.`
      );
      await loadData();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to add employee."
      );
    } finally {
      setCreating(false);
    }
  };

  const handleUploadPhotos = async (empId: number, files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploadingId(empId);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const selected = Array.from(files).slice(0, 5);
      const b64List = await Promise.all(selected.map(fileToBase64DataUrl));
      const res = await api.uploadEmployeePhotos(empId, b64List);
      const warnSuffix =
        res.similarity_warnings && res.similarity_warnings.length > 0
          ? ` ⚠️ ${res.similarity_warnings.join(" ")}`
          : "";
      setStatusMsg(
        `Enrolled ${res.added_count} face photo(s) for ${res.employee.name} (total ${res.employee.enrolled_photo_count} reference angle(s) synced live to Vision Engine).${warnSuffix}`
      );
      await loadData();
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Face enrollment failed. Upload a clearer front/angled photo."
      );
    } finally {
      setUploadingId(null);
    }
  };

  const handleOpenLiveCapture = async (emp: Employee) => {
    setLiveEnrollEmp(emp);
    setLiveFaces([]);
    setLiveEnrollLoading(true);
    setErrorMsg(null);
    try {
      const cams = await api.listCameras();
      const firstCam = cams.find((c) => c.enabled) || cams[0];
      if (!firstCam) {
        throw new Error("No camera configured yet.");
      }
      const res = await api.detectCameraFaces(firstCam.id);
      setLiveFaces(res.faces || []);
      if (!res.faces || res.faces.length === 0) {
        setErrorMsg("No faces detected in live CCTV frame right now. Ask employee to look toward camera and retry.");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to scan live camera for faces.");
    } finally {
      setLiveEnrollLoading(false);
    }
  };

  const handleEnrollLiveFace = async (cropB64: string) => {
    if (!liveEnrollEmp) return;
    setUploadingId(liveEnrollEmp.id);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.uploadEmployeePhotos(liveEnrollEmp.id, [cropB64]);
      const warnSuffix =
        res.similarity_warnings && res.similarity_warnings.length > 0
          ? ` ⚠️ ${res.similarity_warnings.join(" ")}`
          : "";
      setStatusMsg(
        `Enrolled live CCTV face for ${res.employee.name} (total ${res.employee.enrolled_photo_count} angle(s) synced).${warnSuffix}`
      );
      setLiveEnrollEmp(null);
      setLiveFaces([]);
      await loadData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Live CCTV enrollment failed.");
    } finally {
      setUploadingId(null);
    }
  };

  const handleToggleNotifyOwner = async (emp: Employee) => {
    try {
      await api.updateEmployee(emp.id, {
        notify_owner_on_arrival: !emp.notify_owner_on_arrival,
      });
      await loadData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to update alert setting.");
    }
  };

  const handleDeleteEmployee = async (emp: Employee) => {
    try {
      await api.deleteEmployee(emp.id);
      setStatusMsg(`Removed ${emp.name} from attendance directory.`);
      await loadData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to delete employee.");
    }
  };

  const handleDeleteAttendanceLog = async (row: AttendanceLog) => {
    if (!window.confirm(`Remove mistaken attendance record for ${row.employee_name} on ${row.date_str}?`)) {
      return;
    }
    try {
      await api.deleteAttendanceLog(row.id);
      setStatusMsg(`Removed attendance record for ${row.employee_name} (${row.date_str}).`);
      await loadData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to remove attendance record.");
    }
  };

  const insideCount = logs.filter((l) => l.is_currently_present).length;
  const onTimeCount = logs.filter((l) => l.status !== "LATE").length;
  const lateCount = logs.filter((l) => l.status === "LATE").length;
  const cleaningToday = logs.filter((l) => l.employee_role === "cleaning").length;

  return (
    <div className="space-y-6">
      {/* Header & Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">
            Office &amp; Cleaning Attendance
          </h1>
          <p className="text-xs text-slate-400">
            Face recognition (InsightFace SCRFD + ArcFace 512-D) + BoT-SORT OSNet-AIN 360° Re-ID tracks arrival, shift punctuality, and automatic exit times.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs">
          <button
            type="button"
            onClick={() => setActiveTab("register")}
            className={`flex items-center gap-1.5 rounded-lg px-3.5 py-2 font-semibold transition-colors ${
              activeTab === "register"
                ? "bg-indigo-600 text-white"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Clock className="h-4 w-4" />
            Daily Register ({logs.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("team")}
            className={`flex items-center gap-1.5 rounded-lg px-3.5 py-2 font-semibold transition-colors ${
              activeTab === "team"
                ? "bg-indigo-600 text-white"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Users className="h-4 w-4" />
            Team &amp; Photos ({employees.length})
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3.5">
          <div className="text-xs text-slate-400">Enrolled Team</div>
          <div className="mt-1 text-2xl font-bold text-white">
            {employees.filter((e) => e.enrolled_photo_count > 0).length}
            <span className="text-sm font-normal text-slate-500">
              {" "}
              / {employees.length}
            </span>
          </div>
        </div>
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5">
          <div className="text-xs text-emerald-300">Currently Inside</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400">
            {insideCount}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3.5">
          <div className="text-xs text-slate-400">On Time / Early</div>
          <div className="mt-1 text-2xl font-bold text-sky-400">
            {onTimeCount}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3.5">
          <div className="text-xs text-slate-400">Late Arrivals</div>
          <div className="mt-1 text-2xl font-bold text-amber-400">
            {lateCount}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3.5">
          <div className="text-xs text-slate-400">Cleaning Logged</div>
          <div className="mt-1 text-2xl font-bold text-indigo-400">
            {cleaningToday}
          </div>
        </div>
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

      {activeTab === "register" ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="date"
                value={selectedDate}
                onChange={(e) => setSelectedDate(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
              />
              <select
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
              >
                <option value="all">All Roles</option>
                <option value="employee">Office Staff (10:00)</option>
                <option value="cleaning">Cleaning Staff (08:00)</option>
                <option value="manager">Managers</option>
              </select>
            </div>

            <div className="flex items-center gap-2">
              {logs.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    const allOpen = logs.every((r) => Boolean(expandedIds[r.id]));
                    const next: Record<number, boolean> = {};
                    if (!allOpen) {
                      for (const r of logs) next[r.id] = true;
                    }
                    setExpandedIds(next);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  {logs.every((r) => Boolean(expandedIds[r.id]))
                    ? "Collapse All"
                    : "Expand All Sessions"}
                </button>
              )}
              <button
                type="button"
                onClick={() => void loadData()}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                />
                Refresh
              </button>
              <a
                href={api.getAttendanceCsvUrl(selectedDate, roleFilter)}
                className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </a>
            </div>
          </div>

          {logs.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-700 bg-slate-950/60 p-10 text-center">
              <UserCheck className="mx-auto h-9 w-9 text-slate-500" />
              <p className="mt-2 text-sm font-medium text-slate-300">
                No attendance entries recorded for {selectedDate}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Enroll employee &amp; cleaning photos under{" "}
                <button
                  type="button"
                  onClick={() => setActiveTab("team")}
                  className="text-indigo-400 underline"
                >
                  Team &amp; Photos
                </button>{" "}
                to start automatic CCTV tracking and Owner arrival alerts.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2.5 pr-3 font-semibold">Person (IN/OUT Log)</th>
                    <th className="py-2.5 px-3 font-semibold">Role &amp; Shift</th>
                    <th className="py-2.5 px-3 font-semibold">First In</th>
                    <th className="py-2.5 px-3 font-semibold">Presence / Last Out</th>
                    <th className="py-2.5 px-3 font-semibold">Last Seen</th>
                    <th className="py-2.5 px-3 font-semibold">Office Span &amp; Active</th>
                    <th className="py-2.5 px-3 font-semibold">Status</th>
                    <th className="py-2.5 pl-3 text-right font-semibold">Match</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {logs.map((row) => {
                    const isExpanded = Boolean(expandedIds[row.id]);
                    const sessions = row.sessions || [];
                    return (
                      <Fragment key={row.id}>
                        <tr
                          onClick={() =>
                            setExpandedIds((prev) => ({
                              ...prev,
                              [row.id]: !prev[row.id],
                            }))
                          }
                          className="cursor-pointer transition-colors hover:bg-slate-800/40 align-middle"
                        >
                          <td className="py-3 pr-3">
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                aria-label={`Toggle IN/OUT timeline for ${row.employee_name}`}
                                aria-expanded={isExpanded}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setExpandedIds((prev) => ({
                                    ...prev,
                                    [row.id]: !prev[row.id],
                                  }));
                                }}
                                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-slate-700 bg-slate-800/80 text-slate-300 hover:border-indigo-500 hover:text-white"
                              >
                                {isExpanded ? (
                                  <ChevronDown className="h-3.5 w-3.5" />
                                ) : (
                                  <ChevronRight className="h-3.5 w-3.5" />
                                )}
                              </button>
                              <div>
                                <div className="font-semibold text-white">
                                  {row.employee_name}
                                </div>
                                <div className="text-[11px] text-slate-400">
                                  {row.department} •{" "}
                                  <span className="text-indigo-300">
                                    {row.visit_count} IN/OUT
                                  </span>
                                  {row.total_break_minutes > 0
                                    ? ` • ${formatMinutes(row.total_break_minutes)} break`
                                    : ""}
                                </div>
                              </div>
                            </div>
                          </td>
                          <td className="py-3 px-3">
                            <span
                              className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                                row.employee_role === "cleaning"
                                  ? "bg-sky-500/20 text-sky-300"
                                  : "bg-indigo-500/20 text-indigo-300"
                              }`}
                            >
                              {row.employee_role}
                            </span>
                            <div className="mt-0.5 text-[11px] text-slate-500">
                              Shift {row.shift_start_time}–{row.shift_end_time || "19:00"}
                            </div>
                          </td>
                          <td className="py-3 px-3 font-medium text-emerald-300">
                            {formatUtcToLocalTime(row.first_seen_at)}
                          </td>
                          <td className="py-3 px-3">
                                {row.is_currently_present ? (
                              <div>
                                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                                  Inside Now
                                </span>
                                {row.current_activity && (
                                  <div className="mt-1">
                                    <span className="inline-block rounded bg-sky-500/15 border border-sky-500/30 px-1.5 py-0.5 text-[10px] font-medium text-sky-300">
                                      {row.current_activity}
                                    </span>
                                  </div>
                                )}
                                {row.last_completed_out_at && (
                                  <div className="mt-0.5 text-[11px] text-amber-300/90">
                                    Last Out {formatUtcToLocalTime(row.last_completed_out_at)}
                                  </div>
                                )}
                              </div>
                            ) : (
                              <span className="font-medium text-amber-300">
                                Out {formatUtcToLocalTime(row.exit_at || row.last_completed_out_at || row.last_seen_at)}
                              </span>
                            )}
                          </td>
                          <td className="py-3 px-3 font-medium text-sky-300">
                            {formatUtcToLocalTime(row.last_seen_at)}
                          </td>
                          <td className="py-3 px-3 text-slate-200">
                            <div className="font-semibold">
                              Span {formatMinutes(row.total_span_minutes || row.total_present_minutes)}
                            </div>
                            <div className="mt-0.5 text-[11px] text-slate-400">
                              Inside {formatMinutes(row.total_present_minutes)}
                              {row.total_break_minutes > 0
                                ? ` • Break ${formatMinutes(row.total_break_minutes)}`
                                : ""}
                            </div>
                          </td>
                          <td className="py-3 px-3">
                            <div className="flex flex-wrap items-center gap-1">
                              <span
                                className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                                  row.status === "LATE"
                                    ? "bg-amber-500/20 text-amber-300"
                                    : row.status === "EARLY"
                                    ? "bg-sky-500/20 text-sky-300"
                                    : "bg-emerald-500/20 text-emerald-300"
                                }`}
                              >
                                {row.status === "LATE"
                                  ? `LATE (+${row.late_minutes}m)`
                                  : row.status.replace("_", " ")}
                              </span>
                              {row.overtime_minutes > 0 && (
                                <span className="rounded-full bg-violet-500/20 px-2 py-0.5 text-[10px] font-semibold text-violet-300">
                                  +OT {row.overtime_minutes}m
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="py-3 pl-3 text-right font-mono text-slate-400">
                            <div className="inline-flex items-center justify-end gap-2">
                              <span>{(row.match_confidence * 100).toFixed(0)}%</span>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void handleDeleteAttendanceLog(row);
                                }}
                                className="rounded p-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-400"
                                title={`Remove mistaken attendance for ${row.employee_name}`}
                                aria-label={`Delete attendance for ${row.employee_name}`}
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr className="bg-slate-950/75">
                            <td colSpan={8} className="px-4 py-3">
                              <div className="rounded-lg border border-slate-800 bg-slate-900/90 p-3 space-y-2.5">
                                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2 text-[11px]">
                                  <div className="font-semibold text-slate-200">
                                    {row.employee_name} — Daily IN / OUT &amp; Break Log
                                  </div>
                                  <div className="flex flex-wrap items-center gap-3 text-slate-400">
                                    <span>
                                      First Seen:{" "}
                                      <strong className="text-emerald-300">
                                        {formatUtcToLocalTime(row.first_seen_at, true)}
                                      </strong>
                                    </span>
                                    <span>
                                      Last Seen:{" "}
                                      <strong className="text-sky-300">
                                        {formatUtcToLocalTime(row.last_seen_at, true)}
                                      </strong>
                                    </span>
                                    <span>
                                      Total Span:{" "}
                                      <strong className="text-white">
                                        {formatMinutes(row.total_span_minutes || row.total_present_minutes)}
                                      </strong>
                                    </span>
                                  </div>
                                </div>

                                <div className="space-y-1.5">
                                  {sessions.map((sess, idx) => {
                                    const nextSess =
                                      idx + 1 < sessions.length ? sessions[idx + 1] : null;
                                    const outMs = parseUtcMs(sess.out_at);
                                    const nextInMs = nextSess
                                      ? parseUtcMs(nextSess.in_at)
                                      : null;
                                    const gapMins =
                                      outMs !== null && nextInMs !== null
                                        ? Math.max(0, (nextInMs - outMs) / 60000)
                                        : null;

                                    return (
                                      <Fragment key={`${row.id}-sess-${sess.id}-${idx}`}>
                                        <div className="grid grid-cols-2 gap-2 rounded-md border border-slate-800/90 bg-slate-950/70 px-3 py-2 text-[11px] sm:grid-cols-5">
                                          <div className="font-semibold text-slate-300">
                                            Session #{idx + 1}
                                          </div>
                                          <div>
                                            <span className="text-slate-500">IN: </span>
                                            <span className="font-medium text-emerald-300">
                                              {formatUtcToLocalTime(sess.in_at, true)}
                                            </span>
                                          </div>
                                          <div>
                                            <span className="text-slate-500">OUT: </span>
                                            {sess.is_active || !sess.out_at ? (
                                              <span className="font-semibold text-emerald-400">
                                                Inside Now
                                              </span>
                                            ) : (
                                              <span className="font-medium text-amber-300">
                                                {formatUtcToLocalTime(sess.out_at, true)}
                                              </span>
                                            )}
                                          </div>
                                          <div className="text-slate-300">
                                            Inside:{" "}
                                            <span className="font-semibold text-white">
                                              {formatMinutes(sess.duration_minutes)}
                                            </span>
                                          </div>
                                          <div className="text-right text-slate-400">
                                            {sess.camera_name || `Camera #${sess.camera_id}`}
                                          </div>
                                        </div>

                                        {gapMins !== null && (
                                          <div className="flex items-center justify-between rounded border border-dashed border-amber-500/30 bg-amber-950/20 px-3 py-1 text-[11px] text-amber-300">
                                            <span>
                                              Stepped Outside (Break #{idx + 1}):{" "}
                                              {formatUtcToLocalTime(sess.out_at, true)} →{" "}
                                              {formatUtcToLocalTime(nextSess!.in_at, true)}
                                            </span>
                                            <span className="font-semibold">
                                              {formatMinutes(gapMins)} outside
                                            </span>
                                          </div>
                                        )}
                                      </Fragment>
                                    );
                                  })}
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Add Team Member Form */}
          <form
            onSubmit={(e) => void handleCreateEmployee(e)}
            className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-4 h-fit"
          >
            <div className="flex items-center gap-2">
              <UserPlus className="h-4 w-4 text-indigo-400" />
              <h2 className="text-sm font-semibold text-white">
                Add Team / Cleaning Member
              </h2>
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-300">
                Full Name
              </label>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Rahul Sharma / Ramesh"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-slate-300">
                  Role Preset
                </label>
                <select
                  value={role}
                  onChange={(e) =>
                    handleRoleChange(e.target.value as EmployeeRole)
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                >
                  <option value="employee">Office Staff (10:00)</option>
                  <option value="cleaning">Cleaning Staff (08:00)</option>
                  <option value="manager">Manager (09:30)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-300">
                  Department
                </label>
                <input
                  type="text"
                  value={department}
                  onChange={(e) => setDepartment(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="mb-1 block text-xs text-slate-300">
                  Shift Start
                </label>
                <input
                  type="time"
                  value={shiftStart}
                  onChange={(e) => setShiftStart(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-300">
                  Shift End
                </label>
                <input
                  type="time"
                  value={shiftEnd}
                  onChange={(e) => setShiftEnd(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-300">
                  Grace (m)
                </label>
                <input
                  type="number"
                  min={0}
                  max={120}
                  value={graceMins}
                  onChange={(e) => setGraceMins(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <label className="flex items-start gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 cursor-pointer">
              <input
                type="checkbox"
                checked={notifyOwner}
                onChange={(e) => setNotifyOwner(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-900 text-indigo-600"
              />
              <div>
                <span className="block text-xs font-medium text-white">
                  Alert Owner on Arrival
                </span>
                <span className="block text-[11px] text-slate-500">
                  Fires live toast + sound ("{name || "Person"} has reached office")
                </span>
              </div>
            </label>

            <button
              type="submit"
              disabled={creating || !name.trim()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <UserPlus className="h-4 w-4" />
              {creating ? "Creating..." : "Add Member"}
            </button>
          </form>

          {/* Enrolled Team Cards */}
          <div className="space-y-3 lg:col-span-2">
            {employees.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/50 p-10 text-center text-sm text-slate-400">
                No team members added yet. Create your Office Team (10:00) and Cleaning Staff (08:00) on the left, then upload 2-4 face photos each.
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {employees.map((emp) => (
                  <div
                    key={emp.id}
                    className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-3"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2">
                          <h3 className="font-semibold text-white">
                            {emp.name}
                          </h3>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                              emp.role === "cleaning"
                                ? "bg-sky-500/20 text-sky-300"
                                : "bg-indigo-500/20 text-indigo-300"
                            }`}
                          >
                            {emp.role}
                          </span>
                        </div>
                        <p className="mt-0.5 text-xs text-slate-400">
                          {emp.department} • Shift {emp.shift_start_time}–
                          {emp.shift_end_time} ({emp.grace_minutes}m grace)
                        </p>
                      </div>

                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => void handleToggleNotifyOwner(emp)}
                          title={
                            emp.notify_owner_on_arrival
                              ? "Owner arrival alert ON"
                              : "Owner arrival alert OFF"
                          }
                          className={`rounded-lg p-1.5 ${
                            emp.notify_owner_on_arrival
                              ? "bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                              : "bg-slate-800 text-slate-500 hover:text-slate-300"
                          }`}
                        >
                          {emp.notify_owner_on_arrival ? (
                            <Bell className="h-4 w-4" />
                          ) : (
                            <BellOff className="h-4 w-4" />
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDeleteEmployee(emp)}
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-500/20 hover:text-rose-400"
                          title="Delete member"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </div>

                    {/* Face Photos Gallery */}
                    <div className="flex flex-wrap items-center gap-2">
                      {emp.photo_thumbnails.map((thumbB64, idx) => (
                        <img
                          key={idx}
                          src={`data:image/jpeg;base64,${thumbB64}`}
                          alt={`${emp.name} ref ${idx + 1}`}
                          className="h-12 w-12 rounded-lg border border-slate-700 object-cover"
                        />
                      ))}

                      <label className="flex h-12 cursor-pointer items-center gap-1.5 rounded-lg border border-dashed border-indigo-500/50 bg-indigo-500/10 px-3 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20">
                        <Camera className="h-4 w-4" />
                        {uploadingId === emp.id
                          ? "Processing..."
                          : "Upload Face Photos"}
                        <input
                          type="file"
                          accept="image/*"
                          multiple
                          disabled={uploadingId === emp.id}
                          onChange={(e) => {
                            void handleUploadPhotos(emp.id, e.target.files);
                            e.target.value = "";
                          }}
                          className="hidden"
                        />
                      </label>
                      <button
                        type="button"
                        disabled={uploadingId === emp.id}
                        onClick={() => void handleOpenLiveCapture(emp)}
                        className="flex h-12 items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
                        title="Capture real overhead CCTV face angle directly from camera"
                      >
                        <Camera className="h-4 w-4" />
                        Capture Live CCTV
                      </button>
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-slate-500">
                      <span className="flex items-center gap-1">
                        {emp.enrolled_photo_count > 0 ? (
                          <>
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                            <span className="text-emerald-300">
                              {emp.enrolled_photo_count} angle(s) ready for live CCTV
                            </span>
                          </>
                        ) : (
                          <span className="text-amber-300">
                            Upload 2–4 photos (front + CCTV angle) to enable recognition
                          </span>
                        )}
                      </span>
                      {emp.enrolled_photo_count > 0 && (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.clearEmployeePhotos(emp.id);
                            await loadData();
                          }}
                          className="text-slate-400 hover:text-rose-400"
                        >
                          Clear Photos
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {liveEnrollEmp && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white">
                  Capture Live CCTV Face — {liveEnrollEmp.name}
                </h3>
                <p className="text-xs text-slate-400">
                  Click the matching overhead CCTV face below to eliminate selfie-vs-CCTV angle mismatch.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  setLiveEnrollEmp(null);
                  setLiveFaces([]);
                }}
                className="rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
              >
                Close
              </button>
            </div>
            {liveEnrollLoading ? (
              <div className="py-8 text-center text-xs text-slate-400">
                Scanning live CCTV frame for faces...
              </div>
            ) : liveFaces.length === 0 ? (
              <div className="py-6 text-center space-y-3">
                <p className="text-xs text-amber-300">
                  No faces detected right now. Ask {liveEnrollEmp.name} to look toward the camera.
                </p>
                <button
                  type="button"
                  onClick={() => void handleOpenLiveCapture(liveEnrollEmp)}
                  className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500"
                >
                  Rescan Live Frame
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-3">
                {liveFaces.map((f) => (
                  <button
                    key={f.index}
                    type="button"
                    disabled={uploadingId === liveEnrollEmp.id}
                    onClick={() => void handleEnrollLiveFace(f.crop_b64)}
                    className="group flex flex-col items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 p-2 hover:border-emerald-400"
                  >
                    <img
                      src={f.crop_b64}
                      alt={`Detected face ${f.index + 1}`}
                      className="h-24 w-24 rounded-lg object-cover"
                    />
                    <span className="text-[10px] text-emerald-300 group-hover:text-emerald-200">
                      Enroll ({f.width_px}px · {Math.round(f.score * 100)}%)
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
