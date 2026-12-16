import { useEffect, useState } from "react";
import {
  BellRing,
  CheckCircle2,
  Clock,
  Hand,
  Sparkles,
  Volume2,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type { Camera, Zone } from "../types";
import { playAlertChime } from "../utils/sound";

interface Props {
  zones: Zone[];
  cameras: Camera[];
  onRefresh: () => Promise<void>;
}

function formatWait(isoTime: string | null, nowMs: number): string {
  if (!isoTime) return "0s";
  const parsed = Date.parse(isoTime.endsWith("Z") ? isoTime : `${isoTime}Z`);
  if (Number.isNaN(parsed)) return "0s";
  const sec = Math.max(0, Math.floor((nowMs - parsed) / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

export function WaiterMobileView({ zones, cameras, onRefresh }: Props) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [busyId, setBusyId] = useState<number | null>(null);
  const [staffName, setStaffName] = useState("Waiter");

  useEffect(() => {
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);

  const cameraMap = new Map(cameras.map((c) => [c.id, c]));

  const actionableZones = zones
    .filter((z) =>
      ["CALLING_WAITER", "UNATTENDED_ALERT", "NEEDS_CLEANING"].includes(z.state)
    )
    .sort((a, b) => {
      const priority: Record<string, number> = {
        CALLING_WAITER: 0,
        UNATTENDED_ALERT: 1,
        NEEDS_CLEANING: 2,
      };
      return (priority[a.state] ?? 9) - (priority[b.state] ?? 9);
    });

  const handleAttend = async (zoneId: number, isFalseAlarm = false) => {
    setBusyId(zoneId);
    try {
      await api.attendZone(
        zoneId,
        staffName.trim() || "Waiter",
        isFalseAlarm
      );
      await onRefresh();
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="mx-auto max-w-lg space-y-4 pb-10">
      <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900 p-4">
        <div>
          <h2 className="text-base font-bold text-white">Waiter Mobile View</h2>
          <p className="text-xs text-slate-400">
            Tap &ldquo;Mark Attended&rdquo; to reset alerts &amp; log response time
          </p>
        </div>
        <button
          type="button"
          onClick={() => playAlertChime(true)}
          className="flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-3 py-2 text-xs font-medium text-indigo-300"
        >
          <Volume2 className="h-4 w-4" />
          Test Sound
        </button>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
        <label className="mb-1 block text-[11px] text-slate-400">
          Staff Name (for Response Time Log)
        </label>
        <input
          type="text"
          value={staffName}
          onChange={(e) => setStaffName(e.target.value)}
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
        />
      </div>

      {actionableZones.length === 0 ? (
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-10 text-center">
          <CheckCircle2 className="mx-auto h-12 w-12 text-emerald-400" />
          <h3 className="mt-3 text-lg font-semibold text-white">
            All Tables &amp; Desks Attended
          </h3>
          <p className="mt-1 text-sm text-slate-400">
            New hand-raise calls, unattended alerts, and cleaning requests will
            appear here immediately.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {actionableZones.map((zone) => {
            const cam = cameraMap.get(zone.camera_id);
            const isCalling = zone.state === "CALLING_WAITER";
            const isUnattended = zone.state === "UNATTENDED_ALERT";

            return (
              <div
                key={zone.id}
                className={`rounded-2xl border-2 p-4 shadow-lg ${
                  isCalling
                    ? "border-rose-500 bg-rose-950/35"
                    : isUnattended
                    ? "border-amber-500 bg-amber-950/30"
                    : "border-sky-500 bg-sky-950/30"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      {isCalling ? (
                        <Hand className="h-5 w-5 animate-bounce text-rose-400" />
                      ) : isUnattended ? (
                        <BellRing className="h-5 w-5 text-amber-400" />
                      ) : (
                        <Sparkles className="h-5 w-5 text-sky-400" />
                      )}
                      <h3 className="text-xl font-bold text-white">
                        {zone.name}
                      </h3>
                    </div>
                    <p className="mt-0.5 text-xs text-slate-300">
                      {cam ? `${cam.name} • ${cam.location}` : "Floor"}
                    </p>
                  </div>

                  <span
                    className={`rounded-full px-3 py-1 text-xs font-bold ${
                      isCalling
                        ? "bg-rose-600 text-white"
                        : isUnattended
                        ? "bg-amber-500 text-slate-950"
                        : "bg-sky-500 text-slate-950"
                    }`}
                  >
                    {isCalling
                      ? "CALLING WAITER"
                      : isUnattended
                      ? "UNATTENDED"
                      : "NEEDS CLEANING"}
                  </span>
                </div>

                <div className="mt-3 flex items-center justify-between text-sm text-slate-200">
                  <span className="flex items-center gap-1.5">
                    <Clock className="h-4 w-4 text-slate-400" />
                    Elapsed: <strong>{formatWait(zone.state_changed_at, nowMs)}</strong>
                  </span>
                  <span>
                    {zone.state === "NEEDS_CLEANING"
                      ? `${zone.dishware_count} dishware item(s)`
                      : `${zone.occupant_count} guest(s)`}
                  </span>
                </div>

                <div className="mt-4 flex gap-2">
                  <button
                    type="button"
                    disabled={busyId === zone.id}
                    onClick={() => void handleAttend(zone.id, false)}
                    className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-white py-3.5 text-base font-bold text-slate-950 shadow active:scale-[0.99] disabled:opacity-50"
                  >
                    <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                    {busyId === zone.id
                      ? "Updating..."
                      : zone.state === "NEEDS_CLEANING"
                      ? "Mark Cleaned"
                      : "Mark Attended"}
                  </button>
                  {isCalling && (
                    <button
                      type="button"
                      disabled={busyId === zone.id}
                      onClick={() => void handleAttend(zone.id, true)}
                      title="Flag as false alarm to refine action classifier"
                      className="flex items-center justify-center gap-1.5 rounded-xl border border-amber-400/50 bg-slate-900/90 px-4 py-3.5 text-sm font-bold text-amber-300 shadow hover:bg-slate-800 active:scale-[0.99] disabled:opacity-50"
                    >
                      <XCircle className="h-4 w-4 text-amber-400" />
                      False Alarm
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
