import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  BellRing,
  Cpu,
  LayoutGrid,
  PenTool,
  Settings,
  Users,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
} from "lucide-react";
import type { HardwareTelemetry } from "../types";

interface Props {
  hardware: HardwareTelemetry;
  connected: boolean;
  activeAlertsCount: number;
  soundEnabled: boolean;
  onToggleSound: () => void;
}

export function SystemHealthBar({
  hardware,
  connected,
  activeAlertsCount,
  soundEnabled,
  onToggleSound,
}: Props) {
  const isCuda = hardware.backend === "pytorch_cuda";
  const isOpenVino = hardware.backend === "openvino";
  const tierLabel = (hardware.hardware_tier || "").toUpperCase();
  const disconnectedCams = (hardware.camera_health || []).filter((c) => !c.connected);
  const firstCamRes = (hardware.camera_health || []).find((c) => c.capture_res)?.capture_res;

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap ${
      isActive
        ? "bg-indigo-600 text-white shadow-sm"
        : "text-slate-300 hover:text-white hover:bg-slate-800"
    }`;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-900/95 backdrop-blur">
      <div className="mx-auto max-w-7xl px-4 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Brand + Nav */}
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 font-bold text-white">
                V
              </div>
              <div>
                <div className="text-sm font-semibold leading-tight text-white">
                  VisionOps CCTV AI
                </div>
                <div className="text-[11px] text-slate-400">
                  100% RAM-Only Local Processing
                </div>
              </div>
            </div>

            <nav className="flex items-center gap-1 overflow-x-auto">
              <NavLink to="/" end className={navLinkClass}>
                <LayoutGrid className="h-4 w-4" />
                Floor Plan
              </NavLink>
              <NavLink to="/calibrate" className={navLinkClass}>
                <PenTool className="h-4 w-4" />
                Calibrator
              </NavLink>
              <NavLink to="/attendance" className={navLinkClass}>
                <Users className="h-4 w-4" />
                Attendance
              </NavLink>
              <NavLink to="/analytics" className={navLinkClass}>
                <BarChart3 className="h-4 w-4" />
                Analytics
              </NavLink>
              <NavLink to="/settings" className={navLinkClass}>
                <Settings className="h-4 w-4" />
                Rules &amp; Hardware
              </NavLink>
            </nav>
          </div>

          {/* System Health Metrics */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div
              className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
                isCuda
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : isOpenVino
                  ? "border-sky-500/40 bg-sky-500/10 text-sky-300"
                  : "border-slate-700 bg-slate-800 text-slate-300"
              }`}
              title="Active Hardware Inference Backend"
            >
              <Cpu className="h-3.5 w-3.5" />
              <span>{hardware.device_label}</span>
              {tierLabel && tierLabel !== "AUTO" && (
                <span className="rounded bg-slate-950/60 px-1.5 py-0.5 text-[10px] font-semibold">
                  {tierLabel.replace("_", " ")}
                </span>
              )}
            </div>

            {disconnectedCams.length > 0 && (
              <div
                className="flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2.5 py-1 text-rose-300"
                title={disconnectedCams.map((c) => `${c.name}: ${c.last_error || "Reconnecting"}`).join(" | ")}
              >
                <WifiOff className="h-3.5 w-3.5" />
                <span>{disconnectedCams.length} Cam Offline</span>
              </div>
            )}

            <div
              className="flex items-center gap-2 rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-slate-300"
              title={
                hardware.recommended_capture_res
                  ? `Recommended PC Cap: ${hardware.recommended_capture_res} @ ${hardware.recommended_fps ?? "-"} FPS`
                  : undefined
              }
            >
              <Activity className="h-3.5 w-3.5 text-indigo-400" />
              <span>{hardware.fps.toFixed(1)} FPS</span>
              <span className="text-slate-600">|</span>
              <span>{hardware.inference_latency_ms.toFixed(0)} ms</span>
              {firstCamRes && (
                <>
                  <span className="hidden md:inline text-slate-600">|</span>
                  <span className="hidden md:inline text-slate-400">{firstCamRes}</span>
                </>
              )}
              <span className="text-slate-600">|</span>
              <span>CPU {hardware.cpu_percent.toFixed(0)}%</span>
              <span className="text-slate-600">|</span>
              <span>RAM {hardware.memory_percent.toFixed(0)}%</span>
              {hardware.gpu_memory_mb !== null && (
                <>
                  <span className="text-slate-600">|</span>
                  <span>VRAM {hardware.gpu_memory_mb.toFixed(0)} MB</span>
                </>
              )}
            </div>

            <button
              type="button"
              onClick={onToggleSound}
              className={`flex items-center gap-1 rounded-full border px-2.5 py-1 transition-colors ${
                soundEnabled
                  ? "border-indigo-500/40 bg-indigo-500/10 text-indigo-300"
                  : "border-slate-700 bg-slate-800 text-slate-400"
              }`}
              title={soundEnabled ? "Mute audio alerts" : "Enable audio alerts"}
            >
              {soundEnabled ? (
                <Volume2 className="h-3.5 w-3.5" />
              ) : (
                <VolumeX className="h-3.5 w-3.5" />
              )}
              <span className="hidden sm:inline">
                {soundEnabled ? "Audio On" : "Muted"}
              </span>
            </button>

            <div
              className={`flex items-center gap-1 rounded-full border px-2.5 py-1 ${
                connected
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
              }`}
            >
              {connected ? (
                <Wifi className="h-3.5 w-3.5" />
              ) : (
                <WifiOff className="h-3.5 w-3.5" />
              )}
              <span>{connected ? "Live" : "Reconnecting"}</span>
            </div>

            {activeAlertsCount > 0 && (
              <div className="flex animate-pulse items-center gap-1 rounded-full bg-rose-600 px-2.5 py-1 font-semibold text-white">
                <BellRing className="h-3.5 w-3.5" />
                <span>{activeAlertsCount} Active</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
