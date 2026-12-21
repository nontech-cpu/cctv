import { useCallback, useEffect, useRef, useState } from "react";
import { api, WS_BASE_URL } from "../api";
import type { AlertEvent, Camera, CameraMonitorSummary, HardwareTelemetry, KPIStats, Zone } from "../types";
import { playAlertChime } from "../utils/sound";

const DEFAULT_KPIS: KPIStats = {
  total_hand_raises: 0,
  avg_response_time_seconds: null,
  slowest_response_time_seconds: null,
  active_alerts_count: 0,
  occupied_zones_count: 0,
  total_zones_count: 0,
  needs_cleaning_count: 0,
};

const DEFAULT_HARDWARE: HardwareTelemetry = {
  device_label: "Connecting...",
  backend: "offline",
  fps: 0,
  inference_latency_ms: 0,
  cpu_percent: 0,
  memory_percent: 0,
  gpu_memory_mb: null,
  gpu_utilization_percent: null,
  active_cameras: 0,
  staff_tracks_active: 0,
  imgsz: 640,
  threads_capped_to: 1,
  timestamp: null,
};

export interface ToastItem {
  id: string;
  title: string;
  message: string;
  severity: string;
}

export function useDashboardSocket(soundEnabled: boolean) {
  const [zones, setZones] = useState<Zone[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);
  const [kpis, setKpis] = useState<KPIStats>(DEFAULT_KPIS);
  const [hardware, setHardware] = useState<HardwareTelemetry>(DEFAULT_HARDWARE);
  const [connected, setConnected] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [attendanceVersion, setAttendanceVersion] = useState(0);
  const [cameraMonitors, setCameraMonitors] = useState<Record<number, CameraMonitorSummary>>({});
  const soundRef = useRef(soundEnabled);
  soundRef.current = soundEnabled;

  const refreshStatic = useCallback(async () => {
    try {
      const [cams, zs, al, k, hw] = await Promise.all([
        api.listCameras(),
        api.listZones(),
        api.listAlerts(),
        api.getKpis(),
        api.getHardware(),
      ]);
      setCameras(cams);
      setZones(zs);
      setAlerts(al);
      setKpis(k);
      setHardware(hw);
    } catch {
      // Backend might be restarting
    }
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  useEffect(() => {
    void refreshStatic();

    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;
    let closedByUser = false;

    const connect = () => {
      ws = new WebSocket(`${WS_BASE_URL}/ws/dashboard`);

      ws.onopen = () => {
        setConnected(true);
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data as string);
          if (msg.type === "initial_state") {
            setZones(msg.zones || []);
            setAlerts(msg.alerts || []);
            if (msg.kpis) setKpis(msg.kpis);
            if (msg.hardware) setHardware(msg.hardware);
            if (msg.camera_monitors && typeof msg.camera_monitors === "object") {
              const parsed: Record<number, CameraMonitorSummary> = {};
              for (const [k, v] of Object.entries(msg.camera_monitors)) {
                parsed[Number(k)] = v as CameraMonitorSummary;
              }
              setCameraMonitors(parsed);
            }
          } else if (msg.type === "camera_monitor_update") {
            if (msg.monitor && typeof msg.monitor.camera_id === "number") {
              const mon = msg.monitor as CameraMonitorSummary;
              setCameraMonitors((prev) => ({ ...prev, [mon.camera_id]: mon }));
            }
          } else if (msg.type === "hardware_update") {
            if (msg.hardware) setHardware(msg.hardware);
          } else if (msg.type === "config_updated") {
            void refreshStatic();
          } else if (msg.type === "state_update") {
            if (Array.isArray(msg.zones) && msg.zones.length > 0) {
              setZones((prev) => {
                const map = new Map(prev.map((z) => [z.id, z]));
                for (const updated of msg.zones as Zone[]) {
                  map.set(updated.id, updated);
                }
                return Array.from(map.values()).sort((a, b) => a.id - b.id);
              });
            }
            if (Array.isArray(msg.new_alerts) && msg.new_alerts.length > 0) {
              const incoming = (msg.new_alerts as AlertEvent[]).filter(
                (a) => a.event_type !== "CALLING_WAITER"
              );
              if (incoming.length === 0) return;
              setAlerts((prev) => {
                const existingIds = new Set(prev.map((a) => a.id));
                const fresh = incoming.filter((a) => !existingIds.has(a.id));
                return [...fresh, ...prev].slice(0, 60);
              });
              for (const al of incoming) {
                const toastId = `${al.id}-${Date.now()}`;
                setToasts((prev) => [
                  {
                    id: toastId,
                    title: `${al.zone_name} — ${al.event_type.replace(/_/g, " ")}`,
                    message: al.message,
                    severity: al.severity,
                  },
                  ...prev.slice(0, 4),
                ]);
                window.setTimeout(() => {
                  setToasts((prev) => prev.filter((t) => t.id !== toastId));
                }, 6000);
              }
              if (soundRef.current) {
                const urgent = incoming.some((a) => a.severity === "critical");
                playAlertChime(urgent);
              }
            }
            if (Array.isArray(msg.resolved_alerts) && msg.resolved_alerts.length > 0) {
              const resolvedMap = new Map(
                (msg.resolved_alerts as AlertEvent[]).map((a) => [a.id, a])
              );
              setAlerts((prev) =>
                prev.map((a) => resolvedMap.get(a.id) ?? a)
              );
            }
            if (msg.kpis) {
              setKpis(msg.kpis);
            }
            if (msg.attendance_updated) {
              setAttendanceVersion((v) => v + 1);
            }
          }
        } catch {
          // ignore malformed ws frame
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (!closedByUser) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();

    return () => {
      closedByUser = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, [refreshStatic]);

  return {
    zones,
    cameras,
    alerts,
    kpis,
    hardware,
    connected,
    toasts,
    attendanceVersion,
    cameraMonitors,
    dismissToast,
    refreshStatic,
  };
}
