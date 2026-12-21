import { useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { BellRing, X } from "lucide-react";
import { AttendancePage } from "./components/AttendancePage";
import { FloorPlanDashboard } from "./components/FloorPlanDashboard";
import { SettingsPanel } from "./components/SettingsPanel";
import { SystemHealthBar } from "./components/SystemHealthBar";
import { VirtualTryOnPage } from "./components/VirtualTryOnPage";
import { WaiterMobileView } from "./components/WaiterMobileView";
import { ZoneCalibrator } from "./components/ZoneCalibrator";
import { useDashboardSocket } from "./hooks/useDashboardSocket";

function AppShell() {
  const [soundEnabled, setSoundEnabled] = useState(true);
  const {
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
  } = useDashboardSocket(soundEnabled);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <SystemHealthBar
        hardware={hardware}
        connected={connected}
        activeAlertsCount={kpis.active_alerts_count}
        soundEnabled={soundEnabled}
        onToggleSound={() => setSoundEnabled((v) => !v)}
      />

      <main className="mx-auto max-w-7xl px-4 py-6">
        <Routes>
          <Route
            path="/"
            element={
              <FloorPlanDashboard
                zones={zones}
                cameras={cameras}
                alerts={alerts}
                kpis={kpis}
                hardware={hardware}
                cameraMonitors={cameraMonitors}
                onRefresh={refreshStatic}
              />
            }
          />
          <Route
            path="/calibrate"
            element={
              <ZoneCalibrator
                cameras={cameras}
                zones={zones}
                onRefresh={refreshStatic}
              />
            }
          />
          <Route
            path="/attendance"
            element={<AttendancePage attendanceVersion={attendanceVersion} />}
          />
          <Route
            path="/settings"
            element={
              <SettingsPanel cameras={cameras} hardware={hardware} onRefresh={refreshStatic} />
            }
          />
          <Route
            path="/waiter"
            element={
              <WaiterMobileView
                zones={zones}
                cameras={cameras}
                onRefresh={refreshStatic}
              />
            }
          />
          <Route path="/try-on" element={<VirtualTryOnPage />} />
        </Routes>
      </main>

      {/* Live Toast Overlay */}
      {toasts.length > 0 && (
        <div className="fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
          {toasts.map((t) => (
            <div
              key={t.id}
              className={`flex items-start gap-2.5 rounded-xl border p-3.5 shadow-2xl backdrop-blur ${
                t.severity === "critical"
                  ? "border-rose-500 bg-rose-950/95 text-rose-100"
                  : "border-amber-500 bg-amber-950/95 text-amber-100"
              }`}
            >
              <BellRing className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-bold">{t.title}</div>
                <div className="mt-0.5 text-xs opacity-90">{t.message}</div>
              </div>
              <button
                type="button"
                onClick={() => dismissToast(t.id)}
                className="rounded p-0.5 opacity-70 hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}
