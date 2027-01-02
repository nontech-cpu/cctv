import type {
  AIDiagnosticsResponse,
  AlertEvent,
  AnalyticsOverviewResponse,
  AttendanceLog,
  AutoDetectMode,
  AutoDetectResponse,
  Camera,
  CameraMonitorSummary,
  DetectedLiveFacesResponse,
  Employee,
  EmployeePhotoUploadOut,
  EmployeeRole,
  EmployeeTimelineResponse,
  HardwareTelemetry,
  KPIStats,
  MagicSnapResponse,
  RetrainActionResponse,
  ShiftSummaryPreviewResponse,
  SpatialHeatmapResponse,
  SystemSettings,
  ZoneAuditResponse,
  TryOnCatalogFilters,
  TryOnCatalogItem,
  TryOnConfig,
  TryOnGpuHealth,
  TryOnSession,
  TryOnSourceMode,
  TryOnStore,
  TryOnUploadedAsset,
  UserPhotoType,
  GarmentReferenceImage,
  Zone,
  ZoneType,
} from "./types";

function isLocalhostUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1";
  } catch {
    return url.includes("://localhost") || url.includes("://127.0.0.1");
  }
}

function resolveDefaultApiBaseUrl(): string {
  const envUrl = (import.meta.env.VITE_API_URL as string | undefined)
    ?.trim()
    .replace(/\/+$/, "");
  if (typeof window !== "undefined" && window.location.hostname) {
    const browserHost = window.location.hostname;
    const isRemoteBrowser =
      browserHost !== "localhost" && browserHost !== "127.0.0.1";
    // Follow the Office PC / Tailscale IP automatically when opened from another device.
    if (!envUrl || (isRemoteBrowser && isLocalhostUrl(envUrl))) {
      const protocol = window.location.protocol === "https:" ? "https:" : "http:";
      return `${protocol}//${browserHost}:8000`;
    }
  }
  return envUrl || "http://localhost:8000";
}

function resolveDefaultWsBaseUrl(apiBase: string): string {
  const envWs = (import.meta.env.VITE_WS_URL as string | undefined)
    ?.trim()
    .replace(/\/+$/, "");
  if (typeof window !== "undefined" && window.location.hostname) {
    const browserHost = window.location.hostname;
    const isRemoteBrowser =
      browserHost !== "localhost" && browserHost !== "127.0.0.1";
    if (envWs && !(isRemoteBrowser && isLocalhostUrl(envWs))) {
      return envWs;
    }
    return apiBase.replace(/^http/, "ws");
  }
  return envWs || apiBase.replace(/^http/, "ws");
}

export const API_BASE_URL = resolveDefaultApiBaseUrl();

export const WS_BASE_URL = resolveDefaultWsBaseUrl(API_BASE_URL);

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
    });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    if (/failed to fetch|networkerror|load failed/i.test(raw)) {
      throw new Error(
        `Backend unreachable (${API_BASE_URL}${path}). Start VisionOps server with start_office_server.bat and refresh.`
      );
    }
    throw err;
  }
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try {
      const parsed = JSON.parse(text);
      msg = parsed.detail || parsed.message || text;
    } catch {
      // ignore
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export const api = {
  getSettings: () => request<SystemSettings>("/api/settings"),
  updateSettings: (data: Partial<SystemSettings>) =>
    request<SystemSettings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(data),
    }),
  applyHardwarePreset: (force = true) =>
    request<SystemSettings>("/api/hardware/apply-preset", {
      method: "POST",
      body: JSON.stringify({ force }),
    }),
  sendTestTelegram: (data?: { bot_token?: string; chat_id?: string }) =>
    request<{ ok: boolean; detail: string }>("/api/settings/telegram-test", {
      method: "POST",
      body: JSON.stringify(data || {}),
    }),
  previewShiftSummaries: (sendNow = false) =>
    request<ShiftSummaryPreviewResponse>(
      `/api/settings/telegram-send-shift-summaries?send_now=${sendNow ? "true" : "false"}`,
      { method: "POST" }
    ),
  detectTelegramChat: (data?: { bot_token?: string }) =>
    request<{
      ok: boolean;
      detail: string;
      bot_username: string;
      chats: Array<{ id: string; title: string; type: string }>;
    }>("/api/settings/telegram-detect-chat", {
      method: "POST",
      body: JSON.stringify(data || {}),
    }),

  listCameras: () => request<Camera[]>("/api/cameras"),
  getCameraMonitor: (cameraId: number) =>
    request<CameraMonitorSummary>(`/api/cameras/${cameraId}/monitor`),
  createCamera: (data: {
    name: string;
    source: string;
    location: string;
    enabled: boolean;
  }) =>
    request<Camera>("/api/cameras", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  updateCamera: (id: number, data: Partial<Camera>) =>
    request<Camera>(`/api/cameras/${id}`, {
      method: "PUT",
      body: JSON.stringify(data),
    }),
  deleteCamera: (id: number) =>
    request<void>(`/api/cameras/${id}`, { method: "DELETE" }),

  getSnapshotUrl: (cameraId: number) =>
    `${API_BASE_URL}/api/cameras/${cameraId}/snapshot?t=${Date.now()}`,

  getLiveStreamUrl: (cameraId: number, overlay = false, streamKey: number = Date.now()) =>
    `${API_BASE_URL}/api/cameras/${cameraId}/live?overlay=${overlay ? "true" : "false"}&t=${streamKey}`,

  getLiveStatus: () =>
    request<{
      active_live_viewers: Record<string, number>;
      frame_seqs?: Record<string, number>;
      frame_age_seconds?: Record<string, number>;
      vision_connected?: boolean;
    }>("/api/cameras/live-status"),

  autoDetectZones: (cameraId: number, mode: AutoDetectMode) =>
    request<AutoDetectResponse>(`/api/cameras/${cameraId}/auto-detect`, {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),

  magicSnapZone: (
    cameraId: number,
    x: number,
    y: number,
    mode: AutoDetectMode
  ) =>
    request<MagicSnapResponse>(`/api/cameras/${cameraId}/magic-snap`, {
      method: "POST",
      body: JSON.stringify({ x, y, mode }),
    }),

  listZones: (cameraId?: number) =>
    request<Zone[]>(
      cameraId !== undefined ? `/api/zones?camera_id=${cameraId}` : "/api/zones"
    ),
  createZone: (data: {
    camera_id: number;
    name: string;
    zone_type: ZoneType;
    points: [number, number][];
  }) =>
    request<Zone>("/api/zones", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  createZonesBatch: (
    zones: {
      camera_id: number;
      name: string;
      zone_type: ZoneType;
      points: [number, number][];
    }[]
  ) =>
    request<Zone[]>("/api/zones/batch", {
      method: "POST",
      body: JSON.stringify({ zones }),
    }),
  updateZone: (
    id: number,
    data: {
      name?: string;
      zone_type?: ZoneType;
      points?: [number, number][];
    }
  ) =>
    request<Zone>(`/api/zones/${id}`, {
      method: "PUT",
      body: JSON.stringify(data),
    }),
  deleteZone: (id: number) =>
    request<void>(`/api/zones/${id}`, { method: "DELETE" }),
  attendZone: (id: number, resolvedBy = "Waiter", isFalseAlarm = false) =>
    request<Zone>(`/api/zones/${id}/attend`, {
      method: "POST",
      body: JSON.stringify({
        resolved_by: resolvedBy,
        is_false_alarm: isFalseAlarm,
      }),
    }),

  retrainActionModel: () =>
    request<RetrainActionResponse>("/api/model/retrain-action", {
      method: "POST",
    }),

  listAlerts: (status?: string) =>
    request<AlertEvent[]>(
      status ? `/api/alerts?status=${encodeURIComponent(status)}` : "/api/alerts"
    ),
  resolveAlert: (alertId: number) =>
    request<AlertEvent>(`/api/alerts/${alertId}/resolve`, {
      method: "POST",
    }),
  getKpis: () => request<KPIStats>("/api/metrics/kpis"),
  getHardware: () => request<HardwareTelemetry>("/api/hardware"),

  listEmployees: () => request<Employee[]>("/api/employees"),
  createEmployee: (data: {
    name: string;
    role: EmployeeRole;
    department: string;
    shift_start_time: string;
    shift_end_time: string;
    grace_minutes: number;
    notify_owner_on_arrival: boolean;
    active: boolean;
  }) =>
    request<Employee>("/api/employees", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  updateEmployee: (
    id: number,
    data: Partial<{
      name: string;
      role: EmployeeRole;
      department: string;
      shift_start_time: string;
      shift_end_time: string;
      grace_minutes: number;
      notify_owner_on_arrival: boolean;
      active: boolean;
    }>
  ) =>
    request<Employee>(`/api/employees/${id}`, {
      method: "PUT",
      body: JSON.stringify(data),
    }),
  deleteEmployee: (id: number) =>
    request<void>(`/api/employees/${id}`, { method: "DELETE" }),
  uploadEmployeePhotos: (id: number, imagesB64: string[]) =>
    request<EmployeePhotoUploadOut>(`/api/employees/${id}/photos`, {
      method: "POST",
      body: JSON.stringify({ images_b64: imagesB64 }),
    }),
  clearEmployeePhotos: (id: number) =>
    request<Employee>(`/api/employees/${id}/photos`, { method: "DELETE" }),
  detectCameraFaces: (cameraId: number) =>
    request<DetectedLiveFacesResponse>(`/api/cameras/${cameraId}/detected-faces`),
  assignCameraTrack: (cameraId: number, trackId: number, employeeId: number) =>
    request<{
      status: string;
      camera_id: number;
      track_id: number;
      employee_id: number;
      employee_name: string;
    }>(`/api/cameras/${cameraId}/assign-track`, {
      method: "POST",
      body: JSON.stringify({ track_id: trackId, employee_id: employeeId }),
    }),
  getCameraHeatmap: (cameraId: number, dateStr?: string) =>
    request<SpatialHeatmapResponse>(
      dateStr
        ? `/api/cameras/${cameraId}/heatmap?date_str=${encodeURIComponent(dateStr)}`
        : `/api/cameras/${cameraId}/heatmap`
    ),
  getCameraZoneAudit: (cameraId: number, dateStr?: string) =>
    request<ZoneAuditResponse>(
      dateStr
        ? `/api/cameras/${cameraId}/zone-audit?date_str=${encodeURIComponent(dateStr)}`
        : `/api/cameras/${cameraId}/zone-audit`
    ),
  getAnalyticsOverview: (startDate?: string, endDate?: string, employeeId?: number) => {
    const params = new URLSearchParams();
    if (startDate) params.set("start_date", startDate);
    if (endDate) params.set("end_date", endDate);
    if (employeeId !== undefined) params.set("employee_id", String(employeeId));
    const qs = params.toString();
    return request<AnalyticsOverviewResponse>(qs ? `/api/analytics/overview?${qs}` : "/api/analytics/overview");
  },
  getAnalyticsTimeline: (dateStr?: string, employeeId?: number) => {
    const params = new URLSearchParams();
    if (dateStr) params.set("date_str", dateStr);
    if (employeeId !== undefined) params.set("employee_id", String(employeeId));
    const qs = params.toString();
    return request<EmployeeTimelineResponse>(qs ? `/api/analytics/timeline?${qs}` : "/api/analytics/timeline");
  },
  getExecutiveReportUrl: (startDate?: string, endDate?: string) => {
    const params = new URLSearchParams();
    if (startDate) params.set("start_date", startDate);
    if (endDate) params.set("end_date", endDate);
    const qs = params.toString();
    return `${API_BASE_URL}/api/analytics/report${qs ? `?${qs}` : ""}`;
  },
  submitActivityFeedback: (data: {
    camera_id: number;
    employee_id?: number | null;
    person_name: string;
    predicted_activity: string;
    corrected_activity: string;
    evidence?: string;
    note?: string;
  }) =>
    request<{ status: string; id: number }>("/api/feedback/activity", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  getAiDiagnostics: () => request<AIDiagnosticsResponse>("/api/diagnostics/accuracy"),

  listAttendance: (dateStr?: string, role?: string) => {
    const params = new URLSearchParams();
    if (dateStr) params.set("date_str", dateStr);
    if (role && role !== "all") params.set("role", role);
    const qs = params.toString();
    return request<AttendanceLog[]>(qs ? `/api/attendance?${qs}` : "/api/attendance");
  },
  deleteAttendanceLog: (logId: number) =>
    request<{ ok: boolean; deleted_id: number; employee_name: string }>(`/api/attendance/${logId}`, {
      method: "DELETE",
    }),
  getAttendanceCsvUrl: (dateStr?: string, role?: string) => {
    const params = new URLSearchParams();
    if (dateStr) params.set("date_str", dateStr);
    if (role && role !== "all") params.set("role", role);
    const qs = params.toString();
    return `${API_BASE_URL}/api/attendance/export${qs ? `?${qs}` : ""}`;
  },

  // Virtual Try-On & Dynamic B2B Catalog APIs
  getTryOnConfig: () => request<TryOnConfig>("/api/tryon/config"),
  checkTryOnHealth: () => request<TryOnGpuHealth>("/api/tryon/config/health"),
  updateTryOnConfig: (gpuDispatchUrl: string) =>
    request<TryOnConfig>("/api/tryon/config", {
      method: "PUT",
      body: JSON.stringify({ gpu_dispatch_url: gpuDispatchUrl }),
    }),
  listTryOnStores: () => request<TryOnStore[]>("/api/tryon/stores"),
  createTryOnStore: (data: {
    name: string;
    slug: string;
    description?: string;
    currency?: string;
  }) =>
    request<TryOnStore>("/api/tryon/stores", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  getTryOnCatalogFilters: (storeId?: number | null) =>
    request<TryOnCatalogFilters>(
      storeId != null
        ? `/api/tryon/catalog/filters?store_id=${storeId}`
        : "/api/tryon/catalog/filters"
    ),
  queryTryOnCatalog: (params: {
    store_id?: number | null;
    gender?: string;
    size?: string;
    garment_category?: string;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params.store_id != null) qs.set("store_id", String(params.store_id));
    if (params.gender) qs.set("gender", params.gender);
    if (params.size) qs.set("size", params.size);
    if (params.garment_category) qs.set("garment_category", params.garment_category);
    if (params.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<TryOnCatalogItem[]>(`/api/tryon/catalog${suffix}`);
  },
  createTryOnProduct: (data: {
    store_id: number;
    name: string;
    brand?: string;
    description?: string;
    garment_category: string;
    price_cents: number;
  }) =>
    request<{ id: number; store_id: number; name: string }>("/api/tryon/catalog/products", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  createTryOnVariant: (data: {
    product_id: number;
    sku: string;
    gender: string;
    size: string;
    color_name?: string;
    stock_quantity: number;
    front_image_url: string;
    back_image_url?: string | null;
    detail_images?: string[];
  }) =>
    request<TryOnCatalogItem>("/api/tryon/catalog/variants", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  uploadTryOnFile: async (
    folder: "cloth" | "person" | "catalog" | "models",
    file: Blob,
    filename: string,
    contentType: string
  ): Promise<TryOnUploadedAsset> => {
    const presign = await request<{
      storage_mode: string;
      method: string;
      upload_url: string;
      asset_url: string;
      object_key: string;
      headers: Record<string, string>;
    }>("/api/tryon/uploads/presign", {
      method: "POST",
      body: JSON.stringify({
        folder,
        filename,
        content_type: contentType || "image/png",
      }),
    });

    if (presign.storage_mode === "local") {
      const putRes = await fetch(presign.upload_url, {
        method: presign.method || "PUT",
        headers: {
          "Content-Type": contentType || "application/octet-stream",
        },
        body: file,
      });
      if (!putRes.ok) {
        const txt = await putRes.text();
        throw new Error(txt || `Upload failed (${putRes.status})`);
      }
      return (await putRes.json()) as TryOnUploadedAsset;
    }

    const s3Put = await fetch(presign.upload_url, {
      method: "PUT",
      headers: presign.headers,
      body: file,
    });
    if (!s3Put.ok) {
      throw new Error(`Object storage upload failed (${s3Put.status})`);
    }
    return {
      url: presign.asset_url,
      object_key: presign.object_key,
      width: 0,
      height: 0,
      size_bytes: file.size,
      storage_mode: "s3",
    };
  },
  createTryOnSession: (data: {
    source_mode: TryOnSourceMode;
    store_id?: number | null;
    variant_id?: number | null;
    garment_category: string;
    selected_gender?: string;
    selected_size?: string;
    user_photo_url: string;
    user_photo_type: UserPhotoType;
    segmentation_free?: boolean;
    user_angle_photos?: Array<{ angle: "right" | "back" | "left"; url: string }>;
    cloth_reference_images?: GarmentReferenceImage[];
  }) =>
    request<TryOnSession>("/api/tryon/sessions", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  listTryOnSessions: (limit = 12) =>
    request<TryOnSession[]>(`/api/tryon/sessions?limit=${limit}`),
  getTryOnSession: (jobId: string) =>
    request<TryOnSession>(`/api/tryon/sessions/${encodeURIComponent(jobId)}`),
  retryTryOnSession: (jobId: string) =>
    request<TryOnSession>(`/api/tryon/sessions/${encodeURIComponent(jobId)}/retry`, {
      method: "POST",
    }),
  addTryOnVariantToCart: (data: {
    session_id?: number | null;
    variant_id: number;
    quantity?: number;
  }) =>
    request<{
      status: string;
      variant_id: number;
      sku: string;
      product_name: string;
      size: string;
      gender: string;
      remaining_stock: number;
    }>("/api/tryon/cart", {
      method: "POST",
      body: JSON.stringify(data),
    }),
  getUpdateStatus: (fetchRemote = true) =>
    request<{
      supported: boolean;
      git_found: boolean;
      current_commit: string;
      remote_commit: string;
      behind_count: number;
      update_available: boolean;
      dirty: boolean;
      error: string;
    }>(`/api/system/update-status?fetch=${fetchRemote ? "true" : "false"}`),
  triggerSystemUpdate: () =>
    request<{ status: string; message: string }>("/api/system/update-now", {
      method: "POST",
    }),
};
