import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera as CameraIcon,
  Check,
  MousePointerClick,
  Move,
  Pentagon,
  Plus,
  RefreshCw,
  Snowflake,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  Video,
  Wand2,
  X,
} from "lucide-react";
import { api } from "../api";
import type { AutoDetectMode, Camera, Zone, ZoneAuditResponse, ZoneType } from "../types";

interface Props {
  cameras: Camera[];
  zones: Zone[];
  onRefresh: () => Promise<void>;
}

interface DraftZone {
  tempId: string;
  name: string;
  zone_type: ZoneType;
  points: [number, number][];
  origin: "manual" | "auto";
  sourceLabel: string;
}

type DrawTool = "select" | "magic_snap" | "rect" | "polygon";

type SelectedTarget =
  | { kind: "draft"; tempId: string }
  | { kind: "saved"; id: number }
  | null;

type DragAction =
  | {
      type: "corner";
      target: NonNullable<SelectedTarget>;
      vertexIdx: number;
    }
  | {
      type: "move";
      target: NonNullable<SelectedTarget>;
      startPt: [number, number];
      initialPoints: [number, number][];
    }
  | null;

function pointInPolygon(
  pt: [number, number],
  poly: [number, number][]
): boolean {
  if (poly.length < 3) return false;
  let inside = false;
  const [x, y] = pt;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function polygonBoundsIoU(
  ptsA: [number, number][],
  ptsB: [number, number][]
): number {
  if (ptsA.length < 3 || ptsB.length < 3) return 0;
  const ax1 = Math.min(...ptsA.map((p) => p[0]));
  const ay1 = Math.min(...ptsA.map((p) => p[1]));
  const ax2 = Math.max(...ptsA.map((p) => p[0]));
  const ay2 = Math.max(...ptsA.map((p) => p[1]));

  const bx1 = Math.min(...ptsB.map((p) => p[0]));
  const by1 = Math.min(...ptsB.map((p) => p[1]));
  const bx2 = Math.max(...ptsB.map((p) => p[0]));
  const by2 = Math.max(...ptsB.map((p) => p[1]));

  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;

  const areaA = Math.max(1e-6, (ax2 - ax1) * (ay2 - ay1));
  const areaB = Math.max(1e-6, (bx2 - bx1) * (by2 - by1));
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

export function ZoneCalibrator({ cameras, zones, onRefresh }: Props) {
  const [selectedCamId, setSelectedCamId] = useState<number | null>(null);
  const [drawTool, setDrawTool] = useState<DrawTool>("select");
  const [autoMode, setAutoMode] = useState<AutoDetectMode>("group_by_table");

  const [points, setPoints] = useState<[number, number][]>([]);
  const [dragStart, setDragStart] = useState<[number, number] | null>(null);
  const [dragCurrent, setDragCurrent] = useState<[number, number] | null>(null);

  const [draftZones, setDraftZones] = useState<DraftZone[]>([]);
  const [savedNameEdits, setSavedNameEdits] = useState<Record<number, string>>({});
  const [savedTypeEdits, setSavedTypeEdits] = useState<Record<number, ZoneType>>({});
  const [savedPointsEdits, setSavedPointsEdits] = useState<
    Record<number, [number, number][]>
  >({});

  const [selectedTarget, setSelectedTarget] = useState<SelectedTarget>(null);
  const [dragAction, setDragAction] = useState<DragAction>(null);

  const [loadingSnap, setLoadingSnap] = useState(false);
  const [livePreview, setLivePreview] = useState(false);
  const [streamKey, setStreamKey] = useState(() => Date.now());
  const [liveError, setLiveError] = useState(false);
  const [liveRetries, setLiveRetries] = useState(0);
  const [autoDetecting, setAutoDetecting] = useState(false);
  const [snappingPoint, setSnappingPoint] = useState<[number, number] | null>(null);
  const [savingAll, setSavingAll] = useState(false);
  const [auditing, setAuditing] = useState(false);
  const [zoneAudit, setZoneAudit] = useState<ZoneAuditResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [hasSnapshot, setHasSnapshot] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const liveFeedImgRef = useRef<HTMLImageElement | null>(null);
  const retryTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (selectedCamId === null && cameras.length > 0) {
      setSelectedCamId(cameras[0].id);
    }
  }, [cameras, selectedCamId]);

  useEffect(() => {
    setZoneAudit(null);
  }, [selectedCamId]);

  const handleAuditZones = async () => {
    if (selectedCamId === null) return;
    setAuditing(true);
    setErrorMsg(null);
    try {
      const res = await api.getCameraZoneAudit(selectedCamId);
      setZoneAudit(res);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to audit zones."
      );
    } finally {
      setAuditing(false);
    }
  };

  const cameraZones = zones.filter((z) => z.camera_id === selectedCamId);

  const getZonePoints = useCallback(
    (target: NonNullable<SelectedTarget>): [number, number][] | null => {
      if (target.kind === "draft") {
        const d = draftZones.find((z) => z.tempId === target.tempId);
        return d ? d.points : null;
      }
      const s = cameraZones.find((z) => z.id === target.id);
      if (!s) return null;
      return savedPointsEdits[s.id] ?? s.points;
    },
    [cameraZones, draftZones, savedPointsEdits]
  );

  const setZonePoints = useCallback(
    (
      target: NonNullable<SelectedTarget>,
      newPoints: [number, number][]
    ): void => {
      if (target.kind === "draft") {
        setDraftZones((prev) =>
          prev.map((item) =>
            item.tempId === target.tempId ? { ...item, points: newPoints } : item
          )
        );
      } else {
        setSavedPointsEdits((prev) => ({ ...prev, [target.id]: newPoints }));
      }
    },
    []
  );

  const getNormalizedCoords = (
    e: React.MouseEvent<HTMLCanvasElement>
  ): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    return [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
  };

  const findCornerHandle = (
    pt: [number, number],
    polyPts: [number, number][]
  ): number => {
    const canvas = canvasRef.current;
    const rect = canvas?.getBoundingClientRect();
    const dispW = rect?.width || 1280;
    const dispH = rect?.height || 720;
    const hitRadiusPx = 11;

    for (let i = 0; i < polyPts.length; i++) {
      const dx = (polyPts[i][0] - pt[0]) * dispW;
      const dy = (polyPts[i][1] - pt[1]) * dispH;
      if (Math.hypot(dx, dy) <= hitRadiusPx) {
        return i;
      }
    }
    return -1;
  };

  const drawPolygonShape = (
    ctx: CanvasRenderingContext2D,
    polyPts: [number, number][],
    w: number,
    h: number,
    opts: {
      fill: string;
      stroke: string;
      label?: string;
      dashed?: boolean;
      labelBg?: string;
      selected?: boolean;
    }
  ) => {
    if (polyPts.length < 3) return;
    ctx.save();
    ctx.beginPath();
    polyPts.forEach(([px, py], idx) => {
      const cx = px * w;
      const cy = py * h;
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fillStyle = opts.fill;
    ctx.fill();
    ctx.strokeStyle = opts.stroke;
    ctx.lineWidth = opts.selected ? 3 : 2.2;
    if (opts.dashed) ctx.setLineDash([7, 5]);
    ctx.stroke();
    ctx.setLineDash([]);

    if (opts.label) {
      const avgX =
        (polyPts.reduce((acc, p) => acc + p[0], 0) / polyPts.length) * w;
      const avgY =
        (polyPts.reduce((acc, p) => acc + p[1], 0) / polyPts.length) * h;
      const textWidth = Math.max(84, opts.label.length * 8 + 18);
      ctx.fillStyle = opts.labelBg || "rgba(15, 23, 42, 0.88)";
      ctx.fillRect(avgX - textWidth / 2, avgY - 12, textWidth, 24);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(opts.label, avgX, avgY);
    }

    // Render 8px draggable corner handles + center move marker when selected
    if (opts.selected) {
      for (const [px, py] of polyPts) {
        const vx = px * w;
        const vy = py * h;
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = opts.stroke;
        ctx.lineWidth = 2;
        ctx.fillRect(vx - 4, vy - 4, 8, 8);
        ctx.strokeRect(vx - 4, vy - 4, 8, 8);
      }
      const cx =
        (polyPts.reduce((acc, p) => acc + p[0], 0) / polyPts.length) * w;
      const cy =
        (polyPts.reduce((acc, p) => acc + p[1], 0) / polyPts.length) * h;
      ctx.beginPath();
      ctx.arc(cx, cy + 18, 4, 0, Math.PI * 2);
      ctx.fillStyle = opts.stroke;
      ctx.fill();
    }

    ctx.restore();
  };

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (imageRef.current && hasSnapshot) {
      ctx.drawImage(imageRef.current, 0, 0, w, h);
    } else {
      ctx.fillStyle = "#090d16";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
      for (let x = 0; x <= w; x += 64) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = 0; y <= h; y += 64) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.fillStyle = "#64748b";
      ctx.font = "16px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Click 'Auto-Detect' or 'Fetch Snapshot', then click any box to resize corners or drag to move",
        w / 2,
        h / 2
      );
    }

    for (const z of cameraZones) {
      const isSelected =
        selectedTarget?.kind === "saved" && selectedTarget.id === z.id;
      const pts = savedPointsEdits[z.id] ?? z.points;
      const effType = savedTypeEdits[z.id] ?? z.zone_type;
      const baseName = savedNameEdits[z.id] ?? z.name;
      const zoneStyleMap: Record<
        string,
        { fill: string; stroke: string; tag: string; dashed: boolean; labelBg?: string }
      > = {
        walkway: {
          fill: "rgba(249, 115, 22, 0.16)",
          stroke: "#f97316",
          tag: `${baseName} [Walkway]`,
          dashed: !isSelected,
          labelBg: "rgba(124, 45, 18, 0.90)",
        },
        entry_exit: {
          fill: "rgba(34, 197, 94, 0.18)",
          stroke: "#22c55e",
          tag: `${baseName} [Main Door]`,
          dashed: !isSelected,
          labelBg: "rgba(20, 83, 45, 0.92)",
        },
        inner_door: {
          fill: "rgba(168, 85, 247, 0.18)",
          stroke: "#a855f7",
          tag: `${baseName} [Inner Door]`,
          dashed: !isSelected,
          labelBg: "rgba(88, 28, 135, 0.92)",
        },
        floor_display: {
          fill: "rgba(14, 165, 233, 0.18)",
          stroke: "#0ea5e9",
          tag: `${baseName} [Floor/Clothes]`,
          dashed: !isSelected,
          labelBg: "rgba(12, 74, 110, 0.92)",
        },
      };
      const customStyle = zoneStyleMap[effType];
      drawPolygonShape(ctx, pts, w, h, {
        fill:
          customStyle?.fill ??
          (isSelected ? "rgba(16, 185, 129, 0.30)" : "rgba(16, 185, 129, 0.20)"),
        stroke: customStyle?.stroke ?? "#10b981",
        label: customStyle?.tag ?? baseName,
        dashed: customStyle?.dashed ?? false,
        labelBg: customStyle?.labelBg,
        selected: isSelected,
      });
    }

    // 2. Pending draft zones (dashed amber)
    for (const d of draftZones) {
      const isSelected =
        selectedTarget?.kind === "draft" && selectedTarget.tempId === d.tempId;
      drawPolygonShape(ctx, d.points, w, h, {
        fill: isSelected
          ? "rgba(245, 158, 11, 0.34)"
          : "rgba(245, 158, 11, 0.22)",
        stroke: "#f59e0b",
        label: `${d.name} (Draft)`,
        dashed: !isSelected,
        labelBg: "rgba(120, 53, 15, 0.92)",
        selected: isSelected,
      });
    }

    // 3. Active drag rectangle preview
    if (drawTool === "rect" && dragStart && dragCurrent) {
      const rx1 = Math.min(dragStart[0], dragCurrent[0]);
      const ry1 = Math.min(dragStart[1], dragCurrent[1]);
      const rx2 = Math.max(dragStart[0], dragCurrent[0]);
      const ry2 = Math.max(dragStart[1], dragCurrent[1]);
      drawPolygonShape(
        ctx,
        [
          [rx1, ry1],
          [rx2, ry1],
          [rx2, ry2],
          [rx1, ry2],
        ],
        w,
        h,
        {
          fill: "rgba(56, 189, 248, 0.25)",
          stroke: "#38bdf8",
          dashed: true,
        }
      );
    }

    // 4. In-progress manual polygon points
    if (drawTool === "polygon" && points.length > 0) {
      ctx.save();
      ctx.beginPath();
      points.forEach(([px, py], idx) => {
        const cx = px * w;
        const cy = py * h;
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      if (points.length >= 3) {
        ctx.closePath();
        ctx.fillStyle = "rgba(99, 102, 241, 0.25)";
        ctx.fill();
      }
      ctx.strokeStyle = "#818cf8";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      points.forEach(([px, py], idx) => {
        const cx = px * w;
        const cy = py * h;
        ctx.beginPath();
        ctx.arc(cx, cy, 6, 0, Math.PI * 2);
        ctx.fillStyle = "#4f46e5";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 10px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(idx + 1), cx, cy);
      });
      ctx.restore();
    }

    // 5. Active 1-Click Magic Snap crosshair indicator
    if (snappingPoint) {
      const sx = snappingPoint[0] * w;
      const sy = snappingPoint[1] * h;
      ctx.save();
      ctx.beginPath();
      ctx.arc(sx, sy, 14, 0, Math.PI * 2);
      ctx.strokeStyle = "#a855f7";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(sx, sy, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#f0abfc";
      ctx.fill();
      ctx.restore();
    }
  }, [
    cameraZones,
    draftZones,
    dragCurrent,
    dragStart,
    drawTool,
    hasSnapshot,
    points,
    savedNameEdits,
    savedPointsEdits,
    savedTypeEdits,
    selectedTarget,
    snappingPoint,
  ]);

  useEffect(() => {
    drawCanvas();
  }, [drawCanvas]);

  useEffect(() => {
    setLiveError(false);
    setLiveRetries(0);
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    return () => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
      if (liveFeedImgRef.current) {
        liveFeedImgRef.current.src = "";
      }
    };
  }, [livePreview, selectedCamId]);

  const handleLiveStreamError = () => {
    if (liveRetries < 5) {
      const nextRetry = liveRetries + 1;
      setLiveRetries(nextRetry);
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
      }
      retryTimerRef.current = window.setTimeout(() => {
        retryTimerRef.current = null;
        setStreamKey(Date.now());
      }, Math.min(2000, 900 + nextRetry * 250));
      return;
    }
    setLiveError(true);
    setErrorMsg(
      "Unable to stream live camera feed. Verify camera source is connected."
    );
  };

  const stopLiveAndFreezeFrame = async () => {
    if (liveFeedImgRef.current) {
      liveFeedImgRef.current.src = "";
    }
    setLivePreview(false);
    await fetchSnapshot();
  };

  const fetchSnapshot = async (): Promise<boolean> => {
    if (selectedCamId === null) return false;
    setLoadingSnap(true);
    setErrorMsg(null);
    try {
      const res = await fetch(api.getSnapshotUrl(selectedCamId), {
        cache: "no-store",
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      return await new Promise<boolean>((resolve) => {
        const img = new Image();
        img.onload = () => {
          if (canvasRef.current) {
            canvasRef.current.width = img.naturalWidth || 1280;
            canvasRef.current.height = img.naturalHeight || 720;
          }
          imageRef.current = img;
          setHasSnapshot(true);
          setLoadingSnap(false);
          URL.revokeObjectURL(objUrl);
          resolve(true);
        };
        img.onerror = () => {
          setLoadingSnap(false);
          setErrorMsg("Snapshot image failed to decode.");
          URL.revokeObjectURL(objUrl);
          resolve(false);
        };
        img.src = objUrl;
      });
    } catch (err) {
      setLoadingSnap(false);
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unable to fetch snapshot from camera."
      );
      return false;
    }
  };

  const handleAutoDetect = async () => {
    if (selectedCamId === null) return;
    if (livePreview) {
      if (liveFeedImgRef.current) liveFeedImgRef.current.src = "";
      setLivePreview(false);
    }
    setAutoDetecting(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      if (!hasSnapshot) {
        await fetchSnapshot();
      }
      const res = await api.autoDetectZones(selectedCamId, autoMode);

      // Preserve all manual draft zones and compare new AI zones against manual drafts + saved zones
      const manualDrafts = draftZones.filter((d) => d.origin === "manual");
      const existingPolygons: [number, number][][] = [
        ...manualDrafts.map((d) => d.points),
        ...cameraZones.map((z) => savedPointsEdits[z.id] ?? z.points),
      ];

      let skippedOverlap = 0;
      const nonOverlappingAuto: DraftZone[] = [];
      for (const z of res.zones) {
        const overlapsExisting = existingPolygons.some(
          (exPts) => polygonBoundsIoU(z.points, exPts) > 0.35
        );
        if (overlapsExisting) {
          skippedOverlap += 1;
          continue;
        }
        nonOverlappingAuto.push({
          tempId: z.temp_id,
          name: z.name,
          zone_type: z.zone_type,
          points: z.points,
          origin: "auto",
          sourceLabel: `${z.source_class} (${Math.round(z.confidence * 100)}%)`,
        });
      }

      const merged = [...manualDrafts, ...nonOverlappingAuto];
      setDraftZones(merged);
      setSelectedTarget(
        nonOverlappingAuto.length > 0
          ? { kind: "draft", tempId: nonOverlappingAuto[0].tempId }
          : manualDrafts.length > 0
          ? { kind: "draft", tempId: manualDrafts[0].tempId }
          : null
      );
      setDrawTool("select");

      if (res.zones.length === 0 && manualDrafts.length === 0) {
        setErrorMsg(
          `No desks or chairs detected at confidence >= ${res.confidence}. Try dragging rectangles manually.`
        );
      } else {
        const parts = [
          `Added ${nonOverlappingAuto.length} AI-detected zone(s) (${res.raw_tables_count} desk(s), ${res.raw_chairs_count} seat(s))`,
        ];
        if (manualDrafts.length > 0) {
          parts.push(`preserved ${manualDrafts.length} manual draft(s)`);
        }
        if (skippedOverlap > 0) {
          parts.push(`skipped ${skippedOverlap} overlapping detection(s) (IoU > 0.35)`);
        }
        setSuccessMsg(`${parts.join("; ")}.`);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Auto-detection failed."
      );
    } finally {
      setAutoDetecting(false);
    }
  };

  const handleMagicSnapAt = async (pt: [number, number]) => {
    if (selectedCamId === null || snappingPoint !== null) return;
    setSnappingPoint(pt);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      if (!hasSnapshot) {
        await fetchSnapshot();
      }
      const res = await api.magicSnapZone(selectedCamId, pt[0], pt[1], autoMode);
      const nextNumber = cameraZones.length + draftZones.length + 1;
      const prefix = autoMode === "individual_chairs" ? "Seat" : "Desk";
      const snappedId = res.zone.temp_id || `snap-${Date.now()}`;
      setDraftZones((prev) => [
        ...prev,
        {
          tempId: snappedId,
          name: `${prefix} ${nextNumber}`,
          zone_type: res.zone.zone_type || "desk",
          points: res.zone.points,
          origin: "manual",
          sourceLabel: `${res.zone.source_class} (${Math.round(res.zone.confidence * 100)}%)`,
        },
      ]);
      setSelectedTarget({ kind: "draft", tempId: snappedId });
      setSuccessMsg(
        `Snapped "${prefix} ${nextNumber}" via ${res.zone.source_class}. Drag corners to fine-tune or click another item.`
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Magic Snap failed at clicked point."
      );
    } finally {
      setSnappingPoint(null);
    }
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getNormalizedCoords(e);
    if (!pt) return;

    // 1. Check if clicking an 8px corner handle on the currently selected zone
    if (selectedTarget) {
      const selPts = getZonePoints(selectedTarget);
      if (selPts) {
        const cornerIdx = findCornerHandle(pt, selPts);
        if (cornerIdx >= 0) {
          setDragAction({
            type: "corner",
            target: selectedTarget,
            vertexIdx: cornerIdx,
          });
          return;
        }
      }
    }

    // 1b. 1-Click Magic Snap mode
    if (drawTool === "magic_snap") {
      void handleMagicSnapAt(pt);
      return;
    }

    // 2. Select / Move mode: pick topmost draft or saved zone
    if (drawTool === "select") {
      for (let i = draftZones.length - 1; i >= 0; i--) {
        const d = draftZones[i];
        if (pointInPolygon(pt, d.points)) {
          const target: NonNullable<SelectedTarget> = {
            kind: "draft",
            tempId: d.tempId,
          };
          setSelectedTarget(target);
          setDragAction({
            type: "move",
            target,
            startPt: pt,
            initialPoints: d.points.map((p) => [p[0], p[1]]),
          });
          return;
        }
      }
      for (let i = cameraZones.length - 1; i >= 0; i--) {
        const z = cameraZones[i];
        const zPts = savedPointsEdits[z.id] ?? z.points;
        if (pointInPolygon(pt, zPts)) {
          const target: NonNullable<SelectedTarget> = {
            kind: "saved",
            id: z.id,
          };
          setSelectedTarget(target);
          setDragAction({
            type: "move",
            target,
            startPt: pt,
            initialPoints: zPts.map((p) => [p[0], p[1]]),
          });
          return;
        }
      }
      setSelectedTarget(null);
      return;
    }

    // 3. Draw Rectangle mode
    if (drawTool === "rect") {
      setDragStart(pt);
      setDragCurrent(pt);
      return;
    }

    // 4. Click Polygon mode
    setPoints((prev) => [...prev, pt]);
  };

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getNormalizedCoords(e);
    if (!pt) return;

    if (dragAction) {
      if (dragAction.type === "corner") {
        const curPts = getZonePoints(dragAction.target);
        if (!curPts) return;
        const updated = curPts.map((p, idx) =>
          idx === dragAction.vertexIdx ? pt : p
        ) as [number, number][];
        setZonePoints(dragAction.target, updated);
      } else if (dragAction.type === "move") {
        let dx = pt[0] - dragAction.startPt[0];
        let dy = pt[1] - dragAction.startPt[1];
        const minX = Math.min(...dragAction.initialPoints.map((p) => p[0]));
        const maxX = Math.max(...dragAction.initialPoints.map((p) => p[0]));
        const minY = Math.min(...dragAction.initialPoints.map((p) => p[1]));
        const maxY = Math.max(...dragAction.initialPoints.map((p) => p[1]));
        dx = Math.max(-minX, Math.min(1 - maxX, dx));
        dy = Math.max(-minY, Math.min(1 - maxY, dy));

        const moved = dragAction.initialPoints.map(([px, py]) => [
          Number((px + dx).toFixed(4)),
          Number((py + dy).toFixed(4)),
        ]) as [number, number][];
        setZonePoints(dragAction.target, moved);
      }
      return;
    }

    if (drawTool === "rect" && dragStart) {
      setDragCurrent(pt);
    }
  };

  const handleCanvasMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (dragAction) {
      setDragAction(null);
      return;
    }

    if (drawTool !== "rect" || !dragStart) return;
    const endPt = getNormalizedCoords(e) || dragCurrent || dragStart;
    const x1 = Math.min(dragStart[0], endPt[0]);
    const y1 = Math.min(dragStart[1], endPt[1]);
    const x2 = Math.max(dragStart[0], endPt[0]);
    const y2 = Math.max(dragStart[1], endPt[1]);
    setDragStart(null);
    setDragCurrent(null);

    if (x2 - x1 < 0.015 || y2 - y1 < 0.015) {
      return;
    }

    const nextNumber = cameraZones.length + draftZones.length + 1;
    const prefix = autoMode === "individual_chairs" ? "Seat" : "Desk";
    const newId = `rect-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    setDraftZones((prev) => [
      ...prev,
      {
        tempId: newId,
        name: `${prefix} ${nextNumber}`,
        zone_type: "desk",
        points: [
          [x1, y1],
          [x2, y1],
          [x2, y2],
          [x1, y2],
        ],
        origin: "manual",
        sourceLabel: "manual",
      },
    ]);
    setSelectedTarget({ kind: "draft", tempId: newId });
    setErrorMsg(null);
  };

  const handleAddPolygonToDrafts = () => {
    if (points.length < 3) {
      setErrorMsg("Click at least 3 points on the canvas to form a polygon.");
      return;
    }
    const nextNumber = cameraZones.length + draftZones.length + 1;
    const prefix = autoMode === "individual_chairs" ? "Seat" : "Desk";
    const newId = `poly-${Date.now()}`;
    setDraftZones((prev) => [
      ...prev,
      {
        tempId: newId,
        name: `${prefix} ${nextNumber}`,
        zone_type: "desk",
        points,
        origin: "manual",
        sourceLabel: "manual",
      },
    ]);
    setSelectedTarget({ kind: "draft", tempId: newId });
    setPoints([]);
    setErrorMsg(null);
  };

  const handleSaveAllDrafts = async () => {
    if (selectedCamId === null || draftZones.length === 0) return;
    setSavingAll(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      const payload = draftZones.map((d, idx) => ({
        camera_id: selectedCamId,
        name: d.name.trim() || `Zone ${idx + 1}`,
        zone_type: d.zone_type,
        points: d.points,
      }));
      await api.createZonesBatch(payload);
      setDraftZones([]);
      setSelectedTarget(null);
      setSuccessMsg(
        `Saved ${payload.length} zone(s) to database and synced to Vision Engine.`
      );
      await onRefresh();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to save draft zones."
      );
    } finally {
      setSavingAll(false);
    }
  };

  const handleSaveExistingEdits = async (zone: Zone, overrideType?: ZoneType) => {
    const newName = (savedNameEdits[zone.id] ?? zone.name).trim();
    const newType = overrideType ?? savedTypeEdits[zone.id] ?? zone.zone_type;
    const newPts = savedPointsEdits[zone.id];
    const nameChanged = Boolean(newName && newName !== zone.name);
    const typeChanged = newType !== zone.zone_type;
    if (!nameChanged && !typeChanged && !newPts) return;
    try {
      await api.updateZone(zone.id, {
        ...(nameChanged ? { name: newName } : {}),
        ...(typeChanged ? { zone_type: newType } : {}),
        ...(newPts ? { points: newPts } : {}),
      });
      setSavedPointsEdits((prev) => {
        const next = { ...prev };
        delete next[zone.id];
        return next;
      });
      setSavedTypeEdits((prev) => {
        const next = { ...prev };
        delete next[zone.id];
        return next;
      });
      setSuccessMsg(`Updated "${newName || zone.name}".`);
      await onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Update failed.");
    }
  };

  const handleDeleteZone = async (zoneId: number) => {
    await api.deleteZone(zoneId);
    if (selectedTarget?.kind === "saved" && selectedTarget.id === zoneId) {
      setSelectedTarget(null);
    }
    await onRefresh();
  };

  return (
    <div className="space-y-5">
      {/* Header & Primary Auto-Detect Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-white">
            Smart Zone Calibrator
          </h2>
          <p className="text-xs text-slate-400">
            Auto-detect office desks, chairs &amp; doors, click any box to drag corners
            or move, rename inline, and save.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedCamId ?? ""}
            onChange={(e) => {
              if (liveFeedImgRef.current) liveFeedImgRef.current.src = "";
              setLivePreview(false);
              setSelectedCamId(Number(e.target.value));
              setPoints([]);
              setDraftZones([]);
              setSelectedTarget(null);
              setHasSnapshot(false);
            }}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            {cameras.map((cam) => (
              <option key={cam.id} value={cam.id}>
                {cam.name} ({cam.source})
              </option>
            ))}
          </select>

          <button
            type="button"
            disabled={selectedCamId === null}
            onClick={() => {
              if (livePreview) {
                void stopLiveAndFreezeFrame();
              } else {
                setErrorMsg(null);
                setStreamKey(Date.now());
                setLivePreview(true);
              }
            }}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-sm font-medium transition-colors disabled:opacity-50 ${
              livePreview
                ? "border-amber-500/60 bg-amber-600 text-white hover:bg-amber-500"
                : "border-emerald-500/40 bg-emerald-600/20 text-emerald-300 hover:bg-emerald-600/30"
            }`}
          >
            {livePreview ? (
              <>
                <Snowflake className="h-4 w-4" />
                Freeze Frame to Draw
              </>
            ) : (
              <>
                <Video className="h-4 w-4" />
                Live Camera Feed
              </>
            )}
          </button>

          <button
            type="button"
            disabled={loadingSnap || selectedCamId === null}
            onClick={() => void stopLiveAndFreezeFrame()}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-50"
          >
            {loadingSnap ? (
              <RefreshCw className="h-4 w-4 animate-spin" />
            ) : (
              <CameraIcon className="h-4 w-4" />
            )}
            Fetch Snapshot
          </button>

          <button
            type="button"
            disabled={autoDetecting || selectedCamId === null}
            onClick={() => void handleAutoDetect()}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {autoDetecting ? (
              <RefreshCw className="h-4 w-4 animate-spin" />
            ) : (
              <Wand2 className="h-4 w-4" />
            )}
            {autoDetecting ? "Detecting..." : "Auto-Detect Desks & Seats"}
          </button>
        </div>
      </div>

      {/* Mode & Drawing Tool Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-400">
            Auto-Detect Mode:
          </span>
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setAutoMode("group_by_table")}
              className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                autoMode === "group_by_table"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Group by Desk
            </button>
            <button
              type="button"
              onClick={() => setAutoMode("individual_chairs")}
              className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                autoMode === "individual_chairs"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Individual Chairs / Seats
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-400">Tool:</span>
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => {
                setDrawTool("select");
                setPoints([]);
                setDragStart(null);
              }}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                drawTool === "select"
                  ? "bg-amber-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Move className="h-3.5 w-3.5" />
              Move / Resize
            </button>
            <button
              type="button"
              onClick={() => {
                setDrawTool("magic_snap");
                setPoints([]);
                setDragStart(null);
                setDragCurrent(null);
              }}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                drawTool === "magic_snap"
                  ? "bg-fuchsia-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Magic Snap (1-Click)
            </button>
            <button
              type="button"
              onClick={() => {
                setDrawTool("rect");
                setPoints([]);
              }}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                drawTool === "rect"
                  ? "bg-sky-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Square className="h-3.5 w-3.5" />
              Drag Rectangle
            </button>
            <button
              type="button"
              onClick={() => {
                setDrawTool("polygon");
                setDragStart(null);
                setDragCurrent(null);
              }}
              className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                drawTool === "polygon"
                  ? "bg-sky-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Pentagon className="h-3.5 w-3.5" />
              Click Polygon
            </button>
          </div>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}
      {successMsg && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-4 py-2.5 text-sm text-emerald-200">
          {successMsg}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Interactive Canvas or Live Camera Feed Preview */}
        <div className="space-y-3 lg:col-span-2">
          <div className="relative overflow-hidden rounded-xl border border-slate-700 bg-slate-950">
            {livePreview && Boolean(selectedCamId) && String(selectedCamId) !== "" ? (
              <div className="relative">
                {liveError ? (
                  <div className="flex aspect-video w-full flex-col items-center justify-center gap-3 bg-black p-6 text-center text-sm text-rose-300">
                    <span>
                      Unable to stream live camera feed. Verify camera source is
                      connected or click Freeze Frame to Draw.
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setLiveError(false);
                        setLiveRetries(0);
                        setErrorMsg(null);
                        setStreamKey(Date.now());
                      }}
                      className="rounded-lg border border-sky-500/40 bg-sky-600/20 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-600/30"
                    >
                      Retry Live Feed
                    </button>
                  </div>
                ) : (
                  <img
                    ref={liveFeedImgRef}
                    key={`${selectedCamId}-${streamKey}`}
                    src={api.getLiveStreamUrl(
                      Number(selectedCamId),
                      false,
                      streamKey
                    )}
                    alt="Live Camera Calibration Feed"
                    onLoad={() => {
                      setLiveError(false);
                      setLiveRetries(0);
                    }}
                    onError={handleLiveStreamError}
                    className="aspect-video w-full bg-black object-contain"
                  />
                )}
                <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full border border-rose-500/40 bg-slate-950/85 px-3 py-1 text-xs font-medium text-white backdrop-blur">
                  <span className="h-2 w-2 rounded-full bg-rose-500 animate-pulse" />
                  {liveRetries > 0 && !liveError
                    ? `Connecting live feed (retry ${liveRetries}/5)...`
                    : "Live Feed Active (Adjust camera angle, then click Freeze Frame to Draw)"}
                </div>
              </div>
            ) : (
              <canvas
                ref={canvasRef}
                width={1280}
                height={720}
                onMouseDown={handleCanvasMouseDown}
                onMouseMove={handleCanvasMouseMove}
                onMouseUp={handleCanvasMouseUp}
                onMouseLeave={() => {
                  if (dragAction) setDragAction(null);
                  if (dragStart) {
                    setDragStart(null);
                    setDragCurrent(null);
                  }
                }}
                className={`w-full select-none ${
                  drawTool === "select" ? "cursor-pointer" : "cursor-crosshair"
                }`}
              />
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span className="flex items-center gap-1.5">
              <MousePointerClick className="h-3.5 w-3.5 text-sky-400" />
              {snappingPoint
                ? "Snapping workstation rectangle around clicked point..."
                : drawTool === "magic_snap"
                ? "Magic Snap: Click once directly inside any desk or chair to snap an exact box automatically."
                : drawTool === "select"
                ? "Click any zone to select it. Drag the 8px white corner handles to resize, or drag inside the box to move."
                : drawTool === "rect"
                ? "Click and drag anywhere on the snapshot to draw a zone box in 1 second."
                : `Polygon mode: ${points.length} point(s) placed. Click 3+ points then add to drafts.`}
            </span>

            {drawTool === "polygon" && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={points.length === 0}
                  onClick={() => setPoints((prev) => prev.slice(0, -1))}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                >
                  <Undo2 className="h-3.5 w-3.5" />
                  Undo
                </button>
                <button
                  type="button"
                  disabled={points.length === 0}
                  onClick={() => setPoints([])}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                >
                  <X className="h-3.5 w-3.5" />
                  Clear
                </button>
                <button
                  type="button"
                  disabled={points.length < 3}
                  onClick={handleAddPolygonToDrafts}
                  className="flex items-center gap-1 rounded-lg bg-amber-600 px-3 py-1.5 font-semibold text-white hover:bg-amber-500 disabled:opacity-40"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add Polygon to Drafts
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Review Drafts (Inline Rename) & Saved Zones */}
        <div className="space-y-5">
          <div className="rounded-xl border border-amber-500/40 bg-slate-900 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-amber-300">
                Draft Zones — Review &amp; Rename ({draftZones.length})
              </h3>
              {draftZones.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setDraftZones([]);
                    if (selectedTarget?.kind === "draft") {
                      setSelectedTarget(null);
                    }
                  }}
                  className="text-xs text-slate-400 hover:text-rose-400"
                >
                  Discard All
                </button>
              )}
            </div>

            {draftZones.length === 0 ? (
              <p className="text-xs text-slate-400">
                Click <strong>Auto-Detect Desks &amp; Seats</strong> or switch
                to <strong>Drag Rectangle</strong> to stage zones here for quick
                renaming.
              </p>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {draftZones.map((d) => {
                  const isSel =
                    selectedTarget?.kind === "draft" &&
                    selectedTarget.tempId === d.tempId;
                  return (
                    <div
                      key={d.tempId}
                      onClick={() =>
                        setSelectedTarget({ kind: "draft", tempId: d.tempId })
                      }
                      className={`rounded-lg border p-2.5 space-y-2 cursor-pointer ${
                        isSel
                          ? "border-amber-500 bg-slate-950"
                          : "border-slate-700 bg-slate-950"
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <input
                          type="text"
                          value={d.name}
                          onChange={(e) =>
                            setDraftZones((prev) =>
                              prev.map((item) =>
                                item.tempId === d.tempId
                                  ? { ...item, name: e.target.value }
                                  : item
                              )
                            )
                          }
                          placeholder="e.g. Desk 1, Seat 3, Main Door"
                          className="min-w-0 flex-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white focus:border-amber-500 focus:outline-none"
                        />
                        <select
                          value={d.zone_type}
                          onChange={(e) =>
                            setDraftZones((prev) =>
                              prev.map((item) =>
                                item.tempId === d.tempId
                                  ? {
                                      ...item,
                                      zone_type: e.target.value as ZoneType,
                                    }
                                  : item
                              )
                            )
                          }
                          className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-200 focus:outline-none"
                        >
                          <option value="desk">Office Desk</option>
                          <option value="walkway">Walkway (No-Sit)</option>
                          <option value="entry_exit">Main Exit Door (Outer)</option>
                          <option value="inner_door">Inner Office Door (No Exit)</option>
                          <option value="floor_display">Floor / Display</option>
                          <option value="table">Table (Legacy)</option>
                        </select>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setDraftZones((prev) =>
                              prev.filter((item) => item.tempId !== d.tempId)
                            );
                            if (isSel) setSelectedTarget(null);
                          }}
                          className="rounded p-1.5 text-slate-400 hover:bg-rose-500/20 hover:text-rose-400"
                          title="Remove draft"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Source: {d.sourceLabel}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <button
              type="button"
              disabled={savingAll || draftZones.length === 0}
              onClick={() => void handleSaveAllDrafts()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Check className="h-4 w-4" />
              {savingAll
                ? "Saving All..."
                : `Save All Zones (${draftZones.length})`}
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">
                Saved Zones ({cameraZones.length})
              </h3>
              <button
                type="button"
                disabled={auditing || selectedCamId === null}
                onClick={() => void handleAuditZones()}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 text-[11px] font-semibold text-sky-300 hover:bg-sky-500/20 disabled:opacity-45"
              >
                <Sparkles className="h-3 w-3" />
                {auditing ? "Auditing..." : "Audit & Suggest"}
              </button>
            </div>
            {zoneAudit && (
              <div className="rounded-lg border border-slate-700/80 bg-slate-950 p-3 space-y-2 text-[11px]">
                <div className="flex items-center justify-between text-slate-400">
                  <span className="font-semibold text-slate-200">
                    Zone Audit ({zoneAudit.sample_count} heatmap samples)
                  </span>
                  <button
                    type="button"
                    onClick={() => setZoneAudit(null)}
                    className="text-slate-500 hover:text-white"
                  >
                    Dismiss
                  </button>
                </div>
                {zoneAudit.overlaps.length === 0 &&
                  zoneAudit.cold_zones.length === 0 &&
                  zoneAudit.suggestions.length === 0 && (
                    <div className="text-emerald-400">
                      All saved zones look clean with no major overlaps or uncovered hotspots.
                    </div>
                  )}
                {zoneAudit.overlaps.map((ov, idx) => (
                  <div
                    key={`ov-${idx}`}
                    className="rounded border border-rose-500/35 bg-rose-950/20 px-2 py-1.5 text-rose-200"
                  >
                    {ov.message}
                  </div>
                ))}
                {zoneAudit.cold_zones.map((cz) => (
                  <div
                    key={`cz-${cz.zone_id}`}
                    className="rounded border border-amber-500/30 bg-amber-950/15 px-2 py-1.5 text-amber-200"
                  >
                    {cz.message}
                  </div>
                ))}
                {zoneAudit.suggestions.map((s, idx) => (
                  <div
                    key={`sg-${idx}`}
                    className="flex items-start justify-between gap-2 rounded border border-sky-500/35 bg-sky-950/20 px-2 py-1.5"
                  >
                    <div className="min-w-0 flex-1 text-sky-200">
                      <div className="font-semibold">{s.label}</div>
                      <div className="text-[10px] text-sky-300/80">{s.message}</div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        const tempId = `suggest-${Date.now()}-${idx}`;
                        setDraftZones((prev) => [
                          ...prev,
                          {
                            tempId,
                            name: s.label,
                            zone_type: s.zone_type,
                            points: s.points,
                            origin: "auto",
                            sourceLabel: "Heatmap Suggest",
                          },
                        ]);
                        setSelectedTarget({ kind: "draft", tempId });
                        setSuccessMsg(`Added "${s.label}" to Draft Zones — rename & Save All Zones.`);
                      }}
                      className="shrink-0 rounded bg-sky-600 px-2 py-1 text-[10px] font-semibold text-white hover:bg-sky-500"
                    >
                      Add to Drafts
                    </button>
                  </div>
                ))}
              </div>
            )}
            {cameraZones.some(
              (z) =>
                (savedTypeEdits[z.id] ?? z.zone_type) === "walkway" &&
                /\b(door|exit|inner|room|gate|entrance)\b/i.test(z.name)
            ) && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-200">
                Door-named zones set to <strong>Walkway</strong> do not gate attendance exits. Switch them to{" "}
                <strong>Main Exit Door</strong> or <strong>Inner Room Door</strong> below (auto-saves immediately).
              </div>
            )}
            {cameraZones.length === 0 ? (
              <p className="text-xs text-slate-400">
                No zones saved for this camera yet.
              </p>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {cameraZones.map((z) => {
                  const edited = savedNameEdits[z.id] ?? z.name;
                  const editedType = savedTypeEdits[z.id] ?? z.zone_type;
                  const isDirty =
                    (edited.trim() !== "" && edited !== z.name) ||
                    editedType !== z.zone_type ||
                    Boolean(savedPointsEdits[z.id]);
                  const isSel =
                    selectedTarget?.kind === "saved" &&
                    selectedTarget.id === z.id;
                  return (
                    <div
                      key={z.id}
                      onClick={() =>
                        setSelectedTarget({ kind: "saved", id: z.id })
                      }
                      className={`flex flex-col gap-1.5 rounded-lg border px-2.5 py-2 cursor-pointer ${
                        isSel
                          ? "border-emerald-500 bg-slate-950"
                          : "border-slate-800 bg-slate-950"
                      }`}
                    >
                      <input
                        type="text"
                        value={edited}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) =>
                          setSavedNameEdits((prev) => ({
                            ...prev,
                            [z.id]: e.target.value,
                          }))
                        }
                        className="w-full min-w-0 rounded border border-slate-800 bg-slate-900 px-2 py-1 text-xs font-medium text-white focus:border-indigo-500 focus:outline-none"
                      />
                      <div className="flex items-center gap-1.5">
                        <select
                          value={editedType}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => {
                            const nextType = e.target.value as ZoneType;
                            setSavedTypeEdits((prev) => ({
                              ...prev,
                              [z.id]: nextType,
                            }));
                            void handleSaveExistingEdits(z, nextType);
                          }}
                          className="min-w-0 flex-1 rounded border border-slate-800 bg-slate-900 px-1.5 py-1 text-[11px] text-slate-200 focus:border-indigo-500 focus:outline-none"
                        >
                          <option value="desk">Office Desk</option>
                          <option value="walkway">Walkway</option>
                          <option value="entry_exit">Main Exit Door</option>
                          <option value="inner_door">Inner Room Door</option>
                          <option value="floor_display">Floor / Clothes</option>
                          <option value="table">Table (Legacy)</option>
                        </select>
                        {isDirty && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleSaveExistingEdits(z);
                            }}
                            className="shrink-0 rounded bg-indigo-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
                          >
                            Save Edits
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteZone(z.id);
                          }}
                          className="shrink-0 rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-400"
                          title="Delete saved zone"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                      <div className="text-[10px] text-slate-500">
                        {editedType} • {z.points.length} pts • {z.state}
                        {savedPointsEdits[z.id] ? " • Geometry edited" : ""}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
