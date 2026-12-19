import { useEffect, useRef, useState } from "react";
import {
  Download,
  MoveHorizontal,
  Play,
  Pause,
  RotateCcw,
  ShoppingBag,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { GarmentReferenceImage } from "../types";

export interface TryOnAngleView {
  key: "front" | "right" | "back" | "left";
  label: string;
  degrees: string;
  url: string | null;
}

interface Props {
  views: TryOnAngleView[];
  clothReferences?: GarmentReferenceImage[];
  onAddToCart?: () => void;
  addToCartLabel?: string;
  addingToCart?: boolean;
  addedToCart?: boolean;
}

export function TryOn360Viewer({
  views,
  clothReferences = [],
  onAddToCart,
  addToCartLabel,
  addingToCart = false,
  addedToCart = false,
}: Props) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [autoSpin, setAutoSpin] = useState(false);
  const [showClothCompare, setShowClothCompare] = useState(false);
  const dragStartXRef = useRef<number | null>(null);
  const dragAccumRef = useRef(0);

  const validViews = views.filter((v) => Boolean(v.url));
  const displayViews = validViews.length > 0 ? validViews : views;
  const safeIdx = Math.max(0, Math.min(displayViews.length - 1, activeIdx));
  const currentView = displayViews[safeIdx] ?? displayViews[0];

  useEffect(() => {
    if (!autoSpin || displayViews.length <= 1) return;
    const timer = window.setInterval(() => {
      setActiveIdx((prev) => (prev + 1) % displayViews.length);
    }, 1100);
    return () => window.clearInterval(timer);
  }, [autoSpin, displayViews.length]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    dragStartXRef.current = e.clientX;
    dragAccumRef.current = 0;
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragStartXRef.current === null || displayViews.length <= 1) return;
    const delta = e.clientX - dragStartXRef.current;
    dragAccumRef.current += delta;
    dragStartXRef.current = e.clientX;

    const thresholdPx = 42;
    if (Math.abs(dragAccumRef.current) >= thresholdPx) {
      const step = dragAccumRef.current > 0 ? 1 : -1;
      dragAccumRef.current = 0;
      setAutoSpin(false);
      setActiveIdx((prev) => (prev + step + displayViews.length) % displayViews.length);
    }
  };

  const handlePointerUp = () => {
    dragStartXRef.current = null;
    dragAccumRef.current = 0;
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <div>
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <RotateCcw className="h-4 w-4 text-indigo-400" />
            360° Virtual Try-On Carousel
          </h3>
          <p className="text-[11px] text-slate-400">
            Drag left or right across the photo to rotate: Front → Right → Back → Left
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {clothReferences.length > 0 && (
            <button
              type="button"
              onClick={() => setShowClothCompare((v) => !v)}
              className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                showClothCompare
                  ? "border-indigo-500 bg-indigo-600 text-white"
                  : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
              }`}
            >
              {showClothCompare ? "Hide Cloth Refs" : `Compare Cloth (${clothReferences.length})`}
            </button>
          )}
          <button
            type="button"
            onClick={() => setAutoSpin((v) => !v)}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            {autoSpin ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {autoSpin ? "Pause" : "Auto-Rotate"}
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
            className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-200 hover:bg-slate-700"
            title="Zoom Out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.5).toFixed(1))))}
            className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-200 hover:bg-slate-700"
            title="Zoom In"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div
        className={`grid gap-4 ${
          showClothCompare && clothReferences.length > 0 ? "lg:grid-cols-[1fr_240px]" : ""
        }`}
      >
        <div
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={handlePointerUp}
          className="relative flex min-h-[420px] select-none items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950 touch-none cursor-grab active:cursor-grabbing"
        >
          <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-900/90 px-3 py-1 text-xs font-semibold text-white">
            <span>{currentView?.label}</span>
            <span className="text-indigo-400">{currentView?.degrees}</span>
          </div>

          <div className="pointer-events-none absolute bottom-3 left-1/2 z-10 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-900/85 px-3 py-1 text-[11px] text-slate-300">
            <MoveHorizontal className="h-3.5 w-3.5 text-indigo-400" />
            <span>Swipe or drag to spin 360°</span>
          </div>

          {currentView?.url ? (
            <img
              src={currentView.url}
              alt={`${currentView.label} Virtual Try-On`}
              draggable={false}
              style={{ transform: `scale(${zoom})` }}
              className="max-h-[480px] w-auto object-contain transition-transform duration-150"
            />
          ) : (
            <div className="p-6 text-center text-xs text-slate-400">
              {currentView?.label} view unavailable yet.
            </div>
          )}

          {currentView?.url && (
            <a
              href={currentView.url}
              download={`tryon-${currentView.key}.webp`}
              target="_blank"
              rel="noreferrer"
              className="absolute top-3 right-3 z-10 flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              Save
            </a>
          )}
        </div>

        {showClothCompare && clothReferences.length > 0 && (
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2">
            <div className="text-xs font-semibold text-slate-300">
              Uploaded Cloth References ({clothReferences.length})
            </div>
            <div className="grid grid-cols-2 gap-2 lg:grid-cols-1 max-h-[430px] overflow-y-auto">
              {clothReferences.map((ref, idx) => (
                <div
                  key={`${ref.url}-${idx}`}
                  className="overflow-hidden rounded-lg border border-slate-800 bg-slate-900 p-1.5"
                >
                  <img
                    src={ref.url}
                    alt={`Cloth ref ${idx + 1}`}
                    className="h-28 w-full rounded object-contain bg-slate-950"
                  />
                  <div className="mt-1 flex items-center justify-between text-[10px] text-slate-400">
                    <span>Ref #{idx + 1}</span>
                    <span className="uppercase text-indigo-300">{ref.angle_hint}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Quick-Angle Pill Selector + Add to Cart CTA */}
      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {views.map((v) => {
            const availIdx = displayViews.findIndex((dv) => dv.key === v.key);
            const hasUrl = Boolean(v.url);
            const isSelected = hasUrl && safeIdx === availIdx;
            return (
              <button
                key={v.key}
                type="button"
                disabled={!hasUrl}
                onClick={() => {
                  if (!hasUrl) return;
                  setAutoSpin(false);
                  setActiveIdx(availIdx);
                }}
                title={
                  hasUrl
                    ? `${v.label} (${v.degrees})`
                    : `Upload a ${v.label} photo or 3-sec turn video for real ${v.degrees} view`
                }
                className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-semibold transition-all ${
                  isSelected
                    ? "border-indigo-500 bg-indigo-600 text-white shadow-sm"
                    : hasUrl
                    ? "border-slate-700 bg-slate-800 text-slate-300 hover:border-slate-600 hover:text-white"
                    : "cursor-not-allowed border-slate-800 bg-slate-950/60 text-slate-500 opacity-65"
                }`}
              >
                <span>{v.label}</span>
                <span className="text-[10px] opacity-80">{hasUrl ? v.degrees : "Add photo"}</span>
              </button>
            );
          })}
        </div>

        {onAddToCart && (
          <button
            type="button"
            disabled={addingToCart || addedToCart}
            onClick={onAddToCart}
            className={`flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold transition-colors ${
              addedToCart
                ? "bg-emerald-600 text-white"
                : "bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-50"
            }`}
          >
            <ShoppingBag className="h-4 w-4" />
            {addedToCart
              ? "Added to Cart"
              : addingToCart
              ? "Adding..."
              : addToCartLabel || "Add Selected Outfit to Cart"}
          </button>
        )}
      </div>
    </div>
  );
}
