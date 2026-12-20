import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Box,
  CheckCircle2,
  ClipboardPaste,
  ExternalLink,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Shirt,
  Sparkles,
  Store as StoreIcon,
  Trash2,
  Upload,
  UserCheck,
} from "lucide-react";
import { api } from "../api";
import type {
  GarmentAngleHint,
  GarmentReferenceImage,
  TryOnCatalogFilters,
  TryOnCatalogItem,
  TryOnConfig,
  TryOnGpuHealth,
  TryOnSession,
  TryOnSourceMode,
  TryOnStore,
  UserPhotoType,
} from "../types";
import { isGlbOrGltfFile, renderGlbGarmentFourAngles } from "../utils/glbGarmentRenderer";
import { extractFourAnglesFromVideo, isVideoFile } from "../utils/videoAngleExtractor";
import { TryOn360Viewer, type TryOnAngleView } from "./TryOn360Viewer";

async function compressImageForUpload(
  file: File,
  maxEdge = 1536,
  quality = 0.92
): Promise<{ blob: Blob; filename: string; contentType: string }> {
  const safeName = file.name || `upload-${Date.now()}.png`;
  return new Promise((resolve) => {
    const img = new Image();
    const objectUrl = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(objectUrl);
      const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
      if (scale >= 1 && file.size <= 3 * 1024 * 1024) {
        resolve({
          blob: file,
          filename: safeName,
          contentType: file.type || "image/png",
        });
        return;
      }
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve({ blob: file, filename: safeName, contentType: file.type || "image/png" });
        return;
      }
      ctx.drawImage(img, 0, 0, w, h);
      const outType = file.type === "image/png" ? "image/png" : "image/jpeg";
      canvas.toBlob(
        (blob) => {
          resolve({
            blob: blob || file,
            filename: safeName,
            contentType: outType,
          });
        },
        outType,
        quality
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      resolve({ blob: file, filename: safeName, contentType: file.type || "image/png" });
    };
    img.src = objectUrl;
  });
}

function formatMoney(priceCents: number, currency: string): string {
  const amount = priceCents / 100;
  try {
    return new Intl.NumberFormat(undefined, {
      style: "currency",
      currency: currency || "INR",
      maximumFractionDigits: 2,
    }).format(amount);
  } catch {
    return `${currency} ${amount.toFixed(2)}`;
  }
}

export function VirtualTryOnPage() {
  const [config, setConfig] = useState<TryOnConfig | null>(null);
  const [mode, setMode] = useState<TryOnSourceMode>("custom_upload");

  // Custom multi-image cloth upload state (unlimited photos/screenshots + 3D .glb/.gltf models)
  const [clothRefs, setClothRefs] = useState<GarmentReferenceImage[]>([]);
  const [uploadingCloth, setUploadingCloth] = useState(false);
  const [clothUploadStatus, setClothUploadStatus] = useState("");
  const [garmentCategory, setGarmentCategory] = useState("upper_body");

  // Store catalog state (dynamically driven from DB)
  const [stores, setStores] = useState<TryOnStore[]>([]);
  const [selectedStoreId, setSelectedStoreId] = useState<number | null>(null);
  const [filters, setFilters] = useState<TryOnCatalogFilters>({
    store_id: null,
    genders: [],
    sizes: [],
    categories: [],
    total_in_stock_variants: 0,
  });
  const [selectedGender, setSelectedGender] = useState("");
  const [selectedSize, setSelectedSize] = useState("");
  const [catalogCategory, setCatalogCategory] = useState("");
  const [catalogSearch, setCatalogSearch] = useState("");
  const [catalogItems, setCatalogItems] = useState<TryOnCatalogItem[]>([]);
  const [selectedVariant, setSelectedVariant] = useState<TryOnCatalogItem | null>(null);
  const [loadingCatalog, setLoadingCatalog] = useState(false);

  // Inline Store / Inventory Quick-Add Drawer
  const [showInventoryForm, setShowInventoryForm] = useState(false);
  const [newStoreName, setNewStoreName] = useState("");
  const [newStoreSlug, setNewStoreSlug] = useState("");
  const [newProdName, setNewProdName] = useState("");
  const [newProdBrand, setNewProdBrand] = useState("");
  const [newProdCategory, setNewProdCategory] = useState("upper_body");
  const [newProdPrice, setNewProdPrice] = useState("1499");
  const [newSku, setNewSku] = useState("");
  const [newGender, setNewGender] = useState("");
  const [newSize, setNewSize] = useState("");
  const [newColor, setNewColor] = useState("");
  const [newStock, setNewStock] = useState("10");
  const [newFrontUrl, setNewFrontUrl] = useState("");
  const [newBackUrl, setNewBackUrl] = useState("");
  const [savingInventory, setSavingInventory] = useState(false);

  // User face / body photo state (+ optional real Right / Back / Left angles or 3-sec turn video)
  const [userPhotoUrl, setUserPhotoUrl] = useState("");
  const [userPhotoType, setUserPhotoType] = useState<UserPhotoType>("auto");
  const [segmentationFree, setSegmentationFree] = useState(true);
  const [uploadingPerson, setUploadingPerson] = useState(false);
  const [anglePhotos, setAnglePhotos] = useState<{ right: string; back: string; left: string }>({
    right: "",
    back: "",
    left: "",
  });
  const [extractingVideo, setExtractingVideo] = useState(false);
  const [uploadingAngle, setUploadingAngle] = useState<"right" | "back" | "left" | null>(null);

  // Job orchestration & history
  const [submitting, setSubmitting] = useState(false);
  const [activeSession, setActiveSession] = useState<TryOnSession | null>(null);
  const [recentSessions, setRecentSessions] = useState<TryOnSession[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cartBusy, setCartBusy] = useState(false);
  const [cartSuccessMsg, setCartSuccessMsg] = useState<string | null>(null);
  const [gpuUrlInput, setGpuUrlInput] = useState("");
  const [savingGpuUrl, setSavingGpuUrl] = useState(false);
  const [gpuSavedOk, setGpuSavedOk] = useState(false);
  const [gpuHealth, setGpuHealth] = useState<TryOnGpuHealth | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const clothInputRef = useRef<HTMLInputElement | null>(null);
  const personInputRef = useRef<HTMLInputElement | null>(null);
  const turnVideoInputRef = useRef<HTMLInputElement | null>(null);
  const angleInputRefs = useRef<Record<"right" | "back" | "left", HTMLInputElement | null>>({
    right: null,
    back: null,
    left: null,
  });

  const refreshGpuHealth = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const h = await api.checkTryOnHealth();
      setGpuHealth(h);
    } catch {
      // Keep last known health if backend temporarily unreachable
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  const loadBootstrap = useCallback(async () => {
    try {
      const [cfg, storeList, sessList] = await Promise.all([
        api.getTryOnConfig(),
        api.listTryOnStores(),
        api.listTryOnSessions(10),
      ]);
      setConfig(cfg);
      setGpuUrlInput(cfg.gpu_dispatch_url || "");
      if (cfg.modal_configured) {
        void refreshGpuHealth();
      } else {
        setGpuHealth({
          gpu_dispatch_url: "",
          gpu_configured: false,
          gpu_online: false,
          gpu_device: "",
          gpu_health_error: "No GPU link saved yet.",
        });
      }
      if (cfg.supported_categories.length > 0) {
        setGarmentCategory((prev) =>
          cfg.supported_categories.includes(prev) ? prev : cfg.supported_categories[0]
        );
      }
      setStores(storeList);
      if (storeList.length > 0) {
        setSelectedStoreId((prev) => prev ?? storeList[0].id);
      }
      setRecentSessions(sessList);
      if (sessList.length > 0) {
        setActiveSession((prev) => prev ?? sessList[0]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to initialize Try-On module.");
    }
  }, []);

  useEffect(() => {
    void loadBootstrap();
  }, [loadBootstrap]);

  // Dynamic attribute filters (genders, sizes, categories) fetched from live DB stock > 0
  const refreshFiltersAndCatalog = useCallback(async () => {
    setLoadingCatalog(true);
    try {
      const [fRes, items] = await Promise.all([
        api.getTryOnCatalogFilters(selectedStoreId),
        api.queryTryOnCatalog({
          store_id: selectedStoreId,
          gender: selectedGender || undefined,
          size: selectedSize || undefined,
          garment_category: catalogCategory || undefined,
          search: catalogSearch.trim() || undefined,
        }),
      ]);
      setFilters(fRes);
      setCatalogItems(items);
      if (selectedVariant && !items.some((x) => x.variant_id === selectedVariant.variant_id)) {
        setSelectedVariant(items[0] ?? null);
      } else if (!selectedVariant && items.length > 0) {
        setSelectedVariant(items[0]);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to query live catalog.");
    } finally {
      setLoadingCatalog(false);
    }
  }, [selectedStoreId, selectedGender, selectedSize, catalogCategory, catalogSearch, selectedVariant]);

  useEffect(() => {
    void refreshFiltersAndCatalog();
  }, [refreshFiltersAndCatalog]);

  // Poll active TryOnSession until terminal status
  useEffect(() => {
    if (
      !activeSession ||
      activeSession.status === "completed" ||
      activeSession.status === "failed"
    ) {
      return;
    }
    const timer = window.setInterval(() => {
      void api
        .getTryOnSession(activeSession.job_id)
        .then((updated) => {
          setActiveSession(updated);
          if (updated.status === "completed" || updated.status === "failed") {
            void api.listTryOnSessions(10).then(setRecentSessions).catch(() => undefined);
          }
        })
        .catch(() => undefined);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [activeSession]);

  const handleUploadClothFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList).filter(
      (f) => f.type.startsWith("image/") || isGlbOrGltfFile(f)
    );
    if (files.length === 0) return;
    setUploadingCloth(true);
    setClothUploadStatus("Uploading & inspecting garment files...");
    setErrorMsg(null);
    try {
      const uploaded: GarmentReferenceImage[] = [];
      for (const f of files) {
        if (isGlbOrGltfFile(f)) {
          setClothUploadStatus(`Uploading 3D model "${f.name}" & rendering 4 studio angles...`);
          // 1. Archive original .glb/.gltf cleanly in backend models storage
          try {
            await api.uploadTryOnFile(
              "models",
              f,
              f.name,
              f.name.toLowerCase().endsWith(".gltf") ? "model/gltf+json" : "model/gltf-binary"
            );
          } catch (modelErr) {
            console.warn("Optional raw 3D model archive warning:", modelErr);
          }
          // 2. Render 4 clean studio views (Front 0°, Right 90°, Back 180°, Left 270°) for CatVTON
          const renderedAngles = await renderGlbGarmentFourAngles(f, 768, 1024);
          for (const view of renderedAngles) {
            const asset = await api.uploadTryOnFile("cloth", view.blob, view.filename, "image/png");
            uploaded.push({
              url: asset.url,
              angle_hint: view.angle_hint,
              label: view.label,
            });
          }
        } else {
          setClothUploadStatus(`Uploading "${f.name || "cloth image"}"...`);
          const comp = await compressImageForUpload(f, 1600, 0.94);
          const asset = await api.uploadTryOnFile("cloth", comp.blob, comp.filename, comp.contentType);
          uploaded.push({
            url: asset.url,
            angle_hint: "auto",
            label: f.name || "Cloth Screenshot",
          });
        }
      }
      setClothRefs((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Cloth upload failed.");
    } finally {
      setUploadingCloth(false);
      setClothUploadStatus("");
    }
  };

  const handleUploadPersonFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
    if (files.length === 0) return;
    setUploadingPerson(true);
    setErrorMsg(null);
    try {
      const f = files[0];
      const comp = await compressImageForUpload(f, 1536, 0.92);
      const asset = await api.uploadTryOnFile("person", comp.blob, comp.filename, comp.contentType);
      setUserPhotoUrl(asset.url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Person/face photo upload failed.");
    } finally {
      setUploadingPerson(false);
    }
  };

  const handleUploadAnglePhoto = async (angle: "right" | "back" | "left", fileList: FileList | File[]) => {
    const f = Array.from(fileList).find((x) => x.type.startsWith("image/"));
    if (!f) return;
    setUploadingAngle(angle);
    setErrorMsg(null);
    try {
      const comp = await compressImageForUpload(f, 1536, 0.92);
      const asset = await api.uploadTryOnFile("person", comp.blob, comp.filename, comp.contentType);
      setAnglePhotos((prev) => ({ ...prev, [angle]: asset.url }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : `Failed to upload ${angle} photo.`);
    } finally {
      setUploadingAngle(null);
    }
  };

  const handleUploadTurnVideo = async (fileList: FileList | File[]) => {
    const file = Array.from(fileList).find((f) => isVideoFile(f));
    if (!file) {
      setErrorMsg("Please select a short MP4/WebM/MOV turn-around video.");
      return;
    }
    setExtractingVideo(true);
    setErrorMsg(null);
    try {
      const frames = await extractFourAnglesFromVideo(file, 1280);
      const nextAngles = { right: "", back: "", left: "" };
      for (const fr of frames) {
        const comp = await compressImageForUpload(fr.file, 1280, 0.92);
        const asset = await api.uploadTryOnFile("person", comp.blob, comp.filename, comp.contentType);
        URL.revokeObjectURL(fr.previewUrl);
        if (fr.angle === "front") {
          setUserPhotoUrl(asset.url);
        } else {
          nextAngles[fr.angle] = asset.url;
        }
      }
      setAnglePhotos(nextAngles);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not extract angles from video.");
    } finally {
      setExtractingVideo(false);
    }
  };

  const handlePaste = async (
    target: "cloth" | "person",
    e: React.ClipboardEvent<HTMLElement>
  ) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter((f): f is File => f !== null);
    if (files.length === 0) return;
    e.preventDefault();
    if (target === "cloth") {
      await handleUploadClothFiles(files);
    } else {
      await handleUploadPersonFiles(files);
    }
  };

  const handleGenerate = async () => {
    setErrorMsg(null);
    setCartSuccessMsg(null);
    if (!userPhotoUrl) {
      setErrorMsg("Please upload your face or person photo first.");
      return;
    }
    if (mode === "custom_upload" && clothRefs.length === 0) {
      setErrorMsg("Upload at least 1 cloth photo or screenshot.");
      return;
    }
    if (mode === "store_catalog" && !selectedVariant) {
      setErrorMsg("Select an in-stock garment from the store catalog.");
      return;
    }

    setSubmitting(true);
    try {
      const extraAngles = (["right", "back", "left"] as const)
        .filter((ang) => Boolean(anglePhotos[ang]))
        .map((ang) => ({ angle: ang, url: anglePhotos[ang] }));

      const sess = await api.createTryOnSession({
        source_mode: mode,
        store_id: mode === "store_catalog" ? selectedVariant?.store_id : null,
        variant_id: mode === "store_catalog" ? selectedVariant?.variant_id : null,
        garment_category:
          mode === "store_catalog"
            ? selectedVariant?.garment_category || garmentCategory
            : garmentCategory,
        selected_gender: mode === "store_catalog" ? selectedVariant?.gender : "",
        selected_size: mode === "store_catalog" ? selectedVariant?.size : "",
        user_photo_url: userPhotoUrl,
        user_photo_type: userPhotoType,
        segmentation_free: segmentationFree,
        user_angle_photos: extraAngles,
        cloth_reference_images: mode === "custom_upload" ? clothRefs : [],
      });
      setActiveSession(sess);
      setRecentSessions((prev) => [sess, ...prev.filter((x) => x.job_id !== sess.job_id)]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start Try-On job.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleRetry = async () => {
    if (!activeSession) return;
    setErrorMsg(null);
    try {
      const updated = await api.retryTryOnSession(activeSession.job_id);
      setActiveSession(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Retry failed.");
    }
  };

  const handleAddToCart = async () => {
    if (!activeSession?.variant_id) return;
    setCartBusy(true);
    setCartSuccessMsg(null);
    try {
      const res = await api.addTryOnVariantToCart({
        session_id: activeSession.id,
        variant_id: activeSession.variant_id,
        quantity: 1,
      });
      setCartSuccessMsg(
        `Added ${res.product_name} (${res.gender} · ${res.size} · SKU ${res.sku}) to cart.`
      );
      setActiveSession((prev) =>
        prev ? { ...prev, cart_added_at: new Date().toISOString() } : prev
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to add to cart.");
    } finally {
      setCartBusy(false);
    }
  };

  const handleQuickCreateCatalogEntry = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingInventory(true);
    setErrorMsg(null);
    try {
      let targetStoreId = selectedStoreId;
      if (!targetStoreId || newStoreName.trim()) {
        const slug =
          newStoreSlug.trim() ||
          newStoreName
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, "-")
            .replace(/^-|-$/g, "");
        const st = await api.createTryOnStore({
          name: newStoreName.trim(),
          slug,
          currency: "INR",
        });
        targetStoreId = st.id;
        setStores((prev) => [...prev, st]);
        setSelectedStoreId(st.id);
      }
      if (targetStoreId && newProdName.trim() && newSku.trim() && newFrontUrl.trim()) {
        const prod = await api.createTryOnProduct({
          store_id: targetStoreId,
          name: newProdName.trim(),
          brand: newProdBrand.trim(),
          garment_category: newProdCategory,
          price_cents: Math.max(0, Math.round(Number(newProdPrice || "0") * 100)),
        });
        await api.createTryOnVariant({
          product_id: prod.id,
          sku: newSku.trim(),
          gender: newGender.trim(),
          size: newSize.trim(),
          color_name: newColor.trim(),
          stock_quantity: Math.max(0, Number(newStock || "1")),
          front_image_url: newFrontUrl.trim(),
          back_image_url: newBackUrl.trim() || null,
        });
      }
      setShowInventoryForm(false);
      setNewStoreName("");
      setNewStoreSlug("");
      setNewProdName("");
      setNewSku("");
      setNewFrontUrl("");
      setNewBackUrl("");
      await refreshFiltersAndCatalog();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to save store catalog item.");
    } finally {
      setSavingInventory(false);
    }
  };

  const refinementStrength = useMemo(() => {
    const n = clothRefs.length;
    if (n === 0) return { label: "No cloth images yet", pct: 0, color: "bg-slate-700" };
    if (n === 1) return { label: "Standard Design Lock (1 ref)", pct: 55, color: "bg-sky-500" };
    if (n <= 3) return { label: `Enhanced Print & Angle Lock (${n} refs)`, pct: 80, color: "bg-indigo-500" };
    return { label: `Maximum Refinement (${n} refs)`, pct: 100, color: "bg-emerald-500" };
  }, [clothRefs.length]);

  const viewerAngles: TryOnAngleView[] = useMemo(() => {
    if (!activeSession) return [];
    return [
      { key: "front", label: "Front", degrees: "0°", url: activeSession.front_result_url },
      { key: "right", label: "Right Side", degrees: "90°", url: activeSession.right_result_url },
      { key: "back", label: "Back", degrees: "180°", url: activeSession.back_result_url },
      { key: "left", label: "Left Side", degrees: "270°", url: activeSession.left_result_url },
    ];
  }, [activeSession]);

  return (
    <div className="space-y-6">
      {/* Header & Mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Shirt className="h-5 w-5 text-indigo-400" />
            360° AI Virtual Try-On Studio
          </h1>
          <p className="text-xs text-slate-400">
            Upload unlimited cloth photos, screenshots, or 3D .glb garment models + your real photo(s) or a 3-sec turn-around video for 100% real-hair FASHN VTON v1.5 try-on.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs">
            <button
              type="button"
              onClick={() => setMode("custom_upload")}
              className={`flex items-center gap-1.5 rounded-lg px-3.5 py-2 font-semibold transition-colors ${
                mode === "custom_upload"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <Upload className="h-3.5 w-3.5" />
              Upload Any Cloth (Multi-Image)
            </button>
            <button
              type="button"
              onClick={() => setMode("store_catalog")}
              className={`flex items-center gap-1.5 rounded-lg px-3.5 py-2 font-semibold transition-colors ${
                mode === "store_catalog"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <StoreIcon className="h-3.5 w-3.5" />
              Store Live Inventory ({filters.total_in_stock_variants})
            </button>
          </div>
        </div>
      </div>

      {/* Live 3-State GPU Worker Bar (Zero .env Editing Required!) */}
      <div
        className={`space-y-2.5 rounded-xl border p-3.5 text-xs ${
          gpuHealth?.gpu_online
            ? "border-emerald-500/35 bg-slate-900/90"
            : config?.modal_configured
            ? "border-rose-500/45 bg-rose-950/20"
            : "border-amber-500/40 bg-amber-950/20"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-slate-300">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                gpuHealth?.gpu_online
                  ? "bg-emerald-400"
                  : config?.modal_configured
                  ? "bg-rose-500"
                  : "bg-amber-400"
              }`}
            />
            <span className="font-semibold text-white">Colab / Modal GPU Link:</span>
            {gpuHealth?.gpu_online ? (
              <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                Online · {gpuHealth.gpu_device || "GPU Ready"}
              </span>
            ) : config?.modal_configured ? (
              <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-300">
                {checkingHealth ? "Checking..." : "Offline / Expired Link"}
              </span>
            ) : (
              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                Not Configured
              </span>
            )}
          </div>

          <form
            onSubmit={async (e) => {
              e.preventDefault();
              setSavingGpuUrl(true);
              setGpuSavedOk(false);
              setErrorMsg(null);
              try {
                const updated = await api.updateTryOnConfig(gpuUrlInput);
                setConfig(updated);
                setGpuUrlInput(updated.gpu_dispatch_url || "");
                setGpuHealth({
                  gpu_dispatch_url: updated.gpu_dispatch_url || "",
                  gpu_configured: updated.modal_configured,
                  gpu_online: Boolean(updated.gpu_online),
                  gpu_device: updated.gpu_device || "",
                  gpu_health_error: updated.gpu_health_error || "",
                });
                setGpuSavedOk(true);
                window.setTimeout(() => setGpuSavedOk(false), 3000);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to save GPU URL.");
              } finally {
                setSavingGpuUrl(false);
              }
            }}
            className="flex flex-1 flex-wrap items-center gap-2 sm:max-w-2xl"
          >
            <input
              type="text"
              value={gpuUrlInput}
              onChange={(e) => setGpuUrlInput(e.target.value)}
              placeholder="Paste live Colab / ngrok / Modal URL here..."
              className="min-w-[220px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white placeholder:text-slate-500"
            />
            <button
              type="submit"
              disabled={savingGpuUrl}
              className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {savingGpuUrl ? "Checking..." : gpuSavedOk ? "Saved!" : "Save GPU URL"}
            </button>
            <button
              type="button"
              disabled={checkingHealth || !config?.modal_configured}
              onClick={() => void refreshGpuHealth()}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-45"
              title="Re-test GPU connection"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? "animate-spin" : ""}`} />
              Test Link
            </button>
            {config?.colab_notebook_url && (
              <a
                href={config.colab_notebook_url}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open Colab T4
              </a>
            )}
          </form>
        </div>

        {!gpuHealth?.gpu_online && gpuHealth?.gpu_health_error && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-rose-200">
            <span>{gpuHealth.gpu_health_error}</span>
            <span className="text-slate-400">
              Tip: Add free NGROK_AUTHTOKEN + NGROK_DOMAIN in Colab Secrets so your URL stays permanent every day.
            </span>
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-rose-500/50 bg-rose-950/40 p-3 text-xs text-rose-200">
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            {errorMsg}
          </span>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="text-rose-300 hover:text-white"
          >
            Dismiss
          </button>
        </div>
      )}

      {cartSuccessMsg && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/40 p-3 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>{cartSuccessMsg}</span>
        </div>
      )}

      {/* Main Split Studio */}
      <div className="grid gap-6 lg:grid-cols-[440px_1fr]">
        {/* Left Column: Step 1 (Cloth) + Step 2 (User Face / Body) */}
        <div className="space-y-5">
          {mode === "custom_upload" ? (
            <section
              tabIndex={0}
              onPaste={(e) => void handlePaste("cloth", e)}
              className="rounded-2xl border border-slate-800 bg-slate-900 p-4 space-y-4 outline-none focus:border-indigo-500/60"
            >
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                    <Layers className="h-4 w-4 text-indigo-400" />
                    Step 1 — Upload Cloth Photos / Screenshots / 3D .GLB
                  </h2>
                  <p className="text-[11px] text-slate-400">
                    Supports unlimited images AND 3D .glb/.gltf models (auto-renders Front, Right, Back &amp; Left views).
                  </p>
                </div>
                <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-300">
                  {clothRefs.length} uploaded
                </span>
              </div>

              {/* Garment Category driven dynamically from /api/tryon/config */}
              <div>
                <label className="mb-1.5 block text-[11px] font-medium text-slate-400">
                  Garment Type
                </label>
                <div className="flex flex-wrap gap-1.5">
                  {(config?.supported_categories || ["upper_body", "lower_body", "full_body", "overall"]).map(
                    (cat) => (
                      <button
                        key={cat}
                        type="button"
                        onClick={() => setGarmentCategory(cat)}
                        className={`rounded-lg border px-2.5 py-1 text-xs font-medium capitalize transition-colors ${
                          garmentCategory === cat
                            ? "border-indigo-500 bg-indigo-600 text-white"
                            : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                        }`}
                      >
                        {cat.replace("_", " ")}
                      </button>
                    )
                  )}
                </div>
              </div>

              {/* Drop / Paste Zone */}
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  if (e.dataTransfer.files?.length) {
                    void handleUploadClothFiles(e.dataTransfer.files);
                  }
                }}
                onClick={() => clothInputRef.current?.click()}
                className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-5 text-center transition-colors hover:border-indigo-500 hover:bg-slate-950"
              >
                <input
                  ref={clothInputRef}
                  type="file"
                  accept="image/*,.glb,.gltf,model/gltf-binary,model/gltf+json"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files?.length) {
                      void handleUploadClothFiles(e.target.files);
                      e.target.value = "";
                    }
                  }}
                />
                {uploadingCloth ? (
                  <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
                ) : (
                  <Upload className="h-6 w-6 text-indigo-400" />
                )}
                <div className="mt-2 text-xs font-semibold text-white">
                  {uploadingCloth
                    ? clothUploadStatus || "Uploading & processing garment files..."
                    : "Click, drop, or paste (Ctrl+V) cloth images or 3D .glb files"}
                </div>
                <div className="mt-0.5 flex flex-wrap items-center justify-center gap-2 text-[11px] text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    <ClipboardPaste className="h-3 w-3" />
                    PNG / JPG / WebP screenshots
                  </span>
                  <span>·</span>
                  <span className="inline-flex items-center gap-1 text-cyan-300">
                    <Box className="h-3 w-3" />
                    3D .GLB / .GLTF (auto 4-angle studio render)
                  </span>
                </div>
              </div>

              {/* Refinement Strength Meter */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-400">Model Design Refinement</span>
                  <span className="font-semibold text-slate-200">{refinementStrength.label}</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-300 ${refinementStrength.color}`}
                    style={{ width: `${refinementStrength.pct}%` }}
                  />
                </div>
              </div>

              {/* Uploaded Cloth Grid with Role Selector */}
              {clothRefs.length > 0 && (
                <div className="grid grid-cols-2 gap-2.5 max-h-[280px] overflow-y-auto pr-1">
                  {clothRefs.map((ref, idx) => (
                    <div
                      key={`${ref.url}-${idx}`}
                      className="rounded-xl border border-slate-800 bg-slate-950 p-2 space-y-1.5"
                    >
                      <div className="relative h-28 overflow-hidden rounded-lg bg-slate-900">
                        <img
                          src={ref.url}
                          alt={`Uploaded cloth ${idx + 1}`}
                          className="h-full w-full object-contain"
                        />
                        {ref.label?.includes("3D ") && (
                          <span className="absolute top-1 left-1 inline-flex items-center gap-0.5 rounded bg-cyan-500/90 px-1.5 py-0.5 text-[9px] font-bold text-slate-950">
                            <Box className="h-2.5 w-2.5" />
                            3D GLB
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            setClothRefs((prev) => prev.filter((_, i) => i !== idx))
                          }
                          className="absolute top-1 right-1 rounded-md bg-slate-950/85 p-1 text-slate-300 hover:text-rose-400"
                          title="Remove image"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                      <select
                        value={ref.angle_hint}
                        onChange={(e) => {
                          const val = e.target.value as GarmentAngleHint;
                          setClothRefs((prev) =>
                            prev.map((item, i) =>
                              i === idx ? { ...item, angle_hint: val } : item
                            )
                          );
                        }}
                        className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
                      >
                        <option value="auto">Auto Angle</option>
                        <option value="front">Front View</option>
                        <option value="back">Back View</option>
                        <option value="side">Side View</option>
                        <option value="detail">Print / Fabric Detail</option>
                      </select>
                    </div>
                  ))}
                </div>
              )}
            </section>
          ) : (
            <section className="rounded-2xl border border-slate-800 bg-slate-900 p-4 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                    <StoreIcon className="h-4 w-4 text-indigo-400" />
                    Step 1 — Store Live Filtered Inventory
                  </h2>
                  <p className="text-[11px] text-slate-400">
                    Queries only in-stock variants (stock &gt; 0) matching Gender &amp; Size.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowInventoryForm((v) => !v)}
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
                >
                  <Plus className="h-3 w-3" />
                  Add Store / SKU
                </button>
              </div>

              {showInventoryForm && (
                <form
                  onSubmit={(e) => void handleQuickCreateCatalogEntry(e)}
                  className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-2.5 text-xs"
                >
                  <div className="font-semibold text-indigo-300">
                    Add Store / In-Stock Product SKU
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <input
                      placeholder="New Store Name (if creating)"
                      value={newStoreName}
                      onChange={(e) => setNewStoreName(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Store Slug (e.g. urban-wear)"
                      value={newStoreSlug}
                      onChange={(e) => setNewStoreSlug(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Product Name"
                      value={newProdName}
                      onChange={(e) => setNewProdName(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Brand"
                      value={newProdBrand}
                      onChange={(e) => setNewProdBrand(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <select
                      value={newProdCategory}
                      onChange={(e) => setNewProdCategory(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    >
                      {(config?.supported_categories || ["upper_body", "lower_body", "full_body", "overall"]).map(
                        (c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        )
                      )}
                    </select>
                    <input
                      type="number"
                      placeholder="Price"
                      value={newProdPrice}
                      onChange={(e) => setNewProdPrice(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="SKU Code"
                      value={newSku}
                      onChange={(e) => setNewSku(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Gender (e.g. Men/Women)"
                      value={newGender}
                      onChange={(e) => setNewGender(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Size (e.g. M/L/XL)"
                      value={newSize}
                      onChange={(e) => setNewSize(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      type="number"
                      placeholder="Stock Qty"
                      value={newStock}
                      onChange={(e) => setNewStock(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Color Name"
                      value={newColor}
                      onChange={(e) => setNewColor(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                    <input
                      placeholder="Front Garment URL"
                      value={newFrontUrl}
                      onChange={(e) => setNewFrontUrl(e.target.value)}
                      className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                    />
                  </div>
                  <input
                    placeholder="Optional Back Garment URL"
                    value={newBackUrl}
                    onChange={(e) => setNewBackUrl(e.target.value)}
                    className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white"
                  />
                  <button
                    type="submit"
                    disabled={savingInventory}
                    className="w-full rounded-lg bg-indigo-600 py-1.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                  >
                    {savingInventory ? "Saving..." : "Save to Store Inventory"}
                  </button>
                </form>
              )}

              {/* Dynamic Store / Gender / Size / Search Controls */}
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={selectedStoreId ?? ""}
                  onChange={(e) =>
                    setSelectedStoreId(e.target.value ? Number(e.target.value) : null)
                  }
                  className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">All Active Stores</option>
                  {stores.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
                <div className="relative">
                  <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-slate-400" />
                  <input
                    value={catalogSearch}
                    onChange={(e) => setCatalogSearch(e.target.value)}
                    placeholder="Search SKU or outfit..."
                    className="w-full rounded-lg border border-slate-800 bg-slate-950 py-1.5 pr-2.5 pl-8 text-xs text-white"
                  />
                </div>
                <select
                  value={selectedGender}
                  onChange={(e) => setSelectedGender(e.target.value)}
                  className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">All Genders ({filters.genders.length})</option>
                  {filters.genders.map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </select>
                <select
                  value={selectedSize}
                  onChange={(e) => setSelectedSize(e.target.value)}
                  className="rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">All In-Stock Sizes ({filters.sizes.length})</option>
                  {filters.sizes.map((sz) => (
                    <option key={sz} value={sz}>
                      {sz}
                    </option>
                  ))}
                </select>
              </div>

              {filters.categories.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => setCatalogCategory("")}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium ${
                      catalogCategory === ""
                        ? "border-indigo-500 bg-indigo-600 text-white"
                        : "border-slate-700 bg-slate-800 text-slate-300"
                    }`}
                  >
                    All Categories
                  </button>
                  {filters.categories.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setCatalogCategory(cat)}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium capitalize ${
                        catalogCategory === cat
                          ? "border-indigo-500 bg-indigo-600 text-white"
                          : "border-slate-700 bg-slate-800 text-slate-300"
                      }`}
                    >
                      {cat.replace("_", " ")}
                    </button>
                  ))}
                </div>
              )}

              {/* Live In-Stock Catalog Grid */}
              <div className="max-h-[280px] space-y-2 overflow-y-auto pr-1">
                {loadingCatalog ? (
                  <div className="flex items-center justify-center py-8 text-xs text-slate-400">
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    Loading live inventory...
                  </div>
                ) : catalogItems.length === 0 ? (
                  <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-5 text-center text-xs text-slate-400">
                    No matching in-stock variants found. Add a store/SKU above or switch to{" "}
                    <button
                      type="button"
                      onClick={() => setMode("custom_upload")}
                      className="font-semibold text-indigo-400 underline"
                    >
                      Upload Any Cloth
                    </button>
                    .
                  </div>
                ) : (
                  catalogItems.map((item) => {
                    const isSel = selectedVariant?.variant_id === item.variant_id;
                    return (
                      <button
                        key={item.variant_id}
                        type="button"
                        onClick={() => setSelectedVariant(item)}
                        className={`flex w-full items-center gap-3 rounded-xl border p-2.5 text-left transition-colors ${
                          isSel
                            ? "border-indigo-500 bg-indigo-950/35"
                            : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                        }`}
                      >
                        <img
                          src={item.front_image_url}
                          alt={item.product_name}
                          className="h-16 w-14 shrink-0 rounded-lg bg-slate-900 object-contain"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-semibold text-white">
                            {item.product_name}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {item.gender} · Size {item.size} · Stock: {item.stock_quantity}
                          </div>
                          <div className="mt-1 flex items-center justify-between text-[11px]">
                            <span className="font-semibold text-indigo-300">
                              {formatMoney(item.price_cents, item.currency)}
                            </span>
                            <span className="text-slate-500">{item.sku}</span>
                          </div>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </section>
          )}

          {/* Step 2: Upload User Face / Body Photo */}
          <section
            tabIndex={0}
            onPaste={(e) => void handlePaste("person", e)}
            className="rounded-2xl border border-slate-800 bg-slate-900 p-4 space-y-3.5 outline-none focus:border-indigo-500/60"
          >
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <UserCheck className="h-4 w-4 text-emerald-400" />
                  Step 2 — Upload User Face or Body Photo
                </h2>
                <p className="text-[11px] text-slate-400">
                  Identity, skin tone &amp; hair are locked onto all 4 generated angles.
                </p>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  ["auto", "Auto Detect"],
                  ["face_portrait", "Face / Selfie Portrait"],
                  ["full_or_half_body", "Full / Half Body"],
                ] as [UserPhotoType, string][]
              ).map(([val, lbl]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setUserPhotoType(val)}
                  className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    userPhotoType === val
                      ? "border-emerald-500 bg-emerald-600 text-white"
                      : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/60 px-3 py-2">
              <div className="text-[11px] font-medium text-slate-300">Fit Mode</div>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setSegmentationFree(true)}
                  className={`rounded-lg border px-2.5 py-1 text-[10px] font-semibold transition-colors ${
                    segmentationFree
                      ? "border-indigo-500 bg-indigo-600 text-white"
                      : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                  }`}
                >
                  Maskless Natural (Recommended)
                </button>
                <button
                  type="button"
                  onClick={() => setSegmentationFree(false)}
                  className={`rounded-lg border px-2.5 py-1 text-[10px] font-semibold transition-colors ${
                    !segmentationFree
                      ? "border-amber-500 bg-amber-600 text-white"
                      : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
                  }`}
                >
                  Full Erase
                </button>
              </div>
            </div>

            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (e.dataTransfer.files?.length) {
                  void handleUploadPersonFiles(e.dataTransfer.files);
                }
              }}
              onClick={() => personInputRef.current?.click()}
              className="flex cursor-pointer items-center gap-3 rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-3.5 transition-colors hover:border-emerald-500"
            >
              <input
                ref={personInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  if (e.target.files?.length) {
                    void handleUploadPersonFiles(e.target.files);
                    e.target.value = "";
                  }
                }}
              />
              {userPhotoUrl ? (
                <img
                  src={userPhotoUrl}
                  alt="Uploaded user"
                  className="h-20 w-20 shrink-0 rounded-lg border border-slate-700 object-cover"
                />
              ) : (
                <div className="flex h-20 w-20 shrink-0 items-center justify-center rounded-lg border border-slate-800 bg-slate-900">
                  {uploadingPerson ? (
                    <Loader2 className="h-5 w-5 animate-spin text-emerald-400" />
                  ) : (
                    <Upload className="h-5 w-5 text-emerald-400" />
                  )}
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold text-white">
                  {uploadingPerson
                    ? "Compressing & uploading..."
                    : userPhotoUrl
                    ? "Person photo ready — click or drop to replace"
                    : "Drop, paste (Ctrl+V), or browse face/person photo"}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-400">
                  Supports close-up face selfies (AI builds matching studio body) or full/half body photos.
                </div>
              </div>
            </div>

            {/* Optional Real 360° Mode: 3-sec Turn Video OR Right / Back / Left Real Photos */}
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-[11px] font-semibold text-emerald-300">
                    Real 360° Angles (Optional — 100% Real Hair &amp; Back)
                  </div>
                  <div className="text-[10px] text-slate-400">
                    No fake AI side/back hair! Upload a 3-sec turn video or add side/back photos.
                  </div>
                </div>
                <div>
                  <input
                    ref={turnVideoInputRef}
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      if (e.target.files?.length) {
                        void handleUploadTurnVideo(e.target.files);
                        e.target.value = "";
                      }
                    }}
                  />
                  <button
                    type="button"
                    disabled={extractingVideo || uploadingPerson}
                    onClick={() => turnVideoInputRef.current?.click()}
                    className="flex items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-50"
                  >
                    {extractingVideo ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Upload className="h-3.5 w-3.5" />
                    )}
                    {extractingVideo ? "Extracting 4 angles..." : "Upload 3s Turn Video"}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    ["right", "Right (90°)"],
                    ["back", "Back (180°)"],
                    ["left", "Left (270°)"],
                  ] as const
                ).map(([ang, lbl]) => {
                  const url = anglePhotos[ang];
                  return (
                    <div
                      key={ang}
                      className="relative flex flex-col items-center rounded-lg border border-dashed border-slate-700 bg-slate-900/70 p-2 text-center"
                    >
                      <input
                        ref={(el) => {
                          angleInputRefs.current[ang] = el;
                        }}
                        type="file"
                        accept="image/*"
                        className="hidden"
                        onChange={(e) => {
                          if (e.target.files?.length) {
                            void handleUploadAnglePhoto(ang, e.target.files);
                            e.target.value = "";
                          }
                        }}
                      />
                      {url ? (
                        <>
                          <img
                            src={url}
                            alt={lbl}
                            onClick={() => angleInputRefs.current[ang]?.click()}
                            className="h-16 w-full cursor-pointer rounded object-cover"
                          />
                          <button
                            type="button"
                            onClick={() => setAnglePhotos((p) => ({ ...p, [ang]: "" }))}
                            className="absolute right-1 top-1 rounded bg-slate-950/80 p-0.5 text-slate-300 hover:text-rose-400"
                            title={`Remove ${lbl}`}
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          onClick={() => angleInputRefs.current[ang]?.click()}
                          className="flex h-16 w-full flex-col items-center justify-center gap-1 rounded text-[10px] text-slate-400 hover:text-emerald-300"
                        >
                          {uploadingAngle === ang ? (
                            <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
                          ) : (
                            <Plus className="h-4 w-4" />
                          )}
                          <span>{lbl}</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            <button
              type="button"
              disabled={submitting || uploadingCloth || uploadingPerson || extractingVideo}
              onClick={() => void handleGenerate()}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-3 text-sm font-semibold text-white shadow-lg transition-colors hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {submitting
                ? "Submitting to Modal GPU..."
                : "Generate 4 Angles (Front, Right, Back, Left)"}
            </button>
          </section>
        </div>

        {/* Right Column: Progress Tracker + 360° Interactive Viewer + Session History */}
        <div className="space-y-5">
          {activeSession ? (
            <>
              {/* Live Job Status Pipeline */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {activeSession.status === "completed" ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    ) : activeSession.status === "failed" ? (
                      <AlertCircle className="h-4 w-4 text-rose-400" />
                    ) : (
                      <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
                    )}
                    <span className="text-xs font-semibold uppercase tracking-wide text-white">
                      {activeSession.status.replace("_", " ")}
                    </span>
                    <span className="text-xs text-slate-400">
                      · {activeSession.progress_percent}%
                    </span>
                  </div>

                  {activeSession.status === "failed" && (
                    <button
                      type="button"
                      onClick={() => void handleRetry()}
                      className="flex items-center gap-1 rounded-lg bg-amber-600 px-3 py-1 text-xs font-semibold text-white hover:bg-amber-500"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      Retry Job
                    </button>
                  )}
                </div>

                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-300 ${
                      activeSession.status === "failed"
                        ? "bg-rose-500"
                        : activeSession.status === "completed"
                        ? "bg-emerald-500"
                        : "bg-indigo-500"
                    }`}
                    style={{ width: `${activeSession.progress_percent}%` }}
                  />
                </div>

                <div className="text-xs text-slate-300">
                  {activeSession.error_message || activeSession.status_message}
                </div>
              </div>

              {/* 4-Angle 360° Interactive Carousel */}
              {activeSession.status === "completed" ? (
                <TryOn360Viewer
                  views={viewerAngles}
                  clothReferences={activeSession.cloth_reference_images}
                  onAddToCart={
                    activeSession.variant_id ? () => void handleAddToCart() : undefined
                  }
                  addingToCart={cartBusy}
                  addedToCart={Boolean(activeSession.cart_added_at)}
                />
              ) : (
                <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center">
                  <Shirt className="h-10 w-10 text-slate-600" />
                  <div className="mt-3 text-sm font-semibold text-slate-200">
                    {activeSession.status === "failed"
                      ? "Job did not complete"
                      : "Generating 4 Consistent Angles on Modal GPU..."}
                  </div>
                  <p className="mt-1 max-w-md text-xs text-slate-400">
                    {activeSession.status === "failed"
                      ? activeSession.error_message
                      : "Keeping 100% of your REAL hair, face & smile pixels -> draping garment via FASHN VTON v1.5."}
                  </p>
                </div>
              )}
            </>
          ) : (
            <div className="flex min-h-[460px] flex-col items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-400">
                <Sparkles className="h-7 w-7" />
              </div>
              <h3 className="mt-4 text-base font-semibold text-white">
                Ready for 360° Exact-Design Virtual Try-On
              </h3>
              <p className="mt-1.5 max-w-md text-xs text-slate-400">
                Upload 1 or multiple cloth photos/screenshots on the left (more images lock logos, prints &amp; back designs better), add your face or person photo, and inspect Front, Left, Right &amp; Back views in a drag-to-spin viewer.
              </p>
            </div>
          )}

          {/* Recent Try-On Sessions */}
          {recentSessions.length > 0 && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900 p-4 space-y-2.5">
              <div className="text-xs font-semibold text-slate-300">
                Recent Try-On Sessions ({recentSessions.length})
              </div>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {recentSessions.map((s) => (
                  <button
                    key={s.job_id}
                    type="button"
                    onClick={() => setActiveSession(s)}
                    className={`flex items-center gap-2.5 rounded-xl border p-2 text-left transition-colors ${
                      activeSession?.job_id === s.job_id
                        ? "border-indigo-500 bg-indigo-950/35"
                        : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                    }`}
                  >
                    <img
                      src={s.front_result_url || s.user_photo_url}
                      alt={s.job_id}
                      className="h-12 w-12 shrink-0 rounded-lg bg-slate-900 object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[11px] font-semibold text-white capitalize">
                        {s.garment_category.replace("_", " ")} · {s.cloth_reference_images.length} ref(s)
                      </div>
                      <div className="text-[10px] text-slate-400 capitalize">
                        {s.status.replace("_", " ")} ({s.progress_percent}%)
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
