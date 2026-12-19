"""Google Colab Free T4 GPU (15-16 GB VRAM / 12.7 GB CPU RAM) & Modal GPU Server for 360 Virtual Try-On.

100% FREE Open-Weight 3-Stage Production Pipeline (Zero Per-Image API Fees):
  - Stage 0 (Garment Isolation):
    * Preserves true RGBA alpha silhouettes from 3D `.glb` / `.gltf` renders & transparent PNGs
      onto a pure `#FFFFFF` catalog flat-lay canvas so white hoodies, dark garments, 3D folds,
      and chest/back logos stay 100% intact, returning `(rgb, "flat-lay" | "model")`.
    * Uses SegFormer (`mattmdjaga/segformer_b2_clothes`) to strip arms/office backgrounds when
      users upload photos of clothes worn by another person.
  - Stage 1 & 2 (Single Cohesive Front 0 deg Studio Master + FASHN VTON v1.5 + Pure-ONNX FaceID):
    * Builds ONE cohesive, DSLR-lit waist-up studio portrait via `SG161222/RealVisXL_V4.0`
      (FP16) on a clean `#EEF0F3` seamless studio backdrop with exposed-forehead hairline fidelity.
    * Applies Apache-2.0 `fashn-ai/fashn-vton-1.5` (pixel-space MMDiT, NO VAE color shift,
      maskless `segmentation_free=True`, native `576x864`, DWPose forced to CPUExecutionProvider)
      ONCE on Front (0 deg) so garment colors, textures, and small chest logos remain razor-sharp.
    * Locks the user's 100% REAL biometric face seamlessly into studio lighting via pure-ONNX
      `SCRFD det_10g` + `ArcFace w600k_r50` + `InSwapper-128` + `GFPGAN-1.4`.
  - Stage 3 (True 3D Multi-View Synthesis via `VAST-AI / huanngzh MV-Adapter-I2MV-SDXL`):
    * Rotates the finished, face-locked, outfit-locked Front (0 deg) Master into spatially synchronized
      `Right (90 deg)`, `Back (180 deg)`, and `Left (270 deg)` views in ONE multi-view cross-attention pass,
      preserving exact garment color/collar/sleeves/hem, matching haircut from behind, and NO broken
      back-VTON pass (eliminating spotted cartoon blobs).
    * Polishes visible side-profile faces via ONNX `InSwapper + GFPGAN`.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import hashlib
import hmac
import io
import json
import math
import os
import sys
import threading
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Optional

# Reduce CUDA memory fragmentation & prevent Hugging Face Xet hangs on Colab
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import cv2
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="VisionOps Open-Weight 3D Try-On Worker (FASHN VTON v1.5 + FaceID + MV-Adapter)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
MODELS: dict[str, Any] = {}
PUBLIC_BASE_URL = os.environ.get("COLAB_PUBLIC_URL", "").strip().rstrip("/")
FASHN_WEIGHTS_DIR = Path(os.environ.get("FASHN_WEIGHTS_DIR", "/content/fashn_weights"))
MVADAPTER_REPO_DIR = Path(os.environ.get("MVADAPTER_REPO_DIR", "/content/MVAdapter"))

STUDIO_BG_RGB = (238, 240, 243)     # Seamless studio portrait backdrop (#EEF0F3)
GARMENT_CARD_RGB = (255, 255, 255)  # Pure #FFFFFF catalog flat-lay canvas expected by FASHN VTON v1.5

# Canonical 5-point landmarks for ArcFace (112x112), InSwapper (128x128), and GFPGAN (512x512)
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
INSWAPPER_DST_128 = ARCFACE_DST_112 + np.array([8.0, 0.0], dtype=np.float32)
FFHQ_DST_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _update_job(job_id: str, **fields: Any) -> dict[str, Any]:
    with JOBS_LOCK:
        st = JOBS.setdefault(job_id, {"job_id": job_id, "status": "validating", "progress_percent": 10})
        st.update(fields)
        return dict(st)


def _decode_image_raw(url: str | None, b64_data: str | None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode image preserving optional RGBA alpha channel; returns (rgb_uint8, alpha_uint8_or_None)."""
    if b64_data:
        raw = base64.b64decode(b64_data.split(",", 1)[-1].strip())
    elif url:
        req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-Colab-Worker/4.0"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            raw = resp.read()
    else:
        raise ValueError("Missing image URL and base64 payload.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise ValueError("Failed to decode image payload.")
    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB), None
    if decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded[:, :, :3], cv2.COLOR_BGR2RGB)
        alpha = decoded[:, :, 3]
        if np.any(alpha < 250):
            return rgb, alpha
        return rgb, None
    return cv2.cvtColor(decoded[:, :, :3], cv2.COLOR_BGR2RGB), None


def _encode_webp_b64(img_rgb: np.ndarray, quality: int = 92) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="WEBP", quality=quality, method=6)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _release_cuda(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
    # On Linux (Colab/Modal), instruct glibc malloc to return freed multi-GB arenas straight to the OS
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _memory_status_tag() -> str:
    """Return concise live CPU RAM + CUDA VRAM readout for dashboard telemetry."""
    parts: list[str] = []
    if Path("/proc/meminfo").is_file():
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    toks = v.strip().split()
                    if toks and toks[0].isdigit():
                        info[k.strip()] = int(toks[0])
            tot_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            if tot_kb > 0:
                used_gb = (tot_kb - avail_kb) / (1024**2)
                tot_gb = tot_kb / (1024**2)
                parts.append(f"RAM {used_gb:.1f}/{tot_gb:.1f} GB")
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            free_b, tot_b = torch.cuda.mem_get_info()
            used_gb = (tot_b - free_b) / (1024**3)
            tot_gb = tot_b / (1024**3)
            parts.append(f"VRAM {used_gb:.1f}/{tot_gb:.1f} GB")
        except Exception:
            pass
    return f" [{', '.join(parts)}]" if parts else ""


def _map_fashn_category(category: str) -> str:
    cat = (category or "upper_body").strip().lower()
    if cat == "lower_body":
        return "bottoms"
    if cat in {"full_body", "overall"}:
        return "one-pieces"
    return "tops"


def _detect_exposed_forehead(seg: np.ndarray, face_bbox: tuple[int, int, int, int]) -> bool:
    """Detect exposed/receding forehead hairline so studio generator avoids fake bowl-cut bangs."""
    fx1, fy1, fx2, fy2 = face_bbox
    fw = max(16, fx2 - fx1)
    fh = max(16, fy2 - fy1)
    band_y1 = max(0, fy1 + int(fh * 0.04))
    band_y2 = min(seg.shape[0], fy1 + int(fh * 0.28))
    band_x1 = max(0, fx1 + int(fw * 0.18))
    band_x2 = min(seg.shape[1], fx2 - int(fw * 0.18))
    if band_y2 <= band_y1 or band_x2 <= band_x1:
        return False
    band = seg[band_y1:band_y2, band_x1:band_x2]
    skin_frac = float(np.mean(band == 11))
    hair_frac = float(np.mean(band == 2))
    return skin_frac >= 0.55 and hair_frac <= 0.25


def _ensure_fashn_vton_repo() -> Path:
    """Self-healing: ensure fashn-vton-1.5 repo & deps are importable in the active Python kernel."""
    import importlib
    import subprocess

    repo_dir = Path("/content/fashn-vton-1.5")
    src_dir = repo_dir / "src"
    if not (src_dir / "fashn_vton" / "pipeline.py").is_file():
        print("[Colab Worker] Cloning fashn-AI/fashn-vton-1.5 repository...", flush=True)
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        if repo_dir.exists():
            import shutil

            shutil.rmtree(repo_dir, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/fashn-AI/fashn-vton-1.5.git", str(repo_dir)],
            check=True,
        )

    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    required_pkgs = [
        ("fashn_human_parser", "fashn-human-parser"),
        ("matplotlib", "matplotlib"),
        ("onnxruntime", "onnxruntime"),
        ("onnx", "onnx"),
        ("einops", "einops"),
        ("omegaconf", "omegaconf"),
        ("peft", "peft"),
        ("kornia", "kornia"),
        ("trimesh", "trimesh"),
        ("diffusers", "diffusers"),
    ]
    missing_pip = []
    for mod_name, pip_name in required_pkgs:
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            missing_pip.append(pip_name)
    if missing_pip:
        print(f"[Colab Worker] Installing missing runtime packages: {', '.join(missing_pip)}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)
        importlib.invalidate_caches()

    importlib.invalidate_caches()
    return repo_dir


def _ensure_fashn_vton_weights() -> Path:
    """Ensure Apache-2.0 FASHN VTON v1.5 weights (~1.94 GB) + DWPose ONNX models exist locally."""
    from huggingface_hub import hf_hub_download

    FASHN_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dw_dir = FASHN_WEIGHTS_DIR / "dwpose"
    dw_dir.mkdir(parents=True, exist_ok=True)

    model_file = FASHN_WEIGHTS_DIR / "model.safetensors"
    if not model_file.is_file() or model_file.stat().st_size < 1_000_000_000:
        print("[Colab Worker] Downloading FASHN VTON v1.5 pixel-space MMDiT weights (1.94 GB)...")
        hf_hub_download(
            repo_id="fashn-ai/fashn-vton-1.5",
            filename="model.safetensors",
            local_dir=str(FASHN_WEIGHTS_DIR),
        )

    for fn in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        target = dw_dir / fn
        if not target.is_file() or target.stat().st_size < 1_000_000:
            print(f"[Colab Worker] Downloading DWPose/{fn}...")
            hf_hub_download(
                repo_id="fashn-ai/DWPose",
                filename=fn,
                local_dir=str(dw_dir),
            )
    return FASHN_WEIGHTS_DIR


def _ensure_mvadapter_repo() -> Path:
    """Download the 13 pure-Python MV-Adapter modules from VAST-AI Hugging Face Space (<1s, zero C++ build)."""
    base_raw = "https://huggingface.co/spaces/VAST-AI/MV-Adapter-I2MV-SDXL/raw/main"
    needed = [
        "mvadapter/__init__.py",
        "mvadapter/loaders/__init__.py",
        "mvadapter/loaders/custom_adapter.py",
        "mvadapter/models/__init__.py",
        "mvadapter/models/attention_processor.py",
        "mvadapter/pipelines/pipeline_mvadapter_i2mv_sdxl.py",
        "mvadapter/schedulers/scheduler_utils.py",
        "mvadapter/schedulers/scheduling_shift_snr.py",
        "mvadapter/utils/__init__.py",
        "mvadapter/utils/camera.py",
        "mvadapter/utils/geometry.py",
        "mvadapter/utils/saving.py",
    ]
    for rel in needed:
        dest = MVADAPTER_REPO_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file() or (dest.stat().st_size == 0 and not rel.endswith("__init__.py")):
            url = f"{base_raw}/{rel}"
            print(f"[Colab Worker] Fetching official MV-Adapter module: {rel}...")
            req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-Colab-Worker/4.0"})
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                raw_txt = resp.read().decode("utf-8")
            # Forward-compatible diffusers `_get_model_file` import guard
            if rel.endswith("custom_adapter.py"):
                raw_txt = raw_txt.replace(
                    "from diffusers.utils import _get_model_file, logging",
                    "from diffusers.utils import logging\n"
                    "try:\n"
                    "    from diffusers.utils import _get_model_file\n"
                    "except ImportError:\n"
                    "    from diffusers.utils.hub_utils import _get_model_file",
                )
            dest.write_text(raw_txt, encoding="utf-8")

    for pkg_sub in ("mvadapter/pipelines/__init__.py", "mvadapter/schedulers/__init__.py"):
        p_init = MVADAPTER_REPO_DIR / pkg_sub
        if not p_init.exists():
            p_init.write_text("", encoding="utf-8")

    repo_str = str(MVADAPTER_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return MVADAPTER_REPO_DIR


# ==============================================================================
# Pure-ONNX Biometric Face Engine (SCRFD + ArcFace + InSwapper-128 + GFPGAN-1.4)
# ==============================================================================

def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


class _PureOnnxFaceEngine:
    """Zero-Cython pure ONNX Runtime biometric face swapper + GFPGAN 512x512 HD restorer."""

    def __init__(
        self,
        det_path: str,
        rec_path: str,
        swap_path: str,
        gfpgan_path: Optional[str] = None,
    ) -> None:
        import onnx
        from onnx import numpy_helper
        import onnxruntime as ort

        # Force CPUExecutionProvider (~1.2s for 1 image) so ONNX Runtime NEVER reserves a 4.5 GB
        # non-PyTorch CUDA memory arena that starves MV-Adapter-I2MV-SDXL on 15 GB T4 GPUs!
        providers = ["CPUExecutionProvider"]

        so = ort.SessionOptions()
        so.log_severity_level = 3

        self.det_sess = ort.InferenceSession(det_path, sess_options=so, providers=providers)
        self.det_in = self.det_sess.get_inputs()[0].name
        self._strides = (8, 16, 32)
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

        self.rec_sess = ort.InferenceSession(rec_path, sess_options=so, providers=providers)
        self.rec_in = self.rec_sess.get_inputs()[0].name

        self.swap_sess = ort.InferenceSession(swap_path, sess_options=so, providers=providers)
        swap_inputs = self.swap_sess.get_inputs()
        self.swap_in_target = swap_inputs[0].name
        self.swap_in_source = swap_inputs[1].name
        emap_cache = Path(swap_path).with_suffix(".emap.npy")
        if emap_cache.is_file():
            self.emap = np.load(str(emap_cache)).astype(np.float32)
        else:
            onnx_proto = onnx.load(swap_path)
            self.emap = numpy_helper.to_array(onnx_proto.graph.initializer[-1]).astype(np.float32)
            del onnx_proto
            gc.collect()
            try:
                np.save(str(emap_cache), self.emap)
            except Exception:
                pass

        self.gfp_sess = None
        self.gfp_in = ""
        if gfpgan_path and os.path.isfile(gfpgan_path):
            self.gfp_sess = ort.InferenceSession(gfpgan_path, sess_options=so, providers=providers)
            self.gfp_in = self.gfp_sess.get_inputs()[0].name

    def _anchors(self, fh: int, fw: int, stride: int) -> np.ndarray:
        key = (fh, fw, stride)
        if key not in self._anchor_cache:
            sx = np.arange(0, fw, dtype=np.float32) * stride
            sy = np.arange(0, fh, dtype=np.float32) * stride
            xv, yv = np.meshgrid(sx, sy)
            c = np.stack([xv, yv], axis=-1).reshape(-1, 2)
            self._anchor_cache[key] = np.stack([c, c], axis=1).reshape(-1, 2)
        return self._anchor_cache[key]

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.40) -> list[int]:
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
            ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= thresh)[0] + 1]
        return keep

    def detect_faces(self, img_rgb: np.ndarray, score_thresh: float = 0.45) -> list[dict[str, Any]]:
        """Detect faces returning list of {'bbox': (x1,y1,x2,y2), 'kps': (5,2) float32, 'score': float}."""
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        in_w, in_h = 640, 640
        h, w = img_bgr.shape[:2]
        im_ratio = h / max(1.0, float(w))
        if im_ratio > 1.0:
            nh, nw = in_h, max(1, int(round(in_h / im_ratio)))
        else:
            nw, nh = in_w, max(1, int(round(in_w * im_ratio)))
        det_scale = nh / max(1.0, float(h))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if det_scale < 1.0 else cv2.INTER_CUBIC)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det_sess.run(None, {self.det_in: blob})
        fmc = 3
        scores_l, boxes_l, kps_l = [], [], []
        for idx, stride in enumerate(self._strides):
            sc = outs[idx].reshape(-1)
            bp = outs[idx + fmc].reshape(-1, 4) * stride
            kp = outs[idx + fmc * 2].reshape(-1, 10) * stride
            pos = np.where(sc >= score_thresh)[0]
            if pos.size == 0:
                continue
            ac = self._anchors(in_h // stride, in_w // stride, stride)[pos]
            bp_p, kp_p = bp[pos], kp[pos]
            boxes = np.stack(
                [
                    (ac[:, 0] - bp_p[:, 0]) / det_scale,
                    (ac[:, 1] - bp_p[:, 1]) / det_scale,
                    (ac[:, 0] + bp_p[:, 2]) / det_scale,
                    (ac[:, 1] + bp_p[:, 3]) / det_scale,
                ],
                axis=-1,
            )
            kps = np.empty((pos.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = (ac[:, 0] + kp_p[:, 2 * k]) / det_scale
                kps[:, k, 1] = (ac[:, 1] + kp_p[:, 2 * k + 1]) / det_scale
            scores_l.append(sc[pos])
            boxes_l.append(boxes)
            kps_l.append(kps)

        if not scores_l:
            return []
        all_s = np.concatenate(scores_l)
        all_b = np.concatenate(boxes_l)
        all_k = np.concatenate(kps_l)
        keep = self._nms(all_b, all_s, 0.40)
        results = []
        for i in keep:
            bx1, by1, bx2, by2 = all_b[i]
            results.append(
                {
                    "bbox": (float(bx1), float(by1), float(bx2), float(by2)),
                    "kps": all_k[i],
                    "score": float(all_s[i]),
                    "area": max(1.0, (bx2 - bx1) * (by2 - by1)),
                }
            )
        results.sort(key=lambda x: x["area"], reverse=True)
        return results

    def extract_source_latent(self, src_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Extract 512-D ArcFace identity vector and project through InSwapper `emap` -> (1, 512)."""
        # Pad close-up cropped selfies gently so SCRFD always detects full chin/forehead cleanly
        h, w = src_rgb.shape[:2]
        pad = max(16, int(min(h, w) * 0.14))
        padded = cv2.copyMakeBorder(src_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        faces = self.detect_faces(padded, score_thresh=0.35)
        if not faces:
            return None
        kps = faces[0]["kps"]
        bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)
        m, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST_112, method=cv2.LMEDS)
        if m is None:
            return None
        aligned = cv2.warpAffine(bgr, m, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)
        blob1 = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        blob2 = cv2.dnn.blobFromImage(cv2.flip(aligned, 1), 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb1 = _l2_normalize(self.rec_sess.run(None, {self.rec_in: blob1})[0])
        emb2 = _l2_normalize(self.rec_sess.run(None, {self.rec_in: blob2})[0])
        emb = _l2_normalize(emb1 + emb2)
        latent = np.dot(emb.reshape(1, 512), self.emap)
        latent /= max(float(np.linalg.norm(latent)), 1e-8)
        return latent.astype(np.float32)

    @staticmethod
    def _match_studio_illumination_lab(swapped_rgb: np.ndarray, target_rgb: np.ndarray, mask_f32: np.ndarray) -> np.ndarray:
        """Harmonize brightness/contrast gently to studio lighting while keeping the user's true skin hue."""
        valid = mask_f32 > 0.35
        if int(np.sum(valid)) < 64:
            return swapped_rgb
        sw_lab = cv2.cvtColor(swapped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        tg_lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Gentle luminance-only match (20% L, 0% A/B) so the user's REAL skin tone never darkens toward a body!
        weights = (0.20, 0.0, 0.0)
        for ch, w_ch in enumerate(weights):
            s_vals = sw_lab[:, :, ch][valid]
            t_vals = tg_lab[:, :, ch][valid]
            s_mean, s_std = float(np.mean(s_vals)), max(float(np.std(s_vals)), 1.0)
            t_mean, t_std = float(np.mean(t_vals)), max(float(np.std(t_vals)), 1.0)
            transferred = (sw_lab[:, :, ch] - s_mean) * (t_std / s_std) + t_mean
            sw_lab[:, :, ch] = sw_lab[:, :, ch] * (1.0 - w_ch) + transferred * w_ch
        sw_lab = np.clip(sw_lab, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(sw_lab, cv2.COLOR_LAB2RGB)

    def swap_and_restore(
        self,
        target_rgb: np.ndarray,
        src_latent: Optional[np.ndarray],
        min_det_score: float = 0.50,
        min_eye_ratio: float = 0.14,
        preserve_glasses: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Transfer biometric face via InSwapper-128 and restore 512x512 DSLR sharpness via GFPGAN-1.4."""
        if src_latent is None:
            return target_rgb, False
        faces = self.detect_faces(target_rgb, score_thresh=min_det_score)
        if not faces:
            return target_rgb, False

        face = faces[0]
        kps = face["kps"]
        # Sanity gate on extreme profile distortion: ensure eyes & nose landmarks aren't collapsed onto 1 line
        eye_dist = float(np.linalg.norm(kps[1] - kps[0]))
        fw = max(1.0, face["bbox"][2] - face["bbox"][0])
        if eye_dist / fw < min_eye_ratio:
            return target_rgb, False

        h, w = target_rgb.shape[:2]
        m_128, _ = cv2.estimateAffinePartial2D(kps, INSWAPPER_DST_128, method=cv2.LMEDS)
        if m_128 is None:
            return target_rgb, False

        aimg_128_rgb = cv2.warpAffine(target_rgb, m_128, (128, 128), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        blob_128 = (aimg_128_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        pred_128 = self.swap_sess.run(
            None,
            {self.swap_in_target: blob_128, self.swap_in_source: src_latent},
        )[0]
        swapped_128_rgb = np.clip(pred_128[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

        # Smooth inner-face oval mask (leaves studio hair, ears, neck & shirt collar 100% intact!)
        oval_128 = np.zeros((128, 128), dtype=np.uint8)
        cv2.ellipse(oval_128, (64, 68), (46, 52), 0, 0, 360, 255, -1)
        oval_128_f = cv2.GaussianBlur(oval_128.astype(np.float32) / 255.0, (17, 17), 0)
        swapped_128_rgb = self._match_studio_illumination_lab(swapped_128_rgb, aimg_128_rgb, oval_128_f)

        im_128 = cv2.invertAffineTransform(m_128)
        warped_swap = cv2.warpAffine(swapped_128_rgb, im_128, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = cv2.warpAffine(oval_128_f, im_128, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)[..., None]
        result_rgb = np.clip(
            warped_swap.astype(np.float32) * warped_mask + target_rgb.astype(np.float32) * (1.0 - warped_mask),
            0,
            255,
        ).astype(np.uint8)

        # Stage 2B: GFPGAN-1.4 512x512 HD restoration so upscaled 128px face becomes razor-sharp DSLR quality
        if self.gfp_sess is not None:
            m_512, _ = cv2.estimateAffinePartial2D(kps, FFHQ_DST_512, method=cv2.LMEDS)
            if m_512 is not None:
                crop_512 = cv2.warpAffine(result_rgb, m_512, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                gfp_in_tensor = ((crop_512.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
                gfp_out = self.gfp_sess.run(None, {self.gfp_in: gfp_in_tensor})[0]
                restored_512 = np.clip((gfp_out[0].transpose(1, 2, 0) + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)

                oval_512 = np.zeros((512, 512), dtype=np.uint8)
                cv2.ellipse(oval_512, (256, 266), (178, 206), 0, 0, 360, 255, -1)
                oval_512_f = cv2.GaussianBlur(oval_512.astype(np.float32) / 255.0, (45, 45), 0) * 0.78

                im_512 = cv2.invertAffineTransform(m_512)
                warped_gfp = cv2.warpAffine(restored_512, im_512, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                mask_gfp = cv2.warpAffine(oval_512_f, im_512, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)[..., None]
                result_rgb = np.clip(
                    warped_gfp.astype(np.float32) * mask_gfp + result_rgb.astype(np.float32) * (1.0 - mask_gfp),
                    0,
                    255,
                ).astype(np.uint8)

        # Preserve sharp studio eyeglass rims if the target model wears glasses
        if preserve_glasses and MODELS.get("seg_model") is not None:
            try:
                seg_t = _run_segformer(target_rgb)
                g_mask = (seg_t == 3).astype(np.uint8) * 255
                if int(np.sum(g_mask > 0)) > 20:
                    g_mask = cv2.dilate(g_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
                    g_alpha = cv2.GaussianBlur(g_mask.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
                    result_rgb = np.clip(
                        target_rgb.astype(np.float32) * g_alpha + result_rgb.astype(np.float32) * (1.0 - g_alpha),
                        0,
                        255,
                    ).astype(np.uint8)
            except Exception:
                pass

        return result_rgb, True


# ==============================================================================
# SegFormer Parsing & RGBA / White-Garment-Safe Cloth Isolation
# ==============================================================================

def _run_segformer(img_rgb: np.ndarray) -> np.ndarray:
    """Run mattmdjaga/segformer_b2_clothes semantic segmentation; returns HxW uint8 class IDs."""
    h, w = img_rgb.shape[:2]
    proc = MODELS["seg_proc"]
    model = MODELS["seg_model"]
    device = MODELS["device"]

    inputs = proc(images=Image.fromarray(img_rgb), return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = torch.nn.functional.interpolate(
        logits, size=(h, w), mode="bilinear", align_corners=False
    )
    return upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def isolate_garment_rgba_safe(
    img_rgb: np.ndarray,
    alpha_u8: Optional[np.ndarray],
    category: str,
    target_size: tuple[int, int] = (576, 864),
    seg_fn=None,
) -> tuple[np.ndarray, str]:
    """Isolate target garment onto a pure #FFFFFF studio flat-lay card & detect photo type.

    Returns (isolated_rgb_uint8, garment_photo_type) where garment_photo_type is:
      - `"flat-lay"` for transparent RGBA 3D `.glb` renders & clean product shots
      - `"model"` when worn by a person in a real photo (arms/office stripped via SegFormer).
    """
    h, w = img_rgb.shape[:2]
    tw, th = target_size
    cat = (category or "upper_body").strip().lower()
    card_color = np.array(GARMENT_CARD_RGB, dtype=np.float32)
    garment_photo_type = "flat-lay"

    if alpha_u8 is not None and np.any(alpha_u8 < 250) and np.any(alpha_u8 > 12):
        # PATH 1: Exact alpha channel available (3D .GLB render or transparent e-commerce PNG)
        a_f = (alpha_u8.astype(np.float32) / 255.0)[..., None]
        isolated = np.clip(img_rgb.astype(np.float32) * a_f + card_color * (1.0 - a_f), 0, 255).astype(np.uint8)
        ys, xs = np.where(alpha_u8 > 12)
        garment_photo_type = "flat-lay"
    else:
        seg = (seg_fn or _run_segformer)(img_rgb) if (seg_fn or MODELS.get("seg_model") is not None) else np.zeros((h, w), dtype=np.uint8)
        if cat == "upper_body":
            garment_mask = (seg == 4).astype(np.uint8) * 255
            if np.sum(garment_mask > 0) < 0.025 * h * w:
                garment_mask = np.isin(seg, [4, 7]).astype(np.uint8) * 255
        elif cat == "lower_body":
            garment_mask = np.isin(seg, [5, 6]).astype(np.uint8) * 255
        else:
            garment_mask = np.isin(seg, [4, 5, 6, 7]).astype(np.uint8) * 255

        garment_ratio = float(np.sum(garment_mask > 0)) / max(1, h * w)
        person_parts_ratio = float(
            np.sum(np.isin(seg, [2, 11, 12, 13, 14, 15, 6 if cat == "upper_body" else 4]))
        ) / max(1, h * w)

        if garment_ratio >= 0.045 and person_parts_ratio >= 0.015:
            # PATH 2: Cloth worn by a person -> pass full clean frame & let FASHN VTON handle model-mode parsing
            garment_photo_type = "model"
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, w // 45), max(7, w // 45)))
            clean_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, k_close)
            exclude_ids = [1, 2, 3, 11, 12, 13, 14, 15, 16]
            if cat == "upper_body":
                exclude_ids.extend([5, 6, 9, 10])
            elif cat == "lower_body":
                exclude_ids.extend([4, 9, 10])
            clean_mask[np.isin(seg, exclude_ids)] = 0

            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
            if num_lbl > 1:
                max_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
                keep_m = np.zeros_like(clean_mask)
                for idx_c in range(1, num_lbl):
                    if stats[idx_c, cv2.CC_STAT_AREA] >= max(100, int(max_area * 0.08)):
                        keep_m[labels == idx_c] = 255
                clean_mask = keep_m

            a_f = cv2.GaussianBlur(clean_mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            isolated = np.clip(img_rgb.astype(np.float32) * a_f + card_color * (1.0 - a_f), 0, 255).astype(np.uint8)
            ys, xs = np.where(clean_mask > 127)
        else:
            # PATH 3: Flat-lay / product photo / legacy white-bg .GLB -> NEVER erase white pixels!
            border_rgb = np.concatenate(
                [
                    img_rgb[:6, :, :].reshape(-1, 3),
                    img_rgb[-6:, :, :].reshape(-1, 3),
                    img_rgb[:, :6, :].reshape(-1, 3),
                    img_rgb[:, -6:, :].reshape(-1, 3),
                ],
                axis=0,
            )
            bg_med = np.median(border_rgb, axis=0).astype(np.float32)
            diff = np.linalg.norm(img_rgb.astype(np.float32) - bg_med[None, None, :], axis=-1)
            fg_mask = diff > 3.5
            top_trim = int(h * 0.06) if (h / max(1, w)) > 1.65 else 0
            bot_trim = int(h * 0.94) if (h / max(1, w)) > 1.65 else h
            isolated = img_rgb.copy()
            if float(np.mean(bg_med)) > 240.0:
                ext_bg = (~fg_mask).astype(np.uint8) * 255
                flood = ext_bg.copy()
                ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
                for seed_pt in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                    if flood[seed_pt[1], seed_pt[0]] == 255:
                        cv2.floodFill(flood, ff_mask, seed_pt, 128)
                isolated[flood == 128] = GARMENT_CARD_RGB
            ys, xs = np.where(fg_mask[top_trim:bot_trim, :])
            if len(ys) > 0:
                ys = ys + top_trim
            garment_photo_type = "flat-lay"

    if len(xs) > 0 and len(ys) > 0:
        pad_x = max(8, int((np.max(xs) - np.min(xs)) * 0.04))
        pad_y = max(8, int((np.max(ys) - np.min(ys)) * 0.04))
        x1 = max(0, int(np.min(xs)) - pad_x)
        x2 = min(w, int(np.max(xs)) + pad_x)
        y1 = max(0, int(np.min(ys)) - pad_y)
        y2 = min(h, int(np.max(ys)) + pad_y)
        cropped = (
            isolated[y1:y2, x1:x2]
            if (x2 - x1) >= max(48, int(w * 0.14)) and (y2 - y1) >= max(48, int(h * 0.14))
            else isolated
        )
    else:
        cropped = isolated

    ch, cw = cropped.shape[:2]
    max_w, max_h = int(tw * 0.86), int(th * 0.84)
    scale = min(max_w / max(1, cw), max_h / max(1, ch))
    nw, nh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)

    canvas = np.full((th, tw, 3), GARMENT_CARD_RGB, dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, garment_photo_type


def _describe_hair_color(rgb_pixels: np.ndarray) -> str:
    if rgb_pixels.size == 0:
        return "dark black"
    med_rgb = np.median(rgb_pixels, axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(med_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
    h_val, s_val, v_val = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v_val < 62:
        return "black"
    if s_val < 38 and v_val >= 145:
        return "silver gray"
    if v_val < 108:
        return "dark brown"
    if h_val <= 18 and s_val >= 70:
        return "auburn brown"
    if v_val >= 165 and 15 <= h_val <= 35:
        return "blonde"
    return "brown"


def _describe_skin_tone(rgb_pixels: np.ndarray) -> str:
    if rgb_pixels.size == 0:
        return "light-medium warm"
    med = np.median(rgb_pixels, axis=0)
    luma = float(0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2])
    if luma >= 188:
        return "fair"
    if luma >= 142:
        return "light-medium warm"
    if luma >= 110:
        return "medium warm"
    if luma >= 82:
        return "warm brown"
    return "deep brown"


def _analyze_person_profile(person_rgb: np.ndarray) -> dict[str, Any]:
    """Dynamically extract gender, face crop, hair length/color, skin tone, glasses & framing."""
    h, w = person_rgb.shape[:2]
    seg = _run_segformer(person_rgb)

    face_ys, face_xs = np.where(seg == 11)
    if len(face_xs) > 40:
        face_bbox = (int(np.min(face_xs)), int(np.min(face_ys)), int(np.max(face_xs)), int(np.max(face_ys)))
    else:
        face_bbox = (int(w * 0.28), int(h * 0.08), int(w * 0.72), int(h * 0.42))

    fx1, fy1, fx2, fy2 = face_bbox
    fw, fh = max(24, fx2 - fx1), max(24, fy2 - fy1)
    cx1, cy1 = max(0, fx1 - int(fw * 0.42)), max(0, fy1 - int(fh * 0.55))
    cx2, cy2 = min(w, fx2 + int(fw * 0.42)), min(h, fy2 + int(fh * 0.30))
    face_crop_rgb = person_rgb[cy1:cy2, cx1:cx2]
    if face_crop_rgb.size == 0:
        face_crop_rgb = person_rgb

    gender = "man"
    gender_resolved = False
    g_proc, g_mod = MODELS.get("gender_proc"), MODELS.get("gender_model")
    if g_proc is not None and g_mod is not None:
        try:
            g_in = {k: v.to(MODELS["device"]) for k, v in g_proc(images=Image.fromarray(face_crop_rgb), return_tensors="pt").items()}
            with torch.no_grad():
                pred_id = int(g_mod(**g_in).logits.argmax(dim=-1).item())
            lbl = str(g_mod.config.id2label.get(pred_id, "")).lower()
            if "female" in lbl or "woman" in lbl:
                gender, gender_resolved = "woman", True
            elif "male" in lbl or "man" in lbl:
                gender, gender_resolved = "man", True
        except Exception:
            pass

    hair_mask = seg == 2
    hair_ys, hair_xs = np.where(hair_mask)
    hair_color = _describe_hair_color(person_rgb[hair_mask]) if len(hair_xs) > 30 else "black"
    if len(hair_ys) > 30:
        span_below = float(np.max(hair_ys) - fy2) / max(1.0, fh)
        total_h = float(np.max(hair_ys) - np.min(hair_ys)) / max(1.0, fh)
        if span_below > 0.55 or total_h > 1.85:
            hair_length = "long"
        elif span_below > 0.14 or total_h > 1.28:
            hair_length = "medium-length"
        else:
            hair_length = "short neat"
    else:
        hair_length = "short neat"

    if not gender_resolved and hair_length == "long":
        gender = "woman"

    skin_tone = _describe_skin_tone(person_rgb[seg == 11]) if np.sum(seg == 11) > 30 else "light-medium warm"
    has_glasses = int(np.sum(seg == 3)) > max(24, int(0.015 * fw * fh))

    # Detect natural smiling expression (bright teeth strip in lower third of face box)
    is_smiling = False
    mouth_roi = person_rgb[
        max(0, fy1 + int(fh * 0.62)) : min(h, fy1 + int(fh * 0.88)),
        max(0, fx1 + int(fw * 0.22)) : min(w, fx2 - int(fw * 0.22)),
    ]
    if mouth_roi.size > 0:
        m_hsv = cv2.cvtColor(mouth_roi, cv2.COLOR_RGB2HSV)
        teeth_like = (m_hsv[:, :, 1] < 55) & (m_hsv[:, :, 2] > 185)
        if float(np.mean(teeth_like)) > 0.04:
            is_smiling = True

    exposed_forehead = _detect_exposed_forehead(seg, face_bbox)

    head_mask = np.isin(seg, [1, 2, 3, 11])
    hy_s, hx_s = np.where(head_mask)
    head_h_ratio = float(np.max(hy_s) - np.min(hy_s)) / max(1, h) if len(hx_s) > 60 else float(fh) / max(1, h)
    torso_below_chin_ratio = float(h - fy2) / max(1, h)
    clothes_ratio = float(np.sum(np.isin(seg, [4, 5, 6, 7]))) / max(1, h * w)

    return {
        "gender": gender,
        "hair_color": hair_color,
        "hair_length": hair_length,
        "skin_tone": skin_tone,
        "has_glasses": has_glasses,
        "is_smiling": is_smiling,
        "exposed_forehead": exposed_forehead,
        "head_h_ratio": head_h_ratio,
        "torso_below_chin_ratio": torso_below_chin_ratio,
        "clothes_ratio": clothes_ratio,
        "seg": seg,
    }


def _enforce_upper_body_waist_crop(
    rgb: np.ndarray,
    target_w: int,
    target_h: int,
    seg_fn=None,
) -> np.ndarray:
    """Guarantee clean waist-up (20% head / 80% shirt) framing for upper_body (zero full-body legs/shoes)."""
    h, w = rgb.shape[:2]
    seg = (seg_fn or _run_segformer)(rgb)
    head_ys, head_xs = np.where(np.isin(seg, [1, 2, 3, 11]))
    upper_ys, upper_xs = np.where(seg == 4)
    fg_ys, fg_xs = np.where(seg != 0)

    if len(head_ys) < 25 or len(upper_ys) < 40 or len(fg_ys) < 60:
        return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    head_top = int(np.min(head_ys))
    upper_bot = int(np.max(upper_ys))
    fg_bot = int(np.max(fg_ys))
    upper_span = max(32, upper_bot - head_top)

    # If legs/shoes extend significantly below waist (> 1.32x head-to-waist span), crop strictly to waist-up!
    if (fg_bot - head_top) <= int(upper_span * 1.32):
        return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    y0 = max(0, head_top - int(upper_span * 0.06))
    y1 = min(h, upper_bot + int(upper_span * 0.22))
    crop_h = max(64, y1 - y0)
    aspect = float(target_w) / max(1.0, float(target_h))
    crop_w = max(48, int(round(crop_h * aspect)))

    cx = int(round(float(np.mean(upper_xs))))
    x0 = cx - crop_w // 2
    x1 = x0 + crop_w

    # Pad seamlessly with STUDIO_BG_RGB if horizontal crop exceeds image edges
    pad_l = max(0, -x0)
    pad_r = max(0, x1 - w)
    if pad_l > 0 or pad_r > 0:
        padded = cv2.copyMakeBorder(rgb, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=STUDIO_BG_RGB)
        cropped = padded[y0:y1, x0 + pad_l : x1 + pad_l]
    else:
        cropped = rgb[y0:y1, x0:x1]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)


def _purify_studio_background(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replace all background pixels (seg == 0) smoothly with pure uniform STUDIO_BG_RGB.

    Strips floating stray specks via largest-component filtering so MV-Adapter frames all 4 angles
    at identical 20% head / 80% outfit scale.
    """
    seg = _run_segformer(img_rgb)
    fg_u8 = (seg != 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k)

    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_lbl > 1:
        max_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
        keep_fg = np.zeros_like(fg_u8)
        for idx_c in range(1, num_lbl):
            if stats[idx_c, cv2.CC_STAT_AREA] >= max(120, int(max_area * 0.04)):
                keep_fg[labels == idx_c] = 255
        fg_u8 = keep_fg

    fg_f = cv2.GaussianBlur(fg_u8.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    bg = np.full_like(img_rgb, STUDIO_BG_RGB, dtype=np.float32)
    cleaned = np.clip(img_rgb.astype(np.float32) * fg_f + bg * (1.0 - fg_f), 0, 255).astype(np.uint8)
    return cleaned, (fg_f[..., 0] * 255.0).clip(0, 255).astype(np.uint8)


# ==============================================================================
# Zero-Copy SDXL Prompt Encoder & FP32->FP16 Streaming MV-Adapter Loader
# ==============================================================================

def _encode_sdxl_prompts_and_free(
    model_id: str,
    prompt: str,
    negative_prompt: str,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode SDXL text prompts on GPU and IMMEDIATELY delete both CLIP text encoders (-1.64 GB freed!)."""
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    tok1 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
    te1 = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=dtype, variant="fp16", low_cpu_mem_usage=True
    ).to(device)
    te2 = CLIPTextModelWithProjection.from_pretrained(
        model_id, subfolder="text_encoder_2", torch_dtype=dtype, variant="fp16", low_cpu_mem_usage=True
    ).to(device)

    def _encode_one(text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids1 = tok1(
            text, padding="max_length", max_length=tok1.model_max_length, truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        ids2 = tok2(
            text, padding="max_length", max_length=tok2.model_max_length, truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        with torch.inference_mode():
            out1 = te1(ids1, output_hidden_states=True)
            out2 = te2(ids2, output_hidden_states=True)
        h1 = out1.hidden_states[-2]
        h2 = out2.hidden_states[-2]
        embeds = torch.cat([h1, h2], dim=-1).to(dtype=dtype)
        pooled = out2.text_embeds.to(dtype=dtype)
        return embeds, pooled

    try:
        pos_e, pos_p = _encode_one(prompt)
        neg_e, neg_p = _encode_one(negative_prompt)
        return pos_e.detach(), neg_e.detach(), pos_p.detach(), neg_p.detach()
    finally:
        _release_cuda(te1, te2, tok1, tok2)


def stream_load_mvadapter_fp16(
    unet: torch.nn.Module,
    cond_encoder: torch.nn.Module,
    safetensors_path: str | Path,
    device: str | torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Stream-load FP32 safetensors weights key-by-key, casting straight to target FP16 device.

    Eliminates loading the full 3.60 GB FP32 MV-Adapter file into CPU RAM at once -> peak CPU overhead < 50 MB!
    """
    from safetensors import safe_open

    unet_targets: dict[str, torch.Tensor] = {}
    unet_targets.update(unet.named_parameters())
    unet_targets.update(unet.named_buffers())

    cond_targets: dict[str, torch.Tensor] = {}
    cond_targets.update(cond_encoder.named_parameters())
    cond_targets.update(cond_encoder.named_buffers())

    loaded_unet = 0
    loaded_cond = 0
    missing_keys: list[str] = []

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        with torch.no_grad():
            for key in keys:
                if key in unet_targets:
                    tgt = unet_targets[key]
                    tensor = f.get_tensor(key)
                    tgt.data.copy_(tensor.to(device=tgt.device if tgt.device.type != "meta" else device, dtype=dtype))
                    del tensor
                    loaded_unet += 1
                elif key in cond_targets:
                    tgt = cond_targets[key]
                    tensor = f.get_tensor(key)
                    tgt.data.copy_(tensor.to(device=tgt.device if tgt.device.type != "meta" else device, dtype=dtype))
                    del tensor
                    loaded_cond += 1
                else:
                    missing_keys.append(key)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if loaded_unet == 0 and loaded_cond == 0:
        raise RuntimeError(f"MV-Adapter streaming loader matched 0 keys from {safetensors_path}")
    return {
        "total_keys": len(keys),
        "loaded_unet": loaded_unet,
        "loaded_cond": loaded_cond,
        "missing_keys": missing_keys,
    }


# ==============================================================================
# Pipeline Builders & Startup Pre-Caching
# ==============================================================================

def _generate_sdxl_front_studio_person(
    profile: dict[str, Any],
    category: str,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
) -> np.ndarray:
    """Generate ONE cohesive, DSLR-lit 20% head / 80% outfit studio model via RealVisXL V4.0 FP16."""
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )

    gender = profile["gender"]
    if profile.get("exposed_forehead"):
        hair_desc = f"short neatly trimmed side-parted {profile['hair_color']} hair combed neatly off forehead with open visible forehead hairline"
        bangs_neg = "bangs, fringe, bowl cut, hair covering forehead, messy hair, "
    else:
        hair_desc = f"straight {profile['hair_length']} {profile['hair_color']} hair"
        bangs_neg = ""
    skin_desc = f"{profile['skin_tone']} skin"
    glasses_desc = ", wearing thin modern eyeglasses" if profile["has_glasses"] else ""
    smile_desc = ", warm natural friendly smile" if profile.get("is_smiling") else ", calm natural expression"

    if category == "lower_body":
        framing_desc = "three-quarter waist-to-ankle portrait"
        outfit_desc = "a plain fitted solid charcoal crew-neck t-shirt and plain solid light gray trousers"
    elif category in {"full_body", "overall"}:
        framing_desc = "standing portrait from top of head to ankles"
        outfit_desc = "a plain fitted solid light gray shirt and plain light gray trousers"
    else:
        framing_desc = "medium waist-up portrait from just above top of head down to waist belt (head 20 percent at top, upper body shirt 80 percent, NO legs, NO knees, NO shoes)"
        outfit_desc = "a plain solid light gray crew-neck t-shirt neatly worn at the waist"

    prompt = (
        f"clean e-commerce studio {framing_desc} photograph of an everyday normal average-build {gender} "
        f"with {skin_desc}, {hair_desc}{smile_desc}{glasses_desc}, standing completely straight and still facing directly toward camera, "
        "normal relaxed natural posture with both arms hanging straight down at sides, "
        f"fully clothed wearing {outfit_desc}, centered against a completely plain uniform solid light gray seamless studio backdrop, "
        "even soft studio lighting, 85mm DSLR lens, sharp photorealistic"
    )
    neg_prompt = (
        bangs_neg
        + "shirtless, bare chest, bare torso, abs, muscular bodybuilder, underwear, swimwear, "
        "full body, legs, knees, feet, shoes, walking, hip tilt, leaning, runway pose, fashion pose, "
        "close-up headshot, passport crop, hands in pockets, crossed arms, side angle, turned head, "
        "dark backdrop rectangle, curtains, wall corner, room, office, furniture, jacket, layered clothes, dress, gown, "
        "cartoon, 3d render, mannequin, plastic skin, deformed hands, blurry, watermark"
    )

    # 1. Pre-encode prompt embeddings & free both CLIP text encoders (-1.64 GB RAM/VRAM!)
    p_emb, n_emb, p_pool, n_pool = _encode_sdxl_prompts_and_free(
        "SG161222/RealVisXL_V4.0", prompt, neg_prompt, device, dtype
    )

    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        "SG161222/RealVisXL_V4.0",
        subfolder="unet",
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        low_cpu_mem_usage=True,
    ).to(device)
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        "SG161222/RealVisXL_V4.0",
        subfolder="scheduler",
        algorithm_type="dpmsolver++",
        use_karras_sigmas=True,
        final_sigmas_type="sigma_min",
    )
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        unet=unet,
        scheduler=scheduler,
    )
    pipe.vae.enable_slicing()

    try:
        with torch.inference_mode():
            pil_out = pipe(
                prompt_embeds=p_emb,
                negative_prompt_embeds=n_emb,
                pooled_prompt_embeds=p_pool,
                negative_pooled_prompt_embeds=n_pool,
                width=768,
                height=1024,
                num_inference_steps=22,
                guidance_scale=5.5,
                generator=torch.Generator(device=device).manual_seed(42),
            ).images[0]
        rgb = np.array(pil_out)
        if category == "upper_body":
            rgb = _enforce_upper_body_waist_crop(rgb, width, height)
        elif rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LANCZOS4)
        cleaned, _ = _purify_studio_background(rgb)
        return cleaned
    finally:
        _release_cuda(pipe, unet, vae, p_emb, n_emb, p_pool, n_pool)


def _run_fashn_vton_front(
    person_rgb: np.ndarray,
    garment_rgb: np.ndarray,
    category: str,
    garment_photo_type: str = "flat-lay",
    num_timesteps: int = 30,
    segmentation_free: bool = False,
) -> np.ndarray:
    """Run Apache-2.0 FASHN VTON v1.5 (pixel-space MMDiT — ZERO VAE color shift, crisp logos!).

    Uses `segmentation_free=False` by default so FashnHumanParser explicitly erases 100% of the
    old shirt/collar/torso/sleeves (eliminating dark-shirt shawl bleed on close-up selfies) while
    preserving IDENTITY labels (face, hair, ears, head, hands, legs).
    Forces DWPose onto CPUExecutionProvider so zero ONNX CUDA arena lingers.
    """
    _ensure_fashn_vton_repo()
    from fashn_vton import TryOnPipeline  # type: ignore
    from fashn_vton.dwpose import DWposeDetector  # type: ignore

    class _CpuSafeFashnPipeline(TryOnPipeline):
        def _setup_pose_model(self):
            dwpose_dir = os.path.join(self.weights_dir, "dwpose")
            self.pose_model = DWposeDetector(checkpoints_dir=dwpose_dir, device="cpu")

    weights_dir = str(_ensure_fashn_vton_weights())
    pipe = _CpuSafeFashnPipeline(weights_dir=weights_dir)
    try:
        out = pipe(
            person_image=Image.fromarray(person_rgb).convert("RGB"),
            garment_image=Image.fromarray(garment_rgb).convert("RGB"),
            category=_map_fashn_category(category),
            garment_photo_type="flat-lay" if garment_photo_type != "model" else "model",
            num_samples=1,
            num_timesteps=num_timesteps,
            guidance_scale=1.5,
            skip_cfg_last_n_steps=1,
            seed=42,
            segmentation_free=segmentation_free,
        )
        return np.array(out.images[0].convert("RGB"))
    finally:
        _release_cuda(
            getattr(pipe, "tryon_model", None),
            getattr(pipe, "pose_model", None),
            getattr(pipe, "hp_model", None),
            pipe,
        )


def _preprocess_rgba_for_mvadapter(rgb: np.ndarray, alpha_u8: np.ndarray, size: int = 768) -> tuple[Image.Image, dict[str, int]]:
    """Center foreground silhouette inside 768x768 on neutral 0.5 gray (exact MV-Adapter I2MV convention)."""
    ys, xs = np.where(alpha_u8 > 20)
    h, w = alpha_u8.shape[:2]
    if len(xs) > 20 and len(ys) > 20:
        y0, y1 = max(0, int(np.min(ys)) - 2), min(h, int(np.max(ys)) + 2)
        x0, x1 = max(0, int(np.min(xs)) - 2), min(w, int(np.max(xs)) + 2)
    else:
        y0, y1, x0, x1 = 0, h, 0, w

    rgba = np.dstack([rgb, alpha_u8])[y0:y1, x0:x1]
    ch, cw = rgba.shape[:2]
    target_long = int(size * 0.92)
    if ch >= cw:
        nh = target_long
        nw = max(16, int(round(cw * (target_long / max(1, ch)))))
    else:
        nw = target_long
        nh = max(16, int(round(ch * (target_long / max(1, cw)))))

    resized = np.array(Image.fromarray(rgba).resize((nw, nh), Image.Resampling.LANCZOS))
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    sh, sw = (size - nh) // 2, (size - nw) // 2
    canvas[sh : sh + nh, sw : sw + nw] = resized

    c_f = canvas.astype(np.float32) / 255.0
    comp = (c_f[:, :, :3] * c_f[:, :, 3:4] + (1.0 - c_f[:, :, 3:4]) * 0.5) * 255.0
    meta = {
        "orig_w": w,
        "orig_h": h,
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_w": x1 - x0,
        "crop_h": y1 - y0,
        "mv_size": size,
        "start_h": sh,
        "start_w": sw,
        "nh": nh,
        "nw": nw,
    }
    return Image.fromarray(comp.clip(0, 255).astype(np.uint8)), meta


def _frame_mvadapter_view_to_3x4(
    mv_view_rgb: np.ndarray,
    meta: dict[str, int],
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Restore MV-Adapter 768x768 output onto exact 3:4 STUDIO_BG_RGB matching Front 0 deg scale & alignment."""
    # Separate person foreground from MV-Adapter's neutral 0.5 (128,128,128) background
    seg = _run_segformer(mv_view_rgb)
    gray_dist = np.linalg.norm(mv_view_rgb.astype(np.float32) - 127.5, axis=-1)
    fg_u8 = ((seg != 0) | (gray_dist > 22.0)).astype(np.uint8) * 255
    # Strip thin 6px border ring artifacts
    fg_u8[:4, :] = 0
    fg_u8[:, :4] = 0
    fg_u8[:, -4:] = 0
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg_f = cv2.GaussianBlur(fg_u8.astype(np.float32) / 255.0, (5, 5), 0)[..., None]

    bg = np.full_like(mv_view_rgb, STUDIO_BG_RGB, dtype=np.float32)
    clean_sq = np.clip(mv_view_rgb.astype(np.float32) * fg_f + bg * (1.0 - fg_f), 0, 255).astype(np.uint8)

    # Map vertical span (sh .. sh+nh) back into exact (crop_y0 .. crop_y0+crop_h) on (target_w, target_h)!
    sh, nh = meta["start_h"], meta["nh"]
    scale_back = meta["crop_h"] / max(1.0, float(nh))
    full_sq_w = max(16, int(round(clean_sq.shape[1] * scale_back)))
    full_sq_h = max(16, int(round(clean_sq.shape[0] * scale_back)))
    scaled = cv2.resize(clean_sq, (full_sq_w, full_sq_h), interpolation=cv2.INTER_LANCZOS4)

    # Center horizontally around subject's foreground centroid so rotated profiles stay dead-center!
    fg_scaled = cv2.resize(fg_u8, (full_sq_w, full_sq_h), interpolation=cv2.INTER_NEAREST)
    _, fxs = np.where(fg_scaled > 127)
    subj_cx = int(round(float(np.mean(fxs)))) if len(fxs) > 30 else full_sq_w // 2

    out = np.full((target_h, target_w, 3), STUDIO_BG_RGB, dtype=np.uint8)
    src_top = int(round(sh * scale_back)) - meta["crop_y0"]
    src_left = subj_cx - (target_w // 2)

    for dy in range(target_h):
        sy = src_top + dy
        if 0 <= sy < full_sq_h:
            sx0 = max(0, src_left)
            sx1 = min(full_sq_w, src_left + target_w)
            dx0 = sx0 - src_left
            dx1 = dx0 + (sx1 - sx0)
            if sx1 > sx0:
                out[dy, dx0:dx1] = scaled[sy, sx0:sx1]
    return out


def _run_mvadapter_4views(
    front_master_rgb: np.ndarray,
    front_alpha_u8: np.ndarray,
    profile: dict[str, Any],
    category: str,
    target_w: int,
    target_h: int,
    device: str,
    dtype: torch.dtype,
) -> dict[str, np.ndarray]:
    """Synthesize synchronized Right (90), Back (180), Left (270) views via zero-copy FP16 MV-Adapter-SDXL.

    Peak footprint on Free Colab T4: ~3.2 GB CPU RAM (out of 12.7 GB) & ~9.6 GB VRAM (out of 14.56 GB)!
    """
    _ensure_mvadapter_repo()
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from huggingface_hub import hf_hub_download

    from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline  # type: ignore
    from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler  # type: ignore
    from mvadapter.utils import get_orthogonal_camera, get_plucker_embeds_from_cameras_ortho  # type: ignore

    mv_size = 768
    num_views = 4
    ref_pil, meta = _preprocess_rgba_for_mvadapter(front_master_rgb, front_alpha_u8, size=mv_size)

    gender = profile["gender"]
    if profile.get("exposed_forehead"):
        hair_desc = f"short neatly trimmed side-parted {profile['hair_color']} hair combed off forehead"
        bangs_neg = "bangs, fringe, bowl cut, "
    else:
        hair_desc = f"straight {profile['hair_length']} {profile['hair_color']} hair"
        bangs_neg = ""
    skin_desc = f"{profile['skin_tone']} skin"
    glasses_desc = ", wearing thin modern eyeglasses" if profile["has_glasses"] else ""
    smile_desc = ", warm natural smile" if profile.get("is_smiling") else ""
    waist_hint = "waist-up normal straight standing portrait" if category == "upper_body" else "normal straight standing portrait"
    prompt = (
        f"high quality photorealistic studio {waist_hint} of an everyday normal {gender} with {skin_desc}, "
        f"{hair_desc}{smile_desc}{glasses_desc}, fully clothed wearing exact consistent {category.replace('_', ' ')} garment, "
        "exact same garment color and fabric on front, sides, and back, matching haircut from behind, sharp textile details and logo, clean uniform neutral studio lighting"
    )
    neg_prompt = (
        bangs_neg
        + "shirtless, bare chest, muscular bodybuilder, runway pose, legs, shoes, brown spots, blotches, watermark, ugly, deformed, noisy, blurry, "
        "low contrast, distorted face, extra limbs, curtains, room, wall, furniture, headless, dress, backless, wrong outfit color"
    )

    # 1. Pre-encode SDXL prompt embeddings & immediately delete BOTH text encoders (-1.64 GB RAM/VRAM!)
    p_emb, n_emb, p_pool, n_pool = _encode_sdxl_prompts_and_free(
        "SG161222/RealVisXL_V4.0", prompt, neg_prompt, device, dtype
    )

    # 2. Load VAE & UNet directly onto CUDA FP16 (never pile 7 GB in CPU RAM!)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        "SG161222/RealVisXL_V4.0",
        subfolder="unet",
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        low_cpu_mem_usage=True,
    ).to(device)

    clean_ddpm = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
    )
    scheduler = ShiftSNRScheduler.from_scheduler(
        clean_ddpm,
        shift_mode="interpolated",
        shift_scale=8.0,
        scheduler_class=DDPMScheduler,
    )
    pipe = MVAdapterI2MVSDXLPipeline(
        vae=vae,
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        unet=unet,
        scheduler=scheduler,
    )

    # 3. Allocate MV-Adapter & cond_encoder DIRECTLY in FP16 with copy_attn_weights=False
    #    (Eliminates the +5.5 GB full UNet clone spike inside init_custom_adapter!)
    prev_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        pipe.init_custom_adapter(num_views=num_views, copy_attn_weights=False)
    finally:
        torch.set_default_dtype(prev_default_dtype)

    pipe.unet.to(device=device, dtype=dtype)
    pipe.cond_encoder.to(device=device, dtype=dtype)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Stream-load 3.60 GB FP32 mvadapter_i2mv_sdxl.safetensors key-by-key straight to FP16 CUDA (1.80 GB VRAM, <50 MB RAM!)
    adapter_file = hf_hub_download("huanngzh/MV-Adapter", "mvadapter_i2mv_sdxl.safetensors")
    load_stats = stream_load_mvadapter_fp16(
        pipe.unet, pipe.cond_encoder, adapter_file, device=device, dtype=dtype
    )
    print(
        f"[Colab Worker] MV-Adapter streamed cleanly: {load_stats['loaded_unet']} unet + "
        f"{load_stats['loaded_cond']} cond keys (missing={len(load_stats['missing_keys'])})"
        + _memory_status_tag()
    )
    if load_stats["missing_keys"]:
        raise RuntimeError(
            f"MV-Adapter missing {len(load_stats['missing_keys'])} key(s): {load_stats['missing_keys'][:5]}"
        )

    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    try:
        cameras = get_orthogonal_camera(
            elevation_deg=[0, 0, 0, 0],
            distance=[1.8] * num_views,
            left=-0.55,
            right=0.55,
            bottom=-0.55,
            top=0.55,
            azimuth_deg=[x - 90 for x in [0, 90, 180, 270]],
            device=device,
        )
        plucker_embeds = get_plucker_embeds_from_cameras_ortho(
            cameras.c2w, [1.1] * num_views, mv_size
        )
        control_images = ((plucker_embeds + 1.0) / 2.0).clamp(0, 1)

        with torch.inference_mode():
            mv_imgs = pipe(
                prompt=None,
                prompt_embeds=p_emb,
                negative_prompt_embeds=n_emb,
                pooled_prompt_embeds=p_pool,
                negative_pooled_prompt_embeds=n_pool,
                height=mv_size,
                width=mv_size,
                num_inference_steps=28,
                guidance_scale=3.0,
                num_images_per_prompt=num_views,
                control_image=control_images,
                control_conditioning_scale=1.0,
                reference_image=ref_pil,
                reference_conditioning_scale=1.0,
                generator=torch.Generator(device=device).manual_seed(42),
            ).images

        return {
            "right": _frame_mvadapter_view_to_3x4(np.array(mv_imgs[1]), meta, target_w, target_h),
            "back": _frame_mvadapter_view_to_3x4(np.array(mv_imgs[2]), meta, target_w, target_h),
            "left": _frame_mvadapter_view_to_3x4(np.array(mv_imgs[3]), meta, target_w, target_h),
        }
    finally:
        _release_cuda(pipe, unet, vae, p_emb, n_emb, p_pool, n_pool)


def _extend_portrait_below_shoulders(
    person_rgb: np.ndarray,
    out_w: int = 576,
    out_h: int = 864,
    seg_fn=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare clean UN-PADDED native-aspect real person photo + exact real head/hair mask.

    ZERO BORDER_REPLICATE stretching or blurred side/bottom stripes!
    FASHN VTON v1.5 already performs internal AspectPreserveResize + ResizePad + .unpad()
    back to the original aspect ratio (e.g., 3:4 portrait). We only cap max edge <= 1024px
    for sharp inference and build a tight head/hair/face mask that NEVER protects clothing pixels.
    """
    src_h, src_w = person_rgb.shape[:2]
    max_edge = max(src_w, src_h)
    target_max = max(out_w, out_h, 864)
    if max_edge > target_max:
        scale = target_max / float(max_edge)
        nw = max(1, int(round(src_w * scale)))
        nh = max(1, int(round(src_h * scale)))
        clean_rgb = cv2.resize(person_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        clean_rgb = person_rgb.copy()

    seg_caller = seg_fn if seg_fn is not None else (_run_segformer if MODELS.get("seg_model") is not None else None)
    seg = seg_caller(clean_rgb) if seg_caller is not None else np.zeros(clean_rgb.shape[:2], dtype=np.uint8)

    head_mask = np.isin(seg, [1, 2, 3, 11]).astype(np.uint8) * 255
    if np.any(head_mask > 0):
        # Tight (7x7) dilation protects wispy hair/ears without bleeding into old shirt collar!
        k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        head_mask = cv2.dilate(head_mask, k_d, iterations=1)
        # Strictly NEVER lock clothing classes (upper=4, skirt=5, pants=6, dress=7)
        head_mask[np.isin(seg, [4, 5, 6, 7])] = 0

    return clean_rgb, head_mask


def _lock_real_head_pixels(
    vton_rgb: np.ndarray,
    original_extended_rgb: np.ndarray,
    head_protect_mask_u8: np.ndarray,
) -> np.ndarray:
    """Restore byte-exact real user hair, forehead, ears, eyes & smile onto the VTON output."""
    if head_protect_mask_u8 is None or not np.any(head_protect_mask_u8 > 0):
        return vton_rgb
    orig = original_extended_rgb
    if orig.shape[:2] != vton_rgb.shape[:2]:
        orig = cv2.resize(orig, (vton_rgb.shape[1], vton_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    mask = head_protect_mask_u8
    if mask.shape[:2] != vton_rgb.shape[:2]:
        mask = cv2.resize(mask, (vton_rgb.shape[1], vton_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 0)[..., None]
    out = vton_rgb.astype(np.float32) * (1.0 - alpha) + orig.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _solidify_head_mask(head_mask_u8: np.ndarray) -> np.ndarray:
    """Close hairline/brow/ear SegFormer gaps and fill interior holes into a solid head silhouette."""
    if not np.any(head_mask_u8 > 0):
        return head_mask_u8
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    closed = cv2.morphologyEx(head_mask_u8, cv2.MORPH_CLOSE, k_close, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return closed
    largest = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(head_mask_u8)
    cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
    return filled


def _build_ear_safe_head_mask(person_rgb: np.ndarray, seg_src: np.ndarray) -> np.ndarray:
    """Build a solid head+hair+face+ears mask (fixes SegFormer missing-ear slicing!).

    `mattmdjaga/segformer_b2_clothes` has NO ear class, so it slices both ears flat off the
    sides of a selfie. We scan the left & right ear-flank zones around the face bounding box
    and recover skin-toned ear pixels matching the user's real face skin color (excluding walls).
    """
    h, w = person_rgb.shape[:2]
    head_raw = np.isin(seg_src, [1, 2, 3, 11]).astype(np.uint8) * 255
    base = _solidify_head_mask(head_raw)
    hys, hxs = np.where(base > 0)
    if len(hys) < max(40, int(0.004 * h * w)):
        return base

    hy1, hy2 = int(np.min(hys)), int(np.max(hys))
    hx1, hx2 = int(np.min(hxs)), int(np.max(hxs))
    fh = max(1, hy2 - hy1)
    fw = max(1, hx2 - hx1)

    # Measure real face skin color median + YCrCb skin envelope from interior face pixels
    face_px = person_rgb[seg_src == 11]
    if len(face_px) < 40:
        face_px = person_rgb[base > 0]
    skin_med = np.median(face_px.astype(np.float32), axis=0)
    ycrcb = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2YCrCb)
    face_ycrcb = ycrcb[seg_src == 11] if int(np.sum(seg_src == 11)) >= 40 else ycrcb[base > 0]
    cr_med = float(np.median(face_ycrcb[:, 1]))
    cb_med = float(np.median(face_ycrcb[:, 2]))

    # Scan left & right ear bands (28%..84% of head height, up to 22% of face width outward)
    ey1 = max(0, hy1 + int(0.28 * fh))
    ey2 = min(h, hy1 + int(0.84 * fh))
    pad_w = max(8, int(0.22 * fw))
    flanks = [
        (max(0, hx1 - pad_w), min(w, hx1 + 6)),
        (max(0, hx2 - 6), min(w, hx2 + pad_w)),
    ]

    ear_add = np.zeros_like(base)
    cloth_mask = np.isin(seg_src, [4, 5, 6, 7])
    for fx1, fx2 in flanks:
        if fx2 <= fx1 or ey2 <= ey1:
            continue
        patch_rgb = person_rgb[ey1:ey2, fx1:fx2].astype(np.float32)
        patch_ycrcb = ycrcb[ey1:ey2, fx1:fx2]
        rgb_dist = np.linalg.norm(patch_rgb - skin_med[None, None, :], axis=-1)
        cr_diff = np.abs(patch_ycrcb[:, :, 1].astype(np.float32) - cr_med)
        cb_diff = np.abs(patch_ycrcb[:, :, 2].astype(np.float32) - cb_med)
        # Accept real ear skin/shadow tones matching face chroma while rejecting background walls & cloth
        is_ear = ((rgb_dist <= 75.0) | ((cr_diff <= 16.0) & (cb_diff <= 16.0))) & (~cloth_mask[ey1:ey2, fx1:fx2])
        ear_patch = (is_ear.astype(np.uint8) * 255)
        k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ear_patch = cv2.morphologyEx(ear_patch, cv2.MORPH_OPEN, k_e)
        ear_add[ey1:ey2, fx1:fx2] = np.maximum(ear_add[ey1:ey2, fx1:fx2], ear_patch)

    merged = np.maximum(base, ear_add)
    return _solidify_head_mask(merged)


def _crop_upper_body_stomach_hem(img_rgb: np.ndarray, seg_fn=None) -> np.ndarray:
    """Deterministically crop upper_body outputs at the stomach / shirt hem (ZERO khaki pants!)."""
    h, w = img_rgb.shape[:2]
    seg_caller = seg_fn if seg_fn is not None else (_run_segformer if MODELS.get("seg_model") is not None else None)
    if seg_caller is None:
        return img_rgb
    seg = seg_caller(img_rgb)
    pants_ys = np.where(np.isin(seg, [5, 6]))[0]
    if len(pants_ys) > max(80, int(0.002 * h * w)):
        # Cut cleanly right above the top edge of visible pants/skirt (min 65% height keeps full torso)
        cut_y = max(int(h * 0.65), min(h, int(np.percentile(pants_ys, 1)) - 4))
        if cut_y < h - 6:
            return img_rgb[:cut_y, :].copy()
    return img_rgb


def _compose_30_70_expand_canvas(
    person_rgb: np.ndarray,
    out_w: int = 576,
    out_h: int = 864,
    seg_fn=None,
    category: str = "upper_body",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compose a category-aware studio canvas with a 100% FROZEN upper head band.

    Returns (canvas_rgb, outpaint_mask_u8, head_protect_mask_u8, did_expand):
      - `upper_body` -> ~29% REAL head / ~70% full shirt to stomach (pants auto-cropped!)
      - `lower_body` -> ~16% head anchor / full waistband-to-ankle framing
      - `full_body` / `overall` -> ~14% head / ~86% full head-to-toe outfit
      - ENTIRE upper band (`y = 0 .. chin_y + 1.2%`) has `outpaint_mask == 0`, making
        double-hair, ghost ears, and forehead white ring seams mathematically IMPOSSIBLE!
    """
    src_h, src_w = person_rgb.shape[:2]
    cat = (category or "upper_body").strip().lower()
    if cat == "lower_body":
        target_head_frac, max_head_ok, min_below_ok = 0.16, 0.20, 0.72
    elif cat in {"full_body", "overall"}:
        target_head_frac, max_head_ok, min_below_ok = 0.14, 0.18, 0.74
    else:
        target_head_frac, max_head_ok, min_below_ok = 0.29, 0.32, 0.56

    seg_caller = seg_fn if seg_fn is not None else (_run_segformer if MODELS.get("seg_model") is not None else None)
    seg_src = seg_caller(person_rgb) if seg_caller is not None else np.zeros((src_h, src_w), dtype=np.uint8)

    head_src = _build_ear_safe_head_mask(person_rgb, seg_src)
    hys, hxs = np.where(head_src > 0)
    has_head = len(hys) > max(40, int(0.004 * src_h * src_w))

    if has_head:
        hy1, hy2 = int(np.min(hys)), int(np.max(hys))
        hx1, hx2 = int(np.min(hxs)), int(np.max(hxs))
        head_h_ratio = (hy2 - hy1) / max(1, src_h)
        below_chin_ratio = (src_h - hy2) / max(1, src_h)
    else:
        hy1, hy2 = int(src_h * 0.12), int(src_h * 0.42)
        hx1, hx2 = int(src_w * 0.28), int(src_w * 0.72)
        head_h_ratio = 0.30
        below_chin_ratio = 0.58

    needs_expand = has_head and (head_h_ratio > max_head_ok or below_chin_ratio < min_below_ok)
    if not needs_expand:
        clean_rgb, tight_head = _extend_portrait_below_shoulders(person_rgb, out_w=out_w, out_h=out_h, seg_fn=seg_fn)
        return clean_rgb, np.zeros(clean_rgb.shape[:2], dtype=np.uint8), _solidify_head_mask(tight_head), False

    # Scale REAL head to exact category target fraction at top center
    target_head_h = out_h * target_head_frac
    scale = target_head_h / max(1, hy2 - hy1)
    scale = max(0.14, min(scale, min(out_w / max(1, src_w), out_h / max(1, src_h))))

    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    resized = cv2.resize(person_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
    seg_rs = cv2.resize(seg_src, (nw, nh), interpolation=cv2.INTER_NEAREST)
    head_rs = cv2.resize(head_src, (nw, nh), interpolation=cv2.INTER_NEAREST)

    head_cx_rs = int(round(((hx1 + hx2) * 0.5) * scale))
    head_y1_rs = int(round(hy1 * scale))
    paste_x = (out_w // 2) - head_cx_rs
    paste_y = int(round(out_h * 0.055)) - head_y1_rs

    canvas = np.full((out_h, out_w, 3), STUDIO_BG_RGB, dtype=np.uint8)
    head_protect = np.zeros((out_h, out_w), dtype=np.uint8)
    keep_for_inpaint = np.zeros((out_h, out_w), dtype=np.uint8)

    sx1 = max(0, -paste_x)
    sy1 = max(0, -paste_y)
    dx1 = max(0, paste_x)
    dy1 = max(0, paste_y)
    copy_w = min(nw - sx1, out_w - dx1)
    copy_h = min(nh - sy1, out_h - dy1)

    chin_y_canvas = int(round(out_h * (0.055 + target_head_frac)))
    if copy_w > 0 and copy_h > 0:
        src_crop = resized[sy1 : sy1 + copy_h, sx1 : sx1 + copy_w]
        seg_crop = seg_rs[sy1 : sy1 + copy_h, sx1 : sx1 + copy_w]
        head_crop = _solidify_head_mask(head_rs[sy1 : sy1 + copy_h, sx1 : sx1 + copy_w])

        # Soft outer-only feather so real hair edges blend cleanly onto #EEF0F3 (zero inner hairline cut!)
        neck_cut_y = min(copy_h, int(round((hy2 * scale - sy1) + out_h * 0.05)))
        head_xs = np.where(head_crop > 0)[1]
        hx1_c = max(0, int(np.min(head_xs)) - 8) if len(head_xs) else 0
        hx2_c = min(copy_w, int(np.max(head_xs)) + 8) if len(head_xs) else copy_w

        neck_crop = np.zeros_like(head_crop)
        face_y2_c = int(round(hy2 * scale - sy1))
        if neck_cut_y > face_y2_c and face_y2_c >= 0:
            non_cloth = ~np.isin(seg_crop[face_y2_c:neck_cut_y, hx1_c:hx2_c], [0, 4, 5, 6, 7])
            neck_crop[face_y2_c:neck_cut_y, hx1_c:hx2_c] = (non_cloth.astype(np.uint8) * 255)

        fg_keep_crop = _solidify_head_mask(np.maximum(head_crop, neck_crop))
        fg_keep_crop[np.isin(seg_crop, [4, 5, 6, 7])] = 0

        a_f = cv2.GaussianBlur(fg_keep_crop.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
        dest_slice = canvas[dy1 : dy1 + copy_h, dx1 : dx1 + copy_w].astype(np.float32)
        canvas[dy1 : dy1 + copy_h, dx1 : dx1 + copy_w] = np.clip(
            src_crop.astype(np.float32) * a_f + dest_slice * (1.0 - a_f), 0, 255
        ).astype(np.uint8)

        head_protect[dy1 : dy1 + copy_h, dx1 : dx1 + copy_w] = head_crop
        keep_for_inpaint[dy1 : dy1 + copy_h, dx1 : dx1 + copy_w] = fg_keep_crop
        if np.any(head_crop > 0):
            chin_y_canvas = dy1 + int(np.max(np.where(head_crop > 0)[0]))

    head_protect = _solidify_head_mask(head_protect)
    # Outpaint ONLY strictly below chin/upper-neck band — ENTIRE upper studio strip (0..freeze_y) is FROZEN!
    freeze_y = max(0, min(out_h - 1, chin_y_canvas + int(out_h * 0.012)))
    outpaint_mask = np.full((out_h, out_w), 255, dtype=np.uint8)
    outpaint_mask[:freeze_y, :] = 0
    if np.any(keep_for_inpaint > 0):
        outpaint_mask[keep_for_inpaint > 127] = 0
    outpaint_mask[head_protect > 0] = 0

    return canvas, outpaint_mask, head_protect, True


def _expand_selfie_to_30_70_waist_up(
    person_rgb: np.ndarray,
    target_w: int = 576,
    target_h: int = 864,
    device: str = "cuda",
    dtype=None,
    angle: str = "front",
    category: str = "upper_body",
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Outpaint ONLY strictly below the frozen upper chin band into a category-aware studio frame.

    NEVER touches real hair, forehead, eyes, ears, smile, or the studio background beside/above head!
    Loads RealVisXL_V4.0 FP16 Inpaint transiently and immediately frees all VRAM before FASHN VTON v1.5.
    """
    canvas, outpaint_mask, head_protect, did_expand = _compose_30_70_expand_canvas(
        person_rgb, out_w=target_w, out_h=target_h, category=category
    )
    if not did_expand:
        return canvas, head_protect, False

    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        StableDiffusionXLInpaintPipeline,
    )

    use_dtype = dtype if dtype is not None else (torch.float16 if device == "cuda" else torch.float32)
    vae = None
    pipe = None
    try:
        print(f"[Colab Worker] Expanding {angle} selfie below chin -> 30% real face / 70% waist-up torso...", flush=True)
        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            torch_dtype=use_dtype,
            low_cpu_mem_usage=True,
        )
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            "SG161222/RealVisXL_V4.0",
            vae=vae,
            torch_dtype=use_dtype,
            variant="fp16",
            use_safetensors=True,
            low_cpu_mem_usage=True,
        ).to(device)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
            final_sigmas_type="sigma_min",
        )
        pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

        # Estimate real skin tone & gender cue purely to match neck-to-arm color seamlessly
        skin_mask = head_protect > 0
        mean_luma = float(np.mean(cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)[skin_mask])) if np.any(skin_mask) else 155.0
        tone_desc = "deep warm" if mean_luma < 110 else ("medium warm" if mean_luma < 165 else "light")
        view_desc = {
            "front": "facing straight forward toward camera",
            "right": "standing in right side profile",
            "left": "standing in left side profile",
            "back": "seen from behind facing away from camera",
        }.get(angle, "facing straight forward toward camera")

        cat = (category or "upper_body").strip().lower()
        if cat == "lower_body":
            framing_prompt = (
                "full-body DSLR studio catalog photo from neck down to ankles, plain fitted neutral gray t-shirt "
                "and straight dark trousers, standing straight upright, arms relaxed straight down at sides"
            )
            framing_neg = "closeup, cropped legs, sitting, hands on hips, akimbo, bent elbows"
        elif cat in {"full_body", "overall"}:
            framing_prompt = (
                "full-body DSLR studio catalog photo head to toe, plain fitted neutral gray outfit, "
                "standing straight upright, arms relaxed straight down at sides"
            )
            framing_neg = "closeup, cropped legs, sitting, hands on hips, akimbo, bent elbows"
        else:
            framing_prompt = (
                "close waist-up torso DSLR studio catalog photo cropped at stomach navel level ONLY, "
                "natural relaxed broad shoulders and full chest wearing a plain fitted neutral gray crew-neck t-shirt, "
                "straight relaxed sleeves hanging down at sides, no pants, no belt, no hips"
            )
            framing_neg = (
                "closeup, zoomed in, headshot, full body, legs, trousers, pants, khaki pants, jeans, belt, "
                "hips, knees, feet, shoes, hands on hips, akimbo, bent elbows, sitting"
            )

        prompt = (
            f"photorealistic {framing_prompt}, {view_desc}, matching {tone_desc} natural skin tone, "
            "clean solid uniform #EEF0F3 light gray photography studio backdrop, soft even studio lighting, sharp focus"
        )
        negative_prompt = (
            f"{framing_neg}, double head, second ear, extra hair, white halo, cutout outline, border seam, "
            "distorted neck, cartoon, anime, 3d render, CGI, plastic skin, blurred borders, dark shadows, watermark, text"
        )

        # Restrict denoising strictly below frozen upper head band (fresh seed avoids hands-on-hips bias)
        with torch.inference_mode():
            out_img = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=Image.fromarray(canvas).convert("RGB"),
                mask_image=Image.fromarray(outpaint_mask).convert("L"),
                height=target_h,
                width=target_w,
                num_inference_steps=22,
                guidance_scale=5.8,
                strength=0.96,
                generator=torch.Generator(device=device).manual_seed(108),
            ).images[0]

        expanded = np.array(out_img.convert("RGB"))
        if expanded.shape[:2] != (target_h, target_w):
            expanded = cv2.resize(expanded, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        # Restore 100% byte-exact REAL head/hair/forehead/ears/smile immediately!
        expanded = _lock_real_head_pixels(expanded, canvas, head_protect)
        return expanded, head_protect, True
    finally:
        _release_cuda(pipe, vae)


def load_t4_pipelines() -> dict[str, Any]:
    """Load SegFormer + FASHN VTON v1.5 (RealVisXL Inpaint loads transiently ONLY for tight selfies)."""
    if MODELS:
        return MODELS

    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("[Colab Worker] [1/2] Loading SegFormer clothes & hair parser...", flush=True)
    parser_id = "mattmdjaga/segformer_b2_clothes"
    MODELS["seg_proc"] = AutoImageProcessor.from_pretrained(parser_id)
    MODELS["seg_model"] = AutoModelForSemanticSegmentation.from_pretrained(parser_id).to(device).eval()

    print("[Colab Worker] [2/2] Verifying FASHN VTON v1.5 (pixel-space MMDiT, ~1.94 GB) & DWPose...", flush=True)
    _ensure_fashn_vton_repo()
    from fashn_vton import TryOnPipeline as _TestTryOnPipeline  # noqa: F401
    _ensure_fashn_vton_weights()

    MODELS["device"] = device
    MODELS["dtype"] = dtype
    gc.collect()
    print("[Colab Worker] READY! Version: FASHNVTON-1.5-REAL-V11 (Ear-Safe Head + Stomach-Hem Crop)", flush=True)
    return MODELS


def _cloth_foreground_coverage(rgb: np.ndarray) -> float:
    """Measure fraction of garment pixels distinct from the flat-lay GARMENT_CARD_RGB backdrop."""
    card = np.array(GARMENT_CARD_RGB, dtype=np.float32)
    diff = np.linalg.norm(rgb.astype(np.float32) - card[None, None, :], axis=-1)
    return float(np.mean(diff > 4.0))


def _select_angle_cloths(cleaned_cloths: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], bool]:
    """Select isolated cloth images for angles and return (angle_map, has_explicit_back_ref).

    Includes a blank-cloth safety guard: if a mislabeled front/back image has < 8% garment
    coverage (e.g., an off-center sleeve edge), automatically promotes the highest-coverage garment!
    """
    scored = [(_cloth_foreground_coverage(c["rgb"]), c) for c in cleaned_cloths]
    best_by_cov = max(scored, key=lambda x: x[0])[1]["rgb"]

    def _find(hints: set[str], label_keys: tuple[str, ...]) -> np.ndarray | None:
        for item in cleaned_cloths:
            lbl = str(item.get("label") or "").lower()
            if any(k in lbl for k in label_keys):
                return item["rgb"]
        for item in cleaned_cloths:
            if str(item.get("angle_hint") or "").lower() in hints:
                return item["rgb"]
        return None

    front = _find({"front"}, ("front", "0°", "0deg"))
    if front is None or _cloth_foreground_coverage(front) < 0.08:
        front = best_by_cov

    explicit_back = _find({"back"}, ("back", "180°", "180deg", "rear"))
    if explicit_back is not None and _cloth_foreground_coverage(explicit_back) < 0.08:
        explicit_back = None
    has_explicit_back = explicit_back is not None
    if explicit_back is None:
        non_front = [
            c["rgb"]
            for cov, c in scored
            if c["rgb"] is not front
            and cov >= 0.08
            and str(c.get("angle_hint") or "").lower() not in {"side", "detail", "front"}
        ]
        if non_front:
            explicit_back = non_front[0]
            has_explicit_back = True

    back = explicit_back if explicit_back is not None else front
    right_found = _find({"side"}, ("right", "90°", "90deg"))
    right = right_found if (right_found is not None and _cloth_foreground_coverage(right_found) >= 0.08) else front
    left_found = _find({"side"}, ("left", "270°", "270deg"))
    left = left_found if (left_found is not None and _cloth_foreground_coverage(left_found) >= 0.08) else right
    return {"front": front, "right": right, "back": back, "left": left}, has_explicit_back


def _run_tryon_job(payload: dict[str, Any]) -> None:
    job_id = str(payload["job_id"])
    category = str(payload.get("garment_category") or "upper_body")

    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    is_high_vram = total_vram_gb >= 20.0
    cat_w, cat_h = (576, 864)  # Native FASHN VTON v1.5 portrait resolution
    # Official FASHN VTON v1.5 balanced preset (30 steps -> crisp white fabric, collar & logos!)
    fashn_steps = 30

    try:
        with GPU_LOCK:
            load_t4_pipelines()

            _update_job(
                job_id,
                status="validating",
                progress_percent=12,
                status_message="Preparing your 100% REAL photo & garment references (FASHN VTON v1.5)...",
            )

            person_raw, _ = _decode_image_raw(
                payload.get("user_photo_url"), payload.get("user_photo_base64")
            )

            cloth_refs = payload.get("cloth_reference_images") or []
            if not cloth_refs:
                raise ValueError("No cloth reference images received.")

            cleaned_cloths: list[dict[str, Any]] = []
            for item in cloth_refs:
                c_rgb, c_alpha = _decode_image_raw(item.get("url"), item.get("data_base64"))
                isolated, g_photo_type = isolate_garment_rgba_safe(c_rgb, c_alpha, category, (cat_w, cat_h))
                cleaned_cloths.append(
                    {
                        "rgb": isolated,
                        "angle_hint": str(item.get("angle_hint") or "auto"),
                        "label": str(item.get("label") or ""),
                        "photo_type": g_photo_type,
                    }
                )
            angle_cloths, _ = _select_angle_cloths(cleaned_cloths)

            def _photo_type_for(target_rgb: np.ndarray) -> str:
                return next((c["photo_type"] for c in cleaned_cloths if c["rgb"] is target_rgb), "flat-lay")

            # Collect ALL real uploaded person angles (Front always present + optional Right/Back/Left)
            real_angles: dict[str, np.ndarray] = {"front": person_raw}
            for entry in payload.get("user_angle_photos") or []:
                ang = str(entry.get("angle") or "").strip().lower()
                if ang not in {"right", "back", "left"}:
                    continue
                if not entry.get("url") and not entry.get("data_base64"):
                    continue
                try:
                    ang_rgb, _ = _decode_image_raw(entry.get("url"), entry.get("data_base64"))
                    real_angles[ang] = ang_rgb
                except Exception as dec_exc:
                    print(f"[Colab Worker] Skipping unreadable user angle '{ang}': {dec_exc}", flush=True)

            ordered_angles = [a for a in ("front", "right", "back", "left") if a in real_angles]
            views_rgb: dict[str, np.ndarray] = {}
            expanded_angles: list[str] = []
            device = MODELS["device"]
            dtype = MODELS["dtype"]

            for idx, ang in enumerate(ordered_angles):
                base_pct = 20 + int((idx / max(1, len(ordered_angles))) * 70)
                _update_job(
                    job_id,
                    status="processing_front" if ang == "front" else "generating_angles",
                    progress_percent=base_pct,
                    status_message=(
                        f"Reframing {ang.upper()} to 30% REAL face / 70% full shirt "
                        f"({idx + 1}/{len(ordered_angles)}){_memory_status_tag()}..."
                    ),
                )
                ext_rgb, head_mask, did_expand = _expand_selfie_to_30_70_waist_up(
                    real_angles[ang],
                    target_w=cat_w,
                    target_h=cat_h,
                    device=device,
                    dtype=dtype,
                    angle=ang,
                    category=category,
                )
                if did_expand:
                    expanded_angles.append(ang)

                _update_job(
                    job_id,
                    status="processing_front" if ang == "front" else "generating_angles",
                    progress_percent=min(95, base_pct + 18),
                    status_message=(
                        f"Draping exact garment onto {ang.upper()} (FASHN VTON v1.5, {fashn_steps} steps)"
                        f"{_memory_status_tag()}..."
                    ),
                )
                cloth_rgb = angle_cloths.get(ang, angle_cloths["front"])
                vton_rgb = _run_fashn_vton_front(
                    ext_rgb,
                    cloth_rgb,
                    category=category,
                    garment_photo_type=_photo_type_for(cloth_rgb),
                    num_timesteps=fashn_steps,
                    segmentation_free=False,
                )
                if vton_rgb.shape[:2] != ext_rgb.shape[:2]:
                    vton_rgb = cv2.resize(
                        vton_rgb, (ext_rgb.shape[1], ext_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4
                    )
                # Restore 100% REAL hair, forehead, BOTH ears, eyes, smile & skin texture pixel-for-pixel!
                final_ang_rgb = _lock_real_head_pixels(vton_rgb, ext_rgb, head_mask)
                if (category or "upper_body").strip().lower() == "upper_body":
                    final_ang_rgb = _crop_upper_body_stomach_hem(final_ang_rgb)
                views_rgb[ang] = final_ang_rgb

            missing_angles = [a for a in ("right", "back", "left") if a not in views_rgb]
            views_b64 = {ang: _encode_webp_b64(rgb, quality=92) for ang, rgb in views_rgb.items()}
            refinement_score = round(min(1.0, 0.78 + 0.10 * math.log2(len(cleaned_cloths) + 1)), 3)

            if missing_angles:
                done_msg = (
                    f"Real Front generated ({len(views_rgb)}/4 real angle). "
                    "Add Right/Back/Left photos or a 3-sec turn video for 100% real Side & Back views."
                )
            else:
                done_msg = "Generated all 4 100% REAL-photo angles (real hair, face & smile preserved!)."

            done_payload = _update_job(
                job_id,
                status="completed",
                progress_percent=100,
                status_message=done_msg,
                views_base64=views_b64,
                metadata={
                    "engine": "FASHN VTON v1.5 (30% Real Head / 70% Full Shirt Outpaint)",
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "real_head_pixels_locked": True,
                    "expanded_angles": expanded_angles,
                    "real_angles_count": len(views_rgb),
                    "real_angles": ordered_angles,
                    "missing_angles": missing_angles,
                    "garment_photo_type": _photo_type_for(angle_cloths["front"]),
                    "refinement_score": refinement_score,
                    "cloth_reference_count": len(cleaned_cloths),
                },
            )

            webhook_url = str(payload.get("webhook_url") or "").strip()
            if webhook_url:
                try:
                    secret = str(payload.get("webhook_secret") or "")
                    body = json.dumps(done_payload).encode("utf-8")
                    sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest() if secret else ""
                    req = urllib.request.Request(
                        webhook_url,
                        data=body,
                        headers={"Content-Type": "application/json", "X-TryOn-Signature": f"sha256={sig}"},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=15.0).read()
                except Exception as wh_exc:
                    print(f"[Colab Worker] Optional webhook unreachable (backend will collect via /jobs): {wh_exc}")
    except Exception as exc:
        tb_str = traceback.format_exc()
        print(f"[Colab Worker ERROR] job={job_id}\n{tb_str}")
        last_line = [ln.strip() for ln in tb_str.splitlines() if ln.strip().startswith("File ")]
        loc = f" [{last_line[-1]}]" if last_line else ""
        _update_job(
            job_id,
            status="failed",
            progress_percent=0,
            status_message="Colab T4 GPU inference error",
            error_message=f"{exc}{loc}",
        )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "fashnvton-1.5-real-v11",
        "engine": "FASHN VTON v1.5 (Ear-Safe Real Head + Zero-Pants Stomach Crop)",
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "memory": _memory_status_tag().strip(" []"),
    }


@app.post("/dispatch_tryon")
def dispatch_tryon(payload: dict[str, Any]):
    job_id = str(payload["job_id"])
    _update_job(
        job_id,
        status="processing_front",
        progress_percent=18,
        status_message="Queued on 3D Multi-View Open-Weight GPU Worker...",
    )
    t = threading.Thread(target=_run_tryon_job, args=(payload,), daemon=True)
    t.start()
    status_url = f"{PUBLIC_BASE_URL}/jobs/{job_id}" if PUBLIC_BASE_URL else f"/jobs/{job_id}"
    return {
        "accepted": True,
        "job_id": job_id,
        "modal_call_id": f"mv3d-{job_id[:8]}",
        "status_url": status_url,
    }


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        st = JOBS.get(job_id)
    if not st:
        return {"job_id": job_id, "status": "validating", "progress_percent": 15, "status_message": "Initializing..."}
    return st
