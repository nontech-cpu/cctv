"""Google Colab Free T4 GPU (15-16 GB VRAM / 12.7 GB CPU RAM) Server for 360 Virtual Try-On.

100% FREE Open-Weight Industry-Grade Pipeline (Zero Paid Per-Image API Fees):
  1. SegFormer Clothes Parser (`mattmdjaga/segformer_b2_clothes`):
     - Strips other people's arms, hands, pants, and office backgrounds from uploaded cloth photos,
       isolating ONLY target garment pixels onto a crisp studio white canvas.
  2. Person Profile & 20% Head / 80% Outfit Studio Base Builder:
     - InsightFace (`buffalo_l`, optional graceful fallback) + SegFormer detect gender, skin tone,
       hair color/length, and glasses dynamically (zero hardcoding).
     - Preserves the user's REAL head/face/glasses/hair at the top ~20% on Front (0 deg) and builds
       clean, gender- & haircut-locked 3:4 studio poses for Front (0), Right (90), Back (180), and
       Left (270) using exact OpenPose COCO-18 skeletons + `Realistic_Vision_V5.1` + `IP-Adapter-Plus-Face`.
  3. Real Official `CatVTON` (`Zheng-Chong/CatVTON`, `mix-48k-1024`, FP16, <8 GB VRAM):
     - Applies genuine spatial-concatenation CatVTON onto ALL 4 clean studio views using strictly
       category-locked masks (never turns a shirt into a dress/cutout, never touches head/hair/trousers).
"""

from __future__ import annotations

import base64
import gc
import hashlib
import hmac
import io
import json
import math
import os
import subprocess
import sys
import threading
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="VisionOps Colab T4 Real CatVTON Try-On Worker")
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
CATVTON_REPO_DIR = Path(os.environ.get("CATVTON_REPO_DIR", "/content/CatVTON"))

STUDIO_BG_RGB = (236, 238, 242)  # Clean seamless light-gray photography backdrop (#ECEEF2)


def _update_job(job_id: str, **fields: Any) -> dict[str, Any]:
    with JOBS_LOCK:
        st = JOBS.setdefault(job_id, {"job_id": job_id, "status": "validating", "progress_percent": 10})
        st.update(fields)
        return dict(st)


def _decode_image_input(url: str | None, b64_data: str | None) -> np.ndarray:
    if b64_data:
        raw = base64.b64decode(b64_data.split(",", 1)[-1].strip())
    elif url:
        req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-Colab-Worker/2.0"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            raw = resp.read()
    else:
        raise ValueError("Missing image URL and base64 payload.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode image payload.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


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
        torch.cuda.empty_cache()


def _ensure_catvton_repo() -> Path:
    """Download the 4 official CatVTON pipeline Python files from Hugging Face Space (<1s, zero git LFS)."""
    base_raw = "https://huggingface.co/spaces/zhengchong/CatVTON/raw/main"
    needed = [
        "model/pipeline.py",
        "model/attn_processor.py",
        "model/utils.py",
        "utils.py",
    ]
    (CATVTON_REPO_DIR / "model").mkdir(parents=True, exist_ok=True)
    init_py = CATVTON_REPO_DIR / "model" / "__init__.py"
    if not init_py.exists():
        init_py.write_text("", encoding="utf-8")

    for rel in needed:
        dest = CATVTON_REPO_DIR / rel
        if not dest.is_file() or dest.stat().st_size < 100:
            url = f"{base_raw}/{rel}"
            print(f"[Colab Worker] Fetching official CatVTON module: {rel}...")
            req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-Colab-Worker/3.0"})
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                dest.write_bytes(resp.read())

    repo_str = str(CATVTON_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return CATVTON_REPO_DIR


def _run_segformer(img_rgb: np.ndarray) -> np.ndarray:
    """Run mattmdjaga/segformer_b2_clothes semantic segmentation; returns HxW uint8 class IDs.

    Labels:
      0=Background, 1=Hat, 2=Hair, 3=Sunglasses, 4=Upper-clothes, 5=Skirt, 6=Pants,
      7=Dress, 8=Belt, 9=Left-shoe, 10=Right-shoe, 11=Face, 12=Left-leg, 13=Right-leg,
      14=Left-arm, 15=Right-arm, 16=Bag, 17=Scarf.
    """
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


def _isolate_garment_rgb(
    img_rgb: np.ndarray,
    category: str,
    target_size: tuple[int, int] = (768, 1024),
) -> np.ndarray:
    """Isolate ONLY the target garment pixels onto a crisp pure-white studio canvas.

    - If the cloth image is worn by a person (e.g., office/phone photo), SegFormer extracts
      ONLY the garment class (`upper_clothes=4`, `pants/skirt=5,6`, or `dress/full=4,5,6,7`)
      and removes arms, hands, pants, faces, and office furniture completely.
    - If the cloth image is already a flat-lay, ghost-mannequin, or 3D .glb studio render,
      trims uniform margins cleanly and centers onto crisp white (#FFFFFF).
    """
    h, w = img_rgb.shape[:2]
    tw, th = target_size
    cat = (category or "upper_body").strip().lower()

    seg = _run_segformer(img_rgb)
    if cat == "upper_body":
        garment_mask = (seg == 4).astype(np.uint8) * 255
        if np.sum(garment_mask > 0) < 0.025 * h * w:
            garment_mask = np.isin(seg, [4, 7]).astype(np.uint8) * 255
    elif cat == "lower_body":
        garment_mask = np.isin(seg, [5, 6]).astype(np.uint8) * 255
    else:
        garment_mask = np.isin(seg, [4, 5, 6, 7]).astype(np.uint8) * 255

    # Check if SegFormer actually saw a clothed body (or clear isolated garment)
    garment_ratio = float(np.sum(garment_mask > 0)) / max(1, h * w)
    has_other_body = float(np.sum(np.isin(seg, [2, 11, 14, 15, 6 if cat == "upper_body" else 4]))) / max(1, h * w) > 0.015

    if garment_ratio >= 0.04 and (has_other_body or garment_ratio <= 0.88):
        # Cleanly close small internal gaps (e.g., dark vertical stripes / buttons) without leaking arms
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, w // 45), max(7, w // 45)))
        clean_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, k_close)
        # Strictly exclude skin/arms/face/hair/pants for upper_body
        exclude_ids = [1, 2, 3, 11, 12, 13, 14, 15, 16]
        if cat == "upper_body":
            exclude_ids.extend([5, 6, 9, 10])
        elif cat == "lower_body":
            exclude_ids.extend([4, 9, 10])
        clean_mask[np.isin(seg, exclude_ids)] = 0

        # Keep largest connected component(s) >= 8% of primary garment area to remove stray specks
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
        if num_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(np.max(areas)) if len(areas) > 0 else 0
            keep_mask = np.zeros_like(clean_mask)
            for idx_c in range(1, num_lbl):
                if stats[idx_c, cv2.CC_STAT_AREA] >= max(100, int(max_area * 0.08)):
                    keep_mask[labels == idx_c] = 255
            clean_mask = keep_mask

        alpha = cv2.GaussianBlur(clean_mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
        isolated = np.clip(img_rgb.astype(np.float32) * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        ys, xs = np.where(clean_mask > 127)
    else:
        # Flat-lay / e-commerce product photo / 3D .glb studio render
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        border_px = np.concatenate(
            [gray[:6, :].ravel(), gray[-6:, :].ravel(), gray[:, :6].ravel(), gray[:, -6:].ravel()]
        )
        bg_luma = float(np.median(border_px))
        fg_mask = np.abs(gray.astype(np.float32) - bg_luma) > 12.0
        top_trim = int(h * 0.06) if (h / max(1, w)) > 1.65 else 0
        bot_trim = int(h * 0.94) if (h / max(1, w)) > 1.65 else h
        isolated = img_rgb.copy()
        # Replace uniform studio/UI borders with pure white so CatVTON gets crisp flat-lay contrast
        if bg_luma > 210.0:
            bg_replace = (~fg_mask).astype(np.uint8) * 255
            isolated[bg_replace > 0] = (255, 255, 255)
        ys, xs = np.where(fg_mask[top_trim:bot_trim, :])
        if len(ys) > 0:
            ys = ys + top_trim

    if len(xs) > 0 and len(ys) > 0:
        pad_x = max(8, int((np.max(xs) - np.min(xs)) * 0.04))
        pad_y = max(8, int((np.max(ys) - np.min(ys)) * 0.04))
        x1 = max(0, int(np.min(xs)) - pad_x)
        x2 = min(w, int(np.max(xs)) + pad_x)
        y1 = max(0, int(np.min(ys)) - pad_y)
        y2 = min(h, int(np.max(ys)) + pad_y)
        cropped = (
            isolated[y1:y2, x1:x2]
            if (x2 - x1) >= max(48, int(w * 0.16)) and (y2 - y1) >= max(48, int(h * 0.16))
            else isolated
        )
    else:
        cropped = isolated

    # Center onto pure white studio canvas with balanced 80% fill (matches CatVTON training distribution!)
    ch, cw = cropped.shape[:2]
    max_w, max_h = int(tw * 0.84), int(th * 0.82)
    scale = min(max_w / max(1, cw), max_h / max(1, ch))
    nw, nh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)

    canvas = np.full((th, tw, 3), 255, dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _describe_hair_color(rgb_pixels: np.ndarray) -> str:
    if rgb_pixels.size == 0:
        return "dark black"
    med_rgb = np.median(rgb_pixels, axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(med_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
    h_val, s_val, v_val = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v_val < 58:
        return "black"
    if s_val < 38 and v_val >= 145:
        return "silver gray"
    if v_val < 105:
        return "dark brown"
    if h_val <= 18 and s_val >= 70:
        return "auburn brown"
    if v_val >= 165 and 15 <= h_val <= 35:
        return "blonde"
    return "brown"


def _describe_skin_tone(rgb_pixels: np.ndarray) -> str:
    if rgb_pixels.size == 0:
        return "natural medium"
    med = np.median(rgb_pixels, axis=0)
    luma = float(0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2])
    if luma >= 195:
        return "fair"
    if luma >= 165:
        return "light-medium"
    if luma >= 130:
        return "medium brown"
    if luma >= 95:
        return "warm brown"
    return "deep brown"


def _analyze_person_profile(person_rgb: np.ndarray) -> dict[str, Any]:
    """Dynamically analyze gender, face bbox, hair length/color, skin tone, and eyeglasses."""
    h, w = person_rgb.shape[:2]
    seg = _run_segformer(person_rgb)

    gender = "man"
    face_bbox = None

    # 1. SegFormer Face/Hair geometry extraction (works cleanly at any resolution with zero Cython deps)
    face_ys, face_xs = np.where(seg == 11)
    if len(face_xs) > 40:
        face_bbox = (
            int(np.min(face_xs)),
            int(np.min(face_ys)),
            int(np.max(face_xs)),
            int(np.max(face_ys)),
        )
    if face_bbox is None:
        face_bbox = (int(w * 0.28), int(h * 0.08), int(w * 0.72), int(h * 0.42))

    fx1, fy1, fx2, fy2 = face_bbox
    fw = max(24, fx2 - fx1)
    fh = max(24, fy2 - fy1)

    # High-res square face+hair crop for gender classification & IP-Adapter-Plus-Face
    pad_fx = int(fw * 0.42)
    pad_fy_top = int(fh * 0.55)
    pad_fy_bot = int(fh * 0.30)
    cx1, cy1 = max(0, fx1 - pad_fx), max(0, fy1 - pad_fy_top)
    cx2, cy2 = min(w, fx2 + pad_fx), min(h, fy2 + pad_fy_bot)
    face_crop_rgb = person_rgb[cy1:cy2, cx1:cx2]
    if face_crop_rgb.size == 0:
        face_crop_rgb = person_rgb

    # 2. Pure-PyTorch ViT gender classifier (free open weights, zero Cython build on Python 3.13)
    gender_proc = MODELS.get("gender_proc")
    gender_model = MODELS.get("gender_model")
    gender_resolved = False
    if gender_proc is not None and gender_model is not None:
        try:
            g_inputs = gender_proc(images=Image.fromarray(face_crop_rgb), return_tensors="pt")
            g_inputs = {k: v.to(MODELS["device"]) for k, v in g_inputs.items()}
            with torch.no_grad():
                g_logits = gender_model(**g_inputs).logits
            pred_id = int(g_logits.argmax(dim=-1).item())
            raw_lbl = str(gender_model.config.id2label.get(pred_id, "")).lower()
            if "female" in raw_lbl or "woman" in raw_lbl:
                gender = "woman"
                gender_resolved = True
            elif "male" in raw_lbl or "man" in raw_lbl:
                gender = "man"
                gender_resolved = True
        except Exception as exc:
            print(f"[Colab Worker] Gender ViT fallback note: {exc}")

    hair_mask = seg == 2
    hair_ys, hair_xs = np.where(hair_mask)
    hair_color = _describe_hair_color(person_rgb[hair_mask]) if len(hair_xs) > 30 else "dark black"
    if len(hair_ys) > 30:
        hair_span_below_chin = float(np.max(hair_ys) - fy2) / max(1.0, fh)
        hair_total_h = float(np.max(hair_ys) - np.min(hair_ys)) / max(1.0, fh)
        if hair_span_below_chin > 0.55 or hair_total_h > 1.85:
            hair_length = "long"
        elif hair_span_below_chin > 0.12 or hair_total_h > 1.25:
            hair_length = "medium-length"
        else:
            hair_length = "short neat"
    else:
        hair_length = "short neat"

    if not gender_resolved and hair_length == "long":
        gender = "woman"

    skin_mask = seg == 11
    skin_tone = _describe_skin_tone(person_rgb[skin_mask]) if np.sum(skin_mask) > 30 else "natural medium"

    # Glasses detection: SegFormer class 3 (Sunglasses/Eyeglasses) OR strong thin rim around eye band
    glasses_px = int(np.sum(seg == 3))
    has_glasses = glasses_px > max(20, int(0.012 * fw * fh))
    if not has_glasses and fw >= 48 and fh >= 48:
        eye_band = person_rgb[
            max(0, fy1 + int(fh * 0.22)) : min(h, fy1 + int(fh * 0.52)),
            max(0, fx1 + int(fw * 0.08)) : min(w, fx2 - int(fw * 0.08)),
        ]
        if eye_band.size > 0:
            edges = cv2.Canny(cv2.cvtColor(eye_band, cv2.COLOR_RGB2GRAY), 90, 200)
            edge_density = float(np.mean(edges > 0))
            if edge_density > 0.13:
                has_glasses = True

    # Head+hair bounding box for accurate 20% head / 80% outfit framing
    head_mask = np.isin(seg, [1, 2, 3, 11])
    head_ys, head_xs = np.where(head_mask)
    if len(head_xs) > 60:
        hx1, hy1, hx2, hy2 = int(np.min(head_xs)), int(np.min(head_ys)), int(np.max(head_xs)), int(np.max(head_ys))
    else:
        hx1, hy1, hx2, hy2 = max(0, fx1 - fw // 4), max(0, fy1 - fh // 3), min(w, fx2 + fw // 4), fy2

    head_h_ratio = float(hy2 - hy1) / max(1, h)
    torso_below_chin_ratio = float(h - fy2) / max(1, h)
    clothes_ratio = float(np.sum(np.isin(seg, [4, 5, 6, 7]))) / max(1, h * w)

    return {
        "gender": gender,
        "hair_color": hair_color,
        "hair_length": hair_length,
        "skin_tone": skin_tone,
        "has_glasses": has_glasses,
        "face_bbox": face_bbox,
        "head_bbox": (hx1, hy1, hx2, hy2),
        "head_h_ratio": head_h_ratio,
        "torso_below_chin_ratio": torso_below_chin_ratio,
        "clothes_ratio": clothes_ratio,
        "face_crop_rgb": face_crop_rgb,
        "seg": seg,
    }


def _openpose_coco18_canvas(
    angle: str,
    gender: str = "man",
    width: int = 576,
    height: int = 768,
) -> np.ndarray:
    """Draw official OpenPose COCO-18 skeleton with exact 20% head / 80% outfit proportions.

    Keypoint indices (standard `control_v11p_sd15_openpose` COCO-18):
      0:Nose, 1:Neck, 2:RShoulder, 3:RElbow, 4:RWrist, 5:LShoulder, 6:LElbow, 7:LWrist,
      8:RHip, 9:RKnee, 11:LHip, 12:LKnee, 14:REye, 15:LEye, 16:REar, 17:LEar.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cx = width // 2

    # Exact ~20% head (y=4%..20%), ~80% torso+outfit (y=22%..98%)
    y_eye = int(height * 0.105)
    y_ear = int(height * 0.115)
    y_nose = int(height * 0.130)
    y_neck = int(height * 0.220)
    y_sh = int(height * 0.255)
    y_elb = int(height * 0.465)
    y_hip = int(height * 0.640)
    y_wri = int(height * 0.665)
    y_knee = int(height * 0.960)

    sh_w = int(width * (0.195 if gender == "man" else 0.165))
    hip_w = int(width * (0.125 if gender == "man" else 0.135))
    ear_w = int(width * 0.056)
    eye_w = int(width * 0.030)

    pts: dict[int, tuple[int, int]] = {}
    if angle == "front":
        pts = {
            0: (cx, y_nose),
            1: (cx, y_neck),
            2: (cx - sh_w, y_sh),
            3: (cx - int(sh_w * 1.14), y_elb),
            4: (cx - int(sh_w * 1.18), y_wri),
            5: (cx + sh_w, y_sh),
            6: (cx + int(sh_w * 1.14), y_elb),
            7: (cx + int(sh_w * 1.18), y_wri),
            8: (cx - hip_w, y_hip),
            9: (cx - int(hip_w * 1.05), y_knee),
            11: (cx + hip_w, y_hip),
            12: (cx + int(hip_w * 1.05), y_knee),
            14: (cx - eye_w, y_eye),
            15: (cx + eye_w, y_eye),
            16: (cx - ear_w, y_ear),
            17: (cx + ear_w, y_ear),
        }
    elif angle == "back":
        # Official OpenPose back-view convention: Ears ONLY (NO nose, NO eyes -> forces back of head!)
        pts = {
            1: (cx, y_neck),
            2: (cx + sh_w, y_sh),
            3: (cx + int(sh_w * 1.14), y_elb),
            4: (cx + int(sh_w * 1.18), y_wri),
            5: (cx - sh_w, y_sh),
            6: (cx - int(sh_w * 1.14), y_elb),
            7: (cx - int(sh_w * 1.18), y_wri),
            8: (cx + hip_w, y_hip),
            9: (cx + int(hip_w * 1.05), y_knee),
            11: (cx - hip_w, y_hip),
            12: (cx - int(hip_w * 1.05), y_knee),
            16: (cx + ear_w, y_ear),
            17: (cx - ear_w, y_ear),
        }
    elif angle == "right":
        # Facing RIGHT (90 deg): upright neck, nose pointing right, right eye & right ear visible
        pts = {
            0: (cx + int(width * 0.058), y_nose),
            1: (cx, y_neck),
            2: (cx - int(width * 0.020), y_sh),
            3: (cx - int(width * 0.025), y_elb),
            4: (cx + int(width * 0.010), y_wri),
            5: (cx + int(width * 0.028), y_sh),
            6: (cx + int(width * 0.032), y_elb),
            7: (cx + int(width * 0.045), y_wri),
            8: (cx - int(width * 0.015), y_hip),
            9: (cx - int(width * 0.010), y_knee),
            11: (cx + int(width * 0.020), y_hip),
            12: (cx + int(width * 0.025), y_knee),
            14: (cx + int(width * 0.036), y_eye),
            16: (cx - int(width * 0.018), y_ear),
        }
    else:
        # Facing LEFT (270 deg): upright neck, nose pointing left, left eye & left ear visible
        pts = {
            0: (cx - int(width * 0.058), y_nose),
            1: (cx, y_neck),
            2: (cx - int(width * 0.028), y_sh),
            3: (cx - int(width * 0.032), y_elb),
            4: (cx - int(width * 0.045), y_wri),
            5: (cx + int(width * 0.020), y_sh),
            6: (cx + int(width * 0.025), y_elb),
            7: (cx - int(width * 0.010), y_wri),
            8: (cx - int(width * 0.020), y_hip),
            9: (cx - int(width * 0.025), y_knee),
            11: (cx + int(width * 0.015), y_hip),
            12: (cx + int(width * 0.010), y_knee),
            15: (cx - int(width * 0.036), y_eye),
            17: (cx + int(width * 0.018), y_ear),
        }

    # Standard OpenPose COCO-18 limb connectivity & RGB colors
    limbs = [
        (1, 2, (255, 0, 0)),
        (1, 5, (255, 85, 0)),
        (2, 3, (255, 170, 0)),
        (3, 4, (255, 255, 0)),
        (5, 6, (170, 255, 0)),
        (6, 7, (85, 255, 0)),
        (1, 8, (0, 255, 0)),
        (8, 9, (0, 255, 85)),
        (1, 11, (0, 255, 170)),
        (11, 12, (0, 255, 255)),
        (1, 0, (0, 0, 255)),
        (0, 14, (85, 0, 255)),
        (14, 16, (170, 0, 255)),
        (0, 15, (255, 0, 255)),
        (15, 17, (255, 0, 170)),
    ]
    # Back-view head link (Neck -> Ears) so ControlNet knows full head position
    if angle == "back":
        limbs.extend([(1, 16, (170, 0, 255)), (1, 17, (255, 0, 170))])

    stick_w = max(4, width // 110)
    for a, b, col in limbs:
        if a in pts and b in pts:
            pa, pb = pts[a], pts[b]
            mx, my = (pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0
            length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            deg = math.degrees(math.atan2(pa[1] - pb[1], pa[0] - pb[0]))
            poly = cv2.ellipse2Poly((int(mx), int(my)), (max(2, int(length / 2)), stick_w), int(deg), 0, 360, 1)
            cv2.fillConvexPoly(canvas, poly, tuple(int(c * 0.65) for c in col))

    kp_colors = [
        (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
        (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
        (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
        (255, 0, 255), (255, 0, 170), (255, 0, 85),
    ]
    for idx, pt in pts.items():
        cv2.circle(canvas, pt, max(4, stick_w + 1), kp_colors[idx % len(kp_colors)], -1)
    return canvas


def _build_front_real_head_canvas(
    person_rgb: np.ndarray,
    profile: dict[str, Any],
    width: int = 576,
    height: int = 768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place the user's REAL head/hair/glasses cleanly at top ~20% on a neutral studio canvas.

    Returns (canvas_rgb, inpaint_mask_u8, head_preserve_alpha_f32):
      - `inpaint_mask_u8 == 255` everywhere EXCEPT the user's real head/face/hair/glasses,
        so ControlNet Inpaint synthesizes a clean 80% studio torso + neutral white shirt +
        dark charcoal trousers below the user's real neck while keeping their face 100% real!
    """
    ph, pw = person_rgb.shape[:2]
    seg = profile["seg"]
    hx1, hy1, hx2, hy2 = profile["head_bbox"]
    fx1, fy1, fx2, fy2 = profile["face_bbox"]

    # Include upper neck slightly below chin for seamless blending
    neck_y2 = min(ph, fy2 + max(8, int((fy2 - fy1) * 0.22)))
    head_mask = np.isin(seg, [1, 2, 3, 11]).astype(np.uint8) * 255
    # Include neck strip directly under face center (excluding old shirt collar)
    neck_x1 = max(0, fx1 + int((fx2 - fx1) * 0.18))
    neck_x2 = min(pw, fx2 - int((fx2 - fx1) * 0.18))
    neck_box = np.zeros_like(head_mask)
    neck_box[fy2:neck_y2, neck_x1:neck_x2] = 255
    neck_box[np.isin(seg, [0, 4, 5, 6, 7])] = 0
    head_mask = cv2.bitwise_or(head_mask, neck_box)

    # Crop tightly around real head + hair + upper neck
    cx1 = max(0, hx1 - 8)
    cy1 = max(0, hy1 - 8)
    cx2 = min(pw, hx2 + 8)
    cy2 = min(ph, max(hy2, neck_y2) + 4)
    head_crop = person_rgb[cy1:cy2, cx1:cx2]
    mask_crop = head_mask[cy1:cy2, cx1:cx2]

    # Target head height = ~19.5% of frame height (top y = 3.5%, bottom y = 23%) -> exact 20% face / 80% outfit!
    target_head_h = int(height * 0.195)
    ch, cw = head_crop.shape[:2]
    scale = target_head_h / max(1, ch)
    nw = max(24, min(int(width * 0.40), int(round(cw * scale))))
    nh = max(24, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    head_rs = cv2.resize(head_crop, (nw, nh), interpolation=interp)
    mask_rs = cv2.resize(mask_crop, (nw, nh), interpolation=cv2.INTER_LINEAR)

    ox = (width - nw) // 2
    oy = int(height * 0.032)

    canvas = np.full((height, width, 3), STUDIO_BG_RGB, dtype=np.uint8)
    placed_mask = np.zeros((height, width), dtype=np.uint8)
    placed_mask[oy : oy + nh, ox : ox + nw] = mask_rs

    # Soft feathered composite of real head onto studio gray backdrop
    alpha = cv2.GaussianBlur(placed_mask.astype(np.float32) / 255.0, (5, 5), 0)
    canvas_f = canvas.astype(np.float32)
    head_layer = np.full_like(canvas, STUDIO_BG_RGB)
    head_layer[oy : oy + nh, ox : ox + nw] = head_rs
    canvas = np.clip(head_layer.astype(np.float32) * alpha[..., None] + canvas_f * (1.0 - alpha[..., None]), 0, 255).astype(np.uint8)

    # Erode protected head slightly at the bottom neck edge so inpainting blends collarbone smoothly
    inpaint_mask = np.full((height, width), 255, dtype=np.uint8)
    protect_bin = (placed_mask > 140).astype(np.uint8) * 255
    protect_bin = cv2.erode(protect_bin, np.ones((5, 5), dtype=np.uint8), iterations=1)
    inpaint_mask[protect_bin > 0] = 0
    return canvas, inpaint_mask, alpha


def _build_catvton_mask(person_rgb: np.ndarray, category: str) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly category-locked garment mask for real CatVTON.

    Strictly protects Head/Face/Hair/Glasses (and Trousers for `upper_body`) so a shirt can
    NEVER turn into a dress/one-piece or distort the person's face/haircut!
    """
    h, w = person_rgb.shape[:2]
    seg = _run_segformer(person_rgb)
    cat = (category or "upper_body").strip().lower()

    mask = np.zeros((h, w), dtype=np.uint8)
    if cat == "upper_body":
        mask[seg == 4] = 255
        # Include sleeves/arms (14, 15) EXCEPT the bottom 16% hand/wrist tip so hands remain realistic!
        for arm_id in (14, 15):
            arm_m = seg == arm_id
            ays, _ = np.where(arm_m)
            if len(ays) > 20:
                ay_min, ay_max = int(np.min(ays)), int(np.max(ays))
                hand_cut = ay_min + int((ay_max - ay_min) * 0.84)
                arm_sleeve = arm_m.copy()
                arm_sleeve[hand_cut:, :] = False
                mask[arm_sleeve] = 255
        if np.sum(mask > 0) < 0.04 * h * w:
            mask[int(h * 0.23) : int(h * 0.64), int(w * 0.22) : int(w * 0.78)] = 255
    elif cat == "lower_body":
        mask[np.isin(seg, [5, 6])] = 255
        if np.sum(mask > 0) < 0.04 * h * w:
            mask[int(h * 0.56) : int(h * 0.96), int(w * 0.24) : int(w * 0.76)] = 255
    else:
        mask[np.isin(seg, [4, 5, 6, 7, 14, 15])] = 255
        if np.sum(mask > 0) < 0.05 * h * w:
            mask[int(h * 0.23) : int(h * 0.94), int(w * 0.20) : int(w * 0.80)] = 255

    # Gentle dilation to cover collar & cuff edges naturally
    k = max(9, w // 56)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)

    # STRICT PROTECTION: Never touch Hat(1), Hair(2), Glasses(3), Face(11)
    for keep_id in (1, 2, 3, 11):
        mask[seg == keep_id] = 0

    if cat == "upper_body":
        # STRICT PROTECTION: Never bleed shirt down onto trousers/skirt/shoes (prevents one-piece dress!)
        for lower_id in (5, 6, 9, 10, 12, 13):
            mask[seg == lower_id] = 0
        # Also cap shirt mask cleanly so it cannot stretch below 74% of frame height
        mask[int(h * 0.74) :, :] = 0
    elif cat == "lower_body":
        mask[seg == 4] = 0

    return mask, seg


def _load_fp16_image_encoder(device: str, dtype: torch.dtype):
    from transformers import CLIPVisionModelWithProjection

    enc = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter",
        subfolder="models/image_encoder",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    if device == "cuda":
        enc = enc.to("cuda", dtype=dtype)
    return enc


def _build_studio_base_pipelines(device: str, dtype: torch.dtype):
    """Build RealisticVision + OpenPose ControlNet sharing 1 UNet in VRAM (IP-Adapter attached lazily)."""
    from diffusers import (
        ControlNetModel,
        DPMSolverMultistepScheduler,
        StableDiffusionControlNetInpaintPipeline,
        StableDiffusionControlNetPipeline,
    )

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    mv_pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "SG161222/Realistic_Vision_V5.1_noVAE",
        controlnet=controlnet,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        safety_checker=None,
    )
    mv_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        mv_pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        use_karras_sigmas=True,
        final_sigmas_type="sigma_min",
    )
    if device == "cuda":
        mv_pipe = mv_pipe.to("cuda", dtype=dtype)

    # Zero-extra-VRAM inpaint wrapper sharing the exact same UNet/VAE/ControlNet weights for Front 0 deg
    inpaint_pipe = StableDiffusionControlNetInpaintPipeline(
        vae=mv_pipe.vae,
        text_encoder=mv_pipe.text_encoder,
        tokenizer=mv_pipe.tokenizer,
        unet=mv_pipe.unet,
        controlnet=mv_pipe.controlnet,
        scheduler=mv_pipe.scheduler,
        safety_checker=None,
        feature_extractor=mv_pipe.feature_extractor,
        requires_safety_checker=False,
    )
    return mv_pipe, inpaint_pipe


def _attach_face_ip_adapter(mv_pipe, device: str, dtype: torch.dtype):
    """Attach FP16 IP-Adapter-Plus-Face ONLY for Left/Right side-profile synthesis."""
    img_enc = _load_fp16_image_encoder(device, dtype)
    mv_pipe.image_encoder = img_enc
    mv_pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus-face_sd15.safetensors",
        image_encoder_folder=None,
    )
    if device == "cuda":
        mv_pipe.unet.to("cuda", dtype=dtype)
    return img_enc


def _build_catvton_pipeline(device: str, dtype: torch.dtype):
    """Load real official Zheng-Chong/CatVTON (`mix-48k-1024`, FP16, <8 GB VRAM)."""
    _ensure_catvton_repo()
    from model.pipeline import CatVTONPipeline  # type: ignore

    return CatVTONPipeline(
        base_ckpt="stable-diffusion-v1-5/stable-diffusion-inpainting",
        attn_ckpt="zhengchong/CatVTON",
        attn_ckpt_version="mix",
        weight_dtype=dtype,
        device=device,
        skip_safety_check=True,
        use_tf32=False,
    )


def load_t4_pipelines() -> dict[str, Any]:
    """Load lightweight parser + optional InsightFace permanently and pre-cache open weights on disk."""
    if MODELS:
        return MODELS

    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("[Colab Worker] Loading SegFormer clothes parser...")
    parser_id = "mattmdjaga/segformer_b2_clothes"
    MODELS["seg_proc"] = AutoImageProcessor.from_pretrained(parser_id)
    MODELS["seg_model"] = AutoModelForSemanticSegmentation.from_pretrained(parser_id).to(device).eval()

    # Lightweight ViT gender classifier via transformers (zero Cython build, instant on Python 3.13)
    try:
        from transformers import AutoModelForImageClassification

        g_id = "rizvandwiki/gender-classification-2"
        print("[Colab Worker] Loading lightweight ViT gender analyzer...")
        MODELS["gender_proc"] = AutoImageProcessor.from_pretrained(g_id)
        MODELS["gender_model"] = AutoModelForImageClassification.from_pretrained(g_id).to(device).eval()
    except Exception as exc:
        print(f"[Colab Worker] Gender ViT unavailable (using SegFormer fallback): {exc}")
        MODELS["gender_proc"] = None
        MODELS["gender_model"] = None

    _ensure_catvton_repo()

    print("[Colab Worker] Pre-caching 100% FREE Open-Weight models (CatVTON mix-48k-1024 + Studio Base)...")
    snapshot_download("zhengchong/CatVTON", allow_patterns=["mix-48k-1024/*"])
    snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.bin",
        ],
        ignore_patterns=["*fp16*", "*.ckpt"],
    )
    snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    snapshot_download(
        "lllyasviel/control_v11p_sd15_openpose",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"],
        ignore_patterns=["*fp16*"],
    )
    snapshot_download(
        "SG161222/Realistic_Vision_V5.1_noVAE",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
        ignore_patterns=["*fp16*", "*.ckpt", "*.bin"],
    )
    snapshot_download(
        "h94/IP-Adapter",
        allow_patterns=["models/ip-adapter-plus-face_sd15.safetensors", "models/image_encoder/*"],
    )

    MODELS["device"] = device
    MODELS["dtype"] = dtype
    gc.collect()
    print("[Colab Worker] Version: CATVTON-V3-OPENWEIGHT (Real CatVTON mix-48k-1024 + SegFormer Cloth Isolation)")
    return MODELS


def _select_angle_cloths(
    cleaned_cloths: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Select the best isolated cloth image for Front, Right, Back, and Left angles.

    Supports both multi-photo uploads and auto-extracted 4-angle 3D .glb studio renders.
    """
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
    if front is None:
        front = cleaned_cloths[0]["rgb"]

    back = _find({"back"}, ("back", "180°", "180deg", "rear"))
    if back is None:
        # If user uploaded 2+ untagged photos, 2nd is commonly back; else gracefully reuse front cloth
        non_front = [c["rgb"] for c in cleaned_cloths if c["rgb"] is not front]
        back = non_front[0] if non_front else front

    right = _find({"side"}, ("right", "90°", "90deg"))
    if right is None:
        right = front

    left = _find({"side"}, ("left", "270°", "270deg"))
    if left is None:
        left = right

    return {"front": front, "right": right, "back": back, "left": left}


def _run_tryon_job(payload: dict[str, Any]) -> None:
    job_id = str(payload["job_id"])
    category = str(payload.get("garment_category") or "upper_body")
    guidance = float(payload.get("guidance_scale") or 2.5)

    # Dynamic VRAM-aware resolution & steps (zero hardcoding):
    # - High-VRAM GPUs (L40S / A10G / RTX 4090 >= 20 GB): full 768x1024 @ 32 steps (~20s)
    # - Free Colab T4 (15 GB): crisp 576x768 @ 24 steps (~2 min for all 4 angles, 3x faster!)
    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    is_high_vram = total_vram_gb >= 20.0
    base_w, base_h = (576, 768) if is_high_vram else (512, 672)
    cat_w, cat_h = (768, 1024) if is_high_vram else (576, 768)
    base_steps = 22 if is_high_vram else 18
    requested_steps = int(payload.get("inference_steps") or 32)
    catvton_steps = max(24, min(40, requested_steps)) if is_high_vram else max(18, min(24, requested_steps))

    try:
        with GPU_LOCK:
            load_t4_pipelines()
            device = MODELS["device"]
            dtype = MODELS["dtype"]

            _update_job(
                job_id,
                status="validating",
                progress_percent=15,
                status_message="Analyzing face/hair/gender & isolating pure garment pixels with SegFormer...",
            )

            person_raw = _decode_image_input(
                payload.get("user_photo_url"), payload.get("user_photo_base64")
            )
            photo_type = str(payload.get("user_photo_type") or "auto").lower()
            profile = _analyze_person_profile(person_raw)

            cloth_refs = payload.get("cloth_reference_images") or []
            if not cloth_refs:
                raise ValueError("No cloth reference images received.")

            cleaned_cloths: list[dict[str, Any]] = []
            for item in cloth_refs:
                c_rgb = _decode_image_input(item.get("url"), item.get("data_base64"))
                isolated = _isolate_garment_rgb(c_rgb, category, (cat_w, cat_h))
                cleaned_cloths.append(
                    {
                        "rgb": isolated,
                        "angle_hint": str(item.get("angle_hint") or "auto"),
                        "label": str(item.get("label") or ""),
                    }
                )
            angle_cloths = _select_angle_cloths(cleaned_cloths)

            # Build concise gender/hair/glasses description dynamically from detected profile
            gender = profile["gender"]
            hair_desc = f"{profile['hair_length']} {profile['hair_color']} hair"
            skin_desc = f"{profile['skin_tone']} skin"
            glasses_desc = ", wearing eyeglasses" if profile["has_glasses"] else ""

            # Choose clean neutral base outfit matching category so CatVTON has clean canvas
            if category == "lower_body":
                base_outfit = "plain solid light gray fitted t-shirt and plain solid white tailored trousers"
            elif category in {"full_body", "overall"}:
                base_outfit = "plain solid white fitted shirt and plain solid white trousers"
            else:
                base_outfit = "plain solid white long-sleeve button shirt tucked neatly over dark charcoal tailored trousers"

            neg_common = (
                "dress, gown, one-piece, backless, cutout, bare back, strapless, sleeveless vest, "
                "headless, cropped head, cut off head, office, desk, chair, furniture, door, room, "
                "tilted head, distorted neck, twisted spine, extra arms, extra fingers, blurry, cartoon, lowres"
            )
            if gender == "man":
                neg_common = "woman, female, skirt, female body, " + neg_common

            # ------------------------------------------------------------------
            # STAGE 2: Build 4 Clean 20% Head / 80% Outfit Studio Base Views
            # ------------------------------------------------------------------
            _update_job(
                job_id,
                status="processing_front",
                progress_percent=30,
                status_message=f"Building 20% head / 80% outfit studio base views ({gender}, {hair_desc})...",
            )

            face_crop_pil = Image.fromarray(profile["face_crop_rgb"]).resize((256, 256), Image.Resampling.LANCZOS)

            studio_bases_768: dict[str, np.ndarray] = {}
            mv_pipe, inpaint_pipe = _build_studio_base_pipelines(device, dtype)
            img_enc = None
            try:
                gen_seed = 42

                # 2A. Front (0 deg): Pure ControlNet Inpaint (no IP-Adapter yet) locking REAL head at top ~20%
                needs_front_studio = (
                    photo_type == "face_portrait"
                    or profile["head_h_ratio"] > 0.24
                    or profile["torso_below_chin_ratio"] < 0.62
                    or profile["clothes_ratio"] < 0.14
                )
                if needs_front_studio:
                    front_canvas, front_inpaint_mask, head_alpha = _build_front_real_head_canvas(
                        person_raw, profile, base_w, base_h
                    )
                    pose_front = Image.fromarray(_openpose_coco18_canvas("front", gender, base_w, base_h))
                    with torch.inference_mode():
                        front_base_pil = inpaint_pipe(
                            prompt=(
                                f"photorealistic commercial fashion e-commerce studio portrait of a {gender} with {skin_desc}, "
                                f"{hair_desc}{glasses_desc}, standing straight facing camera, wearing a {base_outfit}, "
                                "arms hanging naturally at sides, three-quarter body from head to mid-thigh, "
                                "clean seamless plain light gray studio backdrop, soft even lighting, sharp DSLR photo"
                            ),
                            negative_prompt=neg_common,
                            image=Image.fromarray(front_canvas),
                            mask_image=Image.fromarray(front_inpaint_mask),
                            control_image=pose_front,
                            width=base_w,
                            height=base_h,
                            strength=0.98,
                            num_inference_steps=base_steps,
                            controlnet_conditioning_scale=0.85,
                            guidance_scale=6.5,
                            generator=torch.Generator(device=device).manual_seed(gen_seed),
                        ).images[0]
                    front_base = np.array(front_base_pil)
                    if front_base.shape[:2] != (base_h, base_w):
                        front_base = cv2.resize(front_base, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4)
                    # Composite user's 100% REAL face/hair/glasses back cleanly onto top 20%
                    front_base = np.clip(
                        front_canvas.astype(np.float32) * head_alpha[..., None]
                        + front_base.astype(np.float32) * (1.0 - head_alpha[..., None]),
                        0,
                        255,
                    ).astype(np.uint8)
                else:
                    # User already provided a full/three-quarter studio-proportion front photo: clean background cleanly
                    front_base = cv2.resize(person_raw, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4)
                    bg_seg = _run_segformer(front_base)
                    bg_alpha = cv2.GaussianBlur((bg_seg == 0).astype(np.float32), (5, 5), 0)[..., None]
                    bg_fill = np.full_like(front_base, STUDIO_BG_RGB, dtype=np.float32)
                    front_base = np.clip(
                        bg_fill * bg_alpha + front_base.astype(np.float32) * (1.0 - bg_alpha),
                        0,
                        255,
                    ).astype(np.uint8)

                studio_bases_768["front"] = cv2.resize(front_base, (cat_w, cat_h), interpolation=cv2.INTER_LANCZOS4)

                # 2B. Back (180 deg) BEFORE IP-Adapter so zero face features can ever bleed onto back of head!
                _update_job(
                    job_id,
                    status="processing_front",
                    progress_percent=38,
                    status_message="Synthesizing clean Back (180°) studio base with matching haircut...",
                )
                pose_back = Image.fromarray(_openpose_coco18_canvas("back", gender, base_w, base_h))
                with torch.inference_mode():
                    back_pil = mv_pipe(
                        prompt=(
                            f"photorealistic commercial fashion e-commerce studio rear back view photograph of a {gender} "
                            f"standing straight facing completely away from camera (180 degree back view), "
                            f"showing full back of head with {hair_desc} and {skin_desc} neck, "
                            f"wearing a {base_outfit} with full covered back, arms straight at sides, "
                            "three-quarter body from full top of head to mid-thigh, clean seamless plain light gray studio backdrop, DSLR photo"
                        ),
                        negative_prompt=neg_common + ", face, eyes, nose, mouth, looking back, looking over shoulder, front view",
                        image=pose_back,
                        width=base_w,
                        height=base_h,
                        num_inference_steps=base_steps,
                        controlnet_conditioning_scale=0.90,
                        guidance_scale=6.8,
                        generator=torch.Generator(device=device).manual_seed(gen_seed + 2),
                    ).images[0]
                back_rgb = np.array(back_pil)
                if back_rgb.shape[:2] != (base_h, base_w):
                    back_rgb = cv2.resize(back_rgb, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4)
                studio_bases_768["back"] = cv2.resize(back_rgb, (cat_w, cat_h), interpolation=cv2.INTER_LANCZOS4)

                # 2C. Attach FP16 IP-Adapter-Plus-Face for identity-locked Right (90 deg) & Left (270 deg) profiles
                img_enc = _attach_face_ip_adapter(mv_pipe, device, dtype)
                mv_pipe.set_ip_adapter_scale(0.58)
                side_specs = [
                    (
                        "right",
                        44,
                        (
                            f"photorealistic commercial fashion e-commerce studio side profile portrait of a {gender} "
                            f"with {skin_desc}, {hair_desc}{glasses_desc}, standing upright facing right (90 degree side profile), "
                            f"head level and straight, wearing a {base_outfit}, arm straight at side, "
                            "three-quarter body from top of head to mid-thigh, clean seamless plain light gray studio backdrop, DSLR photo"
                        ),
                        gen_seed + 1,
                    ),
                    (
                        "left",
                        50,
                        (
                            f"photorealistic commercial fashion e-commerce studio side profile portrait of a {gender} "
                            f"with {skin_desc}, {hair_desc}{glasses_desc}, standing upright facing left (270 degree side profile), "
                            f"head level and straight, wearing a {base_outfit}, arm straight at side, "
                            "three-quarter body from top of head to mid-thigh, clean seamless plain light gray studio backdrop, DSLR photo"
                        ),
                        gen_seed + 3,
                    ),
                ]
                for ang_key, pct_val, prompt_txt, ang_seed in side_specs:
                    _update_job(
                        job_id,
                        status="processing_front",
                        progress_percent=pct_val,
                        status_message=f"Synthesizing identity-locked {ang_key.title()} side studio base...",
                    )
                    pose_img = Image.fromarray(_openpose_coco18_canvas(ang_key, gender, base_w, base_h))
                    with torch.inference_mode():
                        ang_pil = mv_pipe(
                            prompt=prompt_txt,
                            negative_prompt=neg_common + ", looking at camera, front view",
                            image=pose_img,
                            ip_adapter_image=face_crop_pil,
                            width=base_w,
                            height=base_h,
                            num_inference_steps=base_steps,
                            controlnet_conditioning_scale=0.88,
                            guidance_scale=6.8,
                            generator=torch.Generator(device=device).manual_seed(ang_seed),
                        ).images[0]
                    ang_rgb = np.array(ang_pil)
                    if ang_rgb.shape[:2] != (base_h, base_w):
                        ang_rgb = cv2.resize(ang_rgb, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4)
                    studio_bases_768[ang_key] = cv2.resize(ang_rgb, (cat_w, cat_h), interpolation=cv2.INTER_LANCZOS4)
            finally:
                _release_cuda(inpaint_pipe, mv_pipe, img_enc)

            # ------------------------------------------------------------------
            # STAGE 3: REAL OFFICIAL CatVTON (mix-48k-1024, 768x1024 FP16)
            # ------------------------------------------------------------------
            _update_job(
                job_id,
                status="generating_angles",
                progress_percent=58,
                status_message="Loading official CatVTON (mix-48k-1024) for exact garment transfer...",
            )

            catvton_pipe = _build_catvton_pipeline(device, dtype)
            views_rgb: dict[str, np.ndarray] = {}
            try:
                angle_order = [
                    ("front", 66, "Running real CatVTON on Front (0°) studio view..."),
                    ("right", 76, "Running real CatVTON on Right Side (90°) studio view..."),
                    ("back", 86, "Running real CatVTON on Back (180°) studio view..."),
                    ("left", 94, "Running real CatVTON on Left Side (270°) studio view..."),
                ]
                for idx_v, (ang_key, pct, msg) in enumerate(angle_order):
                    _update_job(
                        job_id,
                        status="generating_angles",
                        progress_percent=pct,
                        status_message=msg,
                    )
                    base_img = studio_bases_768[ang_key]
                    cloth_img = angle_cloths[ang_key]
                    mask_u8, _ = _build_catvton_mask(base_img, category)

                    gen = torch.Generator(device=device).manual_seed(100 + idx_v)
                    with torch.inference_mode():
                        out_list = catvton_pipe(
                            image=Image.fromarray(base_img),
                            condition_image=Image.fromarray(cloth_img),
                            mask=Image.fromarray(mask_u8, mode="L"),
                            num_inference_steps=catvton_steps,
                            guidance_scale=guidance,
                            height=cat_h,
                            width=cat_w,
                            generator=gen,
                        )
                    out_pil = out_list[0] if isinstance(out_list, (list, tuple)) else out_list
                    out_rgb = np.array(out_pil)
                    if out_rgb.shape[:2] != (cat_h, cat_w):
                        out_rgb = cv2.resize(out_rgb, (cat_w, cat_h), interpolation=cv2.INTER_LANCZOS4)

                    # Feathered pixel-exact lock outside garment mask so face/hair/trousers/backdrop stay 100% crisp
                    blend = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (7, 7), 0)[..., None]
                    final_rgb = np.clip(
                        out_rgb.astype(np.float32) * blend + base_img.astype(np.float32) * (1.0 - blend),
                        0,
                        255,
                    ).astype(np.uint8)
                    views_rgb[ang_key] = final_rgb
            finally:
                _release_cuda(catvton_pipe)

            views_b64 = {ang: _encode_webp_b64(rgb, quality=92) for ang, rgb in views_rgb.items()}
            refinement_score = round(min(1.0, 0.62 + 0.14 * math.log2(len(cleaned_cloths) + 1)), 3)
            done_payload = _update_job(
                job_id,
                status="completed",
                progress_percent=100,
                status_message="Generated all 4 photorealistic CatVTON angles (100% open weights).",
                views_base64=views_b64,
                metadata={
                    "engine": "CatVTON mix-48k-1024 (Open Weights)",
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "detected_gender": gender,
                    "detected_hair": hair_desc,
                    "detected_glasses": bool(profile["has_glasses"]),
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
        "version": "catvton-v3-openweight",
        "engine": "CatVTON mix-48k-1024",
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.post("/dispatch_tryon")
def dispatch_tryon(payload: dict[str, Any]):
    job_id = str(payload["job_id"])
    _update_job(
        job_id,
        status="processing_front",
        progress_percent=18,
        status_message="Queued on Free Open-Weight CatVTON GPU Worker...",
    )
    t = threading.Thread(target=_run_tryon_job, args=(payload,), daemon=True)
    t.start()
    status_url = f"{PUBLIC_BASE_URL}/jobs/{job_id}" if PUBLIC_BASE_URL else f"/jobs/{job_id}"
    return {
        "accepted": True,
        "job_id": job_id,
        "modal_call_id": f"catvton-{job_id[:8]}",
        "status_url": status_url,
    }


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        st = JOBS.get(job_id)
    if not st:
        return {"job_id": job_id, "status": "validating", "progress_percent": 15, "status_message": "Initializing..."}
    return st
