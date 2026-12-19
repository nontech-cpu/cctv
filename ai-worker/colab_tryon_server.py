"""Google Colab Free T4 GPU (15-16 GB VRAM) Server for 360 Virtual Try-On.

Runs SegFormer Clothes Parsing + SD1.5 Inpainting/IP-Adapter Front Try-On + OpenPose
ControlNet Multi-View (Front, Right 90, Back 180, Left 270), exposed via Cloudflared quick tunnel.
Supports inline base64 images & polling (`/jobs/{job_id}`) so zero tunnel is needed on localhost.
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

app = FastAPI(title="VisionOps Colab T4 Try-On Worker")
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


def _update_job(job_id: str, **fields: Any) -> dict[str, Any]:
    with JOBS_LOCK:
        st = JOBS.setdefault(job_id, {"job_id": job_id, "status": "validating", "progress_percent": 10})
        st.update(fields)
        return dict(st)


def _decode_image_input(url: str | None, b64_data: str | None) -> np.ndarray:
    if b64_data:
        raw = base64.b64decode(b64_data.split(",", 1)[-1].strip())
    elif url:
        req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-Colab-Worker/1.0"})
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


def _extract_clean_garment_rgb(
    img_rgb: np.ndarray, target_size: tuple[int, int] = (512, 680)
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    border_px = np.concatenate(
        [gray[:6, :].ravel(), gray[-6:, :].ravel(), gray[:, :6].ravel(), gray[:, -6:].ravel()]
    )
    bg_luma = float(np.median(border_px))
    fg_mask = np.abs(gray.astype(np.float32) - bg_luma) > 14.0
    top_trim = int(h * 0.06) if (h / max(1, w)) > 1.65 else 0
    bot_trim = int(h * 0.94) if (h / max(1, w)) > 1.65 else h
    ys, xs = np.where(fg_mask[top_trim:bot_trim, :])
    if len(xs) > 0 and len(ys) > 0:
        x1 = max(0, int(np.min(xs)) - int(w * 0.03))
        x2 = min(w, int(np.max(xs)) + int(w * 0.03))
        y1 = max(top_trim, top_trim + int(np.min(ys)) - int(h * 0.03))
        y2 = min(bot_trim, top_trim + int(np.max(ys)) + int(h * 0.03))
        cropped = (
            img_rgb[y1:y2, x1:x2]
            if (x2 - x1) >= max(48, int(w * 0.22)) and (y2 - y1) >= max(48, int(h * 0.22))
            else img_rgb
        )
    else:
        cropped = img_rgb

    tw, th = target_size
    ch, cw = cropped.shape[:2]
    scale = min(tw / max(1, cw), th / max(1, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)
    canvas = np.full((th, tw, 3), 246, dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _canonical_pose_canvas(angle: str, width: int = 512, height: int = 680) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cx = width // 2
    spread = {"front": 76, "back": 76, "right": 28, "left": 28}.get(angle, 64)
    head_y = int(height * 0.14)
    sh_y = int(height * 0.27)
    hip_y = int(height * 0.54)
    ankle_y = int(height * 0.92)
    cv2.circle(canvas, (cx, head_y), 18, (255, 255, 255), 3)
    cv2.line(canvas, (cx - spread, sh_y), (cx + spread, sh_y), (0, 255, 0), 3)
    cv2.line(canvas, (cx, head_y + 18), (cx, sh_y), (255, 0, 0), 3)
    cv2.line(canvas, (cx - spread, sh_y), (cx - int(spread * 1.15), int(height * 0.52)), (255, 160, 0), 3)
    cv2.line(canvas, (cx + spread, sh_y), (cx + int(spread * 1.15), int(height * 0.52)), (0, 160, 255), 3)
    cv2.line(canvas, (cx - int(spread * 0.65), hip_y), (cx + int(spread * 0.65), hip_y), (180, 0, 255), 3)
    cv2.line(canvas, (cx - int(spread * 0.55), hip_y), (cx - int(spread * 0.55), ankle_y), (0, 220, 180), 3)
    cv2.line(canvas, (cx + int(spread * 0.55), hip_y), (cx + int(spread * 0.55), ankle_y), (220, 220, 0), 3)
    return canvas


def _release_cuda(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def _build_inpaint_pipe(device: str, dtype: torch.dtype):
    from diffusers import StableDiffusionInpaintPipeline

    img_enc = _load_fp16_image_encoder(device, dtype)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        image_encoder=img_enc,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        safety_checker=None,
    )
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus_sd15.safetensors",
        image_encoder_folder=None,
    )
    if device == "cuda":
        pipe = pipe.to("cuda", dtype=dtype)
    return pipe


def _build_mv_pipe(device: str, dtype: torch.dtype):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    img_enc = _load_fp16_image_encoder(device, dtype)
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose",
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "SG161222/Realistic_Vision_V5.1_noVAE",
        controlnet=controlnet,
        image_encoder=img_enc,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        safety_checker=None,
    )
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus_sd15.safetensors",
        image_encoder_folder=None,
    )
    if device == "cuda":
        pipe = pipe.to("cuda", dtype=dtype)
    return pipe


def load_t4_pipelines() -> dict[str, Any]:
    """Load lightweight parser permanently and pre-cache diffusion weights on disk (prevents 12.7 GB CPU RAM OOM)."""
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

    print("[Colab Worker] Pre-caching Try-On diffusion weights cleanly to disk...")
    snapshot_download("stable-diffusion-v1-5/stable-diffusion-inpainting", ignore_patterns=["*.ckpt"])
    snapshot_download("lllyasviel/control_v11p_sd15_openpose", ignore_patterns=["*.ckpt"])
    snapshot_download("SG161222/Realistic_Vision_V5.1_noVAE", ignore_patterns=["*.ckpt", "*vae*"])
    snapshot_download(
        "h94/IP-Adapter",
        allow_patterns=["models/ip-adapter-plus_sd15.safetensors", "models/image_encoder/*"],
    )

    MODELS["device"] = device
    MODELS["dtype"] = dtype
    gc.collect()
    print("[Colab Worker] Version: OOM-SAFE-V2 (FP16 single-stage CUDA loader)")
    print("[Colab Worker] SegFormer loaded & diffusion weights cached (OOM-safe mode ready).")
    return MODELS


def _parse_clothes_mask(person_rgb: np.ndarray, category: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (binary uint8 garment_mask, parsed_label_map) using SegFormer b2 clothes."""
    h, w = person_rgb.shape[:2]
    proc = MODELS["seg_proc"]
    model = MODELS["seg_model"]
    device = MODELS["device"]

    inputs = proc(images=Image.fromarray(person_rgb), return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = torch.nn.functional.interpolate(
        logits, size=(h, w), mode="bilinear", align_corners=False
    )
    seg = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    cat = (category or "upper_body").strip().lower()
    if cat == "upper_body":
        targets = {4, 7, 14, 15}
    elif cat == "lower_body":
        targets = {5, 6}
    else:
        targets = {4, 5, 6, 7, 14, 15}

    mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in targets:
        mask[seg == lbl] = 255
    # Strictly protect Face (11), Hair (2), Sunglasses (3), Hat (1)
    for keep in (1, 2, 3, 11):
        mask[seg == keep] = 0

    if not np.any(mask > 0):
        if cat == "upper_body":
            mask[int(h * 0.24) : int(h * 0.68), int(w * 0.18) : int(w * 0.82)] = 255
        elif cat == "lower_body":
            mask[int(h * 0.50) : int(h * 0.94), int(w * 0.20) : int(w * 0.80)] = 255
        else:
            mask[int(h * 0.24) : int(h * 0.92), int(w * 0.18) : int(w * 0.82)] = 255

    kernel = np.ones((max(9, w // 48), max(9, w // 48)), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    for keep in (1, 2, 3, 11):
        mask[seg == keep] = 0
    return mask, seg


def _run_tryon_job(payload: dict[str, Any]) -> None:
    job_id = str(payload["job_id"])
    category = str(payload.get("garment_category") or "upper_body")
    steps = max(16, min(22, int(payload.get("inference_steps") or 20)))
    # Multiples of 32 for clean SD1.5 / ControlNet UNet feature alignment
    target_w, target_h = 512, 672

    try:
        with GPU_LOCK:
            load_t4_pipelines()
            device = MODELS["device"]
            dtype = MODELS["dtype"]
            _update_job(
                job_id,
                status="validating",
                progress_percent=20,
                status_message="Parsing human silhouette & cleaning uploaded cloth photos...",
            )

            person_raw = _decode_image_input(
                payload.get("user_photo_url"), payload.get("user_photo_base64")
            )
            ph, pw = person_raw.shape[:2]
            photo_type = str(payload.get("user_photo_type") or "auto").lower()

            cloth_refs = payload.get("cloth_reference_images") or []
            cleaned_cloths: list[tuple[np.ndarray, str]] = []
            for item in cloth_refs:
                c_rgb = _decode_image_input(item.get("url"), item.get("data_base64"))
                cleaned_cloths.append(
                    (_extract_clean_garment_rgb(c_rgb, (target_w, target_h)), str(item.get("angle_hint") or "auto"))
                )
            if not cleaned_cloths:
                raise ValueError("No cloth reference images received.")

            primary_front = next(
                (c for c, h_tag in cleaned_cloths if h_tag == "front"),
                cleaned_cloths[0][0],
            )
            back_fallback = cleaned_cloths[1][0] if len(cleaned_cloths) >= 2 else primary_front
            back_cloth = next((c for c, h_tag in cleaned_cloths if h_tag == "back"), back_fallback)
            side_cloth = next((c for c, h_tag in cleaned_cloths if h_tag == "side"), primary_front)

            # Auto-detect close-up face/headshot vs full/half body via SegFormer body coverage
            if photo_type == "auto":
                _, raw_seg = _parse_clothes_mask(cv2.resize(person_raw, (target_w, target_h)), category)
                face_px = int(np.sum(raw_seg == 11))
                clothes_px = int(np.sum(np.isin(raw_seg, [4, 5, 6, 7])))
                total_px = max(1, raw_seg.size)
                is_closeup = (clothes_px / total_px) < 0.08 or (face_px / total_px) > 0.14
                photo_type = "face_portrait" if is_closeup else "full_or_half_body"

            # Build person studio canvas (extend close-up portrait face into 3/4 body when needed)
            if photo_type == "face_portrait":
                sc = min((target_w * 0.40) / max(1, pw), (target_h * 0.28) / max(1, ph))
                nw, nh = max(64, int(pw * sc)), max(64, int(ph * sc))
                face_crop = cv2.resize(person_raw, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
                mv_pipe = _build_mv_pipe(device, dtype)
                try:
                    mv_pipe.set_ip_adapter_scale(0.65)
                    pose_front = Image.fromarray(_canonical_pose_canvas("front", target_w, target_h))
                    with torch.inference_mode():
                        person_canvas = np.array(
                            mv_pipe(
                                prompt="studio full upper body portrait of person standing facing camera, plain neutral gray background, neutral t-shirt and jeans, photorealistic",
                                negative_prompt="blurry, distorted face, extra limbs, low quality",
                                image=pose_front,
                                ip_adapter_image=Image.fromarray(face_crop),
                                width=target_w,
                                height=target_h,
                                num_inference_steps=steps,
                                controlnet_conditioning_scale=0.65,
                            ).images[0]
                        )
                finally:
                    _release_cuda(mv_pipe)
                if person_canvas.shape[:2] != (target_h, target_w):
                    person_canvas = cv2.resize(person_canvas, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                person_canvas = cv2.resize(person_raw, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

            _update_job(
                job_id,
                status="processing_front",
                progress_percent=50,
                status_message=f"Generating Front try-on with {len(cleaned_cloths)} cloth ref(s) on T4 GPU...",
            )

            garment_mask, seg_map = _parse_clothes_mask(person_canvas, category)

            # Structural garment prior blend inside mask + IP-Adapter exact print/color preservation
            ys_m, xs_m = np.where(garment_mask > 0)
            guided = person_canvas.copy()
            if len(xs_m) > 0 and len(ys_m) > 0:
                mx1, mx2 = int(np.min(xs_m)), int(np.max(xs_m))
                my1, my2 = int(np.min(ys_m)), int(np.max(ys_m))
                fit_cloth = cv2.resize(
                    primary_front, (max(16, mx2 - mx1 + 1), max(16, my2 - my1 + 1)), interpolation=cv2.INTER_LANCZOS4
                )
                sub_alpha = (garment_mask[my1 : my2 + 1, mx1 : mx2 + 1, None].astype(np.float32) / 255.0) * 0.72
                guided[my1 : my2 + 1, mx1 : mx2 + 1] = np.clip(
                    guided[my1 : my2 + 1, mx1 : mx2 + 1] * (1.0 - sub_alpha) + fit_cloth * sub_alpha,
                    0,
                    255,
                ).astype(np.uint8)

            inpaint_pipe = _build_inpaint_pipe(device, dtype)
            try:
                inpaint_pipe.set_ip_adapter_scale(min(0.92, 0.72 + 0.05 * len(cleaned_cloths)))
                denoise_strength = max(0.38, 0.58 - 0.04 * min(4, len(cleaned_cloths)))
                with torch.inference_mode():
                    front_pil = inpaint_pipe(
                        prompt=(
                            f"photorealistic studio e-commerce virtual try-on, person wearing exact {category.replace('_', ' ')}, "
                            "sharp garment logo, exact pattern and fabric folds, natural shadows"
                        ),
                        negative_prompt="deformed face, altered design, blurry logo, extra fingers, lowres",
                        image=Image.fromarray(guided),
                        mask_image=Image.fromarray(garment_mask),
                        ip_adapter_image=Image.fromarray(primary_front),
                        width=target_w,
                        height=target_h,
                        num_inference_steps=steps,
                        strength=denoise_strength,
                        guidance_scale=7.0,
                    ).images[0]
            finally:
                _release_cuda(inpaint_pipe)

            front_rgb = np.array(front_pil)
            if front_rgb.shape[:2] != (target_h, target_w):
                front_rgb = cv2.resize(front_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            # Pixel-exact identity & background lock outside garment mask
            front_rgb = np.where(garment_mask[:, :, None] == 0, person_canvas, front_rgb)
            # Force-restore Face(11), Hair(2), Background(0) if front photo was body shot
            if photo_type != "face_portrait":
                strict_keep = np.isin(seg_map, [0, 1, 2, 3, 11])[:, :, None]
                front_rgb = np.where(strict_keep, person_canvas, front_rgb)

            _update_job(
                job_id,
                status="generating_angles",
                progress_percent=75,
                status_message="Synthesizing consistent 360 Right, Back & Left views...",
            )

            mv_pipe = _build_mv_pipe(device, dtype)
            views_rgb: dict[str, np.ndarray] = {"front": front_rgb}
            try:
                mv_pipe.set_ip_adapter_scale(0.76)
                angle_specs = {
                    "right": ("side profile facing right (90 degrees), full outfit consistent with front", front_rgb if side_cloth is primary_front else side_cloth),
                    "back": ("rear back view facing away from camera (180 degrees), exact matching back outfit design", back_cloth),
                    "left": ("side profile facing left (270 degrees), full outfit consistent with front", front_rgb if side_cloth is primary_front else side_cloth),
                }
                for angle, (desc, ip_ref) in angle_specs.items():
                    pose_cn = Image.fromarray(_canonical_pose_canvas(angle, target_w, target_h))
                    with torch.inference_mode():
                        out_pil = mv_pipe(
                            prompt=f"photorealistic studio fashion model photo, {desc}, natural posture, crisp textile",
                            negative_prompt="blurry, distorted limbs, extra arms, low quality",
                            image=pose_cn,
                            ip_adapter_image=Image.fromarray(ip_ref),
                            width=target_w,
                            height=target_h,
                            num_inference_steps=steps,
                            controlnet_conditioning_scale=0.68,
                            guidance_scale=7.0,
                        ).images[0]
                    ang_rgb = np.array(out_pil)
                    if ang_rgb.shape[:2] != (target_h, target_w):
                        ang_rgb = cv2.resize(ang_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    views_rgb[angle] = ang_rgb
            finally:
                _release_cuda(mv_pipe)

            views_b64 = {ang: _encode_webp_b64(rgb, quality=92) for ang, rgb in views_rgb.items()}
            refinement_score = round(min(1.0, 0.55 + 0.15 * math.log2(len(cleaned_cloths) + 1)), 3)
            done_payload = _update_job(
                job_id,
                status="completed",
                progress_percent=100,
                status_message="Generated all 4 photorealistic try-on angles on Colab T4 GPU.",
                views_base64=views_b64,
                metadata={
                    "gpu": "Google Colab T4",
                    "refinement_score": refinement_score,
                    "cloth_reference_count": len(cleaned_cloths),
                    "resolved_photo_type": photo_type,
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
        "version": "oom-safe-v2",
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.post("/dispatch_tryon")
def dispatch_tryon(payload: dict[str, Any]):
    job_id = str(payload["job_id"])
    _update_job(
        job_id,
        status="processing_front",
        progress_percent=22,
        status_message="Queued on Google Colab T4 GPU...",
    )
    t = threading.Thread(target=_run_tryon_job, args=(payload,), daemon=True)
    t.start()
    status_url = f"{PUBLIC_BASE_URL}/jobs/{job_id}" if PUBLIC_BASE_URL else f"/jobs/{job_id}"
    return {
        "accepted": True,
        "job_id": job_id,
        "modal_call_id": f"colab-{job_id[:8]}",
        "status_url": status_url,
    }


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        st = JOBS.get(job_id)
    if not st:
        return {"job_id": job_id, "status": "validating", "progress_percent": 15, "status_message": "Initializing..."}
    return st
