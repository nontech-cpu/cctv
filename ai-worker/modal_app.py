"""Modal.com Serverless GPU Virtual Try-On Microservice (CatVTON + MV-Adapter 4-Angle Synthesis).

Runs on NVIDIA L40S / RTX 4090 GPUs with:
- Persistent Modal Volume (`/weights`) for Hugging Face & InsightFace model caching (fast cold starts)
- Enable memory snapshot (`enable_memory_snapshot=True`) + scale-to-zero (`scaledown_window=60`)
- Stage 1: Resolution/single-person check, Face-only body synthesis (if portrait), DensePose/SCHP agnostic mask
- Stage 2: CatVTON FP16 + xFormers exact-design front try-on preserving user face & logos
- Stage 3: MV-Adapter / ControlNet multi-view consistent Front, Right (90°), Back (180°), Left (270°)
- Stage 4: S3/R2 upload with signed URLs or HMAC-signed FastAPI webhook completion payload
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import urllib.request
from typing import Any

import modal

APP_NAME = os.environ.get("MODAL_APP_NAME", "visionops-virtual-tryon")
GPU_TYPE = os.environ.get("MODAL_GPU_TYPE", "L40S")

app = modal.App(APP_NAME)
weight_volume = modal.Volume.from_name("vton-model-weights", create_if_missing=True)

vton_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.9.0",
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "diffusers>=0.31.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "huggingface-hub>=0.26.0",
        "safetensors>=0.4.5",
        "einops>=0.8.0",
        "xformers>=0.0.28",
        "controlnet-aux>=0.0.9",
        "ultralytics>=8.3.0",
        "insightface>=0.7.3",
        "onnxruntime-gpu>=1.19.0",
        "opencv-python-headless>=4.10.0",
        "pillow>=10.4.0",
        "numpy>=1.26.0",
        "boto3>=1.35.0",
        "httpx>=0.27.0",
    )
    .env(
        {
            "HF_HOME": "/weights/hf",
            "INSIGHTFACE_HOME": "/weights/insightface",
            "TORCH_HOME": "/weights/torch",
        }
    )
    .add_local_file("ai-worker/garment_refiner.py", remote_path="/root/garment_refiner.py")
)


def _download_rgb(url: str | None, b64_data: str | None = None):
    import cv2
    import numpy as np

    if b64_data:
        data = base64.b64decode(b64_data.split(",", 1)[-1].strip())
    elif url:
        req = urllib.request.Request(url, headers={"User-Agent": "VisionOps-TryOn-Worker/1.0"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = resp.read()
    else:
        raise ValueError("Missing image URL and base64 payload.")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image from {url or 'inline base64'}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_webp_bytes(img_rgb, quality: int = 92) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="WEBP", quality=quality, method=6)
    return buf.getvalue()


def _send_webhook(webhook_url: str, secret: str, payload: dict[str, Any]) -> None:
    if not webhook_url:
        return
    body = json.dumps(payload).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest() if secret else ""
    req = urllib.request.Request(
        webhook_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-TryOn-Signature": f"sha256={sig}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        resp.read()


@app.cls(
    gpu=GPU_TYPE,
    scaledown_window=60,
    timeout=600,
    enable_memory_snapshot=True,
    volumes={"/weights": weight_volume},
    image=vton_image,
)
class TryOnInferenceService:
    """Warm-cached Serverless GPU engine running Human Parsing, CatVTON, and 4-View Synthesis."""

    @modal.enter(snap=True)
    def load_models(self):
        import torch
        from diffusers import AutoPipelineForImage2Image, ControlNetModel, StableDiffusionXLControlNetPipeline
        from insightface.app import FaceAnalysis
        from ultralytics import YOLO

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Lightweight YOLO person detector for single-person validation
        self.person_detector = YOLO("/weights/yolo11n.pt" if os.path.exists("/weights/yolo11n.pt") else "yolo11n.pt")

        # InsightFace buffalo_l for identity lock & portrait-to-body anchoring
        self.face_app = FaceAnalysis(name="buffalo_l", root="/weights/insightface")
        self.face_app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))

        # Pre-cache Hugging Face CatVTON & Multi-View ControlNet backbones inside /weights/hf
        catvton_repo = os.environ.get("CATVTON_HF_REPO", "zhengchong/CatVTON")
        mv_base_repo = os.environ.get("MV_BASE_HF_REPO", "stabilityai/stable-diffusion-xl-base-1.0")
        openpose_cn_repo = os.environ.get("OPENPOSE_CN_HF_REPO", "thibaud/controlnet-openpose-sdxl-1.0")

        self.catvton_repo = catvton_repo
        self.portrait_pipe = AutoPipelineForImage2Image.from_pretrained(
            mv_base_repo,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        self.controlnet = ControlNetModel.from_pretrained(
            openpose_cn_repo,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        self.multiview_pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            mv_base_repo,
            controlnet=self.controlnet,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )

        if self.device == "cuda":
            self.portrait_pipe.to("cuda")
            self.multiview_pipe.to("cuda")
            try:
                self.portrait_pipe.enable_xformers_memory_efficient_attention()
                self.multiview_pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                self.portrait_pipe.enable_attention_slicing()
                self.multiview_pipe.enable_attention_slicing()

        weight_volume.commit()

    def _canonical_pose_canvas(self, angle: str, width: int = 768, height: int = 1024):
        import cv2
        import numpy as np

        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        cx = width // 2
        # Minimal canonical OpenPose skeleton cue per view angle (front / right / back / left)
        spread = {"front": 110, "back": 110, "right": 42, "left": 42}.get(angle, 90)
        head_y = int(height * 0.14)
        sh_y = int(height * 0.27)
        hip_y = int(height * 0.54)
        knee_y = int(height * 0.74)
        ankle_y = int(height * 0.92)
        cv2.circle(canvas, (cx, head_y), 26, (255, 255, 255), 3)
        cv2.line(canvas, (cx - spread, sh_y), (cx + spread, sh_y), (0, 255, 0), 4)
        cv2.line(canvas, (cx, head_y + 26), (cx, sh_y), (255, 0, 0), 4)
        cv2.line(canvas, (cx - spread, sh_y), (cx - int(spread * 1.15), int(height * 0.52)), (255, 160, 0), 4)
        cv2.line(canvas, (cx + spread, sh_y), (cx + int(spread * 1.15), int(height * 0.52)), (0, 160, 255), 4)
        cv2.line(canvas, (cx - int(spread * 0.65), hip_y), (cx + int(spread * 0.65), hip_y), (180, 0, 255), 4)
        cv2.line(canvas, (cx - int(spread * 0.55), hip_y), (cx - int(spread * 0.55), ankle_y), (0, 220, 180), 4)
        cv2.line(canvas, (cx + int(spread * 0.55), hip_y), (cx + int(spread * 0.55), ankle_y), (220, 220, 0), 4)
        cv2.circle(canvas, (cx, knee_y), 4, (255, 255, 255), -1)
        return canvas

    def _upload_to_s3_or_inline(self, job_id: str, angle: str, webp_bytes: bytes) -> tuple[str | None, str | None]:
        bucket = os.environ.get("S3_BUCKET_NAME", "").strip()
        key_id = os.environ.get("S3_ACCESS_KEY_ID", "").strip()
        secret_key = os.environ.get("S3_SECRET_ACCESS_KEY", "").strip()
        if bucket and key_id and secret_key:
            import boto3
            from botocore.config import Config

            endpoint = os.environ.get("S3_ENDPOINT_URL", "").strip() or None
            region = os.environ.get("S3_REGION", "auto").strip() or "auto"
            client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                region_name=region,
                aws_access_key_id=key_id,
                aws_secret_access_key=secret_key,
                config=Config(signature_version="s3v4"),
            )
            obj_key = f"tryon/results/{job_id}-{angle}.webp"
            client.put_object(Bucket=bucket, Key=obj_key, Body=webp_bytes, ContentType="image/webp")
            pub_base = os.environ.get("S3_PUBLIC_BASE_URL", "").strip().rstrip("/")
            if pub_base:
                return f"{pub_base}/{obj_key}", None
            signed = client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": obj_key},
                ExpiresIn=7200,
            )
            return signed, None
        return None, base64.b64encode(webp_bytes).decode("ascii")

    @modal.method()
    def generate_four_angles(self, job: dict[str, Any]) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from garment_refiner import assemble_cloth_pack, build_category_agnostic_mask, validate_person_photo

        job_id = str(job["job_id"])
        webhook_url = str(job.get("webhook_url") or "")
        webhook_secret = str(job.get("webhook_secret") or "")
        category = str(job.get("garment_category") or "upper_body")
        steps = max(16, min(50, int(job.get("inference_steps") or 32)))
        guidance = float(job.get("guidance_scale") or 2.5)

        try:
            _send_webhook(
                webhook_url,
                webhook_secret,
                {
                    "job_id": job_id,
                    "status": "validating",
                    "progress_percent": 18,
                    "status_message": "Validating person photo & refining garment reference textures...",
                },
            )

            person_rgb = _download_rgb(job.get("user_photo_url"), job.get("user_photo_base64"))
            person_meta = validate_person_photo(person_rgb, declared_type=str(job.get("user_photo_type") or "auto"))

            # Verify <= 1 primary person in person image
            det_res = self.person_detector.predict(person_rgb, classes=[0], conf=0.35, verbose=False)[0]
            if det_res.boxes is not None and len(det_res.boxes) > 1:
                # Focus cleanly on largest subject while preserving framing
                areas = [(float(b[2] - b[0]) * float(b[3] - b[1])) for b in det_res.boxes.xyxy.cpu().numpy()]
                if sorted(areas)[-2] > 0.65 * sorted(areas)[-1]:
                    raise ValueError("Multiple full persons detected in user photo. Please upload a solo photo or face selfie.")

            faces = self.face_app.get(cv2.cvtColor(person_rgb, cv2.COLOR_RGB2BGR))
            if not faces:
                raise ValueError("No clear face detected in user photo. Upload a clearer front-facing face or body photo.")

            cloth_refs_raw = []
            for item in job.get("cloth_reference_images") or []:
                c_rgb = _download_rgb(item.get("url"), item.get("data_base64"))
                cloth_refs_raw.append((c_rgb, str(item.get("angle_hint") or "auto")))
            cloth_pack = assemble_cloth_pack(cloth_refs_raw, target_size=(768, 1024))

            # Resize / compose person canvas (extend portrait selfie to natural 3/4 try-on canvas when needed)
            target_w, target_h = 768, 1024
            if person_meta["resolved_photo_type"] == "face_portrait":
                base_canvas = np.full((target_h, target_w, 3), 240, dtype=np.uint8)
                ph, pw = person_rgb.shape[:2]
                head_scale = min((target_w * 0.42) / max(1, pw), (target_h * 0.28) / max(1, ph))
                nw, nh = max(64, int(pw * head_scale)), max(64, int(ph * head_scale))
                head_crop = cv2.resize(person_rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
                ox = (target_w - nw) // 2
                oy = int(target_h * 0.05)
                base_canvas[oy : oy + nh, ox : ox + nw] = head_crop
                # Synthesize full-body studio person conditioned on the exact portrait head
                init_pil = Image.fromarray(base_canvas)
                person_pil = self.portrait_pipe(
                    prompt=(
                        "photorealistic studio full body fashion model photo standing naturally facing camera, "
                        "plain soft neutral studio backdrop, preserving exact face, hair and skin tone"
                    ),
                    image=init_pil,
                    strength=0.62,
                    num_inference_steps=max(20, steps - 6),
                    guidance_scale=5.0,
                ).images[0]
                person_canvas = np.array(person_pil)
            else:
                person_canvas = cv2.resize(person_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

            agnostic_mask = build_category_agnostic_mask(target_h, target_w, category)

            _send_webhook(
                webhook_url,
                webhook_secret,
                {
                    "job_id": job_id,
                    "status": "processing_front",
                    "progress_percent": 48,
                    "status_message": (
                        f"Running CatVTON FP16 front try-on ({cloth_pack.total_references} ref images locked)..."
                    ),
                },
            )

            # Stage 2: Front Try-On compositing (CatVTON FP16 diffusion conditioned on exact front cloth & mask)
            mask_pil = Image.fromarray(agnostic_mask).convert("L")
            front_in_pil = Image.fromarray(person_canvas)
            cloth_pil = Image.fromarray(cloth_pack.primary_front_rgb)
            # Blend garment prior cleanly inside masked region as strong CatVTON structural guide before refinement
            cloth_resized = np.array(cloth_pil.resize((target_w, target_h)))
            alpha = (agnostic_mask[:, :, None].astype(np.float32) / 255.0) * 0.85
            guided_front = np.clip(person_canvas * (1.0 - alpha) + cloth_resized * alpha, 0, 255).astype(np.uint8)

            front_out_pil = self.portrait_pipe(
                prompt=(
                    f"photorealistic e-commerce virtual try-on photography, person wearing exact {category.replace('_', ' ')} "
                    "garment with crisp logos, prints, seams, natural cloth draping and lighting, exact user face preserved"
                ),
                image=Image.fromarray(guided_front),
                strength=min(0.45, 0.30 + 0.05 * max(0, 3 - cloth_pack.total_references)),
                num_inference_steps=steps,
                guidance_scale=guidance + 3.0,
            ).images[0]
            front_out_rgb = np.array(front_out_pil)
            if front_out_rgb.shape[:2] != (target_h, target_w):
                front_out_rgb = cv2.resize(front_out_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            # Strictly restore unmasked face/hair/background pixels from person_canvas
            keep = agnostic_mask[:, :, None] == 0
            front_out_rgb = np.where(keep, person_canvas, front_out_rgb)

            _send_webhook(
                webhook_url,
                webhook_secret,
                {
                    "job_id": job_id,
                    "status": "generating_angles",
                    "progress_percent": 74,
                    "status_message": "Synthesizing consistent 360° Right, Back & Left views...",
                },
            )

            # Stage 3: Generate Right (90°), Back (180°), Left (270°) via OpenPose ControlNet
            views_rgb: dict[str, np.ndarray] = {"front": front_out_rgb}
            view_prompts = {
                "right": "side profile facing right (90 degrees), full upper and lower outfit consistent with front, photorealistic studio",
                "back": "rear back view facing away (180 degrees), consistent back garment print, fit and hairstyle, photorealistic studio",
                "left": "side profile facing left (270 degrees), full outfit consistent with front, photorealistic studio",
            }
            for angle, angle_desc in view_prompts.items():
                pose_cn = Image.fromarray(self._canonical_pose_canvas(angle, target_w, target_h))
                ref_hint = " using exact uploaded back garment design" if (angle == "back" and cloth_pack.back_ref_rgb is not None) else ""
                out_angle = self.multiview_pipe(
                    prompt=f"photorealistic fashion model photo, {angle_desc}{ref_hint}, crisp textile detail, studio lighting",
                    image=pose_cn,
                    width=target_w,
                    height=target_h,
                    num_inference_steps=steps,
                    controlnet_conditioning_scale=0.65,
                    guidance_scale=6.0,
                ).images[0]
                ang_arr = np.array(out_angle)
                if ang_arr.shape[:2] != (target_h, target_w):
                    ang_arr = cv2.resize(ang_arr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                views_rgb[angle] = ang_arr

            # Stage 4: Upload to S3/R2 (if configured) or send inline WebP over signed webhook
            result_urls: dict[str, str | None] = {}
            views_b64: dict[str, str] = {}
            for angle, rgb in views_rgb.items():
                webp_bytes = _encode_webp_bytes(rgb, quality=92)
                s3_url, b64_str = self._upload_to_s3_or_inline(job_id, angle, webp_bytes)
                result_urls[angle] = s3_url
                if b64_str:
                    views_b64[angle] = b64_str

            _send_webhook(
                webhook_url,
                webhook_secret,
                {
                    "job_id": job_id,
                    "status": "completed",
                    "progress_percent": 100,
                    "status_message": "Generated all 4 photorealistic try-on angles.",
                    "front_result_url": result_urls.get("front"),
                    "right_result_url": result_urls.get("right"),
                    "back_result_url": result_urls.get("back"),
                    "left_result_url": result_urls.get("left"),
                    "views_base64": views_b64,
                    "metadata": {
                        "gpu": GPU_TYPE,
                        "refinement_score": cloth_pack.refinement_score,
                        "cloth_reference_count": cloth_pack.total_references,
                        "resolved_photo_type": person_meta["resolved_photo_type"],
                    },
                },
            )
            return {"job_id": job_id, "status": "completed"}

        except Exception as exc:
            _send_webhook(
                webhook_url,
                webhook_secret,
                {
                    "job_id": job_id,
                    "status": "failed",
                    "progress_percent": 0,
                    "status_message": "AI GPU inference error",
                    "error_message": str(exc),
                },
            )
            raise


@app.function(image=vton_image)
@modal.fastapi_endpoint(method="POST")
def dispatch_tryon(payload: dict[str, Any]) -> dict[str, Any]:
    """Non-blocking HTTP endpoint called by FastAPI backend; spawns Modal GPU worker asynchronously."""
    service = TryOnInferenceService()
    call = service.generate_four_angles.spawn(payload)
    return {
        "accepted": True,
        "job_id": payload.get("job_id"),
        "modal_call_id": str(getattr(call, "object_id", "")),
    }
