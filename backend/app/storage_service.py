"""Object storage abstraction for Virtual Try-On (Cloudflare R2 / AWS S3 + Local Disk Vault)."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.config import get_settings

ALLOWED_FOLDERS: frozenset[str] = frozenset({"cloth", "person", "results", "catalog", "models"})
MIME_EXT_MAP: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "model/gltf-binary": ".glb",
    "model/gltf+json": ".gltf",
    "application/octet-stream": ".glb",
}


def _safe_filename(raw_name: str, default_ext: str = ".png") -> str:
    stem = Path(raw_name or "asset").stem
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-")[:48] or "asset"
    ext = Path(raw_name or "").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".glb", ".gltf"}:
        ext = default_ext
    return f"{uuid.uuid4().hex[:12]}-{stem}{ext}"


def validate_folder(folder: str) -> str:
    cleaned = (folder or "").strip().lower()
    if cleaned not in ALLOWED_FOLDERS:
        raise ValueError(f"Unsupported upload folder '{folder}'. Allowed: {sorted(ALLOWED_FOLDERS)}")
    return cleaned


def validate_model_bytes(raw_bytes: bytes, max_mb: int = 50) -> str:
    """Validate uploaded 3D garment model (.glb binary glTF or .gltf JSON); returns detected ext."""
    if not raw_bytes:
        raise ValueError("Uploaded 3D model payload is empty.")
    max_bytes = max(1, int(max_mb)) * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"3D model exceeds maximum allowed size ({max_mb} MB).")
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"glTF":
        return ".glb"
    head_stripped = raw_bytes[:128].lstrip()
    if head_stripped.startswith(b"{") and b"asset" in raw_bytes[:4096]:
        return ".gltf"
    raise ValueError("Invalid 3D garment file. Upload a valid binary .glb or .gltf model.")


def decode_and_inspect_image(raw_bytes: bytes, max_mb: int = 15) -> tuple[int, int, str]:
    """Validate uploaded image bytes without mutating pixels; returns (width, height, detected_ext)."""
    if not raw_bytes:
        raise ValueError("Uploaded image payload is empty.")
    max_bytes = max(1, int(max_mb)) * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Image exceeds maximum allowed size ({max_mb} MB).")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0 or len(img.shape) < 2:
        raise ValueError("Invalid or unsupported image file. Upload PNG, JPEG, or WebP.")

    h, w = int(img.shape[0]), int(img.shape[1])
    if w < 16 or h < 16:
        raise ValueError("Image resolution is too small (minimum 16x16).")

    head = raw_bytes[:16]
    if head.startswith(b"\x89PNG"):
        ext = ".png"
    elif head.startswith(b"\xff\xd8\xff"):
        ext = ".jpg"
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        ext = ".webp"
    else:
        ext = ".png"
    return w, h, ext


class TryOnStorageService:
    """Handles signed URL generation and media storage for local disk or S3/R2."""

    def __init__(self) -> None:
        self.cfg = get_settings()

    def is_s3_enabled(self) -> bool:
        return (
            self.cfg.tryon_storage_backend.strip().lower() == "s3"
            and bool(self.cfg.s3_bucket_name.strip())
            and bool(self.cfg.s3_access_key_id.strip())
            and bool(self.cfg.s3_secret_access_key.strip())
        )

    def media_root(self) -> Path:
        root = Path(self.cfg.tryon_media_dir.strip() or "./tryon_media")
        if not root.is_absolute():
            root = (Path(__file__).resolve().parents[1] / root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _s3_client(self):
        import boto3
        from botocore.config import Config

        kwargs: dict[str, Any] = {
            "service_name": "s3",
            "region_name": self.cfg.s3_region.strip() or "auto",
            "aws_access_key_id": self.cfg.s3_access_key_id.strip(),
            "aws_secret_access_key": self.cfg.s3_secret_access_key.strip(),
            "config": Config(signature_version="s3v4"),
        }
        if self.cfg.s3_endpoint_url.strip():
            kwargs["endpoint_url"] = self.cfg.s3_endpoint_url.strip()
        return boto3.client(**kwargs)

    def public_base_url(self, request_base_url: Optional[str] = None) -> str:
        if request_base_url:
            return request_base_url.rstrip("/")
        return (self.cfg.backend_public_url or "http://localhost:8000").rstrip("/")

    def build_local_asset_url(
        self, folder: str, filename: str, request_base_url: Optional[str] = None
    ) -> str:
        base = self.public_base_url(request_base_url)
        return f"{base}/api/tryon/media/{folder}/{filename}"

    def build_presigned_upload(
        self,
        folder: str,
        filename: str,
        content_type: str,
        request_base_url: Optional[str] = None,
    ) -> dict[str, Any]:
        safe_folder = validate_folder(folder)
        default_ext = MIME_EXT_MAP.get((content_type or "").lower(), ".png")
        safe_name = _safe_filename(filename, default_ext=default_ext)
        object_key = f"tryon/{safe_folder}/{safe_name}"

        if self.is_s3_enabled():
            client = self._s3_client()
            ttl = max(60, int(self.cfg.s3_presign_ttl_seconds))
            put_url = client.generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": self.cfg.s3_bucket_name.strip(),
                    "Key": object_key,
                    "ContentType": content_type or "image/png",
                },
                ExpiresIn=ttl,
            )
            if self.cfg.s3_public_base_url.strip():
                asset_url = f"{self.cfg.s3_public_base_url.strip().rstrip('/')}/{object_key}"
            else:
                asset_url = client.generate_presigned_url(
                    ClientMethod="get_object",
                    Params={"Bucket": self.cfg.s3_bucket_name.strip(), "Key": object_key},
                    ExpiresIn=max(ttl, 3600),
                )
            return {
                "storage_mode": "s3",
                "method": "PUT",
                "upload_url": put_url,
                "asset_url": asset_url,
                "object_key": object_key,
                "headers": {"Content-Type": content_type or "image/png"},
            }

        base = self.public_base_url(request_base_url)
        return {
            "storage_mode": "local",
            "method": "PUT",
            "upload_url": f"{base}/api/tryon/uploads/raw/{safe_folder}/{safe_name}",
            "asset_url": self.build_local_asset_url(safe_folder, safe_name, request_base_url),
            "object_key": object_key,
            "headers": {"Content-Type": content_type or "application/octet-stream"},
        }

    def save_bytes(
        self,
        folder: str,
        raw_bytes: bytes,
        filename: str = "upload.png",
        fixed_name: Optional[str] = None,
        request_base_url: Optional[str] = None,
    ) -> dict[str, Any]:
        safe_folder = validate_folder(folder)
        if safe_folder == "models":
            ext = validate_model_bytes(raw_bytes, max_mb=self.cfg.tryon_max_model_upload_mb)
            w, h = 0, 0
        else:
            w, h, ext = decode_and_inspect_image(raw_bytes, max_mb=self.cfg.tryon_max_upload_mb)
        safe_name = (
            _safe_filename(fixed_name, default_ext=ext)
            if fixed_name is None
            else Path(fixed_name).name
        )
        if not re.match(r"^[a-zA-Z0-9._-]+$", safe_name):
            safe_name = _safe_filename(safe_name, default_ext=ext)

        if self.is_s3_enabled():
            object_key = f"tryon/{safe_folder}/{safe_name}"
            client = self._s3_client()
            content_type = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
                ".glb": "model/gltf-binary",
                ".gltf": "model/gltf+json",
            }.get(Path(safe_name).suffix.lower(), "application/octet-stream")
            client.put_object(
                Bucket=self.cfg.s3_bucket_name.strip(),
                Key=object_key,
                Body=raw_bytes,
                ContentType=content_type,
            )
            if self.cfg.s3_public_base_url.strip():
                asset_url = f"{self.cfg.s3_public_base_url.strip().rstrip('/')}/{object_key}"
            else:
                asset_url = client.generate_presigned_url(
                    ClientMethod="get_object",
                    Params={"Bucket": self.cfg.s3_bucket_name.strip(), "Key": object_key},
                    ExpiresIn=max(3600, int(self.cfg.s3_presign_ttl_seconds)),
                )
            return {
                "url": asset_url,
                "object_key": object_key,
                "width": w,
                "height": h,
                "size_bytes": len(raw_bytes),
                "storage_mode": "s3",
            }

        target_dir = self.media_root() / safe_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = (target_dir / safe_name).resolve()
        if target_dir.resolve() not in target_path.parents:
            raise ValueError("Invalid media path.")
        target_path.write_bytes(raw_bytes)
        return {
            "url": self.build_local_asset_url(safe_folder, safe_name, request_base_url),
            "object_key": f"tryon/{safe_folder}/{safe_name}",
            "width": w,
            "height": h,
            "size_bytes": len(raw_bytes),
            "storage_mode": "local",
        }

    def resolve_local_file(self, folder: str, filename: str) -> Path:
        safe_folder = validate_folder(folder)
        safe_name = Path(filename).name
        if safe_name != filename or not re.match(r"^[a-zA-Z0-9._-]+$", safe_name):
            raise FileNotFoundError("Invalid media filename")
        target_dir = (self.media_root() / safe_folder).resolve()
        target_path = (target_dir / safe_name).resolve()
        if target_dir not in target_path.parents or not target_path.is_file():
            raise FileNotFoundError("Media file not found")
        return target_path


def get_tryon_storage() -> TryOnStorageService:
    return TryOnStorageService()
