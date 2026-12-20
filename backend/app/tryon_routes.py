"""Multi-tenant Virtual Try-On API routes: Dynamic Catalog, Unlimited Cloth Uploads, and Async Modal Orchestration."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from base64 import b64decode, b64encode
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import asc, or_
from sqlalchemy.orm import Session, selectinload

from app.config import ROOT_ENV_PATH, get_settings
from app.database import SessionLocal, get_db
from app.models import (
    CustomGarment,
    Product,
    ProductVariant,
    Store,
    SystemSettings,
    TryOnSession,
    utcnow,
)
from app.storage_service import get_tryon_storage
from app.tryon_schemas import (
    AddToCartOut,
    AddToCartRequest,
    CatalogFiltersOut,
    CatalogItemOut,
    CustomGarmentCreate,
    CustomGarmentOut,
    DirectBase64UploadRequest,
    GarmentReferenceImage,
    ModalWebhookPayload,
    PresignUploadRequest,
    PresignUploadResponse,
    ProductCreate,
    ProductOut,
    ProductVariantCreate,
    ProductVariantUpdate,
    StoreCreate,
    StoreOut,
    TryOnConfigOut,
    TryOnConfigUpdate,
    TryOnHealthOut,
    TryOnSessionCreate,
    TryOnSessionOut,
    UploadAssetOut,
)

logger = logging.getLogger("backend.tryon")
router = APIRouter(prefix="/api/tryon", tags=["Virtual Try-On"])


def _safe_json_list(raw: Optional[str]) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def _safe_json_dict(raw: Optional[str]) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _garment_to_out(row: CustomGarment) -> CustomGarmentOut:
    refs = [GarmentReferenceImage.model_validate(x) for x in _safe_json_list(row.reference_images_json)]
    return CustomGarmentOut(
        id=row.id,
        title=row.title,
        garment_category=row.garment_category,
        gender_hint=row.gender_hint,
        size_hint=row.size_hint,
        reference_images=refs,
        notes=row.notes,
        created_at=row.created_at,
    )


def _session_to_out(row: TryOnSession) -> TryOnSessionOut:
    refs = [
        GarmentReferenceImage.model_validate(x)
        for x in _safe_json_list(row.cloth_reference_urls_json)
    ]
    return TryOnSessionOut(
        id=row.id,
        job_id=row.job_id,
        store_id=row.store_id,
        variant_id=row.variant_id,
        custom_garment_id=row.custom_garment_id,
        source_mode=row.source_mode,
        selected_gender=row.selected_gender,
        selected_size=row.selected_size,
        garment_category=row.garment_category,
        user_photo_url=row.user_photo_url,
        user_photo_type=row.user_photo_type,
        cloth_reference_images=refs,
        status=row.status,
        progress_percent=row.progress_percent,
        status_message=row.status_message,
        error_message=row.error_message,
        front_result_url=row.front_result_url,
        right_result_url=row.right_result_url,
        back_result_url=row.back_result_url,
        left_result_url=row.left_result_url,
        modal_call_id=row.modal_call_id,
        cart_added_at=row.cart_added_at,
        metadata=_safe_json_dict(row.metadata_json),
        created_at=row.created_at,
        updated_at=row.updated_at,
        completed_at=row.completed_at,
    )


def _variant_to_catalog_item(var: ProductVariant) -> CatalogItemOut:
    prod = var.product
    store = prod.store
    return CatalogItemOut(
        variant_id=var.id,
        product_id=prod.id,
        store_id=store.id,
        store_name=store.name,
        currency=store.currency,
        sku=var.sku,
        product_name=prod.name,
        brand=prod.brand,
        description=prod.description,
        garment_category=prod.garment_category,
        price_cents=prod.price_cents,
        gender=var.gender,
        size=var.size,
        color_name=var.color_name,
        stock_quantity=var.stock_quantity,
        front_image_url=var.front_image_url,
        back_image_url=var.back_image_url,
        detail_images=[str(x) for x in _safe_json_list(var.detail_images_json)],
    )


def _sign_webhook_payload(raw_body: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()


def _is_local_url(url: str) -> bool:
    import ipaddress

    raw = (url or "").strip()
    if not raw:
        return True
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if host in {"", "localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
        return ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local
    except ValueError:
        return host.endswith(".local")


def _load_local_asset_base64(url: str, storage) -> Optional[str]:
    """Read local vault image bytes into base64 when backend runs on localhost without public tunnel."""
    if not url:
        return None
    m = re.search(r"/api/tryon/media/([a-zA-Z0-9_-]+)/([a-zA-Z0-9._-]+)", url)
    if not m:
        return None
    folder, filename = m.group(1), m.group(2)
    try:
        fp = storage.resolve_local_file(folder, filename)
        return b64encode(fp.read_bytes()).decode("ascii")
    except Exception:
        return None


def _normalize_dispatch_url(raw_url: str) -> str:
    url = (raw_url or "").strip()
    if url.startswith("MODAL_TRYON_DISPATCH_URL="):
        url = url.split("=", 1)[1].strip()
    url = url.rstrip("/")
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    # If user pasted bare Cloudflare/ngrok domain (`https://xyz.trycloudflare.com`), append `/dispatch_tryon`
    if parsed.path in {"", "/"}:
        return f"{url}/dispatch_tryon"
    return url


def _apply_worker_payload(
    db: Session,
    sess: TryOnSession,
    payload: ModalWebhookPayload,
    base_url: str,
) -> TryOnSession:
    storage = get_tryon_storage()

    def _maybe_store_inline(angle: str, existing_url: Optional[str]) -> Optional[str]:
        b64_val = payload.views_base64.get(angle)
        if b64_val:
            raw_img = b64decode(b64_val.split(",", 1)[-1].strip())
            saved = storage.save_bytes(
                folder="results",
                raw_bytes=raw_img,
                filename=f"{sess.job_id}-{angle}.webp",
                fixed_name=f"{sess.job_id}-{angle}.webp",
                request_base_url=base_url,
            )
            return saved["url"]
        return existing_url

    front_url = _maybe_store_inline("front", payload.front_result_url) or sess.front_result_url
    right_url = _maybe_store_inline("right", payload.right_result_url) or sess.right_result_url
    back_url = _maybe_store_inline("back", payload.back_result_url) or sess.back_result_url
    left_url = _maybe_store_inline("left", payload.left_result_url) or sess.left_result_url

    sess.status = payload.status
    sess.progress_percent = payload.progress_percent
    sess.status_message = payload.status_message
    sess.error_message = payload.error_message
    if payload.modal_call_id:
        sess.modal_call_id = payload.modal_call_id
    sess.front_result_url = front_url
    sess.right_result_url = right_url
    sess.back_result_url = back_url
    sess.left_result_url = left_url
    if payload.metadata:
        merged_meta = _safe_json_dict(sess.metadata_json)
        merged_meta.update(payload.metadata)
        sess.metadata_json = json.dumps(merged_meta)
    if payload.status == "completed":
        sess.progress_percent = 100
        sess.completed_at = utcnow()
    sess.updated_at = utcnow()
    db.commit()
    db.refresh(sess)
    return sess


def _read_live_dispatch_url(db: Optional[Session] = None) -> str:
    """Resolve active Colab/Modal dispatch URL from DB SystemSettings -> .env -> settings."""
    own_db = False
    if db is None:
        db = SessionLocal()
        own_db = True
    try:
        row = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
        if row and (row.tryon_gpu_dispatch_url or "").strip():
            return _normalize_dispatch_url(row.tryon_gpu_dispatch_url)
    except Exception:
        pass
    finally:
        if own_db:
            db.close()

    cfg = get_settings()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return _normalize_dispatch_url(cfg.modal_tryon_dispatch_url)
    try:
        if ROOT_ENV_PATH.exists():
            for line in ROOT_ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == "MODAL_TRYON_DISPATCH_URL":
                    live_val = v.strip().strip('"').strip("'")
                    if live_val:
                        return _normalize_dispatch_url(live_val)
    except Exception:
        pass
    return _normalize_dispatch_url(cfg.modal_tryon_dispatch_url)


def _probe_gpu_health(dispatch_url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Verify whether the configured Colab/Modal GPU endpoint is actively reachable."""
    clean = _normalize_dispatch_url(dispatch_url)
    if not clean:
        return {
            "gpu_dispatch_url": "",
            "gpu_configured": False,
            "gpu_online": False,
            "gpu_device": "",
            "gpu_health_error": "No GPU worker link saved yet. Start Google Colab T4 or Modal and save its link.",
        }

    parsed = urllib.parse.urlparse(clean)
    if not parsed.scheme or not parsed.netloc:
        return {
            "gpu_dispatch_url": clean,
            "gpu_configured": True,
            "gpu_online": False,
            "gpu_device": "",
            "gpu_health_error": "Invalid GPU URL format. Expected https://...trycloudflare.com/dispatch_tryon or ngrok URL.",
        }

    # Skip network probe for modal.run serverless scale-to-zero dispatch URLs unless `/health` exists;
    # for Colab quick-tunnels (`trycloudflare.com` / `ngrok`), query `/health` directly.
    base_root = f"{parsed.scheme}://{parsed.netloc}"
    if "modal.run" in (parsed.hostname or "").lower():
        return {
            "gpu_dispatch_url": clean,
            "gpu_configured": True,
            "gpu_online": True,
            "gpu_device": "Modal Serverless GPU",
            "gpu_health_error": "",
        }

    health_url = f"{base_root}/health"
    try:
        req = urllib.request.Request(
            health_url,
            headers={
                "User-Agent": "VisionOps-Backend/1.0",
                "ngrok-skip-browser-warning": "1",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        if data.get("status") == "ok":
            dev = str(data.get("device") or ("CUDA GPU" if data.get("cuda") else "CPU"))
            return {
                "gpu_dispatch_url": clean,
                "gpu_configured": True,
                "gpu_online": True,
                "gpu_device": dev,
                "gpu_health_error": "",
            }
        return {
            "gpu_dispatch_url": clean,
            "gpu_configured": True,
            "gpu_online": False,
            "gpu_device": "",
            "gpu_health_error": "GPU endpoint responded unexpectedly. Re-run Colab Cell 2 and save the fresh link.",
        }
    except urllib.error.HTTPError as exc:
        if exc.code == 530:
            msg = "Colab tunnel offline (Cloudflare 530). Open Google Colab, Run all, and save the active link."
        else:
            msg = f"GPU endpoint returned HTTP {exc.code}. Verify the active Colab / Modal link."
        return {
            "gpu_dispatch_url": clean,
            "gpu_configured": True,
            "gpu_online": False,
            "gpu_device": "",
            "gpu_health_error": msg,
        }
    except Exception as exc:
        raw_err = str(exc)
        if "getaddrinfo failed" in raw_err or "NameResolutionError" in raw_err or "11001" in raw_err:
            msg = "Saved Colab quick-tunnel link expired (DNS gone after Colab closed). Start Colab and paste the active link."
        elif "timed out" in raw_err.lower():
            msg = "GPU worker timed out responding to health check. Ensure Colab tab is open and running."
        else:
            msg = f"GPU worker unreachable: {raw_err}"
        return {
            "gpu_dispatch_url": clean,
            "gpu_configured": True,
            "gpu_online": False,
            "gpu_device": "",
            "gpu_health_error": msg,
        }


def _dispatch_to_modal_worker(session_id: int, webhook_base_url: str) -> None:
    """Background task: dispatch TryOnSession onto Modal/Colab GPU worker without blocking HTTP."""
    cfg = get_settings()
    storage = get_tryon_storage()
    db = SessionLocal()
    try:
        sess = db.query(TryOnSession).filter(TryOnSession.id == session_id).first()
        if not sess:
            return

        dispatch_url = _read_live_dispatch_url(db)
        if not dispatch_url:
            sess.status = "failed"
            sess.progress_percent = 0
            sess.status_message = "GPU Worker URL not configured"
            sess.error_message = (
                "No GPU Worker link saved yet. Open Google Colab T4 (`Open Colab T4`), run all cells, "
                "and save the link in the box above."
            )
            sess.updated_at = utcnow()
            db.commit()
            return

        # Fast pre-flight health check so expired yesterday tunnels fail cleanly with guidance
        health = _probe_gpu_health(dispatch_url, timeout=3.0)
        if not health["gpu_online"]:
            sess.status = "failed"
            sess.progress_percent = 0
            sess.status_message = "GPU Worker Offline or Expired"
            sess.error_message = str(health["gpu_health_error"])
            sess.updated_at = utcnow()
            db.commit()
            return

        sess.status = "validating"
        sess.progress_percent = 12
        sess.status_message = "Packaging cloth & face images for GPU worker..."
        sess.updated_at = utcnow()
        db.commit()

        cloth_refs = _safe_json_list(sess.cloth_reference_urls_json)
        sess_meta = _safe_json_dict(sess.metadata_json)
        user_b64 = _load_local_asset_base64(sess.user_photo_url, storage)
        enriched_angle_photos = []
        for entry in sess_meta.get("user_angle_photos") or []:
            if not isinstance(entry, dict):
                continue
            ang = str(entry.get("angle") or "").strip().lower()
            ang_url = str(entry.get("url") or "").strip()
            if ang not in {"right", "back", "left"} or not ang_url:
                continue
            ang_item: dict[str, str] = {"angle": ang, "url": ang_url}
            ang_b64 = _load_local_asset_base64(ang_url, storage)
            if ang_b64:
                ang_item["data_base64"] = ang_b64
            enriched_angle_photos.append(ang_item)

        enriched_cloths = []
        for item in cloth_refs:
            entry = dict(item)
            local_b64 = _load_local_asset_base64(str(entry.get("url") or ""), storage)
            if local_b64:
                entry["data_base64"] = local_b64
            enriched_cloths.append(entry)

        is_local_backend = _is_local_url(webhook_base_url)
        payload = {
            "job_id": sess.job_id,
            "source_mode": sess.source_mode,
            "garment_category": sess.garment_category,
            "user_photo_url": sess.user_photo_url,
            "user_photo_base64": user_b64,
            "user_photo_type": sess.user_photo_type,
            "segmentation_free": bool(sess_meta.get("segmentation_free", True)),
            "user_angle_photos": enriched_angle_photos,
            "cloth_reference_images": enriched_cloths,
            "inference_steps": int(cfg.tryon_inference_steps),
            "guidance_scale": float(cfg.tryon_guidance_scale),
            "webhook_url": "" if is_local_backend else f"{webhook_base_url.rstrip('/')}/api/tryon/webhooks/modal",
            "webhook_secret": cfg.tryon_webhook_secret,
            "storage_upload_presign_url": (
                "" if is_local_backend else f"{webhook_base_url.rstrip('/')}/api/tryon/uploads/presign"
            ),
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "VisionOps-Backend/1.0",
            "ngrok-skip-browser-warning": "1",
        }
        if cfg.modal_auth_token.strip():
            headers["Authorization"] = f"Bearer {cfg.modal_auth_token.strip()}"

        req = urllib.request.Request(
            dispatch_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            raw_resp = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw_resp) if raw_resp.strip() else {}

        sess.modal_call_id = str(data.get("modal_call_id") or "")
        status_url = str(data.get("status_url") or "").strip()
        if sess.status == "validating":
            sess.status = "processing_front"
            sess.progress_percent = 25
            sess.status_message = "Running human parsing & front try-on on GPU..."
        sess.updated_at = utcnow()
        db.commit()

        # Zero-tunnel localhost bridge: poll Colab/worker `/jobs/{job_id}` until terminal state
        if status_url:
            deadline = time.monotonic() + 900.0
            last_error_streak = 0
            while time.monotonic() < deadline:
                time.sleep(2.0)
                try:
                    poll_req = urllib.request.Request(
                        status_url,
                        headers={
                            "User-Agent": "VisionOps-Backend/1.0",
                            "ngrok-skip-browser-warning": "1",
                        },
                        method="GET",
                    )
                    with urllib.request.urlopen(poll_req, timeout=20.0) as poll_resp:
                        poll_raw = poll_resp.read().decode("utf-8", errors="replace")
                    last_error_streak = 0
                    poll_json = json.loads(poll_raw)
                    st = str(poll_json.get("status") or "").lower()
                    if st in {"validating", "processing_front", "generating_angles", "completed", "failed"}:
                        wh_payload = ModalWebhookPayload.model_validate(poll_json)
                        sess = db.query(TryOnSession).filter(TryOnSession.id == session_id).first()
                        if not sess:
                            return
                        _apply_worker_payload(db, sess, wh_payload, webhook_base_url)
                        if st in {"completed", "failed"}:
                            return
                except Exception as poll_exc:
                    last_error_streak += 1
                    logger.debug("Try-on poll transient error (%d): %s", last_error_streak, poll_exc)
                    if last_error_streak >= 15:
                        raise RuntimeError(f"Lost connection to Colab GPU worker while polling: {poll_exc}") from poll_exc

            sess = db.query(TryOnSession).filter(TryOnSession.id == session_id).first()
            if sess and sess.status not in {"completed", "failed"}:
                sess.status = "failed"
                sess.status_message = "GPU generation timed out"
                sess.error_message = "Timed out waiting for GPU worker result after 15 minutes."
                sess.updated_at = utcnow()
                db.commit()

    except urllib.error.URLError as exc:
        logger.warning("GPU worker dispatch failed for session %s: %s", session_id, exc)
        sess = db.query(TryOnSession).filter(TryOnSession.id == session_id).first()
        if sess:
            sess.status = "failed"
            sess.status_message = "Failed to reach GPU worker endpoint"
            sess.error_message = f"GPU dispatch error: {exc}"
            sess.updated_at = utcnow()
            db.commit()
    except Exception as exc:
        logger.exception("Unexpected try-on dispatch error for session %s", session_id)
        sess = db.query(TryOnSession).filter(TryOnSession.id == session_id).first()
        if sess:
            sess.status = "failed"
            sess.status_message = "Dispatch failure"
            sess.error_message = str(exc)
            sess.updated_at = utcnow()
            db.commit()
    finally:
        db.close()


@router.get("/config", response_model=TryOnConfigOut)
def get_tryon_config(
    check_health: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    cfg = get_settings()
    storage = get_tryon_storage()
    categories = [c.strip() for c in cfg.tryon_allowed_categories.split(",") if c.strip()]
    resolved_url = _read_live_dispatch_url(db)
    has_dispatch = bool(resolved_url)
    health = _probe_gpu_health(resolved_url, timeout=3.0) if (check_health and has_dispatch) else {
        "gpu_online": False,
        "gpu_device": "",
        "gpu_health_error": "",
    }
    return TryOnConfigOut(
        storage_mode="s3" if storage.is_s3_enabled() else "local",
        modal_configured=has_dispatch,
        modal_dispatch_url_set=has_dispatch,
        gpu_dispatch_url=resolved_url,
        gpu_online=bool(health["gpu_online"]),
        gpu_device=str(health["gpu_device"]),
        gpu_health_error=str(health["gpu_health_error"]),
        colab_notebook_url=str(cfg.tryon_colab_notebook_url),
        max_upload_mb=int(cfg.tryon_max_upload_mb),
        max_model_upload_mb=int(cfg.tryon_max_model_upload_mb),
        supported_categories=categories,
        inference_steps=int(cfg.tryon_inference_steps),
        guidance_scale=float(cfg.tryon_guidance_scale),
        angles=["front", "right", "back", "left"],
        accepted_upload_hint=(
            "Upload unlimited cloth photos, screenshots, or 3D .glb garment models (auto-renders Front, Right, Back & Left views)."
        ),
    )


@router.get("/config/health", response_model=TryOnHealthOut)
def check_tryon_gpu_health(db: Session = Depends(get_db)):
    resolved_url = _read_live_dispatch_url(db)
    return TryOnHealthOut(**_probe_gpu_health(resolved_url, timeout=3.0))


@router.put("/config", response_model=TryOnConfigOut)
def update_tryon_config(payload: TryOnConfigUpdate, db: Session = Depends(get_db)):
    row = db.query(SystemSettings).filter(SystemSettings.id == 1).first()
    if row is None:
        row = SystemSettings(id=1)
        db.add(row)
    cleaned = _normalize_dispatch_url(payload.gpu_dispatch_url)
    row.tryon_gpu_dispatch_url = cleaned
    row.updated_at = utcnow()
    db.commit()
    return get_tryon_config(check_health=True, db=db)


@router.get("/stores", response_model=list[StoreOut])
def list_stores(db: Session = Depends(get_db)):
    return (
        db.query(Store)
        .filter(Store.is_active.is_(True))
        .order_by(asc(Store.name))
        .all()
    )


@router.post("/stores", response_model=StoreOut, status_code=201)
def create_store(payload: StoreCreate, db: Session = Depends(get_db)):
    if db.query(Store).filter(Store.slug == payload.slug).first():
        raise HTTPException(status_code=409, detail=f"Store slug '{payload.slug}' already exists.")
    row = Store(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.get("/catalog/filters", response_model=CatalogFiltersOut)
def get_catalog_filters(
    store_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    q = (
        db.query(ProductVariant, Product)
        .join(Product, ProductVariant.product_id == Product.id)
        .join(Store, Product.store_id == Store.id)
        .filter(
            Store.is_active.is_(True),
            Product.is_active.is_(True),
            ProductVariant.is_active.is_(True),
            ProductVariant.stock_quantity > 0,
        )
    )
    if store_id is not None:
        q = q.filter(Product.store_id == store_id)
    rows = q.all()
    genders = sorted({var.gender for var, _ in rows if var.gender})
    sizes = sorted({var.size for var, _ in rows if var.size})
    categories = sorted({prod.garment_category for _, prod in rows if prod.garment_category})
    return CatalogFiltersOut(
        store_id=store_id,
        genders=genders,
        sizes=sizes,
        categories=categories,
        total_in_stock_variants=len(rows),
    )


@router.get("/catalog", response_model=list[CatalogItemOut])
def query_live_catalog(
    store_id: Optional[int] = Query(default=None),
    gender: Optional[str] = Query(default=None),
    size: Optional[str] = Query(default=None),
    garment_category: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    q = (
        db.query(ProductVariant)
        .options(selectinload(ProductVariant.product).selectinload(Product.store))
        .join(Product, ProductVariant.product_id == Product.id)
        .join(Store, Product.store_id == Store.id)
        .filter(
            Store.is_active.is_(True),
            Product.is_active.is_(True),
            ProductVariant.is_active.is_(True),
            ProductVariant.stock_quantity > 0,
        )
    )
    if store_id is not None:
        q = q.filter(Product.store_id == store_id)
    if gender:
        q = q.filter(ProductVariant.gender.ilike(gender.strip()))
    if size:
        q = q.filter(ProductVariant.size.ilike(size.strip()))
    if garment_category:
        q = q.filter(Product.garment_category == garment_category.strip())
    if search and search.strip():
        term = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Product.name.ilike(term),
                Product.brand.ilike(term),
                Product.description.ilike(term),
                ProductVariant.sku.ilike(term),
                ProductVariant.color_name.ilike(term),
            )
        )
    variants = q.order_by(asc(Product.name), asc(ProductVariant.size)).all()
    return [_variant_to_catalog_item(v) for v in variants]


@router.post("/catalog/products", response_model=ProductOut, status_code=201)
def create_product(payload: ProductCreate, db: Session = Depends(get_db)):
    if not db.query(Store).filter(Store.id == payload.store_id).first():
        raise HTTPException(status_code=404, detail="Store not found.")
    row = Product(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.post("/catalog/variants", response_model=CatalogItemOut, status_code=201)
def create_variant(payload: ProductVariantCreate, db: Session = Depends(get_db)):
    prod = (
        db.query(Product)
        .options(selectinload(Product.store))
        .filter(Product.id == payload.product_id)
        .first()
    )
    if not prod:
        raise HTTPException(status_code=404, detail="Product not found.")
    if db.query(ProductVariant).filter(ProductVariant.sku == payload.sku).first():
        raise HTTPException(status_code=409, detail=f"SKU '{payload.sku}' already exists.")
    var = ProductVariant(
        product_id=payload.product_id,
        sku=payload.sku,
        gender=payload.gender.strip(),
        size=payload.size.strip(),
        color_name=payload.color_name.strip(),
        stock_quantity=int(payload.stock_quantity),
        front_image_url=payload.front_image_url.strip(),
        back_image_url=payload.back_image_url.strip() if payload.back_image_url else None,
        detail_images_json=json.dumps([u.strip() for u in payload.detail_images if u.strip()]),
        is_active=bool(payload.is_active),
    )
    db.add(var)
    db.commit()
    db.refresh(var)
    # Reload with relationships cleanly
    var = (
        db.query(ProductVariant)
        .options(selectinload(ProductVariant.product).selectinload(Product.store))
        .filter(ProductVariant.id == var.id)
        .first()
    )
    return _variant_to_catalog_item(var)


@router.patch("/catalog/variants/{variant_id}", response_model=CatalogItemOut)
def update_variant(variant_id: int, payload: ProductVariantUpdate, db: Session = Depends(get_db)):
    var = (
        db.query(ProductVariant)
        .options(selectinload(ProductVariant.product).selectinload(Product.store))
        .filter(ProductVariant.id == variant_id)
        .first()
    )
    if not var:
        raise HTTPException(status_code=404, detail="Product variant not found.")
    data = payload.model_dump(exclude_unset=True)
    if "detail_images" in data:
        var.detail_images_json = json.dumps(data.pop("detail_images") or [])
    for k, v in data.items():
        setattr(var, k, v)
    db.commit()
    db.refresh(var)
    return _variant_to_catalog_item(var)


@router.post("/uploads/presign", response_model=PresignUploadResponse)
def presign_upload(payload: PresignUploadRequest, request: Request):
    storage = get_tryon_storage()
    try:
        res = storage.build_presigned_upload(
            folder=payload.folder,
            filename=payload.filename,
            content_type=payload.content_type,
            request_base_url=str(request.base_url),
        )
        return PresignUploadResponse(**res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/uploads/raw/{folder}/{filename}", response_model=UploadAssetOut)
async def upload_raw_image(folder: str, filename: str, request: Request):
    raw_bytes = await request.body()
    storage = get_tryon_storage()
    try:
        res = storage.save_bytes(
            folder=folder,
            raw_bytes=raw_bytes,
            filename=filename,
            fixed_name=filename,
            request_base_url=str(request.base_url),
        )
        return UploadAssetOut(**res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/uploads/direct", response_model=UploadAssetOut)
def upload_direct_base64(payload: DirectBase64UploadRequest, request: Request):
    b64_str = payload.data_base64.split(",", 1)[-1].strip()
    try:
        raw_bytes = b64decode(b64_str, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
    storage = get_tryon_storage()
    try:
        res = storage.save_bytes(
            folder=payload.folder,
            raw_bytes=raw_bytes,
            filename=payload.filename,
            request_base_url=str(request.base_url),
        )
        return UploadAssetOut(**res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/media/{folder}/{filename}")
def serve_local_media(folder: str, filename: str):
    storage = get_tryon_storage()
    try:
        file_path = storage.resolve_local_file(folder, filename)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Media asset not found.") from exc
    ext = Path(file_path).suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
    }.get(ext, "application/octet-stream")
    return FileResponse(path=str(file_path), media_type=media_type)


@router.get("/garments", response_model=list[CustomGarmentOut])
def list_custom_garments(db: Session = Depends(get_db)):
    rows = db.query(CustomGarment).order_by(CustomGarment.created_at.desc()).limit(30).all()
    return [_garment_to_out(r) for r in rows]


@router.post("/garments", response_model=CustomGarmentOut, status_code=201)
def create_custom_garment(payload: CustomGarmentCreate, db: Session = Depends(get_db)):
    row = CustomGarment(
        title=payload.title.strip(),
        garment_category=payload.garment_category,
        gender_hint=payload.gender_hint.strip(),
        size_hint=payload.size_hint.strip(),
        reference_images_json=json.dumps([img.model_dump() for img in payload.reference_images]),
        notes=payload.notes.strip(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _garment_to_out(row)


@router.post("/sessions", response_model=TryOnSessionOut, status_code=202)
def create_tryon_session(
    payload: TryOnSessionCreate,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
):
    cloth_refs: list[GarmentReferenceImage] = list(payload.cloth_reference_images or [])
    store_id = payload.store_id
    variant_id = payload.variant_id
    custom_garment_id = payload.custom_garment_id
    garment_category = payload.garment_category
    selected_gender = payload.selected_gender.strip()
    selected_size = payload.selected_size.strip()

    if payload.source_mode == "store_catalog":
        if not variant_id:
            raise HTTPException(status_code=400, detail="variant_id is required for store_catalog mode.")
        var = (
            db.query(ProductVariant)
            .options(selectinload(ProductVariant.product))
            .filter(ProductVariant.id == variant_id)
            .first()
        )
        if not var or not var.is_active or not var.product.is_active:
            raise HTTPException(status_code=404, detail="Selected catalog SKU is unavailable.")
        if var.stock_quantity <= 0:
            raise HTTPException(status_code=409, detail=f"SKU '{var.sku}' is currently out of stock.")
        store_id = var.product.store_id
        garment_category = var.product.garment_category
        selected_gender = selected_gender or var.gender
        selected_size = selected_size or var.size
        cloth_refs = [GarmentReferenceImage(url=var.front_image_url, angle_hint="front", label="Catalog Front")]
        if var.back_image_url:
            cloth_refs.append(GarmentReferenceImage(url=var.back_image_url, angle_hint="back", label="Catalog Back"))
        for idx, extra_url in enumerate(_safe_json_list(var.detail_images_json)):
            cloth_refs.append(
                GarmentReferenceImage(url=str(extra_url), angle_hint="detail", label=f"Detail {idx + 1}")
            )
    else:
        if custom_garment_id and not cloth_refs:
            cg = db.query(CustomGarment).filter(CustomGarment.id == custom_garment_id).first()
            if not cg:
                raise HTTPException(status_code=404, detail="Custom garment not found.")
            garment_category = cg.garment_category
            cloth_refs = [
                GarmentReferenceImage.model_validate(x) for x in _safe_json_list(cg.reference_images_json)
            ]
        elif cloth_refs and not custom_garment_id:
            cg = CustomGarment(
                title="Uploaded Garment",
                garment_category=garment_category,
                gender_hint=selected_gender,
                size_hint=selected_size,
                reference_images_json=json.dumps([c.model_dump() for c in cloth_refs]),
            )
            db.add(cg)
            db.flush()
            custom_garment_id = cg.id

    if not cloth_refs:
        raise HTTPException(
            status_code=400,
            detail="At least one cloth reference image (photo or screenshot) is required.",
        )

    job_id = uuid.uuid4().hex
    sess = TryOnSession(
        job_id=job_id,
        store_id=store_id,
        variant_id=variant_id,
        custom_garment_id=custom_garment_id,
        source_mode=payload.source_mode,
        selected_gender=selected_gender,
        selected_size=selected_size,
        garment_category=garment_category,
        user_photo_url=payload.user_photo_url.strip(),
        user_photo_type=payload.user_photo_type,
        cloth_reference_urls_json=json.dumps([c.model_dump() for c in cloth_refs]),
        status="queued",
        progress_percent=5,
        status_message=f"Queued with {len(cloth_refs)} garment reference image(s)...",
        metadata_json=json.dumps(
            {
                "refinement_image_count": len(cloth_refs),
                "segmentation_free": bool(payload.segmentation_free),
                "user_angle_photos": [a.model_dump() for a in (payload.user_angle_photos or [])],
            }
        ),
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)

    cfg = get_settings()
    webhook_base = (cfg.backend_public_url or str(request.base_url)).rstrip("/")
    background_tasks.add_task(_dispatch_to_modal_worker, sess.id, webhook_base)
    return _session_to_out(sess)


@router.get("/sessions", response_model=list[TryOnSessionOut])
def list_tryon_sessions(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db)):
    rows = db.query(TryOnSession).order_by(TryOnSession.created_at.desc()).limit(limit).all()
    return [_session_to_out(r) for r in rows]


@router.get("/sessions/{job_id}", response_model=TryOnSessionOut)
def get_tryon_session(job_id: str, db: Session = Depends(get_db)):
    row = db.query(TryOnSession).filter(TryOnSession.job_id == job_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Try-on session not found.")
    return _session_to_out(row)


@router.post("/sessions/{job_id}/retry", response_model=TryOnSessionOut)
def retry_tryon_session(
    job_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
):
    sess = db.query(TryOnSession).filter(TryOnSession.job_id == job_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Try-on session not found.")
    sess.status = "queued"
    sess.progress_percent = 5
    sess.error_message = ""
    sess.status_message = "Retrying job on Modal Serverless GPU..."
    sess.updated_at = utcnow()
    db.commit()
    db.refresh(sess)

    cfg = get_settings()
    webhook_base = (cfg.backend_public_url or str(request.base_url)).rstrip("/")
    background_tasks.add_task(_dispatch_to_modal_worker, sess.id, webhook_base)
    return _session_to_out(sess)


@router.post("/webhooks/modal", response_model=TryOnSessionOut)
async def modal_webhook_callback(
    request: Request,
    x_tryon_signature: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    cfg = get_settings()
    raw_body = await request.body()
    secret = (cfg.tryon_webhook_secret or "").strip()
    if secret:
        expected = _sign_webhook_payload(raw_body, secret)
        provided = (x_tryon_signature or "").replace("sha256=", "").strip()
        if not provided or not hmac.compare_digest(expected, provided):
            raise HTTPException(status_code=403, detail="Invalid Try-On webhook signature.")

    payload = ModalWebhookPayload.model_validate_json(raw_body)
    sess = db.query(TryOnSession).filter(TryOnSession.job_id == payload.job_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Try-on job not found.")

    sess = _apply_worker_payload(db, sess, payload, str(request.base_url))
    return _session_to_out(sess)


@router.post("/cart", response_model=AddToCartOut)
def add_variant_to_cart(payload: AddToCartRequest, db: Session = Depends(get_db)):
    var = (
        db.query(ProductVariant)
        .options(selectinload(ProductVariant.product))
        .filter(ProductVariant.id == payload.variant_id)
        .first()
    )
    if not var or not var.is_active or not var.product.is_active:
        raise HTTPException(status_code=404, detail="Product variant not found.")
    if var.stock_quantity < payload.quantity:
        raise HTTPException(
            status_code=409,
            detail=f"Insufficient stock for {var.sku} (available: {var.stock_quantity}).",
        )
    added_at = utcnow()
    if payload.session_id is not None:
        sess = db.query(TryOnSession).filter(TryOnSession.id == payload.session_id).first()
        if sess:
            sess.cart_added_at = added_at
            db.commit()
    return AddToCartOut(
        status="added_to_cart",
        variant_id=var.id,
        sku=var.sku,
        product_name=var.product.name,
        size=var.size,
        gender=var.gender,
        remaining_stock=var.stock_quantity,
        session_id=payload.session_id,
        cart_added_at=added_at,
    )
