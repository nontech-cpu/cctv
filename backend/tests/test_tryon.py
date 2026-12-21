"""Tests for multi-tenant Virtual Try-On API, live stock filtering, unlimited cloth uploads, webhooks & garment refiner."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import sys
from base64 import b64encode
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
AI_WORKER_DIR = ROOT_DIR / "ai-worker"
TEST_DB_PATH = ROOT_DIR / "test_cctv_tryon.db"
TEST_MEDIA_DIR = ROOT_DIR / "test_tryon_media"

os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH.as_posix()}"
os.environ["TRYON_STORAGE_BACKEND"] = "local"
os.environ["TRYON_MEDIA_DIR"] = TEST_MEDIA_DIR.as_posix()
os.environ["TRYON_WEBHOOK_SECRET"] = "test-webhook-secret-xyz"
os.environ["MODAL_TRYON_DISPATCH_URL"] = ""

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(AI_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_WORKER_DIR))

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from garment_refiner import (  # noqa: E402
    assemble_cloth_pack,
    build_category_agnostic_mask,
    extract_clean_garment_rgb,
    validate_person_photo,
)


def _make_png_bytes(w: int = 320, h: int = 420, color: tuple[int, int, int] = (40, 120, 210)) -> bytes:
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (w // 5, h // 5), (4 * w // 5, 4 * h // 5), color, -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return bytes(buf)


def setup_module(module):
    os.environ["ENABLE_TRYON_MODULE"] = "true"
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    if TEST_MEDIA_DIR.exists():
        shutil.rmtree(TEST_MEDIA_DIR, ignore_errors=True)
    get_settings.cache_clear()


def teardown_module(module):
    os.environ.pop("ENABLE_TRYON_MODULE", None)
    get_settings.cache_clear()
    if TEST_DB_PATH.exists():
        try:
            TEST_DB_PATH.unlink()
        except OSError:
            pass
    if TEST_MEDIA_DIR.exists():
        shutil.rmtree(TEST_MEDIA_DIR, ignore_errors=True)


def test_dynamic_catalog_inventory_filtering_and_cart():
    with TestClient(app) as client:
        # 1. Dynamic config endpoint returns backend-driven capabilities
        cfg = client.get("/api/tryon/config")
        assert cfg.status_code == 200
        cfg_data = cfg.json()
        assert cfg_data["storage_mode"] == "local"
        assert cfg_data["angles"] == ["front", "right", "back", "left"]
        assert "upper_body" in cfg_data["supported_categories"]

        # 1b. Updating GPU URL from UI stores cleanly (auto-stripping prefix & appending /dispatch_tryon)
        up_cfg = client.put(
            "/api/tryon/config",
            json={"gpu_dispatch_url": "MODAL_TRYON_DISPATCH_URL=https://dead-yesterday-tunnel.invalid"},
        )
        assert up_cfg.status_code == 200
        up_data = up_cfg.json()
        assert up_data["gpu_dispatch_url"] == "https://dead-yesterday-tunnel.invalid/dispatch_tryon"
        assert up_data["gpu_online"] is False
        assert "expired" in up_data["gpu_health_error"].lower() or "unreachable" in up_data["gpu_health_error"].lower()
        assert up_data["colab_notebook_url"].startswith("https://colab.research.google.com/")

        h_dead = client.get("/api/tryon/config/health")
        assert h_dead.status_code == 200 and h_dead.json()["gpu_online"] is False

        # Reset back to empty so subsequent local tests stay isolated
        client.put("/api/tryon/config", json={"gpu_dispatch_url": ""})

        # 2. Multi-tenant Store + Product + Variants CRUD
        st_resp = client.post(
            "/api/tryon/stores",
            json={"name": "Apex Streetwear", "slug": "apex-streetwear", "currency": "INR"},
        )
        assert st_resp.status_code == 201
        store = st_resp.json()

        pr_resp = client.post(
            "/api/tryon/catalog/products",
            json={
                "store_id": store["id"],
                "name": "Heavyweight Graphic Tee",
                "brand": "Apex",
                "garment_category": "upper_body",
                "price_cents": 199900,
            },
        )
        assert pr_resp.status_code == 201
        prod = pr_resp.json()

        # In-stock Men/M variant
        v_in = client.post(
            "/api/tryon/catalog/variants",
            json={
                "product_id": prod["id"],
                "sku": "APEX-TEE-MEN-M",
                "gender": "Men",
                "size": "M",
                "color_name": "Cobalt",
                "stock_quantity": 4,
                "front_image_url": "https://example.com/tee-front.png",
                "back_image_url": "https://example.com/tee-back.png",
            },
        )
        assert v_in.status_code == 201

        # Zero-stock Women/XL variant MUST be excluded from live filters and catalog results!
        v_out = client.post(
            "/api/tryon/catalog/variants",
            json={
                "product_id": prod["id"],
                "sku": "APEX-TEE-WOM-XL",
                "gender": "Women",
                "size": "XL",
                "color_name": "Cobalt",
                "stock_quantity": 0,
                "front_image_url": "https://example.com/tee-front.png",
            },
        )
        assert v_out.status_code == 201

        flt = client.get(f"/api/tryon/catalog/filters?store_id={store['id']}").json()
        assert flt["genders"] == ["Men"]
        assert flt["sizes"] == ["M"]
        assert flt["total_in_stock_variants"] == 1

        cat = client.get(f"/api/tryon/catalog?store_id={store['id']}&gender=Men&size=M").json()
        assert len(cat) == 1
        assert cat[0]["sku"] == "APEX-TEE-MEN-M"

        # Add to cart validates live stock
        cart_ok = client.post(
            "/api/tryon/cart",
            json={"variant_id": cat[0]["variant_id"], "quantity": 1},
        )
        assert cart_ok.status_code == 200
        assert cart_ok.json()["sku"] == "APEX-TEE-MEN-M"

        cart_oos = client.post(
            "/api/tryon/cart",
            json={"variant_id": v_out.json()["variant_id"], "quantity": 1},
        )
        assert cart_oos.status_code == 409


def test_unlimited_cloth_upload_session_and_signed_modal_webhook():
    with TestClient(app) as client:
        # 1. Presigned local upload for multiple cloth screenshots/photos + person portrait
        cloth_urls = []
        for idx, color in enumerate(((180, 40, 40), (40, 180, 60), (50, 60, 190))):
            pre = client.post(
                "/api/tryon/uploads/presign",
                json={"folder": "cloth", "filename": f"tee-{idx}.png", "content_type": "image/png"},
            )
            assert pre.status_code == 200
            pre_data = pre.json()
            put_res = client.put(
                pre_data["upload_url"].replace("http://testserver", ""),
                content=_make_png_bytes(400, 720, color=color),
                headers={"Content-Type": "image/png"},
            )
            assert put_res.status_code == 200
            cloth_urls.append(put_res.json()["url"])

        # Also test direct base64 upload for user face portrait
        face_res = client.post(
            "/api/tryon/uploads/direct",
            json={
                "folder": "person",
                "filename": "user-face.png",
                "data_base64": b64encode(_make_png_bytes(380, 380, (200, 160, 140))).decode("ascii"),
            },
        )
        assert face_res.status_code == 200
        face_url = face_res.json()["url"]

        # Verify uploaded media file is served cleanly
        media_check = client.get(face_url.replace("http://testserver", ""))
        assert media_check.status_code == 200
        assert media_check.headers["content-type"] == "image/png"

        # 2. Create TryOnSession with all 3 multi-angle cloth references
        sess_res = client.post(
            "/api/tryon/sessions",
            json={
                "source_mode": "custom_upload",
                "garment_category": "upper_body",
                "user_photo_url": face_url,
                "user_photo_type": "face_portrait",
                "cloth_reference_images": [
                    {"url": cloth_urls[0], "angle_hint": "front", "label": "Front"},
                    {"url": cloth_urls[1], "angle_hint": "back", "label": "Back"},
                    {"url": cloth_urls[2], "angle_hint": "detail", "label": "Print Zoom"},
                ],
            },
        )
        assert sess_res.status_code == 202
        sess = sess_res.json()
        assert len(sess["cloth_reference_images"]) == 3
        job_id = sess["job_id"]

        # 3. Invalid webhook signature must be rejected (403)
        bad_wh = client.post(
            "/api/tryon/webhooks/modal",
            json={"job_id": job_id, "status": "completed", "progress_percent": 100},
            headers={"X-TryOn-Signature": "sha256=deadbeef"},
        )
        assert bad_wh.status_code == 403

        # 4. Signed Modal completion webhook storing inline 4-angle images into local storage vault
        sample_b64 = b64encode(_make_png_bytes(256, 340, (90, 90, 210))).decode("ascii")
        wh_body = json.dumps(
            {
                "job_id": job_id,
                "status": "completed",
                "progress_percent": 100,
                "status_message": "Done",
                "views_base64": {
                    "front": sample_b64,
                    "right": sample_b64,
                    "back": sample_b64,
                    "left": sample_b64,
                },
                "metadata": {"refinement_score": 0.92},
            }
        ).encode("utf-8")
        sig = hmac.new(b"test-webhook-secret-xyz", wh_body, hashlib.sha256).hexdigest()
        ok_wh = client.post(
            "/api/tryon/webhooks/modal",
            content=wh_body,
            headers={
                "Content-Type": "application/json",
                "X-TryOn-Signature": f"sha256={sig}",
            },
        )
        assert ok_wh.status_code == 200
        done = ok_wh.json()
        assert done["status"] == "completed"
        assert done["front_result_url"]
        assert done["right_result_url"]
        assert done["back_result_url"]
        assert done["left_result_url"]

        # Confirm generated 4-angle image URL loads cleanly
        front_img = client.get(done["front_result_url"].replace("http://testserver", ""))
        assert front_img.status_code == 200


def test_garment_refiner_multi_image_and_masks():
    # Mobile tall screenshot (h/w > 1.65) with solid white UI top/bottom bars
    screenshot = np.full((1600, 720, 3), 255, dtype=np.uint8)
    screenshot[350:1200, 140:580] = (30, 80, 180)
    cleaned = extract_clean_garment_rgb(screenshot, target_size=(384, 512))
    assert cleaned.shape == (512, 384, 3)

    pack1 = assemble_cloth_pack([(screenshot, "front")], target_size=(384, 512))
    pack3 = assemble_cloth_pack(
        [(screenshot, "front"), (screenshot, "back"), (screenshot, "detail")],
        target_size=(384, 512),
    )
    assert pack3.total_references == 3
    assert pack3.back_ref_rgb is not None
    assert pack3.refinement_score > pack1.refinement_score

    portrait_meta = validate_person_photo(np.zeros((420, 440, 3), dtype=np.uint8), declared_type="auto")
    assert portrait_meta["resolved_photo_type"] == "face_portrait"

    mask_up = build_category_agnostic_mask(200, 160, "upper_body")
    mask_lo = build_category_agnostic_mask(200, 160, "lower_body")
    assert mask_up[60, 80] == 255 and mask_up[175, 80] == 0
    assert mask_lo[150, 80] == 255 and mask_lo[60, 80] == 0


def test_colab_zero_tunnel_inline_base64_and_polling_bridge():
    """Verify bare tunnel URL dispatch + inline base64 payload + `/jobs/{job_id}` polling without any local ngrok."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from app.tryon_routes import _dispatch_to_modal_worker

    received_payload: dict = {}
    sample_b64 = b64encode(_make_png_bytes(160, 220, (70, 150, 90))).decode("ascii")

    class _MockColabHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payload.update(body)
            port = self.server.server_port
            resp = json.dumps(
                {
                    "accepted": True,
                    "job_id": body["job_id"],
                    "modal_call_id": "colab-mock-1",
                    "status_url": f"http://127.0.0.1:{port}/jobs/{body['job_id']}",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self):
            if self.path.startswith("/health"):
                resp = json.dumps({"status": "ok", "cuda": True, "device": "Mock T4"}).encode("utf-8")
            else:
                job_id = self.path.rsplit("/", 1)[-1]
                resp = json.dumps(
                    {
                        "job_id": job_id,
                        "status": "completed",
                        "progress_percent": 100,
                        "status_message": "Done on mock Colab T4",
                        "views_base64": {
                            "front": sample_b64,
                            "right": sample_b64,
                            "back": sample_b64,
                            "left": sample_b64,
                        },
                        "metadata": {"gpu": "Mock T4"},
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _MockColabHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # Bare root tunnel URL (no `/dispatch_tryon` suffix) must auto-resolve cleanly!
        os.environ["MODAL_TRYON_DISPATCH_URL"] = f"http://127.0.0.1:{srv.server_port}"
        get_settings.cache_clear()

        with TestClient(app) as client:
            h_live = client.get("/api/tryon/config/health").json()
            assert h_live["gpu_online"] is True
            assert h_live["gpu_device"] == "Mock T4"

            c_up = client.post(
                "/api/tryon/uploads/direct",
                json={
                    "folder": "cloth",
                    "filename": "colab-cloth.png",
                    "data_base64": b64encode(_make_png_bytes(300, 400, (10, 40, 180))).decode("ascii"),
                },
            ).json()
            p_up = client.post(
                "/api/tryon/uploads/direct",
                json={
                    "folder": "person",
                    "filename": "colab-face.png",
                    "data_base64": b64encode(_make_png_bytes(300, 300, (210, 170, 140))).decode("ascii"),
                },
            ).json()

            # Create session without blocking TestClient background loop, then run dispatcher synchronously
            from app.database import SessionLocal
            from app.models import TryOnSession

            job_id = "colabtestjob001"
            db = SessionLocal()
            try:
                sess = TryOnSession(
                    job_id=job_id,
                    source_mode="custom_upload",
                    garment_category="upper_body",
                    user_photo_url=p_up["url"],
                    user_photo_type="face_portrait",
                    cloth_reference_urls_json=json.dumps([{"url": c_up["url"], "angle_hint": "front", "label": "F"}]),
                    status="queued",
                    progress_percent=5,
                    status_message="Queued",
                )
                db.add(sess)
                db.commit()
                db.refresh(sess)
                sess_id = sess.id
            finally:
                db.close()

            _dispatch_to_modal_worker(sess_id, "http://localhost:8000")

            assert received_payload.get("user_photo_base64")
            assert received_payload["cloth_reference_images"][0].get("data_base64")
            assert received_payload["webhook_url"] == ""

            poll = client.get(f"/api/tryon/sessions/{job_id}").json()
            assert poll["status"] == "completed"
            assert poll["front_result_url"] and poll["right_result_url"]
            assert poll["back_result_url"] and poll["left_result_url"]
    finally:
        srv.shutdown()
        os.environ["MODAL_TRYON_DISPATCH_URL"] = ""
        get_settings.cache_clear()


def test_glb_3d_garment_upload_and_openweight_catvton_helpers():
    """Verify binary .glb 3D model storage validation + open-weight CatVTON angle/skeleton helpers."""
    with TestClient(app) as client:
        # 1. Presign & upload valid minimal binary glTF (.glb) header (`glTF` magic + version 2 + length 12)
        valid_glb = b"glTF" + (2).to_bytes(4, "little") + (12).to_bytes(4, "little")
        pre = client.post(
            "/api/tryon/uploads/presign",
            json={"folder": "models", "filename": "striped-shirt.glb", "content_type": "model/gltf-binary"},
        )
        assert pre.status_code == 200
        pre_data = pre.json()
        assert pre_data["asset_url"].endswith(".glb")

        put_ok = client.put(
            pre_data["upload_url"].replace("http://testserver", ""),
            content=valid_glb,
            headers={"Content-Type": "model/gltf-binary"},
        )
        assert put_ok.status_code == 200
        model_url = put_ok.json()["url"]

        served = client.get(model_url.replace("http://testserver", ""))
        assert served.status_code == 200
        assert served.headers["content-type"] == "model/gltf-binary"
        assert served.content == valid_glb

        # Invalid bytes uploaded to `models` must be rejected cleanly (400)
        put_bad = client.put(
            pre_data["upload_url"].replace("http://testserver", ""),
            content=b"not-a-glb-file-at-all",
            headers={"Content-Type": "model/gltf-binary"},
        )
        assert put_bad.status_code == 400

    # 2. Verify Colab open-weight 3D Multi-View worker helpers & white .GLB preservation (no GPU needed)
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 2A. Regression test: WHITE .GLB hoodie (#F6F7FA) with dark "X" chest logo via RGBA alpha
        rgba_rgb = np.zeros((320, 240, 3), dtype=np.uint8)
        rgba_alpha = np.zeros((320, 240), dtype=np.uint8)
        rgba_rgb[40:280, 45:195] = (246, 247, 250)  # Pure white hoodie fabric
        rgba_alpha[40:280, 45:195] = 255
        rgba_rgb[95:125, 130:155] = (20, 22, 26)    # Dark "X" chest logo

        isolated_rgba, rgba_photo_type = mod.isolate_garment_rgba_safe(
            rgba_rgb, rgba_alpha, "upper_body", target_size=(240, 320), seg_fn=lambda x: np.zeros(x.shape[:2], dtype=np.uint8)
        )
        assert rgba_photo_type == "flat-lay"
        assert isolated_rgba.shape == (320, 240, 3)
        assert mod.GARMENT_CARD_RGB == (255, 255, 255)
        # Hoodie interior must stay bright white (> 245) on pure #FFFFFF canvas and dark logo (< 45) preserved!
        assert float(np.percentile(isolated_rgba, 90)) >= 245.0
        assert float(np.min(isolated_rgba)) <= 45.0

        # 2B. Regression test: Legacy opaque white-on-white (#F8F8FA on #FFFFFF) render must ALSO never erase white hoodie
        opaque_white = np.full((320, 240, 3), 255, dtype=np.uint8)
        opaque_white[45:275, 50:190] = (248, 248, 250)
        opaque_white[100:120, 130:150] = (25, 25, 25)
        isolated_opaque, opaque_photo_type = mod.isolate_garment_rgba_safe(
            opaque_white, None, "upper_body", target_size=(240, 320), seg_fn=lambda x: np.zeros(x.shape[:2], dtype=np.uint8)
        )
        assert opaque_photo_type == "flat-lay"
        assert float(np.percentile(isolated_opaque, 85)) >= 246.0
        assert float(np.min(isolated_opaque)) <= 45.0

        # 2B2. Verify FASHN VTON v1.5 garment_photo_type="model" detection when worn by a person
        worn_rgb = np.full((320, 240, 3), 230, dtype=np.uint8)
        worn_rgb[100:260, 60:180] = (245, 245, 247)
        def _worn_seg(x):
            s = np.zeros(x.shape[:2], dtype=np.uint8)
            s[100:260, 60:180] = 4   # Upper clothes
            s[30:95, 95:145] = 11    # Face
            s[110:210, 35:60] = 14   # Left arm
            return s
        _, worn_photo_type = mod.isolate_garment_rgba_safe(worn_rgb, None, "upper_body", target_size=(240, 320), seg_fn=_worn_seg)
        assert worn_photo_type == "model"

        # 2B3. Verify FASHN category mapping & exposed-forehead hairline detection
        assert mod._map_fashn_category("upper_body") == "tops"
        assert mod._map_fashn_category("lower_body") == "bottoms"
        assert mod._map_fashn_category("full_body") == "one-pieces"
        assert mod._map_fashn_category("overall") == "one-pieces"

        seg_exposed = np.zeros((200, 200), dtype=np.uint8)
        seg_exposed[40:140, 60:140] = 11  # Clear forehead skin across top band
        assert mod._detect_exposed_forehead(seg_exposed, (60, 40, 140, 140)) is True

        seg_bangs = seg_exposed.copy()
        seg_bangs[40:75, 60:140] = 2      # Hair bangs covering forehead band
        assert mod._detect_exposed_forehead(seg_bangs, (60, 40, 140, 140)) is False

        # 2C. Verify 3D GLB auto-extracted 4-angle routing & single-image back-ref flag
        f_img = np.full((16, 16, 3), 10, dtype=np.uint8)
        r_img = np.full((16, 16, 3), 20, dtype=np.uint8)
        b_img = np.full((16, 16, 3), 30, dtype=np.uint8)
        l_img = np.full((16, 16, 3), 40, dtype=np.uint8)
        routed, has_back = mod._select_angle_cloths(
            [
                {"rgb": f_img, "angle_hint": "front", "label": "hoodie · 3D Front (0°)"},
                {"rgb": r_img, "angle_hint": "side", "label": "hoodie · 3D Right (90°)"},
                {"rgb": b_img, "angle_hint": "back", "label": "hoodie · 3D Back (180°)"},
                {"rgb": l_img, "angle_hint": "side", "label": "hoodie · 3D Left (270°)"},
            ]
        )
        assert has_back is True
        assert routed["front"] is f_img and routed["right"] is r_img
        assert routed["back"] is b_img and routed["left"] is l_img

        # Single-front-only upload must set has_explicit_back=False so MV-Adapter's natural 3D back isn't overwritten with front buttons
        single, single_has_back = mod._select_angle_cloths([{"rgb": f_img, "angle_hint": "auto", "label": "front.jpg"}])
        assert single_has_back is False
        assert single["front"] is f_img and single["back"] is f_img
    except ModuleNotFoundError as exc:
        # Local dev venv may omit torch; py_compile still verifies full worker syntax
        assert exc.name in {"torch", "diffusers", "transformers"}


def test_mvadapter_streaming_fp16_loader_and_cleanup(tmp_path, monkeypatch):
    """Verify key-by-key FP32->FP16 streaming loader matches 100% of weights with zero missing keys."""
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        import torch
    except ModuleNotFoundError:
        return

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _DummyUnet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_k_mv = torch.nn.Linear(8, 8, bias=False)
            self.to_k_ref = torch.nn.Linear(8, 8, bias=False)

    class _DummyCond(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = torch.nn.Conv2d(3, 4, 1)

    unet = _DummyUnet().to(dtype=torch.float16)
    cond = _DummyCond().to(dtype=torch.float16)

    # Full FP32 tensors (matching Hugging Face mvadapter_i2mv_sdxl.safetensors)
    src_mv = torch.full((8, 8), 0.25, dtype=torch.float32)
    src_ref = torch.full((8, 8), -0.5, dtype=torch.float32)
    src_cw = torch.full((4, 3, 1, 1), 0.75, dtype=torch.float32)
    src_cb = torch.full((4,), 0.125, dtype=torch.float32)
    store = {
        "to_k_mv.weight": src_mv,
        "to_k_ref.weight": src_ref,
        "conv_in.weight": src_cw,
        "conv_in.bias": src_cb,
    }
    sf_path = tmp_path / "mock_mvadapter.safetensors"

    try:
        from safetensors.torch import save_file

        save_file(store, str(sf_path))
    except ModuleNotFoundError:
        # Stub safetensors.safe_open so exact FP32->FP16 streaming logic executes on real torch tensors
        class _MockSafeOpen:
            def __init__(self, path, framework="pt", device="cpu"):
                assert framework == "pt" and device == "cpu"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def keys(self):
                return list(store.keys())

            def get_tensor(self, k):
                return store[k]

        fake_st = types.ModuleType("safetensors")
        fake_st.safe_open = _MockSafeOpen  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)

    stats = mod.stream_load_mvadapter_fp16(unet, cond, sf_path, device="cpu", dtype=torch.float16)
    assert stats["total_keys"] == 4
    assert stats["loaded_unet"] == 2
    assert stats["loaded_cond"] == 2
    assert stats["missing_keys"] == []
    assert unet.to_k_mv.weight.dtype == torch.float16
    assert torch.allclose(unet.to_k_mv.weight.float(), src_mv, atol=1e-3)
    assert torch.allclose(unet.to_k_ref.weight.float(), src_ref, atol=1e-3)
    assert torch.allclose(cond.conv_in.weight.float(), src_cw, atol=1e-3)
    assert torch.allclose(cond.conv_in.bias.float(), src_cb, atol=1e-3)

    # Also confirm missing key is reported accurately (never silently ignored)
    store["nonexistent.weight"] = torch.zeros(2, dtype=torch.float32)
    stats_miss = mod.stream_load_mvadapter_fp16(unet, cond, sf_path, device="cpu", dtype=torch.float16)
    assert stats_miss["missing_keys"] == ["nonexistent.weight"]

    # Verify _release_cuda executes cleanly with no errors
    mod._release_cuda(unet, cond)


def test_upper_body_waist_crop_and_blank_front_guard():
    """Verify full-body runway outputs crop strictly to waist-up and empty front cloths never reach CatVTON."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        assert exc.name in {"torch", "diffusers", "transformers"}
        return

    # 1. Simulate a full-body person (head 40..160, shirt 160..420, legs/shoes 420..980 in 768x1024)
    full_img = np.full((1024, 768, 3), mod.STUDIO_BG_RGB, dtype=np.uint8)
    full_img[40:160, 320:448] = (180, 140, 110)   # Head
    full_img[160:420, 270:498] = (200, 200, 200)  # Shirt
    full_img[420:980, 290:478] = (40, 40, 220)    # Blue legs/shoes (should be cropped out!)

    def _mock_seg(img):
        s = np.zeros(img.shape[:2], dtype=np.uint8)
        s[40:160, 320:448] = 11   # Face
        s[160:420, 270:498] = 4   # Upper clothes
        s[420:980, 290:478] = 6   # Pants/legs
        return s

    cropped = mod._enforce_upper_body_waist_crop(full_img, 576, 768, seg_fn=_mock_seg)
    assert cropped.shape == (768, 576, 3)
    # Bottom legs/shoes (blue) should occupy < 18% of cropped frame (only waist belt strip, NOT full legs!)
    blue_ratio = float(np.mean((cropped[:, :, 2] > 180) & (cropped[:, :, 0] < 80)))
    assert blue_ratio < 0.18

    # 2. Blank-cloth safety guard: 96%-empty "front" sliver must be replaced by full-shirt reference!
    empty_sliver = np.full((100, 80, 3), mod.GARMENT_CARD_RGB, dtype=np.uint8)
    empty_sliver[90:98, 2:10] = (255, 255, 255)  # Tiny < 1% sleeve corner
    full_shirt = np.full((100, 80, 3), mod.GARMENT_CARD_RGB, dtype=np.uint8)
    full_shirt[12:88, 14:66] = (252, 252, 254)   # Real 50% shirt
    full_shirt[30:40, 42:50] = (15, 15, 15)      # Dark chest logo

    routed, has_back = mod._select_angle_cloths(
        [
            {"rgb": empty_sliver, "angle_hint": "front", "label": "shirt · 3D Front (0°)"},
            {"rgb": full_shirt, "angle_hint": "side", "label": "shirt · 3D Right (90°)"},
            {"rgb": empty_sliver, "angle_hint": "back", "label": "shirt · 3D Back (180°)"},
        ]
    )
    assert routed["front"] is full_shirt
    assert has_back is False


def test_real_head_lock_preserves_original_hair_and_face_pixels():
    """Verify _extend_portrait_below_shoulders + _lock_real_head_pixels lock 100% REAL hair/face pixels."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        assert exc.name in {"torch", "diffusers", "transformers"}
        return

    # Synthetic 3:4 real portrait: distinctive hairline (25, 30, 35) + face/smile (210, 165, 130) + black shirt (40, 42, 46)
    person = np.full((800, 600, 3), (200, 195, 185), dtype=np.uint8)
    person[100:210, 210:390] = (25, 30, 35)     # Hair
    person[210:420, 220:380] = (210, 165, 130)  # Face & smile
    person[460:800, 120:480] = (40, 42, 46)     # Black shirt

    def _mock_seg(img):
        s = np.zeros(img.shape[:2], dtype=np.uint8)
        s[100:210, 210:390] = 2   # Hair
        s[210:420, 220:380] = 11  # Face
        s[460:800, 120:480] = 4   # Upper clothes
        return s

    ext_rgb, head_mask = mod._extend_portrait_below_shoulders(person, out_w=576, out_h=864, seg_fn=_mock_seg)
    # Native 3:4 aspect ratio preserved with ZERO BORDER_REPLICATE blur padding!
    assert ext_rgb.shape == (800, 600, 3)
    assert head_mask.shape == (800, 600)
    assert np.any(head_mask > 0)
    # Shirt chest pixels must NEVER be protected inside head_mask
    assert head_mask[600, 300] == 0

    # Simulate VTON output that changed the entire frame to bright white & tried to erase hair
    fake_vton = np.full((800, 600, 3), (248, 248, 250), dtype=np.uint8)
    locked = mod._lock_real_head_pixels(fake_vton, ext_rgb, head_mask)

    # Center of REAL hair & face must remain pixel-identical to original photo!
    assert np.allclose(locked[155, 300], ext_rgb[155, 300], atol=2)
    assert np.allclose(locked[315, 300], ext_rgb[315, 300], atol=2)
    # Shirt chest area below collar must accept the NEW white shirt cleanly!
    assert float(np.mean(locked[600, 300])) >= 240.0


def test_session_accepts_optional_real_user_angle_photos():
    """Verify TryOnSessionCreate stores optional real Right/Back/Left person photos cleanly."""
    with TestClient(app) as client:
        c_up = client.post(
            "/api/tryon/uploads/direct",
            json={
                "folder": "cloth",
                "filename": "angle-shirt.png",
                "data_base64": b64encode(_make_png_bytes(300, 400, (240, 240, 242))).decode("ascii"),
            },
        ).json()
        p_up = client.post(
            "/api/tryon/uploads/direct",
            json={
                "folder": "person",
                "filename": "angle-front.png",
                "data_base64": b64encode(_make_png_bytes(300, 400, (200, 160, 130))).decode("ascii"),
            },
        ).json()
        res = client.post(
            "/api/tryon/sessions",
            json={
                "source_mode": "custom_upload",
                "garment_category": "upper_body",
                "user_photo_url": p_up["url"],
                "user_photo_type": "auto",
                "user_angle_photos": [
                    {"angle": "right", "url": p_up["url"]},
                    {"angle": "back", "url": p_up["url"]},
                    {"angle": "left", "url": p_up["url"]},
                ],
                "cloth_reference_images": [{"url": c_up["url"], "angle_hint": "front", "label": "Front"}],
            },
        )
        assert res.status_code == 202
        sess = res.json()
        assert sess["metadata"].get("segmentation_free") is True
        saved_angles = sess["metadata"].get("user_angle_photos") or []
        assert [a["angle"] for a in saved_angles] == ["right", "back", "left"]


def test_strip_black_screenshot_bars_and_stomach_hem_crop():
    """Verify black screenshot letterbox bars are trimmed & khaki pants below shirt hem are cropped off."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        assert exc.name in {"torch", "diffusers", "transformers"}
        return

    # 1. Phone screenshot with black letterbox bars on left & right (like uploaded portrait!)
    shot = np.zeros((600, 520, 3), dtype=np.uint8)
    shot[:, 55:465] = (205, 195, 185)  # Real room photo inside bars
    stripped = mod._strip_black_screenshot_bars(shot)
    assert stripped.shape[0] == 600
    assert 406 <= stripped.shape[1] <= 414

    # Clean full-bleed photo MUST remain untouched
    full = np.full((600, 450, 3), (200, 180, 160), dtype=np.uint8)
    assert mod._strip_black_screenshot_bars(full).shape == (600, 450, 3)

    # 2. Deterministic stomach-hem crop MUST slice off khaki pants (class=6) cleanly
    out_rgb = np.full((864, 576, 3), (242, 244, 247), dtype=np.uint8)
    out_rgb[250:730, 110:466] = (248, 248, 250)  # White shirt
    out_rgb[730:864, 160:416] = (182, 154, 118)  # Khaki pants (must be removed!)

    def _pants_seg(x):
        s = np.zeros(x.shape[:2], dtype=np.uint8)
        s[250:730, 110:466] = 4
        s[730:864, 160:416] = 6
        return s

    cropped = mod._crop_upper_body_stomach_hem(out_rgb, seg_fn=_pants_seg)
    assert cropped.shape[0] <= 732
    assert cropped.shape[0] >= 560
    assert float(np.mean(cropped[-2, 288])) >= 235.0


def test_restore_preserved_regions_locks_face_hands_pants_and_wall_text():
    """Regression for session 965f796a: face, hair, fair hands, black sweatpants & wall sign text MUST stay intact."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_tryon_server", AI_WORKER_DIR / "colab_tryon_server.py")
    assert spec and spec.loader
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as exc:
        assert exc.name in {"torch", "diffusers", "transformers"}
        return

    # Build synthetic girl portrait matching media_1797735432564_4bd932c6.jpg
    orig = np.full((600, 450, 3), (215, 198, 165), dtype=np.uint8)  # Beige wall
    orig[100:260, 310:420] = (20, 20, 22)    # Crisp wall sign board text block
    orig[90:150, 150:260] = (28, 28, 30)     # Hair
    orig[150:240, 160:250] = (235, 205, 180) # Fair face
    orig[250:440, 130:280] = (235, 228, 215) # Original cream sweater
    orig[440:600, 140:270] = (22, 22, 26)    # Original black sweatpants
    orig[430:560, 100:132] = (232, 198, 175) # Left fair hand/wrist
    orig[430:560, 278:310] = (232, 198, 175) # Right fair hand/wrist

    # Simulate corrupted FASHN VTON v1.5 maskless output (965f796a failures!)
    vton = orig.copy()
    vton[100:260, 310:420] = (145, 145, 145) # Garbled wall sign text!
    vton[150:240, 160:250] = (180, 135, 110) # Altered face!
    vton[250:590, 125:285] = (248, 248, 250) # White shirt dragged over black sweatpants!
    vton[430:560, 100:132] = (95, 62, 48)    # Darkened left hand!
    vton[430:560, 278:310] = (95, 62, 48)    # Darkened right hand!

    seg_orig = np.zeros((600, 450), dtype=np.uint8)
    seg_orig[90:150, 150:260] = 2
    seg_orig[150:240, 160:250] = 11
    seg_orig[250:440, 130:280] = 4
    seg_orig[440:600, 140:270] = 6
    seg_orig[430:560, 100:132] = 14
    seg_orig[430:560, 278:310] = 15

    seg_vton = seg_orig.copy()
    seg_vton[250:590, 125:285] = 4  # VTON claims shirt extends all the way down over pants!

    calls = {"n": 0}
    def _mock_seg(_img):
        calls["n"] += 1
        return seg_orig if calls["n"] == 1 else seg_vton

    fixed = mod._restore_preserved_regions(orig, vton, category="upper_body", seg_fn=_mock_seg)
    assert np.allclose(fixed[195, 205], (235, 205, 180), atol=2)  # Exact fair face preserved!
    assert np.allclose(fixed[120, 205], (28, 28, 30), atol=2)     # Exact hair preserved!
    assert np.allclose(fixed[180, 365], (20, 20, 22), atol=2)     # Exact crisp wall sign text preserved!
    assert np.allclose(fixed[520, 205], (22, 22, 26), atol=2)     # Original black sweatpants preserved (no dress!)!
    assert np.allclose(fixed[520, 116], (232, 198, 175), atol=2)  # Left fair hand preserved!
    assert np.allclose(fixed[520, 294], (232, 198, 175), atol=2)  # Right fair hand preserved!
    assert np.allclose(fixed[340, 205], (248, 248, 250), atol=2)  # NEW white shirt kept cleanly on chest!
