"""Targeted unit & integration tests for Industry-Standard Hybrid CCTV: RF-DETR + Async VLM Activity Engine."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.rfdetr_adapter import (  # noqa: E402
    COCO91_TO_YOLO80,
    RFDETRDetector,
    _CompatBoxes,
    _CompatResult,
    is_rfdetr_model_name,
    map_coco91_to_yolo80,
)
from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds, ZoneConfig  # noqa: E402
from app.vlm_activity import (  # noqa: E402
    VLMActivityEngine,
    VLMConfig,
    extract_person_context_crop,
    normalize_vlm_activity,
    parse_vlm_activity_json,
)


def test_rfdetr_coco91_to_yolo80_mapping_and_compat_result():
    """Verify exact sparse COCO-91 -> contiguous YOLO-80 translation for all key CCTV classes."""
    assert len(COCO91_TO_YOLO80) == 80
    assert is_rfdetr_model_name("rfdetr-small") is True
    assert is_rfdetr_model_name("rfdetr-nano") is True
    assert is_rfdetr_model_name("rfdetr-medium") is True
    assert is_rfdetr_model_name("yolo11m") is False

    # Key CCTV classes: person(1->0), bottle(44->39), cup(47->41), chair(62->56), tv(72->62), laptop(73->63), cell phone(77->67)
    mapped = map_coco91_to_yolo80(np.array([1, 27, 31, 44, 47, 62, 72, 73, 74, 76, 77, 84, 999]))
    assert mapped.tolist() == [0, 24, 26, 39, 41, 56, 62, 63, 64, 66, 67, 73, -1]

    res = _CompatResult(
        _CompatBoxes(
            xyxy=np.array([[100, 120, 260, 420], [180, 260, 220, 300]], dtype=np.float32),
            conf=np.array([0.92, 0.78], dtype=np.float32),
            cls=np.array([0.0, 67.0], dtype=np.float32),
        )
    )
    assert len(res.boxes) == 2
    assert res.boxes.xyxy.cpu().numpy().shape == (2, 4)
    sv_det = res.to_sv_detections()
    assert len(sv_det) == 2
    assert sv_det.class_id.tolist() == [0, 67]


def test_vlm_json_parser_normalization_and_context_crop():
    """Verify VLM parser handles markdown fences, noisy text, canonical activities & desk clutter flag."""
    fenced = '```json\n{"activity": "holding smartphone in front of laptop", "detail": "scrolling phone", "confidence": 0.91, "desk_clutter_clothes": true}\n```'
    p1 = parse_vlm_activity_json(fenced)
    assert p1 is not None
    assert p1["activity"] == "Using Phone"
    assert p1["confidence"] == 0.91
    assert p1["desk_clutter_clothes"] is True

    prose = 'Looking closely: {"activity": "speaking with coworker", "detail": "chatting at desk", "confidence": 0.84, "desk_clutter_clothes": false}'
    p2 = parse_vlm_activity_json(prose)
    assert p2 is not None
    assert p2["activity"] == "Talking"
    assert p2["desk_clutter_clothes"] is False

    assert normalize_vlm_activity("typing on computer screen") == "Working on Laptop"
    assert normalize_vlm_activity("phone call at ear") == "On Phone Call"
    assert normalize_vlm_activity("drinking coffee") == "Eating / Drinking"
    assert normalize_vlm_activity("reading notebook") == "Reading / Writing"

    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    crop = extract_person_context_crop(frame, (0.3, 0.2, 0.5, 0.7), max_dim=384)
    assert crop is not None
    assert max(crop.shape[:2]) <= 384
    assert crop.shape[2] == 3


def test_vlm_openai_compatible_backend_roundtrip(tmp_path):
    """Verify OpenAI-compatible VLM client works seamlessly against a local/Ollama/cloud JSON endpoint."""
    received: dict = {}

    class _MockVLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received.update(body)
            resp = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "activity": "Using Phone",
                                        "detail": "looking at phone in front of open laptop",
                                        "confidence": 0.94,
                                        "desk_clutter_clothes": False,
                                    }
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _MockVLMHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        eng = VLMActivityEngine(model_cache_dir=tmp_path)
        cfg = VLMConfig(
            enabled=True,
            backend="openai_compatible",
            model_id="qwen2.5vl:3b",
            api_base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="test-key",
        )
        crop = np.full((256, 256, 3), 140, dtype=np.uint8)
        out = eng.classify_person_crop(crop, cfg)
        assert out is not None
        assert out["activity"] == "Using Phone"
        assert out["confidence"] == 0.94
        assert received.get("model") == "qwen2.5vl:3b"
    finally:
        srv.shutdown()


def test_tracker_fusion_rfdetr_compat_and_vlm_semantic_override():
    """Verify RF-DETR _CompatResult feeds tracker cleanly & VLM overrides laptop/phone confusion + adds clutter."""
    desk_zone = ZoneConfig(
        id=1,
        camera_id=1,
        name="Desk 1",
        zone_type="desk",
        points=[[0.15, 0.15], [0.85, 0.15], [0.85, 0.90], [0.15, 0.90]],
    )
    analyzer = CameraZoneAnalyzer(camera_id=1)
    analyzer.zones = [desk_zone]
    thresholds = DynamicThresholds(
        enable_vlm_activity=True,
        vlm_ttl_seconds=12.0,
        vlm_min_confidence=0.55,
    )

    # RF-DETR detects person (0) + open laptop (63) right on the desk
    det_res = _CompatResult(
        _CompatBoxes(
            xyxy=np.array([[180, 120, 440, 440], [210, 290, 390, 410]], dtype=np.float32),
            conf=np.array([0.93, 0.89], dtype=np.float32),
            cls=np.array([0.0, 63.0], dtype=np.float32),
        )
    )

    # Tick 1 without VLM: establishes ByteTrack track_id
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=None,
        detect_result=det_res,
        thresholds=thresholds,
        now=100.0,
    )
    assert len(analyzer.last_overlay_persons) == 1
    tid = int(analyzer.last_overlay_persons[0]["tid"])

    # Tick 2 with fresh VLM verdict ("Using Phone" in front of open laptop + desk_clutter_clothes=True)
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=None,
        detect_result=det_res,
        thresholds=thresholds,
        now=102.0,
        vlm_activities={
            tid: {
                "activity": "Using Phone",
                "detail": "holding phone in front of open laptop",
                "confidence": 0.91,
                "desk_clutter_clothes": True,
                "updated_at": 101.5,
            }
        },
    )
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "Using Phone"
    assert any("VLM" in str(c.get("label", "")) for c in analyzer.last_clutter_boxes)

    # Tick 3 with expired VLM verdict (age > 12s): cleanly reverts without getting stuck
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=None,
        detect_result=det_res,
        thresholds=thresholds,
        now=120.0,
        vlm_activities={
            tid: {
                "activity": "Using Phone",
                "confidence": 0.91,
                "updated_at": 101.5,
            }
        },
    )
    assert analyzer.last_overlay_persons[0]["activity_tag"] != "Using Phone"


def test_rfdetr_small_live_openvino_smoke():
    """Live smoke-test of RF-DETR Small (OpenVINO IR export + real inference on synthetic office scene)."""
    models_dir = VISION_DIR / "models"
    det = RFDETRDetector(
        variant="rfdetr-small",
        model_cache_dir=models_dir,
        backend="openvino",
        device="cpu",
        threads=4,
    )
    img = np.full((480, 640, 3), 180, dtype=np.uint8)
    out = det.predict(img, conf=0.35)
    assert isinstance(out, list) and len(out) == 1
    sv_det = out[0].to_sv_detections()
    assert sv_det.xyxy.shape[1] == 4
