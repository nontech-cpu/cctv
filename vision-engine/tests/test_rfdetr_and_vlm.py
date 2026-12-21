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
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "On Phone"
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
    assert analyzer.last_overlay_persons[0]["activity_tag"] != "On Phone"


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


def test_botsort_reid_prevents_crossing_id_swap():
    """Verify BoT-SORT + Appearance-Gated Re-ID prevents ID swap across heavy overlap + occlusion crossing."""
    import supervision as sv
    from app.tracker_logic import _ByteTrackWrapper

    tracker = _ByteTrackWrapper(frame_rate=10)
    assert tracker.tracker_backend == "botsort_reid"

    def _draw_scene(box_a: tuple[int, int, int, int] | None, box_b: tuple[int, int, int, int] | None) -> np.ndarray:
        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        # Draw Person A (bright red shirt + charcoal pants) first, then Person B (bright blue shirt + khaki pants)
        if box_a is not None:
            x1, y1, x2, y2 = box_a
            mid = y1 + int((y2 - y1) * 0.55)
            frame[y1:mid, x1:x2] = (30, 30, 225)     # BGR bright red torso
            frame[mid:y2, x1:x2] = (45, 45, 50)      # BGR dark trousers
        if box_b is not None:
            x1, y1, x2, y2 = box_b
            mid = y1 + int((y2 - y1) * 0.55)
            frame[y1:mid, x1:x2] = (230, 90, 25)     # BGR bright blue torso
            frame[mid:y2, x1:x2] = (145, 190, 210)   # BGR khaki trousers
        return frame

    def _step(boxes: list[tuple[int, int, int, int]], frame: np.ndarray) -> dict[tuple[int, int, int, int], int]:
        xyxy = np.array(boxes, dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.full((len(boxes),), 0.92, dtype=np.float32),
            class_id=np.zeros((len(boxes),), dtype=int),
        )
        out = tracker.update_with_detections(dets, frame_bgr=frame)
        assigned: dict[tuple[int, int, int, int], int] = {}
        for b in boxes:
            best_tid = -1
            best_d = 1e9
            bcx = (b[0] + b[2]) * 0.5
            for idx in range(len(out)):
                ocx = float(out.xyxy[idx][0] + out.xyxy[idx][2]) * 0.5
                d = abs(bcx - ocx)
                if d < best_d:
                    best_d = d
                    best_tid = int(out.tracker_id[idx])
            assigned[b] = best_tid
        return assigned

    # Phase 1: Establish clean tracks before crossing (A on left moving right, B on right moving left)
    a1, b1 = (120, 120, 210, 360), (430, 120, 520, 360)
    res1 = _step([a1, b1], _draw_scene(a1, b1))
    tid_a, tid_b = res1[a1], res1[b1]
    assert tid_a > 0 and tid_b > 0 and tid_a != tid_b

    for ax, bx in [(170, 380), (220, 330)]:
        ba, bb = (ax, 120, ax + 90, 360), (bx, 120, bx + 90, 360)
        res = _step([ba, bb], _draw_scene(ba, bb))
        assert res[ba] == tid_a and res[bb] == tid_b

    # Phase 2: Heavy crossing overlap (~80% IoU) + full single-frame occlusion of Person A behind Person B
    ba_cross, bb_cross = (270, 120, 360, 360), (280, 120, 370, 360)
    _step([ba_cross, bb_cross], _draw_scene(ba_cross, bb_cross))

    bb_occ = (255, 120, 345, 360)
    res_occ = _step([bb_occ], _draw_scene(None, bb_occ))
    assert res_occ[bb_occ] == tid_b  # Person A's track must NOT steal Person B's box during occlusion

    # Phase 3: Re-emerge on opposite sides (A is now on RIGHT, B is now on LEFT)
    ba_after1, bb_after1 = (340, 120, 430, 360), (200, 120, 290, 360)
    res_after1 = _step([ba_after1, bb_after1], _draw_scene(ba_after1, bb_after1))
    assert res_after1[ba_after1] == tid_a, f"ID SWAP! Person A got {res_after1[ba_after1]} instead of {tid_a}"
    assert res_after1[bb_after1] == tid_b, f"ID SWAP! Person B got {res_after1[bb_after1]} instead of {tid_b}"

    ba_after2, bb_after2 = (395, 120, 485, 360), (145, 120, 235, 360)
    res_after2 = _step([ba_after2, bb_after2], _draw_scene(ba_after2, bb_after2))
    assert res_after2[ba_after2] == tid_a
    assert res_after2[bb_after2] == tid_b


def test_botsort_reid_encoder_and_frameless_fallback():
    """Verify _AppearanceEncoder works cleanly with model_cache_dir and frameless process_frame stays compatible."""
    from app.tracker_logic import _AppearanceEncoder

    enc = _AppearanceEncoder(model_cache_dir=VISION_DIR / "models")
    img = np.full((480, 640, 3), 160, dtype=np.uint8)
    img[100:260, 200:300] = (20, 180, 40)
    feats = enc(img, np.array([[250.0, 220.0, 100.0, 240.0, 0.0]], dtype=np.float32))
    assert len(feats) == 1 and feats[0] is not None
    assert abs(float(np.linalg.norm(feats[0])) - 1.0) < 1e-3
    # Dimension is either 304 (OSNet-AIN 256 + HSV 48) or 48 (HSV fallback)
    assert feats[0].shape[0] in (48, 304)


def test_rfdetr_laptop_035_retained_and_suppresses_screen_phone_ghost():
    """Verify Mitali's real RF-DETR laptop (conf=0.35) is kept and blocks low-conf screen phone ghosts."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    thresholds = DynamicThresholds(enable_vlm_activity=False)
    det_res = _CompatResult(
        _CompatBoxes(
            xyxy=np.array(
                [
                    [332, 153, 408, 276],  # Person (Mitali)
                    [298, 214, 353, 255],  # Open laptop (conf=0.35, exact screenshot value!)
                    [296, 199, 321, 212],  # Weak phone ghost inside laptop screen (conf=0.25)
                ],
                dtype=np.float32,
            ),
            conf=np.array([0.82, 0.35, 0.25], dtype=np.float32),
            cls=np.array([0.0, 63.0, 67.0], dtype=np.float32),
        )
    )
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=None,
        detect_result=det_res,
        thresholds=thresholds,
        now=10.0,
    )
    assert any(o.get("category") == "laptop" for o in analyzer.last_overlay_objects)
    assert not any(o.get("category") == "phone" and o.get("state") == "in_hand" for o in analyzer.last_overlay_objects)


def test_vlm_chin_rest_at_laptop_does_not_fake_using_phone():
    """Verify single noisy VLM 'Using Phone' verdict with pose+laptop & no phone box does NOT flip on_phone."""

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)
            self.id = None

        def __len__(self):
            return len(self.conf._arr)

    class _FakeKeypoints:
        def __init__(self, data):
            self.data = _FakeTensor(data)

    class _FakePoseResult:
        def __init__(self, xyxy, kps):
            self.boxes = _FakeBoxes(xyxy, np.array([0.92], dtype=np.float32), np.array([0.0], dtype=np.float32))
            self.keypoints = _FakeKeypoints(kps)
            self.obb = None
            self.masks = None
            self.orig_shape = (480, 640)
            self.names = {0: "person"}

    # Seated person facing open laptop: left wrist resting on laptop keyboard, right wrist under chin
    kps = np.zeros((1, 17, 3), dtype=np.float32)
    kps[0, 0] = [380, 195, 0.90]   # nose
    kps[0, 1] = [372, 185, 0.85]   # l_eye
    kps[0, 2] = [388, 185, 0.85]   # r_eye
    kps[0, 3] = [362, 192, 0.70]   # l_ear
    kps[0, 4] = [398, 192, 0.70]   # r_ear
    kps[0, 5] = [350, 232, 0.95]   # l_shoulder
    kps[0, 6] = [405, 232, 0.95]   # r_shoulder
    kps[0, 7] = [330, 285, 0.90]   # l_elbow
    kps[0, 8] = [410, 278, 0.90]   # r_elbow
    kps[0, 9] = [325, 255, 0.90]   # l_wrist (on laptop keyboard!)
    kps[0, 10] = [378, 212, 0.90]  # r_wrist (resting under chin!)
    kps[0, 11] = [360, 315, 0.80]  # l_hip
    kps[0, 12] = [402, 315, 0.80]  # r_hip

    pose_res = _FakePoseResult(np.array([[325, 165, 425, 340]], dtype=np.float32), kps)
    det_res = _CompatResult(
        _CompatBoxes(
            xyxy=np.array([[325, 165, 425, 340], [295, 230, 355, 280]], dtype=np.float32),
            conf=np.array([0.85, 0.35], dtype=np.float32),
            cls=np.array([0.0, 63.0], dtype=np.float32),
        )
    )
    analyzer = CameraZoneAnalyzer(camera_id=1)
    thresholds = DynamicThresholds(enable_vlm_activity=True, vlm_ttl_seconds=12.0, vlm_min_confidence=0.55)

    # Tick 1: Establish track
    analyzer.process_frame(frame_shape=(480, 640), pose_result=pose_res, detect_result=det_res, thresholds=thresholds, now=100.0)
    tid = int(analyzer.last_overlay_persons[0]["tid"])

    # Tick 2: Single noisy VLM "Using Phone" (0.76) -> must NOT flip on_phone=True or add phone_seconds!
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=pose_res,
        detect_result=det_res,
        thresholds=thresholds,
        now=101.0,
        vlm_activities={tid: {"activity": "Using Phone", "confidence": 0.76, "updated_at": 100.8}},
    )
    assert analyzer.last_overlay_persons[0]["on_phone"] is False
    assert analyzer.last_overlay_persons[0]["phone_seconds"] == 0.0
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "Laptop Work"

    # Tick 3: VLM "Working on Laptop" normalizes cleanly to canonical "Laptop Work"
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=pose_res,
        detect_result=det_res,
        thresholds=thresholds,
        now=103.0,
        vlm_activities={tid: {"activity": "Working on Laptop", "confidence": 0.88, "updated_at": 102.8}},
    )
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "Laptop Work"
    assert analyzer.last_overlay_persons[0]["on_phone"] is False

    # Tick 4 & 5: Two DISTINCT consecutive high-conf (>= 0.80) VLM phone verdicts DO override to On Phone
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=pose_res,
        detect_result=det_res,
        thresholds=thresholds,
        now=105.0,
        vlm_activities={tid: {"activity": "Using Phone", "confidence": 0.86, "updated_at": 104.8}},
    )
    assert analyzer.last_overlay_persons[0]["on_phone"] is False  # 1st verdict alone blocked
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=pose_res,
        detect_result=det_res,
        thresholds=thresholds,
        now=108.0,
        vlm_activities={tid: {"activity": "Using Phone", "confidence": 0.88, "updated_at": 107.8}},
    )
    assert analyzer.last_overlay_persons[0]["on_phone"] is True
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "On Phone"


def test_open_vocab_vlm_activity_passes_through_without_whitelist():
    """Verify arbitrary open-vocabulary VLM actions (e.g. 'Drinking Tea', 'Fixing Glasses') render with no whitelist."""
    from app.vlm_activity import clean_open_vocab_activity, parse_vlm_activity_json

    assert clean_open_vocab_activity("drinking tea") == "Drinking Tea"
    assert clean_open_vocab_activity("fixing glasses") == "Fixing Glasses"
    assert clean_open_vocab_activity("typing on laptop") == "Laptop Work"

    parsed = parse_vlm_activity_json(
        '{"activity": "Drinking Tea", "using_phone": false, "detail": "holding ceramic mug", "confidence": 0.89, "desk_clutter_clothes": false}'
    )
    assert parsed is not None
    assert parsed["open_activity"] == "Drinking Tea"
    assert parsed["using_phone"] is False

    analyzer = CameraZoneAnalyzer(camera_id=1)
    thresholds = DynamicThresholds(enable_vlm_activity=True, vlm_ttl_seconds=12.0, vlm_min_confidence=0.55)
    det_res = _CompatResult(
        _CompatBoxes(
            xyxy=np.array([[180, 120, 360, 420]], dtype=np.float32),
            conf=np.array([0.92], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
        )
    )
    analyzer.process_frame(frame_shape=(480, 640), pose_result=None, detect_result=det_res, thresholds=thresholds, now=10.0)
    tid = int(analyzer.last_overlay_persons[0]["tid"])
    analyzer.process_frame(
        frame_shape=(480, 640),
        pose_result=None,
        detect_result=det_res,
        thresholds=thresholds,
        now=11.0,
        vlm_activities={tid: {**parsed, "updated_at": 10.8}},
    )
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "Drinking Tea"
    assert analyzer.last_overlay_persons[0]["on_phone"] is False

    canvas = np.full((480, 640, 3), 200, dtype=np.uint8)
    analyzer.render_overlay_on_frame(canvas, show_object_boxes=False)
    assert any("Drinking Tea" in lbl for lbl, _ in analyzer.last_placed_person_pills)


def test_vlm_status_reports_missing_when_not_cached(tmp_path):
    """Verify VLMActivityEngine.get_status reports 'missing' honestly when local IR is not downloaded yet."""
    eng = VLMActivityEngine(model_cache_dir=tmp_path)
    st = eng.get_status(VLMConfig(enabled=True, backend="openvino_local"))
    assert st["state"] == "missing"
    assert "setup_local_vlm.bat" in st["detail"]



