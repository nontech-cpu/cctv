"""Tests for Mitali/Pari phone-vs-laptop disambiguation, 2-of-3 ROI vote, and adaptive VLM TTL."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

VISION_ROOT = Path(__file__).resolve().parents[1]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        import torch

        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.id = None

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, data):
        import torch

        self.data = torch.tensor(data, dtype=torch.float32)


class _FakePoseResult:
    def __init__(self, boxes, kps, orig_shape=(720, 1280)):
        self.boxes = boxes
        self.keypoints = kps
        self.names = {0: "person"}
        self.masks = None
        self.orig_shape = orig_shape


class _FakeDetResult:
    def __init__(self, xyxy, conf, cls, orig_shape=(720, 1280)):
        self.boxes = _FakeBoxes(xyxy, conf, cls)
        self.names = {0: "person", 63: "laptop", 67: "cell phone"}
        self.masks = None
        self.orig_shape = orig_shape


def _mitali_cupped_phone_kps(w=1280, h=720):
    """Geometry matching media_1797841452559_0372f817.jpg: both hands cupped holding phone, head looking down."""
    kp = np.zeros((17, 3), dtype=np.float32)
    # Head pitched down toward hands
    kp[0] = [0.71 * w, 0.42 * h, 0.90]   # nose
    kp[1] = [0.70 * w, 0.39 * h, 0.85]   # l_eye
    kp[2] = [0.72 * w, 0.39 * h, 0.85]   # r_eye
    kp[3] = [0.68 * w, 0.38 * h, 0.80]   # l_ear
    kp[4] = [0.74 * w, 0.38 * h, 0.80]   # r_ear
    # Shoulders
    kp[5] = [0.66 * w, 0.46 * h, 0.95]   # l_sh
    kp[6] = [0.77 * w, 0.46 * h, 0.95]   # r_sh
    # Elbows low, forearms lifted UP toward cupped phone
    kp[7] = [0.64 * w, 0.59 * h, 0.90]   # l_el
    kp[8] = [0.76 * w, 0.59 * h, 0.90]   # r_el
    kp[9] = [0.69 * w, 0.52 * h, 0.92]   # l_wrist (converged + lifted)
    kp[10] = [0.72 * w, 0.52 * h, 0.92]  # r_wrist (converged + lifted)
    # Hips
    kp[11] = [0.67 * w, 0.67 * h, 0.90]
    kp[12] = [0.75 * w, 0.67 * h, 0.90]
    return kp


def test_cupped_phone_near_laptop_prioritizes_scan_and_votes_on_phone():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    th = DynamicThresholds(enable_vlm_activity=True, vlm_ttl_seconds=12.0, phone_confidence=0.20)
    kp = _mitali_cupped_phone_kps()
    p_box = [0.62 * 1280, 0.34 * 720, 0.81 * 1280, 0.72 * 720]
    # Open laptop sitting beside her left side (should NOT hijack her cupped phone hands!)
    lap_box = [0.53 * 1280, 0.47 * 720, 0.64 * 1280, 0.62 * 720]
    # Weak phone detection right between her cupped hands (conf=0.28)
    phone_norm = (0.685, 0.495, 0.725, 0.545, 0.28)

    pose_res = _FakePoseResult(_FakeBoxes([p_box], [0.92], [0]), _FakeKeypoints([kp]))
    det_no_phone = _FakeDetResult([lap_box, p_box], [0.78, 0.90], [63, 0])

    # Frame 1 without phone box: laptop MUST NOT hijack her cupped lifted hands, AND scan priority is True!
    analyzer.process_frame((720, 1280), pose_res, det_no_phone, th, now=1.0)
    assert len(analyzer.last_overlay_persons) == 1
    p1 = analyzer.last_overlay_persons[0]
    assert p1["laptop_attached"] is False
    assert p1["phone_scan_priority"] is True

    # Frame 2 with 1st weak wrist-ROI phone hit (0.28): awaits 2-of-3 vote (no 1-frame phantom!)
    analyzer.process_frame(
        (720, 1280),
        pose_res,
        det_no_phone,
        th,
        now=2.0,
        extra_phone_boxes=[phone_norm],
    )
    assert analyzer.last_overlay_persons[0]["on_phone"] is False

    # Frame 3 with 2nd nearby hit (0.28): 2-of-3 vote CONFIRMS On Phone cleanly!
    analyzer.process_frame(
        (720, 1280),
        pose_res,
        det_no_phone,
        th,
        now=2.8,
        extra_phone_boxes=[phone_norm],
    )
    p3 = analyzer.last_overlay_persons[0]
    assert p3["on_phone"] is True
    assert p3["activity_tag"] == "On Phone"
    assert p3["phone_evidence"] == "box_in_hand"
    assert "phone box" in p3["activity_reason"]


def test_adaptive_vlm_ttl_keeps_verdict_alive_for_slow_cpu_round_robin():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    th = DynamicThresholds(enable_vlm_activity=True, vlm_ttl_seconds=12.0, vlm_min_confidence=0.55)
    kp = _mitali_cupped_phone_kps()
    p_box = [0.62 * 1280, 0.34 * 720, 0.81 * 1280, 0.72 * 720]
    pose_res = _FakePoseResult(_FakeBoxes([p_box], [0.92], [0]), _FakeKeypoints([kp]))
    det_res = _FakeDetResult([p_box], [0.90], [0])

    # Establish track
    analyzer.process_frame((720, 1280), pose_res, det_res, th, now=1.0)
    tid = analyzer.last_overlay_persons[0]["tid"]

    # VLM verdict is 22s old (> default 12s TTL), BUT avg_vlm_infer_seconds=18s -> adaptive TTL >= 28.8s!
    vlm_map = {
        tid: {
            "activity": "Using Phone",
            "open_activity": "On Phone",
            "using_phone": True,
            "confidence": 0.86,
            "updated_at": 10.0,
        }
    }
    analyzer.process_frame(
        (720, 1280),
        pose_res,
        det_res,
        th,
        now=32.0,
        vlm_activities=vlm_map,
        vlm_avg_infer_seconds=18.0,
    )
    p = analyzer.last_overlay_persons[0]
    assert p["on_phone"] is True
    assert p["activity_tag"] == "On Phone"
    assert p["phone_evidence"] == "vlm"
    assert "VLM: On Phone" in p["activity_reason"]


def test_clip_fast_tight_crop_has_no_neighbor_distraction():
    """Tight clip_fast crop avoids neighboring desk clutter/coworkers while spotlight preserves wide VLM crop."""
    from app.vlm_activity import _CLIP_PROMPT_GROUPS, CLIP_PROMPT_VERSION, extract_person_context_crop

    assert CLIP_PROMPT_VERSION >= 2
    assert all(lbl != "Talking" for lbl, _ in _CLIP_PROMPT_GROUPS)
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    tight = extract_person_context_crop(
        frame,
        (0.45, 0.25, 0.60, 0.70),
        max_dim=384,
        spotlight=False,
        pad_x_ratio=0.06,
        pad_y_top=0.06,
        pad_y_bottom=0.08,
    )
    wide = extract_person_context_crop(frame, (0.45, 0.25, 0.60, 0.70), max_dim=512, spotlight=True)
    assert tight is not None and wide is not None
    assert tight.shape[1] < wide.shape[1]
