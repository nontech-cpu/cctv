"""Tests for VLM visual target spotlight, desk conversation Talking detection, and side-view gating."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_ROOT = Path(__file__).resolve().parents[1]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from app.action_classifier import ActionSequenceClassifier
from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds
from app.vlm_activity import VLM_ACTIVITY_PROMPT, extract_person_context_crop


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        import torch

        self.xyxy = torch.tensor(np.asarray(xyxy, dtype=np.float32))
        self.conf = torch.tensor(np.asarray(conf, dtype=np.float32))
        self.cls = torch.tensor(np.asarray(cls, dtype=np.float32))
        self.id = None

    def __len__(self):
        return len(self.xyxy)


class _FakeKeypoints:
    def __init__(self, data):
        import torch

        self.data = torch.tensor(np.asarray(data, dtype=np.float32))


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


def _desk_worker_kps(cx_n: float, cy_n: float, head_dx: float, w=1280, h=720):
    kp = np.zeros((17, 3), dtype=np.float32)
    # Ears symmetric around cx_n, nose offset by head_dx
    kp[0] = [(cx_n + head_dx) * w, (cy_n - 0.12) * h, 0.90]
    kp[1] = [(cx_n + head_dx - 0.01) * w, (cy_n - 0.14) * h, 0.85]
    kp[2] = [(cx_n + head_dx + 0.01) * w, (cy_n - 0.14) * h, 0.85]
    kp[3] = [(cx_n - 0.025) * w, (cy_n - 0.13) * h, 0.85]
    kp[4] = [(cx_n + 0.025) * w, (cy_n - 0.13) * h, 0.85]
    # Shoulders & hips
    kp[5] = [(cx_n - 0.05) * w, cy_n * h, 0.95]
    kp[6] = [(cx_n + 0.05) * w, cy_n * h, 0.95]
    kp[7] = [(cx_n - 0.06) * w, (cy_n + 0.10) * h, 0.85]
    kp[8] = [(cx_n + 0.06) * w, (cy_n + 0.10) * h, 0.85]
    # Hands near desk height
    kp[9] = [(cx_n - 0.04) * w, (cy_n + 0.14) * h, 0.90]
    kp[10] = [(cx_n + 0.04) * w, (cy_n + 0.14) * h, 0.90]
    kp[11] = [(cx_n - 0.04) * w, (cy_n + 0.22) * h, 0.90]
    kp[12] = [(cx_n + 0.04) * w, (cy_n + 0.22) * h, 0.90]
    return kp


def test_vlm_spotlight_highlights_target_and_dims_neighbors():
    assert "cyan" in VLM_ACTIVITY_PROMPT.lower()
    frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
    crop = extract_person_context_crop(frame, (0.35, 0.25, 0.55, 0.75), max_dim=512, spotlight=True)
    assert crop is not None
    # Outer neighbor margins must be dimmed darker than the inside center (~200 vs ~156)
    center_brightness = float(np.mean(crop[crop.shape[0] // 2, crop.shape[1] // 2]))
    edge_brightness = float(np.mean(crop[crop.shape[0] // 2, 4]))
    assert center_brightness > edge_brightness + 25.0


def test_desk_workers_turned_toward_each_other_switch_to_talking():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    th = DynamicThresholds(enable_vlm_activity=False)

    # Left person at x=0.32 facing RIGHT (+0.02), right person at x=0.48 facing LEFT (-0.02), both have laptops!
    kpa = _desk_worker_kps(0.32, 0.45, +0.022)
    kpb = _desk_worker_kps(0.48, 0.45, -0.022)
    box_a = [0.24 * 1280, 0.28 * 720, 0.40 * 1280, 0.72 * 720]
    box_b = [0.40 * 1280, 0.28 * 720, 0.56 * 1280, 0.72 * 720]
    lap_a = [0.26 * 1280, 0.54 * 720, 0.37 * 1280, 0.65 * 720]
    lap_b = [0.43 * 1280, 0.54 * 720, 0.54 * 1280, 0.65 * 720]

    pose_res = _FakePoseResult(_FakeBoxes([box_a, box_b], [0.92, 0.92], [0, 0]), _FakeKeypoints([kpa, kpb]))
    det_res = _FakeDetResult([box_a, box_b, lap_a, lap_b], [0.9, 0.9, 0.85, 0.85], [0, 0, 63, 63])

    analyzer.process_frame((720, 1280), pose_res, det_res, th, now=1.0)
    # After 1.8s of mutual head turn, both MUST transition to Talking instead of staying stuck on Laptop Work
    analyzer.process_frame((720, 1280), pose_res, det_res, th, now=2.8)

    tags = [p["activity_tag"] for p in analyzer.last_overlay_persons]
    assert tags == ["Talking", "Talking"]


def test_side_view_occluded_wrist_not_force_locked_to_laptop():
    clf = ActionSequenceClassifier(auto_bootstrap=True)
    # Side-view person at x=0.50 turned AWAY (leftward -0.02) from a laptop sitting at x=0.56, with 1 wrist hidden in lap
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[0] = [0.46, 0.32, 0.85]  # nose left
    kp[3] = [0.50, 0.31, 0.80]  # left ear visible
    kp[4] = [0.50, 0.31, 0.05]  # right ear hidden -> side profile
    kp[5] = [0.47, 0.45, 0.92]
    kp[6] = [0.53, 0.45, 0.92]
    kp[7] = [0.46, 0.57, 0.85]
    kp[9] = [0.45, 0.65, 0.80]  # left wrist resting away from laptop
    kp[10] = [0.52, 0.68, 0.05] # right wrist occluded
    kp[11] = [0.47, 0.70, 0.90]
    kp[12] = [0.53, 0.70, 0.90]

    seq = np.stack([kp] * 8, axis=0)
    res = clf.classify_sequence(seq, laptop_boxes_norm=[(0.54, 0.52, 0.66, 0.64)])
    assert res.activity_tag != "Laptop Work"


def test_office_mode_suppresses_calling_waiter_and_unassigned_calls():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    th = DynamicThresholds(
        enable_vlm_activity=False,
        enable_waiter_call_alerts=False,
        hand_raise_hold_seconds=0.5,
    )
    kp = _desk_worker_kps(0.45, 0.50, 0.0)
    # Raise one wrist clearly above head
    kp[9] = [0.40 * 1280, 0.15 * 720, 0.95]
    kp[7] = [0.41 * 1280, 0.32 * 720, 0.95]
    p_box = [0.36 * 1280, 0.14 * 720, 0.54 * 1280, 0.74 * 720]
    pose_res = _FakePoseResult(_FakeBoxes([p_box], [0.92], [0]), _FakeKeypoints([kp]))
    det_res = _FakeDetResult([p_box], [0.92], [0])

    analyzer.process_frame((720, 1280), pose_res, det_res, th, now=1.0)
    analyzer.process_frame((720, 1280), pose_res, det_res, th, now=2.5)
    assert analyzer.last_unassigned_calls == []
    p = analyzer.last_overlay_persons[0]
    assert p["action_is_call"] is False
    assert "Calling Waiter" not in p["activity_tag"]
    assert "Calling Waiter" not in p["action_label"]


def test_eating_props_fork_spoon_triggers_eating_activity():
    """Cutlery/food (e.g. COCO spoon 44 / fork 42) trigger Eating/Drinking on person without polluting table dishware cleanup."""
    from app.tracker_logic import ZoneConfig

    analyzer = CameraZoneAnalyzer(camera_id=1)
    desk = ZoneConfig(
        id=1,
        camera_id=1,
        name="Lunch Table",
        zone_type="table",
        points=[[0.30, 0.30], [0.75, 0.30], [0.75, 0.85], [0.30, 0.85]],
    )
    analyzer.update_zones([desk])
    th = DynamicThresholds(
        enable_vlm_activity=False,
        enable_waiter_call_alerts=False,
        object_confidence=0.30,
    )
    kp = _desk_worker_kps(0.50, 0.50, 0.0)
    # Move wrists over a lunch spoon on the table
    kp[9] = [0.47 * 1280, 0.56 * 720, 0.95]
    kp[10] = [0.51 * 1280, 0.56 * 720, 0.95]
    p_box = [0.40 * 1280, 0.20 * 720, 0.60 * 1280, 0.78 * 720]
    spoon_box = [0.46 * 1280, 0.54 * 720, 0.52 * 1280, 0.60 * 720]
    pose_res = _FakePoseResult(_FakeBoxes([p_box], [0.92], [0]), _FakeKeypoints([kp]))
    # COCO class 44 = spoon (excluded from empty-table cleaning DISHWARE_CLASS_IDS, included in EATING_PROP_CLASS_IDS)
    det_res = _FakeDetResult([p_box, spoon_box], [0.92, 0.55], [0, 44])
    det_res.names[44] = "spoon"

    obs, _ = analyzer.process_frame((720, 1280), pose_res, det_res, th, now=1.0)
    assert analyzer.last_overlay_persons[0]["activity_tag"] == "Eating/Drinking"
    assert obs[0]["dishware_count"] == 0
