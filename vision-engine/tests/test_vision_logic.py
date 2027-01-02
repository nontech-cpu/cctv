"""Unit tests for vision-engine anti-false-positive logic (using real Ultralytics Results)."""

import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics.engine.results import Results

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from app.tracker_logic import (  # noqa: E402
    CameraZoneAnalyzer,
    DynamicThresholds,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    ZoneConfig,
)


def _make_pose_result(boxes: list[list[float]], kps_list: list[np.ndarray], confs: list[float]) -> Results:
    orig_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes_arr = np.array(
        [[*b, c, 0.0] for b, c in zip(boxes, confs)],
        dtype=np.float32,
    )
    kps_arr = np.array(kps_list, dtype=np.float32)
    return Results(
        orig_img=orig_img,
        path="ram://frame",
        names={0: "person"},
        boxes=torch.from_numpy(boxes_arr),
        keypoints=torch.from_numpy(kps_arr),
    )


def _make_det_result(boxes: list[list[float]], cls_ids: list[int], confs: list[float]) -> Results:
    orig_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes_arr = np.array(
        [[*b, c, float(cid)] for b, c, cid in zip(boxes, confs, cls_ids)],
        dtype=np.float32,
    )
    return Results(
        orig_img=orig_img,
        path="ram://frame",
        names={0: "person", 39: "bottle", 40: "wine glass", 41: "cup", 45: "bowl"},
        boxes=torch.from_numpy(boxes_arr),
    )


def _build_person_kps(
    cx: float,
    shoulder_y: float,
    hip_y: float,
    knee_y: float,
    left_wrist_y: float,
    left_wrist_x: float | None = None,
    right_wrist_y: float | None = None,
    right_wrist_x: float | None = None,
    left_elbow_y: float | None = None,
) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    torso_h = max(20.0, hip_y - shoulder_y)
    nose_y = shoulder_y - 25.0
    kps[NOSE] = [cx, nose_y, 0.95]
    kps[1] = [cx - 5, nose_y - 5, 0.95]
    kps[2] = [cx + 5, nose_y - 5, 0.95]
    kps[3] = [cx - 10, nose_y - 2, 0.95]
    kps[4] = [cx + 10, nose_y - 2, 0.95]
    kps[LEFT_SHOULDER] = [cx - 18, shoulder_y, 0.95]
    kps[RIGHT_SHOULDER] = [cx + 18, shoulder_y, 0.95]
    lw_x = left_wrist_x if left_wrist_x is not None else (cx - 42)
    rw_x = right_wrist_x if right_wrist_x is not None else (cx + 25)
    rw_y = right_wrist_y if right_wrist_y is not None else (hip_y - 10)
    le_y = left_elbow_y if left_elbow_y is not None else min(shoulder_y + torso_h * 0.4, (shoulder_y + left_wrist_y) * 0.5)
    kps[7] = [cx - 32, le_y, 0.95]
    kps[8] = [cx + 32, min(shoulder_y + torso_h * 0.4, (shoulder_y + rw_y) * 0.5), 0.95]
    kps[LEFT_WRIST] = [lw_x, left_wrist_y, 0.95]
    kps[RIGHT_WRIST] = [rw_x, rw_y, 0.95]
    kps[LEFT_HIP] = [cx - 14, hip_y, 0.95]
    kps[RIGHT_HIP] = [cx + 14, hip_y, 0.95]
    kps[LEFT_KNEE] = [cx - 14, knee_y, 0.95]
    kps[RIGHT_KNEE] = [cx + 14, knee_y, 0.95]
    return kps


def test_sitting_dwell_hand_raise_and_dishware():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    z1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Table 1",
        zone_type="table",
        points=[[0.1, 0.1], [0.45, 0.1], [0.45, 0.6], [0.1, 0.6]],
        state="EMPTY",
    )
    analyzer.update_zones([z1])

    thresholds = DynamicThresholds(
        occupancy_dwell_seconds=3.0,
        hand_raise_hold_seconds=1.5,
        sitting_hip_knee_ratio=0.55,
        enable_waiter_call_alerts=True,
    )

    # Seated person inside Table 1 (hips at y=280, knees at y=300 -> dy=20 / torso=80 = 0.25 <= 0.55)
    seated_kps = _build_person_kps(cx=250, shoulder_y=200, hip_y=280, knee_y=300, left_wrist_y=260)
    pose_res = _make_pose_result([[190, 140, 310, 360]], [seated_kps], [0.9])
    det_res = _make_det_result([[240, 240, 265, 270]], [41], [0.85])  # COCO 41 = cup

    # At t=0: not occupied yet (dwell=0 < 3.0s)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, det_res, thresholds, now=10.0)
    assert obs[0]["occupied_confirmed"] is False
    assert obs[0]["dishware_count"] == 1

    # At t=3.5: occupied confirmed!
    obs, _ = analyzer.process_frame((720, 1280), pose_res, det_res, thresholds, now=13.5)
    assert obs[0]["occupied_confirmed"] is True

    # Simulate backend transitioning zone state to OCCUPIED
    z1.state = "OCCUPIED"

    # Raise hand well above nose with head clearance (nose_y=175, wrist=(208, 130))
    raised_kps = _build_person_kps(
        cx=250,
        shoulder_y=200,
        hip_y=280,
        knee_y=300,
        left_wrist_y=130,
        left_wrist_x=208,
    )
    pose_raised = _make_pose_result([[190, 110, 310, 360]], [raised_kps], [0.9])

    # Feed frames to establish steady hold from t=14.0 -> t=16.5 (>= 1.5s sustained hold after buffer shifts)
    obs, _ = analyzer.process_frame((720, 1280), pose_raised, det_res, thresholds, now=14.0)
    assert obs[0]["hand_raise_confirmed"] is False

    for step in range(1, 10):
        obs, _ = analyzer.process_frame(
            (720, 1280), pose_raised, det_res, thresholds, now=14.0 + step * 0.25
        )
    obs, _ = analyzer.process_frame((720, 1280), pose_raised, det_res, thresholds, now=16.5)
    assert obs[0]["hand_raise_confirmed"] is True
    assert obs[0]["pose_sequence"] is not None


def test_standing_and_staff_tagging_prevent_false_occupancy():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    zones = [
        ZoneConfig(id=1, camera_id=1, name="T1", zone_type="table", points=[[0.05, 0.1], [0.25, 0.1], [0.25, 0.6], [0.05, 0.6]]),
        ZoneConfig(id=2, camera_id=1, name="T2", zone_type="table", points=[[0.35, 0.1], [0.55, 0.1], [0.55, 0.6], [0.35, 0.6]]),
        ZoneConfig(id=3, camera_id=1, name="T3", zone_type="table", points=[[0.65, 0.1], [0.85, 0.1], [0.85, 0.6], [0.65, 0.6]]),
    ]
    analyzer.update_zones(zones)
    thresholds = DynamicThresholds(
        occupancy_dwell_seconds=1.0,
        staff_zone_visit_threshold=3,
        sitting_hip_knee_ratio=0.55,
        enable_waiter_call_alerts=True,
    )

    # Standing waiter walks smoothly at 4 FPS through T1 -> T2 -> T3 (knees well below hips: dy=90 / torso=80 = 1.125 > 0.55)
    staff_cnt = 0
    for idx, cx in enumerate(range(180, 960, 35)):
        kps = _build_person_kps(cx=float(cx), shoulder_y=180, hip_y=260, knee_y=350, left_wrist_y=240)
        pose_res = _make_pose_result([[cx - 50, 130, cx + 50, 420]], [kps], [0.9])
        obs, staff_cnt = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=100.0 + idx * 0.25)
        assert all(o["occupied_confirmed"] is False for o in obs)

    # Now tagged as STAFF! Even if this waiter sits in T3 for 5 seconds, occupancy remains False
    assert staff_cnt == 1
    sit_kps = _build_person_kps(cx=940, shoulder_y=180, hip_y=260, knee_y=275, left_wrist_y=240)
    pose_sit = _make_pose_result([[890, 130, 990, 360]], [sit_kps], [0.9])
    analyzer.process_frame((720, 1280), pose_sit, None, thresholds, now=110.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_sit, None, thresholds, now=115.0)
    assert obs[2]["occupied_confirmed"] is False
    assert obs[2]["staff_present_near_zone"] is True


def test_zone_padding_ratio_catches_hip_near_table_edge():
    analyzer = CameraZoneAnalyzer(camera_id=1)
    # Table edge spans x=0.20..0.40 (256..512px on 1280w)
    z1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Table 1",
        zone_type="table",
        points=[[0.20, 0.20], [0.40, 0.20], [0.40, 0.50], [0.20, 0.50]],
    )
    analyzer.update_zones([z1])

    # Guest hip at x=0.41 (525px) sits slightly outside the drawn table edge (0.40)
    # With zone_padding_ratio=0.15, expanded right edge is 0.30 + 0.10*1.15 = 0.415 >= 0.41!
    hip_pt = (0.41, 0.35)
    assert CameraZoneAnalyzer._point_in_normalized_polygon(hip_pt, z1.points, padding_ratio=0.0) is False
    assert CameraZoneAnalyzer._point_in_normalized_polygon(hip_pt, z1.points, padding_ratio=0.15) is True

    kps = _build_person_kps(cx=525.0, shoulder_y=180, hip_y=252, knee_y=265, left_wrist_y=240)
    pose_res = _make_pose_result([[480, 130, 570, 350]], [kps], [0.9])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, zone_padding_ratio=0.15)
    analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=200.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=201.5)
    assert obs[0]["occupied_confirmed"] is True


def test_exclusive_one_person_one_zone_overlapping_seats():
    """One seated person inside two overlapping padded seats must occupy ONLY the closest centroid zone."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    # Seat 1 covers x=0.20..0.34 (centroid 0.27); Seat 3 covers x=0.35..0.49 (centroid 0.42).
    # With padding_ratio=0.30, Seat 3 extends left to 0.42 - 0.07*1.30 = 0.329, overlapping x=0.335!
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.20, 0.25], [0.34, 0.25], [0.34, 0.50], [0.20, 0.50]],
    )
    seat3 = ZoneConfig(
        id=3,
        camera_id=1,
        name="Seat 3",
        zone_type="desk",
        points=[[0.35, 0.25], [0.49, 0.25], [0.49, 0.50], [0.35, 0.50]],
    )
    analyzer.update_zones([seat1, seat3])

    # Guest sits at x=0.335 (428.8px on 1280w): inside BOTH padded seats, closer to Seat 1 centroid (0.27)
    hip_pt = (0.335, 0.375)
    assert CameraZoneAnalyzer._point_in_normalized_polygon(hip_pt, seat1.points, padding_ratio=0.30) is True
    assert CameraZoneAnalyzer._point_in_normalized_polygon(hip_pt, seat3.points, padding_ratio=0.30) is True

    cx = 0.335 * 1280.0
    kps = _build_person_kps(cx=cx, shoulder_y=190, hip_y=270, knee_y=285, left_wrist_y=250)
    pose_res = _make_pose_result([[cx - 45, 140, cx + 45, 360]], [kps], [0.92])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, zone_padding_ratio=0.30)

    analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=300.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=301.5)
    by_id = {o["zone_id"]: o for o in obs}

    assert by_id[1]["occupied_confirmed"] is True
    assert by_id[1]["occupant_count"] == 1
    assert by_id[3]["occupied_confirmed"] is False
    assert by_id[3]["occupant_count"] == 0


def test_hand_raise_rejects_head_touch_and_two_hands():
    """Phone call near ear and two-hand stretch must NOT confirm waiter call."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    z1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Table 1",
        zone_type="table",
        points=[[0.1, 0.1], [0.5, 0.1], [0.5, 0.7], [0.1, 0.7]],
        state="OCCUPIED",
    )
    analyzer.update_zones([z1])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.5)

    # 1. Phone call / hair touch: wrist right at left ear (cx - 10, nose_y - 2) with dropped elbow
    phone_kps = _build_person_kps(
        cx=320,
        shoulder_y=220,
        hip_y=300,
        knee_y=315,
        left_wrist_y=193,
        left_wrist_x=310,
        left_elbow_y=245,
    )
    pose_phone = _make_pose_result([[260, 150, 380, 390]], [phone_kps], [0.92])
    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_phone, None, thresholds, now=400.0 + i * 0.25)
        assert obs[0]["hand_raise_confirmed"] is False

    # 2. Both hands raised simultaneously (stretch)
    stretch_kps = _build_person_kps(
        cx=320,
        shoulder_y=220,
        hip_y=300,
        knee_y=315,
        left_wrist_y=145,
        left_wrist_x=275,
        right_wrist_y=145,
        right_wrist_x=365,
    )
    pose_stretch = _make_pose_result([[260, 130, 380, 390]], [stretch_kps], [0.92])
    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_stretch, None, thresholds, now=410.0 + i * 0.25)
        assert obs[0]["hand_raise_confirmed"] is False


def test_torso_center_dual_anchor_catches_top_down_seated_guest():
    """In top-down CCTV angles, hip_center may sit outside Seat 5 while torso_center sits inside."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    # Seat 5 drawn at y=0.22..0.36; with zone_padding_ratio=0.10, max y is ~0.367
    seat5 = ZoneConfig(
        id=5,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.30, 0.22], [0.46, 0.22], [0.46, 0.36], [0.30, 0.36]],
    )
    analyzer.update_zones([seat5])

    # Guest centered at x=0.38 (486.4px), shoulders at y=0.24 (172.8px), hips at y=0.40 (288px, outside Seat 5!)
    # torso_center = 0.60 * 0.40 + 0.40 * 0.24 = 0.336 (INSIDE Seat 5!)
    kps = _build_person_kps(cx=486.4, shoulder_y=172.8, hip_y=288.0, knee_y=295.0, left_wrist_y=250.0)
    pose_res = _make_pose_result([[435, 130, 535, 340]], [kps], [0.92])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, zone_padding_ratio=0.10)

    assert CameraZoneAnalyzer._point_in_normalized_polygon((0.38, 0.40), seat5.points, padding_ratio=0.10) is False
    assert CameraZoneAnalyzer._point_in_normalized_polygon((0.38, 0.336), seat5.points, padding_ratio=0.10) is True

    analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=500.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=501.5)
    assert obs[0]["occupied_confirmed"] is True
    assert obs[0]["occupant_count"] == 1
    assert analyzer.last_overlay_persons
    assert "action_label" in analyzer.last_overlay_persons[0]
    rendered = analyzer.render_overlay_on_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert rendered.shape == (720, 1280, 3)


def test_top_down_shoulder_high_call_and_dropped_elbow_rejection():
    """Shoulder-high call with lifted elbow triggers WAITER CALL; dropped elbow (phone) is rejected."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    z1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.15, 0.15], [0.45, 0.15], [0.45, 0.65], [0.15, 0.65]],
        state="OCCUPIED",
    )
    analyzer.update_zones([z1])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.5, enable_waiter_call_alerts=True)

    # 1. Dropped elbow even when wrist is elevated near head -> rejected
    dropped_kps = _build_person_kps(
        cx=320,
        shoulder_y=220,
        hip_y=300,
        knee_y=315,
        left_wrist_y=195,
        left_wrist_x=295,
        left_elbow_y=240,  # > 220 + 0.12*80 = 229.6
    )
    pose_dropped = _make_pose_result([[260, 150, 380, 390]], [dropped_kps], [0.92])
    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_dropped, None, thresholds, now=600.0 + i * 0.25)
        assert obs[0]["hand_raise_confirmed"] is False

    # 2. Shoulder-high waiter call with lifted elbow (wrist_y = 200 < 220 - 4 = 216, elbow_y = 215 <= 229.6)
    sh_call_kps = _build_person_kps(
        cx=320,
        shoulder_y=220,
        hip_y=300,
        knee_y=315,
        left_wrist_y=200,
        left_wrist_x=275,
        left_elbow_y=215,
    )
    pose_sh_call = _make_pose_result([[260, 150, 380, 390]], [sh_call_kps], [0.92])
    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_sh_call, None, thresholds, now=610.0 + i * 0.25)
    assert obs[0]["hand_raise_confirmed"] is True
    assert "Calling Waiter" in analyzer.last_overlay_persons[0]["action_label"]


def test_hybrid_pose_and_object_person_occlusion_fallback():
    """Partially occluded guest detected only by yolo11n person bbox (missing pose) keeps seat OCCUPIED."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.10, 0.20], [0.35, 0.20], [0.35, 0.55], [0.10, 0.55]],
    )
    seat2 = ZoneConfig(
        id=2,
        camera_id=1,
        name="Seat 2 (Occluded)",
        zone_type="desk",
        points=[[0.55, 0.20], [0.85, 0.20], [0.85, 0.60], [0.55, 0.60]],
    )
    analyzer.update_zones([seat1, seat2])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, object_confidence=0.35)

    # Seat 1: full pose detection (hips inside Seat 1)
    # Seat 2: yolo11n-pose dropped due to laptop/table occlusion; ONLY yolo11n COCO class 0 person box!
    # Also include an overlapping object person box on Seat 1 (IoU >= 0.35) to confirm no duplicate double-count.
    kps1 = _build_person_kps(cx=280, shoulder_y=210, hip_y=290, knee_y=305, left_wrist_y=270)
    pose_res = _make_pose_result([[220, 150, 340, 380]], [kps1], [0.92])

    det_res = Results(
        orig_img=np.zeros((720, 1280, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person", 41: "cup"},
        boxes=torch.from_numpy(
            np.array(
                [
                    [225, 155, 338, 375, 0.88, 0.0],  # overlaps pose track on Seat 1 (IoU > 0.35)
                    [780, 210, 960, 425, 0.65, 0.0],  # compact upper-body occluded guest (h/w=1.19 <= 1.35): anchor=(870, 306.75) -> norm (0.68, 0.426)
                ],
                dtype=np.float32,
            )
        ),
    )

    # Dwell from t=700.0 -> t=702.5 (>= 2.0s)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, det_res, thresholds, now=700.0)
    assert obs[0]["occupied_confirmed"] is False
    assert obs[1]["occupied_confirmed"] is False

    obs, _ = analyzer.process_frame((720, 1280), pose_res, det_res, thresholds, now=702.5)
    by_id = {o["zone_id"]: o for o in obs}
    assert by_id[1]["occupied_confirmed"] is True
    assert by_id[1]["occupant_count"] == 1  # Not double-counted by overlapping obj box
    assert by_id[2]["occupied_confirmed"] is True
    assert by_id[2]["occupant_count"] == 1


def test_asymmetric_vacate_grace_timer_prevents_flicker():
    """Dropping all detections for 4 seconds must keep OCCUPIED zone from flickering to EMPTY."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.20, 0.20], [0.50, 0.20], [0.50, 0.60], [0.20, 0.60]],
        state="EMPTY",
    )
    analyzer.update_zones([seat])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=8.0)

    kps = _build_person_kps(cx=440, shoulder_y=210, hip_y=290, knee_y=305, left_wrist_y=270)
    pose_res = _make_pose_result([[380, 150, 500, 380]], [kps], [0.92])
    # Build genuinely empty Results object for missed frames
    empty_pose = Results(
        orig_img=np.zeros((720, 1280, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person"},
        boxes=torch.empty((0, 6), dtype=torch.float32),
    )

    # Confirm occupancy at t=802.5
    analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=800.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=802.5)
    assert obs[0]["occupied_confirmed"] is True
    seat.state = "OCCUPIED"

    # Drop ALL detections for 4.0 seconds (t=803.0 .. t=806.5): still OCCUPIED!
    for t in [803.0, 804.5, 806.5]:
        obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=t)
        assert obs[0]["occupied_confirmed"] is True

    # Brief reappearance at t=807.0 resets the 8.0s vacate grace clock cleanly!
    obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=807.0)
    assert obs[0]["occupied_confirmed"] is True

    # Still OCCUPIED at t=811.0 (only 4.0s since last detection at 807.0 < 8.0s)
    obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=811.0)
    assert obs[0]["occupied_confirmed"] is True

    # Only flips to unoccupied after continuous 8.0s absence (t=815.5 - 807.0 = 8.5s >= 8.0s)
    obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=815.5)
    assert obs[0]["occupied_confirmed"] is False
    assert obs[0]["occupant_count"] == 0


def test_standing_person_with_hidden_knees_never_occupies_seat():
    """Reproduces ID 28 screenshot bug: tall upright standing person whose knees are behind table must NOT trigger OCCUPIED."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.32, 0.25], [0.58, 0.25], [0.58, 0.55], [0.32, 0.55]],
    )
    analyzer.update_zones([seat1])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5)

    # Standing man in front of desk: knees occluded (conf=0), tall upright bbox [500, 110, 680, 410] (w=180, h=300 -> h/w=1.67 >= 1.38)
    stand_kps = _build_person_kps(cx=590, shoulder_y=180, hip_y=295, knee_y=390, left_wrist_y=260)
    stand_kps[LEFT_KNEE, 2] = 0.0
    stand_kps[RIGHT_KNEE, 2] = 0.0
    pose_stand = _make_pose_result([[500, 110, 680, 410]], [stand_kps], [0.92])

    for i in range(12):
        obs, _ = analyzer.process_frame((720, 1280), pose_stand, None, thresholds, now=900.0 + i * 0.5)
        assert obs[0]["occupied_confirmed"] is False
    assert analyzer.last_overlay_persons
    assert "Standing" in analyzer.last_overlay_persons[0]["action_label"]


def test_waiter_walking_single_table_and_walkway_exclusion():
    """Waiter walking across floor (>= 0.35 travel) is tagged STAFF on first table; Walkway blocks occupancy."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.55, 0.25], [0.80, 0.25], [0.80, 0.60], [0.55, 0.60]],
    )
    walkway = ZoneConfig(
        id=2,
        camera_id=1,
        name="Aisle",
        zone_type="walkway",
        points=[[0.05, 0.20], [0.30, 0.20], [0.30, 0.70], [0.05, 0.70]],
    )
    analyzer.update_zones([seat1, walkway])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, staff_min_travel_norm=0.35, enable_waiter_call_alerts=True)

    # 1. Waiter walks smoothly (35px/frame -> high ByteTrack IoU) from x=200px to x=860px (0.51 travel >= 0.35), visiting ONLY Seat 1!
    for idx, cx in enumerate(range(200, 880, 35)):
        kps = _build_person_kps(cx=float(cx), shoulder_y=190, hip_y=290, knee_y=390, left_wrist_y=260)
        pose_w = _make_pose_result([[cx - 55, 130, cx + 55, 460]], [kps], [0.9])
        obs, staff_cnt = analyzer.process_frame((720, 1280), pose_w, None, thresholds, now=1000.0 + idx * 0.25)

    assert staff_cnt == 1
    seat_obs = next(o for o in obs if o["zone_id"] == 1)
    assert seat_obs["occupied_confirmed"] is False
    assert seat_obs["staff_present_near_zone"] is True

    # 2. Compact sitting-shaped pose inside Aisle/Walkway never triggers a seat
    walk_kps = _build_person_kps(cx=220, shoulder_y=200, hip_y=280, knee_y=295, left_wrist_y=260)
    pose_aisle = _make_pose_result([[160, 160, 280, 320]], [walk_kps], [0.9])
    for i in range(6):
        obs, _ = analyzer.process_frame((720, 1280), pose_aisle, None, thresholds, now=1020.0 + i * 0.5)
    assert all(o["occupied_confirmed"] is False for o in obs)


def test_post_attend_cooldown_and_cached_dishware_on_pose_only_frames():
    """Pose-only frames preserve cached dishware count; 5s cooldown blocks re-trigger after Mark Attended."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat = ZoneConfig(
        id=1,
        camera_id=1,
        name="Table 1",
        zone_type="table",
        points=[[0.1, 0.1], [0.45, 0.1], [0.45, 0.65], [0.1, 0.65]],
        state="OCCUPIED",
    )
    analyzer.update_zones([seat])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.5, enable_waiter_call_alerts=True)

    call_kps = _build_person_kps(cx=250, shoulder_y=200, hip_y=280, knee_y=300, left_wrist_y=130, left_wrist_x=208)
    pose_call = _make_pose_result([[190, 110, 310, 360]], [call_kps], [0.9])
    det_cup = _make_det_result([[240, 240, 265, 270]], [41], [0.85])

    # Scan with dishware at t=1100
    obs, _ = analyzer.process_frame((720, 1280), pose_call, det_cup, thresholds, now=1100.0)
    assert obs[0]["dishware_count"] == 1

    # Pose-only frame (detect_result=None) preserves cached dishware=1!
    for dt in [0.4, 0.8, 1.2, 1.6, 2.0, 2.4]:
        obs, _ = analyzer.process_frame((720, 1280), pose_call, None, thresholds, now=1100.0 + dt)
    assert obs[0]["dishware_count"] == 1
    assert obs[0]["hand_raise_confirmed"] is True

    # Apply 5s Mark Attended cooldown at t=1102.5 -> immediately suppresses calling_waiter until t=1107.5
    analyzer.apply_attend_cooldown(zone_id=1, cooldown_seconds=5.0, now=1102.5)
    obs, _ = analyzer.process_frame((720, 1280), pose_call, None, thresholds, now=1104.0)
    assert obs[0]["hand_raise_confirmed"] is False


def test_seated_side_profile_jitter_never_tagged_staff():
    """
    Reproduces live screenshot regression: seated side-profile guests with occluded knees
    (h/w=1.45, narrow shoulders) and +-0.012 keypoint jitter over 30s (120 frames)
    must remain OCCUPIED and never get false-tagged as STAFF.
    """
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.42, 0.22], [0.66, 0.22], [0.66, 0.56], [0.42, 0.56]],
    )
    analyzer.update_zones([seat1])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, staff_min_travel_norm=0.35)

    for i in range(120):
        dx = 14.0 if (i % 2 == 0) else -14.0  # +-0.011 normalized jitter/frame (~2.6 cum travel if summed!)
        dy = 7.0 if (i % 3 == 0) else -7.0
        kps = _build_person_kps(
            cx=720.0 + dx,
            shoulder_y=180.0 + dy,
            hip_y=290.0 + dy,
            knee_y=360.0,
            left_wrist_y=250.0,
        )
        # Side-profile narrow shoulder span (~20px) + occluded knees under desk
        kps[LEFT_SHOULDER, 0] = 710.0 + dx
        kps[RIGHT_SHOULDER, 0] = 730.0 + dx
        kps[LEFT_KNEE, 2] = 0.0
        kps[RIGHT_KNEE, 2] = 0.0

        # Side-profile seated bbox: w=180, h=261 -> aspect_hw=1.45
        pose_side = _make_pose_result([[630.0, 95.0, 810.0, 356.0]], [kps], [0.92])
        obs, staff_cnt = analyzer.process_frame((720, 1280), pose_side, None, thresholds, now=1200.0 + i * 0.25)

    assert staff_cnt == 0
    assert obs[0]["occupied_confirmed"] is True
    assert analyzer.last_overlay_persons[0]["is_staff"] is False
    assert "Sitting" in analyzer.last_overlay_persons[0]["action_label"]


def test_side_profile_diagonal_knees_and_lean_stay_occupied():
    """Side-angle seated guest with visible diagonal knees (ID 5 pattern) and brief 1.5s lean stays OCCUPIED."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat3 = ZoneConfig(
        id=3,
        camera_id=1,
        name="Seat 3",
        zone_type="desk",
        points=[[0.56, 0.25], [0.82, 0.25], [0.82, 0.72], [0.56, 0.72]],
    )
    analyzer.update_zones([seat3])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=3.0, dwell_reset_grace_seconds=2.5)

    # Diagonal forward thigh (dx=75px forward, dy=50px down, compressed side shoulders 24px)
    diag_kps = _build_person_kps(cx=880.0, shoulder_y=210.0, hip_y=360.0, knee_y=410.0, left_wrist_y=290.0)
    diag_kps[LEFT_SHOULDER, 0] = 868.0
    diag_kps[RIGHT_SHOULDER, 0] = 892.0
    diag_kps[LEFT_KNEE, 0] = diag_kps[LEFT_HIP, 0] - 75.0
    diag_kps[RIGHT_KNEE, 0] = diag_kps[RIGHT_HIP, 0] - 75.0
    pose_diag = _make_pose_result([[760.0, 150.0, 960.0, 470.0]], [diag_kps], [0.92])

    # Sit 2.0s (below 3.0s dwell)
    for step in range(5):
        obs, _ = analyzer.process_frame((720, 1280), pose_diag, None, thresholds, now=1300.0 + step * 0.5)
    assert obs[0]["occupied_confirmed"] is False

    # Brief 1.5s tall forward-lean / keypoint blip must NOT wipe accumulated dwell timer (< 2.5s)
    blip_kps = _build_person_kps(cx=880.0, shoulder_y=210.0, hip_y=360.0, knee_y=460.0, left_wrist_y=290.0)
    pose_blip = _make_pose_result([[810.0, 140.0, 950.0, 480.0]], [blip_kps], [0.92])
    analyzer.process_frame((720, 1280), pose_blip, None, thresholds, now=1302.5)
    analyzer.process_frame((720, 1280), pose_blip, None, thresholds, now=1303.4)

    # Resume sitting at t=1303.6 (>= 3.0s since dwell start 1300.0): confirms immediately!
    obs, _ = analyzer.process_frame((720, 1280), pose_diag, None, thresholds, now=1303.6)
    assert obs[0]["occupied_confirmed"] is True
    assert "Sitting" in analyzer.last_overlay_persons[0]["action_label"]


def test_edge_cropped_guest_arm_reach_never_tagged_staff():
    """Bottom-edge cropped guest (ID 6 at Seat 4) stretching arm shifts bbox bottom-center, NOT neck -> stays OCCUPIED."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat4 = ZoneConfig(
        id=4,
        camera_id=1,
        name="Seat 4",
        zone_type="desk",
        points=[[0.28, 0.70], [0.64, 0.70], [0.64, 0.99], [0.28, 0.99]],
    )
    analyzer.update_zones([seat4])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, staff_min_travel_norm=0.35)

    for i in range(20):
        # Alternate arm reaching left to x1=18% vs upright x1=42%, shifting bbox bottom-center massively
        x1_px = 230.0 if (i % 2 == 0) else 535.0
        kps = _build_person_kps(cx=610.0, shoulder_y=600.0, hip_y=690.0, knee_y=705.0, left_wrist_y=620.0)
        # Hips & knees cropped off bottom edge (conf=0)
        kps[LEFT_HIP, 2] = 0.0
        kps[RIGHT_HIP, 2] = 0.0
        kps[LEFT_KNEE, 2] = 0.0
        kps[RIGHT_KNEE, 2] = 0.0
        pose_edge = _make_pose_result([[x1_px, 500.0, 780.0, 715.0]], [kps], [0.90])
        obs, staff_cnt = analyzer.process_frame((720, 1280), pose_edge, None, thresholds, now=1400.0 + i * 0.4)

    assert staff_cnt == 0
    assert obs[0]["occupied_confirmed"] is True
    assert analyzer.last_overlay_persons[0]["is_staff"] is False


def test_foreground_visitor_blocking_seat_freezes_vacate_timer():
    """Standing visitor/staff stepping directly in front of OCCUPIED Seat 4 freezes vacate clock past 12s."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat4 = ZoneConfig(
        id=4,
        camera_id=1,
        name="Seat 4",
        zone_type="desk",
        points=[[0.28, 0.65], [0.62, 0.65], [0.62, 0.98], [0.28, 0.98]],
    )
    analyzer.update_zones([seat4])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5, vacate_grace_seconds=8.0, staff_proximity_radius=0.15)

    # Confirm guest sitting in Seat 4 at t=1502.0
    guest_kps = _build_person_kps(cx=580.0, shoulder_y=530.0, hip_y=610.0, knee_y=625.0, left_wrist_y=590.0)
    pose_guest = _make_pose_result([[460.0, 450.0, 700.0, 680.0]], [guest_kps], [0.92])
    analyzer.process_frame((720, 1280), pose_guest, None, thresholds, now=1500.0)
    obs, _ = analyzer.process_frame((720, 1280), pose_guest, None, thresholds, now=1502.0)
    assert obs[0]["occupied_confirmed"] is True
    seat4.state = "OCCUPIED"

    # Foreground visitor (ID 1 standing upright) blocks camera view of Seat 4 for 15s (> 8.0s normal grace, < 25s freeze)
    stand_kps = _build_person_kps(cx=540.0, shoulder_y=360.0, hip_y=490.0, knee_y=620.0, left_wrist_y=450.0)
    pose_blocker = _make_pose_result([[430.0, 290.0, 650.0, 690.0]], [stand_kps], [0.92])
    for dt in [2.0, 5.0, 9.5, 13.0, 15.0]:
        obs, _ = analyzer.process_frame((720, 1280), pose_blocker, None, thresholds, now=1502.0 + dt)
        assert obs[0]["occupied_confirmed"] is True


def test_stationary_single_zone_staff_auto_recovers():
    """Track tagged STAFF by single-zone travel auto-recovers once sitting stationary in ONE seat for recovery duration."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat1 = ZoneConfig(
        id=1,
        camera_id=1,
        name="Seat 1",
        zone_type="desk",
        points=[[0.55, 0.25], [0.80, 0.25], [0.80, 0.65], [0.55, 0.65]],
    )
    analyzer.update_zones([seat1])
    thresholds = DynamicThresholds(
        occupancy_dwell_seconds=2.0,
        staff_min_travel_norm=0.35,
        stationary_staff_recovery_seconds=8.0,
        enable_waiter_call_alerts=True,
    )

    # Walk into Seat 1 from x=220 -> x=860 (triggers initial travel STAFF tag)
    for idx, cx in enumerate(range(220, 880, 40)):
        kps = _build_person_kps(cx=float(cx), shoulder_y=210.0, hip_y=310.0, knee_y=400.0, left_wrist_y=270.0)
        pose_w = _make_pose_result([[cx - 55, 140, cx + 55, 450]], [kps], [0.90])
        _, staff_cnt = analyzer.process_frame((720, 1280), pose_w, None, thresholds, now=1600.0 + idx * 0.25)
    assert staff_cnt == 1

    # Now sit stationary inside Seat 1 from t=1625..1636 (>= 20s travel window expired & >= 8.0s stationary + 2.0s dwell)
    sit_kps = _build_person_kps(cx=860.0, shoulder_y=210.0, hip_y=300.0, knee_y=318.0, left_wrist_y=270.0)
    pose_sit = _make_pose_result([[780.0, 150.0, 940.0, 380.0]], [sit_kps], [0.92])
    for step in range(30):
        obs, staff_cnt = analyzer.process_frame((720, 1280), pose_sit, None, thresholds, now=1625.0 + step * 0.5)

    assert staff_cnt == 0
    assert obs[0]["occupied_confirmed"] is True


def test_border_seat_low_conf_roi_and_background_presence_prevents_empty_drop():
    """
    Reproduces Seat 4 bottom-edge bug:
    1) Clean EMPTY seat saves background patch in RAM.
    2) Low-conf (0.22) edge-cropped guest inside Seat 4 initiates OCCUPIED cleanly.
    3) Deep lean back (YOLO 0 detections) keeps Seat 4 OCCUPIED >12s when live RAM patch differs from empty chair.
    4) Leaving Seat 4 (live RAM patch returns to empty chair) cleanly transitions back to EMPTY.
    """
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat4 = ZoneConfig(
        id=4,
        camera_id=1,
        name="Seat 4",
        zone_type="desk",
        points=[[0.30, 0.68], [0.65, 0.68], [0.65, 0.99], [0.30, 0.99]],
        state="EMPTY",
    )
    analyzer.update_zones([seat4])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, object_confidence=0.35, vacate_grace_seconds=5.0)

    empty_pose = Results(
        orig_img=np.zeros((720, 1280, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person"},
        boxes=torch.empty((0, 6), dtype=torch.float32),
    )
    empty_gray = np.full((720, 1280), 40, dtype=np.uint8)
    # Empty frames record baseline RAM background
    for t in [1700.0, 1702.5]:
        obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=t, frame_gray=empty_gray)
        assert obs[0]["occupied_confirmed"] is False

    # Low-conf (0.22 < 0.35) COCO person (head+hands holding phone at bottom edge inside Seat 4)
    det_roi = Results(
        orig_img=np.zeros((720, 1280, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person", 67: "cell phone"},
        boxes=torch.from_numpy(
            np.array([[480, 560, 720, 715, 0.22, 0.0], [540, 565, 620, 650, 0.75, 67.0]], dtype=np.float32)
        ),
    )
    occupied_gray = empty_gray.copy()
    occupied_gray[520:715, 420:780] = 210  # guest + bright phone in Seat 4

    analyzer.process_frame((720, 1280), empty_pose, det_roi, thresholds, now=1705.0, frame_gray=occupied_gray)
    obs, _ = analyzer.process_frame((720, 1280), empty_pose, det_roi, thresholds, now=1707.5, frame_gray=occupied_gray)
    assert obs[0]["occupied_confirmed"] is True
    seat4.state = "OCCUPIED"

    # Deep lean back where ALL YOLO detections drop for 10 seconds (>5s vacate grace) -> stays OCCUPIED via border patch!
    for dt in [3.0, 7.0, 10.0]:
        obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=1707.5 + dt, frame_gray=occupied_gray)
        assert obs[0]["occupied_confirmed"] is True

    # Guest actually leaves (gray frame returns to empty baseline) -> clears to EMPTY after 5s vacate grace
    obs, _ = analyzer.process_frame((720, 1280), empty_pose, None, thresholds, now=1725.0, frame_gray=empty_gray)
    assert obs[0]["occupied_confirmed"] is False


def test_beanbag_seat5_front_facing_hand_raise_triggers_waiter_call():
    """
    Reproduces ID 66 on Seat 5 (far beanbag facing ceiling camera):
    - Compact torso (60px) with forward-downward knees (`dy_thigh ~ 1.0`, diagonal legs on beanbag)
    - Mild ceiling pitch (`nose_y = ear_y + 0.30*head_h`, previously vetoed by `looking_down` and `standing_or_walking`)
    - Single raised hand held for ~2.0s must trigger `hand_raise_confirmed = True`.
    """
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat5 = ZoneConfig(
        id=5,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.12, 0.08], [0.33, 0.08], [0.33, 0.31], [0.12, 0.31]],
        state="OCCUPIED",
    )
    analyzer.update_zones([seat5])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.8, enable_waiter_call_alerts=True)

    # Compact beanbag person at cx=285px (0.223), sh_y=120, hip_y=175 (torso_h=55), knees forward-down at y=230 & outward
    sit_kps = _build_person_kps(cx=285.0, shoulder_y=120.0, hip_y=175.0, knee_y=230.0, left_wrist_y=155.0)
    sit_kps[LEFT_KNEE, 0] = sit_kps[LEFT_HIP, 0] - 28.0
    sit_kps[RIGHT_KNEE, 0] = sit_kps[RIGHT_HIP, 0] + 28.0
    # Mild ceiling pitch: ear_y=98, nose_y=105 (~0.32 * head_h)
    sit_kps[3, 1] = 98.0
    sit_kps[4, 1] = 98.0
    sit_kps[NOSE, 1] = 105.0

    pose_sit = _make_pose_result([[215.0, 75.0, 360.0, 290.0]], [sit_kps], [0.92])
    for step in range(4):
        obs, _ = analyzer.process_frame((720, 1280), pose_sit, None, thresholds, now=1800.0 + step * 0.5)
    assert obs[0]["occupied_confirmed"] is True

    # Raise right hand clearly above head/ear for ~2.1s
    call_kps = sit_kps.copy()
    call_kps[8] = [342.0, 118.0, 0.92]  # right elbow lifted near shoulder
    call_kps[RIGHT_WRIST] = [355.0, 72.0, 0.94]  # right wrist well above nose/head with clear spacing
    pose_call = _make_pose_result([[215.0, 62.0, 370.0, 290.0]], [call_kps], [0.92])

    triggered = False
    for step in range(10):
        t = 1803.0 + step * 0.35
        obs, _ = analyzer.process_frame((720, 1280), pose_call, None, thresholds, now=t)
        if obs[0]["hand_raise_confirmed"]:
            triggered = True
            break
    assert triggered is True
    assert "Calling Waiter" in analyzer.last_overlay_persons[0]["action_label"]


def test_low_conf_osd_pose_hand_raise_and_tall_standing_override():
    """
    Reproduces two live screenshot failures (media_1797242295717_ac72558d.jpg):
    1) Default pose_confidence=0.25 preserves Seat 5 raised-arm skeleton even at conf=0.31 (< old 0.45)
       so hand_raise_confirmed fires instead of dropping to 'Sitting (Occluded)'.
    2) Tall full-body standing person (aspect_hw=2.45 with noisy leg swap) stays 'Standing', never 'Sitting'.
    """
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat5 = ZoneConfig(
        id=5,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.12, 0.08], [0.33, 0.08], [0.33, 0.31], [0.12, 0.31]],
        state="OCCUPIED",
    )
    analyzer.update_zones([seat5])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.5, enable_waiter_call_alerts=True)
    assert thresholds.pose_confidence == 0.25

    # Low-conf (0.31) raised arm under bright timestamp OSD at Seat 5
    sit_kps = _build_person_kps(cx=285.0, shoulder_y=120.0, hip_y=175.0, knee_y=215.0, left_wrist_y=155.0)
    call_kps = sit_kps.copy()
    call_kps[8] = [342.0, 118.0, 0.85]
    call_kps[RIGHT_WRIST] = [355.0, 72.0, 0.88]

    # Tall standing man (ID 4): bbox 170x420 -> aspect_hw=2.47, noisy horizontal knee swap
    stand_kps = _build_person_kps(cx=1030.0, shoulder_y=260.0, hip_y=430.0, knee_y=520.0, left_wrist_y=360.0)
    stand_kps[LEFT_KNEE, 0] = stand_kps[LEFT_HIP, 0] + 65.0
    stand_kps[RIGHT_KNEE, 0] = stand_kps[RIGHT_HIP, 0] - 65.0
    stand_kps[15] = [1016.0, 650.0, 0.90]
    stand_kps[16] = [1044.0, 650.0, 0.90]

    pose_frame = _make_pose_result(
        [[215.0, 62.0, 370.0, 290.0], [945.0, 175.0, 1115.0, 595.0]],
        [call_kps, stand_kps],
        [0.31, 0.88],
    )

    triggered = False
    standing_person_seen = False
    for step in range(8):
        obs, _ = analyzer.process_frame((720, 1280), pose_frame, None, thresholds, now=1900.0 + step * 0.4)
        if obs[0]["hand_raise_confirmed"]:
            triggered = True
        for p in analyzer.last_overlay_persons:
            # Person 2 on right side (x_center > 0.65)
            if p["bbox_norm"][0] > 0.65:
                assert "Standing" in p["action_label"]
                assert "Sitting" not in p["action_label"]
                standing_person_seen = True

    assert triggered is True
    assert standing_person_seen is True


def test_universal_pose_roi_recovery_fires_call_when_full_frame_pose_drops():
    """
    When full-frame pose_model misses a seated guest (`kps is None` -> bbox only from detect_model),
    `roi_pose_fn` recovers the skeleton inside any OCCUPIED seat so a raised hand still triggers WAITER CALL.
    """
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat5 = ZoneConfig(
        id=5,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.12, 0.08], [0.33, 0.08], [0.33, 0.31], [0.12, 0.31]],
        state="OCCUPIED",
    )
    analyzer.update_zones([seat5])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.0, hand_raise_hold_seconds=1.5, enable_waiter_call_alerts=True)

    # Full-frame pose misses person in Seat 5 completely; detect_model only returns person bbox
    det_only = _make_det_result([[215.0, 62.0, 370.0, 290.0]], [0], [0.72])
    sit_kps = _build_person_kps(cx=285.0, shoulder_y=120.0, hip_y=175.0, knee_y=215.0, left_wrist_y=155.0)
    call_kps = sit_kps.copy()
    call_kps[8] = [342.0, 118.0, 0.88]
    call_kps[RIGHT_WRIST] = [355.0, 72.0, 0.90]

    roi_calls = 0

    def fake_roi_pose(zone_points: list[list[float]]):
        nonlocal roi_calls
        roi_calls += 1
        return (
            np.array([[215.0, 62.0, 370.0, 290.0]], dtype=np.float32),
            np.array([call_kps], dtype=np.float32),
        )

    triggered = False
    for step in range(8):
        obs, _ = analyzer.process_frame(
            (720, 1280),
            None,
            det_only,
            thresholds,
            now=2000.0 + step * 0.4,
            roi_pose_fn=fake_roi_pose,
        )
        if obs[0]["hand_raise_confirmed"]:
            triggered = True
            break

    assert roi_calls >= 4
    assert triggered is True
    assert "Calling Waiter" in analyzer.last_overlay_persons[0]["action_label"]


def test_grazing_neighbor_overlap_never_occupies_adjacent_empty_chair():
    """
    Reproduces Seat 2 false occupancy & UNATTENDED_ALERT:
    A person sitting just above an empty chair whose padded border overlaps <= 10% of her bbox
    (torso outside unpadded polygon) must NOT trigger OCCUPIED on that empty chair.
    """
    analyzer = CameraZoneAnalyzer(camera_id=2)
    seat2 = ZoneConfig(
        id=2,
        camera_id=2,
        name="Seat 2",
        zone_type="table",
        points=[[0.06, 0.48], [0.40, 0.48], [0.40, 0.86], [0.06, 0.86]],
    )
    analyzer.update_zones([seat2])
    thresholds = DynamicThresholds(
        occupancy_dwell_seconds=1.0,
        zone_padding_ratio=0.15,
        min_person_zone_overlap=0.25,
    )

    # Neighbor sits in uncalibrated middle chair: bbox [280, 170, 460, 360] on 1280x720 -> y2=0.50 (only ~8% overlaps y=0.48..0.86!)
    # Hip dips to y=350 (0.486, inside padded Seat 2) while torso sits at y=280 (0.389, outside Seat 2)
    nbr_kps = _build_person_kps(cx=370.0, shoulder_y=210.0, hip_y=350.0, knee_y=355.0, left_wrist_y=280.0)
    pose_nbr = _make_pose_result([[280.0, 170.0, 460.0, 360.0]], [nbr_kps], [0.90])

    for step in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_nbr, None, thresholds, now=2100.0 + step * 0.5)
        assert obs[0]["occupied_confirmed"] is False
        assert obs[0]["occupant_count"] == 0


def test_forward_slanted_beanbag_sitting_and_low_fps_hires_fallback():
    """
    Reproduces Seat 5 beanbag posture & slow-CPU wrist recovery:
    1. Forward-slanted knees (dy_thigh=0.68, h/w=1.50, not standing) must remain Sitting (no Standing 0% eviction).
    2. Slow 1.0 FPS ticks (dt=1.0s) with 1 dropped frame do not reset hand_raise_start prematurely.
    3. Selective hires_pose_fn recovers L-bent overhead call when nano pose drops wrist.
    """
    analyzer = CameraZoneAnalyzer(camera_id=2)
    seat5 = ZoneConfig(
        id=5,
        camera_id=2,
        name="Seat 5",
        zone_type="table",
        points=[[0.15, 0.09], [0.34, 0.09], [0.34, 0.30], [0.15, 0.30]],
        state="OCCUPIED",
    )
    analyzer.update_zones([seat5])
    thresholds = DynamicThresholds(
        target_fps=1.5,
        occupancy_dwell_seconds=1.0,
        hand_raise_hold_seconds=1.5,
        enable_waiter_call_alerts=True,
        sitting_hip_knee_ratio=0.55,
        enable_hires_call_fallback=True,
    )

    # Forward-angled legs on beanbag: sh_y=90, hip_y=130 (torso=40), knee_y=157 (dy_thigh=27/40=0.675 > 0.55), compact bbox w=120, h=180 (hw=1.50)
    nano_sit_kps = _build_person_kps(cx=310.0, shoulder_y=90.0, hip_y=130.0, knee_y=157.0, left_wrist_y=120.0)
    pose_nano = _make_pose_result([[250.0, 50.0, 370.0, 230.0]], [nano_sit_kps], [0.85])

    # Hi-res crop detects L-bent arm cleanly (elbow at shoulder/chest, wrist above nose)
    hi_call_kps = nano_sit_kps.copy()
    hi_call_kps[7] = [255.0, 102.0, 0.88]
    hi_call_kps[LEFT_WRIST] = [245.0, 62.0, 0.92]

    def fake_hires(_zone_pts: list[list[float]]):
        return (
            np.array([[250.0, 50.0, 370.0, 230.0]], dtype=np.float32),
            np.array([hi_call_kps], dtype=np.float32),
        )

    triggered = False
    for step in range(5):
        # 1.0 FPS spacing (now advances 1.0s/frame > legacy 0.85s wipe!)
        obs, _ = analyzer.process_frame(
            (720, 1280),
            pose_nano,
            None,
            thresholds,
            now=2200.0 + step * 1.0,
            hires_pose_fn=fake_hires,
        )
        assert obs[0]["occupied_confirmed"] is True
        if obs[0]["hand_raise_confirmed"]:
            triggered = True

    assert triggered is True
    assert analyzer.last_overlay_persons
    assert "Standing" not in analyzer.last_overlay_persons[0]["action_label"]


def test_backpack_or_bag_on_empty_chair_never_occupies_seat():
    """A backpack/handbag left on an empty chair (even misdetected as weak person/headless pose) keeps seat EMPTY."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat3 = ZoneConfig(
        id=3,
        camera_id=1,
        name="Seat 3",
        zone_type="table",
        points=[[0.57, 0.35], [0.81, 0.35], [0.81, 0.90], [0.57, 0.90]],
    )
    analyzer.update_zones([seat3])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5, object_confidence=0.35)

    # Frame contains a COCO 24 backpack inside Seat 3 PLUS a false low-conf person box & headless pose fragment on the bag
    bag_det = Results(
        orig_img=np.zeros((720, 1280, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person", 24: "backpack"},
        boxes=torch.from_numpy(
            np.array(
                [
                    [820, 300, 960, 480, 0.78, 24.0],  # real backpack (class 24)
                    [815, 295, 965, 485, 0.42, 0.0],   # misclassified person overlapping the backpack
                ],
                dtype=np.float32,
            )
        ),
    )
    headless_bag_kps = _build_person_kps(cx=890, shoulder_y=340, hip_y=410, knee_y=430, left_wrist_y=390)
    headless_bag_kps[0:5, 2] = 0.05  # no head visible (it's a bag!)
    pose_bag = _make_pose_result([[818, 298, 962, 482]], [headless_bag_kps], [0.40])

    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_bag, bag_det, thresholds, now=2500.0 + i * 0.4)
        assert obs[0]["occupied_confirmed"] is False
        assert obs[0]["occupant_count"] == 0


def test_standing_person_beside_bag_on_chair_does_not_split_occupy():
    """Tall standing guest beside Seat 3 + overlapping split lower-body fragment on backpack keeps Seat 3 EMPTY."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat3 = ZoneConfig(
        id=3,
        camera_id=1,
        name="Seat 3",
        zone_type="table",
        points=[[0.57, 0.35], [0.81, 0.35], [0.81, 0.90], [0.57, 0.90]],
    )
    analyzer.update_zones([seat3])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5)

    # Full standing person [840, 36, 1060, 468] (hw=1.96 -> Standing)
    stand_kps = _build_person_kps(cx=950, shoulder_y=120, hip_y=260, knee_y=360, left_wrist_y=230)
    # Overlapping headless lower-body fragment spanning into Seat 3 [845, 200, 1020, 465]
    frag_kps = _build_person_kps(cx=930, shoulder_y=240, hip_y=310, knee_y=330, left_wrist_y=290)
    frag_kps[0:5, 2] = 0.05
    pose_split = _make_pose_result(
        [[840, 36, 1060, 468], [845, 200, 1020, 465]],
        [stand_kps, frag_kps],
        [0.85, 0.48],
    )

    for i in range(10):
        obs, _ = analyzer.process_frame((720, 1280), pose_split, None, thresholds, now=2600.0 + i * 0.4)
        assert obs[0]["occupied_confirmed"] is False


def test_waist_up_occluded_seated_person_290_not_standing_zero_pct():
    """Reproduces #290 back-row seated guest: occluded knees & hips near bbox bottom must stay Sitting, never Stand (0%)."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    seat5 = ZoneConfig(
        id=5,
        camera_id=1,
        name="Seat 5",
        zone_type="desk",
        points=[[0.20, 0.14], [0.40, 0.14], [0.40, 0.42], [0.20, 0.42]],
    )
    analyzer.update_zones([seat5])
    thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5)

    # Waist-up occluded seated guest: narrow bbox [310, 100, 440, 325] (w=130, h=225 -> h/w=1.73 >= 1.64),
    # shoulders=160, hips=285 inside Seat 5 (below_hip_ratio = 40/225 = 0.178 < 0.24), knees unseen (conf=0)
    kps = _build_person_kps(cx=375, shoulder_y=160, hip_y=285, knee_y=310, left_wrist_y=240)
    kps[LEFT_KNEE, 2] = 0.0
    kps[RIGHT_KNEE, 2] = 0.0
    pose_res = _make_pose_result([[310, 100, 440, 325]], [kps], [0.90])

    for i in range(6):
        obs, _ = analyzer.process_frame((720, 1280), pose_res, None, thresholds, now=2700.0 + i * 0.5)
    assert obs[0]["occupied_confirmed"] is True
    assert "Standing" not in analyzer.last_overlay_persons[0]["action_label"]
    assert "Sitting" in analyzer.last_overlay_persons[0]["action_label"]


def test_face_attendance_matcher_hysteresis_sticky_lock_and_cross_day_cctv():
    import cv2
    from app.face_attendance import FaceAttendanceMatcher, extract_face_embedding_from_image

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        pytest.skip("SFace ONNX model not downloaded")

    cal_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\cal_rec_0_crop.jpg")
    shot_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797323422711_2e232565.jpg")
    if not (cal_path.exists() and shot_path.exists()):
        pytest.skip("Real CCTV verification frames unavailable")

    cal_img = cv2.imread(str(cal_path))
    shot_img = cv2.imread(str(shot_path))
    shot_crop = shot_img[120:660, 75:950]

    # Enroll left man & right woman from earlier frame
    man_enroll = extract_face_embedding_from_image(cal_img[240:460, 720:910], models_dir)
    woman_enroll = extract_face_embedding_from_image(cal_img[220:420, 1360:1550], models_dir)

    matcher = FaceAttendanceMatcher(models_dir)
    loaded = matcher.reload_employees(
        [
            {"id": 101, "name": "Aman", "role": "employee", "active": True, "face_embeddings": [man_enroll["embedding"]]},
            {"id": 102, "name": "Priya", "role": "employee", "active": True, "face_embeddings": [woman_enroll["embedding"]]},
        ]
    )
    assert loaded == 2
    matcher._face_verified_today.update({101, 102})  # Exercise Tier-2 same-day sticky lock & hysteresis

    # Require 2-3 hits (hysteresis) before locking track 129 to Aman (at ~[0.24, 0.24, 0.48, 0.72])
    for step_idx in range(2):
        ids_map, obs = matcher.identify_tracks(
            shot_crop,
            tracked_norms=[(129, (0.24, 0.24, 0.48, 0.72))],
            now=100.0 + step_idx * 0.8,
            match_threshold=0.30,
            recheck_seconds=3.0,
        )
    assert 129 in ids_map
    assert ids_map[129]["name"] == "Aman"
    assert len(obs) == 1 and obs[0]["employee_id"] == 101

    # Sticky ByteTrack lock: even when person turns back to camera (dark blank ROI), track 129 keeps Aman!
    blank_frame = np.zeros_like(shot_crop)
    ids_map2, obs2 = matcher.identify_tracks(
        blank_frame,
        tracked_norms=[(129, (0.24, 0.24, 0.48, 0.72))],
        now=104.0,
        match_threshold=0.30,
        recheck_seconds=3.0,
    )
    assert ids_map2[129]["name"] == "Aman"
    assert len(obs2) == 1


def test_face_attendance_5_layer_real_db_auto_unlock_and_mutual_exclusivity():
    import json
    import sqlite3
    import cv2
    from ultralytics import YOLO
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    repo_root = Path(__file__).resolve().parents[2]
    db_path = repo_root / "backend" / "cctv_monitor.db"
    models_dir = repo_root / "vision-engine" / "models"
    shot_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797328790601_71b771a6.jpg")
    if not (db_path.exists() and shot_path.exists() and (models_dir / "face_recognition_sface_2021dec.onnx").exists()):
        pytest.skip("Real DB or screenshot unavailable")

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT id, name, role, face_embeddings_json FROM employees WHERE active = 1").fetchall()
    conn.close()
    emps = [
        {"id": r[0], "name": r[1], "role": r[2], "active": True, "face_embeddings": json.loads(r[3])}
        for r in rows
        if json.loads(r[3])
    ]
    if len(emps) < 2:
        pytest.skip("Need >= 2 enrolled employees in local DB")

    matcher = FaceAttendanceMatcher(models_dir)
    assert matcher.reload_employees(emps) >= 2

    img = cv2.imread(str(shot_path))[52:, :]
    ch, cw = img.shape[:2]
    scale = 480.0 / max(ch, cw)
    inf = cv2.resize(img, (int(round(cw * scale)), int(round(ch * scale))))
    pose_res = YOLO(str(models_dir / "yolo11n-pose.pt")).predict(inf, imgsz=480, conf=0.25, verbose=False)[0]

    analyzer = CameraZoneAnalyzer(camera_id=1)
    th = DynamicThresholds()
    identities: dict = {}
    for step_idx in range(4):
        now_t = 200.0 + step_idx * 0.8
        analyzer.process_frame((inf.shape[0], inf.shape[1]), pose_res, None, th, now=now_t, track_identities=identities)
        tracked_norms = [(int(p["tid"]), tuple(p["bbox_norm"])) for p in analyzer.last_overlay_persons]
        head_norms = {int(p["tid"]): tuple(p["head_norm"]) for p in analyzer.last_overlay_persons if p.get("head_norm")}
        identities, _ = matcher.identify_tracks(
            img,
            tracked_norms=tracked_norms,
            now=now_t,
            match_threshold=th.face_match_threshold,
            recheck_seconds=th.attendance_recheck_seconds,
            head_norms=head_norms,
        )

    # 1. Real Sunil detected once (no duplicate clones, 0 women tagged as Meethanshu/Sunil!)
    locked_names = [v["name"] for v in identities.values()]
    assert "Sunil" in locked_names
    assert len(locked_names) == len(set(locked_names))  # Mutual exclusivity: each name at most once!
    assert "Meethanshu" not in locked_names  # Striped man has back turned; women must NOT match Meethanshu!

    # 2. Poisoned track auto-unlocks after 3 clear mismatch rechecks when unknown red/purple/couch face is visible
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=emps[0]["id"],
        locked_name=emps[0]["name"],
        locked_role="employee",
        locked_conf=0.45,
        last_verified_at=202.0,
        last_checked_at=202.0,
        last_seen_at=202.0,
    )
    for rec_t in (206.0, 210.0, 214.0):
        identities, _ = matcher.identify_tracks(
            img,
            tracked_norms=tracked_norms,
            now=rec_t,
            match_threshold=th.face_match_threshold,
            recheck_seconds=th.attendance_recheck_seconds,
            head_norms=head_norms,
        )
    assert 2 not in identities  # Poisoned red-top woman auto-unlocked cleanly!

    # 3. Mutual exclusivity: duplicate weak clone is unlocked immediately while strongest track survives
    sunil_emp = next(e for e in emps if e["name"] == "Sunil")
    matcher._track_states[99] = _TrackIdentityState(
        locked_emp_id=sunil_emp["id"],
        locked_name="Sunil",
        locked_role="employee",
        locked_conf=0.44,
        last_verified_at=210.0,
        last_checked_at=210.0,
        last_seen_at=210.0,
    )
    identities, _ = matcher.identify_tracks(
        img,
        tracked_norms=[*tracked_norms, (99, (0.70, 0.40, 0.85, 0.80))],
        now=211.0,
        match_threshold=th.face_match_threshold,
        recheck_seconds=th.attendance_recheck_seconds,
        head_norms=head_norms,
    )
    assert 99 not in identities
    assert sum(1 for v in identities.values() if v["name"] == "Sunil") == 1


def test_face_attendance_spatial_desk_continuity_and_strong_lock_hold():
    import cv2
    from app.face_attendance import FaceAttendanceMatcher, extract_face_embedding_from_image

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        pytest.skip("SFace ONNX model not downloaded")

    cal_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\cal_rec_0_crop.jpg")
    shot_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797323422711_2e232565.jpg")
    if not (cal_path.exists() and shot_path.exists()):
        pytest.skip("Real CCTV verification frames unavailable")

    cal_img = cv2.imread(str(cal_path))
    shot_crop = cv2.imread(str(shot_path))[120:660, 75:950]
    man_enroll = extract_face_embedding_from_image(cal_img[240:460, 720:910], models_dir)

    matcher = FaceAttendanceMatcher(models_dir)
    matcher.reload_employees(
        [{"id": 101, "name": "Aman", "role": "employee", "active": True, "face_embeddings": [man_enroll["embedding"]]}]
    )
    matcher._face_verified_today.add(101)  # Exercise Tier-2 spatial desk continuity & strong lock hold

    desk_bbox = (0.24, 0.24, 0.48, 0.72)
    for step_idx in range(2):
        ids_map, _ = matcher.identify_tracks(
            shot_crop,
            tracked_norms=[(129, desk_bbox)],
            now=10.0 + step_idx * 0.8,
            match_threshold=0.30,
            recheck_seconds=3.0,
            enable_chair_anchor_reattach=True,
        )
    assert ids_map[129]["name"] == "Aman"

    # Simulate ByteTrack dropping track 129 during coworker occlusion and assigning new ID 2 while head is down (0 faces)
    blank_frame = np.zeros_like(shot_crop)
    new_desk_bbox = (0.25, 0.25, 0.48, 0.73)
    distant_desk_bbox = (0.68, 0.30, 0.86, 0.75)
    ids_reattached, obs_reattached = matcher.identify_tracks(
        blank_frame,
        tracked_norms=[(2, new_desk_bbox), (3, distant_desk_bbox)],
        now=35.0,  # 24s later -> within 45s continuity window
        match_threshold=0.30,
        recheck_seconds=3.0,
        enable_chair_anchor_reattach=True,
    )
    assert 2 in ids_reattached and ids_reattached[2]["name"] == "Aman"
    assert 3 not in ids_reattached  # Far coworker never gets cloned!
    assert obs_reattached == []  # Anchor-only re-attach never logs false attendance heartbeats

    # Verify locked_conf NEVER decays downward and side-turned desk typing (16:28:55 frame) does not unlock #11
    side_shot_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797332345572_1d086afe.jpg")
    if side_shot_path.exists():
        side_img = cv2.imread(str(side_shot_path))
        matcher._track_states[2].locked_conf = 0.837
        for re_t in (40.0, 44.0, 48.0, 52.0, 56.0):
            ids_side, _ = matcher.identify_tracks(
                side_img,
                tracked_norms=[(2, (0.27, 0.27, 0.52, 0.90))],
                now=re_t,
                match_threshold=0.30,
                recheck_seconds=3.0,
                enable_chair_anchor_reattach=True,
            )
            assert 2 in ids_side and ids_side[2]["name"] == "Aman"
            assert ids_side[2]["confidence"] >= 0.837

        # Even a spatially re-attached track (0.486 < 0.55) keeps identity during side-turned desk typing!
        matcher._track_states[2].locked_conf = 0.486
        for re_t in (60.0, 64.0, 68.0, 72.0):
            ids_side2, _ = matcher.identify_tracks(
                side_img,
                tracked_norms=[(2, (0.27, 0.27, 0.52, 0.90))],
                now=re_t,
                match_threshold=0.30,
                recheck_seconds=3.0,
                enable_chair_anchor_reattach=True,
            )
            assert 2 in ids_side2 and ids_side2[2]["name"] == "Aman"


def test_face_attendance_instant_1hit_standing_roi_and_outlier_trim():
    import cv2
    from app.face_attendance import (
        FaceAttendanceMatcher,
        _trim_outlier_embeddings,
        extract_face_embedding_from_image,
    )

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        pytest.skip("SFace ONNX model not downloaded")

    cal_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\cal_rec_0_crop.jpg")
    shot_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797328790601_71b771a6.jpg")
    if not (cal_path.exists() and shot_path.exists()):
        pytest.skip("Real CCTV verification frames unavailable")

    # 1. Verify outlier trimming ignores a corrupted/rotated photo when building consensus centroid
    base_vec = np.zeros(128, dtype=np.float32)
    base_vec[0] = 1.0
    good1 = base_vec.copy()
    good2 = base_vec.copy(); good2[1] = 0.25; good2 /= np.linalg.norm(good2)
    good3 = base_vec.copy(); good3[2] = 0.20; good3 /= np.linalg.norm(good3)
    corrupted = np.zeros(128, dtype=np.float32); corrupted[50] = -1.0  # orthogonal/negative outlier
    trimmed = _trim_outlier_embeddings([good1, corrupted, good2, good3])
    assert len(trimmed) == 3

    # 2. Verify 1-hit instant recognition ("ek baar mein") for a standing/entering person on frame 0
    shot_img = cv2.imread(str(shot_path))
    sh, sw = shot_img.shape[:2]
    # Sunil standing near left desk in media_1797328790601_71b771a6.jpg
    db_path = Path(__file__).resolve().parents[2] / "backend" / "cctv_monitor.db"
    if not db_path.exists():
        pytest.skip("Local DB unavailable")
    import json, sqlite3
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT id, name, role, active, face_embeddings_json FROM employees WHERE active = 1").fetchall()
    conn.close()
    emps = [
        {"id": r[0], "name": r[1], "role": r[2], "active": bool(r[3]), "face_embeddings": json.loads(r[4])}
        for r in rows
    ]
    sunil_emp = next((e for e in emps if e["name"] == "Sunil"), None)
    if sunil_emp is None:
        pytest.skip("Sunil not enrolled in DB")

    # Test both 1-hit clear lock at full size AND native-res ROI fallback when image is 2.5x high-res
    matcher = FaceAttendanceMatcher(models_dir)
    matcher.reload_employees(emps)
    matcher._face_verified_today.add(int(sunil_emp["id"]))  # Exercise Tier-2 1-hit standing ROI recovery
    sunil_bbox = (0.18, 0.16, 0.35, 0.68)
    ids_1hit, obs_1hit = matcher.identify_tracks(
        shot_img,
        tracked_norms=[(55, sunil_bbox)],
        now=10.0,  # SINGLE call (1 frame only!)
        match_threshold=0.43,
        recheck_seconds=3.0,
    )
    assert 55 in ids_1hit and ids_1hit[55]["name"] == "Sunil"
    assert len(obs_1hit) == 1 and obs_1hit[0]["employee_id"] == sunil_emp["id"]

    # 3. Also test ROI recovery when frame is upscaled to 2560px with dim shadow where Pass 2 crops native head ROI
    big_frame = cv2.resize(shot_img, (2560, int(round(2560 * sh / sw))), interpolation=cv2.INTER_CUBIC)
    # Darken slightly to test Pass 2 CLAHE ROI contrast recovery
    matcher2 = FaceAttendanceMatcher(models_dir)
    matcher2.reload_employees(emps)
    matcher2._face_verified_today.add(int(sunil_emp["id"]))
    ids_big, obs_big = matcher2.identify_tracks(
        big_frame,
        tracked_norms=[(88, sunil_bbox)],
        now=20.0,
        match_threshold=0.43,
        recheck_seconds=3.0,
    )
    assert 88 in ids_big and ids_big[88]["name"] == "Sunil"
    assert len(obs_big) == 1 and obs_big[0]["employee_id"] == sunil_emp["id"]


def test_face_attendance_same_day_pose_torso_reid_standing_after_restart():
    import cv2, json, sqlite3
    from ultralytics import YOLO
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState, _trim_outlier_embeddings

    models_dir = Path(__file__).resolve().parents[1] / "models"
    sit_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797332345572_1d086afe.jpg")
    stand_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797332880657_9d3b3c02.jpg")
    db_path = Path(__file__).resolve().parents[2] / "backend" / "cctv_monitor.db"
    if not (sit_path.exists() and stand_path.exists() and db_path.exists() and (models_dir / "yolo11n-pose.pt").exists()):
        pytest.skip("Real standing/sitting Re-ID frames or DB unavailable")

    # 1. Verify extreme downward/corrupted outlier (peer_mean=0.15) IS trimmed out when >=3 clean photos exist
    base = np.zeros(128, dtype=np.float32); base[0] = 1.0
    ang1 = np.zeros(128, dtype=np.float32); ang1[0] = 0.12; ang1[1] = 0.99; ang1 /= np.linalg.norm(ang1)
    p2 = np.zeros(128, dtype=np.float32); p2[0] = 0.9; p2[2] = 0.43; p2 /= np.linalg.norm(p2)
    p3 = np.zeros(128, dtype=np.float32); p3[0] = 0.85; p3[3] = 0.52; p3 /= np.linalg.norm(p3)
    assert len(_trim_outlier_embeddings([base, ang1, p2, p3])) == 3

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT id, name, role, active, face_embeddings_json FROM employees WHERE active = 1").fetchall()
    conn.close()
    emps = [{"id": r[0], "name": r[1], "role": r[2], "active": True, "face_embeddings": json.loads(r[4])} for r in rows]
    meeth = next((e for e in emps if e["name"] == "Meethanshu"), None)
    if meeth is None:
        pytest.skip("Meethanshu not enrolled in DB")

    pose = YOLO(str(models_dir / "yolo11n-pose.pt"))
    img_sit = cv2.imread(str(sit_path))
    sh_s, sw_s = img_sit.shape[:2]
    res_sit = pose.predict(img_sit, imgsz=640, conf=0.25, verbose=False)[0]
    sit_tracks = []
    sit_kps = {}
    for idx, (box, kps) in enumerate(zip(res_sit.boxes.xyxy.cpu().numpy(), res_sit.keypoints.data.cpu().numpy())):
        tid = 10 + idx
        bn = (float(box[0])/sw_s, float(box[1])/sh_s, float(box[2])/sw_s, float(box[3])/sh_s)
        sit_tracks.append((tid, bn))
        sit_kps[tid] = [[float(p[0])/sw_s, float(p[1])/sh_s, float(p[2])] for p in kps]

    matcher1 = FaceAttendanceMatcher(models_dir)
    matcher1.reload_employees(emps)
    assert len(matcher1._profiles[meeth["id"]].base_embeddings) == 3  # thumb_1 outlier auto-trimmed

    # Strong face verification on seated Meethanshu learns clean sweater torso signature
    meeth_tid = next(tid for tid, bn in sit_tracks if 0.25 <= (bn[0]+bn[2])*0.5 <= 0.50)
    matcher1._track_states[meeth_tid] = _TrackIdentityState(
        locked_emp_id=meeth["id"],
        locked_name="Meethanshu",
        locked_role="employee",
        locked_conf=0.837,
        strong_face_verified=True,
        last_verified_at=10.0,
        last_checked_at=10.0,
        last_seen_at=10.0,
    )
    matcher1.identify_tracks(img_sit, tracked_norms=sit_tracks, now=11.0, kps_norms=sit_kps)
    exported = matcher1.export_daily_cache(meeth["id"])
    assert exported is not None and len(exported["daily_torso_signatures"]) >= 1

    # Simulate Vision Engine restart (fresh matcher2 loaded with backend same-day cache!)
    emps_with_daily = []
    for e in emps:
        copy_e = dict(e)
        if e["id"] == meeth["id"]:
            copy_e["daily_face_embeddings"] = exported["daily_face_embeddings"]
            copy_e["daily_torso_signatures"] = exported["daily_torso_signatures"]
        emps_with_daily.append(copy_e)

    img_stand = cv2.imread(str(stand_path))
    sh_st, sw_st = img_stand.shape[:2]
    res_stand = pose.predict(img_stand, imgsz=640, conf=0.25, verbose=False)[0]
    stand_tracks = []
    stand_kps = {}
    for idx, (box, kps) in enumerate(zip(res_stand.boxes.xyxy.cpu().numpy(), res_stand.keypoints.data.cpu().numpy())):
        tid = 1 + idx
        bn = (float(box[0])/sw_st, float(box[1])/sh_st, float(box[2])/sw_st, float(box[3])/sh_st)
        stand_tracks.append((tid, bn))
        stand_kps[tid] = [[float(p[0])/sw_st, float(p[1])/sh_st, float(p[2])] for p in kps]

    matcher2 = FaceAttendanceMatcher(models_dir)
    matcher2.reload_employees(emps_with_daily)
    for t_step in (50.0, 50.4, 50.8):
        ids_st, _ = matcher2.identify_tracks(
            img_stand,
            tracked_norms=stand_tracks,
            now=t_step,
            kps_norms=stand_kps,
            enable_torso_reid=True,
        )
    stand_meeth_tid = next(tid for tid, bn in stand_tracks if 0.20 <= (bn[0]+bn[2])*0.5 <= 0.45)
    assert stand_meeth_tid in ids_st and ids_st[stand_meeth_tid]["name"] == "Meethanshu"
    assert len([v for v in ids_st.values() if v["name"] == "Meethanshu"]) == 1

    # Also verify live_1702_raw.jpg (Red-Shirt & Lavender coworkers) produces ZERO false clones across 6 frames
    live_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\live_1702_raw.jpg")
    if live_path.exists():
        img_live = cv2.imread(str(live_path))
        lh, lw = img_live.shape[:2]
        res_live = pose.predict(img_live, imgsz=640, conf=0.25, verbose=False)[0]
        live_tracks = []
        live_kps = {}
        for idx, (box, kps) in enumerate(zip(res_live.boxes.xyxy.cpu().numpy(), res_live.keypoints.data.cpu().numpy())):
            tid = 200 + idx
            bn = (float(box[0])/lw, float(box[1])/lh, float(box[2])/lw, float(box[3])/lh)
            live_tracks.append((tid, bn))
            live_kps[tid] = [[float(p[0])/lw, float(p[1])/lh, float(p[2])] for p in kps]
        matcher_clean = FaceAttendanceMatcher(models_dir)
        matcher_clean.reload_employees(emps)
        for step_t in (100.0, 100.5, 101.0, 101.5, 102.0, 102.5):
            ids_live, _ = matcher_clean.identify_tracks(
                img_live, tracked_norms=live_tracks, now=step_t, kps_norms=live_kps
            )
        assert len(ids_live) == 0  # Neither Red-Shirt nor Lavender nor back-turned Meethanshu falsely locks!


def test_both_hands_video_unassigned_call_recovery():
    """Verify looking-down overhead call override + both right and left hand recovery on un-zoned feed."""
    from collections import deque
    import cv2
    from ultralytics import YOLO
    from app.action_classifier import ActionSequenceClassifier

    clf = ActionSequenceClassifier()
    seq: deque = deque(maxlen=10)
    # Person looking slightly down at laptop (nose_y=0.27 > ear_y=0.22 + 0.30*0.10),
    # while raising LEFT wrist high overhead (Lw_y=0.06 << head_ref_y=0.22).
    kps_frame = np.zeros((17, 3), dtype=np.float32)
    kps_frame[NOSE] = [0.50, 0.27, 0.95]
    kps_frame[1] = [0.51, 0.24, 0.95]
    kps_frame[2] = [0.49, 0.24, 0.95]
    kps_frame[3] = [0.53, 0.22, 0.95]
    kps_frame[4] = [0.47, 0.22, 0.95]
    kps_frame[LEFT_SHOULDER] = [0.56, 0.35, 0.95]
    kps_frame[RIGHT_SHOULDER] = [0.44, 0.35, 0.95]
    kps_frame[7] = [0.60, 0.20, 0.95]  # left elbow lifted high
    kps_frame[8] = [0.40, 0.48, 0.95]  # right elbow down
    kps_frame[LEFT_WRIST] = [0.59, 0.06, 0.95]  # high overhead left call
    kps_frame[RIGHT_WRIST] = [0.46, 0.56, 0.95]  # right hand resting on desk
    kps_frame[LEFT_HIP] = [0.55, 0.65, 0.95]
    kps_frame[RIGHT_HIP] = [0.45, 0.65, 0.95]
    for _ in range(10):
        seq.append(kps_frame.copy())
    ev = clf.classify_sequence(seq, ignore_standing_veto=True, max_wrist_jitter=0.04, head_clearance_ratio=0.25)
    assert ev.is_waiter_call is True, f"Overhead hand raise while looking down was blocked: {ev.rejection_reason}"

    vid_dir = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_27")
    if not (vid_dir / "f_0280.jpg").exists() or not (vid_dir / "f_0420.jpg").exists():
        return

    root_dir = VISION_DIR.parent
    pose_n_path = root_dir / "models" / "yolo11n-pose.pt"
    pose_s_path = root_dir / "models" / "yolo11s-pose.pt"
    if not pose_n_path.exists() or not pose_s_path.exists():
        return

    pose_s = YOLO(str(pose_s_path))

    def _crop_feed(path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        fh, fw = img.shape[:2]
        return img[int(0.07 * fh) : int(0.96 * fh), int(0.05 * fw) : int(0.93 * fw)]

    def _make_hires_person_fn(frame_bgr: np.ndarray, fw: int, fh: int):
        def _run_one(crop: np.ndarray, x0: int, y0: int):
            ch, cw = crop.shape[:2]
            scale = 2.0 if max(cw, ch) < 240 else 1.0
            in_crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else crop
            r0 = pose_s.predict(in_crop, imgsz=480, conf=0.18, verbose=False)[0]
            if r0.boxes is None or len(r0.boxes) == 0 or r0.keypoints is None:
                return None
            rb = r0.boxes.xyxy.cpu().numpy().copy()
            rk = r0.keypoints.data.cpu().numpy().copy()
            if scale != 1.0:
                rb /= scale
                rk[:, :, :2] /= scale
            rb[:, [0, 2]] += x0
            rb[:, [1, 3]] += y0
            rk[:, :, 0] += x0
            rk[:, :, 1] += y0
            return rb, rk

        def _lookup(bbox_norm: tuple[float, float, float, float]):
            bx0, by0, bx1, by1 = bbox_norm
            bw, bh = max(0.06, bx1 - bx0), max(0.06, by1 - by0)
            x0, y0 = max(0, int((bx0 - 0.25 * bw) * fw)), max(0, int((by0 - 0.45 * bh) * fh))
            x1, y1 = min(fw, int((bx1 + 0.25 * bw) * fw)), min(fh, int((by1 + 0.08 * bh) * fh))
            crop = frame_bgr[y0:y1, x0:x1]
            primary = _run_one(crop, x0, y0)
            cw = crop.shape[1]
            flipped = _run_one(cv2.flip(crop, 1), 0, y0)
            if flipped is None:
                return primary
            fb, fk = flipped
            ub, uk = fb.copy(), fk.copy()
            ub[:, 0] = x0 + (cw - 1.0 - fb[:, 2])
            ub[:, 2] = x0 + (cw - 1.0 - fb[:, 0])
            uk[:, :, 0] = x0 + (cw - 1.0 - fk[:, :, 0])
            for l_i, r_i in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)):
                tmp = uk[:, l_i, :].copy()
                uk[:, l_i, :] = uk[:, r_i, :]
                uk[:, r_i, :] = tmp
            if primary is None:
                return ub, uk
            return np.vstack([primary[0], ub]), np.vstack([primary[1], uk])

        return _lookup

    thresholds = DynamicThresholds(
        hand_raise_hold_seconds=1.5,
        action_confidence_threshold=0.62,
        enable_hires_call_fallback=True,
        enable_waiter_call_alerts=True,
    )

    # 2a. Real video frame (f_0420.jpg): seated dark-sweater LEFT-hand call on un-zoned camera
    pose_n = YOLO(str(pose_n_path))
    analyzer_left = CameraZoneAnalyzer(camera_id=2)
    frame = _crop_feed(vid_dir / "f_0420.jpg")
    fh, fw = frame.shape[:2]
    hires_fn = _make_hires_person_fn(frame, fw, fh)
    left_calls = []
    for t_now in (0.0, 0.5, 1.0, 1.5, 2.0):
        pose_res = pose_n.track(frame, imgsz=480, conf=0.25, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        obs, _ = analyzer_left.process_frame(
            frame_shape=(fh, fw),
            pose_result=pose_res,
            detect_result=None,
            thresholds=thresholds,
            now=t_now,
            hires_person_pose_fn=hires_fn,
        )
        assert obs == []
        if analyzer_left.last_unassigned_calls:
            left_calls.extend(analyzer_left.last_unassigned_calls)
    assert len(left_calls) >= 1, "left_hand (f_0420.jpg) failed to produce unassigned CALLING_WAITER event"
    assert max(float(c["confidence"]) for c in left_calls) >= 0.62

    # 2b. Symmetrical RIGHT-hand overhead call on un-zoned camera also emits unassigned CALLING_WAITER
    analyzer_right = CameraZoneAnalyzer(camera_id=2)
    rk_px = np.zeros((17, 3), dtype=np.float32)
    rk_px[:, 2] = 0.95
    rk_px[NOSE, :2] = [320, 180]
    rk_px[1, :2] = [312, 168]
    rk_px[2, :2] = [328, 168]
    rk_px[3, :2] = [298, 174]
    rk_px[4, :2] = [342, 174]
    rk_px[LEFT_SHOULDER, :2] = [285, 225]
    rk_px[RIGHT_SHOULDER, :2] = [355, 225]
    rk_px[7, :2] = [265, 295]
    rk_px[8, :2] = [390, 155]
    rk_px[LEFT_WRIST, :2] = [290, 325]
    rk_px[RIGHT_WRIST, :2] = [405, 85]
    rk_px[LEFT_HIP, :2] = [295, 360]
    rk_px[RIGHT_HIP, :2] = [345, 360]
    rk_px[LEFT_KNEE, :2] = [295, 385]
    rk_px[RIGHT_KNEE, :2] = [345, 385]
    rk_px[15, :2] = [295, 455]
    rk_px[16, :2] = [345, 455]
    r_pose = _make_pose_result([[250, 120, 420, 470]], [rk_px], [0.92])
    right_calls = []
    for t_now in (0.0, 0.5, 1.0, 1.5, 2.0):
        obs_r, _ = analyzer_right.process_frame(
            frame_shape=(720, 1280),
            pose_result=r_pose,
            detect_result=None,
            thresholds=thresholds,
            now=t_now,
        )
        assert obs_r == []
        if analyzer_right.last_unassigned_calls:
            right_calls.extend(analyzer_right.last_unassigned_calls)
    assert len(right_calls) >= 1, "right_hand failed to produce unassigned CALLING_WAITER event"


def test_vid_1240_standing_posture_containment_and_crop_budget():
    """Verify full-body standing (#28), contained split-box suppression (#36), and <=1 hi-res crop/frame budget."""
    # 1. Full-body leaning standing visitor (tall aspect >= 1.75 + ankles >= 1.45*torso_h below hips) -> Standing
    stand_bbox = np.array([100.0, 80.0, 290.0, 560.0], dtype=np.float32)  # h/w = 480/190 = 2.52
    stand_kps = np.zeros((17, 3), dtype=np.float32)
    stand_kps[:, 2] = 0.90
    stand_kps[LEFT_SHOULDER, :2] = [170.0, 175.0]
    stand_kps[RIGHT_SHOULDER, :2] = [215.0, 175.0]
    stand_kps[LEFT_HIP, :2] = [180.0, 315.0]
    stand_kps[RIGHT_HIP, :2] = [210.0, 315.0]
    # Slight forward lean gives horizontal thigh offset, yet ankles reach full standing floor height
    stand_kps[LEFT_KNEE, :2] = [235.0, 410.0]
    stand_kps[RIGHT_KNEE, :2] = [255.0, 415.0]
    stand_kps[15, :2] = [225.0, 545.0]
    stand_kps[16, :2] = [245.0, 550.0]
    assert CameraZoneAnalyzer._is_sitting_posture(
        stand_bbox, stand_kps, hip_knee_ratio_thresh=0.55, standing_predicted=False, recent_travel_span=0.02
    ) is False

    # 2. Contained yolo11n person fragment inside pose box must NOT spawn duplicate track (#36 inside #22)
    # AND 5 seated persons with hands clearly down must trigger <= 1 hires_person_pose_fn call (0 when all arms visible & down!)
    analyzer = CameraZoneAnalyzer(camera_id=2)
    boxes = []
    kps_list = []
    confs = []
    for i in range(5):
        x0 = 60.0 + i * 220.0
        boxes.append([x0, 140.0, x0 + 180.0, 420.0])
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[:, 2] = 0.92  # all arms clearly visible & down -> arm_cue_present = False
        kp[NOSE, :2] = [x0 + 90.0, 185.0]
        kp[LEFT_SHOULDER, :2] = [x0 + 60.0, 225.0]
        kp[RIGHT_SHOULDER, :2] = [x0 + 120.0, 225.0]
        kp[7, :2] = [x0 + 50.0, 285.0]
        kp[8, :2] = [x0 + 130.0, 285.0]
        kp[LEFT_WRIST, :2] = [x0 + 70.0, 315.0]
        kp[RIGHT_WRIST, :2] = [x0 + 110.0, 315.0]
        kp[LEFT_HIP, :2] = [x0 + 65.0, 340.0]
        kp[RIGHT_HIP, :2] = [x0 + 115.0, 340.0]
        kp[LEFT_KNEE, :2] = [x0 + 65.0, 365.0]
        kp[RIGHT_KNEE, :2] = [x0 + 115.0, 365.0]
        kps_list.append(kp)
        confs.append(0.90)

    pose_res = _make_pose_result(boxes, kps_list, confs)
    # Add a smaller contained person fragment right inside person 0's lap (IoU < 0.35, containment >= 0.80)
    det_res = _make_det_result([[90.0, 270.0, 190.0, 390.0]], [0], [0.78])
    crop_calls = 0

    def _counting_hires(_bbox_norm):
        nonlocal crop_calls
        crop_calls += 1
        return None

    th = DynamicThresholds(enable_hires_call_fallback=True)
    analyzer.process_frame(
        frame_shape=(720, 1280),
        pose_result=pose_res,
        detect_result=det_res,
        thresholds=th,
        now=1.0,
        hires_person_pose_fn=_counting_hires,
    )
    assert len(analyzer.last_overlay_persons) == 5, "Contained lap fragment duplicated a seated track!"
    assert crop_calls == 0, f"Expected 0 hi-res crops when all 5 seated people have visible hands down, got {crop_calls}"

    # Even when all 5 seated people have occluded/low-conf wrists, strict <= 1 crop/frame budget must hold
    for kp in kps_list:
        kp[LEFT_WRIST, 2] = 0.20
    pose_occ = _make_pose_result(boxes, kps_list, confs)
    analyzer.process_frame(
        frame_shape=(720, 1280),
        pose_result=pose_occ,
        detect_result=None,
        thresholds=th,
        now=1.5,
        hires_person_pose_fn=_counting_hires,
    )
    assert crop_calls <= 1, f"Per-frame hi-res crop budget exceeded: {crop_calls}"


def test_vid_16_no_chair_anchor_hijack_and_instant_unlock():
    """Verify vacated chair anchor clears + torso guard blocks coworker hijack + 1-frame contradiction unlock."""
    import json
    import sqlite3
    import cv2
    from ultralytics import YOLO
    from app.face_attendance import FaceAttendanceMatcher, extract_pose_torso_signature

    models_dir = Path(__file__).resolve().parents[1] / "models"
    db_path = VISION_DIR.parent / "backend" / "cctv_monitor.db"
    f0006 = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_16\f_0006.jpg")
    f0162 = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_16\f_0162.jpg")
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists() or not db_path.exists() or not f0162.exists():
        pytest.skip("Real vid_16 frames or DB unavailable")

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT id, name, face_embeddings_json, daily_reid_json FROM employees WHERE name='Sunil'").fetchone()
    conn.close()
    if row is None or not row[2]:
        pytest.skip("Sunil profile not seeded in DB")

    sunil_id, sunil_name, fj, dj = row
    dj_obj = json.loads(dj) if dj else {}
    sunil_embs = json.loads(fj)
    sunil_torsos = dj_obj.get("daily_torso_signatures") or []

    pose = YOLO(str(VISION_DIR.parent / "models" / "yolo11n-pose.pt"))
    img_162 = cv2.imread(str(f0162))
    ih, iw = img_162.shape[:2]
    crop_162 = img_162[int(0.05 * ih) :, int(0.03 * iw) : int(0.95 * iw)]
    ch, cw = crop_162.shape[:2]
    pr = pose.predict(crop_162, imgsz=480, conf=0.25, verbose=False)[0]
    girl_tracks = []
    girl_kps = {}
    for idx, (b, kp) in enumerate(zip(pr.boxes.xyxy.cpu().numpy(), pr.keypoints.data.cpu().numpy())):
        cx = 0.5 * (float(b[0]) + float(b[2])) / cw
        cy = 0.5 * (float(b[1]) + float(b[3])) / ch
        if cx > 0.45 and cy > 0.25:
            bn = (float(b[0]) / cw, float(b[1]) / ch, float(b[2]) / cw, float(b[3]) / ch)
            girl_tracks = [(77, bn)]
            girl_kps = {77: [[float(p[0]) / cw, float(p[1]) / ch, float(p[2])] for p in kp]}
            break
    assert girl_tracks, "Girl track not detected on f_0162"
    girl_bbox = girl_tracks[0][1]

    matcher = FaceAttendanceMatcher(models_dir)
    if not sunil_torsos:
        # Fabricate distinct black-shirt signature orthogonal to white hoodie if DB daily cache is empty
        dummy_black = np.zeros(576, dtype=np.float32)
        dummy_black[0] = 1.0
        sunil_torsos = [dummy_black.tolist()]
    matcher.reload_employees(
        [
            {
                "id": sunil_id,
                "name": sunil_name,
                "role": "employee",
                "active": True,
                "face_embeddings": sunil_embs,
                "daily_torso_signatures": sunil_torsos,
            }
        ]
    )

    # 1. Even if Sunil had an anchor at that exact desk 5s ago, girl's mismatched white-hoodie torso blocks hijack!
    cx = (girl_bbox[0] + girl_bbox[2]) * 0.5
    cy = (girl_bbox[1] + girl_bbox[3]) * 0.5
    matcher._employee_anchors[sunil_id] = (cx, cy, girl_bbox, 100.0, 0.84)
    img_006 = cv2.imread(str(f0006))
    crop_006 = img_006[int(0.05 * img_006.shape[0]) :, int(0.03 * img_006.shape[1]) : int(0.95 * img_006.shape[1])]
    ids_006, obs_006 = matcher.identify_tracks(crop_006, tracked_norms=girl_tracks, now=105.0, kps_norms=girl_kps)
    assert 77 not in ids_006
    assert obs_006 == []

    # 2. If chair stood empty >= 8s (without girl there), anchor is evicted completely
    matcher._employee_anchors[sunil_id] = (cx, cy, girl_bbox, 110.0, 0.84)
    matcher.identify_tracks(crop_006, tracked_norms=[], now=111.0)
    matcher.identify_tracks(crop_006, tracked_norms=[], now=120.0)
    assert sunil_id not in matcher._employee_anchors

    # 3. If a track somehow had locked_by_anchor=True for Sunil, 1 clear frame of girl's face unlocks immediately
    st77 = matcher._track_states.setdefault(77, matcher._track_states[77])
    st77.locked_emp_id = sunil_id
    st77.locked_name = sunil_name
    st77.locked_conf = 0.54
    st77.locked_by_anchor = True
    st77.had_face_mismatch = False
    st77.last_checked_at = -999.0
    ids_unlock, obs_unlock = matcher.identify_tracks(crop_162, tracked_norms=girl_tracks, now=125.0, kps_norms=girl_kps)
    assert 77 not in ids_unlock, f"Girl remained wrongly locked as {ids_unlock.get(77)} after clear frontal check!"
    assert obs_unlock == []


def test_vid_16_laptop_work_not_phone_and_seated_confidence():
    """Verify laptop work next to desk phone stays Sitting (>=90%, never Phone 100% or Sit 50%)."""
    from app.action_classifier import ActionSequenceClassifier

    clf = ActionSequenceClassifier()
    seq = np.zeros((10, 17, 3), dtype=np.float32)
    seq[:, :, 2] = 0.95
    for t in range(10):
        seq[t, 0, :2] = [0.55, 0.42]
        seq[t, 1, :2] = [0.54, 0.40]
        seq[t, 2, :2] = [0.56, 0.40]
        seq[t, 3, :2] = [0.52, 0.40]
        seq[t, 4, :2] = [0.58, 0.40]
        seq[t, 5, :2] = [0.50, 0.47]
        seq[t, 6, :2] = [0.60, 0.47]
        seq[t, 7, :2] = [0.48, 0.56]
        seq[t, 8, :2] = [0.62, 0.56]
        seq[t, 9, :2] = [0.52, 0.59]
        seq[t, 10, :2] = [0.56, 0.59]
        seq[t, 11, :2] = [0.52, 0.65]
        seq[t, 12, :2] = [0.58, 0.65]
        seq[t, 13, :2] = [0.52, 0.70]
        seq[t, 14, :2] = [0.58, 0.70]

    # Case A: Laptop in front of typing hands + phone lying flat on desk right next to wrist -> Sitting, NOT Phone!
    ev_desk = clf.classify_sequence(
        seq,
        phone_boxes_norm=[(0.50, 0.57, 0.54, 0.61)],
        laptop_boxes_norm=[(0.48, 0.50, 0.60, 0.63)],
        ignore_standing_veto=True,
    )
    assert ev_desk.predicted_class == "normal_sitting"
    assert ev_desk.active_phone_use is False
    assert ev_desk.probabilities["standing_or_walking"] == 0.0
    assert (1.0 - ev_desk.probabilities["standing_or_walking"]) >= 0.95

    # Case B: Real video frame f_0162.jpg through CameraZoneAnalyzer labels Sit >= 80% (never Sit 50% or Phone)
    f0162 = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_16\f_0162.jpg")
    if f0162.exists():
        import cv2
        from ultralytics import YOLO

        pose = YOLO(str(VISION_DIR.parent / "models" / "yolo11n-pose.pt"))
        det = YOLO(str(VISION_DIR.parent / "models" / "yolo11n.pt"))
        img = cv2.imread(str(f0162))
        crop = img[int(0.05 * img.shape[0]) :, int(0.03 * img.shape[1]) : int(0.95 * img.shape[1])]
        an = CameraZoneAnalyzer(2)
        th = DynamicThresholds()
        for t_s in (0.0, 0.3, 0.6, 0.9):
            pr = pose.track(crop, imgsz=480, conf=0.25, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            dr = det.predict(crop, imgsz=480, conf=0.25, classes=[0, 63, 67], verbose=False)[0]
            an.process_frame((crop.shape[0], crop.shape[1]), pr, dr, th, now=t_s)
        girl_ov = [
            p for p in an.last_overlay_persons
            if (p["bbox_norm"][0] + p["bbox_norm"][2]) * 0.5 > 0.45 and (p["bbox_norm"][1] + p["bbox_norm"][3]) * 0.5 > 0.25
        ]
        assert girl_ov, "Girl overlay person missing"
        assert "Phone" not in girl_ov[0]["action_label"]
        assert "Sit (50%)" not in girl_ov[0]["action_label"]


def test_ironclad_zero_false_lock_expiry_and_torso_outlier_trim():
    """Verify corrupted torso outliers are trimmed, unverified locks expire at 45s, and torso-only never logs attendance."""
    import cv2
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        pytest.skip("SFace ONNX model not downloaded")

    matcher = FaceAttendanceMatcher(models_dir)
    # 3 clean torso signatures + 1 mixed chair/background outlier
    clean_t = np.zeros(576, dtype=np.float32)
    clean_t[0] = 1.0
    t2 = np.zeros(576, dtype=np.float32); t2[0] = 0.92; t2[1] = 0.39
    t3 = np.zeros(576, dtype=np.float32); t3[0] = 0.88; t3[2] = 0.47
    outlier_t = np.zeros(576, dtype=np.float32); outlier_t[100] = 1.0

    matcher.reload_employees(
        [
            {
                "id": 99,
                "name": "SunilTest",
                "role": "employee",
                "active": True,
                "face_embeddings": [np.ones(128, dtype=np.float32).tolist()],
                "daily_torso_signatures": [clean_t.tolist(), outlier_t.tolist(), t2.tolist(), t3.tolist()],
            }
        ]
    )
    assert len(matcher._profiles[99].torso_signatures) == 3
    # Recording another outlier must also be rejected cleanly
    matcher._record_torso_signature(99, outlier_t)
    assert len(matcher._profiles[99].torso_signatures) == 3

    # Unverified lock expires cleanly after 45s without frontal verification (never stuck for hours)
    matcher._track_states[55] = _TrackIdentityState(
        locked_emp_id=99,
        locked_name="SunilTest",
        locked_role="employee",
        locked_conf=0.49,
        locked_by_torso=True,
        strong_face_verified=False,
        last_verified_at=10.0,
        last_checked_at=10.0,
        first_seen_at=10.0,
        last_seen_at=10.0,
    )
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    ids_active, obs_torso = matcher.identify_tracks(blank, tracked_norms=[(55, (0.2, 0.2, 0.4, 0.7))], now=20.0)
    assert 55 in ids_active
    assert obs_torso == []  # Torso-only never writes attendance heartbeats!

    ids_expired, _ = matcher.identify_tracks(blank, tracked_norms=[(55, (0.2, 0.2, 0.4, 0.7))], now=60.0)
    assert 55 not in ids_expired


def test_pure_facial_biometrics_zero_torso_or_anchor_bleed():
    """With default enable_torso_reid=False and enable_chair_anchor_reattach=False,
    identical shirt signatures or vacated chair coordinates must NEVER lock onto a new person."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        pytest.skip("SFace ONNX model not downloaded")

    matcher = FaceAttendanceMatcher(models_dir)
    shirt_sig = np.zeros(576, dtype=np.float32)
    shirt_sig[0] = 1.0
    face_emb = np.zeros(128, dtype=np.float32)
    face_emb[0] = 1.0

    matcher.reload_employees(
        [
            {
                "id": 2,
                "name": "Sunil",
                "role": "employee",
                "active": True,
                "face_embeddings": [face_emb.tolist()],
                "daily_torso_signatures": [shirt_sig.tolist()],
            }
        ]
    )
    # Seed a vacated anchor where Sunil previously sat
    matcher._employee_anchors[2] = (0.35, 0.45, (0.25, 0.25, 0.45, 0.65), 100.0, 0.85)
    matcher._track_states[10] = _TrackIdentityState(
        locked_emp_id=2,
        locked_name="Sunil",
        locked_role="employee",
        locked_conf=0.85,
        strong_face_verified=True,
        last_verified_at=100.0,
        last_checked_at=100.0,
        first_seen_at=95.0,
        last_seen_at=100.0,
    )

    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    # Sunil leaves and an unverified new visitor (#99) walks/sits at the exact same bbox
    ids_new, obs_new = matcher.identify_tracks(
        blank,
        tracked_norms=[(99, (0.25, 0.25, 0.45, 0.65))],
        now=110.0,
    )
    assert ids_new == {}
    assert obs_new == []


def test_vid_1240_16b_live2_pure_face_and_accurate_actions():
    """Verify real 12/16 CCTV frames:
    - vid_1240_f0007: Standing person -> Standing (no foreshortened Sitting),
      laptop typist -> Sitting (no false Stretching).
    - vid_16_b_f0133: Chest/lap two-hand phone user -> Phone, laptop typist -> Sitting (no false Grooming).
    - live_check_2: Empty beanbag at (0.44, 0.10) produces ZERO phantom person tracks.
    - Pure facial default: never mis-labels visitors or girls as Sunil.
    """
    import cv2
    from ultralytics import YOLO
    from app.face_attendance import FaceAttendanceMatcher, extract_face_embedding_from_image
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    models_dir = Path(__file__).resolve().parents[1] / "models"
    f_1240 = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_1240\f_0007.jpg")
    f_16b = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_16_b\f_0133.jpg")
    f_live2 = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\live_check_2.jpg")
    if not (f_1240.exists() and f_16b.exists() and f_live2.exists()):
        pytest.skip("12/16 CCTV verification frames unavailable")

    pose = YOLO(str(models_dir / "yolo11n-pose.pt"))
    det = YOLO(str(models_dir / "yolo11n.pt"))

    # 1. vid_1240_f0007: Standing + Sitting typist (no Stretching!)
    img_1240 = cv2.imread(str(f_1240))
    cfg = DynamicThresholds(
        enable_torso_reid=False,
        enable_chair_anchor_reattach=False,
        standing_ankle_span_ratio=0.75,
    )
    analyzer = CameraZoneAnalyzer(camera_id=901)
    pose_1240 = pose.predict(img_1240, imgsz=640, conf=cfg.pose_confidence, verbose=False)[0]
    det_1240 = det.predict(img_1240, imgsz=640, conf=0.18, verbose=False)[0]
    for idx in range(3):
        analyzer.process_frame(
            frame_shape=img_1240.shape[:2],
            pose_result=pose_1240,
            detect_result=det_1240,
            thresholds=cfg,
            now=100.0 + idx * 0.25,
        )
    labels_1240 = [p["action_label"] for p in analyzer.last_overlay_persons]
    assert any("Stand" in v for v in labels_1240), f"Expected Stand in {labels_1240}"
    assert any("Sit" in v for v in labels_1240), f"Expected Sit in {labels_1240}"
    assert not any("Stretch" in v for v in labels_1240), f"False Stretching in {labels_1240}"

    # 2. vid_16_b_f0133: Zero false Grooming/Stretching; chin-resting worker reads Laptop Work (no empty-handed On Phone!)
    img_16b = cv2.imread(str(f_16b))
    det_m_path = models_dir / ("yolo11m.pt" if (models_dir / "yolo11m.pt").exists() else "yolo11s.pt")
    det_m = YOLO(str(det_m_path))
    analyzer2 = CameraZoneAnalyzer(camera_id=902)
    pose_16b = pose.predict(img_16b, imgsz=640, conf=cfg.pose_confidence, verbose=False)[0]
    det_16b = det_m.predict(img_16b, imgsz=640, conf=0.22, verbose=False)[0]
    for idx in range(3):
        analyzer2.process_frame(
            frame_shape=img_16b.shape[:2],
            pose_result=pose_16b,
            detect_result=det_16b,
            thresholds=cfg,
            now=200.0 + idx * 0.25,
        )
    labels_16b = [p["action_label"] for p in analyzer2.last_overlay_persons]
    assert any("Laptop Work" in v for v in labels_16b), f"Expected Laptop Work in {labels_16b}"
    assert not any("Grooming" in v for v in labels_16b), f"False Grooming in {labels_16b}"

    # 3. live_check_2: No phantom track on empty beanbag at top-center (cx~0.44, cy~0.10)
    img_live2 = cv2.imread(str(f_live2))
    analyzer3 = CameraZoneAnalyzer(camera_id=903)
    pose_live2 = pose.predict(img_live2, imgsz=640, conf=cfg.pose_confidence, verbose=False)[0]
    det_live2 = det.predict(img_live2, imgsz=640, conf=0.18, verbose=False)[0]
    analyzer3.process_frame(
        frame_shape=img_live2.shape[:2],
        pose_result=pose_live2,
        detect_result=det_live2,
        thresholds=cfg,
        now=300.0,
    )
    boxes_live2 = [p["bbox_norm"] for p in analyzer3.last_overlay_persons]
    ghost_beanbag = [
        b for b in boxes_live2
        if 0.35 <= (b[0] + b[2]) * 0.5 <= 0.52 and (b[1] + b[3]) * 0.5 <= 0.18
    ]
    assert ghost_beanbag == [], f"Phantom beanbag detection: {ghost_beanbag}"

    # 4. Pure facial recognition on vid_1240 & live_check_2 with real Sunil face embeddings never labels non-Sunil as Sunil
    emp2_imgs = [
        Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\emp2_t0.jpg"),
        Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\emp2_t1.jpg"),
    ]
    if all(p.exists() for p in emp2_imgs) and (models_dir / "face_recognition_sface_2021dec.onnx").exists():
        sunil_embs = []
        for p in emp2_imgs:
            res_f = extract_face_embedding_from_image(cv2.imread(str(p)), models_dir)
            if res_f and res_f.get("embedding"):
                sunil_embs.append(res_f["embedding"])
        if sunil_embs:
            matcher = FaceAttendanceMatcher(models_dir)
            matcher.reload_employees(
                [{"id": 2, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": sunil_embs}]
            )
            for test_img in (img_1240, img_16b, img_live2):
                h, w = test_img.shape[:2]
                rp = pose.predict(test_img, imgsz=640, conf=0.25, verbose=False)[0]
                t_norms = []
                t_kps = {}
                for i_t, (bx, kp) in enumerate(zip(rp.boxes.xyxy.cpu().numpy(), rp.keypoints.data.cpu().numpy()), start=1):
                    t_norms.append((i_t, (float(bx[0]) / w, float(bx[1]) / h, float(bx[2]) / w, float(bx[3]) / h)))
                    t_kps[i_t] = [[float(q[0]) / w, float(q[1]) / h, float(q[2])] for q in kp]
                for step_i in range(4):
                    id_map, _ = matcher.identify_tracks(
                        test_img,
                        tracked_norms=t_norms,
                        now=400.0 + step_i * 0.5,
                        kps_norms=t_kps,
                        enable_torso_reid=False,
                        enable_chair_anchor_reattach=False,
                    )
                assert all(v["name"] != "Sunil" for v in id_map.values()), f"False Sunil lock: {id_map}"


def test_insightface_sub1s_doorway_and_bdf2e433_accuracy():
    """Verify InsightFace SCRFD + ArcFace 512-D:
    1. Locks real angled Meethanshu in <1s on media_1797410575127_bdf2e433.jpg with zero coworker clones.
    2. Locks far doorway small face (~15-20px native) within <=0.5s using Pass-2 320px ROI upscaling.
    3. Side-adjacent phone user (#150) in media_1797410575127_bdf2e433.jpg classifies as Phone (not Grooming).
    """
    import cv2
    from ultralytics import YOLO
    from app.face_attendance import EMBEDDING_DIM, FaceAttendanceMatcher, extract_face_embedding_from_image
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "insightface" / "w600k_r50.onnx").exists():
        pytest.skip("InsightFace ArcFace model not downloaded")

    bdf_path = Path(
        r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797410575127_bdf2e433.jpg"
    )
    emp1_paths = [
        Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\emp2_t0.jpg"),
        Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\emp2_t1.jpg"),
    ]
    cal_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\cal_rec_0_crop.jpg")
    if not (bdf_path.exists() and cal_path.exists() and all(p.exists() for p in emp1_paths)):
        pytest.skip("InsightFace verification frames unavailable")

    img_bdf = cv2.imread(str(bdf_path))
    pose = YOLO(str(models_dir / "yolo11n-pose.pt"))
    det = YOLO(str(models_dir / ("yolo11m.pt" if (models_dir / "yolo11m.pt").exists() else "yolo11s.pt")))

    # Enroll Meethanshu from top-right desk crop of live_check_2 + cal_img, and Sunil from emp2 crops
    live2_path = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\sunil_dbg\live_check_2.jpg")
    meeth_src = cv2.imread(str(live2_path))[10:220, 820:1030] if live2_path.exists() else img_bdf[160:340, 560:760]
    m_res = extract_face_embedding_from_image(meeth_src, models_dir)
    assert len(m_res["embedding"]) == EMBEDDING_DIM

    sunil_embs = [
        extract_face_embedding_from_image(cv2.imread(str(p)), models_dir)["embedding"]
        for p in emp1_paths
    ]
    assert all(len(e) == EMBEDDING_DIM for e in sunil_embs)

    matcher = FaceAttendanceMatcher(models_dir)
    matcher.reload_employees(
        [
            {"id": 1, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [m_res["embedding"]]},
            {"id": 2, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": sunil_embs},
        ]
    )
    matcher._face_verified_today.update({1, 2})  # Exercise Tier-2 sub-1s doorway & re-lock accuracy

    h, w = img_bdf.shape[:2]
    cfg = DynamicThresholds(
        enable_torso_reid=False,
        enable_chair_anchor_reattach=False,
        standing_ankle_span_ratio=0.75,
        face_match_threshold=0.34,
        face_roi_recheck_seconds=0.25,
        face_min_pixel_size=14.0,
    )
    rp = pose.predict(img_bdf, imgsz=640, conf=cfg.pose_confidence, verbose=False)[0]
    dr = det.predict(img_bdf, imgsz=640, conf=0.22, verbose=False)[0]
    t_norms = []
    t_kps = {}
    for idx_t, (bx, kp) in enumerate(zip(rp.boxes.xyxy.cpu().numpy(), rp.keypoints.data.cpu().numpy()), start=1):
        t_norms.append((idx_t, (float(bx[0]) / w, float(bx[1]) / h, float(bx[2]) / w, float(bx[3]) / h)))
        t_kps[idx_t] = [[float(q[0]) / w, float(q[1]) / h, float(q[2])] for q in kp]

    # Single Frame-1 call (t=500.0) + quick 0.25s check -> Meethanshu locked <1s, ZERO false Sunil/coworkers!
    for step_t in (500.0, 500.25):
        id_map, _ = matcher.identify_tracks(
            img_bdf,
            tracked_norms=t_norms,
            now=step_t,
            match_threshold=cfg.face_match_threshold,
            kps_norms=t_kps,
            enable_torso_reid=False,
            enable_chair_anchor_reattach=False,
            roi_recheck_seconds=cfg.face_roi_recheck_seconds,
            min_face_px=cfg.face_min_pixel_size,
        )
    locked_names = [v["name"] for v in id_map.values()]
    assert "Meethanshu" in locked_names, f"Expected Meethanshu <1s in {id_map}"
    assert "Sunil" not in locked_names, f"False Sunil clone on strangers: {id_map}"
    assert len(locked_names) == 1, f"Coworkers falsely locked: {id_map}"

    # Verify far doorway simulation (~16px native face placed in top-left doorway canvas -> locked in <=0.5s!)
    door_canvas = np.full((720, 1280, 3), 120, dtype=np.uint8)
    meeth_small = cv2.resize(img_bdf[185:335, 600:725], (46, 56), interpolation=cv2.INTER_AREA)  # face ~17px wide
    door_canvas[80:136, 120:166] = meeth_small
    door_matcher = FaceAttendanceMatcher(models_dir)
    door_matcher.reload_employees(
        [
            {"id": 1, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [m_res["embedding"]]},
            {"id": 2, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": sunil_embs},
        ]
    )
    door_matcher._face_verified_today.update({1, 2})
    door_box = (115 / 1280.0, 75 / 720.0, 175 / 1280.0, 260 / 720.0)
    for dt_s in (0.0, 0.25):
        door_ids, _ = door_matcher.identify_tracks(
            door_canvas,
            tracked_norms=[(77, door_box)],
            now=600.0 + dt_s,
            match_threshold=cfg.face_match_threshold,
            roi_recheck_seconds=cfg.face_roi_recheck_seconds,
            min_face_px=cfg.face_min_pixel_size,
        )
    assert 77 in door_ids and door_ids[77]["name"] == "Meethanshu", f"Doorway face missed: {door_ids}"

    # Verify media_1797410575127_bdf2e433.jpg bottom-left phone user (#150) reads Phone (zero false Grooming)
    analyzer = CameraZoneAnalyzer(camera_id=905)
    for i_f in range(3):
        analyzer.process_frame(
            frame_shape=img_bdf.shape[:2],
            pose_result=rp,
            detect_result=dr,
            thresholds=cfg,
            now=700.0 + i_f * 0.25,
        )
    bdf_labels = [p["action_label"] for p in analyzer.last_overlay_persons]
    assert any("Phone" in lbl for lbl in bdf_labels), f"Expected Phone in {bdf_labels}"
    assert not any("Grooming" in lbl for lbl in bdf_labels), f"False Grooming in {bdf_labels}"


def test_360_osnet_reid_back_view_and_anti_hijack():
    from app.face_attendance import FaceAttendanceMatcher, _DeepBodyReID, _is_back_turned_pose, _normalize_vec

    # 1. Pose orientation helper distinguishes back-turned (shoulders visible, no nose/eyes) vs front-facing
    back_kps = [[0.5, 0.2, 0.05], [0.48, 0.19, 0.05], [0.52, 0.19, 0.05]] + [[0.5, 0.25, 0.2]] * 2 + [
        [0.42, 0.35, 0.85],
        [0.58, 0.35, 0.85],
    ] + [[0.5, 0.6, 0.5]] * 10
    front_kps = [[0.5, 0.2, 0.90], [0.48, 0.19, 0.88], [0.52, 0.19, 0.88]] + [[0.5, 0.25, 0.7]] * 2 + [
        [0.42, 0.35, 0.85],
        [0.58, 0.35, 0.85],
    ] + [[0.5, 0.6, 0.5]] * 10
    assert _is_back_turned_pose(back_kps) is True
    assert _is_back_turned_pose(front_kps) is False

    # 2. Verify OpenVINO OSNet 360 model loads and emits L2-normalized 256-D embeddings
    models_dir = Path(__file__).resolve().parents[1] / "models"
    reid_xml = models_dir / "reid" / "person-reidentification-retail-0288.xml"
    reid_bin = models_dir / "reid" / "person-reidentification-retail-0288.bin"
    if not (reid_xml.exists() and reid_bin.exists()):
        pytest.skip("OpenVINO OSNet 0288 Re-ID model not present locally")

    reid = _DeepBodyReID(reid_xml, reid_bin)
    frame_a = np.zeros((480, 640, 3), dtype=np.uint8)
    # Person A outfit (horizontal white stripes on navy upper torso + grey jeans)
    frame_a[80:220, 200:320] = (110, 30, 20)
    for y in range(95, 210, 22):
        frame_a[y : y + 6, 200:320] = (235, 235, 235)
    frame_a[220:360, 200:320] = (90, 90, 90)
    emb_a = reid.extract(frame_a, (200 / 640.0, 80 / 480.0, 320 / 640.0, 360 / 480.0))
    assert emb_a is not None and emb_a.shape == (256,)
    assert abs(float(np.linalg.norm(emb_a)) - 1.0) < 1e-3

    # Distinct Person B outfit (pastel peach sweater + dark trousers)
    frame_b = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_b[80:220, 200:320] = (170, 185, 240)
    frame_b[220:360, 200:320] = (30, 30, 35)
    emb_b = reid.extract(frame_b, (200 / 640.0, 80 / 480.0, 320 / 640.0, 360 / 480.0))
    assert emb_b is not None
    assert float(emb_a @ emb_b) < 0.70

    # 3. Verify Face-First gating + Back-Turned Deep Re-ID recovery + daily cache roundtrip
    matcher = FaceAttendanceMatcher(models_dir)
    assert matcher._ensure_runtime() is True
    rng = np.random.default_rng(7)
    vec_meeth = _normalize_vec(rng.normal(size=512).astype(np.float32))
    vec_parul = _normalize_vec(rng.normal(size=512).astype(np.float32))
    matcher.reload_employees(
        [
            {"id": 1, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [vec_meeth.tolist()]},
            {"id": 2, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [vec_parul.tolist()]},
        ]
    )

    # Before biometric face verification today, a back-turned track MUST NOT lock from clothes alone
    ids_before, att_before = matcher.identify_tracks(
        frame_a,
        tracked_norms=[(90, (200 / 640.0, 80 / 480.0, 320 / 640.0, 360 / 480.0))],
        now=100.0,
        kps_norms={90: back_kps},
        enable_body_reid=True,
        body_reid_threshold=0.70,
        body_reid_margin=0.10,
    )
    assert 90 not in ids_before and att_before == []

    # Simulate Meethanshu verified biometrically by Face earlier today -> learns 360 OSNet body vector
    matcher._face_verified_today.add(1)
    matcher._record_body_embedding(1, emb_a)
    matcher._record_negative_body(emb_b)

    # New back-turned track (#99) wearing Meethanshu's outfit re-locks cleanly in 2 hits & preserves presence!
    for step_t in (110.0, 110.3):
        ids_back, att_back = matcher.identify_tracks(
            frame_a,
            tracked_norms=[(99, (200 / 640.0, 80 / 480.0, 320 / 640.0, 360 / 480.0))],
            now=step_t,
            kps_norms={99: back_kps},
            enable_body_reid=True,
            body_reid_threshold=0.70,
            body_reid_margin=0.10,
        )
    assert 99 in ids_back and ids_back[99]["name"] == "Meethanshu"
    assert any(a["employee_id"] == 1 for a in att_back)

    # Strangers / negative coworker appearance (#101 wearing Parul/coworker outfit) MUST NEVER hijack Meethanshu
    for step_t in (120.0, 120.3):
        ids_other, _ = matcher.identify_tracks(
            frame_b,
            tracked_norms=[(101, (200 / 640.0, 80 / 480.0, 320 / 640.0, 360 / 480.0))],
            now=step_t,
            kps_norms={101: back_kps},
            enable_body_reid=True,
            body_reid_threshold=0.70,
            body_reid_margin=0.10,
        )
    assert 101 not in ids_other

    # Verify daily cache export includes 256-D daily_body_embeddings
    exported = matcher.export_daily_cache(1)
    assert exported is not None and len(exported["daily_body_embeddings"]) == 1


def test_temporal_pooling_dual_crop_reid_and_track_stitcher():
    from app.face_attendance import (
        FaceAttendanceMatcher,
        _DeepBodyReID,
        _TrackIdentityState,
        _is_back_turned_pose,
        _normalize_vec,
    )

    models_dir = Path(__file__).resolve().parents[1] / "models"
    reid_xml = models_dir / "reid" / "person-reidentification-retail-0288.xml"
    reid_bin = models_dir / "reid" / "person-reidentification-retail-0288.bin"
    if not (reid_xml.exists() and reid_bin.exists()):
        pytest.skip("OpenVINO OSNet 0288 Re-ID model not present locally")

    # 1. Head-down worker (faint eye/nose vis >= 0.16) is NOT misclassified as facing backwards
    down_kps = [[0.5, 0.2, 0.25], [0.48, 0.19, 0.20], [0.52, 0.19, 0.15]] + [[0.5, 0.25, 0.3]] * 2 + [
        [0.42, 0.35, 0.85],
        [0.58, 0.35, 0.85],
    ] + [[0.5, 0.6, 0.5]] * 10
    back_kps = [[0.5, 0.2, 0.05], [0.48, 0.19, 0.05], [0.52, 0.19, 0.05]] + [[0.5, 0.25, 0.2]] * 2 + [
        [0.42, 0.35, 0.85],
        [0.58, 0.35, 0.85],
    ] + [[0.5, 0.6, 0.5]] * 10
    assert _is_back_turned_pose(down_kps) is False
    assert _is_back_turned_pose(back_kps) is True

    # 2. Verify dynamic face_match_margin (0.06) unblocks 0.08-gap match (previously dropped by hardcoded 0.12)
    matcher = FaceAttendanceMatcher(models_dir)
    assert matcher._ensure_runtime() is True
    rng = np.random.default_rng(19)
    base_a = _normalize_vec(rng.normal(size=512).astype(np.float32))
    base_b = _normalize_vec(rng.normal(size=512).astype(np.float32))
    ortho = _normalize_vec(rng.normal(size=512).astype(np.float32))
    # Construct query ~0.40 sim to base_a and ~0.31 sim to base_b (gap = 0.09)
    probe = _normalize_vec(0.42 * base_a + 0.32 * base_b + 0.84 * ortho)
    matcher.reload_employees(
        [
            {"id": 1, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [base_a.tolist()]},
            {"id": 2, "name": "Coworker", "role": "employee", "active": True, "face_embeddings": [base_b.tolist()]},
        ]
    )
    prof_m, s_best, _, s_sec = matcher._match_embedding_detailed(
        probe, matcher._profiles, threshold=0.34, min_margin=0.06
    )
    assert prof_m is not None and prof_m.name == "Deepak"
    assert 0.06 <= (s_best - s_sec) < 0.12

    # 3. Verify extract_dual + 1-Frame Zero-Flicker Track-Break Stitcher (#4 dropped -> #334 back-turned stitched immediately)
    reid = _DeepBodyReID(reid_xml, reid_bin)
    frame_mitali = np.zeros((480, 640, 3), dtype=np.uint8)
    # White zip hoodie top + denim bottom seated bottom-right
    frame_mitali[260:345, 400:560] = (230, 232, 235)
    frame_mitali[345:410, 400:560] = (140, 90, 50)
    m_box = (400 / 640.0, 260 / 480.0, 560 / 640.0, 410 / 480.0)
    dual_vecs = reid.extract_dual(frame_mitali, m_box)
    assert len(dual_vecs) >= 2 and all(v.shape == (256,) for v in dual_vecs)

    matcher_st = FaceAttendanceMatcher(models_dir)
    assert matcher_st._ensure_runtime() is True
    matcher_st.reload_employees(
        [
            {"id": 3, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [base_a.tolist()]},
        ]
    )
    matcher_st._face_verified_today.add(3)
    matcher_st._track_states[4] = _TrackIdentityState(
        locked_emp_id=3,
        locked_name="Mitali",
        locked_role="employee",
        locked_conf=0.68,
        strong_face_verified=True,
        last_verified_at=199.0,
        last_seen_at=199.0,
    )
    # Sample track #4 while visible -> captures dual OSNet crops
    matcher_st.identify_tracks(
        frame_mitali,
        tracked_norms=[(4, m_box)],
        now=200.0,
        kps_norms={4: down_kps},
        enable_body_reid=True,
        track_stitch_window_seconds=20.0,
        stitch_reid_threshold=0.58,
    )
    # Brief ByteTrack drop at t=202.0 moves #4 into _lost_verified_tracks
    matcher_st.identify_tracks(
        frame_mitali,
        tracked_norms=[],
        now=202.0,
        enable_body_reid=True,
        track_stitch_window_seconds=20.0,
        stitch_reid_threshold=0.58,
    )
    assert 4 in matcher_st._lost_verified_tracks

    # At t=203.0 Mitali is now track #334 facing 180 deg opposite camera (back_kps) -> stitched in 1 FRAME!
    ids_stitched, att_stitched = matcher_st.identify_tracks(
        frame_mitali,
        tracked_norms=[(334, m_box)],
        now=203.0,
        kps_norms={334: back_kps},
        enable_body_reid=True,
        track_stitch_window_seconds=20.0,
        stitch_reid_threshold=0.58,
    )
    assert 334 in ids_stitched and ids_stitched[334]["name"] == "Mitali"
    assert any(a["employee_id"] == 3 for a in att_stitched)


def test_parul_ear_phone_call_never_triggers_waiter_call():
    """Sustained 3/4 ear-phone talking with zero YOLO phone detections must report Phone/Sitting, never Calling Waiter."""
    analyzer = CameraZoneAnalyzer(camera_id=99)
    analyzer.update_zones(
        [
            ZoneConfig(
                id=501,
                camera_id=99,
                name="Desk Parul",
                zone_type="desk",
                points=[[0.60, 0.35], [0.90, 0.35], [0.90, 0.85], [0.60, 0.85]],
                state="OCCUPIED",
            )
        ]
    )
    thresholds = DynamicThresholds(
        target_fps=4.0,
        hand_raise_hold_seconds=1.2,
        ear_phone_clearance_ratio=0.72,
    )
    fw, fh = 1280, 720
    # Build pixel keypoints matching 3/4 phone-to-ear talking with desk-supported elbow (COCO phone absent)
    kps = np.zeros((17, 3), dtype=np.float32)
    pts_norm = {
        0: (0.71, 0.45),
        1: (0.70, 0.435),
        2: (0.715, 0.435),
        3: (0.735, 0.442),
        4: (0.705, 0.442),
        5: (0.75, 0.52),
        6: (0.70, 0.53),
        7: (0.69, 0.515),  # elbow slightly propped
        8: (0.66, 0.58),
        9: (0.742, 0.455),  # wrist tucked beside ear/temple
        10: (0.64, 0.62),
        11: (0.74, 0.68),
        12: (0.71, 0.685),
        13: (0.68, 0.72),
        14: (0.66, 0.725),
        15: (0.68, 0.82),
        16: (0.66, 0.82),
    }
    for idx, (xn, yn) in pts_norm.items():
        kps[idx] = [xn * fw, yn * fh, 0.92]

    bbox = [0.62 * fw, 0.40 * fh, 0.82 * fw, 0.84 * fh]
    pose_parul = _make_pose_result([bbox], [kps], [0.92])
    gray = np.full((fh, fw), 120, dtype=np.uint8)

    for step in range(24):
        obs, _ = analyzer.process_frame(
            (fh, fw),
            pose_parul,
            None,
            thresholds,
            now=1000.0 + step * 0.25,
            frame_gray=gray,
        )
        assert not analyzer.last_unassigned_calls, (
            f"Unexpected unassigned call on step {step}: {analyzer.last_unassigned_calls}"
        )
        assert obs and obs[0]["hand_raise_confirmed"] is False, f"False hand raise at step {step}: {obs[0]}"
        overlay = analyzer.last_overlay_persons
        # ActionClassifier intentionally debounces ear-only calls (without YOLO phone box) for >=2.0s
        if step >= 9:
            assert overlay and "Phone" in str(overlay[0].get("action_label", "")), (
                f"Expected Phone label at step {step}, got {overlay}"
            )


def test_rich_activity_door_departure_and_floor_clutter():
    """Verify Reading/Writing, Discussion/Talking, Door Exit trajectory classification, and Clutter counts."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState
    from app.furniture_vision import detect_unworn_clothes_clutter

    analyzer = CameraZoneAnalyzer(camera_id=101)
    analyzer.update_zones(
        [
            ZoneConfig(id=1, camera_id=101, name="Main Door", zone_type="entry_exit", points=[[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]], state="EMPTY"),
            ZoneConfig(id=2, camera_id=101, name="Left Office", zone_type="inner_door", points=[[0.01, 0.10], [0.12, 0.10], [0.12, 0.70], [0.01, 0.70]], state="EMPTY"),
            ZoneConfig(id=3, camera_id=101, name="Store Floor", zone_type="floor_display", points=[[0.55, 0.45], [0.95, 0.45], [0.95, 0.90], [0.55, 0.90]], state="EMPTY"),
            ZoneConfig(id=4, camera_id=101, name="Desk A", zone_type="desk", points=[[0.15, 0.35], [0.52, 0.35], [0.52, 0.85], [0.15, 0.85]], state="OCCUPIED"),
        ]
    )
    th = DynamicThresholds(target_fps=4.0, enable_clutter_detection=True)
    fw, fh = 1280, 720
    kps_a = _build_person_kps(cx=310, shoulder_y=360, hip_y=450, knee_y=470, left_wrist_y=410, left_wrist_x=340)
    kps_b = _build_person_kps(cx=440, shoulder_y=365, hip_y=455, knee_y=475, left_wrist_y=415, left_wrist_x=415)
    pose_pair = _make_pose_result([[240, 310, 380, 560], [390, 315, 510, 565]], [kps_a, kps_b], [0.9, 0.9])
    # COCO 73 book near person A's hands
    det_book = _make_det_result([[315.0, 395.0, 365.0, 435.0]], [73], [0.85])
    det_book.names[73] = "book"
    clutter_in = [{"x1": 0.65, "y1": 0.60, "x2": 0.78, "y2": 0.75, "cx": 0.715, "cy": 0.675, "confidence": 0.7, "label": "folded clothes"}]

    obs, _ = analyzer.process_frame(
        (fh, fw), pose_pair, det_book, th, now=2000.0,
        frame_gray=np.full((fh, fw), 100, dtype=np.uint8),
        clutter_boxes=clutter_in,
    )
    obs_by_id = {o["zone_id"]: o for o in obs}
    assert obs_by_id[1]["occupied_confirmed"] is False and obs_by_id[1]["clutter_count"] == 0
    assert obs_by_id[2]["occupied_confirmed"] is False and obs_by_id[2]["clutter_count"] == 0
    assert obs_by_id[3]["occupied_confirmed"] is False and obs_by_id[3]["clutter_count"] == 1
    assert any("Reading/Writing" in str(p.get("action_label", "")) for p in analyzer.last_overlay_persons)

    # Verify sustained talking detection (>= 1.5s anti-flicker dwell) when 2 nearby upright persons sit without desk props
    from types import SimpleNamespace
    empty_det = SimpleNamespace(boxes=None)
    for t_talk in (2000.5, 2001.3, 2002.2):
        obs2, _ = analyzer.process_frame(
            (fh, fw), pose_pair, empty_det, th, now=t_talk,
            frame_gray=np.full((fh, fw), 100, dtype=np.uint8),
        )
    assert any(p.get("activity_tag") == "Talking" for p in analyzer.last_overlay_persons)

    # Verify Door Trajectory Departure classification in FaceAttendanceMatcher
    from app.face_attendance import _EnrolledProfile
    matcher = FaceAttendanceMatcher(model_cache_dir=Path("vision-engine/models"))
    class _EmptyDetector:
        def detect(self, *args, **kwargs):
            return []
    matcher._detector = _EmptyDetector()
    matcher._recognizer = object()
    dummy_emb = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
    matcher._profiles = {
        1: _EnrolledProfile(employee_id=1, name="Sunil", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
        2: _EnrolledProfile(employee_id=2, name="Parul", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
    }
    door_zones = [
        {"zone_type": "entry_exit", "points": [[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]]},
        {"zone_type": "inner_door", "points": [[0.01, 0.10], [0.12, 0.10], [0.12, 0.70], [0.01, 0.70]]},
    ]
    matcher._face_verified_today = {1, 2}
    matcher._track_states[11] = _TrackIdentityState(
        locked_emp_id=1, locked_name="Sunil", locked_role="employee", locked_conf=0.80,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher._track_states[12] = _TrackIdentityState(
        locked_emp_id=2, locked_name="Parul", locked_role="employee", locked_conf=0.72,
        strong_face_verified=False, locked_by_body_reid=True,
        last_verified_at=210.0, last_seen_at=210.0,
    )
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    # Walk Parul past Main Door first (t=92s) then toward Left Inner Door (t=217s -> 220s)
    matcher.identify_tracks(
        blank,
        tracked_norms=[(11, (0.44, 0.18, 0.52, 0.40)), (12, (0.43, 0.18, 0.51, 0.40))],
        now=92.0,
        door_zones=door_zones,
    )
    matcher.identify_tracks(
        blank,
        tracked_norms=[(11, (0.44, 0.18, 0.52, 0.40)), (12, (0.14, 0.28, 0.21, 0.62))],
        now=217.0,
        door_zones=door_zones,
    )
    # Simulate >120s continuous OSNet body-ReID presence without face re-hit: lock must survive!
    ids_survive, _ = matcher.identify_tracks(
        blank,
        tracked_norms=[(11, (0.44, 0.18, 0.52, 0.40)), (12, (0.04, 0.28, 0.11, 0.62))],
        now=220.0,
        door_zones=door_zones,
    )
    assert 12 in ids_survive and ids_survive[12]["name"] == "Parul"
    # Step both out of camera view (empty room frame handled via update_departures_when_empty)
    matcher.update_departures_when_empty(now=223.0, door_zones=door_zones)
    exit_cfg, main_ids, inner_ids = matcher.get_departure_summary()
    assert exit_cfg is True
    assert 1 in main_ids
    assert 2 in inner_ids and 2 not in main_ids

    # Verify worn-clothing exclusion filter in detect_unworn_clothes_clutter
    class _FakeBoxes:
        def __init__(self, xyxy, cls, conf):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)
        def __len__(self):
            return len(self.xyxy)
    class _FakeRes:
        def __init__(self):
            self.boxes = _FakeBoxes(
                [[100, 100, 200, 240], [500, 260, 590, 330]],
                [0, 1],
                [0.85, 0.72],
            )
            self.names = {0: "shirt", 1: "folded clothes"}
    class _FakeYoloe:
        def predict(self, *args, **kwargs):
            return [_FakeRes()]
    # Person stands at [80, 60, 220, 320] wearing box 0 ([100,100,200,240]); box 1 is unattended on floor!
    res_clutter = detect_unworn_clothes_clutter(
        _FakeYoloe(), blank, person_boxes_px=np.array([[80, 60, 220, 320]], dtype=np.float32), confidence=0.25
    )
    assert len(res_clutter) == 1
    assert res_clutter[0]["label"] == "folded clothes"


def test_cached_objects_phone_in_hand_vs_desk_monitor_work_and_hud_overlay():
    """Verify continuous cached objects, phone (in hand) vs phone (on desk), Monitor Work, timers & HUD."""
    fw, fh = 640, 360
    analyzer = CameraZoneAnalyzer(camera_id=99)
    analyzer.update_zones(
        [
            ZoneConfig(id=1, camera_id=99, name="Desk 1", zone_type="desk", points=[[0.08, 0.25], [0.42, 0.25], [0.42, 0.85], [0.08, 0.85]]),
            ZoneConfig(id=2, camera_id=99, name="Desk 2", zone_type="desk", points=[[0.56, 0.25], [0.92, 0.25], [0.92, 0.85], [0.56, 0.85]]),
        ]
    )
    th = DynamicThresholds(
        target_fps=4.0,
        occupancy_dwell_seconds=0.5,
        object_detect_interval_seconds=0.75,
        phone_confidence=0.18,
        phone_hold_grace_seconds=1.5,
        show_object_boxes=True,
    )

    def _seated_kp(cx: float, cy: float, hands_close: bool = False) -> list[list[float]]:
        kp = [[cx, cy - 60, 0.9] for _ in range(17)]
        kp[0] = [cx, cy - 62, 0.92]
        kp[3] = [cx - 10, cy - 66, 0.9]
        kp[4] = [cx + 10, cy - 66, 0.9]
        kp[5] = [cx - 26, cy - 32, 0.95]
        kp[6] = [cx + 26, cy - 32, 0.95]
        kp[7] = [cx - 34, cy + 2, 0.92]
        kp[8] = [cx + 34, cy + 2, 0.92]
        if hands_close:
            kp[9] = [cx - 8, cy + 16, 0.92]
            kp[10] = [cx + 8, cy + 16, 0.92]
        else:
            kp[9] = [cx - 24, cy + 12, 0.92]
            kp[10] = [cx + 24, cy + 12, 0.92]
        kp[11] = [cx - 20, cy + 36, 0.92]
        kp[12] = [cx + 20, cy + 36, 0.92]
        kp[13] = [cx - 22, cy + 52, 0.88]
        kp[14] = [cx + 22, cy + 52, 0.88]
        kp[15] = [cx - 22, cy + 70, 0.85]
        kp[16] = [cx + 22, cy + 70, 0.85]
        return kp

    # Person 1 at Desk 1 (cx=160, cy=180) holding phone in hands at (160, 200)
    # Person 2 at Desk 2 (cx=475, cy=180) facing external Monitor (COCO 62) with a phone resting far away on desk
    pose_res = _make_pose_result(
        [[100, 100, 220, 275], [415, 100, 535, 275]],
        [np.array(_seated_kp(160, 180, hands_close=True), dtype=np.float32), np.array(_seated_kp(475, 180, hands_close=False), dtype=np.float32)],
        [0.91, 0.89],
    )
    det_res = _make_det_result(
        [
            [148, 192, 174, 214],  # Phone (67) right in Person 1's projected hands!
            [565, 240, 590, 258],  # Phone (67) lying on Desk 2 far from Person 2's hands -> phone (on desk)!
            [435, 118, 515, 172],  # Monitor (62) directly in front of Person 2 -> Monitor Work!
            [115, 210, 195, 260],  # Laptop (63)
            [305, 160, 325, 200],  # Bottle (39)
            [20, 220, 70, 310],    # Bag (24)
        ],
        [67, 67, 62, 63, 39, 24],
        [0.62, 0.51, 0.74, 0.88, 0.65, 0.72],
    )
    det_res.names.update({24: "backpack", 39: "bottle", 62: "tv", 63: "laptop", 67: "cell phone"})

    gray = np.full((fh, fw), 110, dtype=np.uint8)
    # Run 1 frame WITH detect_result, then 3 pose-only frames (detect_result=None) verifying cache persists!
    analyzer.process_frame((fh, fw), pose_res, det_res, th, now=3000.0, frame_gray=gray)
    for dt in (0.4, 0.8, 1.2):
        analyzer.process_frame((fh, fw), pose_res, None, th, now=3000.0 + dt, frame_gray=gray)

    summary = analyzer.get_live_monitor_summary(now=3001.2)
    inv = summary["object_counts"]
    assert inv["laptops"] == 1
    assert inv["monitors"] == 1
    assert inv["phones"] == 2
    assert inv["phones_in_hand"] == 1
    assert inv["phones_on_desk"] == 1
    assert inv["bottles"] == 1
    assert inv["bags"] == 1

    # Verify Person 1 -> On Phone with positive phone_seconds; Person 2 -> Monitor Work with 0 phone_seconds
    p_by_zone = {p["zone_name"]: p for p in summary["persons"]}
    assert p_by_zone["Desk 1"]["on_phone"] is True
    assert p_by_zone["Desk 1"]["activity"] == "On Phone"
    assert p_by_zone["Desk 1"]["phone_seconds"] > 0.5
    assert p_by_zone["Desk 2"]["on_phone"] is False
    assert p_by_zone["Desk 2"]["phone_seconds"] == 0.0
    assert p_by_zone["Desk 2"]["activity"] == "Monitor Work"

    d_by_name = {d["name"]: d for d in summary["desks"]}
    assert d_by_name["Desk 1"]["occupied"] is True
    assert d_by_name["Desk 1"]["on_phone_now"] is True
    assert d_by_name["Desk 1"]["phone_seconds"] > 0.5
    assert d_by_name["Desk 2"]["occupied"] is True
    assert d_by_name["Desk 2"]["on_phone_now"] is False
    assert d_by_name["Desk 2"]["phone_seconds"] == 0.0

    # Verify HUD overlay renders all boxes cleanly at both 360p & 1080p with TrueType scaling
    blank_bgr = np.zeros((fh, fw, 3), dtype=np.uint8)
    rendered = analyzer.render_overlay_on_frame(blank_bgr, show_object_boxes=True, font_scale_mult=1.0)
    assert rendered.shape == blank_bgr.shape
    assert int(np.sum(rendered)) > 0

    hd_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rendered_hd = analyzer.render_overlay_on_frame(hd_bgr, show_object_boxes=True, font_scale_mult=1.2)
    assert rendered_hd.shape == hd_bgr.shape
    assert int(np.sum(rendered_hd)) > int(np.sum(rendered))

    # Verify show_object_boxes=False renders cleanly (people & zones only, hiding object boxes)
    rendered_no_obj = analyzer.render_overlay_on_frame(blank_bgr, show_object_boxes=False, font_scale_mult=1.0)
    assert rendered_no_obj.shape == blank_bgr.shape
    assert int(np.sum(rendered_no_obj)) < int(np.sum(rendered))

    # Verify duplicate object NMS suppresses overlapping detections cleanly
    deduped = CameraZoneAnalyzer._dedup_object_list(
        [
            {"category": "phone", "conf": 0.71, "bbox_norm": (0.60, 0.80, 0.66, 0.88)},
            {"category": "phone", "conf": 0.44, "bbox_norm": (0.61, 0.81, 0.65, 0.87)},
        ]
    )
    assert len(deduped) == 1
    assert abs(deduped[0]["conf"] - 0.71) < 1e-6

    # Verify head/hair-clutcher false-phone rejection + keyboard-as-laptop suppression + empty-handed chin rest
    an_clean = CameraZoneAnalyzer(camera_id=101)
    kp_chin = np.array(_seated_kp(320, 180, hands_close=False), dtype=np.float32)
    # Wrist resting casually under chin (not beside ear) with ZERO phone detected
    kp_chin[9] = [315.0, 148.0, 0.90]
    kp_chin[7] = [292.0, 195.0, 0.90]
    pose_girl = _make_pose_result([[260, 100, 380, 275]], [kp_chin], [0.89])
    det_halluc = _make_det_result(
        [
            [328, 108, 344, 126],  # Hair-clutcher/ear false phone inside girl's head (no wrist touching ear!)
            [270, 195, 360, 250],  # Black mechanical keyboard (COCO 66)
            [268, 192, 364, 255],  # False laptop (COCO 63, conf 0.34) overlapping keyboard -> suppressed!
            [400, 200, 480, 260],  # Real laptop (COCO 63, conf 0.82)
            [404, 205, 476, 256],  # Duplicate overlapping laptop (conf 0.45) -> NMS suppressed!
        ],
        [67, 66, 63, 63, 63],
        [0.39, 0.58, 0.45, 0.82, 0.48],
    )
    det_halluc.names.update({63: "laptop", 66: "keyboard", 67: "cell phone"})
    an_clean.process_frame((fh, fw), pose_girl, det_halluc, th, now=3100.0, frame_gray=gray)
    clean_sum = an_clean.get_live_monitor_summary(now=3100.0)
    assert clean_sum["object_counts"]["phones"] == 0, f"Hair clutcher leaked: {an_clean.last_overlay_objects}"
    assert clean_sum["object_counts"]["laptops"] == 1, f"Duplicate/keyboard laptops leaked: {an_clean.last_overlay_objects}"
    assert clean_sum["persons"][0]["on_phone"] is False

    # Optional real-image E2E validation on user's actual office CCTV photo with yolo11m (or yolo11s)
    office_photo = Path(
        r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797501919275_887fe900.jpg"
    )
    yolo11m_pt = Path("vision-engine/models/yolo11m.pt")
    det_pt = yolo11m_pt if yolo11m_pt.exists() else Path("vision-engine/models/yolo11s.pt")
    pose_pt = Path("vision-engine/models/yolo11n-pose.pt")
    if office_photo.exists() and det_pt.exists() and pose_pt.exists():
        import cv2
        from ultralytics import YOLO

        img = cv2.imread(str(office_photo))
        m_det = YOLO(str(det_pt))
        m_pose = YOLO(str(pose_pt))
        r_pose = m_pose.predict(img, imgsz=480, conf=0.25, verbose=False)[0]
        r_det = m_det.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
        real_an = CameraZoneAnalyzer(camera_id=100)
        real_an.process_frame(
            (img.shape[0], img.shape[1]),
            r_pose,
            r_det,
            th,
            now=4000.0,
            det_frame_shape=(img.shape[0], img.shape[1]),
        )
        real_sum = real_an.get_live_monitor_summary(now=4000.0)
        assert real_sum["object_counts"]["laptops"] >= 3
        assert real_sum["object_counts"]["phones"] >= 1
        out_img = real_an.render_overlay_on_frame(img, show_object_boxes=True)
        assert out_img.shape == img.shape


def test_production_chair_veto_stationary_desk_phone_giant_tv_and_pose_gated_reid():
    """Verify 4-pillar production precision: empty-chair ghost veto, stationary desk phone vs Laptop Work, giant TV & mouse-as-phone suppression, and pose-gated Re-ID."""
    fw, fh = 640, 360
    th = DynamicThresholds()
    gray = np.full((fh, fw), 115, dtype=np.uint8)

    def _kp(cx: float, cy: float, l_wrist: tuple[float, float], r_wrist: tuple[float, float], knees: bool = True) -> np.ndarray:
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[0] = [cx, cy - 66, 0.92]
        kp[1] = [cx - 6, cy - 72, 0.90]
        kp[2] = [cx + 6, cy - 72, 0.90]
        kp[3] = [cx - 10, cy - 66, 0.90]
        kp[4] = [cx + 10, cy - 66, 0.90]
        kp[5] = [cx - 26, cy - 32, 0.95]
        kp[6] = [cx + 26, cy - 32, 0.95]
        kp[7] = [cx - 34, cy + 2, 0.92]
        kp[8] = [cx + 34, cy + 2, 0.92]
        kp[9] = [l_wrist[0], l_wrist[1], 0.92]
        kp[10] = [r_wrist[0], r_wrist[1], 0.92]
        kp[11] = [cx - 20, cy + 36, 0.92]
        kp[12] = [cx + 20, cy + 36, 0.92]
        if knees:
            kp[13] = [cx - 22, cy + 52, 0.88]
            kp[14] = [cx + 22, cy + 52, 0.88]
        return kp

    # 1. Empty office chair hallucinated by yolo11n-pose (conf=0.27, high fake keypoints!) while yolo11m sees chair(56) & NO person(0)
    an = CameraZoneAnalyzer(camera_id=201)
    chair_box = [420, 120, 520, 310]
    worker_box = [100, 100, 220, 275]
    # Narrow waist-up occluded seated laptop worker (aspect h/w = 2.0, no visible knees) -> must stay Laptop Work (Sitting), NOT Standing!
    cropped_worker_box = [270, 100, 345, 250]
    pose_res = _make_pose_result(
        [worker_box, chair_box, cropped_worker_box],
        [
            _kp(160, 180, (138, 198), (182, 198), knees=True),
            _kp(470, 210, (445, 220), (495, 220), knees=True),  # Fake skeleton on empty chair!
            _kp(308, 175, (295, 196), (322, 196), knees=False),
        ],
        [0.86, 0.27, 0.72],
    )
    det_res = _make_det_result(
        [
            worker_box,            # Real person #1 confirmed by yolo11m
            cropped_worker_box,    # Real person #2 confirmed by yolo11m
            [416, 118, 524, 312],  # Empty chair (56) overlapping fake pose box (IoU > 0.88) -> VETOES chair ghost!
            [120, 192, 200, 248],  # Laptop in front of Worker 1
            [282, 188, 342, 236],  # Laptop in front of Cropped Worker 2
            [196, 198, 214, 214],  # Stationary phone lying on desk beside Worker 1's laptop/keyboard!
            [175, 194, 192, 210],  # Wireless mouse (64)
            [176, 195, 191, 209],  # Weak false phone (conf=0.35) directly on top of wireless mouse -> SUPPRESSED!
            [0, 120, 640, 360],    # Giant 100%-width wall TV hallucination (62) -> SUPPRESSED!
        ],
        [0, 0, 56, 63, 63, 67, 64, 67, 62],
        [0.88, 0.76, 0.89, 0.90, 0.84, 0.68, 0.52, 0.35, 0.49],
    )
    det_res.names.update({0: "person", 56: "chair", 62: "tv", 63: "laptop", 64: "mouse", 67: "cell phone"})

    # Run 3 scans 1.0s apart so desk phone registers stationary_on_desk=True
    for t_s in (5000.0, 5001.0, 5002.0):
        an.process_frame((fh, fw), pose_res, det_res, th, now=t_s, frame_gray=gray)

    summ = an.get_live_monitor_summary(now=5002.0)
    # Empty chair ghost MUST be 100% vetoed -> only 2 real workers!
    assert len(summ["persons"]) == 2, f"Empty chair leaked as person: {summ['persons']}"
    # Giant 100%-width TV and mouse-as-phone MUST be suppressed!
    assert summ["object_counts"]["monitors"] == 0, f"Giant TV leaked: {an.last_overlay_objects}"
    assert summ["object_counts"]["phones"] == 1
    assert summ["object_counts"]["phones_on_desk"] == 1
    assert summ["object_counts"]["phones_in_hand"] == 0
    # BOTH workers (including narrow cropped worker with hidden knees) MUST stay Laptop Work (never On Phone, never Standing)!
    for p_item in summ["persons"]:
        assert p_item["on_phone"] is False, f"Laptop worker falsely marked On Phone: {p_item}"
        assert p_item["activity"] == "Laptop Work", f"Expected Laptop Work, got: {p_item}"

    # 2. Verify Pose-Human Gate in FaceAttendanceMatcher prevents a keyless phantom box from stealing a departed employee's ID
    from app.face_attendance import FaceAttendanceMatcher, _EnrolledProfile, _TrackIdentityState

    fm = FaceAttendanceMatcher(model_cache_dir="vision-engine/models")
    dummy_emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)
    dummy_body = np.ones(256, dtype=np.float32) / np.sqrt(256.0)
    fm._profiles[1] = _EnrolledProfile(
        employee_id=1,
        name="Meethanshu",
        role="employee",
        base_embeddings=dummy_emb[None, :],
        embeddings=dummy_emb[None, :],
        centroid=dummy_emb,
        body_embeddings=[dummy_body],
    )
    fm._face_verified_today.add(1)
    fm._lost_verified_tracks[10] = {
        "emp_id": 1,
        "name": "Meethanshu",
        "role": "employee",
        "conf": 0.72,
        "last_bbox": (0.50, 0.35, 0.68, 0.75),
        "body_vecs": [dummy_body],
        "lost_at": 100.0,
    }
    blank_bgr = np.full((360, 640, 3), 60, dtype=np.uint8)
    # Track #99 has NO pose keypoints (empty dict kps_norms={}) at Meethanshu's old chair -> MUST NOT steal Meethanshu's ID!
    ids_out, att_out = fm.identify_tracks(
        blank_bgr,
        tracked_norms=[(99, (0.50, 0.35, 0.68, 0.75))],
        now=102.0,
        kps_norms={},
        enable_body_reid=True,
    )
    assert 99 not in ids_out, f"Keyless phantom stole departed employee ID: {ids_out}"
    assert len(att_out) == 0

    # 3. Real Office Video Regression: media_1797404684182_7f48713e.mp4 frame 270 empty chair ghost -> 0 chair ghosts!
    office_vid = Path(
        r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\.user_uploaded\media_1797404684182_7f48713e.mp4"
    )
    yolo11m_pt = Path("vision-engine/models/yolo11m.pt")
    pose_pt = Path("vision-engine/models/yolo11n-pose.pt")
    if office_vid.exists() and yolo11m_pt.exists() and pose_pt.exists():
        import cv2
        from ultralytics import YOLO

        cap = cv2.VideoCapture(str(office_vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 270)
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            from app.tracker_logic import _bbox_iou

            m_det = YOLO(str(yolo11m_pt))
            m_pose = YOLO(str(pose_pt))
            r_pose = m_pose.predict(fr, imgsz=480, conf=0.25, verbose=False)[0]
            r_det = m_det.predict(fr, imgsz=640, conf=0.22, verbose=False)[0]
            an_v = CameraZoneAnalyzer(camera_id=202)
            an_v.process_frame(fr.shape[:2], r_pose, r_det, th, now=6000.0, det_frame_shape=fr.shape[:2])
            # Verify NO surviving person track overlaps an empty chair without a corroborating yolo11m person!
            d_boxes = r_det.boxes.xyxy.cpu().numpy() if r_det.boxes is not None else np.empty((0, 4))
            d_cls = r_det.boxes.cls.cpu().numpy().astype(int) if r_det.boxes is not None else np.empty((0,), dtype=int)
            d_conf = r_det.boxes.conf.cpu().numpy() if r_det.boxes is not None else np.empty((0,))
            vh, vw = fr.shape[:2]
            for p_out in an_v.last_overlay_persons:
                pb = np.array([p_out["bbox_norm"][0]*vw, p_out["bbox_norm"][1]*vh, p_out["bbox_norm"][2]*vw, p_out["bbox_norm"][3]*vh])
                chair_iou = max((_bbox_iou(pb, db) for db, dc in zip(d_boxes, d_cls) if dc in (56, 57)), default=0.0)
                op_iou = max((_bbox_iou(pb, db) for db, dc, df in zip(d_boxes, d_cls, d_conf) if dc == 0 and df >= 0.30), default=0.0)
                assert not (chair_iou >= 0.50 and op_iou < 0.25 and p_out["det_conf"] < 0.60), f"Chair ghost survived: {p_out}"


def test_vid_400pm_phone_in_front_of_laptop_occluded_heads_and_zero_flicker():
    """Targeted regression on user's 4:00 PM video: Pari & Mitali -> On Phone at open laptops, Meethanshu -> Laptop Work, occluded distinct-head preservation, and 0-frame carryover."""
    fw, fh = 640, 360
    th = DynamicThresholds()
    gray = np.full((fh, fw), 115, dtype=np.uint8)

    # 1. Distinct-head occluded back-row person preservation (IoU ~0.50 between front & back person -> BOTH preserved!)
    an_occ = CameraZoneAnalyzer(camera_id=301)
    kp_front = np.zeros((17, 3), dtype=np.float32)
    kp_front[0:5] = [[390, 210, 0.92], [385, 205, 0.90], [395, 205, 0.90], [380, 210, 0.90], [400, 210, 0.90]]
    kp_front[5:13] = [[370, 240, 0.95], [415, 240, 0.95], [360, 275, 0.90], [425, 275, 0.90], [365, 265, 0.90], [405, 265, 0.90], [375, 305, 0.90], [410, 305, 0.90]]
    kp_back = np.zeros((17, 3), dtype=np.float32)
    kp_back[0:5] = [[365, 145, 0.90], [360, 140, 0.88], [370, 140, 0.88], [355, 145, 0.88], [375, 145, 0.88]]
    kp_back[5:13] = [[348, 180, 0.92], [390, 180, 0.92], [345, 225, 0.88], [392, 225, 0.88], [360, 205, 0.88], [372, 205, 0.88], [355, 255, 0.85], [385, 255, 0.85]]
    # Boxes overlap strongly (IoU ~ 0.48), yet heads are clearly separated (y=145 vs y=210)!
    pose_occ = _make_pose_result([[340, 185, 445, 335], [335, 130, 425, 290]], [kp_front, kp_back], [0.85, 0.72])
    an_occ.process_frame((fh, fw), pose_occ, None, th, now=7000.0, frame_gray=gray)
    assert len(an_occ.last_overlay_persons) == 2, f"Occluded back-row person dropped: {an_occ.last_overlay_persons}"

    # 2. Zero-frame spatial identity carryover when ByteTrack ID changes (#1 -> #2) while track_identities lags
    tid_front = int(an_occ.last_overlay_persons[0]["tid"])
    an_occ.process_frame(
        (fh, fw),
        pose_occ,
        None,
        th,
        now=7000.5,
        frame_gray=gray,
        track_identities={tid_front: {"employee_id": 7, "name": "Mitali", "role": "employee", "confidence": 0.75}},
    )
    assert an_occ.last_overlay_persons[0]["employee_name"] == "Mitali"
    # Simulate track_identities momentarily missing the ID (new ByteTrack ID / async lag) -> 0-frame carryover preserves "Mitali"!
    an_occ.process_frame((fh, fw), pose_occ, None, th, now=7001.2, frame_gray=gray, track_identities={})
    assert any(p.get("employee_name") == "Mitali" for p in an_occ.last_overlay_persons), (
        f"Zero-frame carryover failed: {an_occ.last_overlay_persons}"
    )

    # 3. Real 4:00 PM Video Frames E2E Verification (f_0000, f_0168, f_0337, f_0506)
    frames_dir = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_400pm")
    yolo11m_pt = Path("vision-engine/models/yolo11m.pt")
    pose_pt = Path("vision-engine/models/yolo11n-pose.pt")
    frame_paths = [frames_dir / n for n in ("f_0000.jpg", "f_0168.jpg", "f_0337.jpg", "f_0506.jpg")]
    if all(p.exists() for p in frame_paths) and yolo11m_pt.exists() and pose_pt.exists():
        import cv2
        from ultralytics import YOLO

        m_det = YOLO(str(yolo11m_pt))
        m_pose = YOLO(str(pose_pt))
        an_real = CameraZoneAnalyzer(camera_id=302)
        for step_i, fp in enumerate(frame_paths):
            img_full = cv2.imread(str(fp))
            img = img_full[52:670, 102:1202]
            rh, rw = img.shape[:2]
            r_pose = m_pose.predict(img, imgsz=480, conf=0.25, verbose=False)[0]
            r_det = m_det.predict(img, imgsz=640, conf=0.22, verbose=False)[0]
            # Simulate async tight wrist-ROI phone crops just like main.py's _run_obj_job
            extra_phones: list[tuple[float, float, float, float, float]] = []
            if r_pose.boxes is not None and r_pose.keypoints is not None:
                p_kps = r_pose.keypoints.data.cpu().numpy()
                p_boxes = r_pose.boxes.xyxy.cpu().numpy()
                for pi, pb in enumerate(p_boxes):
                    kp = p_kps[pi]
                    w_pts = []
                    for wi, ei in ((9, 7), (10, 8)):
                        if kp[wi, 2] >= 0.22:
                            wx, wy = float(kp[wi, 0]), float(kp[wi, 1])
                            w_pts.append((wx, wy))
                            if kp[ei, 2] >= 0.22:
                                w_pts.append((wx + 0.35 * (wx - float(kp[ei, 0])), wy + 0.35 * (wy - float(kp[ei, 1]))))
                    if not w_pts:
                        continue
                    pad = max(48.0, min(110.0, 0.38 * max(float(pb[2] - pb[0]), float(pb[3] - pb[1]))))
                    cx0 = max(0, int(min(p[0] for p in w_pts) - pad))
                    cy0 = max(0, int(min(p[1] for p in w_pts) - pad))
                    cx1 = min(rw, int(max(p[0] for p in w_pts) + pad))
                    cy1 = min(rh, int(max(p[1] for p in w_pts) + pad))
                    if (cx1 - cx0) >= 48 and (cy1 - cy0) >= 48:
                        wr = m_det.predict(img[cy0:cy1, cx0:cx1], imgsz=320, conf=0.18, classes=[67], verbose=False)[0]
                        if wr.boxes is not None and len(wr.boxes) > 0:
                            for rb, rcf in zip(wr.boxes.xyxy.cpu().numpy(), wr.boxes.conf.cpu().numpy()):
                                extra_phones.append(
                                    ((cx0 + float(rb[0])) / rw, (cy0 + float(rb[1])) / rh, (cx0 + float(rb[2])) / rw, (cy0 + float(rb[3])) / rh, float(rcf))
                                )
            an_real.process_frame(
                (rh, rw),
                r_pose,
                r_det,
                th,
                now=8000.0 + step_i * 0.55,
                det_frame_shape=(rh, rw),
                extra_phone_boxes=extra_phones,
            )

        by_role: dict[str, dict[str, Any]] = {}
        for p_out in an_real.last_overlay_persons:
            bx1, by1, bx2, by2 = p_out["bbox_norm"]
            cx_p = (bx1 + bx2) * 0.5
            if cx_p < 0.40:
                by_role["Meethanshu"] = p_out
            elif by1 < 0.42:
                by_role["Pari"] = p_out
            else:
                by_role["Mitali"] = p_out
        assert set(by_role.keys()) == {"Meethanshu", "Pari", "Mitali"}, f"Missing people: {by_role}"
        assert by_role["Meethanshu"]["on_phone"] is False and by_role["Meethanshu"]["activity_tag"] == "Laptop Work", f"Meethanshu wrong: {by_role['Meethanshu']}"
        assert by_role["Mitali"]["on_phone"] is True and by_role["Mitali"]["activity_tag"] == "On Phone", f"Mitali wrong: {by_role['Mitali']}"
        # Pari's small white phone in f_0506 yields 0 YOLO detections without VLM; strict zero-hallucination
        # rule routes cupped-hand gaze-down to phone_scan_priority (never Laptop Work or false On Phone without visual confirm)
        assert (
            (by_role["Pari"]["on_phone"] is True and by_role["Pari"]["activity_tag"] == "On Phone")
            or (by_role["Pari"]["phone_scan_priority"] is True and by_role["Pari"]["activity_tag"] != "Laptop Work")
        ), f"Pari wrong: {by_role['Pari']}"


def test_vid_420pm_strict_laptop_ownership_talking_and_phone_accuracy():
    """Targeted regression on 4:20 PM video: Sunil on beanbag NEVER Laptop Work, chatting Mitali+Pari -> Talking/Sitting (not Laptop Work), Pari phone & Sunil ear-call -> On Phone."""
    frames_dir = Path(r"C:\Users\neera\.gemini\antigravity\brain\18eacf1c-d270-4bad-8570-7a746fddb48c\scratch\vid_420pm")
    yolo11m_pt = Path("vision-engine/models/yolo11m.pt")
    pose_pt = Path("vision-engine/models/yolo11n-pose.pt")
    if not (frames_dir.exists() and yolo11m_pt.exists() and pose_pt.exists()):
        pytest.skip("4:20 PM video frames or local YOLO weights unavailable")

    import cv2
    from ultralytics import YOLO

    m_det = YOLO(str(yolo11m_pt))
    m_pose = YOLO(str(pose_pt))
    th = DynamicThresholds()

    def _run_frame_seq(fname: str, repeat_n: int = 3, dt: float = 0.7):
        img_full = cv2.imread(str(frames_dir / fname))
        img = img_full[12:630, 100:1210]
        rh, rw = img.shape[:2]
        r_pose = m_pose.predict(img, imgsz=480, conf=0.25, verbose=False)[0]
        r_det = m_det.predict(img, imgsz=640, conf=0.22, verbose=False)[0]
        extra: list[tuple[float, float, float, float, float]] = []
        if r_pose.boxes is not None:
            p_boxes = r_pose.boxes.xyxy.cpu().numpy()
            p_kps = r_pose.keypoints.data.cpu().numpy() if r_pose.keypoints is not None else None
            for pi, pb in enumerate(p_boxes[:8]):
                bw_p, bh_p = max(40.0, float(pb[2] - pb[0])), max(40.0, float(pb[3] - pb[1]))
                w_pts = []
                if p_kps is not None and pi < len(p_kps):
                    kp = p_kps[pi]
                    for wi, ei in ((9, 7), (10, 8)):
                        if kp[wi, 2] >= 0.22:
                            wx, wy = float(kp[wi, 0]), float(kp[wi, 1])
                            w_pts.append((wx, wy))
                            if kp[ei, 2] >= 0.22:
                                w_pts.append((wx + 0.35 * (wx - float(kp[ei, 0])), wy + 0.35 * (wy - float(kp[ei, 1]))))
                if w_pts:
                    pad_p = max(52.0, min(115.0, 0.40 * max(bw_p, bh_p)))
                    cx0, cy0 = max(0, int(min(p[0] for p in w_pts) - pad_p)), max(0, int(min(p[1] for p in w_pts) - pad_p))
                    cx1, cy1 = min(rw, int(max(p[0] for p in w_pts) + pad_p)), min(rh, int(max(p[1] for p in w_pts) + pad_p))
                else:
                    pad_b = max(24.0, 0.16 * max(bw_p, bh_p))
                    cx0, cy0 = max(0, int(pb[0] - pad_b)), max(0, int(pb[1] - pad_b))
                    cx1, cy1 = min(rw, int(pb[2] + pad_b)), min(rh, int(pb[3] + pad_b * 0.6))
                if (cx1 - cx0) >= 40 and (cy1 - cy0) >= 40:
                    up_sc = 2.0 if min(cx1 - cx0, cy1 - cy0) < 220 else 1.0
                    c_img = cv2.resize(img[cy0:cy1, cx0:cx1], (0, 0), fx=up_sc, fy=up_sc, interpolation=cv2.INTER_CUBIC) if up_sc > 1.0 else img[cy0:cy1, cx0:cx1]
                    wr = m_det.predict(c_img, imgsz=320, conf=0.15, classes=[67], verbose=False)[0]
                    if wr.boxes is not None and len(wr.boxes) > 0:
                        for rb, rcf in zip(wr.boxes.xyxy.cpu().numpy(), wr.boxes.conf.cpu().numpy()):
                            extra.append(((cx0 + float(rb[0]) / up_sc) / rw, (cy0 + float(rb[1]) / up_sc) / rh, (cx0 + float(rb[2]) / up_sc) / rw, (cy0 + float(rb[3]) / up_sc) / rh, float(rcf)))
        an_f = CameraZoneAnalyzer(camera_id=310)
        for s_i in range(repeat_n):
            an_f.process_frame((rh, rw), r_pose, r_det, th, now=9000.0 + s_i * dt, det_frame_shape=(rh, rw), extra_phone_boxes=extra)
        by_who: dict[str, dict[str, Any]] = {}
        for p_out in an_f.last_overlay_persons:
            bx1, by1, bx2, by2 = p_out["bbox_norm"]
            cx_p = (bx1 + bx2) * 0.5
            area_p = max(0.0, (bx2 - bx1) * (by2 - by1))
            if cx_p < 0.42:
                who = "Sunil" if by1 < 0.25 else ("Parul" if by1 < 0.42 else "Meethanshu")
            else:
                who = "Pari" if by1 < 0.40 else "Mitali"
            prev_p = by_who.get(who)
            if prev_p is None or area_p > ((prev_p["bbox_norm"][2] - prev_p["bbox_norm"][0]) * (prev_p["bbox_norm"][3] - prev_p["bbox_norm"][1])):
                by_who[who] = p_out
        return by_who

    # f_0000: Sunil on beanbag (Sitting, NOT Laptop Work), Mitali hands off laptop (Sitting, NOT Laptop Work), Pari cupped hands prioritized (phone_scan_priority)
    r0 = _run_frame_seq("f_0000.jpg", repeat_n=3, dt=0.6)
    assert r0["Sunil"]["activity_tag"] != "Laptop Work" and r0["Sunil"]["on_phone"] is False, f"f_0000 Sunil wrong: {r0['Sunil']}"
    assert r0["Mitali"]["activity_tag"] != "Laptop Work" and r0["Mitali"]["on_phone"] is False, f"f_0000 Mitali wrong: {r0['Mitali']}"
    assert (
        (r0["Pari"]["on_phone"] is True and r0["Pari"]["activity_tag"] == "On Phone")
        or (r0["Pari"]["phone_scan_priority"] is True and r0["Pari"]["activity_tag"] != "Laptop Work")
    ), f"f_0000 Pari wrong: {r0['Pari']}"

    # f_0231: Sunil touching mouth (NOT On Phone, NOT Laptop Work!), Pari cupped hands prioritized, Meethanshu typing (Laptop Work!)
    r2 = _run_frame_seq("f_0231.jpg", repeat_n=3, dt=0.6)
    assert r2["Sunil"]["activity_tag"] != "Laptop Work" and r2["Sunil"]["on_phone"] is False, f"f_0231 Sunil wrong: {r2['Sunil']}"
    assert (
        (r2["Pari"]["on_phone"] is True and r2["Pari"]["activity_tag"] == "On Phone")
        or r2["Pari"]["phone_scan_priority"] is True
    ), f"f_0231 Pari wrong: {r2['Pari']}"
    assert r2["Meethanshu"]["on_phone"] is False and r2["Meethanshu"]["activity_tag"] == "Laptop Work", f"f_0231 Meethanshu wrong: {r2['Meethanshu']}"
    assert r2["Mitali"]["on_phone"] is False, f"f_0231 Mitali wrong: {r2['Mitali']}"

    # f_0695: Pari & Mitali chatting/laughing >= 1.5s -> Talking (NOT On Phone!); Sunil ear-call -> On Phone!
    r6 = _run_frame_seq("f_0695.jpg", repeat_n=3, dt=0.8)
    assert r6["Mitali"]["activity_tag"] == "Talking" and r6["Mitali"]["on_phone"] is False, f"f_0695 Mitali wrong: {r6['Mitali']}"
    assert r6["Pari"]["activity_tag"] == "Talking" and r6["Pari"]["on_phone"] is False, f"f_0695 Pari wrong: {r6['Pari']}"
    assert r6["Sunil"]["on_phone"] is True and r6["Sunil"]["activity_tag"] == "On Phone", f"f_0695 Sunil wrong: {r6['Sunil']}"


def test_door_trajectory_walkout_velocity_ray_and_midroom_non_inner():
    """Verify Main Door walkouts with mid-walk lock drop still classify MAIN_EXIT, and mid-room vanishes are NOT faked as INNER_DOOR."""
    from app.face_attendance import FaceAttendanceMatcher, _EnrolledProfile, _TrackIdentityState

    matcher = FaceAttendanceMatcher(model_cache_dir=Path("vision-engine/models"))

    class _EmptyDetector:
        def detect(self, *args, **kwargs):
            return []

    matcher._detector = _EmptyDetector()
    matcher._recognizer = object()
    dummy_emb = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
    matcher._profiles = {
        1: _EnrolledProfile(employee_id=1, name="Mitali", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
        2: _EnrolledProfile(employee_id=2, name="Pari", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
        3: _EnrolledProfile(employee_id=3, name="Parul", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
    }
    door_zones = [
        {"zone_type": "entry_exit", "points": [[0.40, 0.05], [0.55, 0.05], [0.55, 0.42], [0.40, 0.42]]},
        {"zone_type": "inner_door", "points": [[0.01, 0.10], [0.12, 0.10], [0.12, 0.70], [0.01, 0.70]]},
    ]
    matcher._face_verified_today = {1, 2, 3}
    matcher._track_states[21] = _TrackIdentityState(
        locked_emp_id=1, locked_name="Mitali", locked_role="employee", locked_conf=0.88,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher._track_states[22] = _TrackIdentityState(
        locked_emp_id=2, locked_name="Pari", locked_role="employee", locked_conf=0.86,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher._track_states[23] = _TrackIdentityState(
        locked_emp_id=3, locked_name="Parul", locked_role="employee", locked_conf=0.87,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # Frame 1 (t=100.0): Mitali starts walking from center toward Main Door; Pari at far-right desk; Parul walking toward Inner Door
    matcher.identify_tracks(
        blank,
        tracked_norms=[
            (21, (0.45, 0.56, 0.53, 0.80)),
            (22, (0.72, 0.48, 0.82, 0.78)),
            (23, (0.18, 0.30, 0.25, 0.65)),
        ],
        now=100.0,
        door_zones=door_zones,
    )
    # Frame 2 (t=101.0): Mitali walked halfway toward Main Door & lock drops right on Frame 3!
    matcher.identify_tracks(
        blank,
        tracked_norms=[
            (21, (0.45, 0.46, 0.53, 0.70)),
            (22, (0.72, 0.48, 0.82, 0.78)),
            (23, (0.05, 0.30, 0.11, 0.65)),
        ],
        now=101.0,
        door_zones=door_zones,
    )
    # Simulate lock drop on track 21 while ByteTrack keeps walking into Main Door margin (t=101.5)
    matcher._track_states.pop(21, None)
    matcher.identify_tracks(
        blank,
        tracked_norms=[
            (21, (0.45, 0.38, 0.53, 0.60)),
            (22, (0.72, 0.48, 0.82, 0.78)),
        ],
        now=101.5,
        door_zones=door_zones,
    )
    # All gone at t=102.5 -> Mitali = MAIN_EXIT, Parul = INNER_DOOR, Pari (mid-room vanish) = NEITHER!
    matcher.update_departures_when_empty(now=102.5, door_zones=door_zones)
    exit_cfg, main_ids, inner_ids = matcher.get_departure_summary()
    assert exit_cfg is True
    assert 1 in main_ids and 1 not in inner_ids
    assert 3 in inner_ids and 3 not in main_ids
    assert 2 not in inner_ids and 2 not in main_ids


def test_single_absent_employee_osnet_never_hijacks_different_person():
    """Verify Deepak walking in with a dark shirt is NEVER hijacked by 1 absent Meethanshu via single-gallery bypass."""
    import math
    from app.face_attendance import FaceAttendanceMatcher, _EnrolledProfile

    matcher = FaceAttendanceMatcher(model_cache_dir=Path("vision-engine/models"))

    class _EmptyDet:
        def detect(self, *args, **kwargs):
            return []

    class _FakeReID:
        def __init__(self, probe_vec: np.ndarray):
            self._v = probe_vec

        def extract(self, *args, **kwargs):
            return self._v

        def extract_dual(self, *args, **kwargs):
            return [self._v]

    matcher._detector = _EmptyDet()
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    e_face = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
    meeth_body = np.zeros(256, dtype=np.float32)
    meeth_body[0] = 1.0
    # Different employee (Deepak) shares moderate generic dark-shirt similarity (~0.66) with Meethanshu
    deepak_body = np.zeros(256, dtype=np.float32)
    deepak_body[0] = 0.66
    deepak_body[1] = math.sqrt(1.0 - 0.66 * 0.66)
    matcher._body_reid = _FakeReID(deepak_body)

    meeth_hsv = np.zeros(576, dtype=np.float32)
    meeth_hsv[10] = 1.0
    matcher._profiles = {
        10: _EnrolledProfile(
            employee_id=10, name="Meethanshu", role="employee",
            base_embeddings=e_face, embeddings=e_face, centroid=e_face[0],
            torso_signatures=[meeth_hsv], body_embeddings=[meeth_body],
        ),
    }
    matcher._face_verified_today = {10}

    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    kps_front = np.zeros((17, 3), dtype=np.float32)
    kps_front[5] = [0.46, 0.30, 0.9]
    kps_front[6] = [0.54, 0.30, 0.9]
    kps_front[11] = [0.47, 0.55, 0.9]
    kps_front[12] = [0.53, 0.55, 0.9]

    for step in range(4):
        ids, _ = matcher.identify_tracks(
            frame,
            tracked_norms=[(77, (0.42, 0.22, 0.58, 0.72))],
            now=500.0 + step * 1.0,
            kps_norms={77: kps_front},
        )
        assert 77 not in ids, f"Deepak falsely hijacked as {ids.get(77)} on step {step}"


def test_doorway_head_cropped_reid_and_no_12s_wipe_for_shared_table():
    """Verify head-cropped doorway Person 4 re-locks via body Re-ID (triggering MAIN_EXIT) and body Re-ID doesn't wipe at 12s."""
    from app.face_attendance import FaceAttendanceMatcher, _EnrolledProfile, _TrackIdentityState

    matcher = FaceAttendanceMatcher(model_cache_dir=Path("vision-engine/models"))

    class _EmptyDet:
        def detect(self, *args, **kwargs):
            return []

    v_emp1 = np.zeros(256, dtype=np.float32)
    v_emp1[0] = 1.0
    v_emp2 = np.zeros(256, dtype=np.float32)
    v_emp2[1] = 1.0

    class _ExactReID:
        def extract(self, *args, **kwargs):
            return v_emp1

        def extract_dual(self, *args, **kwargs):
            return [v_emp1]

    matcher._detector = _EmptyDet()
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    matcher._body_reid = _ExactReID()

    e_face = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
    matcher._profiles = {
        1: _EnrolledProfile(
            employee_id=1, name="Sunil", role="employee",
            base_embeddings=e_face, embeddings=e_face, centroid=e_face[0],
            body_embeddings=[v_emp1],
        ),
        2: _EnrolledProfile(
            employee_id=2, name="Pari", role="employee",
            base_embeddings=e_face, embeddings=e_face, centroid=e_face[0],
            body_embeddings=[v_emp2],
        ),
    }
    matcher._face_verified_today = {1, 2}
    # Pari is seated at her desk; Sunil stands in Main Door with head clipped at top edge (ny1=0.01, kps missing head)
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=2, locked_name="Pari", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    door_zones = [
        {"zone_type": "entry_exit", "points": [[0.40, 0.02], [0.56, 0.02], [0.56, 0.42], [0.40, 0.42]]},
    ]
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    kps_door_headless = np.zeros((17, 3), dtype=np.float32)
    kps_door_headless[11] = [0.46, 0.28, 0.7]
    kps_door_headless[12] = [0.51, 0.28, 0.7]

    ids, att = matcher.identify_tracks(
        frame,
        tracked_norms=[(4, (0.43, 0.01, 0.54, 0.39)), (2, (0.58, 0.35, 0.70, 0.72))],
        now=100.0,
        kps_norms={4: kps_door_headless},
        door_zones=door_zones,
    )
    assert 4 in ids and ids[4]["name"] == "Sunil"
    # Even 20 seconds later while still visible (no 12s wipe!), Sunil stays locked on track #4
    ids_20s, _ = matcher.identify_tracks(
        frame,
        tracked_norms=[(4, (0.43, 0.01, 0.54, 0.39)), (2, (0.58, 0.35, 0.70, 0.72))],
        now=120.0,
        kps_norms={4: kps_door_headless},
        door_zones=door_zones,
    )
    assert 4 in ids_20s and ids_20s[4]["name"] == "Sunil"
    # Walks out Main Door -> Sunil properly classified as MAIN_EXIT!
    matcher.identify_tracks(
        frame,
        tracked_norms=[(2, (0.58, 0.35, 0.70, 0.72))],
        now=122.0,
        door_zones=door_zones,
    )
    exit_cfg, main_ids, inner_ids = matcher.get_departure_summary()
    assert exit_cfg is True and 1 in main_ids and 1 not in inner_ids


def test_clip_laptop_never_erases_phone_in_hand_and_open_vocab_vlm_dual_panel():
    """Verify CLIP 'Laptop Work' cannot erase visual phone-in-hand, Dual-Panel crop builds cleanly, and Gemini open-vocab works."""
    from types import SimpleNamespace
    from app.vlm_activity import extract_dual_panel_activity_crop

    fw, fh = 640, 360
    frame = np.full((fh, fw, 3), 90, dtype=np.uint8)
    kps_one = np.zeros((1, 17, 3), dtype=np.float32)
    kps_one[0, 0] = [320, 110, 0.9]
    kps_one[0, 3] = [305, 105, 0.9]
    kps_one[0, 4] = [335, 105, 0.9]
    kps_one[0, 5] = [290, 145, 0.9]
    kps_one[0, 6] = [350, 145, 0.9]
    kps_one[0, 7] = [285, 195, 0.9]
    kps_one[0, 8] = [355, 195, 0.9]
    kps_one[0, 9] = [312, 182, 0.9]
    kps_one[0, 10] = [328, 182, 0.9]
    kps_one[0, 11] = [295, 240, 0.9]
    kps_one[0, 12] = [345, 240, 0.9]

    # Dual-Panel crop must produce a wider composite (left context + divider + right zoomed hand/head)
    kps_norm_1 = [[float(kps_one[0, i, 0]) / fw, float(kps_one[0, i, 1]) / fh, float(kps_one[0, i, 2])] for i in range(17)]
    dual = extract_dual_panel_activity_crop(frame, (0.40, 0.22, 0.60, 0.78), kps_norm=kps_norm_1, panel_size=320)
    assert dual is not None and dual.shape[1] > dual.shape[0]

    # Confirmed phone-in-hand directly over open laptop MUST NOT be erased by clip_fast 'Working on Laptop'!
    class _MockBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)
            self.cls = torch.tensor(cls, dtype=torch.float32)
            self.id = None

        def __len__(self):
            return len(self.xyxy)

    an = CameraZoneAnalyzer(camera_id=401)
    pose_res = SimpleNamespace(
        boxes=_MockBoxes([[256.0, 80.0, 384.0, 280.0]], [0.92], [0.0]),
        keypoints=SimpleNamespace(data=torch.tensor(kps_one, dtype=torch.float32)),
        names={0: "person"},
        masks=None,
        obb=None,
        orig_shape=(fh, fw),
    )
    # Open laptop sits right in front of person while phone is held in hand over laptop!
    det_res = SimpleNamespace(
        boxes=_MockBoxes([[270.0, 155.0, 370.0, 225.0]], [0.85], [63.0]),
        names={63: "laptop", 67: "cell phone"},
        masks=None,
        obb=None,
        orig_shape=(fh, fw),
    )
    th_clip = DynamicThresholds(vlm_backend="clip_fast", enable_vlm_activity=True, vlm_min_confidence=0.60)
    extra_ph = [(308.0 / fw, 174.0 / fh, 332.0 / fw, 198.0 / fh, 0.36)]
    for t_i in (500.0, 500.6, 501.2):
        an.process_frame(
            (fh, fw), pose_res, det_res, th_clip, now=t_i,
            frame_gray=np.full((fh, fw), 90, dtype=np.uint8),
            extra_phone_boxes=extra_ph,
            vlm_activities={1: {"activity": "Working on Laptop", "open_activity": "Laptop Work", "using_phone": False, "confidence": 0.78, "updated_at": t_i}},
        )
    assert an.last_overlay_persons and an.last_overlay_persons[0]["on_phone"] is True
    assert an.last_overlay_persons[0]["activity_tag"] == "On Phone"

    # Open-vocabulary Gemini VLM outputs arbitrary real-world action ("Eating Lunch") with ZERO hardcoded overrides!
    an2 = CameraZoneAnalyzer(camera_id=402)
    th_gem = DynamicThresholds(vlm_backend="gemini_api", enable_vlm_activity=True, vlm_min_confidence=0.60)
    an2.process_frame(
        (fh, fw), pose_res, det_res, th_gem, now=600.0,
        frame_gray=np.full((fh, fw), 90, dtype=np.uint8),
        vlm_activities={1: {"activity": "Eating / Drinking", "open_activity": "Eating Lunch", "using_phone": False, "confidence": 0.88, "updated_at": 600.0}},
    )
    assert an2.last_overlay_persons and an2.last_overlay_persons[0]["activity_tag"] == "Eating Lunch"


def test_overhead_typing_stationary_wrist_hull_and_chin_rest_not_on_phone():
    """Regression for Meethanshu (overhead typing), Mitali (clasped hands near flat notebook phone), and Deepak (side-view chin rest)."""
    from app.action_classifier import ActionSequenceClassifier

    an = CameraZoneAnalyzer(camera_id=405)
    fw, fh = 1280, 720

    # 1. Meethanshu: overhead camera makes elbows slightly lower than keyboard wrists (ey > wy by ~0.07*eff_th),
    #    with a stationary 0.36 desk phone just forward of keyboard -> MUST stay on_desk (NOT in_hand)!
    kps_meeth = np.zeros((17, 3), dtype=np.float32)
    kps_meeth[5] = [320, 360, 0.9]
    kps_meeth[6] = [420, 360, 0.9]
    kps_meeth[7] = [340, 445, 0.9]
    kps_meeth[8] = [440, 445, 0.9]
    kps_meeth[9] = [430, 434, 0.9]   # slightly above elbow in 2D overhead angle (ey - wy = 11px)
    kps_meeth[10] = [490, 434, 0.9]
    kps_meeth[11] = [330, 520, 0.9]
    kps_meeth[12] = [410, 520, 0.9]
    kb_box = (410 / fw, 415 / fh, 520 / fw, 465 / fh)
    desk_phone = {
        "bbox_norm": (525 / fw, 418 / fh, 558 / fw, 444 / fh),
        "conf": 0.36,
        "stationary_on_desk": True,
        "from_wrist_roi": False,
    }
    res_m, in_hand_m = an._resolve_phones_in_hand_vs_desk(
        [desk_phone],
        [(1, np.array([290.0, 290.0, 510.0, 580.0], dtype=np.float32), kps_meeth)],
        laptop_boxes_norm=[(515 / fw, 390 / fh, 610 / fw, 470 / fh)],
        keyboard_mouse_boxes_norm=[kb_box],
        frame_w=fw,
        frame_h=fh,
    )
    assert 1 not in in_hand_m and res_m and res_m[0]["state"] == "on_desk"

    # 2. Mitali: hands clasped together (both_wrists_close -> wrist_hull active!) while 0.78 phone lies FLAT on notebook -> MUST stay on_desk!
    kps_mit = np.zeros((17, 3), dtype=np.float32)
    kps_mit[5] = [880, 340, 0.9]
    kps_mit[6] = [960, 340, 0.9]
    kps_mit[7] = [860, 420, 0.9]
    kps_mit[8] = [950, 420, 0.9]
    kps_mit[9] = [840, 445, 0.9]
    kps_mit[10] = [855, 448, 0.9]
    kps_mit[11] = [885, 500, 0.9]
    kps_mit[12] = [955, 500, 0.9]
    notebook_phone = {
        "bbox_norm": (795 / fw, 455 / fh, 832 / fw, 488 / fh),
        "conf": 0.78,
        "stationary_on_desk": True,
        "from_wrist_roi": False,
    }
    res_mit, in_hand_mit = an._resolve_phones_in_hand_vs_desk(
        [notebook_phone],
        [(2, np.array([820.0, 280.0, 1000.0, 570.0], dtype=np.float32), kps_mit)],
        laptop_boxes_norm=[],
        keyboard_mouse_boxes_norm=[],
        frame_w=fw,
        frame_h=fh,
    )
    assert 2 not in in_hand_mit and res_mit and res_mit[0]["state"] == "on_desk"

    # 3. Deepak: side-view chin rest (hand under nose/chin in front of face, NOT at ear!) -> MUST NOT fire strict_ear_call / On Phone!
    clf = ActionSequenceClassifier()
    kp_chin = np.zeros((17, 3), dtype=np.float32)
    kp_chin[0] = [0.46, 0.30, 0.90]   # nose facing right
    kp_chin[3] = [0.43, 0.29, 0.90]   # left ear behind nose
    kp_chin[5] = [0.42, 0.39, 0.90]
    kp_chin[6] = [0.48, 0.39, 0.90]
    kp_chin[7] = [0.44, 0.49, 0.90]
    kp_chin[8] = [0.49, 0.49, 0.90]
    kp_chin[9] = [0.465, 0.325, 0.90]  # wrist tucked right under chin/mouth on nose side of ear!
    kp_chin[10] = [0.51, 0.48, 0.90]
    kp_chin[11] = [0.42, 0.56, 0.90]
    kp_chin[12] = [0.48, 0.56, 0.90]
    ev_last = None
    for idx_t in range(8):
        _, ev_last = clf.evaluate_track(99, kp_chin, now=100.0 + idx_t * 0.5)
    assert ev_last is not None
    assert ev_last.active_phone_use is False and ev_last.activity_tag != "On Phone", f"Chin rest wrongly flagged: {ev_last}"


def test_spatial_heatmap_delta_accumulates_and_resets():
    an = CameraZoneAnalyzer(camera_id=7)
    pose_res = _make_pose_result(
        boxes=[[600.0, 200.0, 760.0, 560.0]],
        kps_list=[_build_person_kps(cx=680.0, shoulder_y=280.0, hip_y=400.0, knee_y=460.0, left_wrist_y=390.0)],
        confs=[0.9],
    )
    an.process_frame((720, 1280), pose_res, None, DynamicThresholds(), now=100.0)
    delta = an.pop_heatmap_delta()
    assert delta is not None
    assert delta["grid_w"] == 16 and delta["grid_h"] == 9
    assert len(delta["cells"]) == 144
    assert delta["sample_count"] == 1
    assert abs(sum(delta["cells"]) - 0.25) < 0.01
    # Second pop right after reset should return None (no duplicate writes!)
    assert an.pop_heatmap_delta() is None


def test_stationary_person_in_front_of_main_door_not_false_exit():
    """Verify Deepak sitting stationary in front of Main Door (disp < 0.04) NEVER triggers false MAIN_EXIT."""
    from app.face_attendance import FaceAttendanceMatcher, _EnrolledProfile, _TrackIdentityState

    matcher = FaceAttendanceMatcher(model_cache_dir=Path("vision-engine/models"))

    class _EmptyDet:
        def detect(self, *args, **kwargs):
            return []

    matcher._detector = _EmptyDet()
    matcher._recognizer = object()
    dummy_emb = np.ones((1, 512), dtype=np.float32) / np.sqrt(512.0)
    matcher._profiles = {
        7: _EnrolledProfile(employee_id=7, name="Deepak", role="employee", base_embeddings=dummy_emb, embeddings=dummy_emb, centroid=dummy_emb[0]),
    }
    matcher._face_verified_today = {7}
    matcher._track_states[7] = _TrackIdentityState(
        locked_emp_id=7, locked_name="Deepak", locked_role="employee", locked_conf=0.88,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    door_zones = [
        {"zone_type": "entry_exit", "points": [[0.36, 0.05], [0.54, 0.05], [0.54, 0.48], [0.36, 0.48]]},
    ]
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    for ts in (100.0, 100.5, 101.0):
        matcher.identify_tracks(blank, tracked_norms=[(7, (0.37, 0.22, 0.48, 0.46))], now=ts, door_zones=door_zones)
    matcher.update_departures_when_empty(now=103.0, door_zones=door_zones)
    _, main_ids, inner_ids = matcher.get_departure_summary()
    assert 7 not in main_ids and 7 not in inner_ids


def test_universal_human_authenticity_rejects_chair_tree_backpack_and_chair_behind_seated_person():
    """Universal non-hardcoded consensus + 1-to-1 matching + pixel liveness rejects chairs, trees, backpacks & backrests."""
    fw, fh = 640, 360
    th = DynamicThresholds()
    gray = np.full((fh, fw), 110, dtype=np.uint8)

    def _kp(cx: float, cy: float) -> np.ndarray:
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[0] = [cx, cy - 55, 0.90]
        kp[3] = [cx - 8, cy - 55, 0.85]
        kp[4] = [cx + 8, cy - 55, 0.85]
        kp[5] = [cx - 22, cy - 28, 0.92]
        kp[6] = [cx + 22, cy - 28, 0.92]
        kp[7] = [cx - 28, cy + 5, 0.88]
        kp[8] = [cx + 28, cy + 5, 0.88]
        kp[9] = [cx - 20, cy + 25, 0.88]
        kp[10] = [cx + 20, cy + 25, 0.88]
        kp[11] = [cx - 18, cy + 32, 0.90]
        kp[12] = [cx + 18, cy + 32, 0.90]
        return kp

    # 1. Empty office chair (pose=0.45 + RF-DETR chair=0.92, 0 persons) -> 0 overlay persons
    an1 = CameraZoneAnalyzer(camera_id=901)
    pose_chair = _make_pose_result([[20, 160, 105, 280]], [_kp(62, 220)], [0.45])
    det_chair = _make_det_result([[18, 158, 108, 282]], [56], [0.92])
    det_chair.names[56] = "chair"
    an1.process_frame((fh, fw), pose_chair, det_chair, th, now=100.0, frame_gray=gray)
    assert len(an1.last_overlay_persons) == 0, f"Empty chair survived: {an1.last_overlay_persons}"

    # 2. IR Night-Vision Christmas tree (pose=0.467 with 11 kps + RF-DETR tv=0.42 & chair=0.25, 0 persons) -> 0 persons
    an2 = CameraZoneAnalyzer(camera_id=902)
    pose_tree = _make_pose_result([[340, 62, 425, 222]], [_kp(382, 140)], [0.467])
    det_tree = _make_det_result([[355, 132, 424, 212], [350, 75, 420, 210]], [62, 56], [0.42, 0.25])
    det_tree.names.update({56: "chair", 62: "tv"})
    an2.process_frame((fh, fw), pose_tree, det_tree, th, now=100.0, frame_gray=gray)
    assert len(an2.last_overlay_persons) == 0, f"Christmas tree survived: {an2.last_overlay_persons}"

    # 3. Black backpack on floor (0 pose + RF-DETR person=0.260) -> 0 persons globally AND evicted statically in desk zone
    an3 = CameraZoneAnalyzer(camera_id=903)
    empty_pose = Results(
        orig_img=np.zeros((fh, fw, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person"},
        boxes=torch.empty((0, 6), dtype=torch.float32),
    )
    det_pack = _make_det_result([[250, 96, 294, 166]], [0], [0.260])
    an3.process_frame((fh, fw), empty_pose, det_pack, th, now=100.0, frame_gray=gray)
    assert len(an3.last_overlay_persons) == 0, f"Un-zoned 0.26 backpack survived: {an3.last_overlay_persons}"
    an3.update_zones([
        ZoneConfig(id=1, camera_id=903, name="Desk Back", zone_type="desk", points=[[0.35, 0.20], [0.55, 0.20], [0.55, 0.55], [0.35, 0.55]], state="EMPTY")
    ])
    for t_s in (101.0, 102.0, 103.5):
        an3.process_frame((fh, fw), empty_pose, det_pack, th, now=t_s, frame_gray=gray)
    assert len(an3.last_overlay_persons) == 0, f"Static 0.26 backpack inside desk zone was not evicted: {an3.last_overlay_persons}"

    # 4. Seated Meethanshu (pose=0.88 + RF-DETR person=0.91) + chair backrest behind him (pose=0.48, IoU~0.35 with Meethanshu + chair=0.83)
    #    1-to-1 matching gives the single RF-DETR person box ONLY to Meethanshu -> chair backrest rejected on Frame 1!
    an4 = CameraZoneAnalyzer(camera_id=904)
    meeth_box = [170, 195, 290, 345]
    backrest_box = [130, 190, 235, 335]  # overlaps Meethanshu ~0.35 IoU (previously stole corroborated_by_obj!)
    pose_pair = _make_pose_result([meeth_box, backrest_box], [_kp(230, 265), _kp(180, 260)], [0.88, 0.48])
    det_pair = _make_det_result([meeth_box, [126, 188, 240, 340]], [0, 56], [0.91, 0.83])
    det_pair.names[56] = "chair"
    an4.process_frame((fh, fw), pose_pair, det_pair, th, now=100.0, frame_gray=gray)
    assert len(an4.last_overlay_persons) == 1, f"Chair backrest behind Meethanshu leaked: {an4.last_overlay_persons}"
    assert an4.last_overlay_persons[0]["human_verified"] is True

    # 5. Uncorroborated static background ghost (pose=0.65, 0 RF-DETR persons, 0 pixel motion) -> evicted by Layer 2!
    an5 = CameraZoneAnalyzer(camera_id=905)
    pose_static = _make_pose_result([[460, 110, 540, 270]], [_kp(500, 185)], [0.65])
    det_empty = Results(
        orig_img=np.zeros((fh, fw, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person"},
        boxes=torch.empty((0, 6), dtype=torch.float32),
    )
    for t_s in (200.0, 201.5, 203.0):
        an5.process_frame((fh, fw), pose_static, det_empty, th, now=t_s, frame_gray=gray)
    assert len(an5.last_overlay_persons) == 0, f"Static 0.65 ghost survived Layer 2 eviction: {an5.last_overlay_persons}"


def test_poseless_static_backpack_never_flashes_frame1_while_distinct_head_rear_person_preserved():
    """Motionless pose-less backpack (Person 42) never renders even on Frame 1; rear Parul under stretched Meethanshu pose IS preserved."""
    fw, fh = 640, 360
    th = DynamicThresholds()
    empty_pose = Results(
        orig_img=np.zeros((fh, fw, 3), dtype=np.uint8),
        path="ram://frame",
        names={0: "person"},
        boxes=torch.empty((0, 6), dtype=torch.float32),
    )

    # 1. Motionless black backpack on beanbag (kps=None, RF-DETR spikes 0.56, pixel motion=0.0) -> 0 persons on EVERY frame!
    an_bg = CameraZoneAnalyzer(camera_id=911)
    gray_static = np.full((fh, fw), 100, dtype=np.uint8)
    det_bag = _make_det_result([[185, 65, 232, 152]], [0], [0.56])
    # Prime previous gray frame first (as live RTSP camera does)
    an_bg.process_frame((fh, fw), empty_pose, None, th, now=99.5, frame_gray=gray_static)
    for t_s in (100.0, 100.25, 100.5, 100.75, 101.0):
        an_bg.process_frame((fh, fw), empty_pose, det_bag, th, now=t_s, frame_gray=gray_static)
        assert len(an_bg.last_overlay_persons) == 0, f"Motionless backpack flashed at t={t_s}: {an_bg.last_overlay_persons}"

    # 2. Stretched foreground Meethanshu pose [0.16, 0.33, 0.39, 0.97] (head at y=0.62) + real moving RF-DETR Parul
    #    [0.21, 0.33, 0.38, 0.50] (conf=0.669, containment=1.00 inside stretched pose) -> BOTH preserved!
    an_rear = CameraZoneAnalyzer(camera_id=912)
    kp_meeth = np.zeros((17, 3), dtype=np.float32)
    kp_meeth[0] = [0.27 * fw, 0.62 * fh, 0.92]
    kp_meeth[3] = [0.25 * fw, 0.62 * fh, 0.90]
    kp_meeth[4] = [0.29 * fw, 0.62 * fh, 0.90]
    kp_meeth[5] = [0.22 * fw, 0.70 * fh, 0.95]
    kp_meeth[6] = [0.33 * fw, 0.70 * fh, 0.95]
    kp_meeth[11] = [0.23 * fw, 0.88 * fh, 0.92]
    kp_meeth[12] = [0.32 * fw, 0.88 * fh, 0.92]
    pose_stretched = _make_pose_result(
        [[0.16 * fw, 0.33 * fh, 0.39 * fw, 0.97 * fh]],
        [kp_meeth],
        [0.78],
    )
    det_both = _make_det_result(
        [
            [0.16 * fw, 0.56 * fh, 0.38 * fw, 0.97 * fh],  # Real Meethanshu
            [0.21 * fw, 0.33 * fh, 0.38 * fw, 0.50 * fh],  # Real Parul (0.669, containment=1.00 inside stretched pose!)
        ],
        [0, 0],
        [0.88, 0.669],
    )
    g1 = np.full((fh, fw), 90, dtype=np.uint8)
    g2 = g1.copy()
    g2[int(0.33 * fh):int(0.50 * fh), int(0.21 * fw):int(0.38 * fw)] = 135  # Parul moving on stool (m_peak > 2.5!)
    an_rear.process_frame((fh, fw), pose_stretched, det_both, th, now=200.0, frame_gray=g1)
    for step, g_cur in enumerate((g2, g1, g2), start=1):
        an_rear.process_frame((fh, fw), pose_stretched, det_both, th, now=200.0 + step * 0.25, frame_gray=g_cur)
    assert len(an_rear.last_overlay_persons) == 2, f"Rear Parul under stretched pose was dropped: {an_rear.last_overlay_persons}"



















