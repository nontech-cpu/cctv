"""Targeted regression tests for Full-Codebase Forensic Audit fixes (Phases 1-3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))


def test_main_imports_math_and_vlm_clutter_overlay_renders_safely():
    """Verify vision-engine/app/main.py has `math` imported and VLM clutter boxes render with zero KeyError."""
    import app.main as ve_main
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    assert hasattr(ve_main, "math") and ve_main.math.hypot(3.0, 4.0) == 5.0

    an = CameraZoneAnalyzer(camera_id=991)
    an.last_clutter_boxes = [
        {"x1": 0.2, "y1": 0.3, "x2": 0.4, "y2": 0.5, "cx": 0.3, "cy": 0.4, "bbox_norm": (0.2, 0.3, 0.4, 0.5), "label": "clothes", "conf": 0.8},
        {"bbox_norm": (0.5, 0.5, 0.6, 0.6), "label": "legacy_vlm_item", "conf": 0.75},
    ]
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    rendered = an.render_overlay_on_frame(frame, DynamicThresholds())
    assert rendered is not None and rendered.shape == frame.shape


def test_meethanshu_side_profile_reid_070_locks_without_076_stacking(tmp_path: Path):
    """Exact 16:44 bug fix: 90-degree 1-ear side profile with 0.70 OSNet MUST lock against 0.68 threshold (no 0.76 inflation!) and view bucket has no [0.18, 0.25) dead zone."""
    from app.face_attendance import (
        BODY_REID_DIM,
        FaceAttendanceMatcher,
        _classify_pose_view_bucket,
    )

    # 1. Closed [0.18, 0.25) ear-confidence dead zone: min_ear=0.21 with max_ear=0.85 MUST classify as 'side'!
    kps_side = np.zeros((17, 3), dtype=np.float32)
    kps_side[0] = [0.40, 0.30, 0.80]
    kps_side[3] = [0.38, 0.30, 0.85]  # visible ear
    kps_side[4] = [0.41, 0.30, 0.21]  # occluded ear in [0.18, 0.25)
    kps_side[5] = [0.36, 0.42, 0.90]
    kps_side[6] = [0.42, 0.42, 0.85]
    kps_side[11] = [0.37, 0.68, 0.85]
    kps_side[12] = [0.41, 0.68, 0.85]
    assert _classify_pose_view_bucket(kps_side) == "side"

    # 2. Meethanshu (verified today, 2+ gallery vectors) seen side-on with OSNet = 0.70 vs body_reid_threshold = 0.68 -> MUST lock!
    rng = np.random.default_rng(1644)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    f_meeth = _unit(rng.standard_normal(512))
    f_other = _unit(rng.standard_normal(512))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth_2 = _unit(0.95 * b_meeth + 0.312 * _unit(rng.standard_normal(BODY_REID_DIM)))
    b_other = _unit(rng.standard_normal(BODY_REID_DIM))
    b_other = _unit(b_other - float(np.dot(b_other, b_meeth)) * b_meeth)
    # Build query vector with exact ~0.70 OSNet gallery consensus against b_meeth and ~0.0 against b_other
    orth = _unit(rng.standard_normal(BODY_REID_DIM))
    orth = _unit(orth - float(np.dot(orth, b_meeth)) * b_meeth - float(np.dot(orth, b_other)) * b_other)
    b_query_70 = _unit(0.715 * b_meeth + float(np.sqrt(1.0 - 0.715**2)) * orth)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 10, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [f_meeth.tolist()]},
        {"id": 11, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [f_other.tolist()]},
    ])
    matcher._face_verified_today.update({10, 11})
    matcher._profiles[10].body_embeddings = [b_meeth, b_meeth_2]
    matcher._profiles[10].body_view_buckets = ["front", "side"]
    matcher._profiles[11].body_embeddings = [b_other]
    matcher._profiles[11].body_view_buckets = ["front"]

    class _NoFaceDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID70:
        def extract_dual(self, frame, bbox, kps_norm=None):
            return [b_query_70]

    matcher._detector = _NoFaceDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID70()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids_out = {}
    for t_s in (10.0, 11.0, 12.0):
        ids_out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(1, (0.28, 0.36, 0.48, 0.85))],
            kps_norms={1: kps_side},
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.68,
            body_reid_margin=0.08,
        )
    assert ids_out.get(1, {}).get("name") == "Meethanshu", f"Meethanshu 0.70 side-profile failed to lock: {ids_out}, reason={matcher._track_states[1].id_reason}"


def test_z_order_foreground_phone_isolation_blocks_rear_parul_bleed():
    """Exact 16:44 Parul bug fix: foreground Meethanshu holding phone MUST NEVER bleed onto rear occluded Parul!"""
    from app.tracker_logic import CameraZoneAnalyzer

    an = CameraZoneAnalyzer(camera_id=992)
    fw, fh = 1280, 720

    # Foreground Meethanshu (lower frame base by2=650 > rear Parul by2=500!) holding phone at (450, 410)
    kps_fg = np.zeros((17, 3), dtype=np.float32)
    kps_fg[5] = [340, 390, 0.9]
    kps_fg[6] = [440, 395, 0.9]
    kps_fg[7] = [350, 470, 0.9]
    kps_fg[8] = [455, 475, 0.9]
    kps_fg[9] = [440, 415, 0.92]
    kps_fg[10] = [465, 415, 0.92]
    kps_fg[11] = [350, 560, 0.85]
    kps_fg[12] = [435, 560, 0.85]

    # Rear occluded Parul directly behind Meethanshu (by2=500 << 650!) whose projected fingertips graze (450, 410)
    kps_rear = np.zeros((17, 3), dtype=np.float32)
    kps_rear[5] = [380, 330, 0.85]
    kps_rear[6] = [460, 335, 0.85]
    kps_rear[7] = [395, 385, 0.80]
    kps_rear[8] = [470, 385, 0.80]
    kps_rear[9] = [432, 405, 0.75]
    kps_rear[10] = [475, 405, 0.75]

    phone_fg = {
        "bbox_norm": (435 / fw, 395 / fh, 472 / fw, 430 / fh),
        "conf": 0.45,
        "stationary_on_desk": False,
        "from_wrist_roi": True,
        "source_tid": 1,
    }
    res, in_hand = an._resolve_phones_in_hand_vs_desk(
        [phone_fg],
        [
            (1, np.array([300.0, 340.0, 510.0, 650.0], dtype=np.float32), kps_fg),
            (2, np.array([365.0, 290.0, 505.0, 500.0], dtype=np.float32), kps_rear),
        ],
        laptop_boxes_norm=[],
        keyboard_mouse_boxes_norm=[],
        frame_w=fw,
        frame_h=fh,
    )
    assert 1 in in_hand, f"Foreground Meethanshu should own his handheld phone: {in_hand}"
    assert 2 not in in_hand, f"Rear occluded Parul MUST NOT steal foreground phone: {in_hand}"


def test_botsort_update_frame_rate_preserves_track_ids_without_reset():
    """Calling _ByteTrackWrapper.update_frame_rate() MUST update max_time_lost in place without reconstructing BOTSORT or resetting track IDs!"""
    import supervision as sv
    from app.tracker_logic import _ByteTrackWrapper

    wrapper = _ByteTrackWrapper(frame_rate=4)
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    dets_1 = sv.Detections(
        xyxy=np.array([[200.0, 80.0, 340.0, 300.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    out_1 = wrapper.update_with_detections(dets_1, frame_bgr=frame)
    assert len(out_1) == 1 and out_1.tracker_id is not None
    tid_before = int(out_1.tracker_id[0])
    tracker_obj_before = wrapper._ul_tracker

    # Change live FPS from 4 -> 20: MUST keep same BOTSORT object & exact same track ID!
    wrapper.update_frame_rate(20)
    assert wrapper._ul_tracker is tracker_obj_before
    expected_buf = max(120, int(round(max(20, 16) * 20.0)))
    assert wrapper._ul_tracker.args.track_buffer == expected_buf
    assert wrapper._ul_tracker.max_frames_lost == max(1, int(20 / 30.0 * expected_buf))

    dets_2 = sv.Detections(
        xyxy=np.array([[204.0, 80.0, 344.0, 300.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    out_2 = wrapper.update_with_detections(dets_2, frame_bgr=frame)
    assert len(out_2) == 1 and out_2.tracker_id is not None and int(out_2.tracker_id[0]) == tid_before


def test_track_identity_store_manual_assign_epoch_guard_and_retired_eviction():
    """Stale in-flight face jobs started before manual_assign() MUST NOT overwrite manual links, and retired_tids must evict immediately."""
    from app.track_identity_store import TrackIdentityStore

    store = TrackIdentityStore()
    epoch_before = store.get_epoch(1)
    # Manual override bumps epoch for camera 1
    store.manual_assign(
        camera_id=1,
        track_id=42,
        employee_id=7,
        name="Meethanshu",
        role="employee",
        confidence=0.90,
        now=100.0,
    )
    assert store.get_epoch(1) > epoch_before

    # Stale background face job finishes with old epoch trying to assign track #42 to someone else -> MUST NOT overwrite!
    store.apply_face_cycle(
        camera_id=1,
        new_identities={42: {"employee_id": 9, "name": "Parul", "role": "employee", "confidence": 0.65}},
        cleared_tids={42},
        active_now_tids={42},
        now=101.0,
        expected_epoch=epoch_before,
    )
    ids_now = store.get_identities(1)
    assert ids_now[42]["name"] == "Meethanshu"

    # Retired door track ID is evicted cleanly at current epoch
    cur_epoch = store.get_epoch(1)
    store.apply_face_cycle(
        camera_id=1,
        new_identities={},
        cleared_tids=set(),
        active_now_tids=set(),
        now=102.0,
        retired_tids={42},
        expected_epoch=cur_epoch,
    )
    assert 42 not in store.get_identities(1)


def test_has_express_back_arrival_never_starves_pass1_and_rollover_clears_state(tmp_path: Path):
    """A brand-new back-turned track must stamp last_roi_at on tick 1 so tick 2+ never starves Pass 1, and rollover clears all departure/track state."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher

    rng = np.random.default_rng(777)
    v_emp = rng.standard_normal(512).astype(np.float32)
    v_emp /= np.linalg.norm(v_emp)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([{"id": 1, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_emp.tolist()]}])

    seen_fullframe = {"count": 0}

    class _CountingDet:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            if input_size == (480, 480):
                seen_fullframe["count"] += 1
            return np.empty((0, 15), dtype=np.float32)

    matcher._detector = _CountingDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    # Back-turned keypoints (no nose/eyes, both ears + shoulders visible)
    back_kps = np.zeros((17, 3), dtype=np.float32)
    back_kps[3] = [0.46, 0.22, 0.85]
    back_kps[4] = [0.54, 0.22, 0.85]
    back_kps[5] = [0.42, 0.34, 0.90]
    back_kps[6] = [0.58, 0.34, 0.90]
    back_kps[11] = [0.44, 0.65, 0.85]
    back_kps[12] = [0.56, 0.65, 0.85]

    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    # Tick 1: brand-new back arrival skips Pass 1 once and stamps last_roi_at
    matcher.identify_tracks(frame, [(5, (0.40, 0.15, 0.60, 0.80))], kps_norms={5: back_kps}, now=10.0, enable_body_reid=False)
    assert matcher._track_states[5].last_roi_at == 10.0
    # Tick 2: MUST run Pass 1 (480x480) cleanly — ZERO starvation!
    matcher.identify_tracks(frame, [(5, (0.40, 0.15, 0.60, 0.80))], kps_norms={5: back_kps}, now=11.0, enable_body_reid=False)
    assert seen_fullframe["count"] >= 1

    # Midnight rollover wipes ALL track, trajectory, departure, and negative pools cleanly
    matcher._departed_main_door_emps.add(1)
    matcher._inner_room_emps.add(2)
    matcher._recent_main_exit_ts[1] = 10.0
    matcher._emp_trajectories[1] = [(0.5, 0.5, 10.0)]
    matcher._negative_body_embs.append(np.ones(BODY_REID_DIM, dtype=np.float32) / np.sqrt(BODY_REID_DIM))
    matcher._cache_date_str = "1999-01-01"
    matcher._rollover_if_new_day()
    assert not matcher._departed_main_door_emps
    assert not matcher._inner_room_emps
    assert not matcher._recent_main_exit_ts
    assert not matcher._emp_trajectories
    assert not matcher._track_states
    assert not matcher._negative_body_embs
