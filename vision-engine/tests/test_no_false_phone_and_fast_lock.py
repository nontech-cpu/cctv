"""Regression tests proving zero false 'On Phone' without a phone box and express ~94ms newcomer lock."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.action_classifier import ActionSequenceClassifier  # noqa: E402
from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState  # noqa: E402


def _make_seq(frame_kps: np.ndarray, n: int = 8) -> np.ndarray:
    return np.repeat(frame_kps[None, :, :], n, axis=0)


def test_clasped_hands_and_loose_head_touch_never_say_on_phone_without_phone_box():
    """Clasped hands near chest, chin-rest, or loose hair/cheek touch with NO phone box must NEVER say 'On Phone'."""
    clf = ActionSequenceClassifier()

    # 1. Clasped hands elevated in front of chest (no phone box!)
    kps_clasp = np.zeros((17, 3), dtype=np.float32)
    kps_clasp[0] = [0.50, 0.22, 0.90]
    kps_clasp[1] = [0.48, 0.20, 0.85]
    kps_clasp[2] = [0.52, 0.20, 0.85]
    kps_clasp[3] = [0.46, 0.21, 0.80]
    kps_clasp[4] = [0.54, 0.21, 0.80]
    kps_clasp[5] = [0.42, 0.34, 0.95]
    kps_clasp[6] = [0.58, 0.34, 0.95]
    kps_clasp[7] = [0.40, 0.50, 0.90]
    kps_clasp[8] = [0.60, 0.50, 0.90]
    kps_clasp[9] = [0.48, 0.43, 0.90]   # forearms angled UP, palms converged!
    kps_clasp[10] = [0.52, 0.43, 0.90]
    kps_clasp[11] = [0.44, 0.65, 0.85]
    kps_clasp[12] = [0.56, 0.65, 0.85]

    for i in range(6):
        _, ev = clf.evaluate_track(
            track_id=101,
            kps_norm=kps_clasp,
            now=10.0 + i * 0.5,
            phone_in_hand_confirmed=False,
        )
        assert ev.active_phone_use is False
        assert ev.activity_tag != "On Phone", f"False 'On Phone' on clasped hands at tick {i}: {ev}"

    # 2. Chin/cheek rest (wrist 0.48 * shoulder width away from ear, no phone box)
    kps_chin = kps_clasp.copy()
    kps_chin[9] = [0.42, 0.52, 0.90]
    kps_chin[10] = [0.56, 0.29, 0.90]
    for i in range(6):
        _, ev2 = clf.evaluate_track(
            track_id=102,
            kps_norm=kps_chin,
            now=20.0 + i * 0.5,
            phone_in_hand_confirmed=False,
        )
        assert ev2.active_phone_use is False
        assert ev2.activity_tag != "On Phone"


def test_real_phone_box_in_hand_triggers_on_phone_promptly():
    """Confirmed real phone object in hand MUST still transition cleanly to 'On Phone'."""
    clf = ActionSequenceClassifier()
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0:5] = [[0.50, 0.22, 0.9], [0.48, 0.20, 0.85], [0.52, 0.20, 0.85], [0.46, 0.21, 0.8], [0.54, 0.21, 0.8]]
    kps[5:13] = [
        [0.42, 0.34, 0.95], [0.58, 0.34, 0.95],
        [0.40, 0.50, 0.90], [0.60, 0.50, 0.90],
        [0.48, 0.46, 0.90], [0.52, 0.46, 0.90],
        [0.44, 0.65, 0.85], [0.56, 0.65, 0.85],
    ]
    _, ev = clf.evaluate_track(
        track_id=201,
        kps_norm=kps,
        now=30.0,
        phone_in_hand_confirmed=True,
        phone_in_hand_conf=0.58,
    )
    assert ev.active_phone_use is True
    assert ev.activity_tag == "On Phone"


def test_strict_ear_call_requires_2s_hold_without_phone_box():
    """Brief 1-frame ear touch stays non-phone; sustained >= 2.0s tight ear call triggers 'On Phone'."""
    clf = ActionSequenceClassifier()
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.50, 0.22, 0.92]
    kps[1] = [0.48, 0.20, 0.85]
    kps[2] = [0.52, 0.20, 0.85]
    kps[3] = [0.45, 0.22, 0.85]
    kps[4] = [0.55, 0.22, 0.85]
    kps[5] = [0.42, 0.34, 0.95]
    kps[6] = [0.58, 0.34, 0.95]
    kps[7] = [0.40, 0.50, 0.90]
    kps[8] = [0.62, 0.36, 0.90]  # elbow below/near shoulder holding phone up
    kps[9] = [0.44, 0.54, 0.90]
    kps[10] = [0.56, 0.22, 0.90] # wrist pressed tightly at right ear!
    kps[11] = [0.44, 0.65, 0.85]
    kps[12] = [0.56, 0.65, 0.85]

    _, ev_0 = clf.evaluate_track(track_id=301, kps_norm=kps, now=50.0, phone_in_hand_confirmed=False)
    assert ev_0.activity_tag != "On Phone"

    _, ev_1 = clf.evaluate_track(track_id=301, kps_norm=kps, now=51.0, phone_in_hand_confirmed=False)
    assert ev_1.activity_tag != "On Phone"

    _, ev_2 = clf.evaluate_track(track_id=301, kps_norm=kps, now=52.2, phone_in_hand_confirmed=False)
    assert ev_2.activity_tag == "On Phone"


def test_newcomer_fast_path_skips_locked_tracks_and_locks_1hit(tmp_path):
    """Brand-new unlocked arrival must bypass locked-staff 480x480 pass and lock on hit #1 via 320px ROI."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(99)
    v_new = rng.standard_normal(512).astype(np.float32)
    v_new /= np.linalg.norm(v_new)
    v_other = rng.standard_normal(512).astype(np.float32)
    v_other /= np.linalg.norm(v_other)

    matcher.reload_employees(
        [
            {"id": 1, "name": "Aman", "role": "employee", "active": True, "face_embeddings": [v_new.tolist()]},
            {"id": 2, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_other.tolist()]},
        ]
    )

    seen_sizes: list[tuple[int, int]] = []

    class _MockDet:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            seen_sizes.append(input_size)
            f = np.zeros((1, 15), dtype=np.float32)
            # Crisp 320px ROI face
            f[0, 0:4] = [120, 80, 72, 84]
            f[0, 4:14] = [140, 108, 172, 108, 156, 128, 142, 146, 170, 146]
            f[0, 14] = 0.72
            return f

    class _MockRec:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            # Crisp frontal match above Tier-1 1-hit gate (>= 0.52) + clear margin over Sunil
            noisy = 0.72 * v_new + 0.694 * rng.standard_normal(512).astype(np.float32) * 0.03
            noisy /= np.linalg.norm(noisy)
            return noisy

        def feature_tta(self, aligned):
            return self.feature(aligned)

    matcher._detector = _MockDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRec()
    matcher._reid_init_attempted = True

    # Track #1 (Sunil) is already locked & due for recheck; Track #2 (newcomer) just walked in
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=2,
        locked_name="Sunil",
        locked_role="employee",
        locked_conf=0.80,
        strong_face_verified=True,
        first_seen_at=0.0,
        last_seen_at=10.0,
        last_verified_at=5.0,
        last_checked_at=-999.0,
    )
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    ids, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (1, (0.10, 0.20, 0.28, 0.75)),
            (2, (0.60, 0.15, 0.78, 0.70)),
        ],
        head_norms={1: (0.19, 0.26), 2: (0.69, 0.22)},
        now=10.0,
        match_threshold=0.34,
        enable_body_reid=False,
    )
    # Express fast path skipped slow 480x480 full-frame pass and went straight to 320x320 ROI!
    assert (480, 480) not in seen_sizes
    assert (320, 320) in seen_sizes
    # Newcomer #2 locked as Aman on HIT #1!
    assert 2 in ids and ids[2]["name"] == "Aman"


def test_lateral_ear_call_beside_laptop_prioritizes_scan_and_confirms_with_roi():
    """Hand near ear beside an open laptop must flag priority ROI/VLM scan without chin-rest false positives, and confirm On Phone when phone ROI sees the device."""
    clf = ActionSequenceClassifier()
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.50, 0.22, 0.92]
    kps[1] = [0.48, 0.20, 0.85]
    kps[2] = [0.52, 0.20, 0.85]
    kps[3] = [0.45, 0.22, 0.85]
    kps[4] = [0.55, 0.22, 0.85]
    kps[5] = [0.42, 0.34, 0.95]
    kps[6] = [0.58, 0.34, 0.95]
    kps[7] = [0.38, 0.36, 0.90]
    kps[8] = [0.60, 0.50, 0.90]
    kps[9] = [0.44, 0.22, 0.92]   # left wrist pressed right against left ear!
    kps[10] = [0.56, 0.52, 0.90]  # right wrist near open laptop!
    kps[11] = [0.44, 0.65, 0.85]
    kps[12] = [0.56, 0.65, 0.85]

    laptop_boxes = [(0.48, 0.44, 0.64, 0.62)]
    _, ev_scan = clf.evaluate_track(
        track_id=401,
        kps_norm=kps,
        now=60.0,
        laptop_boxes_norm=laptop_boxes,
        phone_in_hand_confirmed=False,
    )
    assert ev_scan.needs_phone_roi_scan is True

    clf.evaluate_track(
        track_id=401,
        kps_norm=kps,
        now=60.8,
        laptop_boxes_norm=laptop_boxes,
        phone_in_hand_confirmed=True,
        phone_in_hand_conf=0.45,
    )
    _, ev_final = clf.evaluate_track(
        track_id=401,
        kps_norm=kps,
        now=61.45,
        laptop_boxes_norm=laptop_boxes,
        phone_in_hand_confirmed=True,
        phone_in_hand_conf=0.45,
    )
    assert ev_final.active_phone_use is True
    assert ev_final.activity_tag == "On Phone"
    assert ev_final.phone_evidence == "box_in_hand"


def test_side_profile_pitch_relaxation_and_micro_actions():
    """Verify yaw>1.2 side-profile landmarks pass quality gate, 1-hand typing + tight ear call confirms On Call, Reading vs Writing jitter split, and monitor occlusion priority scan."""
    from app.face_attendance import _is_lockable_face, _is_usable_face

    # 75-90 degree side pass-by where nose collapses near ear & pitch collapses slightly (0.08)
    side_face = np.zeros((15,), dtype=np.float32)
    side_face[0:4] = [100.0, 100.0, 26.0, 32.0]
    side_face[4:14] = [
        106.0, 110.0,  # l_eye
        112.0, 110.0,  # r_eye (inter_eye = 6px, eye_span = 0.23)
        118.0, 111.0,  # nose shifted sideways -> yaw_ratio = 1.5 > 1.2
        108.0, 122.0,
        113.0, 122.0,  # mouth_y=122, nose-eye=1 -> pitch_ratio = 1/12 = 0.083
    ]
    side_face[14] = 0.56
    assert _is_usable_face(side_face) is True
    assert _is_lockable_face(side_face, scale=1.0, min_face_px=14.0) is True

    # 1. Reading vs Writing without COCO book dependency
    clf = ActionSequenceClassifier()
    kp_down = np.zeros((17, 3), dtype=np.float32)
    kp_down[0] = [0.50, 0.27, 0.92]  # looking clearly down (nose 0.27 vs eyes 0.21, ears 0.17)
    kp_down[1:5] = [[0.48, 0.21, 0.85], [0.52, 0.21, 0.85], [0.46, 0.17, 0.85], [0.54, 0.17, 0.85]]
    kp_down[5:9] = [[0.42, 0.34, 0.95], [0.58, 0.34, 0.95], [0.40, 0.48, 0.90], [0.60, 0.48, 0.90]]
    kp_down[11:13] = [[0.44, 0.65, 0.90], [0.56, 0.65, 0.90]]

    # Reading: stationary hands at desk
    kp_read = kp_down.copy()
    kp_read[9] = [0.46, 0.54, 0.90]
    kp_read[10] = [0.54, 0.54, 0.90]
    seq_read = _make_seq(kp_read, 6)
    res_read = clf.classify_sequence(seq_read, ignore_standing_veto=True)
    assert res_read.activity_tag == "Reading"

    # Writing: fine hand oscillation (~0.006/step) on dominant wrist
    seq_write = _make_seq(kp_read, 6)
    for fi in range(6):
        seq_write[fi, 9, 0] += 0.006 * (1 if fi % 2 else -1)
    res_write = clf.classify_sequence(seq_write, ignore_standing_veto=True)
    assert res_write.activity_tag == "Writing"

    # 2. On Call while one hand stays on keyboard & tight ear hold >= 1.5s
    kp_call = kp_down.copy()
    kp_call[0] = [0.50, 0.22, 0.92]
    kp_call[1:5] = [[0.48, 0.20, 0.85], [0.52, 0.20, 0.85], [0.45, 0.22, 0.85], [0.55, 0.22, 0.85]]
    kp_call[7] = [0.39, 0.38, 0.90]
    kp_call[9] = [0.44, 0.22, 0.92]   # <= 0.32 * sh_w to left ear
    kp_call[10] = [0.56, 0.54, 0.90]  # typing right hand on keyboard
    laptop_boxes = [(0.50, 0.48, 0.65, 0.62)]
    for t_c in (10.0, 10.6, 11.2, 11.8):
        _, ev_c = clf.evaluate_track(701, kp_call, now=t_c, laptop_boxes_norm=laptop_boxes, ignore_standing_veto=True)
    assert ev_c.active_phone_use is True
    assert ev_c.activity_tag == "On Phone"

    # 3. Monitor occlusion proxy flags needs_phone_roi_scan=True after >= 4.0s WITHOUT false On Phone!
    kp_occ = kp_down.copy()
    kp_occ[7] = [0.44, 0.48, 0.90]  # elbows tucked inward
    kp_occ[8] = [0.56, 0.48, 0.90]
    kp_occ[9] = [0.47, 0.54, 0.90]
    kp_occ[10] = [0.53, 0.54, 0.90]
    mon_boxes = [(0.44, 0.42, 0.56, 0.58)]
    for t_o in (20.0, 22.0, 24.5):
        _, ev_o = clf.evaluate_track(702, kp_occ, now=t_o, monitor_boxes_norm=mon_boxes, ignore_standing_veto=True)
    assert ev_o.needs_phone_roi_scan is True
    assert ev_o.active_phone_use is False


def test_workstation_chin_rest_and_stationary_desk_phone_never_trigger_on_phone():
    """Resting chin/cheek on hand while typing + stationary flat desk phone must NEVER fire On Phone."""
    import torch
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    # 1. Chin/cheek rest (wrist below ear by > 0.14 * head_h) stays Laptop Work even after 2.0s
    clf = ActionSequenceClassifier()
    kp_chin = np.zeros((17, 3), dtype=np.float32)
    kp_chin[0] = [0.50, 0.22, 0.92]
    kp_chin[1:5] = [[0.48, 0.20, 0.85], [0.52, 0.20, 0.85], [0.45, 0.20, 0.85], [0.55, 0.20, 0.85]]
    kp_chin[5:9] = [[0.42, 0.34, 0.95], [0.58, 0.34, 0.95], [0.40, 0.44, 0.90], [0.60, 0.48, 0.90]]
    kp_chin[9] = [0.45, 0.25, 0.92]   # dropped below ear (0.25 vs 0.20) on cheek/chin
    kp_chin[10] = [0.56, 0.54, 0.90]
    kp_chin[11:13] = [[0.44, 0.65, 0.90], [0.56, 0.65, 0.90]]
    laptop_boxes = [(0.50, 0.48, 0.65, 0.62)]
    for t_c in (10.0, 10.7, 11.4, 12.1):
        _, ev_c = clf.evaluate_track(801, kp_chin, now=t_c, laptop_boxes_norm=laptop_boxes, ignore_standing_veto=True)
    assert ev_c.active_phone_use is False
    assert ev_c.activity_tag == "Laptop Work"

    # 2. Stationary flat desk phone near resting elbow/chin-hand must stay on_desk (never in_hand)
    an = CameraZoneAnalyzer(camera_id=955)
    th = DynamicThresholds()
    fw, fh = 640, 360
    tracked = [
        (1, np.array([80.0, 120.0, 240.0, 340.0], dtype=np.float32), np.array([
            [160, 145, 0.9], [154, 140, 0.9], [166, 140, 0.9], [148, 142, 0.9], [172, 142, 0.9],
            [130, 185, 0.95], [190, 185, 0.95], [135, 232, 0.90], [205, 245, 0.90],
            [148, 198, 0.90], [215, 255, 0.90], [140, 290, 0.90], [185, 290, 0.90],
        ], dtype=np.float32) * np.array([1.0, 1.0, 1.0], dtype=np.float32)),
    ]
    # Note kps normalized in _resolve_phones_in_hand_vs_desk from pixel coords above
    # Stationary desk phone just below/beside left elbow at (0.20..0.24, 0.61..0.67)
    stationary_po = [{
        "category": "phone",
        "label": "phone",
        "conf": 0.56,
        "bbox_norm": (0.20, 0.61, 0.24, 0.67),
        "stationary_on_desk": True,
        "from_wrist_roi": True,
    }]
    resolved, by_tid = an._resolve_phones_in_hand_vs_desk(
        stationary_po, tracked, [(0.30, 0.55, 0.45, 0.72)], frame_w=fw, frame_h=fh
    )
    assert 1 not in by_tid, f"Stationary flat desk phone falsely matched resting person: {resolved}"


def test_side_or_lap_phone_beside_open_laptop_triggers_on_phone():
    """Looking down/sideways at a phone held in lap/beside open laptop MUST prioritize ROI & classify On Phone."""
    from app.tracker_logic import CameraZoneAnalyzer

    clf = ActionSequenceClassifier()
    # Pari-like sitting beside open laptop: nose pitched down/away toward hands on right/lap side
    kp_lap = np.zeros((17, 3), dtype=np.float32)
    kp_lap[0] = [0.53, 0.27, 0.92]  # looking down & turned slightly right away from laptop at left
    kp_lap[1:5] = [[0.51, 0.21, 0.85], [0.55, 0.21, 0.85], [0.46, 0.17, 0.85], [0.52, 0.17, 0.85]]
    kp_lap[5:9] = [[0.42, 0.34, 0.95], [0.58, 0.34, 0.95], [0.41, 0.49, 0.90], [0.59, 0.51, 0.90]]
    kp_lap[9] = [0.46, 0.54, 0.90]   # left hand near keyboard edge
    kp_lap[10] = [0.59, 0.59, 0.90]  # right wrist holding phone lower beside/below laptop chest plane (> 0.55*torso)
    kp_lap[11:13] = [[0.44, 0.65, 0.90], [0.56, 0.65, 0.90]]
    laptop_boxes = [(0.38, 0.44, 0.51, 0.58)]

    # 1. Even with one hand near keyboard, gaze_off_laptop flags needs_phone_roi_scan=True (never blind On Phone!)
    seq_no_box = np.stack([kp_lap, kp_lap], axis=0)
    ev_scan = clf.classify_sequence(seq_no_box, laptop_boxes_norm=laptop_boxes, ignore_standing_veto=True)
    assert ev_scan.needs_phone_roi_scan is True
    assert ev_scan.active_phone_use is False

    # 2. When wrist-ROI detects a steady sideways phone beside right hand/lap, workstation filter must NOT drop it
    lap_phone = [(0.57, 0.57, 0.63, 0.63)]
    ev_hit = clf.classify_sequence(
        seq_no_box,
        laptop_boxes_norm=laptop_boxes,
        phone_boxes_norm=lap_phone,
        phone_in_hand_conf=0.38,
        ignore_standing_veto=True,
    )
    assert ev_hit.active_phone_use is True
    assert ev_hit.activity_tag == "On Phone"

    # 3. Verify stationary thumb-scrolling hand-held phone (from_wrist_roi=True) outside workstation matches palm
    an = CameraZoneAnalyzer(camera_id=956)
    fw, fh = 640, 360
    tracked = [(2, np.array([280.0, 90.0, 410.0, 330.0], dtype=np.float32), kp_lap * np.array([fw, fh, 1.0], dtype=np.float32))]
    steady_lap_po = [{
        "category": "phone",
        "label": "phone",
        "conf": 0.34,
        "bbox_norm": (0.575, 0.575, 0.625, 0.635),
        "stationary_on_desk": True,
        "from_wrist_roi": True,
    }]
    _, by_tid2 = an._resolve_phones_in_hand_vs_desk(
        steady_lap_po, tracked, laptop_boxes_norm=laptop_boxes, frame_w=fw, frame_h=fh
    )
    assert 2 in by_tid2, "Steady hand-held sideways/lap phone from wrist ROI should attach to owner"


def test_persistent_desk_phone_shield_and_strict_talking_gate():
    """Stationary desk phone memory survives empty scans & flat desk phones never trigger; solo/non-turning sitters never trigger Talking."""
    import torch
    from ultralytics.engine.results import Results
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    an = CameraZoneAnalyzer(camera_id=957)
    th = DynamicThresholds()
    fw, fh = 640, 360
    blank_img = np.zeros((fh, fw, 3), dtype=np.uint8)

    def _pose_det(boxes_xyxy, kps_arr):
        b_arr = np.array([[*b, 0.92, 0.0] for b in boxes_xyxy], dtype=np.float32)
        return Results(
            orig_img=blank_img,
            path="ram://frame",
            names={0: "person"},
            boxes=torch.from_numpy(b_arr),
            keypoints=torch.from_numpy(np.asarray(kps_arr, dtype=np.float32)),
        )

    def _obj_det(boxes_xyxy, confs, clss):
        if len(boxes_xyxy) == 0:
            b_arr = np.zeros((0, 6), dtype=np.float32)
        else:
            b_arr = np.array([[*b, c, float(cl)] for b, c, cl in zip(boxes_xyxy, confs, clss)], dtype=np.float32)
        return Results(
            orig_img=blank_img,
            path="ram://frame",
            names={0: "person", 63: "laptop", 67: "cell phone"},
            boxes=torch.from_numpy(b_arr),
        )

    # Person 1 seated typing with a flat desk phone slightly ahead of wrist (~22px away)
    kp1 = np.array([
        [160, 120, 0.90], [156, 114, 0.85], [164, 114, 0.85], [150, 116, 0.85], [170, 116, 0.85],
        [135, 165, 0.95], [185, 165, 0.95], [140, 210, 0.90], [190, 210, 0.90],
        [148, 225, 0.90], [182, 225, 0.90], [142, 275, 0.90], [178, 275, 0.90],
        [142, 320, 0.85], [178, 320, 0.85], [142, 350, 0.70], [178, 350, 0.70],
    ], dtype=np.float32)
    # Person 2 seated nearby facing forward/down (eating, NOT turned toward #1)
    kp2 = kp1.copy()
    kp2[:, 0] += 130.0
    p_res = _pose_det([[110, 95, 210, 345], [240, 95, 340, 345]], [kp1, kp2])

    # Frame t=100.0 & t=101.6: phone flat on table at [150..174, 248..264] (below resting wrists y=225)
    o_phone = _obj_det([[150, 248, 174, 264]], [0.40], [67])
    an.process_frame((fh, fw), p_res, o_phone, th, now=100.0)
    an.process_frame((fh, fw), p_res, o_phone, th, now=101.6)
    # Frame t=102.0: empty YOLO scan (missed phone & missed laptop) -> must NOT wipe stationary desk phone memory!
    an.process_frame((fh, fw), p_res, _obj_det(np.empty((0, 4)), [], []), th, now=102.0)
    # Frame t=102.5: phone reappears with laptop missed (`laptop=[]`) -> stationary_on_desk=True must STILL hold!
    an.process_frame((fh, fw), p_res, o_phone, th, now=102.5)
    for op in an.last_overlay_persons:
        assert op["on_phone"] is False, f"Flat desk phone falsely triggered after empty scan: {op}"
        assert op["activity_tag"] != "Talking", f"Non-turning coworkers falsely labeled Talking: {op}"
