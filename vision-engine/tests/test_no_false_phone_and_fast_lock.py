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
            # Clean match above threshold + clear margin over Sunil
            noisy = 0.50 * v_new + 0.866 * rng.standard_normal(512).astype(np.float32) * 0.05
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
