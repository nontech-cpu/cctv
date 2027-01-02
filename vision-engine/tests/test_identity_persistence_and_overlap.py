"""Targeted tests for fast side-view recognition, name persistence, and occluded rear-person visibility."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.face_attendance import (  # noqa: E402
    FaceAttendanceMatcher,
    _TrackIdentityState,
    _is_back_turned_pose,
    _is_lockable_face,
)
from app.tracker_logic import CameraZoneAnalyzer  # noqa: E402


def test_side_profile_not_blocked_as_back_turned():
    """Sharp side profile (visible ear) must NOT be skipped as 180° back-turned; true back view MUST be skipped."""
    side_kps = np.zeros((17, 3), dtype=np.float32)
    side_kps[0] = [0.5, 0.2, 0.05]  # nose occluded on sharp side view
    side_kps[1] = [0.49, 0.19, 0.05]
    side_kps[2] = [0.51, 0.19, 0.05]
    side_kps[3] = [0.47, 0.20, 0.65]  # left ear clearly visible!
    side_kps[5] = [0.45, 0.35, 0.90]
    side_kps[6] = [0.55, 0.35, 0.90]
    assert _is_back_turned_pose(side_kps) is False

    back_kps = side_kps.copy()
    back_kps[3, 2] = 0.05
    back_kps[4, 2] = 0.05
    assert _is_back_turned_pose(back_kps) is True


def test_upscaled_side_view_roi_face_lockable():
    """Upscaled head-ROI side-profile face (det=0.40, pitch=0.16) stays eligible for ArcFace matching."""
    # [x, y, w, h, lx0..lx4, ly0..ly4, score]
    face = np.zeros(15, dtype=np.float32)
    face[0:4] = [100, 80, 64, 72]  # 2x upscaled ROI face
    face[4:14] = [120, 102, 130, 102, 128, 108, 120, 138, 134, 138]
    face[14] = 0.40
    assert _is_lockable_face(face, scale=2.0, min_face_px=14.0) is True


def test_had_face_mismatch_expires_and_cleared_tids_only_explicit(tmp_path):
    """Transient mismatch expires cleanly; pop_recently_cleared_tids returns ONLY explicitly unlocked IDs."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    st = _TrackIdentityState(
        first_seen_at=10.0,
        last_seen_at=10.0,
        had_face_mismatch=True,
        had_face_mismatch_at=10.0,
    )
    matcher._track_states[7] = st
    assert matcher.pop_recently_cleared_tids() == set()

    matcher._recently_cleared_tids.add(7)
    assert matcher.pop_recently_cleared_tids() == {7}
    assert matcher.pop_recently_cleared_tids() == set()


def test_foreground_overlap_freezes_rear_mismatch_unlock(tmp_path):
    """Verify an overlapping foreground track cannot trigger mismatch unlock on a locked rear employee."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(7)
    v_rear = rng.standard_normal(512).astype(np.float32)
    v_rear /= np.linalg.norm(v_rear)
    v_front = rng.standard_normal(512).astype(np.float32)
    v_front /= np.linalg.norm(v_front)

    matcher.reload_employees(
        [
            {"id": 1, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_rear.tolist()]},
            {"id": 2, "name": "Aman", "role": "employee", "active": True, "face_embeddings": [v_front.tolist()]},
        ]
    )

    class _MockDet:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            f = np.zeros((1, 15), dtype=np.float32)
            # Single clear frontal face inside overlapping boxes
            f[0, 0:4] = [210, 120, 60, 70]
            f[0, 4:14] = [225, 145, 255, 145, 240, 162, 228, 178, 252, 178]
            f[0, 14] = 0.90
            return f

    class _MockRec:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_front  # Completely different face (foreground person)!

        def feature_tta(self, aligned):
            return v_front

    matcher._detector = _MockDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRec()
    matcher._reid_init_attempted = True

    # Rear person #10 is locked as Mitali; foreground person #20 heavily overlaps her box (IoU >= 0.45)
    matcher._track_states[10] = _TrackIdentityState(
        locked_emp_id=1,
        locked_name="Mitali",
        locked_role="employee",
        locked_conf=0.72,
        strong_face_verified=False,
        locked_by_body_reid=True,
        first_seen_at=1.0,
        last_seen_at=5.0,
        last_verified_at=5.0,
        last_checked_at=-999.0,
    )
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    ids, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (10, (0.28, 0.20, 0.48, 0.72)),
            (20, (0.26, 0.22, 0.50, 0.75)),
        ],
        head_norms={10: (0.38, 0.28), 20: (0.44, 0.34)},
        now=10.0,
        enable_body_reid=False,
    )
    # Rear person #10 (Mitali) MUST stay locked and NOT be unlocked by the overlapping foreground face!
    assert 10 in ids and ids[10]["name"] == "Mitali"
    assert matcher.pop_recently_cleared_tids() == set()


def test_render_overlay_overlapping_people_both_names_visible_no_collision():
    """Front-to-back overlapping people + nearby object pills must render BOTH names with zero overlap."""
    analyzer = CameraZoneAnalyzer(camera_id=1)
    analyzer.last_overlay_objects = [
        {"category": "laptop", "conf": 0.85, "bbox_norm": [0.35, 0.34, 0.48, 0.46]},
        {"category": "bag", "conf": 0.72, "bbox_norm": [0.30, 0.26, 0.42, 0.36]},
    ]
    analyzer.last_overlay_persons = [
        {
            "tid": 1,
            "bbox_norm": [0.36, 0.22, 0.52, 0.62],
            "head_norm": (0.44, 0.28),
            "is_staff": False,
            "employee_name": "Mitali",
            "activity_tag": "Laptop Work",
            "on_phone": False,
            "action_is_call": False,
        },
        {
            "tid": 2,
            "bbox_norm": [0.34, 0.25, 0.50, 0.70],
            "head_norm": (0.42, 0.32),
            "is_staff": False,
            "employee_name": "Sunil",
            "activity_tag": "Sitting",
            "on_phone": False,
            "action_is_call": False,
        },
        {
            "tid": 3,
            "bbox_norm": [0.38, 0.24, 0.54, 0.68],
            "head_norm": (0.46, 0.30),
            "is_staff": False,
            "employee_name": None,
            "activity_tag": "Sitting",
            "on_phone": False,
            "action_is_call": False,
        },
    ]

    canvas = np.full((720, 1280, 3), 195, dtype=np.uint8)
    rendered = analyzer.render_overlay_on_frame(canvas, show_object_boxes=True)
    assert rendered.shape == canvas.shape
    pills = analyzer.last_placed_person_pills
    assert len(pills) == 3

    # Verify BOTH named employees + Person 3 appear with STRICTLY non-overlapping pill rectangles inside frame!
    labels = [lbl for lbl, _ in pills]
    assert any("Mitali" in l and "Laptop Work" in l for l in labels)
    assert any("Sunil" in l for l in labels)

    for i in range(len(pills)):
        x1, y1, x2, y2 = pills[i][1]
        assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720
        for j in range(i + 1, len(pills)):
            ax1, ay1, ax2, ay2 = pills[j][1]
            separated = (x2 <= ax1) or (x1 >= ax2) or (y2 <= ay1) or (y1 >= ay2)
            assert separated, f"PILL COLLISION between {pills[i]} and {pills[j]}!"


def test_overlapping_seated_person_blocked_from_body_reid_hijack_and_expires(tmp_path):
    """Overlapping seated tracks must NEVER steal another absent person's identity via OSNet Re-ID."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(7)
    deepak_face = rng.standard_normal(512).astype(np.float32)
    deepak_face /= np.linalg.norm(deepak_face)
    deepak_body = np.ones(256, dtype=np.float32)
    deepak_body /= np.linalg.norm(deepak_body)

    matcher.reload_employees(
        [
            {"id": 10, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [deepak_face.tolist()]},
        ]
    )
    matcher._face_verified_today.add(10)
    matcher._profiles[10].body_embeddings = [deepak_body]

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID:
        def extract_dual(self, *args, **kwargs):
            # Even if noisy OSNet looks ~0.68 similar to Deepak, overlapping tracks must reject it!
            return [deepak_body]

    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    matcher._body_reid = _MockReID()

    frame = np.full((720, 1280, 3), 150, dtype=np.uint8)
    # Track 1 (Mitali) and Track 2 (Parul) overlap tightly (IoU > 0.25)
    ids, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (1, (0.28, 0.35, 0.45, 0.72)),
            (2, (0.30, 0.28, 0.48, 0.56)),
        ],
        now=100.0,
        enable_body_reid=True,
        body_reid_threshold=0.62,
    )
    assert 1 not in ids and 2 not in ids

    # Also verify unverified body_reid lock expires after 25s
    matcher._track_states[3] = _TrackIdentityState(
        locked_emp_id=10,
        locked_name="Deepak",
        locked_role="employee",
        locked_conf=0.66,
        locked_by_body_reid=True,
        strong_face_verified=False,
        first_seen_at=10.0,
        last_verified_at=10.0,
        last_seen_at=38.0,
    )
    ids_exp, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(3, (0.70, 0.30, 0.85, 0.75))],
        now=40.0,
        enable_body_reid=False,
    )
    assert 3 not in ids_exp


def test_office_mode_never_renders_staff_waiter_pill():
    """Office CCTV seated trackers must never render legacy restaurant '• Staff' tags."""
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    analyzer = CameraZoneAnalyzer(camera_id=55)
    th = DynamicThresholds(enable_waiter_call_alerts=False)
    analyzer.tracks[1] = analyzer.tracks.get(1) or __import__("app.tracker_logic", fromlist=["TrackHistory"]).TrackHistory()
    analyzer.tracks[1].is_staff = True
    analyzer._last_office_mode = True
    analyzer.last_overlay_persons = [
        {
            "tid": 1,
            "bbox_norm": [0.25, 0.30, 0.45, 0.75],
            "head_norm": (0.35, 0.36),
            "is_staff": True,
            "employee_name": "Parul",
            "activity_tag": "Sitting",
            "on_phone": False,
            "action_is_call": False,
        }
    ]
    canvas = np.full((720, 1280, 3), 180, dtype=np.uint8)
    analyzer.render_overlay_on_frame(canvas)
    labels = [lbl for lbl, _ in analyzer.last_placed_person_pills]
    assert labels == ["Parul"]
    assert th.enable_waiter_call_alerts is False


def test_layer4_mutual_exclusivity_populates_recently_cleared_and_blocks_dual_clones(tmp_path):
    """Clone track unlock MUST populate pop_recently_cleared_tids AND tracker_logic must deduplicate track_identities."""
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(11)
    v_parul = rng.standard_normal(512).astype(np.float32)
    v_parul /= np.linalg.norm(v_parul)
    matcher.reload_employees(
        [{"id": 5, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]}]
    )

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    # Two tracks both claim Parul: Track 1 (low-conf anchor) and Track 2 (strong face verified)
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=5,
        locked_name="Parul",
        locked_role="employee",
        locked_conf=0.45,
        locked_by_anchor=True,
        strong_face_verified=False,
        first_seen_at=10.0,
        last_verified_at=10.0,
        last_seen_at=10.0,
    )
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=5,
        locked_name="Parul",
        locked_role="employee",
        locked_conf=0.78,
        strong_face_verified=True,
        first_seen_at=10.0,
        last_verified_at=12.0,
        last_seen_at=12.0,
    )
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    ids, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (1, (0.40, 0.65, 0.62, 0.96)),
            (2, (0.58, 0.38, 0.76, 0.85)),
        ],
        now=13.0,
        enable_body_reid=False,
    )
    assert 2 in ids and 1 not in ids
    cleared = matcher.pop_recently_cleared_tids()
    assert 1 in cleared

    # Even if an upstream map erroneously passes duplicate employee_id=5 on two tracks,
    # CameraZoneAnalyzer.process_frame MUST keep only the highest-confidence track.
    import torch

    analyzer = CameraZoneAnalyzer(camera_id=9)

    class _Boxes:
        def __init__(self):
            self.xyxy = torch.tensor(
                [[500.0, 450.0, 750.0, 690.0], [740.0, 260.0, 960.0, 610.0]],
                dtype=torch.float32,
            )
            self.conf = torch.tensor([0.92, 0.93], dtype=torch.float32)
            self.cls = torch.tensor([0.0, 0.0], dtype=torch.float32)
            self.id = torch.tensor([1, 2], dtype=torch.int64)

        def __len__(self):
            return 2

    class _Kps:
        def __init__(self):
            arr = np.zeros((2, 17, 3), dtype=np.float32)
            arr[0, 0] = [625.0, 500.0, 0.9]
            arr[1, 0] = [850.0, 320.0, 0.9]
            self.data = torch.tensor(arr, dtype=torch.float32)

    class _Pose:
        boxes = _Boxes()
        keypoints = _Kps()
        names = {0: "person"}
        masks = None
        orig_shape = (720, 1280)

    analyzer.process_frame(
        (720, 1280),
        _Pose(),
        None,
        DynamicThresholds(enable_vlm_activity=False, enable_waiter_call_alerts=False),
        now=20.0,
        track_identities={
            1: {"employee_id": 5, "name": "Parul", "role": "employee", "confidence": 0.45},
            2: {"employee_id": 5, "name": "Parul", "role": "employee", "confidence": 0.78},
        },
    )
    parul_rows = [p for p in analyzer.last_overlay_persons if p.get("employee_id") == 5]
    assert len(parul_rows) == 1
    assert parul_rows[0]["tid"] == 2


def test_hsv_carryover_blocks_mismatched_person_and_fixed_304d_reid():
    """Carryover MUST reject Anil -> Piyush swap when torso colors differ (<0.72 HSV sim), and _AppearanceEncoder always emits 304-D even if reid is None."""
    import torch
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds, _AppearanceEncoder

    enc = _AppearanceEncoder(model_cache_dir=None)
    enc._reid_checked = True
    enc._reid_model = None  # Force OSNet unavailable fallback
    img = np.full((320, 320, 3), 150, dtype=np.uint8)
    vecs = enc(img, np.array([[160.0, 160.0, 80.0, 140.0, 0.0]], dtype=np.float32))
    assert len(vecs) == 1 and vecs[0] is not None
    assert vecs[0].shape[0] == 304

    analyzer = CameraZoneAnalyzer(camera_id=91)
    th = DynamicThresholds(enable_vlm_activity=False, enable_waiter_call_alerts=False)

    class _Boxes:
        def __init__(self, tid_val):
            self.xyxy = torch.tensor([[100.0, 60.0, 260.0, 340.0]], dtype=torch.float32)
            self.conf = torch.tensor([0.92], dtype=torch.float32)
            self.cls = torch.tensor([0.0], dtype=torch.float32)
            self.id = torch.tensor([tid_val], dtype=torch.int64)

        def __len__(self):
            return 1

    class _Kps:
        def __init__(self):
            arr = np.zeros((1, 17, 3), dtype=np.float32)
            arr[0, 5] = [140.0, 140.0, 0.9]
            arr[0, 6] = [220.0, 140.0, 0.9]
            self.data = torch.tensor(arr, dtype=torch.float32)

    class _Pose:
        def __init__(self, tid_val):
            self.boxes = _Boxes(tid_val)
            self.keypoints = _Kps()
            self.names = {0: "person"}
            self.masks = None
            self.orig_shape = (400, 400)

    # Frame 1: Anil wearing solid BLUE shirt at box [100..260, 60..340]
    blue_frame = np.full((400, 400, 3), 200, dtype=np.uint8)
    blue_frame[60:340, 100:260] = (210, 40, 20)  # BGR blue
    analyzer.process_frame(
        (400, 400),
        _Pose(1),
        None,
        th,
        now=100.0,
        frame_bgr=blue_frame,
        track_identities={1: {"employee_id": 8, "name": "Anil", "role": "employee", "confidence": 0.85}},
    )
    assert analyzer.last_overlay_persons[0]["employee_name"] == "Anil"

    # Frame 2: New track wearing bright ORANGE/RED shirt steps into same box -> carryover MUST block Anil!
    # Run 2 frames so BoT-SORT activates the newly split appearance track cleanly after rejecting track #1.
    red_frame = np.full((400, 400, 3), 200, dtype=np.uint8)
    red_frame[60:340, 100:260] = (15, 25, 230)  # BGR bright red
    for t_r in (100.5, 100.8):
        analyzer.process_frame(
            (400, 400),
            _Pose(2),
            None,
            th,
            now=t_r,
            frame_bgr=red_frame,
            track_identities={},
        )
    assert len(analyzer.last_overlay_persons) == 1
    assert analyzer.last_overlay_persons[0]["employee_name"] is None


def test_botsort_xywh_encoder_consistency_and_no_self_contradiction():
    """Verify BoT-SORT (cx,cy,w,h,idx) features match direct _AppearanceEncoder xywh calls and never wipe steady tracks."""
    import torch
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    models_dir = VISION_DIR / "models"
    analyzer = CameraZoneAnalyzer(camera_id=913, model_cache_dir=models_dir if models_dir.exists() else None)
    th = DynamicThresholds()
    assert abs(float(th.face_match_threshold) - 0.35) < 0.001

    class _Boxes:
        def __init__(self, tid_val):
            self.xyxy = torch.tensor([[100.0, 60.0, 260.0, 340.0]], dtype=torch.float32)
            self.conf = torch.tensor([0.88], dtype=torch.float32)
            self.id = torch.tensor([tid_val], dtype=torch.float32)
            self.cls = torch.tensor([0.0], dtype=torch.float32)

        def __len__(self):
            return 1

    class _Kps:
        def __init__(self):
            arr = np.zeros((1, 17, 3), dtype=np.float32)
            arr[0, 5] = [140.0, 140.0, 0.9]
            arr[0, 6] = [220.0, 140.0, 0.9]
            self.data = torch.tensor(arr, dtype=torch.float32)

    class _Pose:
        def __init__(self, tid_val):
            self.boxes = _Boxes(tid_val)
            self.keypoints = _Kps()
            self.names = {0: "person"}
            self.masks = None
            self.orig_shape = (400, 400)

    # Heterogeneous person crop (non-uniform colors + shirt bands) so OSNet & HSV depend tightly on crop alignment
    rng = np.random.default_rng(7)
    frame = rng.integers(140, 210, (400, 400, 3), dtype=np.uint8)
    frame[70:140, 140:220] = (90, 130, 175)
    frame[140:240, 110:250] = (180, 65, 35)
    frame[240:335, 115:245] = (40, 50, 75)

    seen_tids = []
    for k in range(5):
        analyzer.process_frame((400, 400), _Pose(1), None, th, now=200.0 + k * 0.25, frame_bgr=frame)
        assert len(analyzer.last_overlay_persons) == 1, f"Track dropped at tick {k}!"
        seen_tids.append(int(analyzer.last_overlay_persons[0]["tid"]))

    assert len(set(seen_tids)) == 1, f"Steady track ID drifted/wiped across ticks: {seen_tids}"
    if analyzer.byte_tracker.tracker_backend == "botsort_reid":
        st0 = analyzer.byte_tracker._ul_tracker.tracked_stracks[0]
        direct_xywh = np.array([[180.0, 200.0, 160.0, 280.0]], dtype=np.float32)
        f_direct = analyzer.byte_tracker._encoder(frame, direct_xywh)[0]
        assert f_direct is not None and st0.curr_feat is not None
        cos_agree = float(np.dot(f_direct, st0.curr_feat / np.linalg.norm(st0.curr_feat)))
        assert cos_agree >= 0.99, f"BoT-SORT xywh feature drifted from encoder: {cos_agree:.4f}"


def test_back_turned_grazing_neighbor_reid_recovers_without_hijack(tmp_path):
    """Standing back-turned known employee grazing a chair (<0.22 IoU) MUST re-acquire name via OSNet 360 Re-ID."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(12)

    def _unit(seed_vec):
        v = seed_vec.astype(np.float32)
        return v / np.linalg.norm(v)

    v_emp = _unit(rng.standard_normal(512))
    v_other = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 11, "name": "Devender", "role": "employee", "active": True, "face_embeddings": [v_emp.tolist()]},
            {"id": 12, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_other.tolist()]},
        ]
    )
    # Mark Devender as face-verified today with 256-D OSNet body + torso signature
    from app.face_attendance import BODY_REID_DIM

    b_dev = _unit(rng.standard_normal(BODY_REID_DIM))
    b_anil = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.add(11)
    matcher._profiles[11].body_embeddings = [b_dev]
    matcher._profiles[12].body_embeddings = [b_anil]
    # Back-turned query matches Devender at 0.69 (typical front-to-back OSNet cosine drop, below old 0.74 floor!)
    ortho = _unit(rng.standard_normal(BODY_REID_DIM) - float(np.dot(b_dev, rng.standard_normal(BODY_REID_DIM))) * b_dev)
    b_back_query = _unit(0.69 * b_dev + 0.723 * ortho)

    class _MockReID:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_back_query]

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID()
    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Track 28 standing with back turned (nose_vis=0.05 < 0.14), box grazing coworker Track 1 (IoU ~ 0.08 < 0.22)
    kp_back = np.zeros((17, 3), dtype=np.float32)
    kp_back[0] = [0.55, 0.22, 0.05]
    kp_back[5] = [0.50, 0.34, 0.90]
    kp_back[6] = [0.60, 0.34, 0.90]
    kp_back[11] = [0.52, 0.56, 0.85]
    kp_back[12] = [0.58, 0.56, 0.85]
    kp_front = kp_back.copy()
    kp_front[0] = [0.38, 0.25, 0.90]

    boxes = [(0.30, 0.20, 0.52, 0.80), (0.49, 0.18, 0.64, 0.85)]  # IoU ~ 0.085
    kps_map = {1: kp_front, 28: kp_back}
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=12, locked_name="Anil", locked_role="employee", locked_conf=0.80,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    for t_s in (100.0, 100.5):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=list(zip([1, 28], boxes)),
            kps_norms=kps_map,
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(28, {}).get("name") == "Devender", f"Back-turned track #28 stayed unnamed: {out}"
    assert out.get(1, {}).get("name") == "Anil"


def test_shared_desk_torso_gallery_and_back_turned_standing_behind_coworker(tmp_path):
    """Sitting at shared desk with outer IoU >= 0.08 still learns inner torso Re-ID & recovers when standing behind neighbor."""
    from app.face_attendance import BODY_REID_DIM

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(77)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_sunil = _unit(rng.standard_normal(512))
    v_coworker = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 21, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]},
            {"id": 22, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_coworker.tolist()]},
        ]
    )
    b_sunil_torso = _unit(rng.standard_normal(BODY_REID_DIM))
    b_parul = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._profiles[22].body_embeddings = [b_parul]

    # Build a query with cos=0.69 to Sunil's seated torso while standing with back turned behind Parul
    ortho = _unit(rng.standard_normal(BODY_REID_DIM) - float(np.dot(b_sunil_torso, rng.standard_normal(BODY_REID_DIM))) * b_sunil_torso)
    b_stand_back = _unit(0.69 * b_sunil_torso + 0.723 * ortho)

    class _MockReID2:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            # When Sunil (#3) is seated (`bbox_norm[3] < 0.75`), return torso emb; when standing #143, return back emb
            if bbox_norm[0] > 0.45 and bbox_norm[3] < 0.72:
                return [b_sunil_torso]
            if bbox_norm[0] > 0.45:
                return [b_stand_back]
            return [b_parul]

    class _NoDet2:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID2()
    matcher._detector = _NoDet2()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    # Frame 1: Parul (#1, left) & Sunil (#3, right) seated with outer bbox overlap (~0.10 IoU) but separated inner torsos
    kp_parul = np.zeros((17, 3), dtype=np.float32)
    kp_parul[0] = [0.30, 0.30, 0.90]
    kp_parul[5:7] = [[0.24, 0.40, 0.90], [0.34, 0.40, 0.90]]
    kp_parul[11:13] = [[0.25, 0.62, 0.90], [0.33, 0.62, 0.90]]

    kp_sunil_seat = np.zeros((17, 3), dtype=np.float32)
    kp_sunil_seat[0] = [0.60, 0.28, 0.90]
    kp_sunil_seat[5:7] = [[0.55, 0.38, 0.90], [0.66, 0.38, 0.90]]
    kp_sunil_seat[11:13] = [[0.56, 0.60, 0.90], [0.65, 0.60, 0.90]]

    matcher._face_verified_today.add(21)
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=22, locked_name="Parul", locked_role="employee", locked_conf=0.82,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher._track_states[3] = _TrackIdentityState(
        locked_emp_id=21, locked_name="Sunil", locked_role="employee", locked_conf=0.84,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    # Outer boxes overlap ~0.11 (> 0.05 old cutoff!), inner torso boxes have 0.0 IoU
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(1, (0.20, 0.25, 0.52, 0.72)), (3, (0.46, 0.24, 0.72, 0.70))],
        kps_norms={1: kp_parul, 3: kp_sunil_seat},
        now=100.0,
        enable_body_reid=True,
    )
    assert len(matcher._profiles[21].body_embeddings) >= 1, "Shared-desk overlap starved Sunil's inner-torso Re-ID gallery!"

    # Frame 2-3: Sunil stands up as #143 with back turned behind Parul (outer IoU ~ 0.24 > old 0.22 cutoff, torso IoU = 0.0)
    matcher._track_states.pop(3, None)
    matcher._lost_verified_tracks.clear()
    kp_sunil_stand_back = np.zeros((17, 3), dtype=np.float32)
    kp_sunil_stand_back[0] = [0.62, 0.16, 0.04]
    kp_sunil_stand_back[5:7] = [[0.56, 0.28, 0.92], [0.68, 0.28, 0.92]]
    kp_sunil_stand_back[11:13] = [[0.57, 0.52, 0.88], [0.67, 0.52, 0.88]]
    out = {}
    for t_s in (103.0, 103.5):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(1, (0.20, 0.25, 0.54, 0.82)), (143, (0.46, 0.14, 0.74, 0.86))],
            kps_norms={1: kp_parul, 143: kp_sunil_stand_back},
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(143, {}).get("name") == "Sunil", f"Back-turned standing track #143 stayed unnamed: {out}"


def test_foreground_back_turned_person_reid_exempt_from_rear_overlap(tmp_path):
    """Foreground back-turned person (#49, y2=0.96) covering rear seated coworker (y2=0.82, IoU=0.38) recovers identity."""
    from app.face_attendance import BODY_REID_DIM

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(99)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_sunil = _unit(rng.standard_normal(512))
    v_mitali = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 31, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]},
            {"id": 32, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
        ]
    )
    b_sunil = _unit(rng.standard_normal(BODY_REID_DIM))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.add(31)
    matcher._profiles[31].body_embeddings = [b_sunil]
    matcher._profiles[32].body_embeddings = [b_mitali]

    ortho = _unit(rng.standard_normal(BODY_REID_DIM) - float(np.dot(b_sunil, rng.standard_normal(BODY_REID_DIM))) * b_sunil)
    b_fg_back = _unit(0.70 * b_sunil + 0.714 * ortho)

    class _MockReID3:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_fg_back]

    class _NoDet3:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID3()
    matcher._detector = _NoDet3()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    kp_mitali = np.zeros((17, 3), dtype=np.float32)
    kp_mitali[0] = [0.58, 0.42, 0.90]
    kp_mitali[5:7] = [[0.54, 0.50, 0.90], [0.62, 0.50, 0.90]]
    kp_mitali[11:13] = [[0.55, 0.70, 0.85], [0.61, 0.70, 0.85]]

    kp_sunil_fg = np.zeros((17, 3), dtype=np.float32)
    kp_sunil_fg[0] = [0.50, 0.48, 0.04]
    kp_sunil_fg[5:7] = [[0.42, 0.58, 0.92], [0.56, 0.58, 0.92]]
    kp_sunil_fg[11:13] = [[0.43, 0.80, 0.88], [0.55, 0.80, 0.88]]

    # Mitali (#5, rear, y2=0.82) locked; Sunil (#49, foreground, y2=0.96, heavy ~0.38 outer IoU!)
    matcher._track_states[5] = _TrackIdentityState(
        locked_emp_id=32, locked_name="Mitali", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    out = {}
    for t_s in (100.0, 100.5):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(5, (0.48, 0.38, 0.65, 0.82)), (49, (0.40, 0.42, 0.60, 0.96))],
            kps_norms={5: kp_mitali, 49: kp_sunil_fg},
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(49, {}).get("name") == "Sunil", f"Foreground back-turned #49 stayed unnamed: {out}"


def test_back_turned_noisy_ear_keypoints_foreground_still_recovers_reid(tmp_path):
    """YOLO noisy ear keypoints (0.45) on back of hair MUST NOT block foreground OSNet Re-ID recovery."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState, _is_back_turned_pose

    rng = np.random.default_rng(123)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    kp_noisy_back = np.zeros((17, 3), dtype=np.float32)
    kp_noisy_back[0] = [0.62, 0.56, 0.05]  # nose hidden
    kp_noisy_back[1:3] = [[0.60, 0.55, 0.04], [0.64, 0.55, 0.04]]  # eyes hidden
    kp_noisy_back[3:5] = [[0.58, 0.56, 0.45], [0.66, 0.56, 0.42]]  # NOISY ear dots from hair!
    kp_noisy_back[5:7] = [[0.55, 0.64, 0.92], [0.70, 0.64, 0.92]]
    assert _is_back_turned_pose(kp_noisy_back) is True

    kp_mitali = np.zeros((17, 3), dtype=np.float32)
    kp_mitali[0] = [0.61, 0.46, 0.90]
    kp_mitali[5:7] = [[0.56, 0.53, 0.90], [0.67, 0.53, 0.90]]

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_sunil = _unit(rng.standard_normal(512))
    v_mitali = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 41, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]},
            {"id": 42, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
        ]
    )
    b_sunil = _unit(rng.standard_normal(BODY_REID_DIM))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.add(41)
    matcher._profiles[41].body_embeddings = [b_sunil]
    matcher._profiles[42].body_embeddings = [b_mitali]
    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_sunil, raw_o)) * b_sunil)
    b_probe = _unit(0.72 * b_sunil + 0.694 * ortho)

    class _MockReID:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_probe]

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID()
    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    matcher._track_states[5] = _TrackIdentityState(
        locked_emp_id=42, locked_name="Mitali", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )

    out = {}
    for t_s in (100.0, 100.5):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(5, (0.55, 0.41, 0.68, 0.63)), (4, (0.56, 0.52, 0.72, 0.78))],
            kps_norms={5: kp_mitali, 4: kp_noisy_back},
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(4, {}).get("name") == "Sunil", f"Noisy-ear back-turned #4 stayed unnamed: {out}"
    assert out.get(5, {}).get("name") == "Mitali"


def test_assign_track_to_employee_and_id_reason_diagnostics(tmp_path):
    """1-click assign_track_to_employee locks immediately, caches daily OSNet vectors, and enforces mutual exclusivity; unmatched tracks emit id_reason."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(7)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_sunil = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [{"id": 51, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]}]
    )
    b_back = _unit(rng.standard_normal(BODY_REID_DIM))

    class _MockReID:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_back]

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID()
    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)

    # Initially no body profile today -> emits clear id_reason
    ids_0, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(4, (0.55, 0.50, 0.72, 0.78))],
        now=10.0,
        enable_body_reid=True,
    )
    assert 4 not in ids_0
    reasons = matcher.get_track_id_reasons()
    assert 4 in reasons and reasons[4]

    # Suppose a stale duplicate clone existed on track 99
    matcher._track_states[99] = _TrackIdentityState(
        locked_emp_id=51, locked_name="Sunil", locked_role="employee", locked_conf=0.55,
        locked_by_body_reid=True, last_verified_at=9.0, last_seen_at=9.0,
    )

    assigned = matcher.assign_track_to_employee(
        track_id=4,
        employee_id=51,
        raw_frame_bgr=frame,
        bbox_norm=(0.55, 0.50, 0.72, 0.78),
        kps_norm=None,
        now=11.0,
    )
    assert assigned is not None
    assert assigned["name"] == "Sunil"
    assert assigned["vectors_added"] == 1
    assert 51 in matcher._face_verified_today
    assert matcher._track_states[99].locked_emp_id is None
    assert 99 in matcher.pop_recently_cleared_tids()
    dirty = matcher.pop_dirty_daily_caches()
    assert len(dirty) == 1 and dirty[0]["employee_id"] == 51
    assert len(dirty[0]["daily_body_embeddings"]) == 1


def test_hat_occluded_verified_employee_recovers_via_osnet_and_unknown_cluster_persists(tmp_path):
    """Hat-occluded verified employee (Parul) recovers via OSNet despite face mismatch; stranger keeps 1 unknown_cluster_id across track IDs."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(2026)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_parul = _unit(rng.standard_normal(512))
    v_mitali = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 61, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
            {"id": 62, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
        ]
    )
    b_parul = _unit(rng.standard_normal(BODY_REID_DIM))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))
    b_stranger = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.add(61)
    matcher._profiles[61].body_embeddings = [b_parul]
    matcher._profiles[62].body_embeddings = [b_mitali]

    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_parul, raw_o)) * b_parul)
    b_parul_hat = _unit(0.76 * b_parul + 0.65 * ortho)

    class _MockReID:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            # Left person (<0.45) = Parul in Santa hat; Right person (>0.45) = Stranger
            cx = (bbox_norm[0] + bbox_norm[2]) * 0.5
            return [b_parul_hat] if cx < 0.45 else [b_stranger]

    class _NoDet:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReID()
    matcher._detector = _NoDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    # Simulate Parul having had a face mismatch under Santa hat (had_face_mismatch=True)
    matcher._track_states[276] = _TrackIdentityState(
        had_face_mismatch=True, had_face_mismatch_at=100.0, first_seen_at=98.0, last_seen_at=100.0
    )
    out = {}
    for t_s in (100.5, 101.0, 101.5):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[
                (276, (0.18, 0.10, 0.34, 0.55)),
                (256, (0.50, 0.15, 0.65, 0.50)),
            ],
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(276, {}).get("name") == "Parul", f"Hat-occluded Parul stuck as Person 276: {out}"
    assert 256 not in out
    c1 = matcher.get_track_unknown_clusters().get(256)
    assert c1 and c1.startswith("unk_")

    # Stranger track ID jumps 256 -> 299: MUST keep the exact same unknown_cluster_id!
    out2, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(299, (0.52, 0.16, 0.67, 0.51))],
        now=105.0,
        enable_body_reid=True,
        body_reid_threshold=0.62,
    )
    assert 299 not in out2
    assert matcher.get_track_unknown_clusters().get(299) == c1


def test_view_bucketed_body_gallery_preserves_side_and_back_slots(tmp_path):
    """Filling 18 front-view vectors MUST NOT starve side/back view buckets; eviction keeps all 3 angles."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher

    rng = np.random.default_rng(777)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_emp = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [{"id": 71, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_emp.tolist()]}]
    )
    anchor = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._record_body_embedding(71, anchor, view_bucket="front")
    # Insert 17 distinct front-view vectors (cosine ~0.55..0.75 to anchor, <0.88 pairwise) to fill all 18 slots
    for _ in range(17):
        noise = _unit(rng.standard_normal(BODY_REID_DIM))
        vec = _unit(0.60 * anchor + 0.80 * noise)
        matcher._record_body_embedding(71, vec, view_bucket="front")
    prof = matcher._profiles[71]
    assert len(prof.body_embeddings) == 18

    # Now side-view and back-view arrive -> MUST evict oldest 'front' (>6) and preserve BOTH 'side' & 'back'!
    side_vec = _unit(0.55 * anchor + 0.835 * _unit(rng.standard_normal(BODY_REID_DIM)))
    back_vec = _unit(0.52 * anchor + 0.854 * _unit(rng.standard_normal(BODY_REID_DIM)))
    matcher._record_body_embedding(71, side_vec, view_bucket="side")
    matcher._record_body_embedding(71, back_vec, view_bucket="back")
    assert len(prof.body_embeddings) == 18
    assert len(prof.body_view_buckets) == 18
    assert "side" in prof.body_view_buckets
    assert "back" in prof.body_view_buckets


def test_continuous_verified_track_learns_side_profile_and_recovers_without_swap(tmp_path):
    """Side-profile adaptation accepts safe continuous tracks, blocks coworker drift, and recovers seated side-profile via OSNet."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(888)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_deepak = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 81, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [v_deepak.tolist()]},
            {"id": 82, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        ]
    )

    # 1. Immutable Gold Biometric Gallery: noisy 16px side-profile vectors MUST NEVER mutate enrolled embeddings!
    side_face_arr = np.array(
        [100.0, 100.0, 40.0, 45.0, 110.0, 116.0, 113.6, 116.0, 118.2, 125.0, 114.0, 135.0, 122.0, 135.0, 0.58],
        dtype=np.float32,
    )
    side_deepak = _unit(0.55 * v_deepak + 0.835 * _unit(rng.standard_normal(512)))
    side_deepak = _unit(side_deepak - float(np.dot(side_deepak, v_meeth)) * v_meeth)
    prof_deepak = matcher._profiles[81]
    assert len(prof_deepak.session_embeddings) == 0
    matcher._maybe_adapt_session_gallery(
        prof_deepak, side_deepak, side_face_arr, matcher._profiles, threshold=0.40, allow_side_angle=True
    )
    assert len(prof_deepak.session_embeddings) == 0, "Side-profile vector mutated immutable gold biometric gallery!"

    # 2. Cross-employee drift vector is ALSO strictly rejected!
    drift_vec = _unit(0.55 * v_deepak + 0.45 * v_meeth)
    matcher._maybe_adapt_session_gallery(
        prof_deepak, drift_vec, side_face_arr, matcher._profiles, threshold=0.40, allow_side_angle=True
    )
    assert len(prof_deepak.session_embeddings) == 0, "Side-profile adaptation allowed cross-employee drift!"

    # 3. Seated side-profile track (#43) sitting behind locked Meethanshu (#10) with slight outer overlap (torso_ov=0.0)
    #    MUST recover Deepak via 360 OSNet Re-ID without swapping!
    b_deepak = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.add(81)
    matcher._profiles[81].body_embeddings = [b_deepak]
    matcher._profiles[81].body_view_buckets = ["side"]
    matcher._profiles[82].body_embeddings = [b_meeth]
    matcher._profiles[82].body_view_buckets = ["front"]

    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_deepak, raw_o)) * b_deepak)
    b_deepak_side = _unit(0.75 * b_deepak + 0.66 * ortho)

    class _MockReIDSide:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_deepak_side]

    class _NoDetSide:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDSide()
    matcher._detector = _NoDetSide()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    # Steep side-profile pose for track 43 (one eye + one ear visible, nose offset)
    kp_side_43 = np.zeros((17, 3), dtype=np.float32)
    kp_side_43[0] = [0.38, 0.38, 0.72]
    kp_side_43[1] = [0.37, 0.37, 0.65]
    kp_side_43[2] = [0.36, 0.37, 0.05]  # far eye occluded
    kp_side_43[3] = [0.35, 0.38, 0.78]
    kp_side_43[4] = [0.34, 0.38, 0.04]  # far ear occluded
    kp_side_43[5:7] = [[0.33, 0.45, 0.90], [0.39, 0.45, 0.85]]

    kp_meeth_10 = np.zeros((17, 3), dtype=np.float32)
    kp_meeth_10[0] = [0.35, 0.62, 0.90]
    kp_meeth_10[5:7] = [[0.28, 0.68, 0.92], [0.42, 0.68, 0.92]]

    matcher._track_states[10] = _TrackIdentityState(
        locked_emp_id=82, locked_name="Meethanshu", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, face_detected_ever=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    out = {}
    for t_s in (100.5, 101.0):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[
                (10, (0.25, 0.56, 0.46, 0.92)),
                (43, (0.28, 0.33, 0.42, 0.64)),  # slight outer overlap (~0.15) with Meethanshu, inner torsos disjoint!
            ],
            kps_norms={10: kp_meeth_10, 43: kp_side_43},
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(43, {}).get("name") == "Deepak", f"Seated side-profile #43 stayed unnamed: {out}"
    assert out.get(10, {}).get("name") == "Meethanshu"
    assert 10 in matcher.get_face_confirmed_tids()


def test_layer4_face_match_always_beats_body_reid_and_preempts_hijacker(tmp_path):
    """Real ArcFace face lock (0.46) MUST beat and preempt a higher-score Body-ReID lock (0.74) on another track."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(901)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_meeth = _unit(rng.standard_normal(512))
    v_other = _unit(rng.standard_normal(512))
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 91, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
            {"id": 92, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_other.tolist()]},
        ]
    )

    # Probe face matching Meethanshu at 0.48 cosine (3/4 monitor angle: 48px, det=0.70, eye=0.14, yaw=1.33)
    raw_o = rng.standard_normal(512)
    ortho = _unit(raw_o - float(np.dot(v_meeth, raw_o)) * v_meeth - float(np.dot(v_other, raw_o)) * v_other)
    v_probe_meeth = _unit(0.48 * v_meeth + 0.877 * ortho)

    # Track 4 sits at (0.23, 0.39, 0.40, 0.69) in 640x360 -> center x=201, y=170; head at (201, 150)
    face_4 = np.array(
        [176.0, 130.0, 48.0, 50.0, 190.0, 148.0, 196.7, 148.0, 202.2, 158.0, 194.0, 171.0, 203.0, 171.0, 0.70],
        dtype=np.float32,
    )

    class _MockDet:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            if input_size == (480, 480):
                return np.array([face_4], dtype=np.float32)
            # Express Newcomer Fast Path invokes 320px head-ROI directly for unlocked Track #4!
            ih, iw = img.shape[:2]
            fw_r, fh_r = 0.38 * iw, 0.42 * ih
            fx_r, fy_r = 0.50 * iw - 0.5 * fw_r, 0.42 * ih - 0.5 * fh_r
            lex_r, rex_r = fx_r + 0.30 * fw_r, fx_r + 0.44 * fw_r
            nx_r = (lex_r + rex_r) * 0.5 + 1.33 * (rex_r - lex_r)
            ey_r, ny_r, my_r = fy_r + 0.36 * fh_r, fy_r + 0.56 * fh_r, fy_r + 0.80 * fh_r
            return np.array(
                [[fx_r, fy_r, fw_r, fh_r, lex_r, ey_r, rex_r, ey_r, nx_r, ny_r, fx_r + 0.36 * fw_r, my_r, fx_r + 0.56 * fw_r, my_r, 0.70]],
                dtype=np.float32,
            )

    class _MockRec:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_probe_meeth

        def feature_tta(self, aligned):
            return v_probe_meeth

    matcher._detector = _MockDet()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRec()
    matcher._body_reid = None
    matcher._reid_init_attempted = True

    # Unregistered girl (#20) holds a FAKE Body-ReID lock as Meethanshu with high locked_conf=0.74!
    matcher._track_states[20] = _TrackIdentityState(
        locked_emp_id=91,
        locked_name="Meethanshu",
        locked_role="employee",
        locked_conf=0.74,
        locked_by_body_reid=True,
        strong_face_verified=False,
        last_verified_at=100.0,
        last_seen_at=100.0,
    )
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids_out, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (20, (0.38, 0.20, 0.48, 0.35)),
            (4, (0.23, 0.39, 0.40, 0.69)),
        ],
        head_norms={4: (0.312, 0.43)},
        now=101.0,
        match_threshold=0.40,
        enable_body_reid=False,
    )
    assert ids_out.get(4, {}).get("name") == "Meethanshu", f"Real Meethanshu #4 failed to win over Body-ReID: {ids_out}"
    assert 20 not in ids_out, f"Hijacker #20 was NOT unlocked after biometric preemption: {ids_out}"
    assert 20 in matcher.pop_recently_cleared_tids()
    assert matcher._track_states[20].face_vetoed_emps.get(91, 0) >= 2


def test_unregistered_stranger_in_matching_black_top_never_steals_employee_via_osnet(tmp_path):
    """Unregistered girl in black top (OSNet=0.65, face mismatch x2) MUST NEVER steal Meethanshu even >10s later."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher

    rng = np.random.default_rng(902)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_meeth = _unit(rng.standard_normal(512))
    v_mitali = _unit(rng.standard_normal(512))
    v_stranger = _unit(rng.standard_normal(512))
    # Ensure stranger face is orthogonal (<0.05) to enrolled staff
    v_stranger = _unit(v_stranger - float(np.dot(v_stranger, v_meeth)) * v_meeth - float(np.dot(v_stranger, v_mitali)) * v_mitali)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 91, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
            {"id": 92, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
        ]
    )
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))
    matcher._face_verified_today.update({91, 92})
    matcher._profiles[91].body_embeddings = [b_meeth]
    matcher._profiles[92].body_embeddings = [b_mitali]

    # Even if her black top scores 0.80 OSNet against Meethanshu later, face veto MUST block her permanently!
    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_meeth, raw_o)) * b_meeth)
    b_girl_black = _unit(0.80 * b_meeth + 0.60 * ortho)

    face_visible = {"on": True}
    # Girl at (0.38, 0.20, 0.48, 0.35) in 640x360 -> box x=243..307, y=72..126; face center (275, 92)
    face_girl = np.array(
        [261.0, 78.0, 28.0, 30.0, 269.0, 89.0, 276.0, 89.0, 273.0, 96.0, 270.0, 103.0, 276.0, 103.0, 0.68],
        dtype=np.float32,
    )

    class _MockDetGirl:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            if not face_visible["on"]:
                return np.empty((0, 15), dtype=np.float32)
            if input_size == (480, 480):
                return np.array([face_girl], dtype=np.float32)
            ih, iw = img.shape[:2]
            fw_r, fh_r = 0.42 * iw, 0.50 * ih
            fx_r, fy_r = 0.50 * iw - 0.5 * fw_r, 0.45 * ih - 0.5 * fh_r
            return np.array(
                [[fx_r, fy_r, fw_r, fh_r, fx_r + 0.30 * fw_r, fy_r + 0.36 * fh_r, fx_r + 0.56 * fw_r, fy_r + 0.36 * fh_r, fx_r + 0.43 * fw_r, fy_r + 0.56 * fh_r, fx_r + 0.34 * fw_r, fy_r + 0.80 * fh_r, fx_r + 0.54 * fw_r, fy_r + 0.80 * fh_r, 0.68]],
                dtype=np.float32,
            )

    class _MockRecGirl:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_stranger

        def feature_tta(self, aligned):
            return v_stranger

    class _MockReIDGirl:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_girl_black]

    matcher._detector = _MockDetGirl()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRecGirl()
    matcher._body_reid = _MockReIDGirl()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    # 2 checks while her face is visible -> confirms non-matching face & vetoes Meethanshu permanently
    for t_s in (100.0, 102.0):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(36, (0.38, 0.20, 0.48, 0.35))],
            head_norms={36: (0.43, 0.255)},
            now=t_s,
            match_threshold=0.40,
            enable_body_reid=True,
        )
        assert 36 not in out
    assert matcher._track_states[36].face_mismatch_count >= 2
    assert matcher._track_states[36].face_vetoed_emps.get(91, 0) >= 2

    # Now 15 seconds later (> old 6s auto-expiry!), her face hides behind laptop -> MUST STILL NOT steal Meethanshu!
    face_visible["on"] = False
    for t_s in (117.0, 118.0, 119.0, 120.0):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(36, (0.38, 0.20, 0.48, 0.35))],
            head_norms={36: (0.43, 0.255)},
            now=t_s,
            match_threshold=0.40,
            enable_body_reid=True,
        )
        assert 36 not in out, f"Unregistered girl stole identity after hiding behind laptop: {out}"


def test_body_reid_lock_auto_unlocks_on_partial_non_matching_face_behind_laptop(tmp_path):
    """Tentative Body-ReID lock MUST auto-unlock in 2 checks on a partial face (clear_unlock=False) with l_max < 0.22."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(903)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_meeth = _unit(rng.standard_normal(512))
    v_stranger = _unit(rng.standard_normal(512))
    v_stranger = _unit(v_stranger - float(np.dot(v_stranger, v_meeth)) * v_meeth)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [{"id": 91, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]}]
    )

    # Partial face above laptop lid: fw=24px, det=0.52 (< 0.62 -> _is_clear_unlock_face is FALSE!), eye_span=0.14
    partial_face = np.array(
        [263.0, 80.0, 24.0, 26.0, 270.0, 90.0, 273.4, 90.0, 275.0, 96.0, 271.0, 102.0, 276.0, 102.0, 0.52],
        dtype=np.float32,
    )

    class _MockDetP:
        def detect(self, img, input_size=(480, 480), score_threshold=0.4, max_num=24):
            if img.shape[1] == 640:
                return np.array([partial_face], dtype=np.float32)
            return np.empty((0, 15), dtype=np.float32)

    class _MockRecP:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_stranger

        def feature_tta(self, aligned):
            return v_stranger

    matcher._detector = _MockDetP()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRecP()
    matcher._body_reid = None
    matcher._reid_init_attempted = True

    matcher._track_states[36] = _TrackIdentityState(
        locked_emp_id=91,
        locked_name="Meethanshu",
        locked_role="employee",
        locked_conf=0.70,
        locked_by_body_reid=True,
        strong_face_verified=False,
        last_verified_at=100.0,
        last_seen_at=100.0,
    )
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    for t_s in (101.0, 102.0):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[(36, (0.38, 0.20, 0.48, 0.35))],
            head_norms={36: (0.43, 0.258)},
            now=t_s,
            match_threshold=0.40,
            enable_body_reid=False,
        )
    assert 36 not in out, f"Fake Body-ReID lock refused to auto-unlock on partial stranger face: {out}"
    assert matcher._track_states[36].face_vetoed_emps.get(91, 0) >= 2


def test_side_seated_parul_builds_upper_gallery_and_recovers_behind_foreground_meethanshu(tmp_path):
    """Side-seated Parul behind Meethanshu builds upper-body OSNet vectors and recovers on Person 13 overlap jump."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(904)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_parul = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 95, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
            {"id": 91, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        ]
    )
    b_parul_upper = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth_black = _unit(rng.standard_normal(BODY_REID_DIM))

    class _MockReIDUpper:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            # Upper clipped box (y2 <= 0.43) sees Parul's clean pink upper body; full overlapping box sees Meethanshu's jacket!
            if bbox_norm[3] <= 0.45 and bbox_norm[1] < 0.35:
                return [b_parul_upper]
            return [b_meeth_black]

    class _NoDetU:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDUpper()
    matcher._detector = _NoDetU()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Parul (#7) is side-seated with sustained biometric face lock (face_verify_hits=2, strong_face_verified=False)
    # overlapping foreground Meethanshu (#4)
    matcher._track_states[4] = _TrackIdentityState(
        locked_emp_id=91, locked_name="Meethanshu", locked_role="employee", locked_conf=0.82,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher._track_states[7] = _TrackIdentityState(
        locked_emp_id=95, locked_name="Parul", locked_role="employee", locked_conf=0.45,
        strong_face_verified=False, face_verify_hits=2, last_verified_at=100.0, last_seen_at=100.0,
    )

    # Frame 1: Parul (#7) learns upper-body OSNet vectors cleanly above foreground Meethanshu (#4)
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (4, (0.23, 0.39, 0.40, 0.69)),
            (7, (0.28, 0.25, 0.39, 0.48)),
        ],
        head_norms={4: (0.31, 0.45), 7: (0.33, 0.31)},
        now=100.0,
        enable_body_reid=True,
    )
    assert len(matcher._profiles[95].body_embeddings) >= 1, "Side-seated Parul failed to build upper-body gallery!"

    # Frame 2: Track #7 drops and reappears as #13 whose pose box stretches downward over Meethanshu (IoU~0.35!)
    out2, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (4, (0.23, 0.39, 0.40, 0.69)),
            (13, (0.22, 0.25, 0.39, 0.52)),
        ],
        head_norms={4: (0.31, 0.45), 13: (0.32, 0.315)},
        now=101.0,
        enable_body_reid=True,
    )
    assert out2.get(13, {}).get("name") == "Parul", f"Parul -> Person 13 failed upper-body stitch recovery: {out2}"
    assert out2.get(4, {}).get("name") == "Meethanshu"


def test_biometric_face_lock_never_expires_after_45s_side_stool_movement(tmp_path):
    """Side-seated biometric face lock (strong_face_verified=False) MUST NEVER auto-wipe after 45s or a 45s occlusion."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(910)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_parul = _unit(rng.standard_normal(512))
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [{"id": 95, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]}]
    )

    class _NoDetStool:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._detector = _NoDetStool()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = None
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Track #8 locked by biometric face (side-angle -> strong_face_verified=False)
    matcher._track_states[8] = _TrackIdentityState(
        locked_emp_id=95,
        locked_name="Parul",
        locked_role="employee",
        locked_conf=0.45,
        strong_face_verified=False,
        locked_by_body_reid=False,
        face_verify_hits=1,
        last_verified_at=100.0,
        last_seen_at=100.0,
    )
    # 1. 150 seconds later (> old 45s amnesia timer!) with zero visible face -> MUST STILL BE Parul!
    ids1, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(8, (0.28, 0.25, 0.39, 0.48))],
        head_norms={8: (0.33, 0.31)},
        now=250.0,
        enable_body_reid=False,
    )
    assert ids1.get(8, {}).get("name") == "Parul", f"45s amnesia wiped Parul on unbroken track #8: {ids1}"

    # 2. Occluded behind foreground coworker for 45 seconds (> old 30s stale prune!), then BoT-SORT restores #8!
    matcher.identify_tracks(raw_frame_bgr=frame, tracked_norms=[], now=285.0, enable_body_reid=False)
    ids2, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(8, (0.29, 0.26, 0.40, 0.49))],
        head_norms={8: (0.34, 0.32)},
        now=295.0,
        enable_body_reid=False,
    )
    assert ids2.get(8, {}).get("name") == "Parul", f"45s occlusion erased Parul from track #8: {ids2}"


def test_stool_rolling_left_right_recovers_via_wider_upper_body_stitch(tmp_path):
    """Side-seated Parul rolling 0.14 left/right on a stool across a 12s track drop recovers cleanly via upper-body stitch."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(911)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_parul = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 95, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
            {"id": 91, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        ]
    )
    b_parul_upper = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth_black = _unit(rng.standard_normal(BODY_REID_DIM))

    class _MockReIDStool:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            if bbox_norm[3] <= 0.46 and bbox_norm[1] < 0.35:
                return [b_parul_upper]
            return [b_meeth_black]

    class _NoDetStool2:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDStool()
    matcher._detector = _NoDetStool2()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    matcher._track_states[4] = _TrackIdentityState(
        locked_emp_id=91, locked_name="Meethanshu", locked_role="employee", locked_conf=0.82,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    # Single biometric face hit (face_verify_hits=1) immediately learns upper-body OSNet vectors!
    matcher._track_states[8] = _TrackIdentityState(
        locked_emp_id=95, locked_name="Parul", locked_role="employee", locked_conf=0.44,
        strong_face_verified=False, face_verify_hits=1, last_verified_at=100.0, last_seen_at=100.0,
    )
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(4, (0.23, 0.39, 0.40, 0.69)), (8, (0.24, 0.25, 0.36, 0.48))],
        head_norms={4: (0.31, 0.45), 8: (0.29, 0.31)},
        now=100.0,
        enable_body_reid=True,
    )
    assert len(matcher._profiles[95].body_embeddings) >= 1

    # Parul rolls 0.14 right on her stool during a 12s occlusion gap and reappears as Track #19 overlapping Meethanshu!
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(4, (0.23, 0.39, 0.40, 0.69))],
        head_norms={4: (0.31, 0.45)},
        now=102.0,
        enable_body_reid=True,
    )
    out_roll, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(4, (0.23, 0.39, 0.40, 0.69)), (19, (0.34, 0.25, 0.46, 0.50))],
        head_norms={4: (0.31, 0.45), 19: (0.42, 0.32)},
        now=112.0,
        enable_body_reid=True,
    )
    assert out_roll.get(19, {}).get("name") == "Parul", f"Stool rolling Parul #19 failed to recover: {out_roll}"
    assert out_roll.get(4, {}).get("name") == "Meethanshu"


def test_inner_room_fast_backview_exit_locks_1hit_and_fires_main_door_departure(tmp_path):
    """Fast back-turned employee emerging from INNER DOOR -> MAIN DOOR (1.2s, OSNet=0.64) must 1-hit lock & fire Main Door exit."""
    import math
    from app.face_attendance import (
        BODY_REID_DIM,
        FaceAttendanceMatcher,
        _TrackIdentityState,
        _extract_bbox_clothing_sig,
    )

    rng = np.random.default_rng(701)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_anil = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [
            {"id": 81, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_anil.tolist()]},
            {"id": 82, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        ]
    )
    b_anil = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_anil, raw_o)) * b_anil)
    # Typical fast motion-blurred back-view OSNet score (~0.64, below global 0.69/0.76 threshold!)
    b_probe_blur = _unit(0.64 * b_anil + math.sqrt(1.0 - 0.64**2) * ortho)

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Paint consistent jacket color in inner-door & main-door corridor so HSV matches cleanly
    frame[:, :] = (40, 50, 140)
    tsig_anil = _extract_bbox_clothing_sig(frame, (0.06, 0.16, 0.18, 0.56), None)
    assert tsig_anil is not None

    matcher._face_verified_today.add(81)
    matcher._face_verified_today.add(82)
    matcher._profiles[81].body_embeddings = [b_anil]
    matcher._profiles[81].torso_signatures = [tsig_anil]
    matcher._profiles[82].body_embeddings = [b_meeth]
    matcher._inner_room_emps.add(81)

    # Meethanshu is seated at desk
    matcher._track_states[10] = _TrackIdentityState(
        locked_emp_id=82,
        locked_name="Meethanshu",
        locked_role="employee",
        locked_conf=0.84,
        strong_face_verified=True,
        last_verified_at=100.0,
        last_seen_at=100.0,
    )

    class _MockReIDFast:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_probe_blur]

    class _NoDetFast:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDFast()
    matcher._detector = _NoDetFast()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    door_zones = [
        {"zone_type": "inner_door", "points": [[0.02, 0.04], [0.20, 0.04], [0.20, 0.56], [0.02, 0.56]]},
        {"zone_type": "entry_exit", "points": [[0.44, 0.02], [0.66, 0.02], [0.66, 0.40], [0.44, 0.40]]},
    ]

    kp_back = np.zeros((17, 3), dtype=np.float32)
    kp_back[5:7] = [[0.10, 0.25, 0.92], [0.16, 0.25, 0.92]]
    kp_back[11:13] = [[0.10, 0.44, 0.88], [0.16, 0.44, 0.88]]

    # Frame 1 (t=100.0): Back-turned Anil emerges from INNER DOOR -> MUST 1-hit lock immediately!
    ids_1, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(10, (0.22, 0.50, 0.42, 0.92)), (33, (0.06, 0.16, 0.18, 0.56))],
        kps_norms={33: kp_back},
        now=100.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
        door_zones=door_zones,
    )
    assert ids_1.get(33, {}).get("name") == "Anil", f"Inner-room fast back-view failed 1-hit lock: {ids_1}"

    # Frame 2 (t=100.8): Moves fast to MAIN DOOR
    ids_2, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(10, (0.22, 0.50, 0.42, 0.92)), (33, (0.48, 0.08, 0.62, 0.38))],
        kps_norms={33: kp_back},
        now=100.8,
        enable_body_reid=True,
        body_reid_threshold=0.68,
        door_zones=door_zones,
    )
    assert ids_2.get(33, {}).get("name") == "Anil"

    # Frame 3 (t=101.2): Track #33 vanishes out MAIN DOOR -> MUST immediately register Main Door departure!
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(10, (0.22, 0.50, 0.42, 0.92))],
        kps_norms={},
        now=101.2,
        enable_body_reid=True,
        body_reid_threshold=0.68,
        door_zones=door_zones,
    )
    gate_cfg, departed_main, inner_emps = matcher.get_departure_summary()
    assert gate_cfg is True
    assert 81 in departed_main, f"Anil Main Door exit was NOT triggered! departed={departed_main}, inner={inner_emps}"
    assert 81 not in inner_emps


def test_unregistered_stranger_exiting_inner_door_never_hijacks_inner_room_employee(tmp_path):
    """A stranger with unrelated body embedding emerging from INNER DOOR must NOT hijack an inner-room employee."""
    import math
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher

    rng = np.random.default_rng(702)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_anil = _unit(rng.standard_normal(512))
    matcher.reload_employees(
        [{"id": 81, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_anil.tolist()]}]
    )
    b_anil = _unit(rng.standard_normal(BODY_REID_DIM))
    raw_o = rng.standard_normal(BODY_REID_DIM)
    ortho = _unit(raw_o - float(np.dot(b_anil, raw_o)) * b_anil)
    b_stranger = _unit(0.42 * b_anil + math.sqrt(1.0 - 0.42**2) * ortho)

    matcher._face_verified_today.add(81)
    matcher._profiles[81].body_embeddings = [b_anil]
    matcher._inner_room_emps.add(81)

    class _MockReIDStranger:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_stranger]

    class _NoDetStranger:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDStranger()
    matcher._detector = _NoDetStranger()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    door_zones = [
        {"zone_type": "inner_door", "points": [[0.02, 0.04], [0.20, 0.04], [0.20, 0.56], [0.02, 0.56]]},
        {"zone_type": "entry_exit", "points": [[0.44, 0.02], [0.66, 0.02], [0.66, 0.40], [0.44, 0.40]]},
    ]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids_out, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(44, (0.06, 0.16, 0.18, 0.56))],
        now=100.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
        door_zones=door_zones,
    )
    assert 44 not in ids_out, f"Stranger hijacked inner-room employee: {ids_out}"


def test_instant_visitor_label_on_hit1_clear_stranger_face_no_verifying_hang(tmp_path):
    """Clear non-matching visitor face must immediately get unknown_cluster_id and render 'Visitor 1' on Hit 1 (no 2.2s Verifying... hang)."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher
    from app.tracker_logic import CameraZoneAnalyzer

    rng = np.random.default_rng(703)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    v_emp = _unit(rng.standard_normal(512))
    raw_o = rng.standard_normal(512)
    v_stranger = _unit(raw_o - float(np.dot(v_emp, raw_o)) * v_emp)
    matcher.reload_employees(
        [{"id": 91, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_emp.tolist()]}]
    )
    b_stranger = _unit(rng.standard_normal(BODY_REID_DIM))

    class _MockDetOneFace:
        def detect(self, img, *args, **kwargs):
            h, w = img.shape[:2]
            fx, fy, fw, fh = w * 0.42, h * 0.14, 48.0, 48.0
            return np.array(
                [[
                    fx, fy, fw, fh,
                    fx + fw * 0.30, fy + fh * 0.36,
                    fx + fw * 0.70, fy + fh * 0.36,
                    fx + fw * 0.50, fy + fh * 0.55,
                    fx + fw * 0.34, fy + fh * 0.76,
                    fx + fw * 0.66, fy + fh * 0.76,
                    0.92,
                ]],
                dtype=np.float32,
            )

    class _MockRecStranger:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_stranger

        def feature_tta(self, aligned):
            return v_stranger

    class _MockReIDVis:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_stranger]

    matcher._detector = _MockDetOneFace()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRecStranger()
    matcher._body_reid = _MockReIDVis()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids_out, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(77, (0.35, 0.10, 0.58, 0.85))],
        head_norms={77: (0.46, 0.20)},
        now=50.0,
        enable_body_reid=True,
    )
    assert 77 not in ids_out
    clusters = matcher.get_track_unknown_clusters()
    reasons = matcher.get_track_id_reasons()
    assert clusters.get(77), f"Visitor did not get instant unknown_cluster_id on Hit 1: {clusters}"
    assert reasons.get(77) == "face did not match"

    # Verify _resolve_client_person_label immediately displays 'Visitor 1' even at dwell_seconds=0.2s!
    analyzer = CameraZoneAnalyzer(camera_id=1)
    label = analyzer._resolve_client_person_label(
        77,
        {
            "employee_name": None,
            "unknown_cluster_id": clusters[77],
            "dwell_seconds": 0.2,
            "id_reason": reasons[77],
        },
    )
    assert label == "Visitor 1", f"Expected instant 'Visitor 1', got '{label}'"


def test_wall_mounted_main_door_exit_triggers_via_torso_overlap_even_when_feet_below_door(tmp_path):
    """Tall walker exiting wall-mounted M·MAIN DOOR (y=0.02..0.38) with feet at y=0.58 MUST fire MAIN_EXIT, while stationary person does NOT."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(801)
    v1 = rng.standard_normal(512).astype(np.float32)
    v1 /= np.linalg.norm(v1)
    v2 = rng.standard_normal(512).astype(np.float32)
    v2 /= np.linalg.norm(v2)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 101, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v1.tolist()]},
            {"id": 102, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [v2.tolist()]},
        ]
    )

    class _NoDetDoor:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._detector = _NoDetDoor()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    # Wall-mounted M·MAIN DOOR polygon matching real office camera geometry (y=0.02..0.38)
    door_zones = [
        {"zone_type": "entry_exit", "points": [[0.44, 0.02], [0.66, 0.02], [0.66, 0.38], [0.44, 0.38]]},
    ]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=101, locked_name="Anil", locked_role="employee", locked_conf=0.82,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=102, locked_name="Deepak", locked_role="employee", locked_conf=0.82,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )

    # Frame 1: Anil at desk, Deepak sitting stationary directly below/in front of Main Door
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(1, (0.26, 0.42, 0.42, 0.85)), (2, (0.46, 0.28, 0.58, 0.55))],
        now=10.0,
        door_zones=door_zones,
    )
    # Frame 2: Anil walks into wall-mounted MAIN DOOR (torso y=0.24 inside door, feet y=0.58 are 0.20 BELOW door!)
    # Deepak stays stationary (disp=0.004)
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(1, (0.48, 0.08, 0.62, 0.58)), (2, (0.462, 0.281, 0.582, 0.552))],
        now=11.0,
        door_zones=door_zones,
    )
    # Frame 3: Both disappear (Anil walked out; Deepak momentarily occluded while stationary)
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[],
        now=11.6,
        door_zones=door_zones,
    )
    matcher.update_departures_when_empty(now=11.6, door_zones=door_zones)
    gate_cfg, departed_main, _ = matcher.get_departure_summary()
    assert gate_cfg is True
    assert 101 in departed_main, f"Tall walker exiting wall-mounted MAIN DOOR missed! departed={departed_main}"
    assert 102 not in departed_main, f"Stationary seated Deepak false-exited! departed={departed_main}"


def test_best_shot_synced_head_crop_locks_fast_walker_after_turning_away(tmp_path):
    """Per-track synchronized best_head_crops locks a fast walker even when their current frame is turned away."""
    from app.face_attendance import FaceAttendanceMatcher

    rng = np.random.default_rng(802)
    v_anil = rng.standard_normal(512).astype(np.float32)
    v_anil /= np.linalg.norm(v_anil)
    v_other = rng.standard_normal(512).astype(np.float32)
    v_other /= np.linalg.norm(v_other)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 111, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_anil.tolist()]},
            {"id": 112, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [v_other.tolist()]},
        ]
    )

    class _MockDetBestShot:
        def detect(self, img, *args, **kwargs):
            # Only return a clear face when given the distinct best-shot crop (marked with pixel value 200)
            if int(img[0, 0, 0]) < 150:
                return np.empty((0, 15), dtype=np.float32)
            h, w = img.shape[:2]
            fw, fh = w * 0.45, h * 0.45
            fx, fy = w * 0.27, h * 0.20
            return np.array(
                [[
                    fx, fy, fw, fh,
                    fx + fw * 0.30, fy + fh * 0.35,
                    fx + fw * 0.70, fy + fh * 0.35,
                    fx + fw * 0.50, fy + fh * 0.55,
                    fx + fw * 0.34, fy + fh * 0.76,
                    fx + fw * 0.66, fy + fh * 0.76,
                    0.91,
                ]],
                dtype=np.float32,
            )

    class _MockRecAnil:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return v_anil

        def feature_tta(self, aligned):
            return v_anil

    matcher._detector = _MockDetBestShot()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRecAnil()
    matcher._reid_init_attempted = True

    cur_frame = np.full((360, 640, 3), 80, dtype=np.uint8)  # blurred / turned away -> no face
    best_crop = np.full((96, 96, 3), 210, dtype=np.uint8)   # earlier synced frontal doorway glimpse!
    ids_out, _ = matcher.identify_tracks(
        raw_frame_bgr=cur_frame,
        tracked_norms=[(55, (0.40, 0.15, 0.56, 0.65))],
        now=20.0,
        best_head_crops={55: best_crop},
    )
    assert ids_out.get(55, {}).get("name") == "Anil", f"Best-shot head crop failed to lock fast walker: {ids_out}"


def test_seated_live_track_turning_right_never_killed_by_contradicted_guard():
    """Turning right/back on a chair shifts OSNet+HSV >= 0.50; _is_contradicted MUST NOT delete active tracked_stracks."""
    import supervision as sv
    from types import SimpleNamespace
    from app.tracker_logic import _ByteTrackWrapper

    wrapper = _ByteTrackWrapper(frame_rate=4, model_cache_dir=None)
    if wrapper.tracker_backend != "botsort_reid":
        return

    front_feat = np.zeros(304, dtype=np.float32)
    front_feat[0] = 1.0
    # Realistic seated right/back turn: cosine sim = 0.35 -> cdist = 0.65 (previously killed at 0.49!)
    back_feat = np.zeros(304, dtype=np.float32)
    back_feat[0] = 0.35
    back_feat[1] = float(np.sqrt(1.0 - 0.35**2))

    live_track = SimpleNamespace(
        curr_feat=front_feat,
        xyxy=np.array([100.0, 100.0, 220.0, 320.0], dtype=np.float32),
    )
    lost_ghost = SimpleNamespace(
        curr_feat=front_feat,
        xyxy=np.array([100.0, 100.0, 220.0, 320.0], dtype=np.float32),
    )
    wrapper._ul_tracker.tracked_stracks = [live_track]
    wrapper._ul_tracker.lost_stracks = [lost_ghost]
    wrapper._encoder = lambda img, xywh: [back_feat for _ in range(len(xywh))]
    wrapper._ul_tracker.update = lambda adapter, img=None: np.empty((0, 7), dtype=np.float32)

    dets = sv.Detections(
        xyxy=np.array([[102.0, 101.0, 219.0, 319.0]], dtype=np.float32),
        confidence=np.array([0.92], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    wrapper.update_with_detections(dets, frame_bgr=frame)

    assert len(wrapper._ul_tracker.tracked_stracks) == 1, "Active live seated track was killed when turning right/back!"
    assert len(wrapper._ul_tracker.lost_stracks) == 0, "Contradicted LOST ghost track should still be retired!"


def test_chair_standup_and_shoes_crouch_at_main_door_trigger_exit(tmp_path):
    """Deepak standing up from chair next to Main Door (top_y lift) & bending down for shoes at Main Door MUST fire MAIN_EXIT."""
    from app.face_attendance import FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(812)
    v1 = rng.standard_normal(512).astype(np.float32); v1 /= np.linalg.norm(v1)
    v2 = rng.standard_normal(512).astype(np.float32); v2 /= np.linalg.norm(v2)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 201, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [v1.tolist()]},
        {"id": 202, "name": "Dev", "role": "employee", "active": True, "face_embeddings": [v2.tolist()]},
    ])

    class _NoDet812:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._detector = _NoDet812()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    door_zones = [{"zone_type": "entry_exit", "points": [[0.44, 0.02], [0.66, 0.02], [0.66, 0.38], [0.44, 0.38]]}]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=201, locked_name="Deepak", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=202, locked_name="Dev", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )

    # Frame 1: Deepak seated right in front of Main Door (early_entry_d==0.0), Dev standing by shoes at Main Door
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(1, (0.46, 0.28, 0.58, 0.56)), (2, (0.50, 0.10, 0.62, 0.52))],
        now=10.0,
        door_zones=door_zones,
    )
    # Frame 2: Deepak stands up (top_y lifts 0.28->0.10, foot_y barely moves 0.56->0.55); Dev bends down for shoes (top_y 0.10->0.26)
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(1, (0.47, 0.10, 0.59, 0.55)), (2, (0.51, 0.26, 0.63, 0.53))],
        now=10.8,
        door_zones=door_zones,
    )
    # Frame 3: Both step out Main Door
    matcher.update_departures_when_empty(now=11.4, door_zones=door_zones)
    _, departed_main, _ = matcher.get_departure_summary()
    assert 201 in departed_main, f"Deepak standing up from chair at Main Door missed! departed={departed_main}"
    assert 202 in departed_main, f"Dev crouching for shoes at Main Door missed! departed={departed_main}"


def test_inner_door_1step_generous_capture_and_physical_main_door_correlator(tmp_path):
    """Part A: 1-step INNER_DOOR tags silent INNER_DOOR; unlocked back-turned MAIN_DOOR walker correlates to vanished employee; seated drop stays silent."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(901)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_dev = _unit(rng.standard_normal(512))
    v_sunil = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    b_sunil = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 301, "name": "Dev", "role": "employee", "active": True, "face_embeddings": [v_dev.tolist()]},
        {"id": 302, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]},
        {"id": 303, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
    ])
    matcher._face_verified_today.update({301, 302, 303})
    matcher._profiles[302].body_embeddings = [b_sunil]
    matcher._profiles[303].body_embeddings = [b_meeth]

    class _NoDet901:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID901:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_sunil]

    matcher._detector = _NoDet901()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID901()
    matcher._reid_init_attempted = True

    door_zones = [
        {"zone_type": "inner_door", "points": [[0.02, 0.04], [0.20, 0.04], [0.20, 0.56], [0.02, 0.56]]},
        {"zone_type": "entry_exit", "points": [[0.44, 0.02], [0.66, 0.02], [0.66, 0.38], [0.44, 0.38]]},
    ]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    # Seed Dev right next to INNER DOOR, Sunil at desk, Meethanshu at desk
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=301, locked_name="Dev", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=302, locked_name="Sunil", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )
    matcher._track_states[3] = _TrackIdentityState(
        locked_emp_id=303, locked_name="Meethanshu", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )

    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (1, (0.05, 0.18, 0.19, 0.56)),  # Dev standing right next to INNER DOOR
            (2, (0.28, 0.45, 0.42, 0.85)),  # Sunil at desk
            (3, (0.68, 0.48, 0.84, 0.88)),  # Meethanshu at desk
        ],
        now=10.0,
        enable_body_reid=False,
        door_zones=door_zones,
    )
    # Dev takes 1 tiny step inside INNER DOOR (disp ~ 0.02); Sunil & Meethanshu still visible
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[
            (1, (0.04, 0.18, 0.18, 0.55)),
            (2, (0.28, 0.45, 0.42, 0.85)),
            (3, (0.68, 0.48, 0.84, 0.88)),
        ],
        now=10.6,
        enable_body_reid=False,
        door_zones=door_zones,
    )
    # Dev disappears into Inner Room; Sunil briefly disappears from desk (occluded while standing up)
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(3, (0.68, 0.48, 0.84, 0.88))],
        now=11.4,
        enable_body_reid=False,
        door_zones=door_zones,
    )
    _, departed_1, inner_1 = matcher.get_departure_summary()
    assert 301 in inner_1 and 301 not in departed_1, f"1-step INNER_DOOR missed for Dev! inner={inner_1}, main={departed_1}"
    assert 302 not in departed_1, "Sunil should NOT be marked MAIN_EXIT before anyone crosses Main Door"

    # 3s later: an UNLOCKED back-turned track #99 physically walks from floor into M·MAIN DOOR and disappears!
    matcher._track_states[99] = _TrackIdentityState(first_seen_at=13.0, last_seen_at=13.0, last_body_vecs=[b_sunil])
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(3, (0.68, 0.48, 0.84, 0.88)), (99, (0.32, 0.36, 0.46, 0.72))],
        now=13.0,
        enable_body_reid=False,
        door_zones=door_zones,
    )
    matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(3, (0.68, 0.48, 0.84, 0.88)), (99, (0.48, 0.08, 0.62, 0.48))],
        now=13.8,
        enable_body_reid=False,
        door_zones=door_zones,
    )
    # Track #99 exits Main Door; Meethanshu (#3) also drops at desk (NO door crossing!)
    matcher.update_departures_when_empty(now=14.6, door_zones=door_zones)
    _, departed_2, inner_2 = matcher.get_departure_summary()
    assert 302 in departed_2, f"Physical Main-Door Crossing Correlator failed to attribute exit to Sunil! departed={departed_2}"
    assert 303 not in departed_2, f"Seated Meethanshu falsely got MAIN_EXIT! departed={departed_2}"
    assert 301 in inner_2 and 301 not in departed_2, f"Dev in INNER_DOOR falsely exited! inner={inner_2}, departed={departed_2}"


def test_high_margin_instant_1hit_lock_blocks_low_margin_lookalike_swaps(tmp_path):
    """Part B: Overhead 0.39 face with >=0.14 margin locks INSTANTLY on Hit #1; lookalike 0.39 with 0.05 margin stays blocked."""
    import math
    from app.face_attendance import FaceAttendanceMatcher

    rng = np.random.default_rng(902)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_anil = _unit(rng.standard_normal(512))
    raw_o = rng.standard_normal(512)
    v_deepak = _unit(raw_o - float(np.dot(v_anil, raw_o)) * v_anil)
    raw_n = rng.standard_normal(512)
    v_noise = _unit(raw_n - float(np.dot(v_anil, raw_n)) * v_anil - float(np.dot(v_deepak, raw_n)) * v_deepak)

    # Clear high-margin Anil overhead face: sim(Anil)=0.39, sim(Deepak)=0.00 -> margin=0.39 (>=0.14)!
    emb_anil_overhead = _unit(0.39 * v_anil + math.sqrt(1.0 - 0.39**2) * v_noise)
    # Ambiguous lookalike: sim(Anil)=0.39, sim(Deepak)=0.34 -> margin=0.05 (<0.10)!
    emb_ambiguous = _unit(0.39 * v_anil + 0.34 * v_deepak + math.sqrt(1.0 - 0.39**2 - 0.34**2) * v_noise)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 401, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_anil.tolist()]},
        {"id": 402, "name": "Deepak", "role": "employee", "active": True, "face_embeddings": [v_deepak.tolist()]},
    ])

    class _MockDet1Hit:
        def detect(self, img, *args, **kwargs):
            h, w = img.shape[:2]
            fx, fy, fw, fh = w * 0.42, h * 0.14, 40.0, 40.0
            return np.array(
                [[
                    fx, fy, fw, fh,
                    fx + fw * 0.30, fy + fh * 0.35,
                    fx + fw * 0.70, fy + fh * 0.35,
                    fx + fw * 0.50, fy + fh * 0.55,
                    fx + fw * 0.34, fy + fh * 0.76,
                    fx + fw * 0.66, fy + fh * 0.76,
                    0.85,
                ]],
                dtype=np.float32,
            )

    current_emb = {"v": emb_anil_overhead}

    class _MockRec1Hit:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return current_emb["v"]

        def feature_tta(self, aligned):
            return current_emb["v"]

    matcher._detector = _MockDet1Hit()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRec1Hit()
    matcher._reid_init_attempted = True

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    # Tier 1 Absent Protection: 0.39 single frame MUST NOT mint first arrival for an absent employee!
    ids_absent, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(9, (0.35, 0.10, 0.58, 0.85))],
        head_norms={9: (0.46, 0.20)},
        now=98.0,
        match_threshold=0.37,
        face_match_margin=0.10,
        enable_body_reid=False,
    )
    assert 9 not in ids_absent, f"Tier 1 absent protection failed: 0.39 single hit falsely marked absent Anil present: {ids_absent}"

    # Tier 2 Same-Day Re-Lock: once Anil is already verified today, high-margin 0.39 locks instantly on Hit #1!
    matcher._face_verified_today.add(401)
    ids_1, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(10, (0.35, 0.10, 0.58, 0.85))],
        head_norms={10: (0.46, 0.20)},
        now=100.0,
        match_threshold=0.37,
        face_match_margin=0.10,
        enable_body_reid=False,
    )
    assert ids_1.get(10, {}).get("name") == "Anil", f"High-margin 0.39 overhead face failed same-day 1-hit re-lock: {ids_1}"
    assert matcher._track_states[10].strong_face_verified is True

    # Now test ambiguous lookalike (0.39 vs 0.34, margin=0.05): MUST NOT lock!
    current_emb["v"] = emb_ambiguous
    ids_2, _ = matcher.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(11, (0.35, 0.10, 0.58, 0.85))],
        head_norms={11: (0.46, 0.20)},
        now=105.0,
        match_threshold=0.37,
        face_match_margin=0.10,
        enable_body_reid=False,
    )
    assert 11 not in ids_2, f"Low-margin lookalike falsely locked on Hit #1: {ids_2}"


def test_cross_modal_face_hit1_plus_body_agreement_and_pass2b_steep_side_rescue(tmp_path):
    """Part B: Borderline Face Hit #1 + same-day OSNet body agreement locks on Frame 1; Pass 2B Best-Shot rescues weak steep-side live face."""
    import math
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher

    rng = np.random.default_rng(903)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_parul = _unit(rng.standard_normal(512))
    raw_o = rng.standard_normal(512)
    v_mitali = _unit(raw_o - float(np.dot(v_parul, raw_o)) * v_parul)
    raw_n = rng.standard_normal(512)
    v_noise = _unit(raw_n - float(np.dot(v_parul, raw_n)) * v_parul - float(np.dot(v_mitali, raw_n)) * v_mitali)

    # Borderline Hit #1: sim(Parul)=0.375, sim(Mitali)=0.26 -> margin=0.115 (< 0.14 high-margin, < 0.42 standard 1-hit!)
    emb_parul_borderline = _unit(0.375 * v_parul + 0.26 * v_mitali + math.sqrt(1.0 - 0.375**2 - 0.26**2) * v_noise)
    b_parul = _unit(rng.standard_normal(BODY_REID_DIM))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 501, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
        {"id": 502, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
    ])
    matcher._face_verified_today.update({501, 502})
    matcher._profiles[501].body_embeddings = [b_parul]
    matcher._profiles[502].body_embeddings = [b_mitali]

    class _MockDetCM:
        def detect(self, img, *args, **kwargs):
            h, w = img.shape[:2]
            fw, fh = w * 0.35, h * 0.35
            fx, fy = w * 0.32, h * 0.14
            # Steep-side weak face on dark live frame (pixel<100), crisp frontal face on bright best-shot crop (pixel>=180)
            if int(img[0, 0, 0]) < 100:
                # Steep side (yaw > 1.2, det = 0.46)
                return np.array(
                    [[
                        fx, fy, fw, fh,
                        fx + fw * 0.46, fy + fh * 0.35,
                        fx + fw * 0.54, fy + fh * 0.35,
                        fx + fw * 0.72, fy + fh * 0.55,
                        fx + fw * 0.45, fy + fh * 0.76,
                        fx + fw * 0.55, fy + fh * 0.76,
                        0.46,
                    ]],
                    dtype=np.float32,
                )
            return np.array(
                [[
                    fx, fy, fw, fh,
                    fx + fw * 0.30, fy + fh * 0.35,
                    fx + fw * 0.70, fy + fh * 0.35,
                    fx + fw * 0.50, fy + fh * 0.55,
                    fx + fw * 0.34, fy + fh * 0.76,
                    fx + fw * 0.66, fy + fh * 0.76,
                    0.88,
                ]],
                dtype=np.float32,
            )

    class _MockRecCM:
        def align_crop(self, img, face):
            tag = int(img[0, 0, 0])
            return np.full((112, 112, 3), tag, dtype=np.uint8)

        def feature(self, aligned):
            tag = int(aligned[0, 0, 0])
            if tag < 100:
                return v_noise  # steep-side live face fails to match
            if tag >= 180:
                return v_mitali  # bright best-shot frontal crop matches Mitali cleanly!
            return emb_parul_borderline

        def feature_tta(self, aligned):
            return self.feature(aligned)

    class _MockReIDCM:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_parul]

    matcher._detector = _MockDetCM()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRecCM()
    matcher._body_reid = _MockReIDCM()
    matcher._reid_init_attempted = True

    # 1. Cross-Modal Face Hit #1 (0.375) + Today's Body Re-ID agreement -> INSTANT LOCK on Frame 1!
    mid_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids_cm, _ = matcher.identify_tracks(
        raw_frame_bgr=mid_frame,
        tracked_norms=[(21, (0.35, 0.10, 0.58, 0.85))],
        head_norms={21: (0.46, 0.20)},
        now=200.0,
        match_threshold=0.37,
        face_match_margin=0.10,
        enable_body_reid=True,
    )
    assert ids_cm.get(21, {}).get("name") == "Parul", f"Cross-Modal Face+Body Hit #1 failed to lock instantly: {ids_cm}"

    # 2. Live frame has steep-side face that fails to match; Pass 2B Best-Shot crisp frontal crop locks Mitali in SAME cycle!
    dark_frame = np.full((360, 640, 3), 60, dtype=np.uint8)
    bright_best_crop = np.full((96, 96, 3), 210, dtype=np.uint8)
    ids_bs, _ = matcher.identify_tracks(
        raw_frame_bgr=dark_frame,
        tracked_norms=[(22, (0.35, 0.10, 0.58, 0.85))],
        head_norms={22: (0.46, 0.20)},
        now=205.0,
        match_threshold=0.37,
        face_match_margin=0.10,
        enable_body_reid=False,
        best_head_crops={22: bright_best_crop},
    )
    assert ids_bs.get(22, {}).get("name") == "Mitali", f"Pass 2B Best-Shot failed to rescue steep-side live face: {ids_bs}"


def test_cross_room_seat_relocation_side_profile_keeps_identity_and_blocks_wrong_clothes_stranger(tmp_path):
    """Mitali moving across the room from Adya's desk to sit sideways behind Meethanshu keeps 'Mitali' (no Visitor 20!), while stranger with mismatched clothes is still blocked."""
    import math
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState, _extract_bbox_clothing_sig

    rng = np.random.default_rng(915)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_mitali = _unit(rng.standard_normal(512))
    v_adya = _unit(rng.standard_normal(512))
    b_mitali = _unit(rng.standard_normal(BODY_REID_DIM))
    raw_o = rng.standard_normal(BODY_REID_DIM)
    b_adya = _unit(raw_o - float(np.dot(b_mitali, raw_o)) * b_mitali)
    raw_n = rng.standard_normal(BODY_REID_DIM)
    b_noise = _unit(raw_n - float(np.dot(b_mitali, raw_n)) * b_mitali - float(np.dot(b_adya, raw_n)) * b_adya)

    # Cross-room chair-occluded side profile OSNet = 0.60 (well below old 0.76!) with huge margin vs Adya
    b_mitali_across_room = _unit(0.60 * b_mitali + math.sqrt(1.0 - 0.60**2) * b_noise)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 601, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
        {"id": 602, "name": "Adya", "role": "employee", "active": True, "face_embeddings": [v_adya.tolist()]},
    ])
    matcher._face_verified_today.update({601, 602})
    matcher._profiles[601].body_embeddings = [b_mitali]
    matcher._profiles[602].body_embeddings = [b_adya]

    # Distinct clothing colors: Mitali wears cream/white cardigan (BGR ~ 230,235,240), Adya wears pink (BGR ~ 180,150,235)
    frame_cream = np.full((360, 640, 3), (225, 232, 238), dtype=np.uint8)
    frame_pink = np.full((360, 640, 3), (180, 145, 235), dtype=np.uint8)
    frame_dark = np.full((360, 640, 3), (25, 25, 30), dtype=np.uint8)
    matcher._profiles[601].torso_signatures = [_extract_bbox_clothing_sig(frame_cream, (0.60, 0.25, 0.78, 0.75))]
    matcher._profiles[602].torso_signatures = [_extract_bbox_clothing_sig(frame_pink, (0.60, 0.25, 0.78, 0.75))]

    class _NoDet915:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    current_bvec = {"v": b_mitali}

    class _MockReID915:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            # Adya sits at x1=0.52; Mitali sits at x1=0.62 (initial) or x1=0.22 (relocated)
            if abs(bbox_norm[0] - 0.52) < 0.03:
                return [b_adya]
            return [current_bvec["v"]]

    matcher._detector = _NoDet915()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID915()
    matcher._reid_init_attempted = True

    # Seed Mitali (tid=1) on right desk & Adya (tid=2) on right desk at t=100s
    matcher._track_states[1] = _TrackIdentityState(
        locked_emp_id=601, locked_name="Mitali", locked_role="employee", locked_conf=0.86,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0, last_body_vecs=[b_mitali],
    )
    matcher._track_states[2] = _TrackIdentityState(
        locked_emp_id=602, locked_name="Adya", locked_role="employee", locked_conf=0.86,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0, last_body_vecs=[b_adya],
    )
    matcher.identify_tracks(
        raw_frame_bgr=frame_cream,
        tracked_norms=[(1, (0.62, 0.28, 0.78, 0.75)), (2, (0.52, 0.28, 0.66, 0.72))],
        now=100.0,
        enable_body_reid=False,
        body_reid_threshold=0.68,
    )
    # Restore Adya's pink clothing signature (since single-color test frame was cream)
    matcher._profiles[602].torso_signatures = [_extract_bbox_clothing_sig(frame_pink, (0.52, 0.28, 0.66, 0.72))]

    # Mitali walks across the room (track #1 lost into _lost_verified_tracks), then sits on left chair at x=0.22..0.36
    # in pure 90° side profile (one ear visible, nose hidden) at t=115s -> MUST lock as Mitali!
    current_bvec["v"] = b_mitali_across_room
    side_kps = np.zeros((17, 3), dtype=np.float32)
    side_kps[3] = [0.28, 0.45, 0.72]  # single ear visible -> sharp 90° side profile
    side_kps[5] = [0.27, 0.52, 0.85]
    side_kps[6] = [0.31, 0.52, 0.85]
    ids_reloc, _ = matcher.identify_tracks(
        raw_frame_bgr=frame_cream,
        tracked_norms=[(2, (0.52, 0.28, 0.66, 0.72)), (20, (0.22, 0.40, 0.36, 0.85))],
        kps_norms={20: side_kps},
        now=115.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
    )
    assert ids_reloc.get(20, {}).get("name") == "Mitali", f"Cross-room side-profile Mitali fell back to Visitor: {ids_reloc}"

    # Verify anti-hijack: stranger in DARK shirt with same borderline 0.60 OSNet MUST NOT hijack Mitali!
    matcher._track_states.pop(20, None)
    matcher._lost_verified_tracks[1] = {
        "emp_id": 601, "name": "Mitali", "role": "employee", "conf": 0.86,
        "last_bbox": (0.62, 0.28, 0.78, 0.75), "last_head_xy": (0.70, 0.36),
        "body_vecs": [b_mitali], "upper_body_vecs": [b_mitali], "lost_at": 120.0,
    }
    ids_stranger, _ = matcher.identify_tracks(
        raw_frame_bgr=frame_dark,
        tracked_norms=[(2, (0.52, 0.28, 0.66, 0.72)), (25, (0.22, 0.40, 0.36, 0.85))],
        kps_norms={25: side_kps},
        now=125.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
    )
    assert 25 not in ids_stranger, f"Dark-shirt stranger hijacked Mitali via relocation prior: {ids_stranger}"


def test_fast_inner_door_to_main_door_instant_lock_and_unlocked_correlator(tmp_path):
    """Fast INNER_DOOR -> MAIN_DOOR walkers MUST lock instantly (even overlapping desk) & attribute MAIN_EXIT even after 90m."""
    from app.face_attendance import (
        BODY_REID_DIM,
        FaceAttendanceMatcher,
        _TrackIdentityState,
        _extract_bbox_clothing_sig,
    )

    rng = np.random.default_rng(920)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_anil = _unit(rng.standard_normal(512))
    v_meeth = _unit(rng.standard_normal(512))
    b_anil = _unit(rng.standard_normal(BODY_REID_DIM))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    # Back-turned fast walker from INNER_DOOR (~0.56 OSNet with Anil, well below generic 0.69 threshold!)
    b_anil_back = _unit(0.56 * b_anil + np.sqrt(1.0 - 0.56**2) * _unit(rng.standard_normal(BODY_REID_DIM)))

    frame_blue = np.full((360, 640, 3), (180, 90, 40), dtype=np.uint8)
    frame_dark = np.full((360, 640, 3), (35, 35, 35), dtype=np.uint8)

    door_zones = [
        {"zone_type": "inner_door", "points": [[0.06, 0.08], [0.22, 0.08], [0.22, 0.45], [0.06, 0.45]]},
        {"zone_type": "entry_exit", "points": [[0.42, 0.05], [0.60, 0.05], [0.60, 0.36], [0.42, 0.36]]},
    ]

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 701, "name": "Anil", "role": "employee", "active": True, "face_embeddings": [v_anil.tolist()]},
            {"id": 702, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        ]
    )
    matcher._face_verified_today.update({701, 702})
    matcher._profiles[701].body_embeddings = [b_anil]
    matcher._profiles[702].body_embeddings = [b_meeth]
    matcher._profiles[701].torso_signatures = [_extract_bbox_clothing_sig(frame_blue, (0.20, 0.15, 0.34, 0.60))]
    matcher._profiles[702].torso_signatures = [_extract_bbox_clothing_sig(frame_dark, (0.22, 0.38, 0.40, 0.72))]

    class _NoDet920:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID920:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            if bbox_norm[1] >= 0.35:
                return [b_meeth]
            return [b_anil_back]

    matcher._detector = _NoDet920()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID920()
    matcher._reid_init_attempted = True

    # Scenario A: Meethanshu (#4) is seated right beside INNER_DOOR; Anil (#701) is inside _inner_room_emps.
    # Anil emerges fast from INNER_DOOR (tid=30) overlapping Meethanshu (#4) in back-turned pose -> MUST instant-lock as Anil!
    matcher._inner_room_emps.add(701)
    matcher._track_states[4] = _TrackIdentityState(
        locked_emp_id=702, locked_name="Meethanshu", locked_role="employee", locked_conf=0.88,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0, last_body_vecs=[b_meeth],
    )
    back_kps = np.zeros((17, 3), dtype=np.float32)
    back_kps[5] = [0.22, 0.24, 0.85]
    back_kps[6] = [0.30, 0.24, 0.85]
    ids_a, _ = matcher.identify_tracks(
        raw_frame_bgr=frame_blue,
        tracked_norms=[
            (4, (0.20, 0.36, 0.38, 0.74)),
            (30, (0.14, 0.14, 0.30, 0.56)),  # spawned at pink INNER_DOOR overlapping Meethanshu!
        ],
        kps_norms={30: back_kps},
        door_zones=door_zones,
        now=100.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
    )
    assert ids_a.get(30, {}).get("name") == "Anil", f"Fast inner-room walker stuck on Verifying/Visitor: {ids_a}"

    # Anil walks fast into MAIN_DOOR and disappears -> MUST fire MAIN_EXIT!
    matcher.identify_tracks(
        raw_frame_bgr=frame_blue,
        tracked_norms=[(4, (0.20, 0.36, 0.38, 0.74)), (30, (0.45, 0.10, 0.58, 0.42))],
        kps_norms={30: back_kps},
        door_zones=door_zones,
        now=101.0,
        enable_body_reid=True,
    )
    matcher.identify_tracks(
        raw_frame_bgr=frame_blue,
        tracked_norms=[(4, (0.20, 0.36, 0.38, 0.74))],
        door_zones=door_zones,
        now=102.0,
        enable_body_reid=True,
    )
    _, main_exits_a, inner_a = matcher.get_departure_summary()
    assert 701 in main_exits_a and 701 not in inner_a, f"Anil fast Inner->Main exit missed: exits={main_exits_a} inner={inner_a}"

    # Scenario B: Anil worked in INNER_ROOM for 90 minutes (5400s >> 25s), then sprints out INNER_DOOR -> MAIN_DOOR
    # WITHOUT ever locking (unlocked track #55) -> Inner-Room->Main-Door Correlator MUST still attribute MAIN_EXIT!
    matcher._departed_main_door_emps.clear()
    matcher._inner_room_emps.clear()
    matcher._inner_room_emps.add(701)
    matcher._emp_trajectories[701] = [(0.14, 0.42, 100.0, 0.25, (0.08, 0.12, 0.20, 0.42))]
    # Track #55 unlocked: started at INNER_DOOR at t=5500.0, reached MAIN_DOOR at t=5501.2, then exited!
    ust = _TrackIdentityState(
        first_seen_at=5500.0,
        last_seen_at=5501.2,
        emerged_from_inner_door=True,
        last_body_vecs=[b_anil_back],
        last_torso_sig=_extract_bbox_clothing_sig(frame_blue, (0.20, 0.15, 0.34, 0.60)),
        foot_history=[
            (0.18, 0.42, 5500.0, 0.24, (0.12, 0.12, 0.24, 0.42)),
            (0.50, 0.34, 5501.2, 0.18, (0.44, 0.08, 0.56, 0.34)),
        ],
    )
    matcher._track_states[55] = ust
    matcher._classify_departures(
        now=5502.0,
        door_zones=door_zones,
        door_proximity_margin=0.08,
        present_emp_ids={702},
        active_tids={4},
    )
    _, main_exits_b, inner_b = matcher.get_departure_summary()
    assert 701 in main_exits_b and 701 not in inner_b, f"90-min Inner->Main unlocked correlator failed: exits={main_exits_b} inner={inner_b}"


def test_foreground_depth_unblock_and_restart_safe_seat_continuity(tmp_path):
    """Verify foreground seated employee stays unlocked-free when coworker stands behind, and seat+clothing survives restart."""
    import time as _t
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _extract_bbox_clothing_sig

    rng = np.random.default_rng(930)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_meeth = _unit(rng.standard_normal(512))
    v_deepak = _unit(rng.standard_normal(512))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    b_deepak = _unit(rng.standard_normal(BODY_REID_DIM))
    # Post-restart bent-down view of Deepak (~0.60 OSNet with today's gallery, below generic 0.72!)
    b_deepak_bent = _unit(0.60 * b_deepak + np.sqrt(1.0 - 0.60**2) * _unit(rng.standard_normal(BODY_REID_DIM)))
    b_meeth_fg = _unit(0.75 * b_meeth + np.sqrt(1.0 - 0.75**2) * _unit(rng.standard_normal(BODY_REID_DIM)))

    frame_white_vest = np.full((360, 640, 3), (225, 225, 225), dtype=np.uint8)
    frame_black = np.full((360, 640, 3), (30, 30, 30), dtype=np.uint8)

    # Simulate fresh FaceAttendanceMatcher after server restart with daily_reid_json + last_seat_bbox loaded!
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    now_wall = _t.time()
    deepak_seat = [0.34, 0.30, 0.50, 0.76]
    deepak_tsig = _extract_bbox_clothing_sig(frame_white_vest, tuple(deepak_seat))
    meeth_tsig = _extract_bbox_clothing_sig(frame_black, (0.16, 0.48, 0.36, 0.88))

    matcher.reload_employees(
        [
            {
                "id": 801, "name": "Meethanshu", "role": "employee", "active": True,
                "face_embeddings": [v_meeth.tolist()],
                "daily_body_embeddings": [b_meeth.tolist()],
                "daily_torso_signatures": [meeth_tsig.tolist()],
                "last_seat_bbox": [0.16, 0.48, 0.36, 0.88],
                "last_seat_ts": now_wall - 60.0,
            },
            {
                "id": 802, "name": "Deepak", "role": "employee", "active": True,
                "face_embeddings": [v_deepak.tolist()],
                "daily_body_embeddings": [b_deepak.tolist()],
                "daily_torso_signatures": [deepak_tsig.tolist()],
                "last_seat_bbox": deepak_seat,
                "last_seat_ts": now_wall - 45.0,
            },
        ]
    )

    class _NoDet930:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID930:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            if bbox_norm[0] < 0.25:
                return [b_meeth_fg]
            return [b_deepak_bent]

    matcher._detector = _NoDet930()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID930()
    matcher._reid_init_attempted = True

    # 1. Post-restart Deepak (#5) sits bent 90° down in his exact saved seat wearing matching white-sleeve vest -> MUST restore Deepak!
    ids_r, _ = matcher.identify_tracks(
        raw_frame_bgr=frame_white_vest,
        tracked_norms=[(5, tuple(deepak_seat))],
        now=100.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
    )
    assert ids_r.get(5, {}).get("name") == "Deepak", f"Post-restart Deepak bent in saved chair became Visitor: {ids_r}"

    # 2. Foreground Meethanshu (#159, y2=0.88) overlapped by a rear coworker (#170, y2=0.70, IoU~0.38!) -> Foreground MUST NOT be blocked!
    ids_fg, _ = matcher.identify_tracks(
        raw_frame_bgr=frame_black,
        tracked_norms=[
            (170, (0.14, 0.40, 0.28, 0.70)),  # rear coworker
            (159, (0.16, 0.48, 0.36, 0.88)),  # foreground Meethanshu (y2=0.88 >> 0.70, y1=0.48 > 0.40!)
        ],
        now=102.0,
        enable_body_reid=True,
        body_reid_threshold=0.68,
    )
    assert ids_fg.get(159, {}).get("name") == "Meethanshu", f"Foreground Meethanshu blocked by rear overlap: {ids_fg}"


def test_parul_seated_under_main_door_walking_left_to_inner_door_never_fires_main_exit(tmp_path):
    """Parul seated overlapping green MAIN DOOR walking LEFT to pink INNER DOOR (mid-walk occlusion, unlocked fragment, or chair reset) MUST NEVER fire MAIN_EXIT, while real Main-Door exit still works."""
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState

    rng = np.random.default_rng(940)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_parul = _unit(rng.standard_normal(512))
    v_sunil = _unit(rng.standard_normal(512))
    b_parul = _unit(rng.standard_normal(BODY_REID_DIM))
    b_sunil = _unit(rng.standard_normal(BODY_REID_DIM))

    # Real office polygon geometry from live CP Plus screenshot:
    # pink INNER DOOR on left (0.04..0.16, 0.03..0.60), green MAIN DOOR top-center (0.39..0.53, 0.03..0.36)
    door_zones = [
        {"zone_type": "inner_door", "points": [[0.04, 0.03], [0.16, 0.03], [0.16, 0.60], [0.04, 0.60]]},
        {"zone_type": "entry_exit", "points": [[0.39, 0.03], [0.53, 0.03], [0.53, 0.36], [0.39, 0.36]]},
    ]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    class _NoDet940:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    def _make_matcher():
        m = FaceAttendanceMatcher(model_cache_dir=tmp_path)
        m.reload_employees(
            [
                {"id": 901, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
                {"id": 902, "name": "Sunil", "role": "employee", "active": True, "face_embeddings": [v_sunil.tolist()]},
            ]
        )
        m._face_verified_today.update({901, 902})
        m._profiles[901].body_embeddings = [b_parul]
        m._profiles[902].body_embeddings = [b_sunil]
        m._detector = _NoDet940()
        m._roi_detector = m._detector
        m._recognizer = object()
        m._reid_init_attempted = True
        return m

    # Scenario A: Parul sits under green MAIN DOOR (0.37..0.48, 0.28..0.52), stands up, walks LEFT toward pink INNER DOOR,
    # and drops behind Sunil while still within 0.08 of MAIN DOOR's left edge -> MUST be INNER_DOOR, NEVER MAIN_EXIT!
    m_a = _make_matcher()
    m_a._track_states[1] = _TrackIdentityState(
        locked_emp_id=901, locked_name="Parul", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0,
    )
    m_a.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.37, 0.28, 0.48, 0.52))], now=10.0, enable_body_reid=False, door_zones=door_zones)
    m_a.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.30, 0.22, 0.40, 0.50))], now=10.6, enable_body_reid=False, door_zones=door_zones)
    m_a.update_departures_when_empty(now=11.4, door_zones=door_zones)
    _, dep_a, inner_a = m_a.get_departure_summary()
    assert 901 in inner_a and 901 not in dep_a, f"Scenario A: Parul walking left toward INNER DOOR falsely fired MAIN_EXIT! inner={inner_a}, dep={dep_a}"

    # Scenario B: Parul drops near her desk (even if momentarily put in MAIN_EXIT), then unlocked fragment #77 walks into pink INNER DOOR
    # -> Physical INNER_DOOR Crossing Correlator MUST move Parul to INNER_DOOR and clear MAIN_EXIT permanently across next frames!
    m_b = _make_matcher()
    m_b._track_states[1] = _TrackIdentityState(
        locked_emp_id=901, locked_name="Parul", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=20.0, last_seen_at=20.0,
    )
    m_b.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.39, 0.28, 0.50, 0.52))], now=20.0, enable_body_reid=False, door_zones=door_zones)
    m_b.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.39, 0.20, 0.50, 0.50))], now=20.5, enable_body_reid=False, door_zones=door_zones)
    # Unlocked fragment #77 walks into pink INNER DOOR (0.04..0.16)
    m_b._track_states[77] = _TrackIdentityState(first_seen_at=21.0, last_seen_at=21.0, last_body_vecs=[b_parul])
    m_b.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(77, (0.20, 0.20, 0.30, 0.52))], now=21.0, enable_body_reid=False, door_zones=door_zones)
    m_b.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(77, (0.06, 0.16, 0.16, 0.52))], now=21.6, enable_body_reid=False, door_zones=door_zones)
    m_b.update_departures_when_empty(now=22.4, door_zones=door_zones)
    # Run another empty tick to verify stale trajectory NEVER flips Parul back to MAIN_EXIT!
    m_b.update_departures_when_empty(now=23.2, door_zones=door_zones)
    _, dep_b, inner_b = m_b.get_departure_summary()
    assert 901 in inner_b and 901 not in dep_b, f"Scenario B: Unlocked INNER_DOOR fragment failed to override MAIN_EXIT! inner={inner_b}, dep={dep_b}"

    # Scenario C: Parul shifts in chair under MAIN DOOR and track resets to unlocked Visitor #88 in EXACT same chair -> NO MAIN_EXIT!
    m_c = _make_matcher()
    m_c._track_states[1] = _TrackIdentityState(
        locked_emp_id=901, locked_name="Parul", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=30.0, last_seen_at=30.0,
    )
    m_c.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.38, 0.29, 0.49, 0.52))], now=30.0, enable_body_reid=False, door_zones=door_zones)
    m_c.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.38, 0.23, 0.49, 0.52))], now=30.5, enable_body_reid=False, door_zones=door_zones)
    # Parul track #1 resets to unlocked #88 still seated in the exact same chair!
    m_c.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(88, (0.38, 0.25, 0.49, 0.52))], now=31.2, enable_body_reid=False, door_zones=door_zones)
    _, dep_c, _ = m_c.get_departure_summary()
    assert 901 not in dep_c, f"Scenario C: Same-chair unlocked reset under MAIN DOOR falsely fired MAIN_EXIT! dep={dep_c}"

    # Scenario D: Parul ACTUALLY stands up and steps UP/BACK out green MAIN DOOR -> MUST still fire MAIN_EXIT!
    m_d = _make_matcher()
    m_d._track_states[1] = _TrackIdentityState(
        locked_emp_id=901, locked_name="Parul", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=40.0, last_seen_at=40.0,
    )
    m_d.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.39, 0.28, 0.50, 0.52))], now=40.0, enable_body_reid=False, door_zones=door_zones)
    m_d.identify_tracks(raw_frame_bgr=frame, tracked_norms=[(1, (0.41, 0.12, 0.52, 0.46))], now=40.8, enable_body_reid=False, door_zones=door_zones)
    m_d.update_departures_when_empty(now=41.6, door_zones=door_zones)
    _, dep_d, inner_d = m_d.get_departure_summary()
    assert 901 in dep_d and 901 not in inner_d, f"Scenario D: Real MAIN_DOOR exit for Parul failed! dep={dep_d}, inner={inner_d}"


def test_rear_seated_verified_parul_never_blinks_behind_foreground_meethanshu():
    """Verify rear-seated verified Parul behind foreground Meethanshu survives low-conf (0.24) pose, uncorroborated <5kp Signal C, inter-scan obj drop, and <=4s foreground coasting, while unverified chair ghosts stay blocked."""
    from types import SimpleNamespace
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = np.asarray(arr, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeBoxes:
        def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)
            self.id = None
            self.is_track = False

        def __len__(self):
            return len(self.xyxy._arr)

    def _make_pose_result(boxes_xyxy: list[list[float]], confs: list[float], kps_list: list[np.ndarray]):
        arr_b = np.asarray(boxes_xyxy, dtype=np.float32)
        arr_c = np.asarray(confs, dtype=np.float32)
        arr_cls = np.zeros(len(boxes_xyxy), dtype=np.float32)
        arr_k = np.stack(kps_list, axis=0).astype(np.float32)
        boxes_obj = _FakeBoxes(arr_b, arr_c, arr_cls)
        kps_obj = SimpleNamespace(data=_FakeTensor(arr_k))
        return SimpleNamespace(boxes=boxes_obj, keypoints=kps_obj, obb=None, masks=None, names={0: "person"}, orig_shape=(360, 640))

    def _make_det_result(boxes_xyxy: list[list[float]], confs: list[float], clss: list[int]):
        arr_b = np.asarray(boxes_xyxy, dtype=np.float32)
        arr_c = np.asarray(confs, dtype=np.float32)
        arr_cls = np.asarray(clss, dtype=np.float32)
        boxes_obj = _FakeBoxes(arr_b, arr_c, arr_cls)
        return SimpleNamespace(boxes=boxes_obj, obb=None, masks=None, names={0: "person"}, orig_shape=(360, 640))

    def _kps_full(x1, y1, x2, y2, n_visible=12):
        k = np.zeros((17, 3), dtype=np.float32)
        cx = 0.5 * (x1 + x2)
        w = x2 - x1
        h = y2 - y1
        # Head (0..4) + Shoulders (5..6)
        k[0] = [cx, y1 + 0.14 * h, 0.85]
        k[1] = [cx - 0.08 * w, y1 + 0.12 * h, 0.80]
        k[2] = [cx + 0.08 * w, y1 + 0.12 * h, 0.80]
        k[5] = [cx - 0.28 * w, y1 + 0.34 * h, 0.82]
        k[6] = [cx + 0.28 * w, y1 + 0.34 * h, 0.82]
        if n_visible >= 10:
            k[7] = [cx - 0.32 * w, y1 + 0.54 * h, 0.78]
            k[8] = [cx + 0.32 * w, y1 + 0.54 * h, 0.78]
            k[9] = [cx - 0.20 * w, y1 + 0.70 * h, 0.75]
            k[10] = [cx + 0.20 * w, y1 + 0.70 * h, 0.75]
            k[11] = [cx - 0.22 * w, y1 + 0.74 * h, 0.75]
            k[12] = [cx + 0.22 * w, y1 + 0.74 * h, 0.75]
        return k

    # Coordinates matching the exact 12:03 video: Meethanshu in foreground, Parul peeking directly behind him!
    meeth_box = [200.0, 165.0, 355.0, 330.0]   # (0.31..0.55, 0.46..0.92)
    parul_box = [220.0, 136.0, 282.0, 198.0]   # (0.34..0.44, 0.38..0.55)
    ghost_box = [480.0, 220.0, 560.0, 310.0]   # empty chair ghost elsewhere!

    analyzer = CameraZoneAnalyzer(camera_id=1)
    thresholds = DynamicThresholds(pose_confidence=0.35, object_confidence=0.35, attendance_enabled=True)
    gray1 = np.full((360, 640), 100, dtype=np.uint8)
    gray2 = np.full((360, 640), 112, dtype=np.uint8)

    # Tick 1 & 2: Both Meethanshu and Parul detected strongly + corroborated by obj_person -> both tracks born!
    pose_init = _make_pose_result(
        [meeth_box, parul_box],
        [0.88, 0.65],
        [_kps_full(*meeth_box, n_visible=12), _kps_full(*parul_box, n_visible=12)],
    )
    det_init = _make_det_result([meeth_box, parul_box], [0.89, 0.72], [0, 0])
    analyzer.process_frame((360, 640), pose_init, det_init, thresholds, now=10.0, frame_gray=gray1)
    analyzer.process_frame((360, 640), pose_init, det_init, thresholds, now=10.2, frame_gray=gray2)
    assert len(analyzer.last_overlay_persons) == 2
    meeth_tid = max(analyzer.last_overlay_persons, key=lambda p: p["bbox_norm"][3])["tid"]
    parul_tid = min(analyzer.last_overlay_persons, key=lambda p: p["bbox_norm"][3])["tid"]
    verified_ids = {
        meeth_tid: {"employee_id": 101, "name": "Meethanshu", "role": "employee", "confidence": 0.90},
        parul_tid: {"employee_id": 102, "name": "Parul", "role": "employee", "confidence": 0.88},
    }
    # Tick 3: Seed verified identities into analyzer
    analyzer.process_frame((360, 640), pose_init, det_init, thresholds, now=10.4, frame_gray=gray1, track_identities=verified_ids)

    # Tick 4: Meethanshu claims the ONLY obj_person box; Parul drops to 0.24 conf with ONLY 3 visible head/shoulder keypoints;
    # AND an unverified empty-chair ghost also appears at 0.24 conf -> Parul MUST survive, ghost MUST be blocked!
    parul_head_only_kps = _kps_full(*parul_box, n_visible=4)
    parul_head_only_kps[2, 2] = 0.10  # only 3 keypoints >= 0.35 (nose, left eye, left/right shoulders -> < 5!)
    parul_head_only_kps[6, 2] = 0.10
    pose_low = _make_pose_result(
        [meeth_box, parul_box, ghost_box],
        [0.89, 0.24, 0.24],
        [_kps_full(*meeth_box, n_visible=12), parul_head_only_kps, _kps_full(*ghost_box, n_visible=12)],
    )
    det_meeth_only = _make_det_result([meeth_box], [0.90], [0])
    analyzer.process_frame((360, 640), pose_low, det_meeth_only, thresholds, now=10.8, frame_gray=gray2, track_identities=verified_ids)
    names_t4 = {p["employee_name"] for p in analyzer.last_overlay_persons}
    assert "Parul" in names_t4 and "Meethanshu" in names_t4, f"Verified rear Parul dropped at 0.24 conf/<5kps: {analyzer.last_overlay_persons}"
    assert len(analyzer.last_overlay_persons) == 2, f"Unverified 0.24 chair ghost leaked through: {analyzer.last_overlay_persons}"

    # Tick 5 (+1.5s): Meethanshu completely covers Parul (0 detections for Parul, detect_result=None) ->
    # 4s Foreground-Occlusion Coasting MUST hold Parul steady without blinking!
    pose_meeth_only = _make_pose_result([meeth_box], [0.89], [_kps_full(*meeth_box, n_visible=12)])
    analyzer.process_frame((360, 640), pose_meeth_only, None, thresholds, now=12.3, frame_gray=gray1, track_identities=verified_ids)
    names_t5 = {p["employee_name"] for p in analyzer.last_overlay_persons}
    assert "Parul" in names_t5, f"Foreground-occlusion coasting failed to hold Parul at +1.5s: {analyzer.last_overlay_persons}"

    # Tick 6 (+5.0s > 4.0s coasting limit): Parul still undetected -> coasting MUST expire cleanly so real exits are unaffected!
    analyzer.process_frame((360, 640), pose_meeth_only, None, thresholds, now=16.0, frame_gray=gray2, track_identities=verified_ids)
    names_t6 = {p["employee_name"] for p in analyzer.last_overlay_persons}
    assert "Parul" not in names_t6, f"Coasting failed to expire after >4.0s: {analyzer.last_overlay_persons}"


def test_absent_employee_never_falsely_marked_present_on_masked_or_side_face(tmp_path):
    """Tier 1 First-Arrival Security Gate: absent Pari MUST NEVER lock on 1-hit 0.42 masked/side frame or 2-hit 0.39 pooled frames, while real Pari locks cleanly on 0.56 frontal 1-hit OR 3x 0.46 consensus over >=0.8s."""
    import math
    from app.face_attendance import FaceAttendanceMatcher

    rng = np.random.default_rng(950)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_pari = _unit(rng.standard_normal(512))
    raw_m = rng.standard_normal(512)
    v_mitali = _unit(raw_m - float(np.dot(v_pari, raw_m)) * v_pari)
    raw_n = rng.standard_normal(512)
    v_noise = _unit(raw_n - float(np.dot(v_pari, raw_n)) * v_pari - float(np.dot(v_mitali, raw_n)) * v_mitali)

    # Masked/side Mitali noisy spike against absent Pari: sim(Pari)=0.42, sim(Mitali)=0.22 -> margin=0.20!
    emb_masked_spike = _unit(0.42 * v_pari + 0.22 * v_mitali + math.sqrt(1.0 - 0.42**2 - 0.22**2) * v_noise)
    # Noisy 0.39 pooled frames against absent Pari
    emb_noisy_pool = _unit(0.39 * v_pari + 0.20 * v_mitali + math.sqrt(1.0 - 0.39**2 - 0.20**2) * v_noise)
    # Real Pari semi-frontal 0.47 (margin 0.27)
    emb_pari_real_47 = _unit(0.47 * v_pari + 0.20 * v_mitali + math.sqrt(1.0 - 0.47**2 - 0.20**2) * v_noise)
    # Real Pari clear frontal 0.56 (margin 0.41)
    emb_pari_frontal_56 = _unit(0.56 * v_pari + 0.15 * v_mitali + math.sqrt(1.0 - 0.56**2 - 0.15**2) * v_noise)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 501, "name": "Pari", "role": "employee", "active": True, "face_embeddings": [v_pari.tolist()]},
        {"id": 502, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
    ])

    state = {"emb": emb_masked_spike, "det": 0.72, "fw": 46.0}

    class _MockDet950:
        def detect(self, img, *args, **kwargs):
            h, w = img.shape[:2]
            fw = float(state["fw"])
            fx, fy = w * 0.42, h * 0.16
            return np.array(
                [[
                    fx, fy, fw, fw,
                    fx + fw * 0.30, fy + fw * 0.35,
                    fx + fw * 0.70, fy + fw * 0.35,
                    fx + fw * 0.50, fy + fw * 0.55,
                    fx + fw * 0.34, fy + fw * 0.76,
                    fx + fw * 0.66, fy + fw * 0.76,
                    float(state["det"]),
                ]],
                dtype=np.float32,
            )

    class _MockRec950:
        def align_crop(self, img, face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, aligned):
            return state["emb"]

        def feature_tta(self, aligned):
            return state["emb"]

    matcher._detector = _MockDet950()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = _MockRec950()
    matcher._reid_init_attempted = True
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    # 1. Absent Pari: 1-frame 0.42 masked/side spike MUST NOT lock!
    ids_1, att_1 = matcher.identify_tracks(frame, [(1, (0.35, 0.10, 0.58, 0.85))], head_norms={1: (0.46, 0.20)}, now=10.0, enable_body_reid=False)
    assert 1 not in ids_1 and not att_1, f"Absent Pari falsely marked present on 1-frame 0.42 spike: {ids_1}"

    # 2. Absent Pari: 2 noisy 0.39 pooled frames MUST NOT lock!
    state["emb"] = emb_noisy_pool
    matcher.identify_tracks(frame, [(2, (0.35, 0.10, 0.58, 0.85))], head_norms={2: (0.46, 0.20)}, now=20.0, enable_body_reid=False)
    ids_2, att_2 = matcher.identify_tracks(frame, [(2, (0.35, 0.10, 0.58, 0.85))], head_norms={2: (0.46, 0.20)}, now=21.2, enable_body_reid=False)
    assert 2 not in ids_2 and not att_2, f"Absent Pari falsely marked present via 2-frame 0.39 pooled guess: {ids_2}"

    # 3. Real Pari showing 3 consistent 0.47 semi-frontal faces spanning >=0.8s -> MUST lock cleanly on Hit #3!
    state["emb"] = emb_pari_real_47
    ids_3a, _ = matcher.identify_tracks(frame, [(3, (0.35, 0.10, 0.58, 0.85))], head_norms={3: (0.46, 0.20)}, now=30.0, enable_body_reid=False)
    ids_3b, _ = matcher.identify_tracks(frame, [(3, (0.35, 0.10, 0.58, 0.85))], head_norms={3: (0.46, 0.20)}, now=30.4, enable_body_reid=False)
    ids_3c, att_3c = matcher.identify_tracks(frame, [(3, (0.35, 0.10, 0.58, 0.85))], head_norms={3: (0.46, 0.20)}, now=31.0, enable_body_reid=False)
    assert 3 not in ids_3a and 3 not in ids_3b, "Should wait for 3rd consistent hit before first arrival at 0.47"
    assert ids_3c.get(3, {}).get("name") == "Pari" and len(att_3c) == 1, f"Real Pari 3-hit 0.47 consensus failed: {ids_3c}"

    # 4. Fresh matcher: Real Pari showing crystal-clear 0.56 frontal face -> MUST lock cleanly on Hit #1!
    matcher._face_verified_today.clear()
    state["emb"] = emb_pari_frontal_56
    ids_4, att_4 = matcher.identify_tracks(frame, [(4, (0.35, 0.10, 0.58, 0.85))], head_norms={4: (0.46, 0.20)}, now=40.0, enable_body_reid=False)
    assert ids_4.get(4, {}).get("name") == "Pari" and len(att_4) == 1, f"Real Pari 0.56 frontal 1-hit failed: {ids_4}"


def test_meethanshu_inner_door_never_transfers_to_parul_in_his_chair_or_falsely_exits(tmp_path):
    """Exact 13:52 screenshot scenario: Meethanshu walks into INNER DOOR -> his track ID & seat memory MUST retire immediately; Parul (dark sweater) sitting in his chair MUST NEVER steal Meethanshu via recycled tid, stitcher, seat_continuity_prior, or Body Re-ID; and an unrelated coworker exiting Main Door MUST NEVER mark inner-room Meethanshu as MAIN_EXIT."""
    import math
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _TrackIdentityState, _extract_bbox_clothing_sig

    rng = np.random.default_rng(960)

    def _unit(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    v_meeth = _unit(rng.standard_normal(512))
    v_parul = _unit(rng.standard_normal(512))
    b_meeth = _unit(rng.standard_normal(BODY_REID_DIM))
    raw_p = rng.standard_normal(BODY_REID_DIM)
    v_ortho = _unit(raw_p - float(np.dot(b_meeth, raw_p)) * b_meeth)
    # Parul dark grey sweater has 0.64 OSNet similarity to Meethanshu's dark jacket!
    b_parul_dark = _unit(0.64 * b_meeth + math.sqrt(1.0 - 0.64**2) * v_ortho)
    # Unrelated dark-jacket visitor walking near left desk out Main Door (exact 0.40 OSNet to Meethanshu)
    raw_s = rng.standard_normal(BODY_REID_DIM)
    v_ortho_s = _unit(raw_s - float(np.dot(b_meeth, raw_s)) * b_meeth)
    b_stranger_dark = _unit(0.40 * b_meeth + math.sqrt(1.0 - 0.40**2) * v_ortho_s)

    door_zones = [
        {"zone_type": "inner_door", "points": [[0.24, 0.02], [0.33, 0.02], [0.33, 0.48], [0.24, 0.48]]},
        {"zone_type": "entry_exit", "points": [[0.48, 0.02], [0.58, 0.02], [0.58, 0.28], [0.48, 0.28]]},
    ]
    frame_dark = np.full((360, 640, 3), (45, 45, 48), dtype=np.uint8)
    chair_box = (0.35, 0.32, 0.47, 0.60)
    dark_tsig = _extract_bbox_clothing_sig(frame_dark, chair_box)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 601, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
        {"id": 602, "name": "Parul", "role": "employee", "active": True, "face_embeddings": [v_parul.tolist()]},
    ])
    matcher._face_verified_today.update({601, 602})
    matcher._profiles[601].body_embeddings = [b_meeth]
    matcher._profiles[601].torso_signatures = [dark_tsig]
    # Parul has empty/sparse body gallery (was occluded earlier) — worst-case swap pressure!
    matcher._profiles[602].body_embeddings = []

    class _NoDet960:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    cur_b = {"v": b_meeth}

    class _MockReID960:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [cur_b["v"]]

    matcher._detector = _NoDet960()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID960()
    matcher._reid_init_attempted = True

    # 1. Meethanshu (#5, strong face lock) sits in left chair, then walks LEFT into pink INNER DOOR and vanishes!
    matcher._track_states[5] = _TrackIdentityState(
        locked_emp_id=601, locked_name="Meethanshu", locked_role="employee", locked_conf=0.90,
        strong_face_verified=True, last_verified_at=10.0, last_seen_at=10.0, last_body_vecs=[b_meeth],
    )
    matcher.identify_tracks(frame_dark, [(5, chair_box)], now=10.0, enable_body_reid=True, door_zones=door_zones)
    matcher.identify_tracks(frame_dark, [(5, (0.25, 0.16, 0.34, 0.48))], now=10.8, enable_body_reid=True, door_zones=door_zones)
    matcher.update_departures_when_empty(now=11.6, door_zones=door_zones)
    _, dep_1, inner_1 = matcher.get_departure_summary()
    retired_1 = matcher.pop_retired_door_tids()
    assert 601 in inner_1 and 601 not in dep_1, f"Meethanshu should be in INNER_DOOR: inner={inner_1}, dep={dep_1}"
    assert 5 in retired_1, f"Departed track #5 was NOT retired for BoT-SORT purge: {retired_1}"
    assert 5 not in matcher._track_states, "Departed track #5 lock remained alive in _track_states!"
    assert 601 not in matcher._persisted_seat_memory, "Departed seat memory for Meethanshu was not cleared!"

    # 2. 3 seconds later: Parul (dark sweater, b_parul_dark ~0.64 to Meethanshu) sits in Meethanshu's EXACT chair!
    # Even if BoT-SORT somehow reused tid=5 OR gave a new tid=88, Parul MUST NEVER be labeled Meethanshu!
    cur_b["v"] = b_parul_dark
    ids_p5, _ = matcher.identify_tracks(frame_dark, [(5, chair_box)], now=14.0, enable_body_reid=True, door_zones=door_zones)
    ids_p88, _ = matcher.identify_tracks(frame_dark, [(88, chair_box)], now=14.5, enable_body_reid=True, door_zones=door_zones)
    assert ids_p5.get(5, {}).get("name") != "Meethanshu", f"Recycled tid=5 falsely labeled Parul as Meethanshu: {ids_p5}"
    assert ids_p88.get(88, {}).get("name") != "Meethanshu", f"Body Re-ID / Stitcher falsely labeled Parul as Meethanshu while he is in INNER DOOR: {ids_p88}"

    # 3. An unrelated unlocked dark-jacket person (#99, OSNet=0.40) walks from near left desk out MAIN DOOR:
    # MUST NOT steal Meethanshu out of INNER_DOOR and mark him MAIN_EXIT!
    matcher._track_states[99] = _TrackIdentityState(first_seen_at=16.0, last_seen_at=16.0, last_body_vecs=[b_stranger_dark])
    cur_b["v"] = b_stranger_dark
    matcher.identify_tracks(frame_dark, [(88, chair_box), (99, (0.28, 0.16, 0.36, 0.48))], now=16.0, enable_body_reid=False, door_zones=door_zones)
    matcher.identify_tracks(frame_dark, [(88, chair_box), (99, (0.49, 0.06, 0.57, 0.32))], now=16.8, enable_body_reid=False, door_zones=door_zones)
    matcher.identify_tracks(frame_dark, [(88, chair_box)], now=17.6, enable_body_reid=False, door_zones=door_zones)
    _, dep_3, inner_3 = matcher.get_departure_summary()
    assert 601 in inner_3 and 601 not in dep_3, f"Unrelated dark-jacket Main-Door exit falsely marked Inner-Room Meethanshu as LEFT! dep={dep_3}, inner={inner_3}"


def test_3pillar_static_beanbag_ghost_walking_continuity_and_dark_jacket_antiswap(tmp_path):
    """Verify all 3 Production Architecture Pillars end-to-end:
    1. Static beanbag (pose-less obj_person conf=0.74) touched by moving Parul's head NEVER births 'Visitor 2'.
    2. Seated employee standing up (revealing different jeans) & walking at 4.6 FPS (low-IoU stride) keeps ONE unbroken BoT-SORT track ID.
    3. Two coworkers in matching dark jackets (0.68 vs 0.60, margin 0.08 < 0.12) NEVER swap names via Body Re-ID.
    """
    import math
    from types import SimpleNamespace
    import supervision as sv
    from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _extract_bbox_clothing_sig
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds, _ByteTrackWrapper

    class _FakeT:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeB:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = _FakeT(xyxy)
            self.conf = _FakeT(conf)
            self.cls = _FakeT(cls)
            self.id = None
            self.is_track = False

        def __len__(self):
            return len(self.xyxy._arr)

    # --- PILLAR 1: Static Beanbag Behind Moving Parul (exact 16:16:10 screenshot geometry) ---
    analyzer = CameraZoneAnalyzer(camera_id=77)
    th = DynamicThresholds(pose_confidence=0.35, object_confidence=0.35, attendance_enabled=True)
    parul_box = [220.0, 140.0, 272.0, 196.0]     # (0.344..0.425, 0.389..0.544)
    beanbag_box = [222.0, 108.0, 290.0, 168.0]   # (0.347..0.453, 0.300..0.467) -> bottom corner overlaps Parul's moving head!
    kp_parul = np.zeros((17, 3), dtype=np.float32)
    kp_parul[0] = [248.0, 152.0, 0.90]
    kp_parul[1] = [242.0, 150.0, 0.85]
    kp_parul[2] = [254.0, 150.0, 0.85]
    kp_parul[5] = [232.0, 168.0, 0.88]
    kp_parul[6] = [262.0, 168.0, 0.88]
    kp_parul[7] = [230.0, 184.0, 0.80]
    kp_parul[8] = [264.0, 184.0, 0.80]
    pose_p = SimpleNamespace(
        boxes=_FakeB([parul_box], [0.85], [0.0]),
        keypoints=SimpleNamespace(data=_FakeT(np.stack([kp_parul], axis=0))),
        obb=None, masks=None, names={0: "person"}, orig_shape=(360, 640),
    )
    # yolo11n hallucinates conf=0.74 'person' on the static brown beanbag!
    det_p_and_bag = SimpleNamespace(
        boxes=_FakeB([parul_box, beanbag_box], [0.88, 0.74], [0.0, 0.0]),
        obb=None, masks=None, names={0: "person"}, orig_shape=(360, 640),
    )
    g_base = np.full((360, 640), 95, dtype=np.uint8)
    # Prime background model + moving Parul (ONLY Parul's head pixels move, beanbag pixels stay 100% static!)
    for idx_f in range(5):
        g_cur = g_base.copy()
        g_cur[140:196, 220:272] = 155 if (idx_f % 2 == 0) else 85
        analyzer.process_frame((360, 640), pose_p, det_p_and_bag, th, now=10.0 + idx_f * 0.25, frame_gray=g_cur)
    assert len(analyzer.last_overlay_persons) == 1, f"Pillar 1 failed: static beanbag leaked as Visitor! {analyzer.last_overlay_persons}"

    # --- PILLAR 2: Seated -> Standing (different jeans) -> Brisk 4.6 FPS Walking Preserves 1 Track ID ---
    tracker = _ByteTrackWrapper(frame_rate=5)
    # Frame 1-2: Person seated at desk wearing blue shirt (upper torso only, h/w ~ 1.0)
    f_sit = np.full((360, 640, 3), (200, 200, 200), dtype=np.uint8)
    f_sit[120:210, 120:200] = (180, 90, 30)  # Blue shirt
    det_sit = sv.Detections(xyxy=np.array([[120, 120, 200, 210]], dtype=np.float32), confidence=np.array([0.90], dtype=np.float32), class_id=np.array([0], dtype=int))
    tr_1 = tracker.update_with_detections(det_sit, frame_bgr=f_sit)
    tr_2 = tracker.update_with_detections(det_sit, frame_bgr=f_sit)
    tid_orig = int(tr_2.tracker_id[0])

    # Frame 3: Person stands up (h/w = 2.25) revealing bright beige trousers below shirt -> MUST keep tid_orig!
    f_stand = np.full((360, 640, 3), (200, 200, 200), dtype=np.uint8)
    f_stand[90:200, 130:210] = (180, 90, 30)   # Same blue shirt (top 62%)
    f_stand[200:270, 130:210] = (160, 210, 235)  # Completely different beige trousers (bottom 38%)
    det_stand = sv.Detections(xyxy=np.array([[130, 90, 210, 270]], dtype=np.float32), confidence=np.array([0.90], dtype=np.float32), class_id=np.array([0], dtype=int))
    tr_3 = tracker.update_with_detections(det_stand, frame_bgr=f_stand)
    assert len(tr_3.tracker_id) == 1 and int(tr_3.tracker_id[0]) == tid_orig, f"Pillar 2 failed on stand-up: {tr_3.tracker_id} != {tid_orig}"

    # Frame 4-5: Brisk 4.6 FPS walking across room (95px per frame -> IoU ~ 0.0!) -> MUST keep tid_orig!
    for step_x in (225, 320):
        f_walk = np.full((360, 640, 3), (200, 200, 200), dtype=np.uint8)
        f_walk[90:200, step_x:step_x + 80] = (180, 90, 30)
        f_walk[200:270, step_x:step_x + 80] = (160, 210, 235)
        det_walk = sv.Detections(xyxy=np.array([[step_x, 90, step_x + 80, 270]], dtype=np.float32), confidence=np.array([0.88], dtype=np.float32), class_id=np.array([0], dtype=int))
        tr_w = tracker.update_with_detections(det_walk, frame_bgr=f_walk)
        assert len(tr_w.tracker_id) == 1 and int(tr_w.tracker_id[0]) == tid_orig, f"Pillar 2 broke track ID while walking at x={step_x}: {tr_w.tracker_id} != {tid_orig}"

    # --- PILLAR 3: Two Coworkers in Matching Dark Jackets (margin 0.08 < 0.12) NEVER Swap via Body Re-ID ---
    rng = np.random.default_rng(970)

    def _u(v):
        a = v.astype(np.float32)
        return a / np.linalg.norm(a)

    b_a = _u(rng.standard_normal(BODY_REID_DIM))
    raw_b = rng.standard_normal(BODY_REID_DIM)
    b_b = _u(raw_b - float(np.dot(b_a, raw_b)) * b_a)
    raw_n = rng.standard_normal(BODY_REID_DIM)
    b_n = _u(raw_n - float(np.dot(b_a, raw_n)) * b_a - float(np.dot(b_b, raw_n)) * b_b)
    # Probe matches A at 0.68 and B at 0.60 -> fused margin 0.064 < 0.12!
    b_ambig = _u(0.68 * b_a + 0.60 * b_b + math.sqrt(1.0 - 0.68**2 - 0.60**2) * b_n)
    f_dark = np.full((360, 640, 3), (38, 38, 40), dtype=np.uint8)
    tsig_d = _extract_bbox_clothing_sig(f_dark, (0.40, 0.30, 0.56, 0.72))

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees([
        {"id": 711, "name": "CoworkerA", "role": "employee", "active": True, "face_embeddings": [_u(rng.standard_normal(512)).tolist()]},
        {"id": 712, "name": "CoworkerB", "role": "employee", "active": True, "face_embeddings": [_u(rng.standard_normal(512)).tolist()]},
    ])
    matcher._face_verified_today.update({711, 712})
    matcher._profiles[711].body_embeddings = [b_a]
    matcher._profiles[712].body_embeddings = [b_b]
    matcher._profiles[711].torso_signatures = [tsig_d]
    matcher._profiles[712].torso_signatures = [tsig_d]

    class _NoDet970:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    class _MockReID970:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_ambig]

    matcher._detector = _NoDet970()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._body_reid = _MockReID970()
    matcher._reid_init_attempted = True

    for t_i in (10.0, 10.5, 11.0, 11.5):
        ids_amb, _ = matcher.identify_tracks(f_dark, [(50, (0.40, 0.30, 0.56, 0.72))], now=t_i, enable_body_reid=True)
        assert 50 not in ids_amb, f"Pillar 3 failed: ambiguous dark-jacket coworkers swapped via Body Re-ID: {ids_amb}"
