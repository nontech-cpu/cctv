"""V2 Hybrid Auto-Scaling Architecture Tests (TrackIdentityStore, 14:10 fixes, Multi-Cam Sharing, GPU Sync)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.face_attendance import (  # noqa: E402
    BODY_REID_DIM,
    FaceAttendanceMatcher,
    _TrackIdentityState,
)
from app.hardware_detector import AdaptiveModelManager  # noqa: E402
from app.track_identity_store import TrackIdentityStore  # noqa: E402


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_track_identity_store_occlusion_hold_exclusivity_and_atomic_clear():
    """TrackIdentityStore retains occluded tracks <=60s, enforces 1-to-1 exclusivity, and clears hijacked locks atomically."""
    store = TrackIdentityStore(occlusion_hold_seconds=60.0)

    # 1. Track #8 locked as Parul, Track #20 locked as Meethanshu
    merged, cleared = store.apply_face_cycle(
        camera_id=1,
        new_identities={
            8: {"employee_id": 2, "name": "Parul", "role": "employee", "confidence": 0.48},
            20: {"employee_id": 1, "name": "Meethanshu", "role": "employee", "confidence": 0.70},
        },
        cleared_tids=set(),
        active_now_tids={8, 20},
        now=100.0,
    )
    assert merged[8]["name"] == "Parul"
    assert merged[20]["name"] == "Meethanshu"
    assert cleared == []

    # 2. Track #8 disappears behind coworker for 45s -> MUST STILL BE RETAINED (no 'Person 8' flicker!)
    merged2, _ = store.apply_face_cycle(
        camera_id=1,
        new_identities={},
        cleared_tids=set(),
        active_now_tids={20},
        now=145.0,
    )
    assert 8 in merged2 and merged2[8]["name"] == "Parul"

    # 3. Real Meethanshu (#4) preempts Track #20 -> atomically evicts #20 and returns (20, 1) in cleared_pairs
    merged3, cleared3 = store.apply_face_cycle(
        camera_id=1,
        new_identities={4: {"employee_id": 1, "name": "Meethanshu", "role": "employee", "confidence": 0.52}},
        cleared_tids={20},
        active_now_tids={4, 20},
        now=150.0,
    )
    assert 4 in merged3 and 20 not in merged3
    assert (20, 1) in cleared3

    # 4. After >60s unseen (t=165), occluded Track #8 finally expires cleanly
    merged4, _ = store.apply_face_cycle(
        camera_id=1,
        new_identities={},
        cleared_tids=set(),
        active_now_tids={4},
        now=165.0,
    )
    assert 8 not in merged4

    # 5. Manual 'Link name' atomically transfers identity and clears duplicate claim
    cur = store.manual_assign(
        camera_id=1, track_id=9, employee_id=1, name="Meethanshu", role="employee", confidence=0.90, now=170.0
    )
    assert 9 in cur and 4 not in cur


def test_reload_employees_clears_mismatch_and_veto_state_for_newly_enrolled_person(tmp_path):
    """Adding/updating an employee MUST clear stale 'face did not match' & veto state on unlocked tracks (Person 3)."""
    rng = np.random.default_rng(1410)
    v_meeth = _unit(rng, 512)
    v_neha = _unit(rng, 512)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [{"id": 1, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]}]
    )
    matcher._track_states[3] = _TrackIdentityState(
        had_face_mismatch=True,
        had_face_mismatch_at=100.0,
        face_mismatch_count=5,
        face_vetoed_emps={1: 4},
        last_checked_at=100.0,
        last_roi_at=100.0,
        id_reason="face did not match",
    )

    # Now user registers Neha (Person 3) in Employees -> reload_employees MUST reset unlocked track #3 immediately!
    matcher.reload_employees(
        [
            {"id": 1, "name": "Meethanshu", "role": "employee", "active": True, "face_embeddings": [v_meeth.tolist()]},
            {"id": 99, "name": "Neha", "role": "employee", "active": True, "face_embeddings": [v_neha.tolist()]},
        ]
    )
    st3 = matcher._track_states[3]
    assert st3.had_face_mismatch is False
    assert st3.face_mismatch_count == 0
    assert st3.face_vetoed_emps == {}
    assert st3.last_checked_at == -999.0
    assert st3.id_reason == ""


def test_horizontal_non_overlapping_slice_recovers_standing_mitali_beside_pari(tmp_path):
    """Standing Mitali (#101) overlapping seated Pari (#5) on the left recovers via clean right striped-sweater slice."""
    rng = np.random.default_rng(1411)
    v_mitali = _unit(rng, 512)
    v_pari = _unit(rng, 512)
    b_mitali = _unit(rng, BODY_REID_DIM)
    b_pari = _unit(rng, BODY_REID_DIM)
    b_mixed = _unit(rng, BODY_REID_DIM)

    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    matcher.reload_employees(
        [
            {"id": 11, "name": "Mitali", "role": "employee", "active": True, "face_embeddings": [v_mitali.tolist()]},
            {"id": 12, "name": "Pari", "role": "employee", "active": True, "face_embeddings": [v_pari.tolist()]},
        ]
    )
    matcher._face_verified_today.update({11, 12})
    matcher._profiles[11].body_embeddings = [b_mitali]
    matcher._profiles[12].body_embeddings = [b_pari]

    raw_o = _unit(rng, BODY_REID_DIM)
    ortho = raw_o - float(np.dot(b_mitali, raw_o)) * b_mitali
    ortho = ortho / np.linalg.norm(ortho)
    b_mitali_slice = 0.80 * b_mitali + 0.60 * ortho
    b_mitali_slice = b_mitali_slice / np.linalg.norm(b_mitali_slice)

    class _MockReIDSlice:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            # Clean right slice (x1 >= 0.56) sees pure Mitali striped sweater; full overlapping box sees mixed Pari+Mitali!
            if bbox_norm[0] >= 0.56:
                return [b_mitali_slice]
            return [b_mixed]

    class _NoDetSlice:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    matcher._body_reid = _MockReIDSlice()
    matcher._detector = _NoDetSlice()
    matcher._roi_detector = matcher._detector
    matcher._recognizer = object()
    matcher._reid_init_attempted = True

    matcher._track_states[5] = _TrackIdentityState(
        locked_emp_id=12, locked_name="Pari", locked_role="employee", locked_conf=0.85,
        strong_face_verified=True, last_verified_at=100.0, last_seen_at=100.0,
    )
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    out = {}
    for t_s in (100.0, 100.5, 101.0):
        out, _ = matcher.identify_tracks(
            raw_frame_bgr=frame,
            tracked_norms=[
                (5, (0.47, 0.32, 0.59, 0.53)),
                (101, (0.49, 0.39, 0.71, 0.61)),  # overlaps Pari on left, clean right slice [0.58..0.71]!
            ],
            now=t_s,
            enable_body_reid=True,
            body_reid_threshold=0.62,
        )
    assert out.get(101, {}).get("name") == "Mitali", f"Standing Mitali #101 failed horizontal-slice Re-ID: {out}"
    assert out.get(5, {}).get("name") == "Pari"


def test_multi_camera_peer_gallery_sharing_entrance_to_floor(tmp_path):
    """Same-day face/body gallery learned on Camera 1 (Entrance) transfers in RAM to Camera 2 (Floor) immediately."""
    rng = np.random.default_rng(1412)
    v_neha = _unit(rng, 512)
    v_other = _unit(rng, 512)
    b_neha = _unit(rng, BODY_REID_DIM)
    b_other = _unit(rng, BODY_REID_DIM)

    emps = [
        {"id": 99, "name": "Neha", "role": "employee", "active": True, "face_embeddings": [v_neha.tolist()]},
        {"id": 98, "name": "Other", "role": "employee", "active": True, "face_embeddings": [v_other.tolist()]},
    ]
    cam1_entrance = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    cam2_floor = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    cam1_entrance.reload_employees(emps)
    cam2_floor.reload_employees(emps)

    # Cam 1 (Entrance) records Neha's clean body vector today
    cam1_entrance._face_verified_today.add(99)
    cam1_entrance._record_body_embedding(99, b_neha, view_bucket="front")
    dirty = cam1_entrance.pop_dirty_daily_caches()
    assert len(dirty) == 1

    # Cam 2 (Floor) ingests peer cache immediately in RAM -> knows Neha before seeing her face on Floor Cam!
    merged_n = cam2_floor.ingest_peer_daily_caches(dirty)
    assert merged_n == 1
    assert 99 in cam2_floor._face_verified_today
    assert len(cam2_floor._profiles[99].body_embeddings) == 1

    # Cam 2 also has Other's body profile so multi-gallery margin applies cleanly
    cam2_floor._profiles[98].body_embeddings = [b_other]

    class _MockReIDFloor:
        def extract_dual(self, frame_bgr, bbox_norm, kps_norm=None):
            return [b_neha]

    class _NoDetFloor:
        def detect(self, *args, **kwargs):
            return np.empty((0, 15), dtype=np.float32)

    cam2_floor._body_reid = _MockReIDFloor()
    cam2_floor._detector = _NoDetFloor()
    cam2_floor._roi_detector = cam2_floor._detector
    cam2_floor._recognizer = object()
    cam2_floor._reid_init_attempted = True

    kp_back = np.zeros((17, 3), dtype=np.float32)
    kp_back[0] = [0.50, 0.30, 0.04]
    kp_back[5:7] = [[0.45, 0.40, 0.92], [0.55, 0.40, 0.92]]
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    ids2, _ = cam2_floor.identify_tracks(
        raw_frame_bgr=frame,
        tracked_norms=[(77, (0.42, 0.25, 0.58, 0.65))],
        kps_norms={77: kp_back},
        now=100.0,
        enable_body_reid=True,
    )
    assert ids2.get(77, {}).get("name") == "Neha", f"Floor camera failed to use Entrance camera shared gallery: {ids2}"


def test_gpu_preset_enables_sync_object_detect_while_cpu_stays_async():
    gpu = AdaptiveModelManager.recommend_preset_for_specs(
        backend="pytorch_cuda", total_ram_gb=32.0, cpu_logical_cores=16, vram_gb=12.0, available_ram_gb=22.0
    )
    cpu = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino", total_ram_gb=16.0, cpu_logical_cores=8, vram_gb=0.0, available_ram_gb=10.5
    )
    assert gpu.tier == "high_gpu" and gpu.sync_object_detect is True
    assert cpu.tier == "balanced" and cpu.sync_object_detect is False


def test_intel_igpu_preset_unlocks_sync_rfdetr_and_steps_down_on_tight_ram():
    igpu = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino_igpu",
        total_ram_gb=16.0,
        cpu_logical_cores=12,
        gpu_name="Intel(R) Iris(R) Xe Graphics",
        available_ram_gb=5.5,
        num_cameras=1,
    )
    assert igpu.tier == "intel_igpu"
    assert igpu.sync_object_detect is False
    assert igpu.pose_model_name == "yolo11s-pose"
    assert igpu.object_detect_model == "rfdetr-small"
    assert igpu.target_fps == 9.0

    igpu_tight = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino_igpu",
        total_ram_gb=16.0,
        cpu_logical_cores=12,
        gpu_name="Intel(R) Iris(R) Xe Graphics",
        available_ram_gb=1.6,
        num_cameras=1,
    )
    assert igpu_tight.tier == "intel_igpu"
    assert igpu_tight.sync_object_detect is False
    assert igpu_tight.pose_model_name == "yolo11n-pose"
    assert igpu_tight.target_fps == 7.0


def test_gemini_multi_person_batch_contact_sheet_and_json_parser():
    from app.vlm_activity import build_batch_activity_contact_sheet, parse_vlm_batch_json

    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    entries = [
        {"tid": 3, "bbox_norm": (0.28, 0.25, 0.42, 0.45), "kps_norm": None, "pose_view": "front"},
        {"tid": 5, "bbox_norm": (0.46, 0.30, 0.62, 0.56), "kps_norm": None, "pose_view": "side"},
        {"tid": 101, "bbox_norm": (0.50, 0.35, 0.72, 0.62), "kps_norm": None, "pose_view": "back"},
        {"tid": 1, "bbox_norm": (0.12, 0.48, 0.36, 0.85), "kps_norm": None, "pose_view": "side"},
    ]
    sheet, included = build_batch_activity_contact_sheet(frame, entries, tile_panel_size=256, max_persons=6)
    assert sheet is not None
    assert included == [3, 5, 101, 1]
    assert sheet.shape[1] >= 1000 and sheet.shape[0] >= 540

    raw_json = """```json
    {"results": [
        {"id": 3, "activity": "Using Phone", "using_phone": true, "detail": "holding phone behind laptop", "confidence": 0.94},
        {"id": "ID:5", "activity": "Using Phone", "using_phone": true, "detail": "phone in hand", "confidence": 0.96},
        {"id": 1, "activity": "Laptop Work", "using_phone": false, "detail": "typing on keyboard", "confidence": 0.95},
        {"id": 999, "activity": "Sitting", "using_phone": false, "detail": "hallucinated id", "confidence": 0.80}
    ]}
    ```"""
    parsed = parse_vlm_batch_json(raw_json, included)
    assert set(parsed.keys()) == {3, 5, 1}
    assert parsed[3]["using_phone"] is True and parsed[3]["open_activity"] == "On Phone"
    assert parsed[5]["using_phone"] is True
    assert parsed[1]["using_phone"] is False and parsed[1]["open_activity"] == "Laptop Work"
    assert 999 not in parsed


def test_five_pillar_industrial_anti_ghost_anti_mismatch_and_burst_picker(tmp_path):
    """Verify: (1) Gemini is_human:false spatial quarantine + motion lift, (2) collapsed side-profile anti-mismatch,
    (3) 4-frame sharpest burst picker, and (4) clean Verifying.../Visitor N labels instead of Person 4073."""
    import time as _time
    import cv2
    from app.camera_stream import CameraStream
    from app.face_attendance import FaceAttendanceMatcher, _is_lockable_face
    from app.tracker_logic import CameraZoneAnalyzer, DynamicThresholds
    from app.vlm_activity import parse_vlm_batch_json

    # 1. Collapsed 1-eye ear/hair side stretch (eye_span=0.03, yaw=4.0) MUST NOT be lockable!
    collapsed_side = np.array(
        [100.0, 100.0, 32.0, 36.0, 110.0, 112.0, 111.0, 112.0, 114.5, 120.0, 111.0, 128.0, 114.0, 128.0, 0.55],
        dtype=np.float32,
    )
    assert _is_lockable_face(collapsed_side, scale=1.0, min_face_px=14.0) is False

    # 2. Gemini batch is_human:false parsing & static quarantine + automatic lift on real human entry motion
    v_json = '{"results":[{"id":4073,"is_human":false,"activity":"Non-Human Object","detail":"empty black office chair","confidence":0.96}]}'
    v_parsed = parse_vlm_batch_json(v_json, [4073])
    assert v_parsed[4073]["is_human"] is False

    an = CameraZoneAnalyzer(camera_id=77)
    an.quarantine_non_human_box((0.02, 0.45, 0.14, 0.78), now=100.0)
    # Static chair (motion=0.4) stays blocked
    assert an._check_or_clear_non_human_quarantine((0.02, 0.45, 0.14, 0.78), now=105.0, current_motion=0.4) is True
    # Real human walking over to sit in that chair (motion=11.0 >= 6.5) automatically lifts quarantine!
    assert an._check_or_clear_non_human_quarantine((0.02, 0.45, 0.14, 0.78), now=106.0, current_motion=11.0) is False
    assert an._check_or_clear_non_human_quarantine((0.02, 0.45, 0.14, 0.78), now=107.0, current_motion=0.2) is False

    # 3. Clean Client Labels (never 'Person 4073')
    assert an._resolve_client_person_label(4073, {"tid": 4073, "dwell_seconds": 0.8}) == "Verifying..."
    assert an._resolve_client_person_label(4073, {"tid": 4073, "dwell_seconds": 5.0, "unknown_cluster_id": "unk_2"}) == "Visitor 2"
    assert an._resolve_client_person_label(4073, {"tid": 4073, "employee_name": "Parul"}) == "Parul"

    # 4. 4-Frame Sharpest Burst Picker picks crisp frame over motion-blurred frames
    cs = CameraStream(camera_id=1, source="0")
    sharp = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (120, 40), (200, 120), (255, 255, 255), 2)
    cv2.line(sharp, (140, 60), (180, 60), (255, 255, 255), 2)
    blurry = cv2.GaussianBlur(sharp, (21, 21), 7.0)
    t_now = _time.monotonic()
    cs._frame_burst.append((blurry, t_now - 0.15))
    cs._frame_burst.append((sharp, t_now - 0.08))
    cs._frame_burst.append((blurry, t_now - 0.02))
    cs._latest_frame = blurry
    picked = cs.get_sharpest_recent_frame(roi_norms=[(0.30, 0.15, 0.70, 0.80)], max_age_s=0.40)
    assert picked is not None
    var_picked = float(cv2.Laplacian(cv2.cvtColor(picked, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    var_blur = float(cv2.Laplacian(cv2.cvtColor(blurry, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert var_picked > var_blur * 3.0


def test_anil_arms_crossed_no_false_phone_and_open_vocab_dynamic_labels():
    """Verify: (1) standing arms-crossed + flat desk phone below hip NEVER fires On Phone,
    (2) open-vocab clean_open_vocab_activity preserves rich dynamic phrases verbatim without fixed-bucket flattening."""
    from app.action_classifier import ActionSequenceClassifier
    from app.tracker_logic import CameraZoneAnalyzer
    from app.vlm_activity import clean_open_vocab_activity

    # 1. Open-vocabulary preservation (zero fixed keyword flattening!)
    assert clean_open_vocab_activity("Listening to Music") == "Listening to Music"
    assert clean_open_vocab_activity("Arms Crossed") == "Arms Crossed"
    assert clean_open_vocab_activity("Talking to Coworker") == "Talking to Coworker"
    assert clean_open_vocab_activity("Drinking Coffee") == "Drinking Coffee"
    assert clean_open_vocab_activity("Thinking") == "Thinking"
    assert clean_open_vocab_activity("Using Phone") == "On Phone"

    # 2. Anil standing with arms crossed over chest looking down -> MUST NOT trigger On Phone!
    clf = ActionSequenceClassifier()
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[0] = [0.60, 0.30, 0.92]  # nose tilted slightly down
    kp[3:5] = [[0.57, 0.27, 0.85], [0.63, 0.27, 0.85]]
    kp[5:7] = [[0.54, 0.38, 0.95], [0.66, 0.38, 0.95]]  # L/R shoulders
    kp[7:9] = [[0.52, 0.50, 0.92], [0.68, 0.50, 0.92]]  # L/R elbows
    # Arms folded across chest: L-wrist (9) tucked near R-elbow (8), R-wrist (10) tucked near L-elbow (7)
    kp[9] = [0.65, 0.49, 0.90]
    kp[10] = [0.55, 0.49, 0.90]
    kp[11:13] = [[0.56, 0.64, 0.92], [0.64, 0.64, 0.92]]  # hips
    seq = np.repeat(kp[None, :, :], 6, axis=0)
    res = clf.classify_sequence(seq, ignore_standing_veto=True)
    assert res.active_phone_use is False and res.activity_tag != "On Phone", f"Arms crossed falsely triggered On Phone: {res}"

    # 3. Standing Anil box overlapping flat white desk phone at knee/desk height below hips -> stays 'on_desk'!
    kps_px = kp.copy()
    kps_px[:, 0] *= 1280.0
    kps_px[:, 1] *= 720.0
    bbox_anil = np.array([0.50 * 1280, 0.22 * 720, 0.72 * 1280, 0.82 * 720], dtype=np.float32)
    phone_on_table = [{"bbox_norm": (0.64, 0.70, 0.70, 0.74), "conf": 0.44, "stationary_on_desk": True}]
    resolved, by_tid = CameraZoneAnalyzer._resolve_phones_in_hand_vs_desk(
        phone_on_table,
        [(2, bbox_anil, kps_px)],
        laptop_boxes_norm=[(0.72, 0.70, 0.84, 0.84)],
        frame_w=1280,
        frame_h=720,
    )
    assert 2 not in by_tid and resolved[0]["state"] == "on_desk"
