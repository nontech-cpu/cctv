"""Unit tests for the 3-Layer Industrial Action Recognition Classifier (ONNX + Kinematics + Active Learning)."""

import sys
import time
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from app.action_classifier import ActionSequenceClassifier  # noqa: E402
from app.train_action_model import (  # noqa: E402
    FIXED_SEQ_LEN,
    train_and_export_action_model,
)


def _make_full_upper_seq(
    mode: str = "calling_waiter",
    seq_len: int = FIXED_SEQ_LEN,
) -> np.ndarray:
    """Build a realistic normalized [T, 17, 3] sequence in [0..1] coordinates."""
    seq = np.zeros((seq_len, 17, 3), dtype=np.float32)
    seq[:, :, 2] = 0.95

    cx, cy = 0.50, 0.52
    sh_w = 0.12
    torso_h = 0.18
    head_h = torso_h * 0.35

    for t in range(seq_len):
        # Head & ears
        nose_y = cy - torso_h * 0.65
        ear_y = nose_y - head_h * 0.04
        if mode == "looking_down":
            nose_y = ear_y + head_h * 0.48

        seq[t, 0, :2] = [cx, nose_y]
        seq[t, 1, :2] = [cx - sh_w * 0.14, nose_y - head_h * 0.16]
        seq[t, 2, :2] = [cx + sh_w * 0.14, nose_y - head_h * 0.16]
        seq[t, 3, :2] = [cx - sh_w * 0.28, ear_y]
        seq[t, 4, :2] = [cx + sh_w * 0.28, ear_y]

        sh_y = cy - torso_h * 0.35
        seq[t, 5, :2] = [cx - sh_w * 0.5, sh_y]
        seq[t, 6, :2] = [cx + sh_w * 0.5, sh_y]

        # Default resting elbows & wrists
        seq[t, 7, :2] = [cx - sh_w * 0.6, sh_y + torso_h * 0.45]
        seq[t, 8, :2] = [cx + sh_w * 0.6, sh_y + torso_h * 0.45]
        seq[t, 9, :2] = [cx - sh_w * 0.45, sh_y + torso_h * 0.65]
        seq[t, 10, :2] = [cx + sh_w * 0.45, sh_y + torso_h * 0.65]

        # Seated hips & knees
        hip_y = sh_y + torso_h
        seq[t, 11, :2] = [cx - sh_w * 0.35, hip_y]
        seq[t, 12, :2] = [cx + sh_w * 0.35, hip_y]
        seq[t, 13, :2] = [cx - sh_w * 0.35, hip_y + torso_h * 0.2]
        seq[t, 14, :2] = [cx + sh_w * 0.35, hip_y + torso_h * 0.2]
        seq[t, 15, :2] = [cx - sh_w * 0.35, hip_y + torso_h * 0.85]
        seq[t, 16, :2] = [cx + sh_w * 0.35, hip_y + torso_h * 0.85]

        if mode in {"calling_waiter", "looking_down"}:
            # Left arm held steadily high above nose with wide clearance from head
            seq[t, 7, :2] = [cx - sh_w * 0.85, sh_y - torso_h * 0.12]
            seq[t, 9, :2] = [cx - sh_w * 1.15, nose_y - torso_h * 0.35]
        elif mode == "shoulder_high_call":
            # Single arm raised to shoulder-high / eye height (below nose, > shoulder - 0.05*torso_h)
            seq[t, 7, :2] = [cx - sh_w * 0.85, sh_y - torso_h * 0.02]
            seq[t, 9, :2] = [cx - sh_w * 1.05, sh_y - torso_h * 0.16]
        elif mode == "top_down_overhead":
            # Top-down camera foreshortening: wrist ~0.34*sh_w from ear (>0.25, <0.45), lifted elbow
            td_torso = 0.09
            td_sh_y = cy - td_torso * 0.35
            td_nose_y = td_sh_y - td_torso * 0.24
            td_ear_y = td_nose_y - td_torso * 0.02
            seq[t, 0, :2] = [cx, td_nose_y]
            seq[t, 1, :2] = [cx - sh_w * 0.14, td_nose_y - td_torso * 0.06]
            seq[t, 2, :2] = [cx + sh_w * 0.14, td_nose_y - td_torso * 0.06]
            seq[t, 3, :2] = [cx - sh_w * 0.28, td_ear_y]
            seq[t, 4, :2] = [cx + sh_w * 0.28, td_ear_y]
            seq[t, 5, :2] = [cx - sh_w * 0.5, td_sh_y]
            seq[t, 6, :2] = [cx + sh_w * 0.5, td_sh_y]
            seq[t, 11, :2] = [cx - sh_w * 0.35, td_sh_y + td_torso]
            seq[t, 12, :2] = [cx + sh_w * 0.35, td_sh_y + td_torso]
            seq[t, 13, :2] = [cx - sh_w * 0.35, td_sh_y + td_torso * 1.2]
            seq[t, 14, :2] = [cx + sh_w * 0.35, td_sh_y + td_torso * 1.2]
            seq[t, 15, :2] = [cx - sh_w * 0.35, td_sh_y + td_torso * 1.85]
            seq[t, 16, :2] = [cx + sh_w * 0.35, td_sh_y + td_torso * 1.85]
            seq[t, 8, :2] = [cx + sh_w * 0.6, td_sh_y + td_torso * 0.45]
            seq[t, 10, :2] = [cx + sh_w * 0.45, td_sh_y + td_torso * 0.65]
            seq[t, 7, :2] = [cx - sh_w * 0.72, td_sh_y - td_torso * 0.12]
            seq[t, 9, :2] = [cx - sh_w * 0.56, td_ear_y - td_torso * 0.28]
        elif mode == "phone_ear":
            # Right wrist held tightly next to right ear with dropped elbow
            seq[t, 8, :2] = [cx + sh_w * 0.75, sh_y + torso_h * 0.25]
            seq[t, 10, :2] = [cx + sh_w * 0.32, ear_y + 0.004]
        elif mode == "hair_crown_steady":
            # Hand resting steadily inside top/back skull hair-crown fixing hair/bun
            seq[t, 7, :2] = [cx - sh_w * 0.55, sh_y - torso_h * 0.02]
            seq[t, 9, :2] = [cx - sh_w * 0.14, nose_y - head_h * 0.68]
        elif mode == "standing_upright":
            # Tall upright person (ID 28 pattern): long vertical torso, legs standing/walking
            s_torso = sh_w * 2.1
            seq[t, 0, :2] = [cx, sh_y - s_torso * 0.28]
            seq[t, 5, :2] = [cx - sh_w * 0.5, sh_y]
            seq[t, 6, :2] = [cx + sh_w * 0.5, sh_y]
            seq[t, 9, :2] = [cx - sh_w * 0.45, sh_y + s_torso * 0.7]
            seq[t, 10, :2] = [cx + sh_w * 0.45, sh_y + s_torso * 0.7]
            seq[t, 11, :2] = [cx - sh_w * 0.34, sh_y + s_torso]
            seq[t, 12, :2] = [cx + sh_w * 0.34, sh_y + s_torso]
            seq[t, 13, :2] = [cx - sh_w * 0.34, sh_y + s_torso * 1.9]
            seq[t, 14, :2] = [cx + sh_w * 0.34, sh_y + s_torso * 1.9]
        elif mode == "hair_jitter":
            # Raised left wrist fixing hair near head with oscillating jitter (> 0.035)
            jitter_x = (0.045 if t % 2 == 0 else -0.045)
            jitter_y = (0.025 if t % 2 == 0 else -0.025)
            seq[t, 7, :2] = [cx - sh_w * 0.80, sh_y - torso_h * 0.05]
            seq[t, 9, :2] = [cx - sh_w * 0.55 + jitter_x, nose_y - torso_h * 0.22 + jitter_y]
        elif mode == "two_hands_stretch":
            seq[t, 7, :2] = [cx - sh_w * 0.85, sh_y - torso_h * 0.15]
            seq[t, 8, :2] = [cx + sh_w * 0.85, sh_y - torso_h * 0.15]
            seq[t, 9, :2] = [cx - sh_w * 1.0, nose_y - torso_h * 0.30]
            seq[t, 10, :2] = [cx + sh_w * 1.0, nose_y - torso_h * 0.30]

    return seq


def test_onnx_export_and_fast_inference(tmp_path):
    onnx_file = tmp_path / "action_classifier.onnx"
    metrics = train_and_export_action_model(onnx_path=onnx_file, epochs=35, samples_per_class=280)
    assert onnx_file.exists()
    assert metrics["validation_accuracy"] >= 0.92

    clf = ActionSequenceClassifier(onnx_path=onnx_file, auto_bootstrap=False)
    clf.reload_model()
    seq = _make_full_upper_seq("calling_waiter")

    # Warmup call
    clf.predict_probabilities(seq)

    t0 = time.perf_counter()
    for _ in range(20):
        probs = clf.predict_probabilities(seq)
    avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    assert avg_ms < 5.0, f"ONNX inference too slow: {avg_ms:.2f}ms"
    assert probs["calling_waiter"] >= 0.75


def test_kinematic_gaze_and_onnx_filtering(tmp_path):
    onnx_file = tmp_path / "action_classifier.onnx"
    train_and_export_action_model(onnx_path=onnx_file, epochs=35, samples_per_class=280)
    clf = ActionSequenceClassifier(onnx_path=onnx_file)

    # 1. Steady elevated single arm with clear head spacing -> WAITER CALL
    call_eval = clf.classify_sequence(_make_full_upper_seq("calling_waiter"))
    assert call_eval.is_waiter_call is True
    assert call_eval.predicted_class == "calling_waiter"
    assert call_eval.pose_sequence is not None
    assert len(call_eval.pose_sequence) == FIXED_SEQ_LEN

    # 1b. Shoulder-high waiter call (above shoulder - 0.05*torso_h, elbow lifted) -> WAITER CALL
    sh_call_eval = clf.classify_sequence(_make_full_upper_seq("shoulder_high_call"))
    assert sh_call_eval.is_waiter_call is True
    assert sh_call_eval.predicted_class == "calling_waiter"

    # 1c. Top-down camera overhead waiter call (~0.34*sh_w from ear >= 0.25) -> WAITER CALL
    td_call_eval = clf.classify_sequence(_make_full_upper_seq("top_down_overhead"))
    assert td_call_eval.is_waiter_call is True
    assert td_call_eval.predicted_class == "calling_waiter"

    # 2. Phone to ear (dropped elbow & tight to ear) -> rejected as grooming_or_phone
    phone_eval = clf.classify_sequence(_make_full_upper_seq("phone_ear"))
    assert phone_eval.is_waiter_call is False
    assert phone_eval.predicted_class == "grooming_or_phone"

    # 3. Hair-fixing high-jitter sequence -> rejected on jitter & ONNX grooming class
    jitter_eval = clf.classify_sequence(_make_full_upper_seq("hair_jitter"))
    assert jitter_eval.is_waiter_call is False
    assert jitter_eval.wrist_jitter >= 0.035

    # 4. Two-hand stretch -> rejected as two_hands_elevated
    stretch_eval = clf.classify_sequence(_make_full_upper_seq("two_hands_stretch"))
    assert stretch_eval.is_waiter_call is False
    assert stretch_eval.two_hands_elevated is True
    assert stretch_eval.rejection_reason == "two_hands_elevated"

    # 5. Looking straight down at phone/food while arm is up -> rejected by head-gaze filter
    down_eval = clf.classify_sequence(_make_full_upper_seq("looking_down"))
    assert down_eval.is_waiter_call is False
    assert down_eval.looking_down is True
    assert down_eval.rejection_reason == "looking_down"

    # 6. Steady hair/crown grooming -> rejected by skull hair-crown cylinder exclusion
    crown_eval = clf.classify_sequence(_make_full_upper_seq("hair_crown_steady"))
    assert crown_eval.is_waiter_call is False
    assert crown_eval.predicted_class == "grooming_or_phone"

    # 7. Reaching forward horizontally to desk/laptop in top-down angle -> must NEVER trigger waiter call
    desk_reach = _make_full_upper_seq("calling_waiter")
    sh_y = float(desk_reach[0, 5, 1])
    desk_reach[:, 7, 1] = sh_y + 0.01  # elbow flat near shoulder/desk height
    desk_reach[:, 9, 0] = desk_reach[:, 5, 0] - 0.16  # far horizontally across table
    desk_reach[:, 9, 1] = sh_y - 0.005  # near shoulder height, forearm nearly horizontal
    reach_eval = clf.classify_sequence(desk_reach)
    assert reach_eval.is_waiter_call is False

    # 8. Holding a cell phone (COCO 67) near the raised wrist -> rejected immediately
    phone_box_eval = clf.classify_sequence(
        _make_full_upper_seq("shoulder_high_call"),
        phone_boxes_norm=[(0.34, 0.38, 0.41, 0.48)],
    )
    assert phone_box_eval.is_waiter_call is False
    assert phone_box_eval.rejection_reason == "holding_phone"

    # 7. Standing/walking 5th class -> classified standing_or_walking, never calls waiter
    stand_eval = clf.classify_sequence(_make_full_upper_seq("standing_upright"))
    assert stand_eval.is_waiter_call is False
    assert stand_eval.predicted_class == "standing_or_walking"

    # 8. Slow FPS (~1.4 FPS, dt=0.72s) time-normalized buffer drops stale frames > 2.5s ago
    sit_seq = _make_full_upper_seq("calling_waiter")
    sit_kps = sit_seq[0].copy()
    sit_kps[9, 1] = sit_kps[5, 1] + 0.10  # resting wrist
    call_kps = sit_seq[0].copy()
    # Feed stale resting poses at t=0.0, 0.72, 1.44, then raised waiter pose for 2.5s window
    for ts in [0.0, 0.72, 1.44]:
        clf.evaluate_track(99, sit_kps, now=ts, sequence_window_seconds=2.5)
    for ts in [4.5, 5.22, 5.94, 6.66]:
        confirmed, res = clf.evaluate_track(
            99, call_kps, now=ts, hand_raise_hold_seconds=1.5, sequence_window_seconds=2.5
        )
    assert confirmed is True
    assert res.predicted_class == "calling_waiter"

    # 9. Back-facing guest (nose/eyes occluded conf=0, ears visible): crown grooming stays rejected, clear raise passes
    back_crown = _make_full_upper_seq("hair_crown_steady")
    back_crown[:, [0, 1, 2], :] = 0.0
    assert clf.classify_sequence(back_crown).is_waiter_call is False

    back_call = _make_full_upper_seq("calling_waiter")
    back_call[:, [0, 1, 2], :] = 0.0
    back_res = clf.classify_sequence(back_call)
    assert back_res.is_waiter_call is True
    assert back_res.predicted_class == "calling_waiter"

    # Far-distance small guest (sh_w=0.04, torso_h=0.06 -> scaled phone pad ~0.015): phone 0.03 away on table doesn't block call
    far_call = _make_full_upper_seq("calling_waiter")
    far_call[:, :, :2] = 0.5 + (far_call[:, :, :2] - 0.5) * 0.33  # shrink to 1/3 size
    wx, wy = float(far_call[0, 9, 0]), float(far_call[0, 9, 1])
    # Phone sits 0.032 away (would be masked by old fixed pad=0.06, ignored by proportional pad=0.015)
    far_res = clf.classify_sequence(far_call, phone_boxes_norm=[(wx - 0.055, wy + 0.032, wx - 0.035, wy + 0.060)])
    assert far_res.is_waiter_call is True
    assert far_res.predicted_class == "calling_waiter"

    # 11. Bent open-elbow overhead waiter wave (ID 6 / Seat 5 geometry):
    # elbow flared wide upward above shoulder while wrist arches above head crest
    bent_overhead = _make_full_upper_seq("calling_waiter")
    sh_y = float(bent_overhead[0, 5, 1])
    nose_y_bo = float(bent_overhead[0, 0, 1])
    head_h_bo = 0.18 * 0.35
    bent_overhead[:, 7, :2] = [0.50 - 0.12 * 1.15, sh_y - 0.18 * 0.22]  # wide lifted elbow
    bent_overhead[:, 9, :2] = [0.50 - 0.12 * 0.25, nose_y_bo - head_h_bo * 0.96]  # arched wrist above skull crest
    bent_res = clf.classify_sequence(bent_overhead, ignore_standing_veto=True)
    assert bent_res.is_waiter_call is True
    assert bent_res.predicted_class == "calling_waiter"

    # 12. Bottom-cropped back-facing guest with hidden elbows touching near ears (ID 5 / Seat 4 geometry) -> rejected!
    cropped_back = _make_full_upper_seq("calling_waiter")
    cropped_back[:, [0, 1, 2], :] = 0.0  # facing away (nose/eyes unseen)
    cropped_back[:, [7, 8], 2] = 0.05     # elbows cropped off below frame edge (not visible)
    ear_y_cb = float(cropped_back[0, 3, 1])
    sh_y_cb = float(cropped_back[0, 5, 1])
    # Wrist touching cheek/ear slightly above ear line
    cropped_back[:, 9, :2] = [0.50 - 0.12 * 0.32, min(ear_y_cb, sh_y_cb) - 0.025]
    cropped_res = clf.classify_sequence(cropped_back, ignore_standing_veto=True)
    assert cropped_res.is_waiter_call is False

    # 13. Horizontal pen/bottle reach across desk (Alert #84 real DB geometry): wrist below nose & flat forearm -> rejected!
    pen_reach = _make_full_upper_seq("calling_waiter")
    pen_reach[:, 0, :2] = [0.295, 0.499]
    pen_reach[:, 3, :2] = [0.240, 0.493]
    pen_reach[:, 4, :2] = [0.266, 0.502]
    pen_reach[:, 5, :2] = [0.220, 0.562]
    pen_reach[:, 6, :2] = [0.260, 0.593]
    pen_reach[:, 8, :2] = [0.358, 0.597]
    pen_reach[:, 10, :2] = [0.438, 0.545]
    # Keep resting left hand clearly down at lap height so only right reaching hand is evaluated
    pen_reach[:, 7, :2] = [0.200, 0.630]
    pen_reach[:, 9, :2] = [0.240, 0.650]
    pen_res = clf.classify_sequence(pen_reach, ignore_standing_veto=True)
    assert pen_res.is_waiter_call is False
    assert pen_res.rejection_reason == "horizontal_desk_reach"

    # 14. Side/back hair-fixing with elbow flared wide out (no loophole!) -> grooming_or_phone
    hair_flared = _make_full_upper_seq("calling_waiter")
    sh_y_hf = float(hair_flared[0, 5, 1])
    nose_y_hf = float(hair_flared[0, 0, 1])
    head_h_hf = 0.18 * 0.35
    hair_flared[:, 7, :2] = [0.50 - 0.12 * 1.15, sh_y_hf - 0.18 * 0.10]  # flared wide elbow
    hair_flared[:, 9, :2] = [0.50 - 0.12 * 0.28, nose_y_hf - head_h_hf * 0.45]  # touching side hair
    hf_res = clf.classify_sequence(hair_flared, ignore_standing_veto=True)
    assert hf_res.is_waiter_call is False
    assert hf_res.predicted_class == "grooming_or_phone"

    # 15. Front-facing COCO anatomy (LEFT_SHOULDER on image right > cx, Seat 5 mirrored wave) -> calling_waiter!
    front_wave = _make_full_upper_seq("calling_waiter")
    front_wave[:, :, 0] = 1.0 - front_wave[:, :, 0]  # mirror X so left limbs sit on image-right
    fw_res = clf.classify_sequence(front_wave, head_clearance_ratio=0.28, action_confidence_threshold=0.62)
    assert fw_res.is_waiter_call is True
    assert fw_res.predicted_class == "calling_waiter"

    # 16. Natural L-bent raised arm (elbow hangs ~0.35*torso_h below shoulder while wrist shoots above nose!)
    lbent_wave = _make_full_upper_seq("calling_waiter")
    sh_y_lb = float(lbent_wave[0, 5, 1])
    nose_y_lb = float(lbent_wave[0, 0, 1])
    torso_lb = float(abs(float(lbent_wave[0, 11, 1]) - sh_y_lb))
    lbent_wave[:, 7, :2] = [0.50 - 0.12 * 1.10, sh_y_lb + 0.35 * torso_lb]  # relaxed dropped elbow
    lbent_wave[:, 9, :2] = [0.50 - 0.12 * 1.15, nose_y_lb - 0.08 * torso_lb]  # forearm straight up above nose
    lb_res = clf.classify_sequence(lbent_wave, ignore_standing_veto=True, action_confidence_threshold=0.55)
    assert lb_res.is_waiter_call is True
    assert lb_res.predicted_class == "calling_waiter"

    # 17. Side/3-4 profile ear-phone talking (narrow shoulders, elbow raised on desk, zero YOLO phone box) -> Phone, NEVER CALLING_WAITER!
    parul_phone = _make_full_upper_seq("phone_ear")
    # Simulate 3/4 rotated narrow shoulder width (~0.045) with wrist tucked inward at temple/ear and elbow high on desk
    cx_p = 0.72
    sh_y_p = 0.56
    torso_p = 0.14
    parul_phone[:, 0, :2] = [cx_p - 0.015, sh_y_p - 0.055]
    parul_phone[:, 1, :2] = [cx_p - 0.020, sh_y_p - 0.068]
    parul_phone[:, 2, :2] = [cx_p - 0.005, sh_y_p - 0.068]
    parul_phone[:, 3, :2] = [cx_p + 0.006, sh_y_p - 0.064]  # left ear facing camera
    parul_phone[:, 4, :2] = [cx_p - 0.010, sh_y_p - 0.062]
    parul_phone[:, 5, :2] = [cx_p + 0.020, sh_y_p]
    parul_phone[:, 6, :2] = [cx_p - 0.024, sh_y_p + 0.012]
    parul_phone[:, 7, :2] = [cx_p - 0.032, sh_y_p - 0.006]  # desk-propped elbow slightly above shoulder
    parul_phone[:, 9, :2] = [cx_p + 0.008, sh_y_p - 0.056]  # left wrist holding phone beside left ear/cheek
    parul_phone[:, 8, :2] = [cx_p - 0.055, sh_y_p + 0.055]
    parul_phone[:, 10, :2] = [cx_p - 0.075, sh_y_p + 0.075]
    parul_res = clf.classify_sequence(parul_phone, ignore_standing_veto=True, phone_boxes_norm=[])
    assert parul_res.is_waiter_call is False
    assert parul_res.predicted_class == "grooming_or_phone"
    assert parul_res.active_phone_use is True
    assert parul_res.rejection_reason == "phone_call_ear_posture"

    # 18. Rich multi-modal activity tags: Laptop Work, Reading/Writing (book), Eating/Drinking
    typing_seq = _make_full_upper_seq("normal_sitting")
    wx_t, wy_t = float(typing_seq[0, 9, 0]), float(typing_seq[0, 9, 1])
    laptop_res = clf.classify_sequence(
        typing_seq,
        ignore_standing_veto=True,
        laptop_boxes_norm=[(wx_t - 0.04, wy_t - 0.04, wx_t + 0.05, wy_t + 0.04)],
    )
    assert laptop_res.activity_tag == "Laptop Work"

    book_res = clf.classify_sequence(
        typing_seq,
        ignore_standing_veto=True,
        book_boxes_norm=[(wx_t - 0.04, wy_t - 0.04, wx_t + 0.05, wy_t + 0.04)],
    )
    assert book_res.activity_tag == "Reading/Writing"

    cup_res = clf.classify_sequence(
        typing_seq,
        ignore_standing_veto=True,
        dishware_boxes_norm=[(wx_t - 0.03, wy_t - 0.03, wx_t + 0.04, wy_t + 0.03)],
    )
    assert cup_res.activity_tag == "Eating/Drinking"

    # 19. Production Workstation Protection: chin/cheek rest while other hand is at laptop stays Laptop Work (never On Phone!)
    ws_chin_seq = _make_full_upper_seq("normal_sitting")
    # Left wrist resting near left ear/cheek while right wrist stays on laptop keyboard
    ws_chin_seq[:, 7, :2] = [0.50 - 0.12 * 0.72, float(ws_chin_seq[0, 5, 1]) + 0.18 * 0.25]
    ws_chin_seq[:, 9, :2] = [float(ws_chin_seq[0, 3, 0]) - 0.005, float(ws_chin_seq[0, 3, 1]) + 0.004]
    rwx, rwy = float(ws_chin_seq[0, 10, 0]), float(ws_chin_seq[0, 10, 1])
    ws_laptop = [(rwx - 0.05, rwy - 0.04, rwx + 0.05, rwy + 0.04)]
    ws_res = clf.classify_sequence(ws_chin_seq, ignore_standing_veto=True, laptop_boxes_norm=ws_laptop)
    assert ws_res.active_phone_use is False
    assert ws_res.activity_tag == "Laptop Work"

    # 20. Unified State Machine Onset Debounce: 1-frame phone flicker from Laptop Work does NOT flip to On Phone;
    # sustained >= 0.85s real phone pickup cleanly confirms On Phone!
    clf_sm = ActionSequenceClassifier(onnx_path=onnx_file)
    base_kp = typing_seq[0].copy()
    for t_ws in (10.0, 10.4):
        _, ev_ws = clf_sm.evaluate_track(55, base_kp, now=t_ws, laptop_boxes_norm=[(wx_t - 0.04, wy_t - 0.04, wx_t + 0.05, wy_t + 0.04)], ignore_standing_veto=True)
    assert ev_ws.activity_tag == "Laptop Work"
    # Single 1-frame phone glitch (conf=0.38) while at workstation -> must stay Laptop Work!
    _, ev_glitch = clf_sm.evaluate_track(
        55,
        base_kp,
        now=10.8,
        laptop_boxes_norm=[(wx_t - 0.04, wy_t - 0.04, wx_t + 0.05, wy_t + 0.04)],
        phone_boxes_norm=[(wx_t - 0.02, wy_t - 0.02, wx_t + 0.02, wy_t + 0.02)],
        phone_in_hand_confirmed=True,
        phone_in_hand_conf=0.38,
        ignore_standing_veto=True,
    )
    assert ev_glitch.activity_tag == "Laptop Work"
    assert ev_glitch.active_phone_use is False
    # Sustained real phone pickup (>= 0.85s) -> cleanly transitions to On Phone!
    for t_ph in (11.2, 11.7):
        _, ev_ph = clf_sm.evaluate_track(
            55,
            base_kp,
            now=t_ph,
            laptop_boxes_norm=[(wx_t - 0.04, wy_t - 0.04, wx_t + 0.05, wy_t + 0.04)],
            phone_boxes_norm=[(wx_t - 0.02, wy_t - 0.02, wx_t + 0.02, wy_t + 0.02)],
            phone_in_hand_confirmed=True,
            phone_in_hand_conf=0.48,
            ignore_standing_veto=True,
        )
    assert ev_ph.activity_tag == "On Phone"
    assert ev_ph.active_phone_use is True


def test_active_learning_false_alarm_retraining(tmp_path):
    onnx_file = tmp_path / "action_classifier_al.onnx"
    # Create a distinctive raised-arm pose that a waiter flags as false alarm
    hard_negative_seq = _make_full_upper_seq("calling_waiter")
    # Tilt wrist inward slightly so it's distinct from standard positive
    hard_negative_seq[:, 9, 0] = 0.42
    hard_negative_seq[:, 9, 1] = 0.29

    metrics = train_and_export_action_model(
        onnx_path=onnx_file,
        feedback_samples=[(hard_negative_seq.tolist(), "grooming_or_phone")],
        epochs=28,
        samples_per_class=200,
    )
    assert metrics["feedback_negatives"] == 1
    assert metrics["feedback_positives"] == 0
    assert metrics["validation_accuracy"] >= 0.90

    clf = ActionSequenceClassifier(onnx_path=onnx_file)
    probs = clf.predict_probabilities(hard_negative_seq)
    assert probs["grooming_or_phone"] > 0.5
