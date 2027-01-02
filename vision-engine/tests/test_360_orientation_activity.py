"""Targeted tests for 360° orientation-invariant activity recognition, OSNet gallery diversity, and VLM context."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.action_classifier import ActionSequenceClassifier, _estimate_pose_view  # noqa: E402
from app.face_attendance import BODY_REID_DIM, FaceAttendanceMatcher, _EnrolledProfile  # noqa: E402
from app.vlm_activity import build_vlm_activity_prompt  # noqa: E402


def _make_seq(frame_kps: np.ndarray, n: int = 8) -> np.ndarray:
    return np.repeat(frame_kps[None, :, :], n, axis=0)


def test_pose_view_front_side_back_detection():
    """Verify _estimate_pose_view distinguishes front, side, and back cleanly."""
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[5] = [0.42, 0.40, 0.90]
    kps[6] = [0.58, 0.40, 0.90]
    # Front view
    kps[0] = [0.50, 0.25, 0.92]
    kps[1] = [0.47, 0.22, 0.90]
    kps[2] = [0.53, 0.22, 0.90]
    kps[3] = [0.44, 0.24, 0.85]
    kps[4] = [0.56, 0.24, 0.85]
    assert _estimate_pose_view(kps) == "front"

    # Side view (nose faint + one ear hidden)
    side = kps.copy()
    side[0, 2] = 0.20
    side[4, 2] = 0.08
    assert _estimate_pose_view(side) == "side"

    # Back view (face & ears occluded)
    back = kps.copy()
    back[0:5, 2] = 0.05
    assert _estimate_pose_view(back) == "back"


def test_back_facing_person_at_laptop_classified_laptop_work():
    """Person facing 180° away centered over an open laptop with occluded wrist stays 'Laptop Work'."""
    clf = ActionSequenceClassifier()
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0:5, 2] = 0.05  # back view: face completely hidden
    kps[5] = [0.44, 0.36, 0.92]  # l_shoulder
    kps[6] = [0.56, 0.36, 0.92]  # r_shoulder
    kps[7] = [0.42, 0.50, 0.85]  # l_elbow
    kps[8] = [0.58, 0.50, 0.85]  # r_elbow
    kps[9] = [0.46, 0.52, 0.65]  # one wrist faintly visible
    kps[10] = [0.55, 0.52, 0.08] # other wrist hidden behind torso
    kps[11] = [0.45, 0.65, 0.85]
    kps[12] = [0.55, 0.65, 0.85]

    res = clf.classify_sequence(
        _make_seq(kps),
        laptop_boxes_norm=[(0.43, 0.44, 0.57, 0.56)],
        ignore_standing_veto=True,
    )
    assert res.pose_view == "back"
    assert res.at_workstation is True
    assert res.activity_tag == "Laptop Work"


def test_side_facing_person_at_monitor_classified_monitor_work():
    """Side-profile employee facing a desktop monitor stays 'Monitor Work' even with hands obscured."""
    clf = ActionSequenceClassifier()
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[0] = [0.52, 0.24, 0.18]  # faint side nose
    kps[3] = [0.46, 0.24, 0.80]  # left ear visible
    kps[4] = [0.54, 0.24, 0.05]  # right ear hidden
    kps[5] = [0.44, 0.36, 0.90]
    kps[6] = [0.54, 0.36, 0.90]
    kps[11] = [0.45, 0.64, 0.85]
    kps[12] = [0.53, 0.64, 0.85]

    res = clf.classify_sequence(
        _make_seq(kps),
        monitor_boxes_norm=[(0.56, 0.26, 0.68, 0.46)],
        ignore_standing_veto=True,
    )
    assert res.pose_view == "side"
    assert res.at_workstation is True
    assert res.activity_tag == "Monitor Work"


def test_360_body_embedding_accepts_dissimilar_back_view_and_18_slots(tmp_path):
    """Verify OSNet gallery fits 18 diverse views and accepts sim=0.25 back views from the same verified track."""
    matcher = FaceAttendanceMatcher(model_cache_dir=tmp_path)
    rng = np.random.default_rng(123)
    base_face = rng.standard_normal(512).astype(np.float32)
    base_face /= np.linalg.norm(base_face)
    front_b = np.zeros(BODY_REID_DIM, dtype=np.float32)
    front_b[0] = 1.0

    matcher._profiles[1] = _EnrolledProfile(
        employee_id=1,
        name="Sunil",
        role="employee",
        base_embeddings=base_face[None, :],
        embeddings=base_face[None, :],
        centroid=base_face,
        body_embeddings=[front_b],
    )

    # Create a back-view embedding with exact cosine sim = 0.25 (< old 0.30 cutoff, >= new 0.22 cutoff!)
    back_b = np.zeros(BODY_REID_DIM, dtype=np.float32)
    back_b[0] = 0.25
    back_b[1] = float(np.sqrt(1.0 - 0.25**2))
    matcher._record_body_embedding(1, back_b)
    assert len(matcher._profiles[1].body_embeddings) == 2

    # Fill up to 18 distinct orthogonal vectors; 19th must be ignored
    for k in range(2, 22):
        v = np.zeros(BODY_REID_DIM, dtype=np.float32)
        v[0] = 0.40
        v[k] = float(np.sqrt(1.0 - 0.40**2))
        matcher._record_body_embedding(1, v)
    assert len(matcher._profiles[1].body_embeddings) == 18


def test_vlm_prompt_injects_multimodal_360_context():
    """Verify build_vlm_activity_prompt stays UNBIASED (passes only camera_view, never biased device flags)."""
    p = build_vlm_activity_prompt(
        {
            "pose_view": "back",
            "laptop_attached": True,
            "monitor_attached": False,
            "phone_in_hand": False,
            "book_nearby": True,
        }
    )
    assert "front, side, and back" in p
    assert "camera viewing angle" in p.lower() and "back" in p
    # Must NOT poison the VLM with biased laptop_at_desk=yes / phone_box_in_hand=no hints!
    assert "laptop_at_desk=yes" not in p
    assert "phone_box_in_hand=no" not in p
