"""
Temporal Pose Sequence Action Classifier Trainer & ONNX Exporter.

Builds and exports a fast 5-class 1D-CNN + Linear sequence classifier
(`models/action_classifier.onnx`) for restaurant/office CCTV:
  0: normal_sitting
  1: grooming_or_phone
  2: stretching
  3: calling_waiter
  4: standing_or_walking

Privacy guarantee: trains strictly on anonymized [T, 17, 3] COCO keypoint
trajectories (synthetic kinematic priors + anonymized Waiter feedback tensors).
Zero video or image data ever touches disk.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("vision-engine.train_action_model")

ACTION_CLASSES: list[str] = [
    "normal_sitting",
    "grooming_or_phone",
    "stretching",
    "calling_waiter",
    "standing_or_walking",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ACTION_CLASSES)}

FIXED_SEQ_LEN: int = 10
# 15 keypoints: head (0-4), shoulders/elbows/wrists (5-10), hips/knees (11-14)
TRACKED_KEYPOINT_INDICES: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
# 15*2 rel_pos + 15*2 velocities + 8 engineered kinematic ratios
FEATURES_PER_FRAME: int = 68


def resolve_default_onnx_path() -> Path:
    """Resolve the shared `models/action_classifier.onnx` path across services."""
    env_override = os.getenv("ACTION_MODEL_PATH")
    if env_override:
        return Path(env_override).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "models" / "action_classifier.onnx"


def resample_pose_sequence(pose_seq: np.ndarray, target_len: int = FIXED_SEQ_LEN) -> np.ndarray:
    """Pad or uniformly resample a [T, 17, 3] keypoint tensor to [target_len, 17, 3]."""
    arr = np.asarray(pose_seq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 13 or arr.shape[2] < 2:
        raise ValueError(f"Expected shape [T, 17, 2|3], got {arr.shape}")
    if arr.shape[2] == 2:
        confs = np.ones((arr.shape[0], arr.shape[1], 1), dtype=np.float32)
        arr = np.concatenate([arr, confs], axis=2)

    t_len = arr.shape[0]
    if t_len == 0:
        return np.zeros((target_len, 17, 3), dtype=np.float32)
    if t_len == target_len:
        return arr.copy()
    if t_len < target_len:
        pad_count = target_len - t_len
        pad = np.repeat(arr[:1], pad_count, axis=0)
        return np.concatenate([pad, arr], axis=0)
    indices = np.linspace(0, t_len - 1, target_len).round().astype(int)
    return arr[indices]


def extract_sequence_features(pose_seq: np.ndarray | Sequence) -> np.ndarray:
    """
    Convert a [T, 17, 3] normalized keypoint trajectory into a scale- and
    translation-invariant [FIXED_SEQ_LEN, 68] feature matrix.
    """
    seq = resample_pose_sequence(np.asarray(pose_seq, dtype=np.float32), FIXED_SEQ_LEN)

    mid_shoulders = (seq[:, 5, :2] + seq[:, 6, :2]) * 0.5
    anchor = np.mean(mid_shoulders, axis=0)

    sh_widths = np.linalg.norm(seq[:, 5, :2] - seq[:, 6, :2], axis=1)
    sh_w = float(np.clip(np.median(sh_widths), 0.015, 0.8))

    hips_mid = (seq[:, 11, :2] + seq[:, 12, :2]) * 0.5
    hip_confs = np.minimum(seq[:, 11, 2], seq[:, 12, 2])
    valid_hips = hip_confs > 0.25
    if np.any(valid_hips):
        torso_h = float(np.median(np.abs(hips_mid[valid_hips, 1] - mid_shoulders[valid_hips, 1])))
        torso_h = float(np.clip(torso_h, sh_w * 0.65, 0.9))
    else:
        torso_h = sh_w * 1.4

    scale = float(max(sh_w, torso_h * 0.58, 0.025))

    tracked = seq[:, TRACKED_KEYPOINT_INDICES, :2]  # [T, 15, 2]
    tracked_conf = seq[:, TRACKED_KEYPOINT_INDICES, 2:3]  # [T, 15, 1]
    tracked_valid = (tracked_conf >= 0.15).astype(np.float32)

    # Canonicalize horizontal X sign relative to own shoulders so front-facing & back-facing cameras
    # produce identical X feature signs (LEFT limbs stay rel_x <= 0, RIGHT limbs stay rel_x >= 0)
    sh_ok = (seq[:, 5, 2] >= 0.15) & (seq[:, 6, 2] >= 0.15)
    canon_sign_x = 1.0
    if np.any(sh_ok) and float(np.median(seq[sh_ok, 5, 0] - seq[sh_ok, 6, 0])) > 0.0:
        canon_sign_x = -1.0

    rel_pos = ((tracked - anchor[None, None, :]) / scale) * tracked_valid
    rel_pos[:, :, 0] *= canon_sign_x
    rel_pos = np.clip(rel_pos, -5.0, 5.0)

    vel = np.zeros_like(rel_pos)
    vel[1:] = (rel_pos[1:] - rel_pos[:-1]) * tracked_valid[1:] * tracked_valid[:-1]
    vel = np.clip(vel, -3.0, 3.0)

    # Engineered kinematic cues (8 per frame):
    # 0,1: left/right wrist elevation above own shoulder
    lw_above_sh = np.where(
        (seq[:, 9, 2] >= 0.15) & (seq[:, 5, 2] >= 0.15),
        (seq[:, 5, 1] - seq[:, 9, 1]) / max(torso_h, 0.02),
        -1.0,
    )
    rw_above_sh = np.where(
        (seq[:, 10, 2] >= 0.15) & (seq[:, 6, 2] >= 0.15),
        (seq[:, 6, 1] - seq[:, 10, 1]) / max(torso_h, 0.02),
        -1.0,
    )

    # 2,3: left/right wrist distance from full skull/hair-crown cylinder (supports back-facing occluded nose)
    head_h_est = np.full((FIXED_SEQ_LEN,), max(torso_h * 0.35, scale * 0.45, 0.025), dtype=np.float32)
    head_kps = seq[:, :5, :2]
    head_mask = (seq[:, :5, 2:3] >= 0.15).astype(np.float32)
    head_count = np.maximum(np.sum(head_mask, axis=1), 1.0)
    head_anchor = np.sum(head_kps * head_mask, axis=1) / head_count
    nose_ok = seq[:, 0, 2:3] >= 0.15
    ref_xy = np.where(nose_ok, seq[:, 0, :2], head_anchor)
    crown_xy = np.stack([ref_xy[:, 0], ref_xy[:, 1] - 0.85 * head_h_est], axis=1)
    crown_valid = np.any(seq[:, :5, 2] >= 0.15, axis=1, keepdims=True)
    # Combine [nose(0), l_ear(3), r_ear(4)] + crown_xy
    face_pts = seq[:, [0, 3, 4], :2]
    face_valid = seq[:, [0, 3, 4], 2] >= 0.15
    skull_pts = np.concatenate([face_pts, crown_xy[:, None, :]], axis=1)  # [T, 4, 2]
    skull_valid = np.concatenate([face_valid, crown_valid], axis=1)  # [T, 4]

    lw_dists = np.linalg.norm(skull_pts - seq[:, 9:10, :2], axis=2) / scale
    rw_dists = np.linalg.norm(skull_pts - seq[:, 10:11, :2], axis=2) / scale
    lw_dists = np.where(skull_valid, lw_dists, 9.9)
    rw_dists = np.where(skull_valid, rw_dists, 9.9)
    lw_head_dist = np.where(
        (seq[:, 9, 2] >= 0.15) & np.any(skull_valid, axis=1), np.min(lw_dists, axis=1), 0.0
    )
    rw_head_dist = np.where(
        (seq[:, 10, 2] >= 0.15) & np.any(skull_valid, axis=1), np.min(rw_dists, axis=1), 0.0
    )

    # 4,5: left/right elbow lift relative to shoulder
    le_above_sh = np.where(
        (seq[:, 7, 2] >= 0.15) & (seq[:, 5, 2] >= 0.15),
        (seq[:, 5, 1] - seq[:, 7, 1]) / max(torso_h, 0.02),
        -0.5,
    )
    re_above_sh = np.where(
        (seq[:, 8, 2] >= 0.15) & (seq[:, 6, 2] >= 0.15),
        (seq[:, 6, 1] - seq[:, 8, 1]) / max(torso_h, 0.02),
        -0.5,
    )

    # 6,7: hip-to-knee extension ratio + torso-to-shoulder upright elongation ratio
    knees_mid_y = (seq[:, 13, 1] + seq[:, 14, 1]) * 0.5
    knee_valid = (seq[:, 13, 2] >= 0.15) & (seq[:, 14, 2] >= 0.15)
    hip_knee_ratio = np.where(
        valid_hips & knee_valid,
        (knees_mid_y - hips_mid[:, 1]) / max(torso_h, 0.02),
        -0.2,
    )
    torso_sh_ratio = np.full((FIXED_SEQ_LEN,), torso_h / scale, dtype=np.float32)

    cues = np.stack(
        [
            np.clip(lw_above_sh, -3.0, 3.0),
            np.clip(rw_above_sh, -3.0, 3.0),
            np.clip(lw_head_dist, 0.0, 5.0),
            np.clip(rw_head_dist, 0.0, 5.0),
            np.clip(le_above_sh, -3.0, 3.0),
            np.clip(re_above_sh, -3.0, 3.0),
            np.clip(hip_knee_ratio, -1.0, 3.0),
            np.clip(torso_sh_ratio, 0.0, 5.0),
        ],
        axis=1,
    )

    feats = np.concatenate(
        [
            rel_pos.reshape(FIXED_SEQ_LEN, -1),
            vel.reshape(FIXED_SEQ_LEN, -1),
            cues,
        ],
        axis=1,
    ).astype(np.float32)
    return feats


class ActionSequenceNet(nn.Module):
    """Fast 1D-CNN + Linear temporal sequence classifier (<1ms ONNX inference)."""

    def __init__(
        self,
        in_features: int = FEATURES_PER_FRAME,
        num_classes: int = len(ACTION_CLASSES),
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 40, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(40, 40, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        # Combine temporal mean-pool (40) + final frame state (40) -> 80
        self.fc1 = nn.Linear(80, 40)
        self.fc2 = nn.Linear(40, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = self.relu(self.conv1(h))
        h = self.relu(self.conv2(h))
        pooled = h.mean(dim=2)
        last_step = h[:, :, -1]
        combined = torch.cat([pooled, last_step], dim=1)
        out = self.relu(self.fc1(combined))
        return self.fc2(out)


def _base_seated_skeleton(rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """Build a baseline seated 17x3 skeleton centered randomly in normalized frame."""
    cx = float(rng.uniform(0.20, 0.80))
    cy = float(rng.uniform(0.32, 0.72))
    side_profile = rng.random() < 0.35
    if side_profile:
        # 45-75 deg angled camera: foreshortened 2D shoulder span while torso height stays normal
        sh_w = float(rng.uniform(0.022, 0.055))
        torso_h = float(rng.uniform(0.11, 0.21))
    else:
        sh_w = float(rng.uniform(0.055, 0.16))
        aspect = float(rng.uniform(0.55, 1.65))
        torso_h = sh_w * float(rng.uniform(0.85, 1.45)) * aspect
    eff_w = max(sh_w, torso_h * 0.55)
    head_h = torso_h * 0.35

    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = 0.92

    head_lift = float(rng.uniform(0.20, 0.36))
    sh_y = cy - torso_h * 0.35
    # Add realistic ceiling-camera perspective roll/tilt so seated guests don't collapse to standing
    sh_tilt = float(rng.uniform(-0.28, 0.28)) * max(sh_w, 0.03)
    kp[0, :2] = [cx + sh_tilt * 0.25, sh_y - torso_h * head_lift]
    kp[1, :2] = [cx + sh_tilt * 0.20 - sh_w * 0.14, kp[0, 1] - head_h * 0.16]
    kp[2, :2] = [cx + sh_tilt * 0.20 + sh_w * 0.14, kp[0, 1] - head_h * 0.16]
    kp[3, :2] = [cx + sh_tilt * 0.15 - sh_w * 0.28, kp[0, 1] - head_h * 0.04]
    kp[4, :2] = [cx + sh_tilt * 0.15 + sh_w * 0.28, kp[0, 1] - head_h * 0.04]

    kp[5, :2] = [cx - sh_w * 0.5, sh_y - sh_tilt * 0.5]
    kp[6, :2] = [cx + sh_w * 0.5, sh_y + sh_tilt * 0.5]

    kp[7, :2] = [cx - eff_w * 0.58, sh_y + torso_h * 0.45]
    kp[8, :2] = [cx + eff_w * 0.58, sh_y + torso_h * 0.45]
    kp[9, :2] = [cx - eff_w * 0.42, sh_y + torso_h * 0.65]
    kp[10, :2] = [cx + eff_w * 0.42, sh_y + torso_h * 0.65]

    hip_y = sh_y + torso_h
    kp[11, :2] = [cx - sh_w * 0.35, hip_y]
    kp[12, :2] = [cx + sh_w * 0.35, hip_y]
    if side_profile:
        # Side/angled sitting: thigh projects horizontally forward toward desk
        dir_x = -1.0 if rng.random() < 0.5 else 1.0
        dx_k = dir_x * torso_h * float(rng.uniform(0.28, 0.62))
        dy_k = torso_h * float(rng.uniform(0.15, 0.55))
        kp[13, :2] = [kp[11, 0] + dx_k, hip_y + dy_k]
        kp[14, :2] = [kp[12, 0] + dx_k, hip_y + dy_k]
    elif rng.random() < 0.35:
        # Front/beanbag seated facing ceiling camera: knees extend forward-downward below compact torso
        out_x = float(rng.uniform(0.08, 0.30)) * torso_h
        dy_k = torso_h * float(rng.uniform(0.04, 0.85))
        kp[13, :2] = [kp[11, 0] - out_x, hip_y + dy_k]
        kp[14, :2] = [kp[12, 0] + out_x, hip_y + dy_k]
    else:
        kp[13, :2] = [cx - sh_w * 0.38, hip_y + torso_h * float(rng.uniform(0.04, 0.42))]
        kp[14, :2] = [cx + sh_w * 0.38, hip_y + torso_h * float(rng.uniform(0.04, 0.42))]
    kp[15, :2] = [kp[13, 0], kp[13, 1] + torso_h * 0.55]
    kp[16, :2] = [kp[14, 0], kp[14, 1] + torso_h * 0.55]

    return kp, max(sh_w, eff_w * 0.75), torso_h


def generate_synthetic_dataset(
    samples_per_class: int = 340,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic 10-frame trajectories across 5 restaurant/office action classes."""
    rng = np.random.default_rng(seed)
    sequences: list[np.ndarray] = []
    labels: list[int] = []

    for cls_idx in range(len(ACTION_CLASSES)):
        for _ in range(samples_per_class):
            base, sh_w, torso_h = _base_seated_skeleton(rng)
            seq = np.repeat(base[None, :, :], FIXED_SEQ_LEN, axis=0)
            head_h = torso_h * 0.35

            if cls_idx == 0:  # normal_sitting (typing, eating, phone in lap, horizontal desk reach for pen/bottle)
                looking_down = rng.random() < 0.45
                if looking_down:
                    seq[:, 0, 1] += head_h * float(rng.uniform(0.32, 0.55))
                side = -1 if rng.random() < 0.5 else 1
                w_idx = 9 if side == -1 else 10
                e_idx = 7 if side == -1 else 8
                sh_i = 5 if side == -1 else 6
                act_scale = float(max(sh_w, torso_h * 0.50, 0.03))
                sub_norm = rng.choice(["typing", "eating", "desk_reach"], p=[0.40, 0.30, 0.30])
                for t in range(FIXED_SEQ_LEN):
                    if sub_norm == "eating":
                        phase = np.sin(t * 0.7)
                        seq[t, w_idx, 0] = base[0, 0] + side * sh_w * 0.15
                        raw_eat_y = seq[t, 0, 1] + torso_h * (0.20 + 0.08 * phase)
                        seq[t, w_idx, 1] = max(base[5, 1] - torso_h * 0.08, min(base[5, 1] + torso_h * 0.08, raw_eat_y))
                        seq[t, e_idx, 1] = base[5, 1] + torso_h * 0.30
                    elif sub_norm == "desk_reach":
                        # Reaching horizontally/forward across table for a pen/mouse (elbow below shoulder, table-height wrist)
                        ramp = min(1.0, (t + 1) / float(rng.integers(2, 5)))
                        reach_ex = base[sh_i, 0] + side * act_scale * float(rng.uniform(0.75, 1.35))
                        reach_ey = base[sh_i, 1] + torso_h * float(rng.uniform(0.12, 0.30))
                        reach_wx = reach_ex + side * act_scale * float(rng.uniform(1.05, 1.65))
                        reach_wy = max(
                            base[sh_i, 1] + torso_h * 0.02,
                            reach_ey - torso_h * float(rng.uniform(-0.06, 0.06)),
                        )
                        seq[t, e_idx, 0] = base[e_idx, 0] * (1 - ramp) + reach_ex * ramp
                        seq[t, e_idx, 1] = base[e_idx, 1] * (1 - ramp) + reach_ey * ramp
                        seq[t, w_idx, 0] = base[w_idx, 0] * (1 - ramp) + reach_wx * ramp
                        seq[t, w_idx, 1] = base[w_idx, 1] * (1 - ramp) + reach_wy * ramp
                    else:
                        seq[t, w_idx, 0] += float(rng.normal(0, sh_w * 0.04))
                        seq[t, w_idx, 1] += float(rng.normal(0, torso_h * 0.03))
                    seq[t, :, :2] += rng.normal(0, 0.002, size=(17, 2))
                if rng.random() < 0.25:
                    # Table occludes knees while clearly leaning/typing
                    seq[:, [13, 14, 15, 16], :] = 0.0

            elif cls_idx == 1:  # grooming_or_phone (phone ear, hair jitter, hair-crown/side-hair touch, face rub)
                side = -1 if rng.random() < 0.5 else 1
                w_idx = 9 if side == -1 else 10
                e_idx = 7 if side == -1 else 8
                ear_idx = 3 if side == -1 else 4
                submode = rng.choice(
                    ["hair_jitter", "hair_crown_steady", "hair_side_flared", "phone_ear", "face_rub"],
                    p=[0.18, 0.18, 0.16, 0.34, 0.14],
                )

                if submode == "phone_ear":
                    # Cover frontal, 3/4, and side-profile ear/temple/cheek phone calls (elbow on desk or hanging)
                    if rng.random() < 0.55:
                        seq[:, 0, 1] += head_h * float(rng.uniform(0.04, 0.36))
                    target_x = base[ear_idx, 0] + side * sh_w * float(rng.uniform(-0.16, 0.28))
                    target_y = base[ear_idx, 1] + torso_h * float(rng.uniform(-0.08, 0.16))
                    seq[:, e_idx, 0] = base[5 if side == -1 else 6, 0] + side * sh_w * float(rng.uniform(0.32, 0.92))
                    seq[:, e_idx, 1] = base[5 if side == -1 else 6, 1] + torso_h * float(rng.uniform(-0.02, 0.42))
                    for t in range(FIXED_SEQ_LEN):
                        seq[t, w_idx, 0] = target_x + float(rng.normal(0, 0.005))
                        seq[t, w_idx, 1] = target_y + float(rng.normal(0, 0.005))
                elif submode == "hair_crown_steady":
                    # Hand rests directly INSIDE top/back skull hair-crown fixing bun/hair
                    target_x = base[0, 0] + float(rng.uniform(-0.20, 0.20)) * sh_w
                    target_y = base[0, 1] - head_h * float(rng.uniform(0.28, 0.72))
                    seq[:, e_idx, 0] = base[5 if side == -1 else 6, 0] + side * sh_w * 0.55
                    seq[:, e_idx, 1] = base[5, 1] - torso_h * 0.02
                    for t in range(FIXED_SEQ_LEN):
                        seq[t, w_idx, 0] = target_x + float(rng.normal(0, 0.008))
                        seq[t, w_idx, 1] = target_y + float(rng.normal(0, 0.008))
                elif submode == "hair_side_flared":
                    # Fixing side/back of hair with elbow flared wide out above shoulder
                    target_x = base[0, 0] + side * sh_w * float(rng.uniform(0.08, 0.28))
                    target_y = base[0, 1] - head_h * float(rng.uniform(0.05, 0.65))
                    seq[:, e_idx, 0] = base[5 if side == -1 else 6, 0] + side * sh_w * float(rng.uniform(0.55, 0.95))
                    seq[:, e_idx, 1] = base[5, 1] - torso_h * float(rng.uniform(0.02, 0.20))
                    for t in range(FIXED_SEQ_LEN):
                        seq[t, w_idx, 0] = target_x + float(rng.normal(0, 0.010))
                        seq[t, w_idx, 1] = target_y + float(rng.normal(0, 0.010))
                elif submode == "hair_jitter":
                    target_x = base[ear_idx, 0] + side * sh_w * float(rng.uniform(-0.1, 0.25))
                    target_y = base[0, 1] - head_h * float(rng.uniform(0.1, 0.8))
                    seq[:, e_idx, 0] = base[5 if side == -1 else 6, 0] + side * sh_w * 0.65
                    seq[:, e_idx, 1] = base[5, 1] - torso_h * 0.03
                    for t in range(FIXED_SEQ_LEN):
                        seq[t, w_idx, 0] = target_x + float(rng.normal(0, 0.042))
                        seq[t, w_idx, 1] = target_y + float(rng.normal(0, 0.042))
                else:  # face_rub / chin / glasses
                    seq[:, e_idx, 1] = base[5, 1] + torso_h * float(rng.uniform(0.16, 0.35))
                    for t in range(FIXED_SEQ_LEN):
                        seq[t, w_idx, 0] = base[0, 0] + side * sh_w * 0.08 + float(rng.normal(0, 0.015))
                        seq[t, w_idx, 1] = base[0, 1] + torso_h * 0.04 + float(rng.normal(0, 0.015))

            elif cls_idx == 2:  # stretching
                stretch_mode = rng.choice(["both_up", "behind_head"])
                for t in range(FIXED_SEQ_LEN):
                    ramp = min(1.0, (t + 1) / float(rng.integers(2, 5)))
                    if stretch_mode == "both_up":
                        for w_i, e_i, s in [(9, 7, -1), (10, 8, 1)]:
                            target_wx = base[5 if s == -1 else 6, 0] + s * sh_w * float(rng.uniform(0.15, 0.7))
                            target_wy = base[0, 1] - torso_h * float(rng.uniform(0.12, 0.45))
                            seq[t, w_i, 0] = base[w_i, 0] * (1 - ramp) + target_wx * ramp
                            seq[t, w_i, 1] = base[w_i, 1] * (1 - ramp) + target_wy * ramp
                            seq[t, e_i, 1] = base[5, 1] - torso_h * 0.10 * ramp
                    else:
                        for w_i, e_i, s in [(9, 7, -1), (10, 8, 1)]:
                            seq[t, w_i, 0] = base[3 if s == -1 else 4, 0] + s * sh_w * 0.12
                            seq[t, w_i, 1] = base[0, 1] - torso_h * 0.12
                            seq[t, e_i, 0] = base[5 if s == -1 else 6, 0] + s * sh_w * 0.75
                            seq[t, e_i, 1] = base[5, 1] - torso_h * 0.15
                    seq[t, :, :2] += rng.normal(0, 0.005, size=(17, 2))

            elif cls_idx == 3:  # calling_waiter (shoulder-high, angled, or overhead away from skull crown)
                side = -1 if rng.random() < 0.5 else 1
                w_idx = 9 if side == -1 else 10
                e_idx = 7 if side == -1 else 8
                sh_idx = 5 if side == -1 else 6
                pattern = rng.choice(["already_up", "gradual_rise", "mid_buffer_rise"], p=[0.50, 0.25, 0.25])
                rise_frames = int(rng.integers(2, 4))
                step_start = int(rng.integers(1, 9))

                arm_style = rng.choice(
                    ["shoulder_high", "top_down", "bent_overhead", "classic_high"],
                    p=[0.38, 0.24, 0.24, 0.14],
                )
                act_sh_w = float(np.linalg.norm(base[5, :2] - base[6, :2]))
                call_scale = float(max(act_sh_w, torso_h * 0.52, 0.03))

                if arm_style == "bent_overhead":
                    # Elbow lifted wide & above shoulder; wrist arches clearly outside head OR high above skull crest
                    target_ex = base[sh_idx, 0] + side * call_scale * float(rng.uniform(0.48, 0.90))
                    target_ey = base[sh_idx, 1] - torso_h * float(rng.uniform(0.08, 0.28))
                    if rng.random() < 0.5:
                        target_wx = base[0, 0] + side * call_scale * float(rng.uniform(0.50, 0.90))
                        target_wy = min(base[0, 1], base[sh_idx, 1]) - torso_h * float(rng.uniform(0.20, 0.55))
                    else:
                        target_wx = base[0, 0] + side * call_scale * float(rng.uniform(-0.15, 0.35))
                        target_wy = base[0, 1] - head_h * float(rng.uniform(0.88, 1.35))
                elif arm_style == "top_down":
                    # Top-down / compact camera: clear of head (>= 0.45 * scale) with upright lifted elbow
                    target_ex = base[sh_idx, 0] + side * call_scale * float(rng.uniform(0.28, 0.65))
                    target_wx = base[0, 0] + side * call_scale * float(rng.uniform(0.45, 0.88))
                    target_wy = min(base[0, 1], base[sh_idx, 1]) - torso_h * float(rng.uniform(0.14, 0.60))
                    target_ey = base[sh_idx, 1] - torso_h * float(rng.uniform(-0.06, 0.22))
                elif arm_style == "shoulder_high":
                    # Explicitly covers nose-to-shoulder-high calls (`sh_y - 0.14*torso_h` up to `nose_y`)
                    sh_low_y = base[sh_idx, 1] - torso_h * 0.14
                    sh_high_y = min(base[0, 1] - torso_h * 0.02, sh_low_y - 0.01)
                    target_ex = base[0, 0] + side * call_scale * float(rng.uniform(0.14, 0.58))
                    target_wx = base[0, 0] + side * call_scale * float(rng.uniform(0.30, 0.95))
                    target_wy = float(rng.uniform(sh_high_y, sh_low_y))
                    target_ey = base[sh_idx, 1] - torso_h * float(rng.uniform(-0.02, 0.16))
                else:
                    target_ex = base[sh_idx, 0] + side * call_scale * float(rng.uniform(0.28, 0.70))
                    target_wx = base[0, 0] + side * call_scale * float(rng.uniform(0.60, 1.35))
                    target_wy = min(base[0, 1], base[sh_idx, 1]) - torso_h * float(rng.uniform(0.18, 0.65))
                    target_ey = base[sh_idx, 1] - torso_h * float(rng.uniform(-0.08, 0.24))

                for t in range(FIXED_SEQ_LEN):
                    if pattern == "already_up":
                        alpha = 1.0
                    elif pattern == "mid_buffer_rise":
                        alpha = 1.0 if t >= step_start else 0.0
                    else:
                        alpha = min(1.0, (t + 1) / float(rise_frames))
                    seq[t, w_idx, 0] = base[w_idx, 0] * (1 - alpha) + target_wx * alpha
                    seq[t, w_idx, 1] = base[w_idx, 1] * (1 - alpha) + target_wy * alpha
                    seq[t, e_idx, 0] = base[e_idx, 0] * (1 - alpha) + target_ex * alpha
                    seq[t, e_idx, 1] = base[e_idx, 1] * (1 - alpha) + target_ey * alpha
                    seq[t, :, :2] += rng.normal(0, 0.0025, size=(17, 2))

            else:  # standing_or_walking (full upright posture or table-occluded standing/walking)
                stand_sh_w = float(rng.uniform(0.03, 0.14))
                # Upright standing torso is noticeably elongated vertically relative to shoulder width
                stand_torso = stand_sh_w * float(rng.uniform(1.85, 2.75))
                stand_sh_y = float(rng.uniform(0.14, 0.42))
                stand_cx = float(rng.uniform(0.18, 0.82))
                walk_vx = float(rng.uniform(-0.025, 0.025)) if rng.random() < 0.6 else 0.0
                walk_vy = float(rng.uniform(-0.012, 0.012)) if abs(walk_vx) > 0.0 else 0.0

                for t in range(FIXED_SEQ_LEN):
                    cx_t = stand_cx + walk_vx * (t - FIXED_SEQ_LEN * 0.5)
                    sy_t = stand_sh_y + walk_vy * (t - FIXED_SEQ_LEN * 0.5)
                    seq[t, 0, :2] = [cx_t, sy_t - stand_torso * 0.28]
                    seq[t, 1, :2] = [cx_t - stand_sh_w * 0.14, seq[t, 0, 1] - stand_torso * 0.05]
                    seq[t, 2, :2] = [cx_t + stand_sh_w * 0.14, seq[t, 0, 1] - stand_torso * 0.05]
                    seq[t, 3, :2] = [cx_t - stand_sh_w * 0.28, seq[t, 0, 1] - stand_torso * 0.01]
                    seq[t, 4, :2] = [cx_t + stand_sh_w * 0.28, seq[t, 0, 1] - stand_torso * 0.01]
                    seq[t, 5, :2] = [cx_t - stand_sh_w * 0.5, sy_t]
                    seq[t, 6, :2] = [cx_t + stand_sh_w * 0.5, sy_t]
                    seq[t, 7, :2] = [cx_t - stand_sh_w * 0.58, sy_t + stand_torso * 0.45]
                    seq[t, 8, :2] = [cx_t + stand_sh_w * 0.58, sy_t + stand_torso * 0.45]
                    seq[t, 9, :2] = [cx_t - stand_sh_w * 0.45, sy_t + stand_torso * 0.72]
                    seq[t, 10, :2] = [cx_t + stand_sh_w * 0.45, sy_t + stand_torso * 0.72]
                    hip_y_t = sy_t + stand_torso
                    seq[t, 11, :2] = [cx_t - stand_sh_w * 0.34, hip_y_t]
                    seq[t, 12, :2] = [cx_t + stand_sh_w * 0.34, hip_y_t]
                    # Extended standing knees
                    seq[t, 13, :2] = [cx_t - stand_sh_w * 0.34, hip_y_t + stand_torso * float(rng.uniform(0.75, 1.15))]
                    seq[t, 14, :2] = [cx_t + stand_sh_w * 0.34, hip_y_t + stand_torso * float(rng.uniform(0.75, 1.15))]
                    seq[t, 15, :2] = [cx_t - stand_sh_w * 0.34, hip_y_t + stand_torso * 1.65]
                    seq[t, 16, :2] = [cx_t + stand_sh_w * 0.34, hip_y_t + stand_torso * 1.65]
                    seq[t, :, 2] = 0.92
                    seq[t, :, :2] += rng.normal(0, 0.002, size=(17, 2))

                if rng.random() < 0.25 and (abs(walk_vx) > 0.005 or (stand_sh_w >= 0.07 and stand_torso >= 1.9 * stand_sh_w)):
                    # Simulate walking/tall table-occluded standing legs without overlapping stationary side-profile seated
                    seq[:, [13, 14, 15, 16], :] = 0.0
                if rng.random() < 0.60:
                    # Standing walk motion or extended calf anchors (distinguishes upright standing from front beanbag)
                    seq[:, [15, 16], 1] = hip_y_t + stand_torso * 1.75

            if cls_idx != 4 and rng.random() < 0.20:
                seq[:, [1, 2, 3, 4], :] = 0.0
            elif cls_idx != 4 and rng.random() < 0.15:
                # Back-facing seated guest: face landmarks (nose/eyes) hidden while ears/shoulders remain
                seq[:, [0, 1, 2], :] = 0.0
            if cls_idx != 4 and rng.random() < 0.15:
                seq[:, [7, 8], :] = 0.0
            # Include both front-facing (LEFT_SH on image right) & back-facing (LEFT_SH on image left) COCO anatomy
            if rng.random() < 0.50:
                seq[:, :, 0] = 1.0 - seq[:, :, 0]
            seq[:, :, :2] = np.clip(seq[:, :, :2], 0.0, 1.0)
            sequences.append(extract_sequence_features(seq))
            labels.append(cls_idx)

    return np.stack(sequences, axis=0), np.asarray(labels, dtype=np.int64)


def train_and_export_action_model(
    onnx_path: Optional[Path | str] = None,
    feedback_samples: Optional[Iterable[tuple[Sequence, str]]] = None,
    epochs: int = 52,
    samples_per_class: int = 480,
    seed: int = 42,
) -> dict:
    """
    Train 5-class `ActionSequenceNet` on kinematic priors + anonymized waiter
    feedback samples and export it to ONNX. Returns metrics dict.
    """
    out_path = Path(onnx_path) if onnx_path is not None else resolve_default_onnx_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    X_syn, y_syn = generate_synthetic_dataset(samples_per_class=samples_per_class, seed=seed)

    fb_pos = 0
    fb_neg = 0
    fb_feats: list[np.ndarray] = []
    fb_labels: list[int] = []
    rng = np.random.default_rng(seed + 7)

    if feedback_samples:
        for seq_raw, label_name in feedback_samples:
            if label_name not in CLASS_TO_IDX or seq_raw is None:
                continue
            try:
                arr = resample_pose_sequence(np.asarray(seq_raw, dtype=np.float32), FIXED_SEQ_LEN)
            except Exception:
                continue
            cls_idx = CLASS_TO_IDX[label_name]
            if label_name == "calling_waiter":
                fb_pos += 1
            else:
                fb_neg += 1

            for rep in range(12):
                aug = arr.copy()
                if rep > 0:
                    aug[:, :, :2] = np.clip(
                        aug[:, :, :2] + rng.normal(0, 0.003, size=aug[:, :, :2].shape),
                        0.0,
                        1.0,
                    )
                fb_feats.append(extract_sequence_features(aug))
                fb_labels.append(cls_idx)

    if fb_feats:
        X_all = np.concatenate([X_syn, np.stack(fb_feats, axis=0)], axis=0)
        y_all = np.concatenate([y_syn, np.asarray(fb_labels, dtype=np.int64)], axis=0)
    else:
        X_all = X_syn
        y_all = y_syn

    perm = rng.permutation(len(X_all))
    X_all = X_all[perm]
    y_all = y_all[perm]
    split = int(len(X_all) * 0.85)

    X_train = torch.from_numpy(X_all[:split])
    y_train = torch.from_numpy(y_all[:split])
    X_val = torch.from_numpy(X_all[split:])
    y_val = torch.from_numpy(y_all[split:])

    model = ActionSequenceNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=4.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    batch_size = 32
    model.train()
    for _epoch in range(epochs):
        b_perm = torch.randperm(X_train.shape[0])
        for start in range(0, X_train.shape[0], batch_size):
            idx = b_perm[start : start + batch_size]
            logits = model(X_train[idx])
            loss = criterion(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val).argmax(dim=1)
        val_acc = float((val_preds == y_val).float().mean().item())

    dummy_input = torch.zeros(1, FIXED_SEQ_LEN, FEATURES_PER_FRAME, dtype=torch.float32)
    export_kwargs = {
        "export_params": True,
        "opset_version": 14,
        "do_constant_folding": True,
        "input_names": ["pose_features"],
        "output_names": ["class_logits"],
        "dynamic_axes": {"pose_features": {0: "batch"}, "class_logits": {0: "batch"}},
    }
    try:
        torch.onnx.export(model, dummy_input, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(out_path), **export_kwargs)

    logger.info(
        "Exported 5-class action classifier ONNX to %s (samples=%d, val_acc=%.3f, fb_pos=%d, fb_neg=%d)",
        out_path,
        len(X_all),
        val_acc,
        fb_pos,
        fb_neg,
    )
    return {
        "trained_samples": int(len(X_all)),
        "feedback_positives": int(fb_pos),
        "feedback_negatives": int(fb_neg),
        "validation_accuracy": round(val_acc, 4),
        "onnx_path": str(out_path),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    metrics = train_and_export_action_model()
    print(metrics)
