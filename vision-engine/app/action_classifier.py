"""
3-Layer Industrial Action Recognition Classifier:
  - Layer 1: Time-Normalized Kinematics (wrist stability jitter, single-arm check,
             full skull/hair-crown cylinder exclusion, shoulder-to-wrist outward
             extension vector, elbow-lift phone guard) & Head-Gaze Pitch Filter.
  - Layer 2: Lightweight 5-Class ONNX Temporal Pose Classifier (`action_classifier.onnx`)
             running via `onnxruntime` on time-windowed 2.5s trajectories:
             [normal_sitting, grooming_or_phone, stretching, calling_waiter, standing_or_walking].
  - Layer 3: Anonymized pose sequence snapshot + active learning hot-reload.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import onnxruntime as ort

from .train_action_model import (
    ACTION_CLASSES,
    extract_sequence_features,
    resample_pose_sequence,
    resolve_default_onnx_path,
    train_and_export_action_model,
)

logger = logging.getLogger("vision-engine.action_classifier")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


@dataclass
class ActionEvaluation:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    is_waiter_call: bool
    wrist_jitter: float
    head_clearance_ratio: Optional[float]
    looking_down: bool
    two_hands_elevated: bool
    active_phone_use: bool = False
    active_grooming: bool = False
    activity_tag: str = "Sitting"
    at_workstation: bool = False
    phone_evidence: str = "none"
    phone_box_conf: float = 0.0
    pose_view: str = "front"
    hands_cupped_in_front: bool = False
    needs_phone_roi_scan: bool = False
    tight_ear_call_raw: bool = False
    monitor_occlusion_proxy: bool = False
    activity_reason: str = ""
    rejection_reason: Optional[str] = None
    pose_sequence: Optional[list[list[list[float]]]] = None


def _estimate_pose_view(curr: np.ndarray) -> str:
    """Estimate coarse camera-relative head/body orientation: 'front' | 'side' | 'back'."""
    if curr is None or len(curr) < 7:
        return "front"
    nose_vis = float(curr[0, 2])
    eyes_vis = max(float(curr[1, 2]), float(curr[2, 2]))
    l_ear_vis = float(curr[3, 2])
    r_ear_vis = float(curr[4, 2])
    ears_vis = max(l_ear_vis, r_ear_vis)
    if nose_vis < 0.14 and eyes_vis < 0.14 and ears_vis < 0.25:
        return "back"
    if nose_vis < 0.35 or abs(l_ear_vis - r_ear_vis) >= 0.30:
        return "side"
    if nose_vis >= 0.25 and l_ear_vis >= 0.25 and r_ear_vis >= 0.25:
        ear_mid_x = 0.5 * (float(curr[3, 0]) + float(curr[4, 0]))
        ear_span = max(0.015, abs(float(curr[3, 0]) - float(curr[4, 0])))
        if abs(float(curr[0, 0]) - ear_mid_x) / ear_span > 0.42:
            return "side"
    return "front"


class ActionSequenceClassifier:
    """
    Stateful per-camera / per-tracker temporal action classifier combining
    time-normalized kinematic & hair-crown gating with 5-class ONNX inference.
    """

    def __init__(self, onnx_path: Optional[Path | str] = None, auto_bootstrap: bool = True):
        self.onnx_path = Path(onnx_path) if onnx_path is not None else resolve_default_onnx_path()
        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._input_name: str = "pose_features"
        self._output_name: str = "class_logits"

        # Per ByteTrack ID time-stamped buffers & unified activity state machine
        self._buffers: dict[int, deque[tuple[float, np.ndarray]]] = {}
        self._hold_start: dict[int, Optional[float]] = {}
        self._last_seen: dict[int, float] = {}
        self._activity_history: dict[int, deque[tuple[float, str]]] = {}
        self._grooming_start: dict[int, Optional[float]] = {}
        self._last_phone_active_at: dict[int, float] = {}
        self._phone_onset_start: dict[int, float] = {}
        self._phone_onset_hits: dict[int, int] = {}
        self._workstation_last: dict[int, tuple[float, str]] = {}
        self._last_confirmed_activity: dict[int, str] = {}
        self._tight_ear_start: dict[int, float] = {}
        self._monitor_occlusion_start: dict[int, float] = {}

        if auto_bootstrap:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        if not self.onnx_path.exists():
            logger.info("Bootstrapping initial 5-class ONNX action classifier at %s ...", self.onnx_path)
            train_and_export_action_model(onnx_path=self.onnx_path)
        self.reload_model()

    def reload_model(self) -> None:
        """Hot-reload `action_classifier.onnx` into ONNXRuntime."""
        if not self.onnx_path.exists():
            train_and_export_action_model(onnx_path=self.onnx_path)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name
        with self._lock:
            self._session = sess
            self._input_name = input_name
            self._output_name = output_name
        logger.info("Loaded ONNX action classifier from %s", self.onnx_path)

    def predict_logits(self, pose_seq: np.ndarray | Sequence) -> np.ndarray:
        """Run Layer 2 ONNX inference on a [T, 17, 3] sequence and return raw [5] logits."""
        with self._lock:
            sess = self._session
            in_name = self._input_name
            out_name = self._output_name
        if sess is None:
            self._ensure_model_loaded()
            with self._lock:
                sess = self._session
                in_name = self._input_name
                out_name = self._output_name

        feats = extract_sequence_features(pose_seq)
        # Re-export cleanly if stale feature schema artifact is present on disk
        expected_shape = sess.get_inputs()[0].shape
        if len(expected_shape) == 3 and expected_shape[2] not in (None, feats.shape[1]):
            logger.warning(
                "Regenerating outdated ONNX feature schema (%s -> %d)...",
                expected_shape[2],
                feats.shape[1],
            )
            train_and_export_action_model(onnx_path=self.onnx_path)
            self.reload_model()
            with self._lock:
                sess = self._session
                in_name = self._input_name
                out_name = self._output_name

        return sess.run([out_name], {in_name: feats[None, :, :]})[0][0]

    def predict_probabilities(self, pose_seq: np.ndarray | Sequence) -> dict[str, float]:
        """Run Layer 2 ONNX inference on a [T, 17, 3] keypoint sequence."""
        probs = _softmax(self.predict_logits(pose_seq))
        return {cls_name: float(probs[i]) for i, cls_name in enumerate(ACTION_CLASSES)}

    def classify_sequence(
        self,
        pose_seq: np.ndarray | Sequence,
        pose_confidence: float = 0.25,
        head_clearance_ratio: float = 0.28,
        ear_phone_clearance_ratio: float = 0.72,
        max_wrist_jitter: float = 0.035,
        action_confidence_threshold: float = 0.62,
        phone_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        laptop_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        monitor_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        book_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        keyboard_mouse_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        dishware_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        phone_in_hand_confirmed: bool = False,
        phone_in_hand_conf: float = 0.0,
        ignore_standing_veto: bool = False,
    ) -> ActionEvaluation:
        """
        Evaluate a temporal [T, 17, 3] normalized keypoint sequence through
        Layer 1 (kinematics, skull hair-crown exclusion, gaze) and Layer 2 (5-class ONNX).
        """
        arr = np.asarray(pose_seq, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] < 13:
            return ActionEvaluation(
                predicted_class="normal_sitting",
                confidence=0.0,
                probabilities={c: 0.0 for c in ACTION_CLASSES},
                is_waiter_call=False,
                wrist_jitter=0.0,
                head_clearance_ratio=None,
                looking_down=False,
                two_hands_elevated=False,
                rejection_reason="invalid_sequence",
                pose_sequence=None,
            )

        curr = arr[-1]
        conf_th = float(min(pose_confidence, 0.35))

        l_sh_ok = curr[5, 2] >= conf_th
        r_sh_ok = curr[6, 2] >= conf_th
        if not (l_sh_ok and r_sh_ok):
            probs = self.predict_probabilities(arr)
            pred = max(probs, key=probs.get)
            return ActionEvaluation(
                predicted_class=pred,
                confidence=probs[pred],
                probabilities=probs,
                is_waiter_call=False,
                wrist_jitter=0.0,
                head_clearance_ratio=None,
                looking_down=False,
                two_hands_elevated=False,
                rejection_reason="shoulders_not_visible",
                pose_sequence=None,
            )

        sh_w = float(max(np.linalg.norm(curr[5, :2] - curr[6, :2]), 0.015))
        sh_mid_y = float((curr[5, 1] + curr[6, 1]) * 0.5)

        if curr[11, 2] >= conf_th and curr[12, 2] >= conf_th:
            hip_mid_y = float((curr[11, 1] + curr[12, 1]) * 0.5)
            torso_h = float(max(abs(hip_mid_y - sh_mid_y), sh_w * 0.8))
        else:
            torso_h = sh_w * 1.4
        # Floor effective shoulder span and spine height against side-profile / leaning distortion
        eff_sh_w = float(max(sh_w, torso_h * 0.45, 0.03))
        eff_torso_h = float(max(torso_h, eff_sh_w * 0.65, 0.04))

        # --- Layer 1A: Single-Arm Intent (reject two-hand stretch) ---
        l_up_sh = curr[9, 2] >= conf_th and curr[9, 1] < curr[5, 1] + 0.02 * torso_h
        r_up_sh = curr[10, 2] >= conf_th and curr[10, 1] < curr[6, 1] + 0.02 * torso_h
        l_high = curr[9, 2] >= conf_th and curr[9, 1] < curr[5, 1] - 0.04 * torso_h
        r_high = curr[10, 2] >= conf_th and curr[10, 1] < curr[6, 1] - 0.04 * torso_h
        el_l_lifted = curr[7, 2] >= conf_th and curr[7, 1] <= curr[5, 1] + 0.01 * eff_torso_h
        el_r_lifted = curr[8, 2] >= conf_th and curr[8, 1] <= curr[6, 1] + 0.01 * eff_torso_h
        head_top_ref = (
            float(curr[0, 1])
            if curr[0, 2] >= 0.25
            else float(np.mean([float(curr[i, 1]) for i in (3, 4) if curr[i, 2] >= 0.25]))
            if any(curr[i, 2] >= 0.25 for i in (3, 4))
            else sh_mid_y - 0.25 * eff_torso_h
        )
        both_above_head = bool(
            l_high
            and r_high
            and curr[9, 1] < head_top_ref - 0.08 * eff_torso_h
            and curr[10, 1] < head_top_ref - 0.08 * eff_torso_h
        )
        # Forward-leaning keyboard typing projects desk wrists slightly above shoulder_y with dropped elbows -> NOT stretching
        two_hands_elevated = bool(l_high and r_high and (both_above_head or (el_l_lifted and el_r_lifted)))

        if l_high and not r_high:
            w_idx, e_idx, sh_idx = 9, 7, 5
        elif r_high and not l_high:
            w_idx, e_idx, sh_idx = 10, 8, 6
        else:
            if curr[9, 2] >= conf_th and (curr[10, 2] < conf_th or curr[9, 1] <= curr[10, 1]):
                w_idx, e_idx, sh_idx = 9, 7, 5
            else:
                w_idx, e_idx, sh_idx = 10, 8, 6

        # --- Layer 1B: Head-Gaze Orientation Check ---
        looking_down = False
        gaze_boost = 0.0
        head_h = float(max(torso_h * 0.35, eff_sh_w * 0.45, 0.025))
        ear_ys = [float(curr[i, 1]) for i in (3, 4) if curr[i, 2] >= 0.25]
        eye_ys = [float(curr[i, 1]) for i in (1, 2) if curr[i, 2] >= 0.25]
        if curr[0, 2] >= 0.25 and ear_ys:
            mean_ear_y = float(np.mean(ear_ys))
            if eye_ys:
                head_h = float(max(head_h, abs(float(np.mean(eye_ys)) - float(curr[0, 1])) * 2.4))
            if float(curr[0, 1]) > mean_ear_y + 0.42 * head_h:
                looking_down = True
            elif abs(float(curr[0, 1]) - mean_ear_y) <= 0.32 * head_h:
                gaze_boost = 0.05

        # --- Layer 1C: Wrist Stability / Jitter over Trailing Hold Frames ---
        elevated_pts: list[np.ndarray] = []
        for idx in range(len(arr) - 1, -1, -1):
            frame_kp = arr[idx]
            if (
                frame_kp[w_idx, 2] >= conf_th
                and frame_kp[sh_idx, 2] >= conf_th
                and frame_kp[w_idx, 1] < frame_kp[sh_idx, 1] + 0.03 * eff_torso_h
            ):
                elevated_pts.append(frame_kp[w_idx, :2])
                if len(elevated_pts) >= 5:
                    break
            else:
                break
        if len(elevated_pts) >= 2:
            tail_pts = np.stack(elevated_pts[::-1], axis=0)
            step_dists = np.linalg.norm(tail_pts[1:] - tail_pts[:-1], axis=1)
            wrist_jitter = float(np.mean(step_dists))
        else:
            wrist_jitter = 0.0

        # Trailing step jitter & std on desk wrists (for Reading vs Writing and hidden-phone behind monitor proxy)
        desk_wrist_jitter = 0.0
        desk_wrist_std = 0.0
        desk_pts_list: list[np.ndarray] = []
        chk_dw = w_idx if curr[w_idx, 2] >= conf_th else (9 if curr[9, 2] >= conf_th else 10)
        for idx_dw in range(max(0, len(arr) - 8), len(arr)):
            fk_dw = arr[idx_dw]
            if fk_dw[chk_dw, 2] >= conf_th:
                desk_pts_list.append(fk_dw[chk_dw, :2])
        if len(desk_pts_list) >= 2:
            dw_arr = np.stack(desk_pts_list, axis=0)
            desk_wrist_jitter = float(np.mean(np.linalg.norm(dw_arr[1:] - dw_arr[:-1], axis=1)))
            desk_wrist_std = float(np.linalg.norm(np.std(dw_arr, axis=0)))

        # --- Layer 1D: Outward Extension Vector, Elbow Lift & Skull/Hair-Crown Guard ---
        head_pts = [curr[i, :2] for i in (0, 3, 4) if curr[i, 2] >= 0.25]
        inside_hair_crown = False
        anchor_head_pts = [curr[i, :2] for i in (0, 1, 2, 3, 4) if curr[i, 2] >= 0.25]
        elbow_visible = float(curr[e_idx, 2]) >= 0.25
        if anchor_head_pts:
            hx = float(np.mean([float(p[0]) for p in anchor_head_pts]))
            nose_y = float(curr[0, 1]) if curr[0, 2] >= 0.25 else float(np.mean([float(p[1]) for p in anchor_head_pts]))
            forehead_pt = np.array([hx, nose_y - 0.38 * head_h], dtype=np.float32)
            head_pts.append(forehead_pt)
            if curr[w_idx, 2] >= conf_th:
                hy_center = nose_y - 0.38 * head_h
                dx_skull = abs(float(curr[w_idx, 0]) - hx) / max(0.42 * eff_sh_w, 0.01)
                dy_skull = abs(float(curr[w_idx, 1]) - hy_center) / max(0.58 * head_h, 0.01)
                wrist_above_skull_crest = float(curr[w_idx, 1]) < (nose_y - 0.80 * head_h)
                if (
                    (dx_skull * dx_skull + dy_skull * dy_skull) <= 1.0
                    and float(curr[w_idx, 1]) <= nose_y + 0.18 * head_h
                    and not wrist_above_skull_crest
                ):
                    inside_hair_crown = True

        min_head_dist_ratio: Optional[float] = None
        if head_pts and curr[w_idx, 2] >= conf_th:
            dists = [float(np.linalg.norm(curr[w_idx, :2] - hp)) for hp in head_pts]
            min_head_dist_ratio = float(min(dists) / eff_sh_w)

        forearm_tucked_to_head = bool(
            anchor_head_pts
            and elbow_visible
            and curr[w_idx, 2] >= conf_th
            and min_head_dist_ratio is not None
            and (
                min_head_dist_ratio <= min(0.48, float(ear_phone_clearance_ratio))
                or (
                    min_head_dist_ratio <= float(ear_phone_clearance_ratio)
                    and abs(float(curr[w_idx, 0]) - hx) < abs(float(curr[e_idx, 0]) - hx) * 0.94
                )
            )
        )

        head_ys = [float(curr[i, 1]) for i in (0, 1, 2, 3, 4) if curr[i, 2] >= 0.25]
        head_ref_y = (
            float(curr[0, 1])
            if curr[0, 2] >= 0.25
            else float(np.mean([float(curr[i, 1]) for i in (3, 4) if curr[i, 2] >= 0.25]))
            if any(curr[i, 2] >= 0.25 for i in (3, 4))
            else float(curr[sh_idx, 1])
        )
        min_head_y = float(min(head_ys)) if head_ys else head_ref_y
        crown_ref_y = min_head_y - 0.18 * head_h
        high_above_head = bool(curr[w_idx, 2] >= conf_th and curr[w_idx, 1] < crown_ref_y)
        true_overhead_above_head = bool(
            curr[w_idx, 2] >= conf_th and curr[w_idx, 1] < min_head_y - 0.30 * eff_torso_h
        )
        strict_ear_call_raw = False
        tight_ear_call_raw = False
        if (
            not high_above_head
            and not inside_hair_crown
            and curr[w_idx, 2] >= conf_th
            and curr[sh_idx, 2] >= conf_th
            and curr[w_idx, 1] <= float(curr[sh_idx, 1]) - 0.04 * eff_torso_h
            and (forearm_tucked_to_head or not elbow_visible or float(curr[e_idx, 1]) >= float(curr[sh_idx, 1]) - 0.04 * eff_torso_h)
            and (not elbow_visible or float(curr[e_idx, 1]) >= float(curr[w_idx, 1]) + 0.10 * eff_torso_h)
        ):
            ear_pts_only = [curr[i, :2] for i in (3, 4) if curr[i, 2] >= 0.25]
            if ear_pts_only:
                nearest_ear = min(ear_pts_only, key=lambda ep: float(np.linalg.norm(curr[w_idx, :2] - ep)))
                ear_dist = float(np.linalg.norm(curr[w_idx, :2] - nearest_ear))
                ear_dist_ratio = ear_dist / eff_sh_w
                # Reject side-view chin/mouth rests: hand pressed under nose/chin in front of face is NOT an ear call!
                is_chin_or_mouth_rest = False
                if curr[0, 2] >= 0.25:
                    nose_pt = curr[0, :2]
                    chin_pt = np.array([float(curr[0, 0]), float(curr[0, 1]) + 0.30 * head_h], dtype=np.float32)
                    chin_dist = float(np.linalg.norm(curr[w_idx, :2] - chin_pt))
                    nose_dist = float(np.linalg.norm(curr[w_idx, :2] - nose_pt))
                    ear_to_nose_x = float(curr[0, 0]) - float(nearest_ear[0])
                    wrist_to_ear_x = float(curr[w_idx, 0]) - float(nearest_ear[0])
                    on_front_face_side = (abs(ear_to_nose_x) >= 0.004) and ((wrist_to_ear_x * ear_to_nose_x) > 0.0)
                    if (
                        chin_dist < ear_dist * 0.92
                        or (on_front_face_side and float(curr[w_idx, 1]) > float(curr[0, 1]) + 0.08 * head_h)
                        or (nose_dist < ear_dist * 0.85 and float(curr[w_idx, 1]) > float(nearest_ear[1]) + 0.06 * head_h)
                    ):
                        is_chin_or_mouth_rest = True
                # Strict ear-call: wrist pressed tightly at ear/temple level (not down at chin/cheek/mouth)
                if (
                    not is_chin_or_mouth_rest
                    and ear_dist_ratio <= min(0.36, float(ear_phone_clearance_ratio))
                    and abs(float(curr[w_idx, 1]) - float(nearest_ear[1])) <= 0.34 * head_h
                ):
                    strict_ear_call_raw = True
                    # Only treat as tight ear call when wrist sits AT/beside ear (not chin/cheek below ear)
                    if (
                        ear_dist_ratio <= 0.28
                        and float(curr[w_idx, 1]) <= float(nearest_ear[1]) + 0.14 * head_h
                        and (not elbow_visible or (float(curr[e_idx, 1]) - float(curr[w_idx, 1])) / eff_torso_h >= 0.12)
                    ):
                        tight_ear_call_raw = True

        in_ear_phone_zone = bool(
            not high_above_head
            and not inside_hair_crown
            and curr[w_idx, 2] >= conf_th
            and curr[sh_idx, 2] >= conf_th
            and curr[w_idx, 1] <= float(curr[sh_idx, 1]) + 0.06 * eff_torso_h
            and min_head_dist_ratio is not None
            and min_head_dist_ratio <= float(ear_phone_clearance_ratio)
            and (
                forearm_tucked_to_head
                or not elbow_visible
                or float(curr[e_idx, 1]) >= float(curr[sh_idx, 1]) - 0.04 * eff_torso_h
            )
        )
        outward_l_raise = bool(
            not in_ear_phone_zone
            and not forearm_tucked_to_head
            and min_head_dist_ratio is not None
            and min_head_dist_ratio >= max(0.75, float(ear_phone_clearance_ratio), float(head_clearance_ratio))
            and curr[w_idx, 2] >= conf_th
            and curr[sh_idx, 2] >= conf_th
            and curr[w_idx, 1] < float(curr[sh_idx, 1]) - 0.04 * eff_torso_h
            and (float(curr[e_idx, 1]) - float(curr[w_idx, 1])) >= 0.20 * eff_torso_h
        )
        horizontal_desk_reach = False
        if elbow_visible:
            # When hand is clearly raised above nose/eye line OR clearly outward of the head/face with a steep
            # upward forearm, human L-bent raises often keep the elbow below shoulder height; keep tight
            # elbow check strictly when wrist stays close to face/ear/shoulder height (phone/chin rests).
            elbow_tol = 0.48 if (high_above_head or outward_l_raise) else 0.08
            elbow_lifted = bool(curr[e_idx, 1] <= curr[sh_idx, 1] + elbow_tol * eff_torso_h)
            elbow_high_up = bool(curr[e_idx, 1] <= curr[sh_idx, 1] - 0.12 * eff_torso_h)
            if high_above_head and elbow_high_up:
                # Allow bent overhead waves where elbow is already raised well above shoulder
                forearm_pointing_up = bool(curr[w_idx, 1] <= curr[e_idx, 1] + 0.03 * eff_torso_h)
            elif high_above_head or outward_l_raise:
                forearm_pointing_up = bool(curr[w_idx, 1] < curr[e_idx, 1] - 0.15 * eff_torso_h)
            else:
                forearm_pointing_up = bool(curr[w_idx, 1] < curr[e_idx, 1] - 0.08 * eff_torso_h)
            dx_fa = abs(float(curr[w_idx, 0]) - float(curr[e_idx, 0]))
            dy_fa = float(curr[e_idx, 1]) - float(curr[w_idx, 1])
            dx_arm = abs(float(curr[w_idx, 0]) - float(curr[sh_idx, 0]))
            # Block horizontal table reaches for pens/bottles where wrist stays below nose/eye height
            if not high_above_head and (
                dy_fa < 0.72 * dx_fa
                or (
                    dx_arm > 1.25 * eff_sh_w
                    and float(curr[w_idx, 1]) > float(curr[sh_idx, 1]) - 0.25 * eff_torso_h
                )
            ):
                horizontal_desk_reach = True
        else:
            # Cropped / back-facing guard: when elbow is unseen, forbid ear/face-level resting touches
            # and require unmistakable high overhead elevation with clear horizontal spacing from head.
            unmistakable_overhead = bool(
                curr[w_idx, 2] >= conf_th
                and curr[sh_idx, 2] >= conf_th
                and curr[w_idx, 1] < min(
                    float(curr[sh_idx, 1]) - 0.28 * eff_torso_h,
                    head_ref_y - 0.12 * eff_torso_h,
                )
                and (min_head_dist_ratio is None or min_head_dist_ratio >= max(head_clearance_ratio, 0.50))
            )
            elbow_lifted = unmistakable_overhead
            forearm_pointing_up = unmistakable_overhead

        wrist_elevated = False
        if curr[w_idx, 2] >= conf_th and curr[sh_idx, 2] >= conf_th:
            min_lift_ratio = 0.04 if (high_above_head or outward_l_raise) else 0.14
            wrist_elevated = bool(
                curr[w_idx, 1] < curr[sh_idx, 1] - min_lift_ratio * eff_torso_h and forearm_pointing_up
            )

        # Compute wrist + projected palm/finger hand points (COCO pose stops at wrist)
        hand_points: list[tuple[float, float]] = []
        for w_i, e_i in ((9, 7), (10, 8)):
            if curr[w_i, 2] >= conf_th:
                wx_p, wy_p = float(curr[w_i, 0]), float(curr[w_i, 1])
                hand_points.append((wx_p, wy_p))
                if curr[e_i, 2] >= conf_th:
                    ex_p, ey_p = float(curr[e_i, 0]), float(curr[e_i, 1])
                    hx_p = float(np.clip(wx_p + 0.30 * (wx_p - ex_p), 0.0, 1.0))
                    hy_p = float(np.clip(wy_p + 0.30 * (wy_p - ey_p), 0.0, 1.0))
                    hand_points.append((hx_p, hy_p))

        def _wrists_near_boxes(
            boxes: Optional[Sequence[tuple[float, float, float, float]]],
            pad: float,
            use_projected: bool = False,
        ) -> bool:
            if not boxes:
                return False
            pts_to_check = hand_points if use_projected else [
                (float(curr[lw_i, 0]), float(curr[lw_i, 1]))
                for lw_i in (9, 10)
                if curr[lw_i, 2] >= conf_th
            ]
            for lwx, lwy in pts_to_check:
                for bx1, by1, bx2, by2 in boxes:
                    if (bx1 - pad) <= lwx <= (bx2 + pad) and (by1 - pad) <= lwy <= (by2 + pad):
                        return True
            return False

        # Compute downward-hanging lap arms check so relaxed hanging hands beside a laptop corner never fake Laptop Work
        fa_l_raw = (float(curr[7, 1]) - float(curr[9, 1])) / eff_torso_h if (curr[7, 2] >= conf_th and curr[9, 2] >= conf_th) else 0.0
        fa_r_raw = (float(curr[8, 1]) - float(curr[10, 1])) / eff_torso_h if (curr[8, 2] >= conf_th and curr[10, 2] >= conf_th) else 0.0
        arms_hanging_in_lap = bool(
            curr[7, 2] >= conf_th and curr[9, 2] >= conf_th and curr[8, 2] >= conf_th and curr[10, 2] >= conf_th
            and fa_l_raw < -0.28 and fa_r_raw < -0.28
        )
        laptop_pad = min(0.012, max(0.006, eff_sh_w * 0.10))
        kb_pad = min(0.036, max(0.014, eff_sh_w * 0.28))
        at_laptop = (not arms_hanging_in_lap) and _wrists_near_boxes(laptop_boxes_norm, laptop_pad, use_projected=False)
        at_kb_mouse = (not arms_hanging_in_lap) and _wrists_near_boxes(keyboard_mouse_boxes_norm, kb_pad, use_projected=True)
        at_monitor_hands = _wrists_near_boxes(monitor_boxes_norm, min(0.065, max(0.025, eff_sh_w * 0.55)), use_projected=True)
        sh_cx = float((curr[5, 0] + curr[6, 0]) * 0.5)
        wrists_at_desk = any(
            curr[wi, 2] >= conf_th and float(curr[wi, 1]) >= sh_mid_y + 0.03 * eff_torso_h
            for wi in (9, 10)
        )
        wrists_occluded = all(curr[wi, 2] < conf_th for wi in (9, 10))
        any_wrist_occluded = any(curr[wi, 2] < conf_th for wi in (9, 10))
        pose_view = _estimate_pose_view(curr)
        # Own-laptop fallback: require genuine screen-facing / typing posture rather than
        # blindly assuming side-view + hidden wrist == Laptop Work (which breaks lap-phone & Talking!).
        facing_laptop = False
        ear_xs_f = [float(curr[i, 0]) for i in (3, 4) if curr[i, 2] >= 0.25]
        head_dir_x = (float(curr[0, 0]) - (sum(ear_xs_f) / len(ear_xs_f))) if (curr[0, 2] >= 0.25 and ear_xs_f) else 0.0
        if laptop_boxes_norm and not arms_hanging_in_lap and not phone_in_hand_confirmed:
            both_wrists_vis = curr[9, 2] >= conf_th and curr[10, 2] >= conf_th
            typing_spread = bool(
                both_wrists_vis
                and min(fa_l_raw, fa_r_raw) <= 0.02
                and float(np.linalg.norm(curr[9, :2] - curr[10, :2])) >= 0.62 * eff_sh_w
            )
            for lx1, ly1, lx2, ly2 in laptop_boxes_norm:
                lcx, lcy = (lx1 + lx2) * 0.5, (ly1 + ly2) * 0.5
                head_facing_lap = (abs(head_dir_x) < 0.010) or ((head_dir_x * (lcx - sh_cx)) >= 0.0)
                if wrists_occluded:
                    if head_facing_lap and abs(lcx - sh_cx) <= max(0.11, eff_sh_w * 1.15) and 0.0 <= (lcy - sh_mid_y) <= max(0.16, eff_torso_h * 1.15):
                        facing_laptop = True
                        break
                elif pose_view == "back" and (any_wrist_occluded or head_facing_lap):
                    if (
                        abs(lcx - sh_cx) <= max(0.13, eff_sh_w * 1.25)
                        and (sh_mid_y - 0.10) <= lcy <= (sh_mid_y + max(0.18, eff_torso_h * 1.15))
                    ):
                        facing_laptop = True
                        break
                elif typing_spread and wrists_at_desk:
                    if head_facing_lap:
                        any_between = any(
                            max(0.0, lx1 - float(curr[wi_f, 0]), float(curr[wi_f, 0]) - lx2) <= 0.11
                            and (min(sh_cx, lcx) - 0.03) <= float(curr[wi_f, 0]) <= (max(sh_cx, lcx) + 0.03)
                            and (ly1 - 0.04) <= float(curr[wi_f, 1]) <= (ly2 + 0.10)
                            for wi_f in (9, 10)
                        )
                        if any_between:
                            facing_laptop = True
                            break
        # Detect sitting directly in front of a desktop monitor with gaze/hands aligned to that monitor
        facing_monitor = False
        if monitor_boxes_norm and not phone_in_hand_confirmed and (
            at_kb_mouse or wrists_at_desk or wrists_occluded or pose_view == "back"
        ):
            max_mx = max(0.10, eff_sh_w * 1.75)
            max_my = max(0.10, eff_torso_h * 1.35)
            for mx1, my1, mx2, my2 in monitor_boxes_norm:
                mcx, mcy = (mx1 + mx2) * 0.5, (my1 + my2) * 0.5
                head_facing_mon = (abs(head_dir_x) < 0.010) or ((head_dir_x * (mcx - sh_cx)) >= 0.0)
                if (at_kb_mouse or head_facing_mon or pose_view == "back") and abs(mcx - sh_cx) <= max_mx and abs(mcy - sh_mid_y) <= max_my:
                    facing_monitor = True
                    break
        at_monitor_desk = bool((at_monitor_hands or facing_monitor) and not (at_laptop or facing_laptop))
        at_laptop_desk = bool(at_laptop or facing_laptop or (at_kb_mouse and not at_monitor_desk))
        at_any_workstation = bool(at_laptop_desk or at_monitor_desk)
        near_book_or_notes = _wrists_near_boxes(
            book_boxes_norm,
            min(0.052, max(0.018, eff_sh_w * 0.38)),
        )
        near_dishware = _wrists_near_boxes(
            dishware_boxes_norm,
            min(0.045, max(0.016, eff_sh_w * 0.35)),
        )

        # Protect laptop/monitor workers resting chin/cheek/glasses while other hand stays at workstation
        other_w_idx = 10 if w_idx == 9 else 9
        other_wrist_at_workstation = False
        if curr[other_w_idx, 2] >= conf_th and (laptop_boxes_norm or keyboard_mouse_boxes_norm or monitor_boxes_norm):
            owx, owy = float(curr[other_w_idx, 0]), float(curr[other_w_idx, 1])
            ws_chk_pad = min(0.055, max(0.020, eff_sh_w * 0.42))
            for bx1, by1, bx2, by2 in list(laptop_boxes_norm or []) + list(keyboard_mouse_boxes_norm or []):
                if (bx1 - ws_chk_pad) <= owx <= (bx2 + ws_chk_pad) and (by1 - ws_chk_pad) <= owy <= (by2 + ws_chk_pad):
                    other_wrist_at_workstation = True
                    break
        strict_ear_call = bool(
            strict_ear_call_raw
            and not (at_any_workstation and (other_wrist_at_workstation or facing_laptop))
        )
        # Allow genuine ear-level phone calls while 1-hand typing (wrist pressed straight at ear level, NOT chin/cheek below ear),
        # while still blocking cheek/jaw leans at a workstation!
        tight_ear_level_ok = False
        if tight_ear_call_raw and curr[w_idx, 2] >= conf_th:
            ear_cands_tl = [curr[ei_t] for ei_t in (3, 4) if curr[ei_t, 2] >= conf_th]
            if ear_cands_tl:
                ne_tl = min(ear_cands_tl, key=lambda ep: float(np.linalg.norm(curr[w_idx, :2] - ep[:2])))
                d_we_tl = float(np.linalg.norm(curr[w_idx, :2] - ne_tl[:2]))
                d_wn_tl = float(np.linalg.norm(curr[w_idx, :2] - curr[0, :2])) if curr[0, 2] >= conf_th else 999.0
                if abs(float(curr[w_idx, 1]) - float(ne_tl[1])) <= 0.12 * head_h and d_we_tl < d_wn_tl * 0.72:
                    tight_ear_level_ok = True
        tight_ear_call_guarded = bool(
            tight_ear_call_raw
            and (tight_ear_level_ok or not (at_any_workstation and (other_wrist_at_workstation or facing_laptop)))
        )

        # Detect crossed/folded arms across chest (e.g. Anil standing with arms crossed listening to coworker)
        # so folded arms NEVER trigger two_hand_phone_posture or hands_cupped_in_front!
        arms_crossed = False
        if (
            not phone_in_hand_confirmed
            and curr[5, 2] >= conf_th
            and curr[6, 2] >= conf_th
            and curr[7, 2] >= conf_th
            and curr[8, 2] >= conf_th
            and curr[9, 2] >= conf_th
            and curr[10, 2] >= conf_th
        ):
            # Left arm = 5->7->9, Right arm = 6->8->10; when folded across chest, each wrist sits closer
            # to the opposite elbow/shoulder than to its own elbow (or forearms cross horizontally across torso)
            d_lw_re = float(np.linalg.norm(curr[9, :2] - curr[8, :2]))
            d_rw_le = float(np.linalg.norm(curr[10, :2] - curr[7, :2]))
            d_lw_le = float(np.linalg.norm(curr[9, :2] - curr[7, :2]))
            d_rw_re = float(np.linalg.norm(curr[10, :2] - curr[8, :2]))
            wrists_at_chest = (
                sh_mid_y + 0.08 * eff_torso_h <= float((curr[9, 1] + curr[10, 1]) * 0.5) <= sh_mid_y + 0.78 * eff_torso_h
            )
            if wrists_at_chest and (
                (d_lw_re <= 0.45 * eff_sh_w and d_rw_le <= 0.45 * eff_sh_w)
                or (d_lw_re < d_lw_le * 0.85 and d_rw_le < d_rw_re * 0.85)
            ):
                arms_crossed = True

        # Detect tight two-hand phone cupping & elevated two-hand phone holding (works EVEN in front of an open laptop!)
        both_wrists_close = False
        both_wrists_tight_cup = False
        elevated_two_hand_phone_hold = False
        hands_cupped_in_front = False
        mean_wrist_y = sh_mid_y + eff_torso_h
        if (not arms_crossed) and curr[9, 2] >= conf_th and curr[10, 2] >= conf_th:
            w_dist = float(np.linalg.norm(curr[9, :2] - curr[10, :2]))
            mean_wrist_y = float((curr[9, 1] + curr[10, 1]) * 0.5)
            elbows_tucked = (
                (curr[7, 2] < conf_th or curr[7, 1] > curr[5, 1] + 0.12 * eff_torso_h)
                and (curr[8, 2] < conf_th or curr[8, 1] > curr[6, 1] + 0.12 * eff_torso_h)
            )
            # Measure upward forearm lift (typing hands angle DOWN onto keyboard -> negative; holding a phone angles UP -> positive!)
            fa_l_up = (
                (float(curr[7, 1]) - float(curr[9, 1])) / eff_torso_h
                if curr[7, 2] >= conf_th
                else -1.0
            )
            fa_r_up = (
                (float(curr[8, 1]) - float(curr[10, 1])) / eff_torso_h
                if curr[8, 2] >= conf_th
                else -1.0
            )
            # Compute projected palm-to-palm convergence distance
            palm_dist = w_dist
            if curr[7, 2] >= conf_th and curr[8, 2] >= conf_th:
                p9_x = float(curr[9, 0]) + 0.32 * (float(curr[9, 0]) - float(curr[7, 0]))
                p9_y = float(curr[9, 1]) + 0.32 * (float(curr[9, 1]) - float(curr[7, 1]))
                p10_x = float(curr[10, 0]) + 0.32 * (float(curr[10, 0]) - float(curr[8, 0]))
                p10_y = float(curr[10, 1]) + 0.32 * (float(curr[10, 1]) - float(curr[8, 1]))
                palm_dist = float(np.hypot(p9_x - p10_x, p9_y - p10_y))

            if (
                w_dist <= 0.52 * eff_sh_w
                and elbows_tucked
                and mean_wrist_y >= (sh_mid_y + 0.08 * eff_torso_h)
                and mean_wrist_y <= (sh_mid_y + 1.00 * eff_torso_h)
            ):
                both_wrists_close = True
                if w_dist <= 0.36 * eff_sh_w and mean_wrist_y <= (sh_mid_y + 0.78 * eff_torso_h):
                    both_wrists_tight_cup = True

            # Elevated two-hand phone holding: BOTH forearms clearly angled UPWARD off the desk with converged palms
            # AND head pitched down/forward toward hands (blocks laughing/leaning-back & cross-legged talking false triggers)
            head_pitched_toward_hands = True
            if curr[0, 2] >= 0.25 and ear_ys:
                head_pitched_toward_hands = float(curr[0, 1]) >= (float(np.mean(ear_ys)) - 0.05 * head_h)
            if (
                not two_hands_elevated
                and elbows_tucked
                and head_pitched_toward_hands
                and fa_l_up >= 0.12
                and fa_r_up >= 0.12
                and (w_dist <= 0.62 * eff_sh_w or palm_dist <= 0.48 * eff_sh_w)
                and mean_wrist_y >= (sh_mid_y - 0.05 * eff_torso_h)
                and mean_wrist_y <= (sh_mid_y + 0.78 * eff_torso_h)
                and not near_book_or_notes
                and not near_dishware
            ):
                elevated_two_hand_phone_hold = True
            hands_cupped_in_front = bool(
                elevated_two_hand_phone_hold
                or (both_wrists_close and (looking_down or min(fa_l_up, fa_r_up) >= 0.06))
            )

        holding_phone = bool(phone_in_hand_confirmed)
        if not holding_phone and phone_boxes_norm:
            pad_x = min(0.022, max(0.010, eff_sh_w * 0.18)) if at_any_workstation else min(0.042, max(0.015, eff_sh_w * 0.30))
            pad_y = min(0.026, max(0.012, eff_torso_h * 0.16)) if at_any_workstation else min(0.050, max(0.018, eff_torso_h * 0.26))
            for px1, py1, px2, py2 in phone_boxes_norm:
                pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                inside_laptop = bool(
                    laptop_boxes_norm
                    and any(lx1 <= pcx <= lx2 and ly1 <= pcy <= ly2 for lx1, ly1, lx2, ly2 in laptop_boxes_norm)
                )
                if inside_laptop and at_laptop_desk and not both_wrists_tight_cup:
                    continue
                for chk_w in (w_idx, 9, 10):
                    if curr[chk_w, 2] >= conf_th:
                        wx, wy = float(curr[chk_w, 0]), float(curr[chk_w, 1])
                        if (px1 - pad_x) <= wx <= (px2 + pad_x) and (py1 - pad_y) <= wy <= (py2 + pad_y):
                            holding_phone = True
                            break
                if holding_phone:
                    break

        two_hand_phone_posture = bool(
            (both_wrists_close and holding_phone)
            or elevated_two_hand_phone_hold
            or (
                both_wrists_tight_cup
                and looking_down
                and not at_any_workstation
                and not near_book_or_notes
                and not near_dishware
            )
        )

        # --- Layer 2: 5-Class ONNX Temporal Sequence Classifier ---
        raw_logits = self.predict_logits(arr)
        probs = {cls_name: float(p) for cls_name, p in zip(ACTION_CLASSES, _softmax(raw_logits))}
        if ignore_standing_veto:
            seated_probs = {
                cls_name: float(p)
                for cls_name, p in zip(ACTION_CLASSES[:4], _softmax(raw_logits[:4]))
            }
            probs = {**seated_probs, "standing_or_walking": 0.0}
            calling_prob = float(min(1.0, seated_probs.get("calling_waiter", 0.0) + gaze_boost))
            predicted_class = max(seated_probs, key=seated_probs.get)
            top_conf = float(seated_probs[predicted_class])
        else:
            calling_prob = float(min(1.0, probs.get("calling_waiter", 0.0) + gaze_boost))
            predicted_class = max(probs, key=probs.get)
            top_conf = float(probs[predicted_class])

        # Determine kinematic gate pass & specific rejection reason
        rejection_reason: Optional[str] = None
        if not ignore_standing_veto and (
            predicted_class == "standing_or_walking" or probs.get("standing_or_walking", 0.0) >= 0.55
        ):
            rejection_reason = "standing_or_walking"
            predicted_class = "standing_or_walking"
            top_conf = float(probs.get("standing_or_walking", top_conf))
        elif two_hands_elevated:
            rejection_reason = "two_hands_elevated"
            if probs.get("stretching", 0.0) >= 0.15:
                predicted_class = "stretching"
                top_conf = float(probs.get("stretching", top_conf))
        elif two_hand_phone_posture:
            rejection_reason = "holding_phone"
            predicted_class = "grooming_or_phone"
            top_conf = float(max(probs.get("grooming_or_phone", 0.0), 0.84))
        elif not (l_up_sh or r_up_sh):
            rejection_reason = "wrist_not_raised"
            if predicted_class == "grooming_or_phone" and not holding_phone and not inside_hair_crown:
                predicted_class = "normal_sitting"
                top_conf = float(max(probs.get("normal_sitting", 0.0), 0.78))
            elif predicted_class == "stretching":
                predicted_class = "normal_sitting"
                top_conf = float(max(probs.get("normal_sitting", 0.0), 0.78))
        elif holding_phone or in_ear_phone_zone:
            rejection_reason = "holding_phone" if holding_phone else "phone_call_ear_posture"
            predicted_class = "grooming_or_phone"
            top_conf = float(max(probs.get("grooming_or_phone", 0.0), 0.84))
        elif horizontal_desk_reach:
            rejection_reason = "horizontal_desk_reach"
            if predicted_class == "calling_waiter":
                predicted_class = "normal_sitting"
                top_conf = float(max(probs.get("normal_sitting", 0.0), 0.72))
        elif not elbow_lifted:
            rejection_reason = "elbow_dropped_phone_or_rest"
            if predicted_class == "calling_waiter":
                predicted_class = "grooming_or_phone"
                top_conf = float(max(probs.get("grooming_or_phone", 0.0), 0.65))
        elif not wrist_elevated:
            rejection_reason = "wrist_below_call_height"
        elif inside_hair_crown or (
            min_head_dist_ratio is not None and min_head_dist_ratio < head_clearance_ratio
        ):
            rejection_reason = "too_close_to_head_or_hair"
            if predicted_class == "calling_waiter":
                predicted_class = "grooming_or_phone"
                top_conf = float(max(probs.get("grooming_or_phone", 0.0), 0.65))
        elif looking_down and not true_overhead_above_head:
            rejection_reason = "looking_down"
        elif wrist_jitter >= max_wrist_jitter:
            rejection_reason = "excessive_wrist_jitter"
            if predicted_class == "calling_waiter":
                predicted_class = "grooming_or_phone"
                top_conf = float(max(probs.get("grooming_or_phone", 0.0), 0.65))
        elif calling_prob < action_confidence_threshold:
            rejection_reason = "below_action_confidence_threshold"

        is_waiter_call = rejection_reason is None
        if not is_waiter_call and predicted_class == "stretching" and not two_hands_elevated:
            predicted_class = "normal_sitting"
            top_conf = float(max(probs.get("normal_sitting", 0.0), 0.78))
        active_phone_use = bool(
            not is_waiter_call
            and (
                holding_phone
                or strict_ear_call
            )
        )
        if holding_phone:
            phone_evidence = "box_in_hand"
        elif strict_ear_call:
            phone_evidence = "pose_ear_call"
        else:
            phone_evidence = "none"
        active_grooming = bool(
            not is_waiter_call
            and not active_phone_use
            and not (at_any_workstation and other_wrist_at_workstation)
            and predicted_class == "grooming_or_phone"
            and (inside_hair_crown or l_up_sh or r_up_sh)
        )
        seq_snapshot: Optional[list[list[list[float]]]] = None
        if is_waiter_call:
            predicted_class = "calling_waiter"
            top_conf = calling_prob
            seq_snapshot = np.round(resample_pose_sequence(arr), 5).tolist()

        # Monitor / laptop occlusion + looking-down + tucked elbows + quiet wrist proxy -> triggers priority scan (no blind On Phone!)
        screen_boxes = list(monitor_boxes_norm or []) + list(laptop_boxes_norm or [])
        screen_overlaps_chest_waist = any(
            abs(((sx1 + sx2) * 0.5) - sh_cx) <= (0.80 * eff_sh_w)
            and sy2 >= (sh_mid_y + 0.15 * eff_torso_h)
            and sy1 <= (sh_mid_y + 0.85 * eff_torso_h)
            for sx1, sy1, sx2, sy2 in screen_boxes
        )
        elbows_tucked_inward = bool(
            (curr[7, 2] < conf_th or abs(float(curr[7, 0]) - float(curr[5, 0])) < 0.35 * eff_sh_w)
            and (curr[8, 2] < conf_th or abs(float(curr[8, 0]) - float(curr[6, 0])) < 0.35 * eff_sh_w)
        )
        monitor_occlusion_proxy = bool(
            screen_overlaps_chest_waist
            and looking_down
            and elbows_tucked_inward
            and (not desk_pts_list or desk_wrist_std < 0.0015)
        )

        # Exam-proctoring / classroom gaze deviation: looking down or turning away from assigned laptop/monitor
        # toward an off-screen wrist/lap area triggers priority phone ROI + focused hand-CLIP scan.
        gaze_off_laptop = False
        if screen_boxes and (looking_down or abs(head_dir_x) >= 0.008 or hands_cupped_in_front):
            nearest_screen = min(
                screen_boxes,
                key=lambda sb: abs(((sb[0] + sb[2]) * 0.5) - sh_cx),
            )
            sc_cx = (nearest_screen[0] + nearest_screen[2]) * 0.5
            turned_away_from_screen = (
                abs(head_dir_x) >= 0.008
                and abs(sc_cx - sh_cx) >= 0.03
                and (head_dir_x * (sc_cx - sh_cx)) < 0.0
            )
            wrist_outside_screen = any(
                curr[wi_g, 2] >= conf_th
                and float(curr[wi_g, 1]) >= (sh_mid_y + 0.05 * eff_torso_h)
                and not (
                    (nearest_screen[0] - 0.025) <= float(curr[wi_g, 0]) <= (nearest_screen[2] + 0.025)
                    and (nearest_screen[1] - 0.025) <= float(curr[wi_g, 1]) <= (nearest_screen[3] + 0.025)
                )
                for wi_g in (9, 10)
            )
            if (looking_down and (wrist_outside_screen or hands_cupped_in_front or not at_kb_mouse)) or (
                turned_away_from_screen and wrist_outside_screen
            ):
                gaze_off_laptop = True

        # Do NOT unconditionally trigger needs_phone_roi_scan on Frame 1 for monitor_occlusion_proxy
        # or plain looking_down (lets the 4.0s _monitor_occlusion_start timer in _smooth_track_activity work cleanly!).
        needs_phone_roi_scan = bool(
            not is_waiter_call
            and not active_phone_use
            and (
                hands_cupped_in_front
                or strict_ear_call_raw
                or tight_ear_call_raw
                or gaze_off_laptop
            )
        )
        if is_waiter_call:
            activity_tag = "Calling Waiter"
            activity_reason = f"hand raise ({int(round(calling_prob * 100))}%)"
        elif active_phone_use:
            activity_tag = "On Phone"
            if holding_phone:
                activity_reason = (
                    f"phone box {phone_in_hand_conf:.2f} in cupped hands"
                    if hands_cupped_in_front
                    else f"phone box {phone_in_hand_conf:.2f} in hand"
                )
            else:
                activity_reason = "ear call pose hold"
        elif predicted_class == "standing_or_walking" and not ignore_standing_veto:
            activity_tag = "Standing"
            activity_reason = "upright pose"
        elif at_laptop_desk and not (hands_cupped_in_front and gaze_off_laptop):
            activity_tag = "Laptop Work"
            activity_reason = "hands cupped (verifying phone)" if hands_cupped_in_front else "hands at laptop"
        elif at_monitor_desk and not (hands_cupped_in_front and gaze_off_laptop):
            activity_tag = "Monitor Work"
            activity_reason = "facing monitor"
        elif near_book_or_notes:
            activity_tag = "Reading/Writing"
            activity_reason = "hands near book/notes"
        elif near_dishware:
            activity_tag = "Eating/Drinking"
            activity_reason = "hands near cup/bottle"
        elif active_grooming:
            activity_tag = "Grooming"
            activity_reason = "hand near hair/face"
        elif predicted_class == "stretching":
            activity_tag = "Stretching"
            activity_reason = "both arms raised"
        elif looking_down and not active_phone_use and not at_any_workstation and not near_dishware and not elevated_two_hand_phone_hold and wrists_at_desk:
            if 0.003 <= desk_wrist_jitter <= 0.018:
                activity_tag = "Writing"
                activity_reason = "fine hand motion at desk"
            elif desk_wrist_jitter < 0.003:
                activity_tag = "Reading"
                activity_reason = "stationary gaze down at desk"
            else:
                activity_tag = "Sitting"
                activity_reason = "seated neutral"
        else:
            activity_tag = "Sitting"
            activity_reason = "cupped hands + gaze down" if hands_cupped_in_front else "seated neutral"

        return ActionEvaluation(
            predicted_class=predicted_class,
            confidence=round(top_conf, 4),
            probabilities={k: round(v, 4) for k, v in probs.items()},
            is_waiter_call=is_waiter_call,
            wrist_jitter=round(wrist_jitter, 5),
            head_clearance_ratio=(
                round(min_head_dist_ratio, 4) if min_head_dist_ratio is not None else None
            ),
            looking_down=looking_down,
            two_hands_elevated=two_hands_elevated,
            active_phone_use=active_phone_use,
            active_grooming=active_grooming,
            activity_tag=activity_tag,
            at_workstation=at_any_workstation,
            phone_evidence=phone_evidence,
            phone_box_conf=round(float(phone_in_hand_conf), 3),
            pose_view=pose_view,
            hands_cupped_in_front=hands_cupped_in_front,
            needs_phone_roi_scan=needs_phone_roi_scan,
            tight_ear_call_raw=tight_ear_call_guarded,
            monitor_occlusion_proxy=monitor_occlusion_proxy,
            activity_reason=activity_reason,
            rejection_reason=rejection_reason,
            pose_sequence=seq_snapshot,
        )

    def evaluate_track(
        self,
        track_id: int,
        kps_norm: np.ndarray,
        now: float,
        pose_confidence: float = 0.25,
        hand_raise_hold_seconds: float = 1.8,
        hand_clearance_ratio: float = 0.28,
        ear_phone_clearance_ratio: float = 0.72,
        max_wrist_jitter: float = 0.035,
        action_confidence_threshold: float = 0.62,
        sequence_window_frames: int = 10,
        sequence_window_seconds: float = 2.5,
        phone_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        laptop_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        monitor_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        book_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        keyboard_mouse_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        dishware_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        phone_in_hand_confirmed: bool = False,
        phone_in_hand_conf: float = 0.0,
        phone_hold_grace_seconds: float = 1.5,
        ignore_standing_veto: bool = False,
        replace_last: bool = False,
        defer_smoothing: bool = False,
    ) -> tuple[bool, ActionEvaluation]:
        """
        Append (or replace in-place on the same timestamp) [17, 3] frame keypoints to
        `track_id`'s sliding time-normalized buffer (`sequence_window_seconds`, independent of FPS).
        """
        buf = self._buffers.get(track_id)
        if buf is None:
            buf = deque(maxlen=64)
            self._buffers[track_id] = buf

        sample = (float(now), np.asarray(kps_norm, dtype=np.float32).copy())
        if replace_last and len(buf) > 0:
            buf[-1] = sample
        else:
            buf.append(sample)
        self._last_seen[track_id] = now

        cutoff = float(now) - max(0.8, float(sequence_window_seconds))
        recent = [kp for ts, kp in buf if ts >= cutoff]
        if not recent:
            recent = [buf[-1][1]]
        max_cap = max(4, int(sequence_window_frames))
        if len(recent) > max_cap:
            recent = recent[-max_cap:]

        eval_res = self.classify_sequence(
            np.stack(recent, axis=0),
            pose_confidence=pose_confidence,
            head_clearance_ratio=hand_clearance_ratio,
            ear_phone_clearance_ratio=ear_phone_clearance_ratio,
            max_wrist_jitter=max_wrist_jitter,
            action_confidence_threshold=action_confidence_threshold,
            phone_boxes_norm=phone_boxes_norm,
            laptop_boxes_norm=laptop_boxes_norm,
            monitor_boxes_norm=monitor_boxes_norm,
            book_boxes_norm=book_boxes_norm,
            keyboard_mouse_boxes_norm=keyboard_mouse_boxes_norm,
            dishware_boxes_norm=dishware_boxes_norm,
            phone_in_hand_confirmed=phone_in_hand_confirmed,
            phone_in_hand_conf=phone_in_hand_conf,
            ignore_standing_veto=ignore_standing_veto,
        )
        if not defer_smoothing:
            eval_res = self._smooth_track_activity(
                track_id=track_id,
                now=now,
                eval_res=eval_res,
                phone_hold_grace_seconds=phone_hold_grace_seconds,
                ignore_standing_veto=ignore_standing_veto,
            )

        if eval_res.is_waiter_call:
            start = self._hold_start.get(track_id)
            if start is None:
                self._hold_start[track_id] = now
                return False, eval_res
            if (now - start) >= hand_raise_hold_seconds:
                return True, eval_res
            return False, eval_res
        else:
            self._hold_start[track_id] = None
            return False, eval_res

    def commit_smoothing(
        self,
        track_id: int,
        now: float,
        eval_res: ActionEvaluation,
        phone_hold_grace_seconds: float = 1.5,
        ignore_standing_veto: bool = False,
    ) -> ActionEvaluation:
        """Run temporal smoothing strictly ONCE per track per frame after final posture determination."""
        return self._smooth_track_activity(
            track_id=track_id,
            now=now,
            eval_res=eval_res,
            phone_hold_grace_seconds=phone_hold_grace_seconds,
            ignore_standing_veto=ignore_standing_veto,
        )

    def recheck_as_seated(
        self,
        track_id: int,
        now: float,
        pose_confidence: float = 0.25,
        hand_clearance_ratio: float = 0.28,
        ear_phone_clearance_ratio: float = 0.72,
        max_wrist_jitter: float = 0.035,
        action_confidence_threshold: float = 0.62,
        sequence_window_frames: int = 10,
        sequence_window_seconds: float = 2.5,
        phone_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        laptop_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        monitor_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        book_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        keyboard_mouse_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        dishware_boxes_norm: Optional[Sequence[tuple[float, float, float, float]]] = None,
        phone_in_hand_confirmed: bool = False,
        phone_in_hand_conf: float = 0.0,
        phone_hold_grace_seconds: float = 1.5,
        commit_smoothing: bool = True,
    ) -> Optional[ActionEvaluation]:
        """Re-evaluate buffered sequence without standing veto once seat posture is confirmed."""
        buf = self._buffers.get(track_id)
        if not buf:
            return None
        cutoff = float(now) - max(0.8, float(sequence_window_seconds))
        recent = [kp for ts, kp in buf if ts >= cutoff]
        if not recent:
            recent = [buf[-1][1]]
        max_cap = max(4, int(sequence_window_frames))
        if len(recent) > max_cap:
            recent = recent[-max_cap:]
        res = self.classify_sequence(
            np.stack(recent, axis=0),
            pose_confidence=pose_confidence,
            head_clearance_ratio=hand_clearance_ratio,
            ear_phone_clearance_ratio=ear_phone_clearance_ratio,
            max_wrist_jitter=max_wrist_jitter,
            action_confidence_threshold=action_confidence_threshold,
            phone_boxes_norm=phone_boxes_norm,
            laptop_boxes_norm=laptop_boxes_norm,
            monitor_boxes_norm=monitor_boxes_norm,
            book_boxes_norm=book_boxes_norm,
            keyboard_mouse_boxes_norm=keyboard_mouse_boxes_norm,
            dishware_boxes_norm=dishware_boxes_norm,
            phone_in_hand_confirmed=phone_in_hand_confirmed,
            phone_in_hand_conf=phone_in_hand_conf,
            ignore_standing_veto=True,
        )
        if not commit_smoothing:
            return res
        return self._smooth_track_activity(
            track_id=track_id,
            now=now,
            eval_res=res,
            phone_hold_grace_seconds=phone_hold_grace_seconds,
            ignore_standing_veto=True,
        )

    def _smooth_track_activity(
        self,
        track_id: int,
        now: float,
        eval_res: ActionEvaluation,
        phone_hold_grace_seconds: float = 1.5,
        ignore_standing_veto: bool = False,
    ) -> ActionEvaluation:
        """Unified production temporal activity state machine: onset debounce + workstation stickiness + clean release."""
        if eval_res.is_waiter_call:
            self._last_confirmed_activity[track_id] = "Calling Waiter"
            return eval_res

        raw_tag = eval_res.activity_tag or "Sitting"
        prev_confirmed = self._last_confirmed_activity.get(track_id, "")
        ws_prev = self._workstation_last.get(track_id)
        # Keep workstation stickiness crisp (1.0s) so hands leaving laptop to talk/laugh switch to Talking promptly
        recent_ws_tag = ws_prev[1] if (ws_prev is not None and (now - ws_prev[0]) <= 1.0) else None

        # Track active workstation stickiness (prevents brief wrist occlusion behind laptop screen from dropping Laptop Work)
        if raw_tag in {"Laptop Work", "Monitor Work"}:
            self._workstation_last[track_id] = (now, raw_tag)
            recent_ws_tag = raw_tag

        # Track sustained >= 4.0s monitor-occlusion proxy for priority VLM/ROI phone verification
        if eval_res.monitor_occlusion_proxy:
            occ_t0 = self._monitor_occlusion_start.setdefault(track_id, now)
            if (now - occ_t0) >= 4.0:
                eval_res.needs_phone_roi_scan = True
        else:
            self._monitor_occlusion_start.pop(track_id, None)

        # Track sustained >= 1.5s tight ear-hold even when the other hand is on keyboard/laptop
        tight_ear_confirmed = False
        if eval_res.tight_ear_call_raw and not eval_res.is_waiter_call:
            te_t0 = self._tight_ear_start.setdefault(track_id, now)
            if (now - te_t0) >= 1.50:
                tight_ear_confirmed = True
        else:
            self._tight_ear_start.pop(track_id, None)

        # 1. Symmetric Onset Confirmation & Release Hysteresis for On Phone
        raw_phone = bool(eval_res.active_phone_use or raw_tag == "On Phone" or tight_ear_confirmed)
        phone_confirmed = False
        if raw_phone:
            onset_t = self._phone_onset_start.get(track_id)
            if onset_t is None or (now - onset_t) > 4.0:
                self._phone_onset_start[track_id] = now
                self._phone_onset_hits[track_id] = 1
                onset_t = now
            else:
                self._phone_onset_hits[track_id] = self._phone_onset_hits.get(track_id, 0) + 1
            held_s = max(0.0, now - onset_t)
            hits = self._phone_onset_hits.get(track_id, 1)
            evidence = eval_res.phone_evidence
            # Do NOT zero-debounce re-latch from a 1-frame weak (<0.32) bleed while coasting on phone hold grace!
            was_active_phone = (
                prev_confirmed == "On Phone"
                and not (track_id in getattr(self, "_in_phone_hold_grace", ()))
            )
            already_on_phone = (
                was_active_phone
                or (
                    track_id in self._last_phone_active_at
                    and (now - self._last_phone_active_at[track_id]) <= max(0.3, float(phone_hold_grace_seconds))
                    and (eval_res.phone_box_conf >= 0.32 or tight_ear_confirmed)
                )
            )
            if already_on_phone:
                phone_confirmed = True
            elif evidence == "box_in_hand":
                from_workstation = prev_confirmed in {"Laptop Work", "Monitor Work"} or (
                    recent_ws_tag in {"Laptop Work", "Monitor Work"} and eval_res.at_workstation
                )
                if from_workstation:
                    # Confirmed real phone in hand transitions cleanly out of Laptop/Monitor Work within ~0.55s
                    phone_confirmed = held_s >= 0.55 or (hits >= 2 and eval_res.phone_box_conf >= 0.32)
                elif eval_res.phone_box_conf >= 0.50:
                    # High-confidence in-hand phone away from workstation confirms immediately
                    phone_confirmed = True
                else:
                    phone_confirmed = held_s >= 0.40 or hits >= 2
            elif (evidence == "pose_ear_call" and not eval_res.at_workstation and prev_confirmed not in {"Laptop Work", "Monitor Work"}) or tight_ear_confirmed:
                # Without a visible phone object, require a sustained >= 2.0s (or >= 1.5s tight ear <= 0.28) hold
                phone_confirmed = tight_ear_confirmed or held_s >= 2.00
                if tight_ear_confirmed:
                    eval_res.phone_evidence = "pose_ear_call"
                    eval_res.activity_reason = "ear call pose hold"
            else:
                phone_confirmed = held_s >= 2.50
        else:
            self._phone_onset_start.pop(track_id, None)
            self._phone_onset_hits.pop(track_id, None)

        if not hasattr(self, "_in_phone_hold_grace"):
            self._in_phone_hold_grace: set[int] = set()
        if phone_confirmed:
            self._last_phone_active_at[track_id] = now
            self._in_phone_hold_grace.discard(track_id)
            tag = "On Phone"
            eval_res.active_phone_use = True
        else:
            last_p = self._last_phone_active_at.get(track_id)
            clear_non_phone_work = bool(
                raw_tag in {"Laptop Work", "Monitor Work", "Standing", "Walking"}
                and not eval_res.hands_cupped_in_front
            )
            if (
                last_p is not None
                and not clear_non_phone_work
                and (now - last_p) <= max(0.3, float(phone_hold_grace_seconds))
            ):
                self._in_phone_hold_grace.add(track_id)
                tag = "On Phone"
                eval_res.active_phone_use = True
                eval_res.activity_reason = "phone hold grace"
            else:
                self._in_phone_hold_grace.discard(track_id)
                eval_res.active_phone_use = False
                if raw_tag == "On Phone":
                    # Still waiting on phone onset debounce: fall back cleanly to workstation or Sitting
                    tag = recent_ws_tag or ("Laptop Work" if eval_res.at_workstation else "Sitting")
                else:
                    tag = raw_tag

        # 2. Anti-flicker Grooming guard: require >= 1.2s continuous hair/face contact
        if tag == "Grooming":
            g_start = self._grooming_start.get(track_id)
            if g_start is None:
                self._grooming_start[track_id] = now
                tag = recent_ws_tag or "Sitting"
                eval_res.active_grooming = False
            elif (now - g_start) < 1.2:
                tag = recent_ws_tag or "Sitting"
                eval_res.active_grooming = False
        else:
            self._grooming_start[track_id] = None

        # 3. Workstation stickiness across brief 1.0s typing/screen-reading pauses
        if tag == "Sitting" and recent_ws_tag is not None:
            tag = recent_ws_tag

        # 4. Short-window majority smoothing for non-phone transitions
        hist = self._activity_history.get(track_id)
        if hist is None:
            hist = deque(maxlen=24)
            self._activity_history[track_id] = hist
        hist.append((float(now), tag))
        recent_tags = [
            t
            for ts, t in hist
            if (now - ts) <= 1.25 and not (ignore_standing_veto and t == "Standing")
        ]
        if tag != "On Phone" and len(recent_tags) >= 3:
            counts: dict[str, int] = {}
            for rt in recent_tags:
                counts[rt] = counts.get(rt, 0) + 1
            best_tag = max(counts.items(), key=lambda kv: (kv[1], kv[0] == tag))[0]
            if counts[best_tag] >= 2 and best_tag != "On Phone":
                tag = best_tag

        eval_res.activity_tag = tag
        self._last_confirmed_activity[track_id] = tag
        return eval_res

    def reset_track_hold(self, track_id: int) -> None:
        self._hold_start[track_id] = None

    def prune_stale(self, active_track_ids: set[int], now: float, ttl_seconds: float = 60.0) -> None:
        stale = [
            tid
            for tid, last_t in self._last_seen.items()
            if tid not in active_track_ids and (now - last_t) > ttl_seconds
        ]
        for tid in stale:
            self._buffers.pop(tid, None)
            self._hold_start.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._activity_history.pop(tid, None)
            self._grooming_start.pop(tid, None)
            self._last_phone_active_at.pop(tid, None)
            self._phone_onset_start.pop(tid, None)
            self._phone_onset_hits.pop(tid, None)
            self._workstation_last.pop(tid, None)
            self._last_confirmed_activity.pop(tid, None)
            self._tight_ear_start.pop(tid, None)
            self._monitor_occlusion_start.pop(tid, None)
