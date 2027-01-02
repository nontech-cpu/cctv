"""ONNX Face Attendance Engine (InsightFace SCRFD + ArcFace ResNet50 + Sub-1s Doorway Lock)."""

from __future__ import annotations

import base64
from datetime import datetime
import logging
import math
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("vision.attendance")

EMBEDDING_DIM = 512
BODY_REID_DIM = 256
INSIGHTFACE_DIRNAME = "insightface"
SCRFD_FILENAME = "det_10g.onnx"
ARCFACE_FILENAME = "w600k_r50.onnx"
BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
REID_DIRNAME = "reid"
REID_XML_FILENAME = "person-reidentification-retail-0288.xml"
REID_BIN_FILENAME = "person-reidentification-retail-0288.bin"
REID_BASE_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/"
    "models_bin/1/person-reidentification-retail-0288/FP32"
)

# Canonical 5-point facial alignment template for 112x112 ArcFace input
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

_MODEL_LOCK = threading.Lock()
_SHARED_EXTRACTOR_LOCK = threading.Lock()
_SHARED_SCRFD: Optional["_SCRFDDetector"] = None
_SHARED_ARCFACE: Optional["_ArcFaceRecognizer"] = None
_SHARED_REID: Optional["_DeepBodyReID"] = None
_SHARED_REID_FAILED: bool = False
_SHARED_MODELS_ROOT: Optional[Path] = None


def ensure_face_models(model_cache_dir: Path) -> tuple[Path, Path]:
    """Ensure InsightFace SCRFD (det_10g.onnx) and ArcFace ResNet50 (w600k_r50.onnx) exist locally."""
    model_cache_dir = Path(model_cache_dir)
    pack_dir = model_cache_dir / INSIGHTFACE_DIRNAME
    pack_dir.mkdir(parents=True, exist_ok=True)
    det_path = pack_dir / SCRFD_FILENAME
    rec_path = pack_dir / ARCFACE_FILENAME

    with _MODEL_LOCK:
        if det_path.exists() and det_path.stat().st_size > 1_000_000 and rec_path.exists() and rec_path.stat().st_size > 10_000_000:
            return det_path, rec_path
        zip_path = pack_dir / "buffalo_l.zip"
        logger.info("Downloading InsightFace buffalo_l ONNX pack -> %s", zip_path)
        urllib.request.urlretrieve(BUFFALO_L_URL, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                base_name = Path(member).name
                if base_name in (SCRFD_FILENAME, ARCFACE_FILENAME):
                    target = pack_dir / base_name
                    with zf.open(member) as src, open(target, "wb") as out_f:
                        out_f.write(src.read())
        zip_path.unlink(missing_ok=True)
    return det_path, rec_path


def ensure_reid_model(model_cache_dir: Path) -> Optional[tuple[Path, Path]]:
    """Ensure OpenVINO OSNet-AIN 360-degree Person Re-ID IR (.xml + .bin) exists locally."""
    pack_dir = Path(model_cache_dir) / REID_DIRNAME
    pack_dir.mkdir(parents=True, exist_ok=True)
    xml_path = pack_dir / REID_XML_FILENAME
    bin_path = pack_dir / REID_BIN_FILENAME

    with _MODEL_LOCK:
        if (
            xml_path.exists()
            and xml_path.stat().st_size > 10_000
            and bin_path.exists()
            and bin_path.stat().st_size > 500_000
        ):
            return xml_path, bin_path
        try:
            logger.info("Downloading OpenVINO OSNet 360 Person Re-ID model -> %s", pack_dir)
            urllib.request.urlretrieve(f"{REID_BASE_URL}/{REID_XML_FILENAME}", str(xml_path))
            urllib.request.urlretrieve(f"{REID_BASE_URL}/{REID_BIN_FILENAME}", str(bin_path))
            if xml_path.exists() and bin_path.exists() and bin_path.stat().st_size > 500_000:
                return xml_path, bin_path
        except Exception as exc:
            logger.warning("Could not download OSNet Re-ID model (%s); continuing with face-only mode", exc)
    return None


def _preferred_ort_providers() -> list[str]:
    avail = ort.get_available_providers()
    providers: list[str] = []
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in avail:
        providers.append("CPUExecutionProvider")
    return providers or ["CPUExecutionProvider"]


class _SCRFDDetector:
    """SCRFD-10GF detector (CUDA ONNX Runtime on GPU, OpenVINO CPU accelerated otherwise)."""

    def __init__(self, onnx_path: Path, score_threshold: float = 0.42, nms_threshold: float = 0.40) -> None:
        self._onnx_path = Path(onnx_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = _preferred_ort_providers()
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self._using_cuda = "CUDAExecutionProvider" in self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self._strides = (8, 16, 32)
        self._num_anchors = 2
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._ov_core: Any = None
        self._ov_compiled: dict[tuple[int, int], Any] = {}
        self._infer_lock = threading.RLock()
        if not self._using_cuda:
            try:
                import openvino as ov

                self._ov_core = ov.Core()
            except Exception:
                self._ov_core = None

    def _run_backend(self, blob: np.ndarray, in_w: int, in_h: int) -> list[np.ndarray]:
        with self._infer_lock:
            if self._ov_core is not None and (in_w, in_h) in ((320, 320), (480, 480), (640, 640)):
                key = (in_w, in_h)
                cm = self._ov_compiled.get(key)
                if cm is None:
                    try:
                        model = self._ov_core.read_model(str(self._onnx_path))
                        model.reshape({self.input_name: [1, 3, in_h, in_w]})
                        cm = self._ov_core.compile_model(
                            model,
                            "CPU",
                            {"PERFORMANCE_HINT": "LATENCY"} if key == (320, 320) else {},
                        )
                        self._ov_compiled[key] = cm
                    except Exception:
                        self._ov_core = None
                        cm = None
                if cm is not None:
                    res = cm(blob)
                    return [np.asarray(res[cm.output(i)]) for i in range(len(cm.outputs))]
            return self.session.run(None, {self.input_name: blob})

    def _get_anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        shift_x = np.arange(0, width, dtype=np.float32) * stride
        shift_y = np.arange(0, height, dtype=np.float32) * stride
        xv, yv = np.meshgrid(shift_x, shift_y)
        centers = np.stack([xv, yv], axis=-1).reshape(-1, 2)
        if self._num_anchors > 1:
            centers = np.stack([centers] * self._num_anchors, axis=1).reshape(-1, 2)
        self._anchor_cache[key] = centers
        return centers

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1.0)
            h = np.maximum(0.0, yy2 - yy1 + 1.0)
            inter = w * h
            ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]
        return keep

    def detect(
        self,
        img_bgr: np.ndarray,
        input_size: tuple[int, int] = (640, 640),
        score_threshold: Optional[float] = None,
        max_num: int = 24,
    ) -> np.ndarray:
        """Detect faces and 5 landmarks returning [N, 15] rows [x, y, w, h, lx0..lx4, ly0..ly4, score]."""
        if img_bgr is None or img_bgr.size == 0:
            return np.empty((0, 15), dtype=np.float32)
        th = float(self.score_threshold if score_threshold is None else score_threshold)
        in_w, in_h = int(input_size[0]), int(input_size[1])
        img_h, img_w = img_bgr.shape[:2]
        im_ratio = float(img_h) / max(1.0, float(img_w))
        model_ratio = float(in_h) / max(1.0, float(in_w))
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = in_w
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / max(1.0, float(img_h))
        interp = cv2.INTER_AREA if det_scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            (in_w, in_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self._run_backend(blob, in_w, in_h)
        fmc = len(self._strides)
        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []

        for idx, stride in enumerate(self._strides):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = net_outs[idx + fmc * 2].reshape(-1, 10) * stride
            feat_h = in_h // stride
            feat_w = in_w // stride
            anchor_centers = self._get_anchors(feat_h, feat_w, stride)
            pos_inds = np.where(scores >= th)[0]
            if pos_inds.size == 0:
                continue
            pos_scores = scores[pos_inds]
            ac = anchor_centers[pos_inds]
            bp = bbox_preds[pos_inds]
            kp = kps_preds[pos_inds]

            x1 = (ac[:, 0] - bp[:, 0]) / det_scale
            y1 = (ac[:, 1] - bp[:, 1]) / det_scale
            x2 = (ac[:, 0] + bp[:, 2]) / det_scale
            y2 = (ac[:, 1] + bp[:, 3]) / det_scale
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            kps = np.empty((pos_inds.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = (ac[:, 0] + kp[:, 2 * k]) / det_scale
                kps[:, k, 1] = (ac[:, 1] + kp[:, 2 * k + 1]) / det_scale

            scores_list.append(pos_scores)
            bboxes_list.append(boxes)
            kpss_list.append(kps)

        if not scores_list:
            return np.empty((0, 15), dtype=np.float32)

        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_kpss = np.concatenate(kpss_list, axis=0)
        keep = self._nms(all_boxes, all_scores, self.nms_threshold)[:max_num]

        rows = np.empty((len(keep), 15), dtype=np.float32)
        for out_i, k_idx in enumerate(keep):
            bx1, by1, bx2, by2 = all_boxes[k_idx]
            rows[out_i, 0] = bx1
            rows[out_i, 1] = by1
            rows[out_i, 2] = max(1.0, bx2 - bx1)
            rows[out_i, 3] = max(1.0, by2 - by1)
            rows[out_i, 4:14] = all_kpss[k_idx].reshape(-1)
            rows[out_i, 14] = float(all_scores[k_idx])
        return rows


class _ArcFaceRecognizer:
    """ArcFace ResNet50 (512-D) extractor (CUDA ORT when available, else OpenVINO CPU accelerated)."""

    def __init__(self, onnx_path: Path) -> None:
        self._ov_compiled: Any = None
        self.session: Any = None
        self.input_name = "input.1"
        self._infer_lock = threading.RLock()
        providers = _preferred_ort_providers()
        if "CUDAExecutionProvider" in providers:
            try:
                so = ort.SessionOptions()
                so.log_severity_level = 3
                sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
                if "CUDAExecutionProvider" in sess.get_providers():
                    self.session = sess
                    self.input_name = self.session.get_inputs()[0].name
            except Exception:
                self.session = None
        if self.session is None:
            try:
                import openvino as ov

                core = ov.Core()
                self._ov_compiled = core.compile_model(str(onnx_path), "CPU")
            except Exception:
                self._ov_compiled = None
        if self.session is None and self._ov_compiled is None:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def align_crop(img_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        src_kps = np.asarray(face_row[4:14], dtype=np.float32).reshape(5, 2)
        m, _ = cv2.estimateAffinePartial2D(src_kps, ARCFACE_DST_112, method=cv2.LMEDS)
        if m is None:
            x, y, w, h = int(face_row[0]), int(face_row[1]), int(face_row[2]), int(face_row[3])
            crop = img_bgr[max(0, y):max(1, y + h), max(0, x):max(1, x + w)]
            return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_CUBIC) if crop.size > 0 else np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.warpAffine(img_bgr, m, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)

    def feature(self, aligned_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        with self._infer_lock:
            if self._ov_compiled is not None:
                out = np.asarray(self._ov_compiled(blob)[self._ov_compiled.output(0)])
            else:
                out = self.session.run(None, {self.input_name: blob})[0]
        return _normalize_vec(out)

    def feature_tta(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Horizontal-flip Test-Time Augmentation to stabilize asymmetric 3/4 downward CCTV profiles."""
        v_raw = self.feature(aligned_bgr)
        flipped = cv2.flip(aligned_bgr, 1)
        v_flip = self.feature(flipped)
        return _normalize_vec(v_raw + v_flip)


class _DeepBodyReID:
    """OpenVINO CPU accelerated OSNet-AIN Person Re-ID (256-D front/side/back appearance embedding)."""

    def __init__(self, xml_path: Path, bin_path: Path) -> None:
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(xml_path), weights=str(bin_path))
        self._compiled = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self._output_port = self._compiled.output(0)
        self._infer_lock = threading.RLock()

    def extract(
        self,
        raw_frame_bgr: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        rh, rw = raw_frame_bgr.shape[:2] if (raw_frame_bgr is not None and raw_frame_bgr.size > 0) else (0, 0)
        if rh < 16 or rw < 16:
            return None
        return self._extract_crop(raw_frame_bgr, bbox_norm, rw, rh)

    def _infer_resized(self, resized_bgr: np.ndarray) -> Optional[np.ndarray]:
        blob = np.transpose(resized_bgr.astype(np.float32), (2, 0, 1))[None, ...]
        with self._infer_lock:
            out = np.asarray(self._compiled(blob)[self._output_port], dtype=np.float32).reshape(-1)
        vec = _normalize_vec(out)
        if vec.shape[0] != BODY_REID_DIM or float(np.linalg.norm(vec)) <= 1e-6:
            return None
        return vec

    def _extract_crop(
        self,
        raw_frame_bgr: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        rw: int,
        rh: int,
    ) -> Optional[np.ndarray]:
        nx1, ny1, nx2, ny2 = bbox_norm
        x1 = max(0, int(math.floor(nx1 * rw)))
        y1 = max(0, int(math.floor(ny1 * rh)))
        x2 = min(rw, int(math.ceil(nx2 * rw)))
        y2 = min(rh, int(math.ceil(ny2 * rh)))
        if (x2 - x1) < 20 or (y2 - y1) < 24:
            return None
        crop = raw_frame_bgr[y1:y2, x1:x2]
        resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
        # FastReID / Market-1501 industrial standard: Horizontal-Flip Symmetric OSNet Embedding
        # Makes left-facing desk profiles and right-facing opposite-side profiles mirror-invariant!
        v_raw = self._infer_resized(resized)
        if v_raw is None:
            return None
        v_flip = self._infer_resized(cv2.flip(resized, 1))
        if v_flip is not None:
            return _normalize_vec(v_raw + v_flip)
        return v_raw

    def extract_dual(
        self,
        raw_frame_bgr: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        kps_norm: Any = None,
        is_subcrop: bool = False,
    ) -> list[np.ndarray]:
        """Extract background-isolated upper-torso, head+shoulders, and lower-body OSNet embeddings.

        When is_subcrop=True (caller already passed a clipped torso / upper-body box), embed the box
        directly without recursively re-slicing it into wall/hair strips.
        """
        if raw_frame_bgr is None or raw_frame_bgr.size == 0:
            return []
        rh, rw = raw_frame_bgr.shape[:2]
        if is_subcrop:
            v_sub = self._extract_crop(raw_frame_bgr, bbox_norm, rw, rh)
            return [v_sub] if v_sub is not None else []
        vecs: list[np.ndarray] = []
        nx1, ny1, nx2, ny2 = bbox_norm
        bw = max(0.02, nx2 - nx1)
        bh = max(0.02, ny2 - ny1)

        # 1. Pose-tight upper torso (strips chair headrest / wall background that causes cross-person swaps)
        upper_box = _torso_box_from_kps(bbox_norm, kps_norm) or (
            nx1 + 0.10 * bw,
            ny1 + 0.08 * bh,
            nx2 - 0.10 * bw,
            min(ny2, ny1 + 0.58 * bh),
        )
        v_upper = self._extract_crop(raw_frame_bgr, upper_box, rw, rh)
        if v_upper is not None:
            vecs.append(v_upper)

        # 2. Occlusion-safe head + upper shoulders crop (works at crowded shared tables)
        head_sh_box = (
            nx1 + 0.08 * bw,
            ny1,
            nx2 - 0.08 * bw,
            min(ny2, ny1 + 0.42 * bh),
        )
        v_head_sh = self._extract_crop(raw_frame_bgr, head_sh_box, rw, rh)
        if v_head_sh is not None:
            vecs.append(v_head_sh)

        # 3. Inner mid-to-lower body crop (critical for standing doorway head-cut-off tracks like Person 4!)
        if bh >= 0.20:
            mid_lower_box = (
                nx1 + 0.12 * bw,
                min(ny2 - 0.04, ny1 + 0.22 * bh),
                nx2 - 0.12 * bw,
                ny2 - 0.04 * bh,
            )
            v_mid = self._extract_crop(raw_frame_bgr, mid_lower_box, rw, rh)
            if v_mid is not None:
                vecs.append(v_mid)

        # Fallback to slightly inset full crop ONLY if tight crops were too small (<20px)
        if not vecs:
            inset_box = (
                nx1 + 0.06 * bw,
                ny1 + 0.04 * bh,
                nx2 - 0.06 * bw,
                ny2 - 0.04 * bh,
            )
            v_full = self._extract_crop(raw_frame_bgr, inset_box, rw, rh)
            if v_full is not None:
                vecs.append(v_full)
        return vecs


def _get_shared_extractors(model_cache_dir: Path) -> tuple[_SCRFDDetector, _ArcFaceRecognizer]:
    global _SHARED_SCRFD, _SHARED_ARCFACE, _SHARED_MODELS_ROOT
    resolved = Path(model_cache_dir).resolve()
    with _SHARED_EXTRACTOR_LOCK:
        if _SHARED_SCRFD is not None and _SHARED_ARCFACE is not None and _SHARED_MODELS_ROOT == resolved:
            return _SHARED_SCRFD, _SHARED_ARCFACE
        det_path, rec_path = ensure_face_models(resolved)
        _SHARED_SCRFD = _SCRFDDetector(det_path, score_threshold=0.40)
        _SHARED_ARCFACE = _ArcFaceRecognizer(rec_path)
        _SHARED_MODELS_ROOT = resolved
        return _SHARED_SCRFD, _SHARED_ARCFACE


def _get_shared_reid_extractor(model_cache_dir: Path) -> Optional[_DeepBodyReID]:
    global _SHARED_REID, _SHARED_REID_FAILED
    resolved = Path(model_cache_dir).resolve()
    with _SHARED_EXTRACTOR_LOCK:
        if _SHARED_REID is not None:
            return _SHARED_REID
        if _SHARED_REID_FAILED:
            return None
        paths = ensure_reid_model(resolved)
        if paths is None:
            _SHARED_REID_FAILED = True
            return None
        try:
            _SHARED_REID = _DeepBodyReID(paths[0], paths[1])
            return _SHARED_REID
        except Exception as exc:
            logger.warning("Failed to initialize OpenVINO OSNet Re-ID: %s", exc)
            _SHARED_REID_FAILED = True
            return None


def _torso_box_from_kps(
    bbox_norm: tuple[float, float, float, float],
    kps_norm: Any,
) -> Optional[tuple[float, float, float, float]]:
    """Return a pose-tight normalized (x1, y1, x2, y2) upper-torso box strictly around shoulders..hips."""
    if kps_norm is None or len(kps_norm) < 13:
        return None
    sh_pts = [
        (float(kps_norm[i][0]), float(kps_norm[i][1]))
        for i in (5, 6)
        if float(kps_norm[i][2]) >= 0.25
    ]
    if len(sh_pts) != 2:
        return None
    nx1, ny1, nx2, ny2 = bbox_norm
    bw = max(0.02, nx2 - nx1)
    bh = max(0.02, ny2 - ny1)
    hip_pts = [
        (float(kps_norm[i][0]), float(kps_norm[i][1]))
        for i in (11, 12)
        if float(kps_norm[i][2]) >= 0.25
    ]
    sx_min = min(p[0] for p in sh_pts)
    sx_max = max(p[0] for p in sh_pts)
    sy_min = min(p[1] for p in sh_pts)
    sh_span = max(0.025, sx_max - sx_min, bw * 0.35)
    tx1 = max(nx1, sx_min - 0.22 * sh_span)
    tx2 = min(nx2, sx_max + 0.22 * sh_span)
    ty1 = max(ny1, sy_min - 0.18 * sh_span)
    if hip_pts:
        ty2 = min(ny2, max(p[1] for p in hip_pts) + 0.10 * bh)
    else:
        ty2 = min(ny2, sy_min + 0.52 * bh)
    if (tx2 - tx1) >= 0.02 and (ty2 - ty1) >= 0.03:
        return (tx1, ty1, tx2, ty2)
    return None


def _is_back_turned_pose(kps_norm: Any) -> bool:
    """Return True when person faces away (~150-180°), rejecting sharp 1-ear side profiles while catching noisy back-of-head ear dots."""
    if kps_norm is None or len(kps_norm) < 7:
        return False
    shoulders_ok = float(kps_norm[5][2]) >= 0.25 or float(kps_norm[6][2]) >= 0.25
    if not shoulders_ok:
        return False
    nose_vis = float(kps_norm[0][2])
    eyes_vis = max(float(kps_norm[1][2]), float(kps_norm[2][2]))
    l_ear, r_ear = float(kps_norm[3][2]), float(kps_norm[4][2])
    max_ear, min_ear = max(l_ear, r_ear), min(l_ear, r_ear)
    if nose_vis >= 0.16 or eyes_vis >= 0.16:
        return False
    # Sharp side profile: one ear clearly visible, opposite ear hidden -> NOT back-turned
    if max_ear > 0.50 and min_ear < 0.25:
        return False
    return max_ear <= 0.50 or min_ear >= 0.25


def _classify_pose_view_bucket(kps_norm: Any) -> str:
    """Classify person orientation into 'front', 'side', or 'back' for balanced 360° Re-ID gallery slots."""
    if _is_back_turned_pose(kps_norm):
        return "back"
    if kps_norm is None or len(kps_norm) < 7:
        return "front"
    nose_vis = float(kps_norm[0][2])
    l_eye, r_eye = float(kps_norm[1][2]), float(kps_norm[2][2])
    l_ear, r_ear = float(kps_norm[3][2]), float(kps_norm[4][2])
    # Single-eye or single-ear visibility asymmetry strongly indicates 55°-90° side view
    # Align min_ear < 0.25 with _is_back_turned_pose so [0.18, 0.25) never falls into a dead zone!
    eye_asym = (max(l_eye, r_eye) >= 0.30 and min(l_eye, r_eye) < 0.20)
    ear_asym = (max(l_ear, r_ear) >= 0.35 and min(l_ear, r_ear) < 0.25)
    if nose_vis < 0.25 or eye_asym or ear_asym:
        return "side"
    if float(kps_norm[5][2]) >= 0.25 and float(kps_norm[6][2]) >= 0.25:
        sh_w = abs(float(kps_norm[6][0]) - float(kps_norm[5][0]))
        sh_mid_x = 0.5 * (float(kps_norm[5][0]) + float(kps_norm[6][0]))
        if sh_w > 0.015 and abs(float(kps_norm[0][0]) - sh_mid_x) > 0.38 * sh_w:
            return "side"
    return "front"


def _has_valid_human_pose(
    kps_norm: Any,
    bbox_norm: Optional[tuple[float, float, float, float]] = None,
    allow_doorway_cropped: bool = False,
) -> bool:
    """Return True when keypoints contain valid human upper-body landmarks (or head-cropped standing doorway pose)."""
    if kps_norm is not None and len(kps_norm) >= 11:
        upper_valid = sum(1 for i in range(11) if float(kps_norm[i][2]) >= 0.25)
        sh_or_head = any(float(kps_norm[i][2]) >= 0.25 for i in (0, 1, 2, 3, 4, 5, 6))
        if upper_valid >= 2 and sh_or_head:
            return True
        if allow_doorway_cropped and len(kps_norm) >= 15:
            body_valid = sum(1 for i in range(5, 15) if float(kps_norm[i][2]) >= 0.22)
            if body_valid >= 2:
                return True
    if allow_doorway_cropped and bbox_norm is not None:
        bw = max(0.01, float(bbox_norm[2] - bbox_norm[0]))
        bh = max(0.01, float(bbox_norm[3] - bbox_norm[1]))
        if float(bbox_norm[1]) <= 0.05 and bh >= 0.20 and (bh / bw) >= 1.15:
            return True
    return False


def _extract_bbox_clothing_sig(
    frame_bgr: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    kps_norm: Any = None,
) -> Optional[np.ndarray]:
    """Extract lighting-robust clothing HSV signature from pose-tight torso or upper-mid doorway crop."""
    tsig = extract_pose_torso_signature(frame_bgr, kps_norm)
    if tsig is not None:
        return tsig
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    rh, rw = frame_bgr.shape[:2]
    nx1, ny1, nx2, ny2 = bbox_norm
    bw = max(0.02, nx2 - nx1)
    bh = max(0.02, ny2 - ny1)
    x1 = max(0, int(round((nx1 + 0.18 * bw) * rw)))
    x2 = min(rw, int(round((nx2 - 0.18 * bw) * rw)))
    y1 = max(0, int(round((ny1 + 0.14 * bh) * rh)))
    y2 = min(rh, int(round((ny1 + 0.62 * bh) * rh)))
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None
    roi = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Use the EXACT same 3-strip [12, 4, 4] HSV bin layout (576-D) as extract_pose_torso_signature
    # so bbox-fallback signatures and pose-anchored signatures live in the same cosine space!
    ch = roi.shape[0]
    parts: list[np.ndarray] = []
    for s in range(3):
        r0 = (s * ch) // 3
        r1 = ((s + 1) * ch) // 3 if s < 2 else ch
        sub = hsv[r0:r1]
        if sub.size == 0:
            return None
        hist = cv2.calcHist([sub], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
        parts.append(_normalize_vec(hist))
    return _normalize_vec(np.concatenate(parts, axis=0))


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    flat = vec.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-6:
        return flat
    return (flat / norm).astype(np.float32)


def _enhance_dark_face_roi(bgr: np.ndarray) -> np.ndarray:
    """Apply gentle LAB CLAHE only when face ROI is underexposed."""
    if bgr is None or bgr.size == 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if float(np.median(l_ch)) >= 92.0:
        return bgr
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def extract_face_embedding_from_image(
    img_bgr: np.ndarray,
    model_cache_dir: Path,
    score_threshold: float = 0.45,
    min_face_px: int = 14,
) -> dict[str, Any]:
    """Detect primary face with InsightFace SCRFD and extract 512-D ArcFace embedding + thumbnail."""
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Invalid or empty image uploaded.")

    detector, recognizer = _get_shared_extractors(model_cache_dir)

    work = img_bgr
    h, w = work.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1280:
        scale = 1280.0 / float(max_dim)
        work = cv2.resize(
            work,
            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    elif min(h, w) < 192:
        scale = 256.0 / float(max(1, min(h, w)))
        work = cv2.resize(
            work,
            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    work = _enhance_dark_face_roi(work)
    wh, ww = work.shape[:2]

    orig_work = work
    faces = detector.detect(orig_work, input_size=(480, 480), score_threshold=score_threshold, max_num=20)
    if len(faces) == 0 or float(np.max(faces[:, -1])) < 0.55:
        pad = max(32, int(round(0.35 * max(wh, ww))))
        best_score = float(np.max(faces[:, -1])) if len(faces) > 0 else -1.0
        for btype, bkwargs in (
            (cv2.BORDER_REPLICATE, {}),
            (cv2.BORDER_CONSTANT, {"value": (128, 128, 128)}),
        ):
            padded = cv2.copyMakeBorder(orig_work, pad, pad, pad, pad, btype, **bkwargs)
            pad_faces = detector.detect(
                padded,
                input_size=(480, 480),
                score_threshold=max(0.16, score_threshold - 0.22),
                max_num=20,
            )
            if len(pad_faces) > 0:
                ps = float(np.max(pad_faces[:, -1]))
                if ps > best_score:
                    best_score = ps
                    work = padded
                    wh, ww = work.shape[:2]
                    faces = pad_faces
                    if best_score >= 0.55:
                        break

    if len(faces) == 0:
        raise ValueError("No face detected in photo. Please upload a clearer front or angled face photo.")

    best_face = max(
        faces,
        key=lambda f: float(f[-1]) * math.sqrt(max(1.0, float(f[2]) * float(f[3]))),
    )
    fx, fy, fw, fh = int(best_face[0]), int(best_face[1]), int(best_face[2]), int(best_face[3])
    face_score = float(best_face[-1])
    if fw < min_face_px or fh < min_face_px:
        raise ValueError("Detected face is too small/blurry. Please crop closer to the face.")

    aligned = recognizer.align_crop(work, best_face)
    emb = recognizer.feature(aligned)

    pad_x = int(fw * 0.25)
    pad_y = int(fh * 0.25)
    cx1 = max(0, fx - pad_x)
    cy1 = max(0, fy - pad_y)
    cx2 = min(ww, fx + fw + pad_x)
    cy2 = min(wh, fy + fh + pad_y)
    crop = work[cy1:cy2, cx1:cx2]
    thumb = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA) if crop.size > 0 else aligned
    ok_enc, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    thumb_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""

    return {
        "embedding": [round(float(v), 6) for v in emb.tolist()],
        "face_score": round(face_score, 3),
        "face_width_px": fw,
        "face_height_px": fh,
        "face_count": int(len(faces)),
        "thumbnail_b64": thumb_b64,
    }


def detect_live_faces_for_enrollment(
    frame_bgr: np.ndarray,
    model_cache_dir: Path,
    score_threshold: float = 0.36,
    min_face_px: int = 16,
    max_faces: int = 12,
) -> list[dict[str, Any]]:
    """Detect all usable faces in a live CCTV snapshot and return padded crops for 1-click enrollment."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    detector, _ = _get_shared_extractors(model_cache_dir)
    h, w = frame_bgr.shape[:2]
    work = frame_bgr
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 1280:
        scale = 1280.0 / float(max_dim)
        work = cv2.resize(
            frame_bgr,
            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    wh, ww = work.shape[:2]
    faces = detector.detect(work, input_size=(640, 640), score_threshold=score_threshold, max_num=max_faces)
    out: list[dict[str, Any]] = []
    for idx, f in enumerate(faces):
        fx_w, fy_w, fw_w, fh_w = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        fx = int(round(fx_w / scale))
        fy = int(round(fy_w / scale))
        fw = int(round(fw_w / scale))
        fh = int(round(fh_w / scale))
        if fw < min_face_px or fh < min_face_px:
            continue
        pad_x = int(round(fw * 0.45))
        pad_y = int(round(fh * 0.45))
        cx1 = max(0, fx - pad_x)
        cy1 = max(0, fy - pad_y)
        cx2 = min(w, fx + fw + pad_x)
        cy2 = min(h, fy + fh + pad_y)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        # Upscale small overhead CCTV faces to clean 224px JPEG so re-enrollment extracts sharp ArcFace features
        ch, cw = crop.shape[:2]
        if max(ch, cw) < 224:
            up = 224.0 / float(max(1, max(ch, cw)))
            crop = cv2.resize(crop, (int(round(cw * up)), int(round(ch * up))), interpolation=cv2.INTER_CUBIC)
        ok_enc, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok_enc:
            continue
        out.append(
            {
                "index": idx,
                "bbox_norm": [
                    round(max(0.0, fx / float(max(1, w))), 4),
                    round(max(0.0, fy / float(max(1, h))), 4),
                    round(min(1.0, (fx + fw) / float(max(1, w))), 4),
                    round(min(1.0, (fy + fh) / float(max(1, h))), 4),
                ],
                "score": round(float(f[-1]), 3),
                "width_px": fw,
                "height_px": fh,
                "crop_b64": f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}",
            }
        )
    out.sort(key=lambda item: item["bbox_norm"][0])
    return out


@dataclass
class _EnrolledProfile:
    employee_id: int
    name: str
    role: str
    base_embeddings: np.ndarray  # [K, 128], L2-normalized enrolled photos
    embeddings: np.ndarray       # [K + S, 128], base + verified intra-session CCTV desk angles
    centroid: np.ndarray         # [128], L2-normalized mean
    gender: str = ""
    session_embeddings: list[np.ndarray] = field(default_factory=list)
    torso_signatures: list[np.ndarray] = field(default_factory=list)
    body_embeddings: list[np.ndarray] = field(default_factory=list)
    body_view_buckets: list[str] = field(default_factory=list)


@dataclass
class _TrackIdentityState:
    locked_emp_id: Optional[int] = None
    locked_name: str = ""
    locked_role: str = ""
    locked_conf: float = 0.0
    last_verified_at: float = 0.0
    mismatch_strikes: int = 0
    candidate_emp_id: Optional[int] = None
    candidate_hits: int = 0
    candidate_misses: int = 0
    torso_emp_id: Optional[int] = None
    torso_hits: int = 0
    body_reid_emp_id: Optional[int] = None
    body_reid_hits: int = 0
    locked_by_torso: bool = False
    locked_by_anchor: bool = False
    locked_by_body_reid: bool = False
    strong_face_verified: bool = False
    first_seen_at: float = 0.0
    candidate_first_at: float = -999.0
    candidate_last_at: float = -999.0
    last_checked_at: float = -999.0
    last_roi_at: float = -999.0
    last_body_sample_at: float = -999.0
    last_seen_at: float = 0.0
    had_face_mismatch: bool = False
    had_face_mismatch_at: float = -999.0
    face_emb_history: list[np.ndarray] = field(default_factory=list)
    last_bbox: Optional[tuple[float, float, float, float]] = None
    last_body_vecs: list[np.ndarray] = field(default_factory=list)
    reid_low_strikes: int = 0
    last_hires_head_retry_at: float = -999.0
    prev_anchor_xy: Optional[tuple[float, float]] = None
    no_face_streak: int = 0
    id_reason: str = ""
    unknown_cluster_id: str = ""
    is_steep_side_face: bool = False
    face_detected_ever: bool = False
    face_vetoed_emps: dict[int, int] = field(default_factory=dict)
    face_mismatch_count: int = 0
    face_verify_hits: int = 0
    last_head_xy: Optional[tuple[float, float]] = None
    last_upper_body_vecs: list[np.ndarray] = field(default_factory=list)
    last_torso_sig: Optional[np.ndarray] = None
    emerged_from_inner_door: bool = False
    spawn_foot_xy: Optional[tuple[float, float]] = None
    foot_history: list[tuple[Any, ...]] = field(default_factory=list)
    last_best_shot_sig: int = 0


def _face_geometry(face: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return (fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio) — roll- and scale-invariant."""
    fw, fh = float(face[2]), float(face[3])
    det_score = float(face[-1])
    lex, ley = float(face[4]), float(face[5])
    rex, rey = float(face[6]), float(face[7])
    nx, ny = float(face[8]), float(face[9])
    lmy, rmy = float(face[11]), float(face[13])
    inter_eye = math.hypot(rex - lex, rey - ley)
    eye_span = inter_eye / max(1e-3, fw)
    eye_mid_x = (lex + rex) * 0.5
    yaw_ratio = abs(nx - eye_mid_x) / max(1e-3, inter_eye)
    eye_y = (ley + rey) * 0.5
    mouth_y = (lmy + rmy) * 0.5
    pitch_ratio = (ny - eye_y) / max(1e-3, mouth_y - eye_y)
    return fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio


def _is_usable_face(
    face: np.ndarray,
    min_face_px: float = 14.0,
    min_det: float = 0.42,
) -> bool:
    """Layer 2 Quality Gate: allow 14px+ doorway and 75-90° side CCTV faces while rejecting broken landmarks."""
    fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio = _face_geometry(face)
    if fw < min_face_px or fh < min_face_px or det_score < min_det:
        return False
    if eye_span < 0.04 or yaw_ratio > 4.5:
        return False
    p_lo, p_hi = (0.05, 0.96) if yaw_ratio > 1.2 else (0.12, 0.92)
    if not (p_lo <= pitch_ratio <= p_hi):
        return False
    return True


def _is_lockable_face(face: np.ndarray, scale: float = 1.0, min_face_px: float = 14.0) -> bool:
    """Biometric Pose-Cone Gate: allows front, 3/4, and clean 2-eye side pass-bys while rejecting collapsed 1-eye ear/hair stretches."""
    fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio = _face_geometry(face)
    eff_scale = max(0.25, float(scale))
    min_px = float(min_face_px) * eff_scale
    min_det = 0.32 if eff_scale >= 2.0 else (0.38 if eff_scale >= 1.5 else 0.44)
    if yaw_ratio > 1.2:
        p_lo, p_hi = (0.05, 0.96)
    elif eff_scale >= 2.0:
        p_lo, p_hi = (0.10, 0.95)
    elif eff_scale >= 1.5:
        p_lo, p_hi = (0.14, 0.90)
    else:
        p_lo, p_hi = (0.18, 0.86)
    if fw < min_px or fh < min_px or det_score < min_det:
        return False
    if eye_span < 0.04 or yaw_ratio > 4.2:
        return False
    if not (p_lo <= pitch_ratio <= p_hi):
        return False
    return True


def _is_clear_unlock_face(face: np.ndarray, scale: float = 1.0) -> bool:
    """Clear frontal/semi-frontal check required before unlocking an un-enrolled mismatch hypothesis."""
    fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio = _face_geometry(face)
    min_px = 18.0 * max(0.25, float(scale))
    if fw < min_px or fh < min_px or det_score < 0.62:
        return False
    if eye_span < 0.21 or yaw_ratio > 0.80:
        return False
    if not (0.24 <= pitch_ratio <= 0.80):
        return False
    return True


def _is_strict_frontal_clear_face(face: np.ndarray, scale: float = 1.0) -> bool:
    """High-clarity frontal face check required before unlocking a strongly verified employee."""
    fw, fh, det_score, eye_span, yaw_ratio, pitch_ratio = _face_geometry(face)
    min_px = 20.0 * max(0.25, float(scale))
    if fw < min_px or fh < min_px or det_score < 0.65:
        return False
    if eye_span < 0.23 or yaw_ratio > 0.68:
        return False
    if not (0.24 <= pitch_ratio <= 0.80):
        return False
    return True


def _enhance_head_roi(crop_bgr: np.ndarray) -> np.ndarray:
    """Mild luminance CLAHE on backlit doorway/desk head ROIs so YuNet reads shadowed eyes cleanly."""
    try:
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        l_enh = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    except Exception:
        return crop_bgr


def _trim_outlier_embeddings(valid_vecs: list[np.ndarray]) -> np.ndarray:
    """Exclude tilted/corrupted outlier enrollment vectors so only the clean identity cluster matches."""
    stacked = np.stack(valid_vecs, axis=0)
    n = len(stacked)
    if n < 3:
        return stacked
    sim_mat = stacked @ stacked.T
    peer_means = (sim_mat.sum(axis=1) - 1.0) / float(n - 1)
    keep_idx = [i for i in range(n) if float(peer_means[i]) >= 0.22]
    if len(keep_idx) >= 2:
        return stacked[keep_idx]
    top2 = np.argsort(peer_means)[::-1][:2]
    return stacked[top2]


def extract_pose_torso_signature(
    raw_frame_bgr: np.ndarray,
    kps_norm: Any,
) -> Optional[np.ndarray]:
    """Extract normalized 3-strip HSV upper-torso descriptor anchored to COCO shoulders (5, 6) & hips (11, 12).

    Handles 90° side-profile foreshortening where left/right shoulder pixel distance collapses by 3-5x
    by anchoring torso depth to shoulder->hip height so the crop covers actual chest/jacket clothing.
    """
    if raw_frame_bgr is None or raw_frame_bgr.size == 0 or kps_norm is None:
        return None
    if len(kps_norm) <= 6:
        return None
    lsh, rsh = kps_norm[5], kps_norm[6]
    l_ok = float(lsh[2]) >= 0.25
    r_ok = float(rsh[2]) >= 0.25
    if not (l_ok or r_ok):
        return None
    h, w = raw_frame_bgr.shape[:2]
    if l_ok and r_ok:
        lx, ly = float(lsh[0]) * w, float(lsh[1]) * h
        rx, ry = float(rsh[0]) * w, float(rsh[1]) * h
        sh_w = math.hypot(lx - rx, ly - ry)
        scx, scy = (lx + rx) * 0.5, (ly + ry) * 0.5
    else:
        only_sh = lsh if l_ok else rsh
        scx, scy = float(only_sh[0]) * w, float(only_sh[1]) * h
        sh_w = 0.0
    hip_ys: list[float] = []
    if len(kps_norm) >= 13:
        for h_idx in (11, 12):
            if float(kps_norm[h_idx][2]) >= 0.25:
                hip_ys.append(float(kps_norm[h_idx][1]) * h)
    torso_h = max(0.0, (sum(hip_ys) / len(hip_ys)) - scy) if hip_ys else 0.0
    # Guard foreshortened 90° side profiles: use shoulder->hip torso span when shoulder width collapses
    eff_w = max(sh_w, 0.48 * torso_h)
    eff_h = max(1.03 * sh_w, 0.78 * torso_h)
    if eff_w < 16.0 or eff_h < 16.0:
        return None
    y1 = max(0, int(round(scy + 0.10 * eff_h)))
    y2 = min(h, int(round(scy + 1.12 * eff_h)))
    x1 = max(0, int(round(scx - 0.52 * eff_w)))
    x2 = min(w, int(round(scx + 0.52 * eff_w)))
    if (y2 - y1) < 12 or (x2 - x1) < 12:
        return None
    crop = raw_frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch = crop.shape[0]
    parts: list[np.ndarray] = []
    for s in range(3):
        r0 = (s * ch) // 3
        r1 = ((s + 1) * ch) // 3 if s < 2 else ch
        sub = hsv[r0:r1]
        if sub.size == 0:
            return None
        hist = cv2.calcHist([sub], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
        hist = _normalize_vec(hist)
        parts.append(hist)
    return _normalize_vec(np.concatenate(parts, axis=0))


def _bbox_norm_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _point_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _polygon_edge_distance(pt: tuple[float, float], poly: list[list[float]]) -> float:
    """Return 0.0 if normalized pt is inside polygon, else minimum edge distance."""
    if len(poly) < 3:
        return float("inf")
    px, py = float(pt[0]), float(pt[1])
    inside = False
    min_d = float("inf")
    n = len(poly)
    for i in range(n):
        j = (i - 1) % n
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if (yi > py) != (yj > py) and px < ((xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        d = _point_segment_dist(px, py, xi, yi, xj, yj)
        if d < min_d:
            min_d = d
    return 0.0 if inside else min_d


def _point_near_polygon(pt: tuple[float, float], poly: list[list[float]], margin: float = 0.08) -> bool:
    """True if normalized pt lies inside polygon or within normalized edge margin."""
    return _polygon_edge_distance(pt, poly) <= margin


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if 2D segments a1-a2 and b1-b2 intersect (including endpoints)."""
    def _orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def _on_seg(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return (
            min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
            and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
        )

    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return True
    if abs(o1) <= 1e-6 and _on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-6 and _on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-6 and _on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-6 and _on_seg(b1, a2, b2):
        return True
    return False


def _segment_intersects_polygon(
    a: tuple[float, float],
    b: tuple[float, float],
    poly: list[list[float]],
) -> bool:
    """Return True if segment a->b enters or crosses polygon."""
    if len(poly) < 3:
        return False
    if _polygon_edge_distance(a, poly) == 0.0 or _polygon_edge_distance(b, poly) == 0.0:
        return True
    n = len(poly)
    for i in range(n):
        p1 = (float(poly[i][0]), float(poly[i][1]))
        p2 = (float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1]))
        if _segments_intersect(a, b, p1, p2):
            return True
    return False


def _sample_box_door_distance(sample: tuple[Any, ...], poly: list[list[float]]) -> float:
    """Ultra-dynamic 4-point body + TRUE polygon overlap door distance (no AABB corner inflation)."""
    cx_s = float(sample[0])
    foot_y_s = float(sample[1])
    d_foot = _polygon_edge_distance((cx_s, foot_y_s), poly)
    if len(sample) < 4:
        return d_foot
    d_torso = _polygon_edge_distance((cx_s, float(sample[3])), poly)
    best_d = min(d_foot, d_torso)
    if best_d == 0.0 or len(sample) < 5 or sample[4] is None:
        return best_d
    bx1, by1, bx2, by2 = sample[4]
    bw_s = max(0.02, bx2 - bx1)
    bh_s = max(0.02, by2 - by1)
    d_head = _polygon_edge_distance((cx_s, by1 + 0.14 * bh_s), poly)
    d_mid = _polygon_edge_distance((cx_s, 0.5 * (by1 + by2)), poly)
    best_d = min(best_d, d_head, d_mid)
    if best_d == 0.0:
        return 0.0
    # True polygon overlap check via 3x3 interior bbox grid (>=1 cell = ~11% actual polygon overlap)
    # Eliminates AABB corner false hits on diagonal/perspective door frames!
    for gx in (0.20, 0.50, 0.80):
        px = bx1 + gx * bw_s
        for gy in (0.20, 0.50, 0.80):
            py = by1 + gy * bh_s
            if _polygon_edge_distance((px, py), poly) == 0.0:
                return 0.0
    return best_d


class FaceAttendanceMatcher:
    """Matches live ByteTrack persons against SFace embeddings with 5-layer anti-false-match guards."""

    def __init__(self, model_cache_dir: Path) -> None:
        self.model_cache_dir = Path(model_cache_dir)
        self._lock = threading.Lock()
        self._profiles: dict[int, _EnrolledProfile] = {}
        self._track_states: dict[int, _TrackIdentityState] = {}
        self._employee_anchors: dict[
            int, tuple[float, float, tuple[float, float, float, float], float, float]
        ] = {}
        self._persisted_seat_memory: dict[int, tuple[tuple[float, float, float, float], float]] = {}
        self._reloaded_seat_emp_ids: set[int] = set()
        self._startup_wall_ts: float = time.time()
        self._seat_persist_last_ts: dict[int, float] = {}
        self._anchor_empty_since: dict[int, float] = {}
        self._negative_torso_sigs: list[np.ndarray] = []
        self._negative_body_embs: list[np.ndarray] = []
        self._face_verified_today: set[int] = set()
        self._lost_verified_tracks: dict[int, dict[str, Any]] = {}
        self._unknown_clusters: list[tuple[str, list[np.ndarray], Optional[np.ndarray]]] = []
        self._emp_trajectories: dict[int, list[tuple[float, float, float]]] = {}
        self._emp_last_tid: dict[int, int] = {}
        self._departed_main_door_emps: set[int] = set()
        self._inner_room_emps: set[int] = set()
        self._recent_main_exit_ts: dict[int, float] = {}
        self._processed_unlocked_exit_tids: set[int] = set()
        self._exit_gate_configured: bool = False
        self._dirty_cache_emp_ids: set[int] = set()
        self._recently_cleared_tids: set[int] = set()
        self._retired_door_tids: set[int] = set()
        self._cache_date_str: str = datetime.now().strftime("%Y-%m-%d")
        self._detector: Any = None
        self._roi_detector: Any = None
        self._recognizer: Any = None
        self._body_reid: Optional[_DeepBodyReID] = None
        self._reid_init_attempted: bool = False
        self._det_size: tuple[int, int] = (0, 0)
        self._init_failed: bool = False

    def _extract_reid_dual(
        self,
        raw_frame_bgr: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        kps_norm: Any = None,
        is_subcrop: bool = False,
    ) -> list[np.ndarray]:
        if self._body_reid is None:
            return []
        if isinstance(self._body_reid, _DeepBodyReID):
            return self._body_reid.extract_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_norm, is_subcrop=is_subcrop) or []
        return self._body_reid.extract_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_norm) or []

    def _ensure_runtime(self) -> bool:
        if self._init_failed:
            return False
        if not self._reid_init_attempted:
            self._reid_init_attempted = True
            self._body_reid = _get_shared_reid_extractor(self.model_cache_dir)
        if self._detector is not None and self._recognizer is not None:
            return True
        try:
            det, rec = _get_shared_extractors(self.model_cache_dir)
            self._detector = det
            self._roi_detector = det
            self._recognizer = rec
            self._det_size = (640, 640)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize InsightFace SCRFD/ArcFace runtime: %s", exc)
            self._init_failed = True
            return False

    def reload_employees(self, employees_payload: list[dict[str, Any]]) -> int:
        """Load active employee embeddings (512-D ArcFace, or 128-D legacy fallback) pushed by Backend API."""
        new_profiles: dict[int, _EnrolledProfile] = {}
        verified_today_to_add: set[int] = set()
        seats_to_restore: dict[int, tuple[tuple[float, float, float, float], float]] = {}
        with self._lock:
            prev_profiles_snap = dict(self._profiles)
        for item in employees_payload:
            if not item.get("active", True):
                continue
            raw_embs = item.get("face_embeddings") or []
            vecs_512 = []
            vecs_128 = []
            for vec in raw_embs:
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if np.linalg.norm(arr) <= 1e-6:
                    continue
                if arr.shape[0] == EMBEDDING_DIM:
                    vecs_512.append(_normalize_vec(arr))
                elif arr.shape[0] == 128:
                    vecs_128.append(_normalize_vec(arr))
            valid_vecs = vecs_512 if vecs_512 else vecs_128
            if not valid_vecs:
                continue
            prof_dim = valid_vecs[0].shape[0]
            emp_id = int(item["id"])
            base_stacked = _trim_outlier_embeddings(valid_vecs)
            prev_prof = prev_profiles_snap.get(emp_id)
            preserved_session: list[np.ndarray] = []
            preserved_torsos: list[np.ndarray] = []
            preserved_bodies: list[np.ndarray] = []
            preserved_buckets: list[str] = []
            if (
                prev_prof is not None
                and len(prev_prof.base_embeddings) == len(base_stacked)
                and prev_prof.centroid.shape[0] == prof_dim
            ):
                preserved_session = list(prev_prof.session_embeddings)
                preserved_torsos = list(prev_prof.torso_signatures)
                preserved_bodies = list(prev_prof.body_embeddings)
                if len(prev_prof.body_view_buckets) == len(preserved_bodies):
                    preserved_buckets = list(prev_prof.body_view_buckets)
                else:
                    preserved_buckets = ["front"] * len(preserved_bodies)

            # Merge backend-persisted same-day face, torso & 360 body embeddings
            base_cent = _normalize_vec(base_stacked.mean(axis=0))
            for raw_df in (item.get("daily_face_embeddings") or []):
                arr = np.asarray(raw_df, dtype=np.float32).reshape(-1)
                if arr.shape[0] == prof_dim and np.linalg.norm(arr) > 1e-6:
                    nv = _normalize_vec(arr)
                    if float(base_cent @ nv) < 0.36:
                        continue
                    if not preserved_session or float(np.max(np.stack(preserved_session, axis=0) @ nv)) < 0.95:
                        if len(preserved_session) < 10:
                            preserved_session.append(nv)
            for raw_dt in (item.get("daily_torso_signatures") or []):
                arr = np.asarray(raw_dt, dtype=np.float32).reshape(-1)
                if arr.shape[0] == 576 and np.linalg.norm(arr) > 1e-6:
                    nv = _normalize_vec(arr)
                    if not preserved_torsos or float(np.max(np.stack(preserved_torsos, axis=0) @ nv)) < 0.95:
                        if len(preserved_torsos) < 6:
                            preserved_torsos.append(nv)
            for raw_db in (item.get("daily_body_embeddings") or []):
                arr = np.asarray(raw_db, dtype=np.float32).reshape(-1)
                if arr.shape[0] == BODY_REID_DIM and np.linalg.norm(arr) > 1e-6:
                    nv = _normalize_vec(arr)
                    if not preserved_bodies or float(np.max(np.stack(preserved_bodies, axis=0) @ nv)) < 0.94:
                        if len(preserved_bodies) < 24:
                            preserved_bodies.append(nv)
                            preserved_buckets.append("front")
            # Outlier-trim daily torso signatures so mixed chair/background crops cannot hijack coworkers
            if len(preserved_torsos) >= 3:
                t_mat = np.stack(preserved_torsos, axis=0)
                t_sim = t_mat @ t_mat.T
                t_means = (t_sim.sum(axis=1) - 1.0) / float(len(preserved_torsos) - 1)
                kept_t = [preserved_torsos[i] for i in range(len(preserved_torsos)) if float(t_means[i]) >= 0.42]
                if len(kept_t) >= 2:
                    preserved_torsos = kept_t

            if preserved_session or preserved_bodies:
                verified_today_to_add.add(emp_id)

            raw_seat = item.get("last_seat_bbox") or []
            raw_seat_ts = float(item.get("last_seat_ts") or 0.0)
            if isinstance(raw_seat, (list, tuple)) and len(raw_seat) == 4 and raw_seat_ts > 0.0:
                seats_to_restore[emp_id] = (
                    (float(raw_seat[0]), float(raw_seat[1]), float(raw_seat[2]), float(raw_seat[3])),
                    raw_seat_ts,
                )

            all_vecs = (
                np.vstack([base_stacked, np.stack(preserved_session, axis=0)])
                if preserved_session
                else base_stacked
            )
            centroid = _normalize_vec(all_vecs.mean(axis=0))
            new_profiles[emp_id] = _EnrolledProfile(
                employee_id=emp_id,
                name=str(item["name"]),
                role=str(item.get("role", "employee")),
                base_embeddings=base_stacked,
                embeddings=all_vecs,
                centroid=centroid,
                gender=str(item.get("gender") or ""),
                session_embeddings=preserved_session,
                torso_signatures=preserved_torsos,
                body_embeddings=preserved_bodies,
                body_view_buckets=preserved_buckets if len(preserved_buckets) == len(preserved_bodies) else ["front"] * len(preserved_bodies),
            )

        with self._lock:
            self._face_verified_today.update(verified_today_to_add)
            for se_id, se_val in seats_to_restore.items():
                self._persisted_seat_memory[se_id] = se_val
                self._reloaded_seat_emp_ids.add(se_id)
            prev_base_counts = {eid: len(p.base_embeddings) for eid, p in self._profiles.items()}
            roster_changed = any(
                (eid not in prev_base_counts) or (len(p.base_embeddings) != prev_base_counts[eid])
                for eid, p in new_profiles.items()
            )
            self._profiles = new_profiles
            if roster_changed:
                # Newly enrolled / updated staff: clear negative pools that could have captured them before enrollment
                self._negative_body_embs.clear()
                self._negative_torso_sigs.clear()
                self._unknown_clusters.clear()
            else:
                for p_n in new_profiles.values():
                    self._prune_negative_pools_for_profile_unlocked(p_n)
            for eid in list(self._employee_anchors.keys()):
                if eid not in new_profiles:
                    self._employee_anchors.pop(eid, None)
            for st in self._track_states.values():
                if st.locked_emp_id is not None and st.locked_emp_id not in new_profiles:
                    self._clear_lock(st)
                elif st.locked_emp_id in new_profiles:
                    prof = new_profiles[st.locked_emp_id]
                    st.locked_name = prof.name
                    st.locked_role = prof.role
                elif roster_changed and st.locked_emp_id is None:
                    # Newly enrolled or updated employee photo: clear stale 'face did not match' / veto state
                    # on unlocked tracks (e.g. Person 3) so they re-evaluate immediately on the very next frame!
                    st.had_face_mismatch = False
                    st.face_mismatch_count = 0
                    st.face_vetoed_emps.clear()
                    st.last_checked_at = -999.0
                    st.last_roi_at = -999.0
                    st.id_reason = ""
        return len(new_profiles)

    def ingest_peer_daily_caches(self, caches: list[dict[str, Any]]) -> int:
        """Merge freshly learned same-day face/torso/body vectors from a paired camera (e.g. Entrance -> Floor) in RAM."""
        if not caches:
            return 0
        self._rollover_if_new_day()
        merged_count = 0
        with self._lock:
            for item in caches:
                eid = int(item.get("employee_id", 0))
                prof = self._profiles.get(eid)
                if prof is None:
                    continue
                prof_dim = prof.centroid.shape[0]
                base_cent = _normalize_vec(prof.base_embeddings.mean(axis=0))
                changed = False
                for raw_df in (item.get("daily_face_embeddings") or []):
                    arr = np.asarray(raw_df, dtype=np.float32).reshape(-1)
                    if arr.shape[0] == prof_dim and np.linalg.norm(arr) > 1e-6:
                        nv = _normalize_vec(arr)
                        if float(base_cent @ nv) < 0.36:
                            continue
                        if len(prof.session_embeddings) < 10 and (
                            not prof.session_embeddings
                            or float(np.max(np.stack(prof.session_embeddings, axis=0) @ nv)) < 0.92
                        ):
                            prof.session_embeddings.append(nv)
                            changed = True
                if changed:
                    all_vecs = np.vstack([prof.base_embeddings, np.stack(prof.session_embeddings, axis=0)])
                    prof.embeddings = all_vecs
                    prof.centroid = _normalize_vec(all_vecs.mean(axis=0))
                for raw_dt in (item.get("daily_torso_signatures") or []):
                    arr = np.asarray(raw_dt, dtype=np.float32).reshape(-1)
                    if arr.shape[0] == 576 and np.linalg.norm(arr) > 1e-6:
                        nv = _normalize_vec(arr)
                        if len(prof.torso_signatures) < 6 and (
                            not prof.torso_signatures
                            or float(np.max(np.stack(prof.torso_signatures, axis=0) @ nv)) < 0.90
                        ):
                            prof.torso_signatures.append(nv)
                            changed = True
                for raw_db in (item.get("daily_body_embeddings") or []):
                    arr = np.asarray(raw_db, dtype=np.float32).reshape(-1)
                    if arr.shape[0] == BODY_REID_DIM and np.linalg.norm(arr) > 1e-6:
                        nv = _normalize_vec(arr)
                        if len(prof.body_view_buckets) != len(prof.body_embeddings):
                            prof.body_view_buckets = ["front"] * len(prof.body_embeddings)
                        if len(prof.body_embeddings) < 18 and (
                            not prof.body_embeddings
                            or float(np.max(np.stack(prof.body_embeddings, axis=0) @ nv)) < 0.88
                        ):
                            prof.body_embeddings.append(nv)
                            prof.body_view_buckets.append("front")
                            changed = True
                if changed:
                    self._face_verified_today.add(eid)
                    self._prune_negative_pools_for_profile_unlocked(prof)
                    merged_count += 1
        return merged_count

    def _prune_negative_pools_for_profile_unlocked(self, prof: _EnrolledProfile) -> None:
        """Remove any poisoned negative-body / torso / unknown-cluster entries matching a verified employee."""
        if prof.body_embeddings and self._negative_body_embs:
            self._negative_body_embs = [
                nb for nb in self._negative_body_embs
                if self._score_body_gallery(nb, prof.body_embeddings) < 0.62
            ]
        if prof.torso_signatures and self._negative_torso_sigs:
            t_mat = np.stack(prof.torso_signatures, axis=0)
            self._negative_torso_sigs = [
                nt for nt in self._negative_torso_sigs
                if float(np.max(t_mat @ nt)) < 0.55
            ]
        if prof.body_embeddings and self._unknown_clusters:
            self._unknown_clusters = [
                (cid_u, c_bvecs, c_tsig)
                for cid_u, c_bvecs, c_tsig in self._unknown_clusters
                if not (c_bvecs and self._score_body_gallery_multi(c_bvecs, prof.body_embeddings) >= 0.66)
            ]

    def _prune_negative_pools_for_profile(self, prof: _EnrolledProfile) -> None:
        with self._lock:
            self._prune_negative_pools_for_profile_unlocked(prof)

    def _maybe_adapt_session_gallery(
        self,
        prof: _EnrolledProfile,
        emb: np.ndarray,
        face: np.ndarray,
        profiles: dict[int, _EnrolledProfile],
        threshold: float,
        allow_side_angle: bool = False,
        scale: float = 1.0,
    ) -> None:
        """Immutable Gold Biometric Gallery: NEVER mutate enrolled profiles with noisy side-angle guesses!

        Only crystal-clear high-resolution frontal frames (native >=28px, det>=0.72, eye_span>=0.20, yaw<=0.75,
        base_max>=0.54, margin>=0.14) can ever cache into in-RAM session_embeddings; side-angle adaptation
        is permanently banned to eliminate self-poisoning drift across restarts.
        """
        if allow_side_angle:
            return
        if len(prof.session_embeddings) >= 6:
            return
        fw, _, det_score, eye_span, yaw_ratio, pitch_ratio = _face_geometry(face)
        native_fw = fw / max(0.25, float(scale))
        if native_fw < 28.0 or det_score < 0.72 or eye_span < 0.20 or yaw_ratio > 0.75 or not (0.22 <= pitch_ratio <= 0.82):
            return
        if prof.base_embeddings.shape[1] != emb.shape[0]:
            return
        base_max = float(np.max(prof.base_embeddings @ emb))
        base_cent = float(_normalize_vec(prof.base_embeddings.mean(axis=0)) @ emb)
        if base_max < max(0.54, threshold + 0.12) or base_cent < max(0.42, threshold + 0.02):
            return
        for other_id, other_prof in profiles.items():
            if other_id == prof.employee_id:
                continue
            if other_prof.base_embeddings.shape[1] != emb.shape[0]:
                continue
            if (base_max - float(np.max(other_prof.base_embeddings @ emb))) < 0.14:
                return
        if float(np.max(prof.embeddings @ emb)) >= 0.90:
            return
        with self._lock:
            live_prof = self._profiles.get(prof.employee_id)
            if live_prof is None or len(live_prof.session_embeddings) >= 6:
                return
            live_prof.session_embeddings.append(emb.copy())
            all_vecs = np.vstack([live_prof.base_embeddings, np.stack(live_prof.session_embeddings, axis=0)])
            live_prof.embeddings = all_vecs
            live_prof.centroid = _normalize_vec(all_vecs.mean(axis=0))

    def _record_torso_signature(self, emp_id: int, tsig: Optional[np.ndarray]) -> None:
        """Store up to 6 diverse same-day upper-torso signatures after verified face lock or manual link."""
        if tsig is None:
            return
        with self._lock:
            live_prof = self._profiles.get(emp_id)
            if live_prof is None or len(live_prof.torso_signatures) >= 6:
                return
            if live_prof.torso_signatures:
                sim_existing = float(np.max(np.stack(live_prof.torso_signatures, axis=0) @ tsig))
                if sim_existing >= 0.88 or sim_existing < 0.35:
                    return
            live_prof.torso_signatures.append(tsig.copy())
            self._dirty_cache_emp_ids.add(emp_id)

    def _record_body_embedding(
        self,
        emp_id: int,
        bvec: Optional[np.ndarray],
        view_bucket: str = "front",
    ) -> None:
        """Store up to 18 view-balanced same-day OSNet 360 embeddings (front/side/back never starve each other)."""
        if bvec is None or bvec.shape[0] != BODY_REID_DIM:
            return
        vb = view_bucket if view_bucket in {"front", "side", "back"} else "front"
        with self._lock:
            live_prof = self._profiles.get(emp_id)
            if live_prof is None:
                return
            # Sync legacy/test profiles where body_embeddings was assigned directly
            if len(live_prof.body_view_buckets) != len(live_prof.body_embeddings):
                live_prof.body_view_buckets = ["front"] * len(live_prof.body_embeddings)
            if live_prof.body_embeddings:
                sim_existing = float(np.max(np.stack(live_prof.body_embeddings, axis=0) @ bvec))
                # Reject near-duplicates (>=0.88) while accepting dissimilar dark-back/bright-front turns (>=0.22)
                if sim_existing >= 0.88 or sim_existing < 0.22:
                    return
            if len(live_prof.body_embeddings) >= 18:
                vb_count = sum(1 for b in live_prof.body_view_buckets if b == vb)
                if vb_count >= 6:
                    return
                # Evict oldest vector from the most over-represented bucket (>6) so side/back views ALWAYS fit!
                counts = {k: sum(1 for b in live_prof.body_view_buckets if b == k) for k in ("front", "side", "back")}
                donor = max(counts, key=lambda k: counts[k])
                if counts[donor] <= 6:
                    return
                evict_idx = next(i for i, b in enumerate(live_prof.body_view_buckets) if b == donor)
                live_prof.body_embeddings.pop(evict_idx)
                live_prof.body_view_buckets.pop(evict_idx)
            live_prof.body_embeddings.append(bvec.copy())
            live_prof.body_view_buckets.append(vb)
            self._prune_negative_pools_for_profile_unlocked(live_prof)
            self._dirty_cache_emp_ids.add(emp_id)

    def _record_negative_body(self, bvec: Optional[np.ndarray]) -> None:
        """Cache OSNet appearance of verified un-enrolled coworkers so Re-ID never hijacks them."""
        if bvec is None or bvec.shape[0] != BODY_REID_DIM:
            return
        if self._negative_body_embs:
            sim_existing = float(np.max(np.stack(self._negative_body_embs, axis=0) @ bvec))
            if sim_existing >= 0.92:
                return
        self._negative_body_embs.append(bvec.copy())
        if len(self._negative_body_embs) > 32:
            self._negative_body_embs.pop(0)

    @staticmethod
    def _score_body_gallery(bvec: np.ndarray, body_gallery: list[np.ndarray]) -> float:
        if not body_gallery:
            return 0.0
        sims = np.sort(np.stack(body_gallery, axis=0) @ bvec)[::-1]
        best = float(sims[0])
        top3 = float(np.mean(sims[: min(3, len(sims))]))
        return 0.65 * best + 0.35 * top3

    @classmethod
    def _score_body_gallery_multi(
        cls,
        probe_vecs: list[np.ndarray],
        body_gallery: list[np.ndarray],
    ) -> float:
        if not probe_vecs or not body_gallery:
            return 0.0
        return max(cls._score_body_gallery(pv, body_gallery) for pv in probe_vecs)

    def _rollover_if_new_day(self) -> None:
        today_str = datetime.now().strftime("%Y-%m-%d")
        if today_str == self._cache_date_str:
            return
        with self._lock:
            self._cache_date_str = today_str
            self._employee_anchors.clear()
            self._persisted_seat_memory.clear()
            self._reloaded_seat_emp_ids.clear()
            self._seat_persist_last_ts.clear()
            self._anchor_empty_since.clear()
            self._negative_torso_sigs.clear()
            self._negative_body_embs.clear()
            self._face_verified_today.clear()
            self._lost_verified_tracks.clear()
            self._unknown_clusters.clear()
            self._dirty_cache_emp_ids.clear()
            self._departed_main_door_emps.clear()
            self._inner_room_emps.clear()
            self._recent_main_exit_ts.clear()
            self._track_states.clear()
            self._emp_trajectories.clear()
            self._emp_last_tid.clear()
            self._processed_unlocked_exit_tids.clear()
            self._recently_cleared_tids.clear()
            self._retired_door_tids.clear()
            for prof in self._profiles.values():
                prof.session_embeddings.clear()
                prof.torso_signatures.clear()
                prof.body_embeddings.clear()
                prof.body_view_buckets.clear()
                prof.embeddings = prof.base_embeddings
                prof.centroid = _normalize_vec(prof.base_embeddings.mean(axis=0))

    def export_daily_cache(self, emp_id: int) -> Optional[dict[str, Any]]:
        """Serialize today-only learned face, torso, 360 body embeddings & last seat for an employee."""
        with self._lock:
            prof = self._profiles.get(emp_id)
            if prof is None:
                return None
            seat_rec = self._persisted_seat_memory.get(emp_id)
            seat_box = [round(float(x), 4) for x in seat_rec[0]] if seat_rec is not None else []
            seat_ts = round(float(seat_rec[1]), 1) if seat_rec is not None else 0.0
            return {
                "employee_id": emp_id,
                "date_str": self._cache_date_str,
                "daily_face_embeddings": [[round(float(v), 5) for v in vec.tolist()] for vec in prof.session_embeddings[-10:]],
                "daily_torso_signatures": [[round(float(v), 5) for v in vec.tolist()] for vec in prof.torso_signatures[-6:]],
                "daily_body_embeddings": [[round(float(v), 5) for v in vec.tolist()] for vec in prof.body_embeddings[-18:]],
                "last_seat_bbox": seat_box,
                "last_seat_ts": seat_ts,
            }

    def pop_dirty_daily_caches(self) -> list[dict[str, Any]]:
        """Return and clear pending daily caches needing sync to Backend SQLite."""
        with self._lock:
            if not self._dirty_cache_emp_ids:
                return []
            emp_ids = sorted(self._dirty_cache_emp_ids)
            self._dirty_cache_emp_ids.clear()
        out: list[dict[str, Any]] = []
        for eid in emp_ids:
            exported = self.export_daily_cache(eid)
            if exported is not None:
                out.append(exported)
        return out

    @staticmethod
    def _clear_lock(st: _TrackIdentityState) -> None:
        st.locked_emp_id = None
        st.locked_name = ""
        st.locked_role = ""
        st.locked_conf = 0.0
        st.mismatch_strikes = 0
        st.candidate_emp_id = None
        st.candidate_hits = 0
        st.candidate_misses = 0
        st.candidate_first_at = -999.0
        st.candidate_last_at = -999.0
        st.torso_emp_id = None
        st.torso_hits = 0
        st.body_reid_emp_id = None
        st.body_reid_hits = 0
        st.reid_low_strikes = 0
        st.locked_by_torso = False
        st.locked_by_anchor = False
        st.locked_by_body_reid = False
        st.strong_face_verified = False
        st.face_verify_hits = 0
        st.face_emb_history.clear()
        st.id_reason = ""

    def get_track_id_reasons(self) -> dict[int, str]:
        """Return concise diagnostic reason per active unmatched track (e.g. 'back view · overlap blocked')."""
        with self._lock:
            return {
                tid: st.id_reason
                for tid, st in self._track_states.items()
                if st.locked_emp_id is None and st.id_reason
            }

    def get_track_unknown_clusters(self) -> dict[int, str]:
        """Return persistent same-day unknown_cluster_id per unmatched track (prevents repeat Telegram alerts)."""
        with self._lock:
            return {
                tid: st.unknown_cluster_id
                for tid, st in self._track_states.items()
                if st.locked_emp_id is None and st.unknown_cluster_id
            }

    def get_face_confirmed_tids(self) -> set[int]:
        """Return track IDs where SCRFD has confirmed a real human face (feeds human_verified authenticity gate)."""
        with self._lock:
            return {
                tid
                for tid, st in self._track_states.items()
                if st.face_detected_ever or st.locked_emp_id is not None
            }

    def _assign_unknown_cluster(
        self,
        bvecs: list[np.ndarray],
        tsig: Optional[np.ndarray],
    ) -> str:
        if not bvecs and tsig is None:
            return ""
        best_cid = ""
        best_sim = 0.0
        for cid_u, c_bvecs, c_tsig in self._unknown_clusters:
            sim_u = 0.0
            if bvecs and c_bvecs:
                sim_u = max(float(bv @ cv) for bv in bvecs for cv in c_bvecs)
            elif tsig is not None and c_tsig is not None:
                sim_u = float(tsig @ c_tsig) * 0.85
            if sim_u > best_sim:
                best_sim = sim_u
                best_cid = cid_u
        thresh = 0.66 if bvecs else 0.72
        if best_cid and best_sim >= thresh:
            for cid_u, c_bvecs, _ in self._unknown_clusters:
                if cid_u == best_cid and bvecs and len(c_bvecs) < 6:
                    for bv in bvecs:
                        if not c_bvecs or float(np.max(np.stack(c_bvecs, axis=0) @ bv)) < 0.90:
                            c_bvecs.append(bv.copy())
                    break
            return best_cid
        new_cid = f"unk_{len(self._unknown_clusters) + 1}"
        self._unknown_clusters.append((new_cid, [bv.copy() for bv in bvecs[:3]], tsig.copy() if tsig is not None else None))
        return new_cid

    def assign_track_to_employee(
        self,
        track_id: int,
        employee_id: int,
        raw_frame_bgr: Optional[np.ndarray],
        bbox_norm: Optional[tuple[float, float, float, float]],
        kps_norm: Any = None,
        now: float = 0.0,
    ) -> Optional[dict[str, Any]]:
        """1-click live assignment: lock track_id -> employee_id and learn back/jacket OSNet + torso vectors for today."""
        self._rollover_if_new_day()
        with self._lock:
            prof = self._profiles.get(int(employee_id))
            if prof is None:
                return None
            # Mutual exclusivity: unlock any other active track claiming this employee
            for other_tid, other_st in list(self._track_states.items()):
                if other_tid != int(track_id) and other_st.locked_emp_id == int(employee_id):
                    self._clear_lock(other_st)
                    self._recently_cleared_tids.add(other_tid)
            st = self._track_states.setdefault(int(track_id), _TrackIdentityState(first_seen_at=now, last_seen_at=now))
            st.locked_emp_id = prof.employee_id
            st.locked_name = prof.name
            st.locked_role = prof.role
            st.locked_conf = 0.90
            # Treat explicit operator assignment as a trusted lock (not tentative Re-ID) and clear stale veto/mismatch flags
            st.locked_by_body_reid = False
            st.locked_by_torso = False
            st.locked_by_anchor = False
            st.strong_face_verified = True
            st.had_face_mismatch = False
            st.face_mismatch_count = 0
            st.face_vetoed_emps.clear()
            st.unknown_cluster_id = ""
            st.mismatch_strikes = 0
            st.reid_low_strikes = 0
            st.no_face_streak = 0
            st.id_reason = ""
            st.last_verified_at = now
            st.last_seen_at = now
            if bbox_norm is not None:
                st.last_bbox = bbox_norm
            self._face_verified_today.add(prof.employee_id)
            self._departed_main_door_emps.discard(prof.employee_id)
            self._inner_room_emps.discard(prof.employee_id)
            self._prune_negative_pools_for_profile_unlocked(prof)
            name_out, role_out, eid_out = prof.name, prof.role, prof.employee_id

        vectors_added = 0
        if raw_frame_bgr is not None and raw_frame_bgr.size > 0 and bbox_norm is not None:
            if not self._reid_init_attempted:
                self._reid_init_attempted = True
                self._body_reid = _get_shared_reid_extractor(self.model_cache_dir)
            nx1, ny1, nx2, ny2 = bbox_norm
            bw = max(0.02, nx2 - nx1)
            bh = max(0.02, ny2 - ny1)
            inner_box = (nx1 + 0.12 * bw, ny1 + 0.04 * bh, nx2 - 0.12 * bw, min(ny2, ny1 + 0.85 * bh))
            bvecs: list[np.ndarray] = []
            if self._body_reid is not None:
                bvecs = self._extract_reid_dual(raw_frame_bgr, inner_box, kps_norm=None, is_subcrop=True)
                if not bvecs:
                    bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_norm)
            vb_manual = _classify_pose_view_bucket(kps_norm)
            for bv in bvecs:
                with self._lock:
                    live_p = self._profiles.get(eid_out)
                    if live_p is None:
                        break
                    if len(live_p.body_view_buckets) != len(live_p.body_embeddings):
                        live_p.body_view_buckets = ["front"] * len(live_p.body_embeddings)
                    if live_p.body_embeddings and float(np.max(np.stack(live_p.body_embeddings, axis=0) @ bv)) >= 0.92:
                        continue
                    if len(live_p.body_embeddings) >= 18:
                        live_p.body_embeddings.pop(0)
                        live_p.body_view_buckets.pop(0)
                    live_p.body_embeddings.append(bv.copy())
                    live_p.body_view_buckets.append(vb_manual)
                    self._prune_negative_pools_for_profile_unlocked(live_p)
                    self._dirty_cache_emp_ids.add(eid_out)
                    vectors_added += 1
            if bvecs:
                with self._lock:
                    if int(track_id) in self._track_states:
                        self._track_states[int(track_id)].last_body_vecs = list(bvecs)
            tsig = _extract_bbox_clothing_sig(raw_frame_bgr, inner_box, kps_norm)
            if tsig is not None:
                self._record_torso_signature(eid_out, tsig)
            with self._lock:
                self._dirty_cache_emp_ids.add(eid_out)

        logger.info(
            "Manual live track assignment: #%d -> %s (eid=%d, vectors_added=%d)",
            track_id,
            name_out,
            eid_out,
            vectors_added,
        )
        return {
            "track_id": int(track_id),
            "employee_id": eid_out,
            "name": name_out,
            "role": role_out,
            "confidence": 0.90,
            "vectors_added": vectors_added,
        }

    def pop_recently_cleared_tids(self) -> set[int]:
        """Return track IDs explicitly unlocked by verified mismatch (never silent no-face frames)."""
        with self._lock:
            out = set(self._recently_cleared_tids)
            self._recently_cleared_tids.clear()
            return out

    def pop_retired_door_tids(self) -> set[int]:
        """Return and clear track IDs retired upon exiting via INNER_DOOR or MAIN_DOOR (purges BoT-SORT lost_stracks)."""
        with self._lock:
            out = set(self._retired_door_tids)
            self._retired_door_tids.clear()
            return out

    def _record_negative_torso(self, tsig: Optional[np.ndarray]) -> None:
        """Cache torso appearance of verified un-enrolled coworkers so Re-ID never hijacks them."""
        if tsig is None:
            return
        if self._negative_torso_sigs:
            sim_existing = float(np.max(np.stack(self._negative_torso_sigs, axis=0) @ tsig))
            if sim_existing >= 0.90:
                return
        self._negative_torso_sigs.append(tsig.copy())
        if len(self._negative_torso_sigs) > 24:
            self._negative_torso_sigs.pop(0)

    def has_enrolled_profiles(self) -> bool:
        with self._lock:
            return len(self._profiles) > 0

    @staticmethod
    def _score_profile(emb: np.ndarray, prof: _EnrolledProfile) -> tuple[float, float]:
        if prof.centroid.shape[0] != emb.shape[0]:
            return 0.0, 0.0
        max_sim = float(np.max(prof.embeddings @ emb))
        cent_sim = float(prof.centroid @ emb)
        return max_sim, cent_sim

    def _match_embedding_detailed(
        self,
        emb: np.ndarray,
        profiles: dict[int, _EnrolledProfile],
        threshold: float,
        min_margin: float = 0.06,
    ) -> tuple[Optional[_EnrolledProfile], float, float, float]:
        """Return (matched_profile, best_max, best_cent, second_max) with Dual Consensus & margin guard."""
        if not profiles:
            return None, 0.0, 0.0, 0.0

        scores: list[tuple[float, float, _EnrolledProfile]] = []
        for prof in profiles.values():
            max_sim, cent_sim = self._score_profile(emb, prof)
            scores.append((max_sim, cent_sim, prof))
        scores.sort(key=lambda item: (item[0], item[1]), reverse=True)

        best_max, best_cent, best_prof = scores[0]
        second_max = scores[1][0] if len(scores) >= 2 else 0.0
        cent_floor = max(0.24, threshold - 0.08)
        if best_max < threshold or best_cent < cent_floor:
            return None, best_max, best_cent, second_max

        if len(scores) >= 2:
            if (best_max - second_max) < float(min_margin):
                return None, best_max, best_cent, second_max
        return best_prof, best_max, best_cent, second_max

    def _match_embedding(
        self,
        emb: np.ndarray,
        profiles: dict[int, _EnrolledProfile],
        threshold: float,
        min_margin: float = 0.10,
    ) -> tuple[Optional[_EnrolledProfile], float]:
        """Dual Consensus (max >= threshold AND centroid >= max(0.24, threshold - 0.08)) + 2nd-best margin."""
        prof, best_max, _, _ = self._match_embedding_detailed(emb, profiles, threshold, min_margin=min_margin)
        return prof, best_max

    def identify_tracks(
        self,
        raw_frame_bgr: np.ndarray,
        tracked_norms: list[tuple[int, tuple[float, float, float, float]]],
        now: float,
        match_threshold: float = 0.37,
        recheck_seconds: float = 3.0,
        head_norms: Optional[dict[int, tuple[float, float]]] = None,
        kps_norms: Optional[dict[int, Any]] = None,
        enable_torso_reid: bool = False,
        enable_chair_anchor_reattach: bool = False,
        roi_recheck_seconds: float = 0.25,
        min_face_px: float = 14.0,
        enable_body_reid: bool = True,
        body_reid_threshold: float = 0.68,
        body_reid_margin: float = 0.08,
        face_match_margin: float = 0.10,
        face_temporal_window: int = 2,
        track_stitch_window_seconds: float = 20.0,
        stitch_reid_threshold: float = 0.58,
        door_zones: Optional[list[dict[str, Any]]] = None,
        door_proximity_margin: float = 0.08,
        best_head_crops: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """Identify tracks via TTA+Temporal ArcFace, 1-frame Track Stitcher & Dual-Crop 360 OSNet Re-ID."""
        self._rollover_if_new_day()
        with self._lock:
            profiles = dict(self._profiles)

        if not profiles or raw_frame_bgr is None or raw_frame_bgr.size == 0:
            return {}, []
        if not self._ensure_runtime():
            return {}, []

        rh, rw = raw_frame_bgr.shape[:2]
        if rh < 32 or rw < 32:
            return {}, []

        active_tids: set[int] = set()
        tracks_needing_check: list[tuple[int, tuple[float, float, float, float], _TrackIdentityState]] = []
        kps_map = kps_norms or {}
        head_map = head_norms or {}
        bbox_map = {tid: bbox_norm for tid, bbox_norm in tracked_norms}
        back_turned_tids = {tid for tid, kp in kps_map.items() if _is_back_turned_pose(kp)}
        side_profile_tids = {
            tid
            for tid, kp in kps_map.items()
            if _classify_pose_view_bucket(kp) == "side"
        }
        door_polys_all = [
            dz.get("points", [])
            for dz in (door_zones or [])
            if dz.get("zone_type") in {"entry_exit", "inner_door"} and len(dz.get("points") or []) >= 3
        ]
        doorway_cropped_tids: set[int] = set()
        for tid_dc, b_dc in tracked_norms:
            bh_dc = float(b_dc[3] - b_dc[1])
            if door_polys_all:
                if bh_dc >= 0.18 and float(b_dc[1]) <= 0.10:
                    cx_dc = (b_dc[0] + b_dc[2]) * 0.5
                    cy_dc = (b_dc[1] + b_dc[3]) * 0.5
                    if any(_polygon_edge_distance((cx_dc, cy_dc), dp) <= 0.06 for dp in door_polys_all):
                        doorway_cropped_tids.add(tid_dc)
            elif float(b_dc[1]) <= 0.05 and bh_dc >= 0.20:
                doorway_cropped_tids.add(tid_dc)
        torso_boxes = {
            tid: tb
            for tid, bbox_norm in tracked_norms
            for tb in (_torso_box_from_kps(bbox_norm, kps_map.get(tid)),)
            if tb is not None
        }
        overlapping_tids: set[int] = set()
        occluded_by_fg_tids: set[int] = set()
        torso_overlapping_tids: set[int] = set()
        reid_blocked_tids: set[int] = set()
        for idx_a, (tid_a, box_a) in enumerate(tracked_norms):
            for idx_b in range(idx_a + 1, len(tracked_norms)):
                tid_b, box_b = tracked_norms[idx_b]
                ov_iou = _bbox_norm_iou(box_a, box_b)
                if ov_iou >= 0.05:
                    overlapping_tids.add(tid_a)
                    overlapping_tids.add(tid_b)
                ta = torso_boxes.get(tid_a)
                tb = torso_boxes.get(tid_b)
                if ta is not None and tb is not None:
                    torso_ov = _bbox_norm_iou(ta, tb)
                elif ta is not None:
                    torso_ov = _bbox_norm_iou(ta, box_b)
                elif tb is not None:
                    torso_ov = _bbox_norm_iou(box_a, tb)
                else:
                    torso_ov = ov_iou
                # Depth-aware occlusion check: a person standing/crouching clearly in the FOREGROUND
                # (lower y2 in image) has an unoccluded torso/back even when their bbox overlaps a rear coworker
                # AND even if YOLO hallucinated noisy ear keypoints on their hair!
                st_a_ov = self._track_states.get(tid_a)
                st_b_ov = self._track_states.get(tid_b)
                a_is_no_face = (
                    (tid_a in back_turned_tids)
                    or (st_a_ov is not None and (st_a_ov.no_face_streak >= 2 or st_a_ov.is_steep_side_face))
                )
                b_is_no_face = (
                    (tid_b in back_turned_tids)
                    or (st_b_ov is not None and (st_b_ov.no_face_streak >= 2 or st_b_ov.is_steep_side_face))
                )
                a_is_side_clean = (tid_a in side_profile_tids or (st_a_ov is not None and st_a_ov.is_steep_side_face)) and (ov_iou < 0.28 and torso_ov < 0.12)
                b_is_side_clean = (tid_b in side_profile_tids or (st_b_ov is not None and st_b_ov.is_steep_side_face)) and (ov_iou < 0.28 and torso_ov < 0.12)
                # Foreground Depth-Priority Rule (camera perspective): a person clearly closer to the camera
                # (lower y2 by >=0.05 AND lower top y1 by >=0.02) is NEVER occluded by a coworker behind them!
                a_clear_fg = (box_a[3] > box_b[3] + 0.05) and (box_a[1] > box_b[1] + 0.02)
                b_clear_fg = (box_b[3] > box_a[3] + 0.05) and (box_b[1] > box_a[1] + 0.02)
                if ov_iou >= 0.05:
                    if not a_clear_fg:
                        occluded_by_fg_tids.add(tid_a)
                    if not b_clear_fg:
                        occluded_by_fg_tids.add(tid_b)
                a_fg_back = a_clear_fg or (a_is_no_face and (box_a[3] > box_b[3] + 0.035))
                b_fg_back = b_clear_fg or (b_is_no_face and (box_b[3] > box_a[3] + 0.035))
                # Horizontal side-by-side non-overlapping slice check (e.g. Mitali standing right of seated Pari):
                # if >=48% of a person's width sits cleanly outside the neighbor (width >= 0.08), we can extract
                # pure OSNet from that unoccluded side slice without mixing the neighbor's jacket!
                bw_a = max(1e-4, box_a[2] - box_a[0])
                bw_b = max(1e-4, box_b[2] - box_b[0])
                a_clean_right = max(0.0, box_a[2] - max(box_a[0], box_b[2] - 0.01))
                a_clean_left = max(0.0, min(box_a[2], box_b[0] + 0.01) - box_a[0])
                b_clean_right = max(0.0, box_b[2] - max(box_b[0], box_a[2] - 0.01))
                b_clean_left = max(0.0, min(box_b[2], box_a[0] + 0.01) - box_b[0])
                a_horiz_slice_ok = (max(a_clean_right, a_clean_left) >= max(0.08, 0.48 * bw_a)) and (ov_iou < 0.45)
                b_horiz_slice_ok = (max(b_clean_right, b_clean_left) >= max(0.08, 0.48 * bw_b)) and (ov_iou < 0.45)
                if torso_ov >= 0.12 or (ov_iou >= 0.25):
                    if not a_fg_back:
                        torso_overlapping_tids.add(tid_a)
                    if not b_fg_back:
                        torso_overlapping_tids.add(tid_b)
                if ov_iou >= 0.14:
                    if not a_fg_back and not a_is_side_clean and not a_horiz_slice_ok and (not a_is_no_face or ov_iou >= 0.34 or torso_ov >= 0.18):
                        reid_blocked_tids.add(tid_a)
                    if not b_fg_back and not b_is_side_clean and not b_horiz_slice_ok and (not b_is_no_face or ov_iou >= 0.34 or torso_ov >= 0.18):
                        reid_blocked_tids.add(tid_b)
        clear_foreground_tids: set[int] = overlapping_tids - occluded_by_fg_tids
        track_to_face_ctx: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

        entry_polys_all = [
            dz.get("points", [])
            for dz in (door_zones or [])
            if dz.get("zone_type") == "entry_exit" and len(dz.get("points") or []) >= 3
        ]
        main_door_tids: set[int] = set()
        if entry_polys_all:
            md_margin = max(0.02, float(door_proximity_margin)) + 0.06
            for tid_md, b_md in tracked_norms:
                sm_md = ((b_md[0] + b_md[2]) * 0.5, b_md[3], now, b_md[1] + 0.32 * max(0.02, b_md[3] - b_md[1]), b_md)
                if min((_sample_box_door_distance(sm_md, ep) for ep in entry_polys_all), default=float("inf")) <= md_margin:
                    main_door_tids.add(tid_md)

        inner_polys_all = [
            dz.get("points", [])
            for dz in (door_zones or [])
            if dz.get("zone_type") == "inner_door" and len(dz.get("points") or []) >= 3
        ]
        # Strict Physical Doorway Contact (0.01): a track ONLY counts as 'emerged_from_inner_door'
        # when it physically touches/overlaps the pink INNER DOOR frame — NEVER when someone sits
        # in the adjacent desk chair 2-10% beside the door (stops Parul stealing inner-room Meethanshu)!
        inner_emerge_margin = 0.01

        for tid, bbox_norm in tracked_norms:
            active_tids.add(tid)
            st = self._track_states.setdefault(tid, _TrackIdentityState(first_seen_at=now, last_seen_at=now))
            if st.first_seen_at <= 0.0:
                st.first_seen_at = now
            st.last_seen_at = now
            if st.last_bbox is not None and st.prev_anchor_xy is None:
                st.prev_anchor_xy = (
                    (st.last_bbox[0] + st.last_bbox[2]) * 0.5,
                    (st.last_bbox[1] + st.last_bbox[3]) * 0.5,
                )
            st.last_bbox = bbox_norm
            foot_pt_now = ((bbox_norm[0] + bbox_norm[2]) * 0.5, bbox_norm[3])
            torso_y_now = bbox_norm[1] + 0.32 * max(0.02, bbox_norm[3] - bbox_norm[1])
            if st.spawn_foot_xy is None:
                st.spawn_foot_xy = foot_pt_now
            sample_now = (foot_pt_now[0], foot_pt_now[1], now, torso_y_now, bbox_norm)
            st.foot_history.append(sample_now)
            if len(st.foot_history) > 16:
                st.foot_history = st.foot_history[-16:]
            if (
                not st.emerged_from_inner_door
                and len(st.foot_history) <= 3
                and inner_polys_all
                and self._inner_room_emps
                and min((_sample_box_door_distance(sample_now, ip) for ip in inner_polys_all), default=float("inf")) <= inner_emerge_margin
            ):
                st.emerged_from_inner_door = True
            st.last_head_xy = head_map.get(
                tid,
                ((bbox_norm[0] + bbox_norm[2]) * 0.5, bbox_norm[1] + 0.16 * max(0.02, bbox_norm[3] - bbox_norm[1])),
            )
            self._lost_verified_tracks.pop(tid, None)
            # Expire transient 1-frame mismatch flags after 6.0s ONLY if not a confirmed non-matching stranger
            # (confirmed strangers with >=2 clear non-matching faces keep mismatch memory for the life of the track!).
            if st.had_face_mismatch and st.face_mismatch_count < 2 and (now - st.had_face_mismatch_at) > 6.0:
                st.had_face_mismatch = False
                st.face_mismatch_count = 0
                for veid in [k for k, v in list(st.face_vetoed_emps.items()) if v < 2]:
                    st.face_vetoed_emps.pop(veid, None)
            # Align candidate timeout with the 8.0s multi-hit accumulation window so 2-3 hit locks can complete!
            if st.locked_emp_id is None and st.candidate_emp_id is not None and (now - st.candidate_last_at) > 8.0:
                st.candidate_emp_id = None
                st.candidate_hits = 0
                st.candidate_misses = 0
            # Production Persistence Rule: a continuous BIOMETRIC FACE lock (not body_reid/torso/anchor)
            # NEVER expires on a 45s wall-clock timer while the track stays alive (prevents Parul <-> Person 8 amnesia!).
            # Only tentative non-face locks expire: body_reid on 3 low-OSNet strikes (or when disabled),
            # and legacy torso/anchor locks after 45s without face confirmation.
            is_tentative_non_face = st.locked_by_body_reid or st.locked_by_torso or st.locked_by_anchor
            if (
                st.locked_emp_id is not None
                and not st.strong_face_verified
                and is_tentative_non_face
                and (
                    (
                        st.locked_by_body_reid
                        and (
                            st.reid_low_strikes >= 3
                            or (not enable_body_reid and (now - st.last_verified_at) > 20.0)
                        )
                    )
                    or (not st.locked_by_body_reid and (now - st.last_verified_at) > 45.0)
                )
            ):
                logger.info(
                    "Expiring unverified non-face identity lock on track #%d (%s) after failed verification",
                    tid,
                    st.locked_name,
                )
                self._clear_lock(st)
                self._recently_cleared_tids.add(tid)
            if st.locked_emp_id is None:
                if st.had_face_mismatch and (now - st.first_seen_at) > 1.0:
                    check_interval = max(0.85, recheck_seconds * 0.35)
                else:
                    check_interval = 0.0
            elif st.locked_by_anchor or st.locked_by_body_reid:
                check_interval = min(0.80, max(0.35, recheck_seconds))
            else:
                check_interval = max(1.0, recheck_seconds)
            if (now - st.last_checked_at) >= check_interval:
                st.last_checked_at = now
                tracks_needing_check.append((tid, bbox_norm, st))

        # Capture any newly dropped verified tracks into occlusion-safe stitch & cross-room relocation cache
        stitch_win = max(10.0, min(60.0, float(track_stitch_window_seconds)))
        in_room_reloc_win = max(45.0, stitch_win)
        for prev_tid, prev_st in self._track_states.items():
            prev_is_face_lock = not (
                prev_st.locked_by_body_reid or prev_st.locked_by_torso or prev_st.locked_by_anchor
            )
            if (
                prev_tid not in active_tids
                and prev_st.locked_emp_id is not None
                and prev_st.locked_emp_id in profiles
                and prev_st.last_bbox is not None
                and (prev_st.strong_face_verified or prev_is_face_lock or prev_st.locked_by_body_reid)
                and (now - prev_st.last_seen_at) <= in_room_reloc_win
            ):
                if prev_tid not in self._lost_verified_tracks:
                    self._lost_verified_tracks[prev_tid] = {
                        "emp_id": prev_st.locked_emp_id,
                        "name": prev_st.locked_name,
                        "role": prev_st.locked_role,
                        "conf": prev_st.locked_conf,
                        "last_bbox": prev_st.last_bbox,
                        "last_head_xy": prev_st.last_head_xy,
                        "body_vecs": list(prev_st.last_body_vecs),
                        "upper_body_vecs": list(prev_st.last_upper_body_vecs),
                        "lost_at": prev_st.last_seen_at,
                    }
        for ltid in [k for k, v in self._lost_verified_tracks.items() if (now - float(v["lost_at"])) > in_room_reloc_win]:
            self._lost_verified_tracks.pop(ltid, None)

        def _is_face_claimed_by_other_head(cand_tid: int, fcx_n: float, fcy_n: float, cand_dist: float) -> bool:
            """Strict closest-head ownership across ALL active tracks (including locked staff) -> zero neighbor face theft."""
            if cand_tid in back_turned_tids:
                return True
            for other_tid, ob in bbox_map.items():
                if other_tid == cand_tid or other_tid not in active_tids or other_tid in back_turned_tids:
                    continue
                if other_tid in head_map:
                    ohx, ohy = head_map[other_tid]
                else:
                    obh = max(0.02, ob[3] - ob[1])
                    ohx, ohy = (ob[0] + ob[2]) * 0.5, ob[1] + 0.18 * obh
                obw = max(0.02, ob[2] - ob[0])
                obh_r = max(0.02, ob[3] - ob[1])
                max_claim_r = max(0.12, 0.34 * max(obw, obh_r))
                odist = math.hypot(fcx_n - ohx, fcy_n - ohy)
                if odist <= max_claim_r and odist < (cand_dist * 0.92):
                    return True
            return False

        # Express Newcomer Fast Path: whenever brand-new unlocked arrivals enter the frame,
        # dedicate this entire ~65ms cycle exclusively to unlocked tracks on their arrival tick,
        # while full-frame + ROI SCRFD runs on tick 2+ for multi-person overlap safety!
        # Stamp last_roi_at on brand-new back-turned arrivals so has_express_back_arrival fires
        # AT MOST ONCE per arrival and NEVER starves Pass 1 or locked-staff rechecks!
        has_express_newcomer = any(
            st_c.locked_emp_id is None and st_c.last_roi_at < 0.0 and tid_c not in back_turned_tids
            for tid_c, _, st_c in tracks_needing_check
        )
        new_back_arrivals = [
            st_c
            for tid_c, _, st_c in tracks_needing_check
            if st_c.locked_emp_id is None and st_c.last_roi_at < 0.0 and tid_c in back_turned_tids
        ]
        has_express_back_arrival = (not has_express_newcomer) and bool(new_back_arrivals)
        for st_ba in new_back_arrivals:
            st_ba.last_roi_at = now
        has_urgent_unlocked = has_express_newcomer or has_express_back_arrival or any(
            st_c.locked_emp_id is None
            and (
                (now - st_c.first_seen_at) <= 1.5
                or st_c.candidate_hits == 1
            )
            for _, _, st_c in tracks_needing_check
        )
        if has_urgent_unlocked:
            unlocked_only = [item for item in tracks_needing_check if item[2].locked_emp_id is None]
            if unlocked_only:
                for tid_lk, _, st_lk in tracks_needing_check:
                    if st_lk.locked_emp_id is not None:
                        st_lk.last_checked_at = -999.0  # recheck locked staff on the very next cycle
                tracks_needing_check = unlocked_only

        # Layer 1: Full-context SCRFD pass (480x480) + Instant 320px native head-ROI fallback
        if tracks_needing_check:
            skip_fullframe_pass = (has_express_newcomer or has_express_back_arrival) and len(tracks_needing_check) <= 3
            if not skip_fullframe_pass:
                work_frame = raw_frame_bgr
                det_scale = 1.0
                max_dim = max(rh, rw)
                if max_dim > 1280:
                    det_scale = 1280.0 / float(max_dim)
                    work_frame = cv2.resize(
                        raw_frame_bgr,
                        (max(64, int(round(rw * det_scale))), max(64, int(round(rh * det_scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                wh, ww = work_frame.shape[:2]

                faces = self._detector.detect(work_frame, input_size=(480, 480), score_threshold=0.40, max_num=24)
                if len(faces) > 0:
                    candidate_pairs: list[tuple[float, int, int]] = []
                    min_p1_px = max(8.0, min_face_px * 0.85 * det_scale)
                    for f_idx, f in enumerate(faces):
                        if not _is_usable_face(f, min_face_px=min_p1_px):
                            continue
                        fw_px, fh_px = float(f[2]), float(f[3])
                        fcx = (float(f[0]) + fw_px * 0.5) / ww
                        fcy = (float(f[1]) + fh_px * 0.5) / wh

                        for tid, (nx1, ny1, nx2, ny2), _ in tracks_needing_check:
                            if tid in back_turned_tids:
                                continue
                            bw_n = max(0.02, nx2 - nx1)
                            bh_n = max(0.02, ny2 - ny1)
                            if not (nx1 <= fcx <= nx2 and (ny1 - 0.04 * bh_n) <= fcy <= (ny1 + 0.50 * bh_n)):
                                continue
                            hx, hy = head_map.get(tid, ((nx1 + nx2) * 0.5, ny1 + 0.20 * bh_n))
                            dist = math.hypot(fcx - hx, fcy - hy)
                            max_head_radius = (
                                max(0.065, 0.30 * max(bw_n, bh_n))
                                if tid in head_map
                                else max(0.085, 0.38 * max(bw_n, bh_n))
                            )
                            if dist <= max_head_radius and not _is_face_claimed_by_other_head(tid, fcx, fcy, dist):
                                candidate_pairs.append((dist, f_idx, tid))

                    candidate_pairs.sort(key=lambda item: item[0])
                    assigned_faces: set[int] = set()
                    assigned_tracks: set[int] = set()
                    for _, f_idx, tid in candidate_pairs:
                        if f_idx in assigned_faces or tid in assigned_tracks:
                            continue
                        assigned_faces.add(f_idx)
                        assigned_tracks.add(tid)
                        track_to_face_ctx[tid] = (work_frame, faces[f_idx], det_scale)

            # Pass 2: Instant 320px native head-ROI SCRFD for missed tracks OR weak/angled full-frame faces
            roi_cd = max(0.05, float(roi_recheck_seconds))
            roi_candidates = []
            for tid, bbox_norm, st in tracks_needing_check:
                if st.locked_emp_id is not None or tid in back_turned_tids:
                    continue
                is_express_roi = (now - st.first_seen_at) <= 3.0 or st.candidate_hits == 1
                eff_roi_cd = 0.0 if is_express_roi else (min(roi_cd, 0.08) if (now - st.first_seen_at) <= 6.0 else roi_cd)
                if eff_roi_cd > 0.0 and st.last_roi_at >= 0.0 and (now - st.last_roi_at) < eff_roi_cd:
                    continue
                p1 = track_to_face_ctx.get(tid)
                if p1 is None:
                    roi_candidates.append((0, tid, bbox_norm, st))
                else:
                    fw_1, _, det_1, eye_1, yaw_1, _ = _face_geometry(p1[1])
                    nat_fw_1 = fw_1 / max(0.25, float(p1[2]))
                    if det_1 < 0.62 or nat_fw_1 < 44.0 or eye_1 < 0.14 or yaw_1 > 1.0:
                        roi_candidates.append((1, tid, bbox_norm, st))

            # Prioritize unseen-in-Pass-1 tracks first, brand-new tracks next, then smaller/doorway boxes
            roi_candidates.sort(
                key=lambda item: (
                    item[0],
                    0 if item[3].last_roi_at < 0.0 else 1,
                    (item[2][2] - item[2][0]) * (item[2][3] - item[2][1]),
                    item[3].last_roi_at,
                )
            )
            claimed_roi_face_centers: list[tuple[float, float]] = []
            for _, tid, (nx1, ny1, nx2, ny2), st_roi in roi_candidates[:8]:
                st_roi.last_roi_at = now
                bw_n = max(0.02, nx2 - nx1)
                bh_n = max(0.02, ny2 - ny1)
                cur_ax = (nx1 + nx2) * 0.5
                cur_ay = (ny1 + ny2) * 0.5
                moved_dist = (
                    math.hypot(cur_ax - st_roi.prev_anchor_xy[0], cur_ay - st_roi.prev_anchor_xy[1])
                    if st_roi.prev_anchor_xy is not None
                    else 0.0
                )
                st_roi.prev_anchor_xy = (cur_ax, cur_ay)
                is_main_door_boost = (st_roi.locked_emp_id is None) and (tid in main_door_tids)
                stationary_retry = bool(
                    is_main_door_boost
                    or (
                        st_roi.locked_emp_id is None
                        and (now - st_roi.first_seen_at) >= 1.5
                        and moved_dist < 0.03
                        and (now - st_roi.last_hires_head_retry_at) >= 2.0
                    )
                )
                if stationary_retry and not is_main_door_boost:
                    st_roi.last_hires_head_retry_at = now
                pad_x_n = 0.08 * bw_n
                x0 = max(0, int(math.floor((nx1 - pad_x_n) * rw)))
                x1 = min(rw, int(math.ceil((nx2 + pad_x_n) * rw)))
                y0 = max(0, int(math.floor((ny1 - 0.06 * bh_n) * rh)))
                head_bottom_ratio = 0.42 if stationary_retry else 0.56
                y1 = min(rh, int(math.ceil((ny1 + head_bottom_ratio * bh_n) * rh)))
                cw, ch = x1 - x0, y1 - y0
                if cw < 18 or ch < 18:
                    continue
                crop = raw_frame_bgr[y0:y1, x0:x1]
                up_scale = 1.0
                # Cap upscaling to max_side <= 320 so detect(input_size=(320,320)) never double-resamples
                if max(cw, ch) < 320:
                    max_up = 4.0 if (stationary_retry and bh_n < 0.30) else 3.2
                    up_scale = min(max_up, 320.0 / float(max(1, max(cw, ch))))
                    if up_scale > 1.08:
                        crop = cv2.resize(
                            crop,
                            (max(32, int(round(cw * up_scale))), max(32, int(round(ch * up_scale)))),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    else:
                        up_scale = 1.0
                roi_work = _enhance_head_roi(crop)
                det_score_req = 0.26 if (stationary_retry and bh_n < 0.30) else (0.28 if stationary_retry else 0.32)
                usable_det_floor = 0.30 if (stationary_retry and bh_n < 0.30) else (0.34 if stationary_retry else 0.42)
                roi_faces = self._detector.detect(roi_work, input_size=(320, 320), score_threshold=det_score_req, max_num=8)
                if len(roi_faces) == 0:
                    continue
                hx, hy = head_map.get(tid, ((nx1 + nx2) * 0.5, ny1 + 0.20 * bh_n))
                max_head_radius = (
                    max(0.075, 0.34 * max(bw_n, bh_n))
                    if tid in head_map
                    else max(0.095, 0.42 * max(bw_n, bh_n))
                )
                best_roi_face = None
                best_roi_dist = 1e9
                best_roi_nat_xy: Optional[tuple[float, float]] = None
                for rf in roi_faces:
                    if not _is_usable_face(rf, min_face_px=min_face_px * up_scale, min_det=usable_det_floor):
                        continue
                    rfcx_nat = (x0 + (float(rf[0]) + float(rf[2]) * 0.5) / up_scale) / float(rw)
                    rfcy_nat = (y0 + (float(rf[1]) + float(rf[3]) * 0.5) / up_scale) / float(rh)
                    if not ((nx1 - pad_x_n) <= rfcx_nat <= (nx2 + pad_x_n)):
                        continue
                    # 1-to-1 Pass 2 dedup: never assign the exact same physical face to two overlapping tracks
                    if any(math.hypot(rfcx_nat - px, rfcy_nat - py) <= 0.025 for px, py in claimed_roi_face_centers):
                        continue
                    d = math.hypot(rfcx_nat - hx, rfcy_nat - hy)
                    if (
                        d <= max_head_radius
                        and not _is_face_claimed_by_other_head(tid, rfcx_nat, rfcy_nat, d)
                        and d < best_roi_dist
                    ):
                        best_roi_dist = d
                        best_roi_face = rf
                        best_roi_nat_xy = (rfcx_nat, rfcy_nat)
                if best_roi_face is not None:
                    if best_roi_nat_xy is not None:
                        claimed_roi_face_centers.append(best_roi_nat_xy)
                    prev_p1 = track_to_face_ctx.get(tid)
                    if prev_p1 is None:
                        track_to_face_ctx[tid] = (roi_work, best_roi_face, up_scale)
                    else:
                        # Only replace Pass 1 when Pass 2 is genuinely better (higher det score or better frontal pose)
                        _, _, p1_det, p1_eye, p1_yaw, _ = _face_geometry(prev_p1[1])
                        _, _, p2_det, p2_eye, p2_yaw, _ = _face_geometry(best_roi_face)
                        p2_better = (p2_det >= p1_det + 0.02) or (
                            p2_det >= max(0.45, p1_det - 0.05) and p2_eye > p1_eye + 0.03 and p2_yaw <= p1_yaw
                        )
                        if p2_better:
                            track_to_face_ctx[tid] = (roi_work, best_roi_face, up_scale)

            # Pass 2B: Per-Track Synchronized Best-Shot Head-Crop Fallback (one-shot per crop, head-centered!)
            best_shot_fallback_ctx: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
            if best_head_crops:
                for tid, _, st_bs in tracks_needing_check:
                    if st_bs.locked_emp_id is not None or tid in overlapping_tids:
                        continue
                    existing_ctx = track_to_face_ctx.get(tid)
                    if existing_ctx is not None:
                        _, _, det_ex, eye_ex, yaw_ex, _ = _face_geometry(existing_ctx[1])
                        if det_ex >= 0.58 and eye_ex >= 0.14 and yaw_ex <= 1.0:
                            continue
                    bs_crop = best_head_crops.get(tid)
                    if bs_crop is None or bs_crop.size == 0:
                        continue
                    # One-shot guard: evaluate each unique cached crop at most ONCE so a stale failing crop
                    # can NEVER loop for 5s driving face_mismatch_count >= 2 or resetting no_face_streak!
                    crop_sig = hash((bs_crop.shape, int(bs_crop[0, 0, 0]), int(bs_crop[-1, -1, 0]), int(bs_crop.mean())))
                    if st_bs.last_best_shot_sig == crop_sig:
                        continue
                    st_bs.last_best_shot_sig = crop_sig
                    bh_c, bw_c = bs_crop.shape[:2]
                    if bh_c < 20 or bw_c < 20:
                        continue
                    bs_up = 1.0
                    bs_work = bs_crop
                    if max(bw_c, bh_c) < 320:
                        bs_up = min(3.0, 320.0 / float(max(1, max(bw_c, bh_c))))
                        if bs_up > 1.08:
                            bs_work = cv2.resize(
                                bs_crop,
                                (max(32, int(round(bw_c * bs_up))), max(32, int(round(bh_c * bs_up)))),
                                interpolation=cv2.INTER_CUBIC,
                            )
                        else:
                            bs_up = 1.0
                    bs_work = _enhance_head_roi(bs_work)
                    bs_faces = self._detector.detect(bs_work, input_size=(320, 320), score_threshold=0.36, max_num=4)
                    bw_w, bh_w = float(bs_work.shape[1]), float(bs_work.shape[0])
                    best_bs_face = None
                    best_bs_score = -1.0
                    for bf in bs_faces:
                        if not _is_usable_face(bf, min_face_px=min_face_px * bs_up, min_det=0.44):
                            continue
                        # Require face center to lie within the track's own central head region (blocks neighbor corners)
                        bfcx_r = (float(bf[0]) + 0.5 * float(bf[2])) / max(1.0, bw_w)
                        bfcy_r = (float(bf[1]) + 0.5 * float(bf[3])) / max(1.0, bh_w)
                        if not (0.14 <= bfcx_r <= 0.86 and 0.05 <= bfcy_r <= 0.88):
                            continue
                        if float(bf[-1]) > best_bs_score:
                            best_bs_score = float(bf[-1])
                            best_bs_face = bf
                    if best_bs_face is not None:
                        if existing_ctx is None:
                            track_to_face_ctx[tid] = (bs_work, best_bs_face, bs_up)
                        else:
                            best_shot_fallback_ctx[tid] = (bs_work, best_bs_face, bs_up)

            for tid, _, st in tracks_needing_check:
                ctx = track_to_face_ctx.get(tid)
                if ctx is None:
                    if st.locked_emp_id is None:
                        st.no_face_streak = min(30, st.no_face_streak + 1)
                        if not st.id_reason:
                            st.id_reason = (
                                "back view · no face"
                                if tid in back_turned_tids
                                else ("side view · no face" if tid in side_profile_tids else "no usable face")
                            )
                    continue
                face_img, best_face, up_scale = ctx
                st.face_detected_ever = True
                _, _, _, eye_chk, yaw_chk, _ = _face_geometry(best_face)
                steep_side_now = bool(yaw_chk > 1.05 or eye_chk < 0.14)
                st.is_steep_side_face = steep_side_now
                if not steep_side_now:
                    st.no_face_streak = 0
                elif st.locked_emp_id is None:
                    st.no_face_streak = min(30, st.no_face_streak + 1)
                aligned = self._recognizer.align_crop(face_img, best_face)
                emb = self._recognizer.feature(aligned)

                # Layer 3: Asymmetric Self-Healing Auto-Unlock for already-locked tracks
                if st.locked_emp_id is not None and st.locked_emp_id in profiles:
                    # Freeze mismatch unlocking whenever another active track overlaps this person's box
                    # so a foreground person sitting/passing in front can NEVER steal or poison the rear lock!
                    my_bbox = bbox_map.get(tid)
                    overlapped_by_other = False
                    if my_bbox is not None:
                        for other_tid_ov, other_bbox_ov in tracked_norms:
                            if other_tid_ov != tid and _bbox_norm_iou(my_bbox, other_bbox_ov) >= 0.25:
                                overlapped_by_other = True
                                break
                    locked_prof = profiles[st.locked_emp_id]
                    l_max, l_cent = self._score_profile(emb, locked_prof)
                    if up_scale > 1.05 or l_max < match_threshold:
                        emb_tta = self._recognizer.feature_tta(aligned)
                        t_max, t_cent = self._score_profile(emb_tta, locked_prof)
                        if t_max > l_max:
                            emb, l_max, l_cent = emb_tta, t_max, t_cent
                    unlock_floor = max(0.24, match_threshold - 0.08)
                    if l_max >= unlock_floor and l_cent >= max(0.20, unlock_floor - 0.06):
                        st.mismatch_strikes = 0
                        st.had_face_mismatch = False
                        st.face_mismatch_count = 0
                        st.face_vetoed_emps.pop(st.locked_emp_id, None)
                        st.locked_by_torso = False
                        st.locked_by_anchor = False
                        st.locked_by_body_reid = False
                        st.face_verify_hits = min(100, st.face_verify_hits + 1)
                        st.last_verified_at = now
                        st.locked_conf = max(st.locked_conf, l_max)
                        native_fw_v = float(best_face[2]) / max(1.0, up_scale)
                        _, _, det_v, eye_v, yaw_v, _ = _face_geometry(best_face)
                        base_max_v = float(np.max(locked_prof.base_embeddings @ emb)) if locked_prof.centroid.shape[0] == emb.shape[0] else 0.0
                        base_cent_v = float(_normalize_vec(locked_prof.base_embeddings.mean(axis=0)) @ emb) if locked_prof.centroid.shape[0] == emb.shape[0] else 0.0
                        if (
                            native_fw_v >= min_face_px
                            and det_v >= 0.58
                            and eye_v >= 0.18
                            and yaw_v <= 0.78
                            and base_max_v >= match_threshold
                            and base_cent_v >= max(0.28, match_threshold - 0.06)
                        ):
                            st.strong_face_verified = True
                            self._face_verified_today.add(st.locked_emp_id)
                            self._maybe_adapt_session_gallery(
                                locked_prof, emb, best_face, profiles, match_threshold, allow_side_angle=False
                            )
                        elif (
                            st.face_verify_hits >= 2
                            and native_fw_v >= min_face_px
                            and det_v >= 0.44
                            and base_max_v >= max(0.28, match_threshold - 0.08)
                        ):
                            # Side-seated employees (e.g. Parul with eye_span=0.05..0.13) verified across >=2 face checks
                            # still qualify as today-verified so they build an upper-body Re-ID gallery!
                            self._face_verified_today.add(st.locked_emp_id)
                            if st.strong_face_verified and tid not in overlapping_tids and native_fw_v >= 16.0 and det_v >= 0.50:
                                self._maybe_adapt_session_gallery(
                                    locked_prof, emb, best_face, profiles, match_threshold, allow_side_angle=True
                                )
                        elif (
                            st.strong_face_verified
                            and tid not in overlapping_tids
                            and native_fw_v >= 16.0
                            and det_v >= 0.50
                        ):
                            # Continuous-track safe side-profile self-enrollment:
                            # This track was ALREADY frontally verified; learn its live 60-85° desk side angle!
                            self._maybe_adapt_session_gallery(
                                locked_prof, emb, best_face, profiles, match_threshold, allow_side_angle=True
                            )
                        continue
                    if overlapped_by_other and st.strong_face_verified:
                        continue

                    other_profiles = {
                        k: v for k, v in profiles.items() if k != st.locked_emp_id
                    }
                    other_prof, other_sim = self._match_embedding(
                        emb, other_profiles, match_threshold + 0.03, min_margin=float(face_match_margin)
                    )
                    is_strong_lock = st.strong_face_verified or (
                        not st.locked_by_body_reid and st.locked_conf >= max(0.45, match_threshold + 0.10)
                    )
                    is_reid_only_lock = st.locked_by_body_reid or st.locked_by_torso or st.locked_by_anchor
                    hard_negative_face = l_max < max(0.16, match_threshold - 0.18)
                    clear_unlock_seen = _is_clear_unlock_face(best_face, scale=up_scale)
                    strict_frontal_seen = _is_strict_frontal_clear_face(best_face, scale=up_scale)
                    native_fw_ul = float(best_face[2]) / max(0.25, float(up_scale))
                    _, _, det_ul, eye_ul, yaw_ul, pitch_ul = _face_geometry(best_face)
                    usable_reid_unlock_face = (
                        native_fw_ul >= 14.0
                        and det_ul >= 0.45
                        and eye_ul >= 0.12
                        and yaw_ul <= 1.4
                        and (0.16 <= pitch_ul <= 0.86)
                    )
                    if is_strong_lock and not is_reid_only_lock:
                        # Strongly face-verified tracks NEVER flip on 1 borderline 0.37 hit ("Parul hijack" guard)
                        if (
                            other_prof is not None
                            and strict_frontal_seen
                            and other_sim >= max(0.46, match_threshold + 0.12)
                        ):
                            st.mismatch_strikes += 1
                            required_strikes = 1 if other_sim >= 0.58 else 2
                        elif hard_negative_face and strict_frontal_seen:
                            st.mismatch_strikes += 1
                            required_strikes = 3
                        else:
                            required_strikes = 4
                    elif other_prof is not None:
                        st.mismatch_strikes += 1
                        required_strikes = 1 if (clear_unlock_seen or is_reid_only_lock) else 2
                    elif is_reid_only_lock and l_max < 0.22 and (clear_unlock_seen or usable_reid_unlock_face):
                        # Tentative Body-ReID / seat-anchor locks MUST self-heal fast even on partial faces behind a laptop!
                        st.mismatch_strikes += 1
                        required_strikes = 1 if clear_unlock_seen else 2
                    elif hard_negative_face and not st.locked_by_torso and (
                        (st.locked_by_anchor and clear_unlock_seen)
                        or (st.locked_by_body_reid and clear_unlock_seen)
                        or strict_frontal_seen
                    ):
                        # Biometric face mismatch immediately overrides appearance Re-ID or seat anchor
                        st.mismatch_strikes += 1
                        required_strikes = 1
                    else:
                        if clear_unlock_seen:
                            st.mismatch_strikes += 1
                        required_strikes = 2

                    if st.mismatch_strikes >= required_strikes:
                        unlocked_emp_id = int(st.locked_emp_id)
                        logger.info(
                            "Auto-unlocking track #%d from %s after %d face mismatch rechecks (sim=%.3f, other=%.3f, reid=%s)",
                            tid,
                            st.locked_name,
                            st.mismatch_strikes,
                            l_max,
                            other_sim,
                            is_reid_only_lock,
                        )
                        self._employee_anchors.pop(unlocked_emp_id, None)
                        if self._emp_last_tid.get(unlocked_emp_id) == tid:
                            self._emp_last_tid.pop(unlocked_emp_id, None)
                        self._clear_lock(st)
                        self._recently_cleared_tids.add(tid)
                        st.had_face_mismatch = True
                        st.had_face_mismatch_at = now
                        if is_reid_only_lock and l_max < 0.22:
                            # Permanently veto this employee on this track so Body Re-ID can NEVER re-hijack it!
                            st.face_vetoed_emps[unlocked_emp_id] = max(2, st.face_vetoed_emps.get(unlocked_emp_id, 0) + 2)
                            if other_prof is None:
                                st.face_mismatch_count += 1
                        # Do NOT fall through to unlocked track evaluation on the SAME failing frame
                        # (prevents double-incrementing face_mismatch_count to 2 on a single bad frame!)
                        continue
                    else:
                        continue

                # Unlocked track: Fast-path Raw ArcFace first; run 2x TTA ONLY when raw match is missing or borderline
                _, _, _, _, yaw_face, _ = _face_geometry(best_face)
                eff_match_th = float(match_threshold)
                eff_margin = max(float(face_match_margin), 0.10) if yaw_face > 1.1 else float(face_match_margin)
                matched_raw, sim_r, cent_r, sec_r = self._match_embedding_detailed(
                    emb, profiles, eff_match_th, min_margin=eff_margin
                )
                if matched_raw is not None and sim_r >= (eff_match_th + 0.08):
                    best_eval_emb, matched_prof, sim, cent, second_max = emb, matched_raw, sim_r, cent_r, sec_r
                else:
                    emb_tta = self._recognizer.feature_tta(aligned)
                    matched_tta, sim_t, cent_t, sec_t = self._match_embedding_detailed(
                        emb_tta, profiles, eff_match_th, min_margin=eff_margin
                    )
                    if matched_tta is not None and (matched_raw is None or sim_t > sim_r):
                        best_eval_emb, matched_prof, sim, cent, second_max = emb_tta, matched_tta, sim_t, cent_t, sec_t
                    elif matched_raw is not None:
                        best_eval_emb, matched_prof, sim, cent, second_max = emb, matched_raw, sim_r, cent_r, sec_r
                    else:
                        best_eval_emb = emb_tta if sim_t >= sim_r else emb
                        matched_prof, sim, cent, second_max = None, max(sim_r, sim_t), max(cent_r, cent_t), max(sec_r, sec_t)

                # If live face was blurry/steep-side and failed to match cleanly, evaluate synchronized Best-Shot crop now!
                if (matched_prof is None or sim < max(0.42, eff_match_th)) and tid in best_shot_fallback_ctx:
                    bs_img_f, bs_face_f, bs_up_f = best_shot_fallback_ctx[tid]
                    if _is_lockable_face(bs_face_f, scale=bs_up_f, min_face_px=min_face_px):
                        bs_aligned = self._recognizer.align_crop(bs_img_f, bs_face_f)
                        bs_emb = self._recognizer.feature(bs_aligned)
                        _, _, _, _, bs_yaw_f, _ = _face_geometry(bs_face_f)
                        bs_eff_margin = max(float(face_match_margin), 0.10) if bs_yaw_f > 1.1 else float(face_match_margin)
                        bs_m, bs_s, bs_c, bs_sec = self._match_embedding_detailed(
                            bs_emb, profiles, eff_match_th, min_margin=bs_eff_margin
                        )
                        if bs_m is None or bs_s < (eff_match_th + 0.08):
                            bs_emb_t = self._recognizer.feature_tta(bs_aligned)
                            bs_mt, bs_st, bs_ct, bs_sect = self._match_embedding_detailed(
                                bs_emb_t, profiles, eff_match_th, min_margin=bs_eff_margin
                            )
                            if bs_mt is not None and (bs_m is None or bs_st > bs_s):
                                bs_emb, bs_m, bs_s, bs_c, bs_sec = bs_emb_t, bs_mt, bs_st, bs_ct, bs_sect
                        if bs_m is not None and (matched_prof is None or bs_s > sim + 0.01):
                            best_eval_emb, matched_prof, sim, cent, second_max = bs_emb, bs_m, bs_s, bs_c, bs_sec
                            best_face, up_scale, eff_margin = bs_face_f, bs_up_f, bs_eff_margin

                if not _is_lockable_face(best_face, scale=up_scale, min_face_px=min_face_px):
                    # NEVER poison global _negative_body_embs from non-lockable (steeply pitched / downward-looking) faces!
                    continue

                # Accumulate temporal face history across unlocked frames for small/downward CCTV SNR boost
                max_hist = max(1, int(face_temporal_window))
                st.face_emb_history.append(best_eval_emb.copy())
                if len(st.face_emb_history) > max_hist:
                    st.face_emb_history = st.face_emb_history[-max_hist:]

                pooled_prof = None
                pooled_sim = 0.0
                pooled_cent = 0.0
                pooled_sec = 0.0
                if len(st.face_emb_history) >= 2:
                    pooled_emb = _normalize_vec(np.mean(np.stack(st.face_emb_history, axis=0), axis=0))
                    # Respect face_temporal_window (default 2) so temporal pooling actually fires on upscaled distant faces
                    pool_th = max(0.35, eff_match_th - 0.03) if (up_scale >= 1.8 and len(st.face_emb_history) >= max(2, max_hist)) else eff_match_th
                    pool_margin = max(eff_margin, 0.10) if pool_th < eff_match_th else eff_margin
                    pooled_prof, pooled_sim, pooled_cent, pooled_sec = self._match_embedding_detailed(
                        pooled_emb, profiles, pool_th, min_margin=pool_margin
                    )
                    if matched_prof is None and pooled_prof is not None:
                        matched_prof, sim, cent, second_max = pooled_prof, pooled_sim, pooled_cent, pooled_sec
                        best_eval_emb = pooled_emb

                if matched_prof is not None:
                    st.had_face_mismatch = False
                    st.face_mismatch_count = 0
                    st.face_vetoed_emps.pop(matched_prof.employee_id, None)
                    st.candidate_misses = 0
                    if st.candidate_emp_id == matched_prof.employee_id and (now - st.candidate_last_at) <= 8.0:
                        st.candidate_hits += 1
                    else:
                        st.candidate_emp_id = matched_prof.employee_id
                        st.candidate_hits = 1
                        st.candidate_first_at = now
                    st.candidate_last_at = now

                    native_fw = float(best_face[2]) / max(0.25, float(up_scale))
                    _, _, det_s, eye_sp, yaw_r, pitch_r = _face_geometry(best_face)
                    clear_34_desk_face = native_fw >= 28.0 and det_s >= 0.60 and eye_sp >= 0.12 and yaw_r <= 1.45
                    semi_frontal_1hit = (
                        (native_fw >= max(min_face_px, 14.0) and det_s >= 0.48 and eye_sp >= 0.12 and yaw_r <= 1.25)
                        or clear_34_desk_face
                    )
                    # Two-Tier Production Biometric Security Gate (de-stacked cleanly against DB config):
                    # - TIER 1 (FIRST ARRIVAL OF THE DAY): Zero false arrivals for absent staff while respecting DB face_match_threshold!
                    # - TIER 2 (ALREADY VERIFIED TODAY): Fast re-lock with pose-cone & base_max guard on EVERY branch.
                    sim_margin = (sim - second_max) if len(profiles) >= 2 else 1.0
                    base_max_cand = float(np.max(matched_prof.base_embeddings @ best_eval_emb)) if matched_prof.centroid.shape[0] == best_eval_emb.shape[0] else 0.0
                    is_verified_today = (
                        matched_prof.employee_id in self._face_verified_today
                        or any(
                            ot != tid
                            and ot in active_tids
                            and ost.locked_emp_id == matched_prof.employee_id
                            for ot, ost in self._track_states.items()
                        )
                    )

                    if not is_verified_today:
                        first_1hit_margin_ok = (len(profiles) < 2) or (sim_margin >= max(eff_margin + 0.06, 0.14))
                        first_multi_margin_ok = (len(profiles) < 2) or (sim_margin >= max(eff_margin + 0.04, 0.12))
                        multi_hit_margin_ok = first_multi_margin_ok
                        one_hit_lock = (
                            first_1hit_margin_ok
                            and native_fw >= max(min_face_px, 22.0)
                            and det_s >= 0.65
                            and eye_sp >= 0.18
                            and yaw_r <= 0.80
                            and (0.20 <= pitch_r <= 0.82)
                            and sim >= max(0.52, eff_match_th + 0.08)
                            and base_max_cand >= max(0.50, eff_match_th + 0.06)
                            and cent >= max(0.40, eff_match_th - 0.02)
                        )
                        two_hit_lock = (
                            first_multi_margin_ok
                            and st.candidate_hits >= 3
                            and (now - st.candidate_first_at) >= 0.8
                            and native_fw >= max(min_face_px, 18.0)
                            and det_s >= 0.58
                            and eye_sp >= 0.16
                            and yaw_r <= 0.95
                            and (0.18 <= pitch_r <= 0.84)
                            and sim >= max(0.44, eff_match_th)
                            and base_max_cand >= max(0.42, eff_match_th - 0.01)
                            and cent >= max(0.34, eff_match_th - 0.05)
                        )
                        pooled_hit_lock = False
                    else:
                        one_hit_margin_ok = (len(profiles) < 2) or (sim_margin >= max(eff_margin, 0.10))
                        high_margin_1hit_ok = (len(profiles) >= 2) and (sim_margin >= max(eff_margin + 0.04, 0.14))
                        multi_hit_margin_ok = (len(profiles) < 2) or (sim_margin >= float(eff_margin))
                        pose_cone_1hit_ok = eye_sp >= 0.14 and yaw_r <= 1.35 and (0.16 <= pitch_r <= 0.86)
                        # Extreme side profiles require >= 2 hits; 1-hit branch ALWAYS enforces pose_cone_1hit_ok
                        side_1hit_min = 0.46 if (yaw_r > 1.2 and not clear_34_desk_face) else max(0.42, eff_match_th)
                        one_hit_lock = (
                            (
                                one_hit_margin_ok
                                and base_max_cand >= max(0.36, eff_match_th - 0.02)
                                and (
                                    (
                                        semi_frontal_1hit
                                        and sim >= side_1hit_min
                                        and cent >= max(0.29, eff_match_th - 0.06)
                                    )
                                    or (
                                        pose_cone_1hit_ok
                                        and native_fw >= max(min_face_px, 16.0)
                                        and det_s >= 0.48
                                        and sim >= max(0.42, side_1hit_min)
                                        and cent >= max(0.30, eff_match_th - 0.05)
                                    )
                                )
                            )
                            or (
                                high_margin_1hit_ok
                                and semi_frontal_1hit
                                and (yaw_r <= 1.2 or clear_34_desk_face)
                                and sim >= max(0.38, eff_match_th)
                                and base_max_cand >= max(0.35, eff_match_th - 0.02)
                                and cent >= max(0.28, eff_match_th - 0.07)
                            )
                        )
                        two_hit_lock = (
                            st.candidate_hits >= 2
                            and sim >= eff_match_th
                            and cent >= max(0.24, eff_match_th - 0.06)
                            and base_max_cand >= max(0.26, eff_match_th - 0.03)
                            and multi_hit_margin_ok
                        )
                        pooled_hit_lock = (
                            pooled_prof is not None
                            and pooled_prof.employee_id == matched_prof.employee_id
                            and len(st.face_emb_history) >= 2
                            and base_max_cand >= max(0.26, eff_match_th - 0.02)
                            and pooled_sim >= eff_match_th
                            and (len(profiles) < 2 or (pooled_sim - pooled_sec) >= float(eff_margin))
                        )
                    if one_hit_lock or two_hit_lock or pooled_hit_lock:
                        st.locked_emp_id = matched_prof.employee_id
                        st.locked_name = matched_prof.name
                        st.locked_role = matched_prof.role
                        st.locked_conf = sim
                        st.locked_by_torso = False
                        st.locked_by_anchor = False
                        st.locked_by_body_reid = False
                        st.face_verify_hits = max(1, int(st.candidate_hits))
                        st.last_verified_at = now
                        st.mismatch_strikes = 0
                        st.candidate_misses = 0
                        # Proactive Biometric Face Preemption: if another track only held this employee via
                        # Body-ReID / torso / anchor (NOT biometric face), unlock that hijacker immediately!
                        for other_tid_p, other_st_p in self._track_states.items():
                            if (
                                other_tid_p != tid
                                and other_tid_p in active_tids
                                and other_st_p.locked_emp_id == matched_prof.employee_id
                                and (other_st_p.locked_by_body_reid or other_st_p.locked_by_torso or other_st_p.locked_by_anchor)
                            ):
                                logger.info(
                                    "Biometric preemption: real face on #%d (%s, sim=%.3f) preempts Re-ID lock on #%d",
                                    tid,
                                    matched_prof.name,
                                    sim,
                                    other_tid_p,
                                )
                                other_st_p.face_vetoed_emps[matched_prof.employee_id] = max(
                                    2, other_st_p.face_vetoed_emps.get(matched_prof.employee_id, 0) + 2
                                )
                                self._clear_lock(other_st_p)
                                self._recently_cleared_tids.add(other_tid_p)
                        base_max_u = float(np.max(matched_prof.base_embeddings @ best_eval_emb)) if matched_prof.centroid.shape[0] == best_eval_emb.shape[0] else 0.0
                        base_cent_u = float(_normalize_vec(matched_prof.base_embeddings.mean(axis=0)) @ best_eval_emb) if matched_prof.centroid.shape[0] == best_eval_emb.shape[0] else 0.0
                        strong_1hit = (
                            one_hit_lock
                            and eye_sp >= 0.14
                            and yaw_r <= 1.35
                            and (0.16 <= pitch_r <= 0.86)
                            and base_max_u >= max(0.35, match_threshold - 0.01)
                            and base_cent_u >= max(0.28, match_threshold - 0.06)
                        )
                        strong_multihit = (
                            (st.candidate_hits >= 2 or pooled_hit_lock)
                            and native_fw >= min_face_px
                            and det_s >= 0.48
                            and eye_sp >= 0.12
                            and yaw_r <= 1.45
                            and multi_hit_margin_ok
                            and base_max_u >= max(0.28, match_threshold - 0.03)
                            and base_cent_u >= max(0.24, match_threshold - 0.07)
                        )
                        if strong_1hit or strong_multihit:
                            st.strong_face_verified = True
                            self._face_verified_today.add(matched_prof.employee_id)
                            self._prune_negative_pools_for_profile(matched_prof)
                            self._maybe_adapt_session_gallery(
                                matched_prof, best_eval_emb, best_face, profiles, match_threshold, scale=up_scale
                            )
                        elif st.candidate_hits >= 2 and base_max_u >= max(0.26, match_threshold - 0.08):
                            # Side-profile multi-hit face locks (e.g. Parul) also qualify as today-verified!
                            self._face_verified_today.add(matched_prof.employee_id)
                            self._prune_negative_pools_for_profile(matched_prof)
                else:
                    native_fw_n = float(best_face[2]) / max(0.25, float(up_scale))
                    _, _, det_n, eye_n, yaw_n, pitch_n = _face_geometry(best_face)
                    clear_frontal_stranger = (
                        native_fw_n >= min_face_px
                        and det_n >= 0.62
                        and eye_n >= 0.18
                        and yaw_n <= 0.85
                        and (0.22 <= pitch_n <= 0.80)
                        and sim < max(0.26, match_threshold - 0.08)
                    )
                    if clear_frontal_stranger:
                        st.had_face_mismatch = True
                        st.had_face_mismatch_at = now
                        st.face_mismatch_count = min(20, st.face_mismatch_count + 1)
                        st.id_reason = "face did not match"
                        for vp_id, vp in profiles.items():
                            p_sim_v, _ = self._score_profile(best_eval_emb, vp)
                            if p_sim_v < 0.22:
                                inc_v = 2 if p_sim_v < 0.18 else 1
                                st.face_vetoed_emps[vp_id] = min(10, st.face_vetoed_emps.get(vp_id, 0) + inc_v)
                        # Only record global negative body/torso from UNOCCLUDED strangers (never overlapping coworkers!)
                        u_bvecs_stranger: list[np.ndarray] = []
                        if tid not in overlapping_tids:
                            neg_tsig = extract_pose_torso_signature(raw_frame_bgr, kps_map.get(tid))
                            if neg_tsig is not None:
                                matches_emp_torso = any(
                                    float(np.max(np.stack(p.torso_signatures, axis=0) @ neg_tsig)) >= 0.45
                                    for p in profiles.values()
                                    if p.torso_signatures
                                )
                                if not matches_emp_torso:
                                    self._record_negative_torso(neg_tsig)
                            if self._body_reid is not None and tid in bbox_map:
                                u_bvecs_stranger = self._body_reid.extract_dual(raw_frame_bgr, bbox_map[tid], kps_norm=kps_map.get(tid))
                                for nbv in u_bvecs_stranger:
                                    matches_emp_body = any(
                                        self._score_body_gallery(nbv, p.body_embeddings) >= 0.62
                                        for p in profiles.values()
                                        if p.body_embeddings
                                    )
                                    if not matches_emp_body:
                                        self._record_negative_body(nbv)
                        if tid in bbox_map and not st.unknown_cluster_id:
                            u_tsig_stranger = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_map[tid], kps_map.get(tid))
                            st.unknown_cluster_id = self._assign_unknown_cluster(u_bvecs_stranger, u_tsig_stranger)
                    st.candidate_misses += 1
                    if st.candidate_misses >= 3:
                        st.candidate_emp_id = None
                        st.candidate_hits = 0
                        st.candidate_misses = 0

        # Spatial Desk Continuity Re-Attachment (disabled by default -> enable_chair_anchor_reattach=False)
        active_locked_emps: set[int] = {
            st.locked_emp_id
            for tid in active_tids
            for st in (self._track_states.get(tid),)
            if st is not None and st.locked_emp_id is not None
        }
        if enable_chair_anchor_reattach:
            for emp_id in list(self._employee_anchors.keys()):
                prev_cx, prev_cy, prev_bbox, prev_ts, _ = self._employee_anchors[emp_id]
                if (now - prev_ts) > 45.0 or emp_id not in profiles:
                    self._employee_anchors.pop(emp_id, None)
                    self._anchor_empty_since.pop(emp_id, None)
                    continue
                if emp_id in active_locked_emps:
                    self._anchor_empty_since.pop(emp_id, None)
                    continue
                seat_occupied = any(
                    _bbox_norm_iou(b, prev_bbox) >= 0.20
                    or math.hypot((b[0] + b[2]) * 0.5 - prev_cx, (b[1] + b[3]) * 0.5 - prev_cy) <= 0.14
                    for _, b in tracked_norms
                )
                if not seat_occupied:
                    empty_since = self._anchor_empty_since.setdefault(emp_id, now)
                    if (now - empty_since) >= 8.0:
                        self._employee_anchors.pop(emp_id, None)
                        self._anchor_empty_since.pop(emp_id, None)
                else:
                    self._anchor_empty_since.pop(emp_id, None)

            for tid, bbox_norm in tracked_norms:
                st = self._track_states.get(tid)
                if (
                    st is None
                    or tid in overlapping_tids
                    or st.locked_emp_id is not None
                    or st.candidate_emp_id is not None
                    or st.had_face_mismatch
                ):
                    continue
                curr_cx = (bbox_norm[0] + bbox_norm[2]) * 0.5
                curr_cy = (bbox_norm[1] + bbox_norm[3]) * 0.5
                track_tsig = extract_pose_torso_signature(raw_frame_bgr, kps_map.get(tid)) if kps_map else None
                track_neg_t = (
                    float(np.max(np.stack(self._negative_torso_sigs, axis=0) @ track_tsig))
                    if (track_tsig is not None and self._negative_torso_sigs)
                    else 0.0
                )
                candidates: list[tuple[float, float, int, float]] = []
                for emp_id, (prev_cx, prev_cy, prev_bbox, prev_ts, prev_conf) in self._employee_anchors.items():
                    if emp_id in active_locked_emps or emp_id not in profiles:
                        continue
                    if (now - prev_ts) > 45.0:
                        continue
                    prof_c = profiles[emp_id]
                    if prof_c.torso_signatures and track_tsig is not None:
                        t_sim = float(np.max(np.stack(prof_c.torso_signatures, axis=0) @ track_tsig))
                        if t_sim < 0.48 or t_sim <= (track_neg_t + 0.12):
                            continue
                    dist = math.hypot(curr_cx - prev_cx, curr_cy - prev_cy)
                    iou = _bbox_norm_iou(bbox_norm, prev_bbox)
                    if dist <= 0.13 and iou >= 0.28:
                        candidates.append((dist, -iou, emp_id, prev_conf))
                if not candidates:
                    continue
                candidates.sort()
                best_dist, _, best_emp_id, best_prev_conf = candidates[0]
                if len(candidates) >= 2 and (candidates[1][0] - best_dist) < 0.03:
                    continue
                prof = profiles[best_emp_id]
                st.locked_emp_id = best_emp_id
                st.locked_name = prof.name
                st.locked_role = prof.role
                st.locked_conf = round(max(match_threshold, min(0.54, best_prev_conf * 0.90)), 3)
                st.locked_by_anchor = True
                st.locked_by_torso = False
                st.strong_face_verified = False
                st.last_checked_at = -999.0
                st.last_verified_at = now
                st.mismatch_strikes = 0
                active_locked_emps.add(best_emp_id)
                logger.info(
                    "Spatial desk continuity: re-attached track #%d -> %s (dist=%.3f)",
                    tid,
                    prof.name,
                    best_dist,
                )
        else:
            self._employee_anchors.clear()
            self._anchor_empty_since.clear()

        # Same-Day Pose-Torso Re-ID (disabled by default -> enable_torso_reid=False, pure facial biometrics!)
        torso_profiles = [p for p in profiles.values() if p.torso_signatures] if enable_torso_reid else []
        if enable_torso_reid and torso_profiles and kps_map:
            for tid, _ in tracked_norms:
                st = self._track_states.get(tid)
                if (
                    st is None
                    or st.locked_emp_id is not None
                    or st.candidate_emp_id is not None
                    or st.had_face_mismatch
                ):
                    continue
                kps_norm = kps_map.get(tid)
                tsig = extract_pose_torso_signature(raw_frame_bgr, kps_norm)
                if tsig is None:
                    continue
                t_scores: list[tuple[float, _EnrolledProfile]] = []
                for prof in torso_profiles:
                    t_max = float(np.max(np.stack(prof.torso_signatures, axis=0) @ tsig))
                    t_scores.append((t_max, prof))
                t_scores.sort(key=lambda item: item[0], reverse=True)
                best_t, best_t_prof = t_scores[0]
                second_t = t_scores[1][0] if len(t_scores) >= 2 else 0.0
                best_neg_t = (
                    float(np.max(np.stack(self._negative_torso_sigs, axis=0) @ tsig))
                    if self._negative_torso_sigs
                    else 0.0
                )
                margin_ok = len(t_scores) < 2 or (best_t - second_t) >= 0.22
                neg_clear = best_t > (best_neg_t + 0.22)
                if (
                    best_t >= 0.56
                    and margin_ok
                    and neg_clear
                    and best_t_prof.employee_id not in active_locked_emps
                ):
                    if st.torso_emp_id == best_t_prof.employee_id:
                        st.torso_hits += 1
                    else:
                        st.torso_emp_id = best_t_prof.employee_id
                        st.torso_hits = 1
                    if st.torso_hits >= 3:
                        st.locked_emp_id = best_t_prof.employee_id
                        st.locked_name = best_t_prof.name
                        st.locked_role = best_t_prof.role
                        st.locked_conf = 0.53  # conservative cap (< 0.55) so clear face overrides if needed
                        st.locked_by_torso = True
                        st.locked_by_anchor = False
                        st.strong_face_verified = False
                        st.last_verified_at = now
                        st.mismatch_strikes = 0
                        active_locked_emps.add(best_t_prof.employee_id)
                        logger.info(
                            "Same-day pose-torso Re-ID: locked track #%d -> %s (sim=%.3f, neg=%.3f)",
                            tid,
                            best_t_prof.name,
                            best_t,
                            best_neg_t,
                        )
                else:
                    st.torso_emp_id = None
                    st.torso_hits = 0

        def _unoccluded_upper_box(tid_u: int, b_u: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
            """Clip a rear seated person's bbox above any overlapping foreground coworker (e.g. Parul behind Meethanshu)."""
            ux1, uy1, ux2, uy2 = b_u
            ubw, ubh = max(0.02, ux2 - ux1), max(0.02, uy2 - uy1)
            clip_y2 = uy1 + 0.48 * ubh
            for otid_u, ob_u in tracked_norms:
                if otid_u == tid_u:
                    continue
                if ob_u[3] > uy2 + 0.03 and _bbox_norm_iou(b_u, ob_u) >= 0.12:
                    # Foreground coworker covers lower portion — clip strictly above foreground top edge
                    clip_y2 = min(clip_y2, max(uy1 + 0.30 * ubh, ob_u[1] + 0.015))
            return (ux1 + 0.08 * ubw, uy1, ux2 - 0.08 * ubw, max(uy1 + 0.25 * ubh, min(uy2, clip_y2)))

        def _unoccluded_horizontal_slice(tid_h: int, b_h: tuple[float, float, float, float]) -> Optional[tuple[float, float, float, float]]:
            """When standing side-by-side next to a seated coworker (e.g. Mitali beside Pari), trim the overlapping side."""
            hx1, hy1, hx2, hy2 = b_h
            hbw = max(0.02, hx2 - hx1)
            cx1, cx2 = hx1, hx2
            trimmed = False
            for otid_h, ob_h in tracked_norms:
                if otid_h == tid_h:
                    continue
                if _bbox_norm_iou(b_h, ob_h) < 0.12:
                    continue
                # Neighbor on left -> keep clean right half; neighbor on right -> keep clean left half
                if (ob_h[0] + ob_h[2]) * 0.5 < (hx1 + hx2) * 0.5:
                    cand_x1 = max(cx1, ob_h[2] - 0.01)
                    if (cx2 - cand_x1) >= max(0.06, 0.40 * hbw):
                        cx1 = cand_x1
                        trimmed = True
                else:
                    cand_x2 = min(cx2, ob_h[0] + 0.01)
                    if (cand_x2 - cx1) >= max(0.06, 0.40 * hbw):
                        cx2 = cand_x2
                        trimmed = True
            return (cx1, hy1, cx2, hy2) if trimmed and (cx2 - cx1) >= 0.06 else None

        # Learn today's clothing/torso & 360 OSNet appearance STRICTLY from strong biometric face locks
        # (NEVER from weak 1-hit side guesses — eliminates cross-employee Re-ID gallery self-poisoning!)
        for tid, bbox_norm in tracked_norms:
            st = self._track_states.get(tid)
            is_bio_face_gallery_ok = (
                st is not None
                and st.locked_emp_id is not None
                and not st.locked_by_torso
                and not st.locked_by_anchor
                and not st.locked_by_body_reid
                and (st.strong_face_verified or (st.face_verify_hits >= 2 and st.locked_conf >= 0.40) or (st.face_verify_hits >= 1 and st.locked_conf >= 0.44))
            )
            if is_bio_face_gallery_ok:
                if tid not in torso_overlapping_tids:
                    tsig = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                elif tid in torso_boxes:
                    tsig = _extract_bbox_clothing_sig(raw_frame_bgr, torso_boxes[tid], None)
                else:
                    tsig = _extract_bbox_clothing_sig(raw_frame_bgr, _unoccluded_upper_box(tid, bbox_norm), None)
                if tsig is not None:
                    self._record_torso_signature(st.locked_emp_id, tsig)

        if enable_body_reid and self._body_reid is not None:
            for tid, bbox_norm in tracked_norms:
                st = self._track_states.get(tid)
                if st is None:
                    continue
                if st.locked_emp_id is None:
                    # Always cache OSNet + HSV clothing on unlocked tracks (especially fast INNER_DOOR -> MAIN_DOOR
                    # walkers!) so the unlocked Main-Door Crossing Correlator NEVER sees empty last_body_vecs!
                    if (now - st.last_body_sample_at) >= 0.30:
                        st.last_body_sample_at = now
                        u_is_ov = tid in overlapping_tids
                        u_qbox = _unoccluded_upper_box(tid, bbox_norm) if u_is_ov else bbox_norm
                        u_qkps = None if u_is_ov else kps_map.get(tid)
                        u_bvecs_c = self._extract_reid_dual(raw_frame_bgr, u_qbox, kps_norm=u_qkps, is_subcrop=u_is_ov)
                        if u_bvecs_c:
                            st.last_body_vecs = u_bvecs_c
                        u_tsig_c = _extract_bbox_clothing_sig(raw_frame_bgr, u_qbox, u_qkps)
                        if u_tsig_c is not None:
                            st.last_torso_sig = u_tsig_c
                    continue
                is_bio_face_ok = (
                    not st.locked_by_torso
                    and not st.locked_by_anchor
                    and not st.locked_by_body_reid
                    and (st.strong_face_verified or (st.face_verify_hits >= 2 and st.locked_conf >= 0.40) or (st.face_verify_hits >= 1 and st.locked_conf >= 0.44))
                )
                # Allow overlapping Body-ReID tracks (not in reid_blocked_tids) to run their keepalive refresh!
                if tid in overlapping_tids and not is_bio_face_ok and not (st.locked_by_body_reid and tid not in reid_blocked_tids):
                    continue
                is_walkin_learn = is_bio_face_ok and (now - st.first_seen_at) <= 12.0
                sample_cd = 0.25 if is_walkin_learn else (0.35 if (tid in back_turned_tids or tid in doorway_cropped_tids) else 0.70)
                if (now - st.last_body_sample_at) < sample_cd:
                    continue
                st.last_body_sample_at = now
                if tid not in overlapping_tids and is_bio_face_ok:
                    bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                    if bvecs:
                        st.last_body_vecs = bvecs
                    u_vecs = self._extract_reid_dual(raw_frame_bgr, _unoccluded_upper_box(tid, bbox_norm), kps_norm=None, is_subcrop=True)
                    if u_vecs:
                        st.last_upper_body_vecs = u_vecs
                    vb_t = _classify_pose_view_bucket(kps_map.get(tid))
                    for bv in bvecs:
                        self._record_body_embedding(st.locked_emp_id, bv, view_bucket=vb_t)
                elif tid in overlapping_tids and is_bio_face_ok:
                    # Shared-table fix: learn unoccluded inner torso OR foreground-clipped head+shoulders crop (as subcrop!)
                    upper_box_t = _unoccluded_upper_box(tid, bbox_norm)
                    u_vecs = self._extract_reid_dual(raw_frame_bgr, upper_box_t, kps_norm=None, is_subcrop=True)
                    if u_vecs:
                        st.last_upper_body_vecs = u_vecs
                    if tid not in torso_overlapping_tids and tid in torso_boxes:
                        t_bvecs = self._extract_reid_dual(raw_frame_bgr, torso_boxes[tid], kps_norm=None, is_subcrop=True) or u_vecs
                    else:
                        t_bvecs = u_vecs
                    if t_bvecs:
                        st.last_body_vecs = t_bvecs
                    vb_t = _classify_pose_view_bucket(kps_map.get(tid))
                    for bv in t_bvecs:
                        self._record_body_embedding(st.locked_emp_id, bv, view_bucket=vb_t)
                elif st.locked_by_body_reid and st.locked_emp_id in profiles and tid not in reid_blocked_tids:
                    use_sub_k = tid in overlapping_tids and tid in torso_boxes
                    q_box = torso_boxes[tid] if use_sub_k else bbox_norm
                    q_kps = None if use_sub_k else kps_map.get(tid)
                    bvecs = self._extract_reid_dual(raw_frame_bgr, q_box, kps_norm=q_kps, is_subcrop=use_sub_k)
                    if bvecs:
                        st.last_body_vecs = bvecs
                    prof_r = profiles[st.locked_emp_id]
                    if prof_r.body_embeddings and bvecs:
                        sim_keep = self._score_body_gallery_multi(bvecs, prof_r.body_embeddings)
                        if sim_keep >= max(0.55, body_reid_threshold - 0.06):
                            st.last_verified_at = now
                            st.reid_low_strikes = 0
                        elif sim_keep < 0.45 and tid not in overlapping_tids:
                            st.reid_low_strikes += 1
                else:
                    bvecs = self._body_reid.extract_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                    if bvecs:
                        st.last_body_vecs = bvecs

            # Zero-Flicker 1-Frame Track-Break Stitcher: bridges brief ByteTrack drops while facing down/back/doorway
            # Also supports occlusion-safe same-seat head-proximity stitching (e.g. Parul -> Person 13 behind Meethanshu)!
            if self._lost_verified_tracks:
                stitch_pairs: list[tuple[float, int, int, int, float]] = []
                for tid, bbox_norm in tracked_norms:
                    st = self._track_states.get(tid)
                    is_door_crop_st = tid in doorway_cropped_tids
                    if (
                        st is None
                        or st.locked_emp_id is not None
                        or st.candidate_emp_id is not None
                        or st.had_face_mismatch
                        or st.face_mismatch_count >= 2
                    ):
                        continue
                    # Pose-Human Gate: allow head-cropped standing doorway persons while still blocking empty chairs
                    if kps_norms is not None and not _has_valid_human_pose(
                        kps_map.get(tid), bbox_norm=bbox_norm, allow_doorway_cropped=is_door_crop_st
                    ):
                        continue
                    is_ov_stitch = tid in reid_blocked_tids
                    if is_ov_stitch:
                        # Extract STRICTLY from unoccluded upper head+shoulders above any foreground coworker!
                        bvecs = self._extract_reid_dual(raw_frame_bgr, _unoccluded_upper_box(tid, bbox_norm), kps_norm=None, is_subcrop=True)
                    elif tid in overlapping_tids:
                        # Minor overlap (0.05..0.14) with a foreground coworker: include unoccluded upper-body crop too!
                        bvecs = (
                            self._extract_reid_dual(raw_frame_bgr, _unoccluded_upper_box(tid, bbox_norm), kps_norm=None, is_subcrop=True)
                            + self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                        )
                    else:
                        bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                    if not bvecs:
                        continue
                    cx = (bbox_norm[0] + bbox_norm[2]) * 0.5
                    cy = (bbox_norm[1] + bbox_norm[3]) * 0.5
                    bw = max(0.04, bbox_norm[2] - bbox_norm[0])
                    bh = max(0.04, bbox_norm[3] - bbox_norm[1])
                    cur_head = st.last_head_xy
                    neg_b = (
                        self._score_body_gallery_multi(bvecs, self._negative_body_embs)
                        if self._negative_body_embs
                        else 0.0
                    )
                    for lost_tid, info in self._lost_verified_tracks.items():
                        if (now - float(info["lost_at"])) > stitch_win:
                            continue
                        emp_id = int(info["emp_id"])
                        # Room-Physics Guard: an employee who physically left into INNER_DOOR or MAIN_DOOR
                        # can NEVER be stitched onto a desk track in the main room!
                        if (
                            emp_id in active_locked_emps
                            or emp_id in self._inner_room_emps
                            or emp_id in self._departed_main_door_emps
                            or emp_id not in profiles
                        ):
                            continue
                        if st.face_vetoed_emps.get(emp_id, 0) >= 2:
                            continue
                        lb = info["last_bbox"]
                        lcx = (lb[0] + lb[2]) * 0.5
                        lcy = (lb[1] + lb[3]) * 0.5
                        dist = math.hypot(cx - lcx, cy - lcy)
                        iou = _bbox_norm_iou(bbox_norm, lb)
                        lhead = info.get("last_head_xy")
                        hdist = (
                            math.hypot(cur_head[0] - lhead[0], cur_head[1] - lhead[1])
                            if (cur_head is not None and lhead is not None)
                            else 999.0
                        )
                        if is_ov_stitch:
                            # Overlapping rear-seat/stool stitch allows rolling/leaning left-right up to 0.18 head dist
                            # (still strictly gated by OSNet upper-body >= 0.60 + zero face veto!)
                            if hdist > 0.18 and iou < 0.22:
                                continue
                        else:
                            max_step = max(0.20, 1.15 * max(bw, bh))
                            if iou < 0.14 and dist > max_step and hdist > 0.16:
                                continue
                        ref_vecs = (
                            list(info.get("upper_body_vecs") or [])
                            + list(info.get("body_vecs") or [])
                            + list(profiles[emp_id].body_embeddings)
                        )
                        if not ref_vecs:
                            continue
                        # Cross-room jump guard: if track is NOT in the same seat (iou < 0.14 and hdist > 0.16),
                        # require matching clothing HSV (>= 0.45) so a differently-dressed stranger cannot hijack!
                        if iou < 0.14 and hdist > 0.16 and profiles[emp_id].torso_signatures:
                            st_tsig = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                            if st_tsig is not None:
                                st_hsv = float(np.max(np.stack(profiles[emp_id].torso_signatures, axis=0) @ st_tsig))
                                if st_hsv < 0.45:
                                    continue
                        # Symmetric gallery scoring between sim_s and other_best_s prevents artificial margin inflation
                        sim_s = self._score_body_gallery_multi(bvecs, ref_vecs)
                        other_best_s = max(
                            (
                                self._score_body_gallery_multi(bvecs, op.body_embeddings)
                                for oeid, op in profiles.items()
                                if oeid != emp_id and oeid in self._face_verified_today and op.body_embeddings
                            ),
                            default=0.0,
                        )
                        if other_best_s > 0.0 and (sim_s - other_best_s) < max(0.08, body_reid_margin):
                            continue
                        req_stitch_th = max(0.60, stitch_reid_threshold) if is_ov_stitch else stitch_reid_threshold
                        if sim_s >= req_stitch_th and (
                            not self._negative_body_embs or (sim_s - neg_b) >= body_reid_margin
                        ):
                            stitch_pairs.append((sim_s + 0.35 * iou + max(0.0, 0.15 - hdist), tid, lost_tid, emp_id, sim_s))
                stitch_pairs.sort(key=lambda item: item[0], reverse=True)
                stitched_tids: set[int] = set()
                consumed_lost: set[int] = set()
                for _, tid, lost_tid, emp_id, sim_s in stitch_pairs:
                    if tid in stitched_tids or lost_tid in consumed_lost or emp_id in active_locked_emps:
                        continue
                    st = self._track_states.get(tid)
                    prof_s = profiles.get(emp_id)
                    if st is None or prof_s is None:
                        continue
                    st.locked_emp_id = emp_id
                    st.locked_name = prof_s.name
                    st.locked_role = prof_s.role
                    st.locked_conf = round(min(0.88, max(0.58, sim_s)), 3)
                    st.locked_by_body_reid = True
                    st.locked_by_torso = False
                    st.locked_by_anchor = False
                    st.strong_face_verified = False
                    st.reid_low_strikes = 0
                    st.last_verified_at = now
                    st.mismatch_strikes = 0
                    stitched_tids.add(tid)
                    consumed_lost.add(lost_tid)
                    active_locked_emps.add(emp_id)
                    self._lost_verified_tracks.pop(lost_tid, None)
                    logger.info(
                        "1-Frame Track Stitch: #%d -> %s (dropped #%d, OSNet=%.3f, back=%s, door=%s)",
                        tid,
                        prof_s.name,
                        lost_tid,
                        sim_s,
                        tid in back_turned_tids,
                        tid in doorway_cropped_tids,
                    )

            # 360 Deep Body Re-ID Recovery (ALL-Gallery Margin Guard -> eliminates Deepak->Meethanshu swaps!)
            all_body_profiles = [
                p
                for p in profiles.values()
                if p.body_embeddings
            ]
            reid_candidates = [
                p
                for p in all_body_profiles
                if p.employee_id in self._face_verified_today and p.employee_id not in active_locked_emps
            ]
            reid_proposals: list[tuple[float, int, _EnrolledProfile, float, bool, bool, float]] = []
            inner_polys_reid = [
                dz.get("points", [])
                for dz in (door_zones or [])
                if dz.get("zone_type") == "inner_door" and len(dz.get("points") or []) >= 3
            ]
            inner_spawn_margin = 0.01
            if reid_candidates:
                for tid, bbox_norm in tracked_norms:
                    st = self._track_states.get(tid)
                    is_back_tid = (tid in back_turned_tids) or (st is not None and st.no_face_streak >= 2)
                    is_side_unmatched = (tid in side_profile_tids) or (st is not None and st.is_steep_side_face)
                    is_door_tid = tid in doorway_cropped_tids
                    is_no_face_reid = is_back_tid or is_door_tid or is_side_unmatched
                    if st is None or st.locked_emp_id is not None:
                        continue
                    spawned_at_inner_door = bool(
                        self._inner_room_emps
                        and (
                            st.emerged_from_inner_door
                            or (
                                inner_polys_reid
                                and st.spawn_foot_xy is not None
                                and min(
                                    (_polygon_edge_distance(st.spawn_foot_xy, ip) for ip in inner_polys_reid),
                                    default=float("inf"),
                                ) <= inner_spawn_margin
                            )
                        )
                    )
                    foot_speed_reid = 0.0
                    if len(st.foot_history) >= 2:
                        dt_fh = st.foot_history[-1][2] - st.foot_history[0][2]
                        if dt_fh >= 0.08:
                            foot_speed_reid = math.hypot(
                                st.foot_history[-1][0] - st.foot_history[0][0],
                                st.foot_history[-1][1] - st.foot_history[0][1],
                            ) / dt_fh
                    is_fast_walker = foot_speed_reid >= 0.08
                    if st.face_mismatch_count >= 2:
                        # Confirmed unregistered stranger whose face failed to match ANY employee >=2 times:
                        # NEVER allow cross-room Body Re-ID to slap an enrolled employee's name onto them!
                        st.body_reid_emp_id = None
                        st.body_reid_hits = 0
                        st.id_reason = "face did not match"
                        u_bvecs_m = self._body_reid.extract_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                        u_tsig_m = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                        st.unknown_cluster_id = self._assign_unknown_cluster(u_bvecs_m, u_tsig_m)
                        continue
                    if tid in reid_blocked_tids and not spawned_at_inner_door:
                        st.id_reason = "back view · overlap blocked" if is_back_tid else "overlap blocked"
                        continue
                    if st.candidate_emp_id is not None:
                        # Cross-Modal Face+Body 1-Hit Fusion: if Hit #1 ArcFace candidate ALSO matches today's
                        # top-1 OSNet body gallery (>=0.65, OR >=0.52 when emerged from INNER_DOOR & in _inner_room_emps),
                        # lock IMMEDIATELY instead of stalling on 'Verifying...' waiting for Face Hit #2!
                        cand_eid_cm = int(st.candidate_emp_id)
                        cand_prof_cm = profiles.get(cand_eid_cm)
                        if (
                            cand_prof_cm is not None
                            and cand_eid_cm in self._face_verified_today
                            and cand_eid_cm not in active_locked_emps
                            and cand_prof_cm.body_embeddings
                            and st.face_vetoed_emps.get(cand_eid_cm, 0) < 2
                            and (tid not in reid_blocked_tids or spawned_at_inner_door)
                        ):
                            if tid in clear_foreground_tids:
                                cm_bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                            elif tid in overlapping_tids and tid in torso_boxes and tid not in torso_overlapping_tids:
                                cm_bvecs = self._extract_reid_dual(raw_frame_bgr, torso_boxes[tid], kps_norm=None, is_subcrop=True)
                            elif tid in overlapping_tids or tid in reid_blocked_tids:
                                h_sl_cm = _unoccluded_horizontal_slice(tid, bbox_norm)
                                cm_box = h_sl_cm if h_sl_cm is not None else _unoccluded_upper_box(tid, bbox_norm)
                                cm_bvecs = self._extract_reid_dual(raw_frame_bgr, cm_box, kps_norm=None, is_subcrop=True)
                            else:
                                cm_bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                            if cm_bvecs:
                                cm_pool = (
                                    [p_cm for p_cm in all_body_profiles if p_cm.employee_id in self._inner_room_emps]
                                    if (spawned_at_inner_door and cand_eid_cm in self._inner_room_emps)
                                    else all_body_profiles
                                )
                                cm_scores = sorted(
                                    (
                                        (self._score_body_gallery_multi(cm_bvecs, p_cm.body_embeddings), p_cm.employee_id)
                                        for p_cm in cm_pool
                                    ),
                                    key=lambda item: item[0],
                                    reverse=True,
                                )
                                cm_neg_b = (
                                    self._score_body_gallery_multi(cm_bvecs, self._negative_body_embs)
                                    if self._negative_body_embs
                                    else 0.0
                                )
                                cm_req = 0.52 if (spawned_at_inner_door and cand_eid_cm in self._inner_room_emps) else 0.65
                                cm_margin_ok = (len(cm_scores) < 2) or (
                                    (cm_scores[0][0] - cm_scores[1][0]) >= max(0.06, float(body_reid_margin))
                                )
                                if (
                                    cm_scores
                                    and cm_scores[0][1] == cand_eid_cm
                                    and cm_scores[0][0] >= cm_req
                                    and cm_margin_ok
                                    and (not self._negative_body_embs or (cm_scores[0][0] - cm_neg_b) >= 0.06)
                                ):
                                    # Keep locked_by_body_reid=True so 1-hit fusion NEVER masquerades as a biometric face lock,
                                    # pollutes body galleries, or evicts real ArcFace locks!
                                    st.locked_emp_id = cand_prof_cm.employee_id
                                    st.locked_name = cand_prof_cm.name
                                    st.locked_role = cand_prof_cm.role
                                    st.locked_conf = round(min(0.60, max(0.38, cm_scores[0][0] * 0.75)), 3)
                                    st.locked_by_body_reid = True
                                    st.locked_by_torso = False
                                    st.locked_by_anchor = False
                                    st.strong_face_verified = False
                                    st.reid_low_strikes = 0
                                    st.id_reason = ""
                                    st.last_verified_at = now
                                    st.mismatch_strikes = 0
                                    st.candidate_misses = 0
                                    active_locked_emps.add(cand_prof_cm.employee_id)
                                    logger.info(
                                        "Cross-Modal Face+Body 1-Hit Fusion: locked #%d -> %s (OSNet=%.3f, inner=%s)",
                                        tid,
                                        cand_prof_cm.name,
                                        cm_scores[0][0],
                                        spawned_at_inner_door,
                                    )
                                    continue
                        if not spawned_at_inner_door:
                            st.id_reason = "verifying face..."
                            continue
                    if kps_norms is not None and not _has_valid_human_pose(
                        kps_map.get(tid), bbox_norm=bbox_norm, allow_doorway_cropped=(is_door_tid or spawned_at_inner_door)
                    ):
                        st.id_reason = "partial pose"
                        continue
                    if tid in clear_foreground_tids:
                        bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                        track_tsig_reid = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                    elif tid in overlapping_tids and tid in torso_boxes and tid not in torso_overlapping_tids:
                        bvecs = self._extract_reid_dual(raw_frame_bgr, torso_boxes[tid], kps_norm=None, is_subcrop=True)
                        track_tsig_reid = _extract_bbox_clothing_sig(raw_frame_bgr, torso_boxes[tid], None)
                    elif tid in overlapping_tids or tid in reid_blocked_tids:
                        h_slice = _unoccluded_horizontal_slice(tid, bbox_norm)
                        reid_crop_box = h_slice if h_slice is not None else _unoccluded_upper_box(tid, bbox_norm)
                        bvecs = self._extract_reid_dual(raw_frame_bgr, reid_crop_box, kps_norm=None, is_subcrop=True)
                        # Pass kps_norm=None so _extract_bbox_clothing_sig crops the unoccluded box instead of occluded foreground!
                        track_tsig_reid = _extract_bbox_clothing_sig(raw_frame_bgr, reid_crop_box, None)
                    else:
                        bvecs = self._extract_reid_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                        track_tsig_reid = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                    if not bvecs:
                        st.id_reason = "crop too small"
                        continue
                    st.last_body_vecs = bvecs
                    if track_tsig_reid is not None:
                        st.last_torso_sig = track_tsig_reid

                    # Score against ALL face-verified employees (including currently seated ones!) so a single absent
                    # employee NEVER gets a free margin bypass when a different coworker walks in!
                    all_scores: list[tuple[float, float, float, _EnrolledProfile]] = []
                    for prof in all_body_profiles:
                        osnet_s = self._score_body_gallery_multi(bvecs, prof.body_embeddings)
                        hsv_s = (
                            float(np.max(np.stack(prof.torso_signatures, axis=0) @ track_tsig_reid))
                            if (track_tsig_reid is not None and prof.torso_signatures)
                            else -1.0
                        )
                        fused_s = (0.80 * osnet_s + 0.20 * hsv_s) if hsv_s >= 0.0 else osnet_s
                        all_scores.append((fused_s, osnet_s, hsv_s, prof))
                    all_scores.sort(key=lambda item: item[0], reverse=True)

                    # Inner-Room-First Selection: when a track physically stepped out of INNER_DOOR while we know
                    # exactly which employee(s) are inside _inner_room_emps, score those inner-room occupants directly
                    # so an already-seated main-room coworker (in active_locked_emps) can NEVER block recognition!
                    inner_only_scores = [
                        item
                        for item in all_scores
                        if item[3].employee_id in self._inner_room_emps
                        and item[3].employee_id not in active_locked_emps
                        and st.face_vetoed_emps.get(item[3].employee_id, 0) < 2
                    ] if spawned_at_inner_door else []

                    if inner_only_scores and not st.had_face_mismatch:
                        best_fused, best_b, best_hsv, best_b_prof = inner_only_scores[0]
                        second_fused = inner_only_scores[1][0] if len(inner_only_scores) >= 2 else 0.0
                    else:
                        best_fused, best_b, best_hsv, best_b_prof = all_scores[0]
                        # Room-Physics & Anti-Swap Guard:
                        # - If closest body match is ALREADY seated elsewhere, face-vetoed,
                        #   departed via MAIN_DOOR, OR inside INNER_DOOR (when this track did NOT emerge
                        #   from INNER_DOOR!) -> STRICTLY REJECT so an inner-room employee (e.g. Meethanshu)
                        #   can NEVER be slapped onto a coworker sitting in the main room (e.g. Parul)!
                        if (
                            best_b_prof.employee_id in active_locked_emps
                            or best_b_prof.employee_id in self._departed_main_door_emps
                            or (best_b_prof.employee_id in self._inner_room_emps and not spawned_at_inner_door)
                            or st.face_vetoed_emps.get(best_b_prof.employee_id, 0) >= 2
                        ):
                            st.body_reid_emp_id = None
                            st.body_reid_hits = 0
                            if st.face_vetoed_emps.get(best_b_prof.employee_id, 0) >= 2:
                                st.id_reason = "face vetoed"
                                st.unknown_cluster_id = self._assign_unknown_cluster(bvecs, track_tsig_reid)
                            continue
                        second_fused = all_scores[1][0] if len(all_scores) >= 2 else 0.0
                    neg_b = (
                        self._score_body_gallery_multi(bvecs, self._negative_body_embs)
                        if self._negative_body_embs
                        else 0.0
                    )
                    single_gallery = len(all_body_profiles) < 2
                    is_true_back_or_door = (tid in back_turned_tids) or is_door_tid
                    is_non_frontal_or_door = is_true_back_or_door or is_side_unmatched or (st.no_face_streak >= 2)
                    in_room_lost_emps = {
                        int(info_r["emp_id"])
                        for info_r in self._lost_verified_tracks.values()
                        if (now - float(info_r["lost_at"])) <= in_room_reloc_win
                        and int(info_r["emp_id"]) not in active_locked_emps
                        and int(info_r["emp_id"]) not in self._departed_main_door_emps
                        and int(info_r["emp_id"]) not in self._inner_room_emps
                    }
                    in_room_reloc_prior = bool(
                        (not single_gallery)
                        and (best_b_prof.employee_id in in_room_lost_emps)
                        and (not st.had_face_mismatch)
                        and st.face_mismatch_count == 0
                        and (is_no_face_reid or best_hsv >= 0.54)
                    )
                    inner_room_prior = bool(
                        spawned_at_inner_door
                        and (best_b_prof.employee_id in self._inner_room_emps)
                        and (not st.had_face_mismatch)
                    )
                    # Restart-ONLY Seat + Clothing Continuity: ONLY active during the first 120s after server restart
                    # for seats loaded from DB (`_reloaded_seat_emp_ids`), NEVER live during the workday when Coworker B
                    # (e.g. Parul) sits in Coworker A's (e.g. Meethanshu's) warm chair after A walks into INNER DOOR!
                    seat_mem_rec = self._persisted_seat_memory.get(best_b_prof.employee_id)
                    seat_continuity_prior = False
                    if (
                        seat_mem_rec is not None
                        and best_b_prof.employee_id in self._reloaded_seat_emp_ids
                        and (time.time() - self._startup_wall_ts) <= 120.0
                        and (not st.had_face_mismatch)
                        and st.face_mismatch_count == 0
                        and best_b_prof.employee_id not in active_locked_emps
                        and best_b_prof.employee_id not in self._inner_room_emps
                        and best_b_prof.employee_id not in self._departed_main_door_emps
                    ):
                        s_box, s_ts = seat_mem_rec
                        wall_now = time.time()
                        if 0.0 <= (wall_now - s_ts) <= 360.0:
                            s_iou = _bbox_norm_iou(bbox_norm, s_box)
                            s_dist = math.hypot(
                                (bbox_norm[0] + bbox_norm[2]) * 0.5 - (s_box[0] + s_box[2]) * 0.5,
                                (bbox_norm[1] + bbox_norm[3]) * 0.5 - (s_box[1] + s_box[3]) * 0.5,
                            )
                            if s_iou >= 0.25 or s_dist <= 0.12:
                                seat_continuity_prior = True
                    if inner_room_prior:
                        inner_solo = len(self._inner_room_emps) == 1
                        effective_reid_th = 0.52 if inner_solo else 0.56
                        effective_reid_margin = 0.05
                        if inner_solo:
                            margin_ok = True
                        else:
                            second_inner_fused = inner_only_scores[1][0] if len(inner_only_scores) >= 2 else 0.0
                            margin_ok = (best_fused - second_inner_fused) >= effective_reid_margin
                        neg_ok = (not self._negative_body_embs) or ((best_b - neg_b) >= effective_reid_margin)
                        if best_hsv >= 0.0:
                            min_hsv = 0.36 if inner_solo else 0.40
                            torso_ok = best_hsv >= min_hsv
                            # Solo inner-room occupant with strong matching clothing (>=0.45) unlocks even on partial back crop!
                            if inner_solo and best_hsv >= 0.45 and best_b >= 0.44:
                                effective_reid_th = 0.44
                        else:
                            torso_ok = best_b >= (0.52 if inner_solo else 0.58)
                    elif seat_continuity_prior:
                        effective_reid_th = 0.56 if best_hsv >= 0.48 else 0.64
                        effective_reid_margin = 0.06
                        margin_ok = single_gallery or (best_fused - second_fused) >= effective_reid_margin
                        neg_ok = (not self._negative_body_embs) or ((best_b - neg_b) >= effective_reid_margin)
                        torso_ok = (best_hsv >= 0.48) if best_hsv >= 0.0 else (best_b >= 0.64)
                    elif in_room_reloc_prior:
                        # Cross-room seat move (e.g. Mitali walks from right desk to left chair in 90° side profile)
                        effective_reid_th = 0.58 if best_hsv >= 0.52 else 0.64
                        effective_reid_margin = 0.08
                        margin_ok = (best_fused - second_fused) >= effective_reid_margin
                        neg_ok = (not self._negative_body_embs) or ((best_b - neg_b) >= effective_reid_margin)
                        torso_ok = (best_hsv >= 0.52) if best_hsv >= 0.0 else (best_b >= 0.64)
                    else:
                        if st.face_mismatch_count >= 1:
                            # Never allow generic clothing Re-ID to slap an employee name onto a track
                            # that already produced a clear non-matching face!
                            st.body_reid_emp_id = None
                            st.body_reid_hits = 0
                            st.id_reason = "face did not match"
                            continue
                        # Respect configured body_reid_threshold (0.68) & body_reid_margin (0.08) directly
                        # without stacking +0.08/+0.12 inflation on top! Includes 90° 1-ear side profiles cleanly.
                        pure_side_clothing_consensus = (
                            (not single_gallery)
                            and (is_side_unmatched or st.no_face_streak >= 2)
                            and (not st.had_face_mismatch)
                            and st.face_mismatch_count == 0
                            and best_hsv >= 0.48
                        )
                        base_reid = float(body_reid_threshold)
                        effective_reid_th = (
                            min(0.74, base_reid + 0.04)
                            if single_gallery
                            else (
                                base_reid
                                if (is_non_frontal_or_door or pure_side_clothing_consensus)
                                else min(0.73, base_reid + 0.03)
                            )
                        )
                        if st.had_face_mismatch:
                            effective_reid_th = max(effective_reid_th, min(0.74, base_reid + 0.05))
                        effective_reid_margin = (
                            float(body_reid_margin)
                            if is_non_frontal_or_door
                            else max(0.09, float(body_reid_margin))
                        )
                        margin_ok = single_gallery or (best_fused - second_fused) >= effective_reid_margin
                        neg_ok = (not self._negative_body_embs) or ((best_b - neg_b) >= effective_reid_margin)
                        if best_hsv >= 0.0:
                            min_hsv = 0.56 if single_gallery else (0.48 if st.had_face_mismatch else (0.38 if is_true_back_or_door else 0.45))
                            torso_ok = (best_hsv >= min_hsv) or ((not single_gallery) and is_non_frontal_or_door and best_b >= min(0.74, base_reid + 0.06) and best_hsv >= 0.35)
                        elif single_gallery:
                            torso_ok = best_b >= min(0.76, base_reid + 0.06)
                        elif not is_non_frontal_or_door:
                            torso_ok = best_b >= min(0.74, base_reid + 0.04)
                        else:
                            torso_ok = True

                    if best_b >= effective_reid_th and margin_ok and neg_ok and torso_ok:
                        reid_proposals.append((best_b, tid, best_b_prof, neg_b, (inner_room_prior or in_room_reloc_prior or seat_continuity_prior), is_fast_walker, best_hsv))
                    else:
                        st.body_reid_emp_id = None
                        st.body_reid_hits = 0
                        if best_b < effective_reid_th:
                            st.id_reason = f"back/body {best_b:.2f} < {effective_reid_th:.2f}"
                        elif not torso_ok:
                            st.id_reason = f"clothing mismatch ({max(0.0, best_hsv):.2f})"
                        elif not margin_ok:
                            st.id_reason = f"ambiguous body ({best_fused - second_fused:.2f})"
                        elif not neg_ok:
                            st.id_reason = "matches un-enrolled body"
                        # Never stamp 'Visitor' cluster on an overlapping/seated turned-away person who hasn't shown a non-matching face!
                        if st.face_mismatch_count >= 1 or (tid not in overlapping_tids):
                            st.unknown_cluster_id = self._assign_unknown_cluster(bvecs, track_tsig_reid)

                reid_proposals.sort(key=lambda item: item[0], reverse=True)
                assigned_reid_tids: set[int] = set()
                for best_b, tid, best_b_prof, neg_b, is_inner_prior, is_fast_w, best_hsv_p in reid_proposals:
                    if tid in assigned_reid_tids or best_b_prof.employee_id in active_locked_emps:
                        continue
                    st = self._track_states.get(tid)
                    if st is None:
                        continue
                    if st.body_reid_emp_id == best_b_prof.employee_id:
                        st.body_reid_hits += 1
                    else:
                        st.body_reid_emp_id = best_b_prof.employee_id
                        st.body_reid_hits = 1
                    assigned_reid_tids.add(tid)
                    is_no_face_p = (
                        (tid in back_turned_tids)
                        or (tid in side_profile_tids)
                        or (tid in doorway_cropped_tids)
                        or st.no_face_streak >= 2
                        or st.is_steep_side_face
                    )
                    fast_corridor_1hit = (
                        is_no_face_p
                        and is_fast_w
                        and best_b >= max(0.70, float(body_reid_threshold))
                        and (best_hsv_p < 0.0 or best_hsv_p >= 0.46)
                    )
                    req_reid_hits = (
                        1
                        if (
                            is_inner_prior
                            or fast_corridor_1hit
                            or (is_no_face_p and best_b >= min(0.74, float(body_reid_threshold) + 0.04))
                        )
                        else (2 if is_no_face_p else 3)
                    )
                    if st.body_reid_hits >= req_reid_hits:
                        st.locked_emp_id = best_b_prof.employee_id
                        st.locked_name = best_b_prof.name
                        st.locked_role = best_b_prof.role
                        st.locked_conf = round(min(0.84, max(0.55, best_b)), 3)
                        st.locked_by_body_reid = True
                        st.locked_by_torso = False
                        st.locked_by_anchor = False
                        st.strong_face_verified = False
                        st.reid_low_strikes = 0
                        st.id_reason = ""
                        st.last_verified_at = now
                        st.mismatch_strikes = 0
                        active_locked_emps.add(best_b_prof.employee_id)
                        self._reloaded_seat_emp_ids.discard(best_b_prof.employee_id)
                        logger.info(
                            "360 OSNet Body Re-ID: re-locked track #%d -> %s (sim=%.3f, neg=%.3f, back=%s, door=%s, inner_prior=%s, fast=%s)",
                            tid,
                            best_b_prof.name,
                            best_b,
                            neg_b,
                            tid in back_turned_tids,
                            tid in doorway_cropped_tids,
                            is_inner_prior,
                            is_fast_w,
                        )
            else:
                for tid, bbox_norm in tracked_norms:
                    st_nr = self._track_states.get(tid)
                    if st_nr is not None and st_nr.locked_emp_id is None:
                        if not st_nr.id_reason:
                            if tid in reid_blocked_tids:
                                st_nr.id_reason = "overlap blocked"
                            elif tid in back_turned_tids or st_nr.no_face_streak >= 2:
                                st_nr.id_reason = "back view · link name once"
                            else:
                                st_nr.id_reason = "no body profile today"
                        u_bvecs = (
                            self._body_reid.extract_dual(raw_frame_bgr, bbox_norm, kps_norm=kps_map.get(tid))
                            if self._body_reid is not None
                            else []
                        )
                        u_tsig = _extract_bbox_clothing_sig(raw_frame_bgr, bbox_norm, kps_map.get(tid))
                        st_nr.unknown_cluster_id = self._assign_unknown_cluster(u_bvecs, u_tsig)

        # Layer 4: Global 1-Employee-to-1-Track Mutual Exclusivity (no duplicate clones!)
        claims_by_emp: dict[int, list[tuple[int, _TrackIdentityState]]] = {}
        for tid in active_tids:
            st = self._track_states.get(tid)
            if st is not None and st.locked_emp_id is not None:
                claims_by_emp.setdefault(st.locked_emp_id, []).append((tid, st))

        for emp_id, claimants in claims_by_emp.items():
            if len(claimants) <= 1:
                continue
            # Ironclad Biometric Hierarchy: strong face > ANY ArcFace face match > Body Re-ID / anchor!
            # Prevents a 0.68 Body-ReID guess on an unregistered stranger from EVER defeating a 0.44 real face match!
            claimants.sort(
                key=lambda item: (
                    bool(item[1].strong_face_verified),
                    not (item[1].locked_by_body_reid or item[1].locked_by_torso or item[1].locked_by_anchor),
                    float(item[1].locked_conf),
                    float(item[1].last_verified_at),
                ),
                reverse=True,
            )
            winner_tid, winner_st = claimants[0]
            winner_is_face = not (winner_st.locked_by_body_reid or winner_st.locked_by_torso or winner_st.locked_by_anchor)
            for loser_tid, loser_st in claimants[1:]:
                logger.info(
                    "Mutual exclusivity: unlocking duplicate clone track #%d for employee_id=%d (winner=#%d, winner_face=%s)",
                    loser_tid,
                    emp_id,
                    winner_tid,
                    winner_is_face,
                )
                if winner_is_face and (loser_st.locked_by_body_reid or loser_st.locked_by_torso or loser_st.locked_by_anchor):
                    loser_st.face_vetoed_emps[emp_id] = max(2, loser_st.face_vetoed_emps.get(emp_id, 0) + 2)
                self._clear_lock(loser_st)
                self._recently_cleared_tids.add(loser_tid)

        track_identities: dict[int, dict[str, Any]] = {}
        present_employees: dict[int, dict[str, Any]] = {}
        for tid, bbox_norm in tracked_norms:
            st = self._track_states.get(tid)
            if st is not None and st.locked_emp_id is not None:
                if not st.locked_by_torso and not st.locked_by_anchor and not st.locked_by_body_reid:
                    self._employee_anchors[st.locked_emp_id] = (
                        (bbox_norm[0] + bbox_norm[2]) * 0.5,
                        (bbox_norm[1] + bbox_norm[3]) * 0.5,
                        bbox_norm,
                        now,
                        st.locked_conf,
                    )
                if st.strong_face_verified or st.face_verify_hits >= 1 or st.locked_by_body_reid:
                    wall_now_s = time.time()
                    prev_p_ts = self._seat_persist_last_ts.get(st.locked_emp_id, 0.0)
                    self._persisted_seat_memory[st.locked_emp_id] = (bbox_norm, wall_now_s)
                    if (wall_now_s - prev_p_ts) >= 45.0:
                        self._seat_persist_last_ts[st.locked_emp_id] = wall_now_s
                        self._dirty_cache_emp_ids.add(st.locked_emp_id)
                track_identities[tid] = {
                    "employee_id": st.locked_emp_id,
                    "name": st.locked_name,
                    "role": st.locked_role,
                    "confidence": round(st.locked_conf, 3),
                }
                # Biometric face locks OR same-day face-verified 360 OSNet Re-ID maintain presence cleanly
                if not st.locked_by_torso and not st.locked_by_anchor and (
                    not st.locked_by_body_reid or st.locked_emp_id in self._face_verified_today
                ):
                    prev = present_employees.get(st.locked_emp_id)
                    if prev is None or st.locked_conf > prev["confidence"]:
                        present_employees[st.locked_emp_id] = {
                            "employee_id": st.locked_emp_id,
                            "track_id": tid,
                            "confidence": round(st.locked_conf, 3),
                        }

        # Match BoT-SORT's ~80s lost-track buffer (320 frames @ 4 FPS) so a track restored after an occlusion
        # NEVER wakes up amnesic as 'Person X'!
        stale = [
            tid for tid, st in self._track_states.items() if tid not in active_tids and (now - st.last_seen_at) > 90.0
        ]
        for tid in stale:
            self._track_states.pop(tid, None)

        # Update per-employee foot-point trajectory ONLY (mixing torso center with foot_y corrupts velocity & door checks!)
        # Retroactively backfill pre-lock foot_history so fast INNER_DOOR -> MAIN_DOOR walkers always have a full
        # displacement & velocity vector even if they lock 0.2s before stepping out MAIN DOOR!
        for eid, info in present_employees.items():
            tid = int(info["track_id"])
            self._emp_last_tid[eid] = tid
            st_tr = self._track_states.get(tid)
            traj = self._emp_trajectories.setdefault(eid, [])
            if st_tr is not None and st_tr.foot_history:
                last_ts_ex = traj[-1][2] if traj else -1.0
                for pt_h in st_tr.foot_history:
                    ts_h = float(pt_h[2])
                    if ts_h > last_ts_ex and ts_h >= now - 8.0:
                        traj.append(pt_h)
                        last_ts_ex = ts_h
            else:
                b = bbox_map.get(tid)
                if b is not None:
                    cx_t = (b[0] + b[2]) * 0.5
                    foot_y_t = b[3]
                    torso_y_t = b[1] + 0.32 * max(0.02, b[3] - b[1])
                    traj.append((cx_t, foot_y_t, now, torso_y_t, b))
            self._emp_trajectories[eid] = [p for p in traj if p[2] >= now - 8.0][-16:]
            self._departed_main_door_emps.discard(eid)
            self._inner_room_emps.discard(eid)

        for eid, last_tid in list(self._emp_last_tid.items()):
            if eid in present_employees:
                continue
            b = bbox_map.get(last_tid)
            traj = self._emp_trajectories.get(eid)
            st_last = self._track_states.get(last_tid)
            # Only extend trajectory briefly (<=5s since last biometric verification) and NEVER follow an unlocked
            # or auto-cleared Visitor track forever!
            if (
                b is not None
                and traj
                and st_last is not None
                and last_tid not in self._recently_cleared_tids
                and not st_last.had_face_mismatch
                and (now - st_last.last_verified_at) <= 5.0
                and (now - traj[-1][2]) <= 5.0
                and last_tid not in track_identities
            ):
                cx_t = (b[0] + b[2]) * 0.5
                foot_y_t = b[3]
                torso_y_t = b[1] + 0.32 * max(0.02, b[3] - b[1])
                traj.append((cx_t, foot_y_t, now, torso_y_t, b))
                self._emp_trajectories[eid] = [p for p in traj if p[2] >= now - 8.0][-16:]
            elif st_last is None or last_tid in self._recently_cleared_tids or st_last.had_face_mismatch:
                self._emp_last_tid.pop(eid, None)

        active_unlocked_boxes = [
            bbox_map[tid]
            for tid in active_tids
            if tid in bbox_map
            and (self._track_states.get(tid) is None or self._track_states[tid].locked_emp_id is None)
        ]

        with self._lock:
            self._classify_departures(
                now=now,
                door_zones=door_zones,
                door_proximity_margin=door_proximity_margin,
                present_emp_ids=set(present_employees.keys()),
                active_tids=active_tids,
                active_unlocked_boxes=active_unlocked_boxes,
            )

        return track_identities, list(present_employees.values())

    def _classify_departures(
        self,
        now: float,
        door_zones: list[dict[str, Any]] | None,
        door_proximity_margin: float,
        present_emp_ids: set[int],
        active_tids: Optional[set[int]] = None,
        active_unlocked_boxes: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> None:
        """Classify departed tracks using strict tail trajectory + forward velocity ray (no false Inner Door catch-all)."""
        entry_polys = [
            dz.get("points", [])
            for dz in (door_zones or [])
            if dz.get("zone_type") == "entry_exit" and len(dz.get("points") or []) >= 3
        ]
        inner_polys = [
            dz.get("points", [])
            for dz in (door_zones or [])
            if dz.get("zone_type") == "inner_door" and len(dz.get("points") or []) >= 3
        ]
        self._exit_gate_configured = len(entry_polys) > 0
        if not self._exit_gate_configured:
            return

        _sample_door_distance = _sample_box_door_distance

        margin = max(0.02, float(door_proximity_margin))
        # Corridor momentum ray (0.13 catches people occluded 1 step before M·MAIN DOOR without cross-room false hits!)
        ray_margin = min(0.14, max(margin, 0.13))

        def _poly_centroid(poly: list[list[float]]) -> tuple[float, float]:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            return 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))

        cur_active_set = active_tids if active_tids is not None else set()

        def _retire_departed_emp_tracks(dep_eid: int) -> None:
            """Purge inactive track locks, stitch cache, and seat memory when an employee exits into a door.

            Prevents BoT-SORT lost-track recycling or seat/stitch caches from ever transferring a departed
            employee's face lock (e.g. Meethanshu walking into INNER_DOOR) onto a coworker (Parul) who sits in their chair!
            """
            for rt_tid, rt_st in list(self._track_states.items()):
                if rt_st.locked_emp_id == dep_eid and rt_tid not in cur_active_set:
                    self._track_states.pop(rt_tid, None)
                    self._recently_cleared_tids.add(rt_tid)
                    self._retired_door_tids.add(rt_tid)
            for l_tid, l_info in list(self._lost_verified_tracks.items()):
                if int(l_info.get("emp_id", -1)) == dep_eid:
                    self._lost_verified_tracks.pop(l_tid, None)
                    self._retired_door_tids.add(l_tid)
            self._emp_last_tid.pop(dep_eid, None)
            self._persisted_seat_memory.pop(dep_eid, None)
            self._reloaded_seat_emp_ids.discard(dep_eid)

        entry_centers = [_poly_centroid(p) for p in entry_polys]
        inner_centers = [_poly_centroid(p) for p in inner_polys]
        for present_eid in present_emp_ids:
            self._recent_main_exit_ts.pop(present_eid, None)
        for eid, traj in list(self._emp_trajectories.items()):
            if (
                eid in present_emp_ids
                or eid in self._inner_room_emps
                or eid in self._departed_main_door_emps
                or not traj
            ):
                continue
            # Anchor tail window to the employee's FINAL sample time (traj[-1][2] - 8.0), NOT wall `now - 8.0`
            # (eliminates the 8-second cliff that previously collapsed tail to 2 samples and erased confirmed exits!).
            end_ts = float(traj[-1][2])
            tail = [p for p in traj if float(p[2]) >= end_ts - 8.0][-8:] or traj[-2:]
            static_samples = tail[-2:]
            ray_pts: list[tuple[float, float]] = []
            ray_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

            t0, t1 = tail[0][2], tail[-1][2]
            dt = t1 - t0
            disp = 0.0
            speed = 0.0
            if dt >= 0.15:
                fx, fy = float(tail[0][0]), float(tail[0][1])
                lx, ly = float(tail[-1][0]), float(tail[-1][1])
                foot_disp = math.hypot(lx - fx, ly - fy)
                torso_disp = (
                    math.hypot(lx - fx, float(tail[-1][3]) - float(tail[0][3]))
                    if (len(tail[0]) >= 4 and len(tail[-1]) >= 4)
                    else 0.0
                )
                # Catch standing up from a chair right next to Main Door (e.g. Deepak) OR bending down for shoes!
                top_y_delta = (
                    abs(float(tail[-1][4][1]) - float(tail[0][4][1]))
                    if (len(tail[0]) >= 5 and len(tail[-1]) >= 5 and tail[0][4] is not None and tail[-1][4] is not None)
                    else 0.0
                )
                disp = max(foot_disp, torso_disp, top_y_delta)
                vx = max(-0.6, min(0.6, (lx - fx) / dt))
                vy = max(-0.6, min(0.6, (ly - fy) / dt))
                speed = math.hypot(vx, vy)
                if disp >= 0.05 and speed >= 0.04:
                    # Project BOTH foot ray and upper-torso ray for wall-mounted door frames
                    l_ty = float(tail[-1][3]) if len(tail[-1]) >= 4 else ly
                    for step in (0.35, 0.70, 1.05):
                        ray_pts.append(
                            (max(0.0, min(1.0, lx + vx * step)), max(0.0, min(1.0, ly + vy * step)))
                        )
                        if len(tail[-1]) >= 4:
                            ray_pts.append(
                                (max(0.0, min(1.0, lx + vx * step)), max(0.0, min(1.0, l_ty + vy * step)))
                            )
                    ray_end = (
                        max(-0.05, min(1.05, lx + vx * 1.1)),
                        max(-0.05, min(1.05, ly + vy * 1.1)),
                    )
                    ray_segments.append(((lx, ly), ray_end))
                    if len(tail[-1]) >= 4:
                        ray_end_t = (
                            max(-0.05, min(1.05, lx + vx * 1.1)),
                            max(-0.05, min(1.05, l_ty + vy * 1.1)),
                        )
                        ray_segments.append(((lx, l_ty), ray_end_t))

            # Anti-Deepak seated-in-front-of-door guard:
            # If the person had NO displacement (<0.04), they were standing/sitting stationary — NOT walking out!
            # Only treat static door overlap as an exit if they moved >=0.04 OR entered from outside the door.
            early_entry_d = (
                _sample_door_distance(tail[0], entry_polys[0])
                if len(entry_polys) == 1
                else min((_sample_door_distance(tail[0], p) for p in entry_polys), default=float("inf"))
            )
            early_inner_d = min(
                (_sample_door_distance(tail[0], p) for p in inner_polys),
                default=float("inf"),
            )
            # Use the FINAL exit position first! Checking min() over tail[-2:] caused a fast
            # INNER_DOOR -> MAIN_DOOR walker (tail[-2] at INNER_DOOR, tail[-1] at MAIN_DOOR) to tie at
            # d_inner=0.0 == d_entry=0.0 and falsely re-enter _inner_room_emps instead of firing MAIN_DOOR exit!
            last_sample = tail[-1]
            d_entry_last = min(
                (_sample_door_distance(last_sample, poly) for poly in entry_polys),
                default=float("inf"),
            )
            d_inner_last = min(
                (_sample_door_distance(last_sample, poly) for poly in inner_polys),
                default=float("inf"),
            )
            if d_entry_last <= margin or d_inner_last <= margin:
                d_entry_static = d_entry_last
                d_inner_static = d_inner_last
            else:
                d_entry_static = min(
                    (_sample_door_distance(sm, poly) for sm in static_samples for poly in entry_polys),
                    default=float("inf"),
                )
                d_inner_static = min(
                    (_sample_door_distance(sm, poly) for sm in static_samples for poly in inner_polys),
                    default=float("inf"),
                )
            # Universal doorway-cropped exit: top of body sits in upper 36% of door frame AND feet stay
            # strictly above the door bottom edge (never fires for someone seated stationary at the door base!)
            # OR top edge cropped near frame top inside door polygon.
            last_top_y = (
                float(tail[-1][4][1])
                if (len(tail[-1]) >= 5 and tail[-1][4] is not None)
                else float(tail[-1][1])
            )
            last_foot_y = float(tail[-1][1])
            in_upper_door_frame = False
            if d_entry_static == 0.0:
                for poly in entry_polys:
                    py_min = min(float(pt[1]) for pt in poly)
                    py_max = max(float(pt[1]) for pt in poly)
                    door_h_p = max(0.05, py_max - py_min)
                    if last_top_y <= (py_min + 0.36 * door_h_p) and last_foot_y <= (py_max - 0.015):
                        in_upper_door_frame = True
                        break
            door_cropped_exit = bool(in_upper_door_frame or (d_entry_static == 0.0 and last_top_y <= 0.12))
            moved_into_entry = (disp >= 0.04) or (early_entry_d > margin and d_entry_static <= margin) or door_cropped_exit
            # Non-tautological INNER_DOOR capture: requires actual movement toward/into INNER_DOOR (or crossing from outside)
            # AND respects chair_still_occupied so a stationary seated worker blinking beside INNER_DOOR is NEVER retired!
            inner_margin = margin + 0.04
            moved_into_inner = (
                (disp >= 0.03 and d_inner_last <= inner_margin)
                or (early_inner_d > margin and d_inner_last <= inner_margin)
                or (d_inner_last == 0.0 and disp >= 0.01)
            )

            d_entry_ray = (
                0.0
                if any(_segment_intersects_polygon(a, b, poly) for a, b in ray_segments for poly in entry_polys)
                else min(
                    (_polygon_edge_distance(pt, poly) for pt in ray_pts for poly in entry_polys),
                    default=float("inf"),
                )
            )
            d_inner_ray = (
                0.0
                if any(_segment_intersects_polygon(a, b, poly) for a, b in ray_segments for poly in inner_polys)
                else min(
                    (_polygon_edge_distance(pt, poly) for pt in ray_pts for poly in inner_polys),
                    default=float("inf"),
                )
            )
            # Universal 2D Directional Heading-Toward-Inner-Door Guard (works for horizontal OR vertical door layouts!)
            heading_toward_inner = False
            lateral_walk_away_from_entry = False
            if len(tail) >= 2:
                fx_h, fy_h = float(tail[0][0]), float(tail[0][1])
                lx_h, ly_h = float(tail[-1][0]), float(tail[-1][1])
                if inner_polys and disp >= 0.04:
                    d_inner_closer = (early_inner_d - d_inner_last) >= 0.02
                    moved_to_inner_2d = any(
                        math.hypot(lx_h - icx, ly_h - icy) < math.hypot(fx_h - icx, fy_h - icy) - 0.03
                        for icx, icy in inner_centers
                    )
                    moved_away_from_entry_2d = any(
                        math.hypot(lx_h - ecx, ly_h - ecy) > math.hypot(fx_h - ecx, fy_h - ecy) + 0.02
                        for ecx, ecy in entry_centers
                    )
                    if d_inner_closer and (
                        d_inner_ray <= ray_margin or (moved_to_inner_2d and moved_away_from_entry_2d)
                    ):
                        heading_toward_inner = True
                if early_entry_d <= margin and math.hypot(lx_h - fx_h, ly_h - fy_h) >= 0.04 and d_entry_last > early_entry_d + 0.015:
                    lateral_walk_away_from_entry = True

            # Same-Seat Occupancy Guard (applies to BOTH MAIN_DOOR and INNER_DOOR adjacent chairs!):
            # if employee started seated overlapping a door and an unlocked active track is STILL in their chair,
            # NEVER stamp a departure or purge their track/stitch memory!
            chair_still_occupied = False
            if (
                (early_entry_d <= margin or early_inner_d <= inner_margin)
                and active_unlocked_boxes
                and len(tail[-1]) >= 5
                and tail[-1][4] is not None
            ):
                last_eb = tail[-1][4]
                last_ecx = 0.5 * (last_eb[0] + last_eb[2])
                last_ecy = 0.5 * (last_eb[1] + last_eb[3])
                for ub in active_unlocked_boxes:
                    ucx = 0.5 * (ub[0] + ub[2])
                    ucy = 0.5 * (ub[1] + ub[3])
                    if _bbox_norm_iou(last_eb, ub) >= 0.35 or math.hypot(ucx - last_ecx, ucy - last_ecy) <= 0.08:
                        chair_still_occupied = True
                        break

            # Prefer INNER_DOOR on explicit ties, heading toward inner door, or moving directly into inner door.
            # Pop consumed trajectory on confirmed departure so late time decay or a later Visitor sitting in the chair
            # can NEVER retroactively erase a confirmed MAIN_EXIT or INNER_DOOR transition!
            if (
                moved_into_inner
                and d_inner_static <= inner_margin
                and d_inner_static <= d_entry_static + 0.02
                and (not chair_still_occupied)
            ):
                self._inner_room_emps.add(eid)
                self._departed_main_door_emps.discard(eid)
                self._recent_main_exit_ts.pop(eid, None)
                self._emp_trajectories.pop(eid, None)
                _retire_departed_emp_tracks(eid)
            elif heading_toward_inner:
                self._inner_room_emps.add(eid)
                self._departed_main_door_emps.discard(eid)
                self._recent_main_exit_ts.pop(eid, None)
                self._emp_trajectories.pop(eid, None)
                _retire_departed_emp_tracks(eid)
            elif (
                moved_into_entry
                and d_entry_static <= margin
                and (not chair_still_occupied)
                and (not lateral_walk_away_from_entry)
            ):
                self._departed_main_door_emps.add(eid)
                self._recent_main_exit_ts[eid] = float(tail[-1][2])
                self._inner_room_emps.discard(eid)
                self._emp_trajectories.pop(eid, None)
                _retire_departed_emp_tracks(eid)
            elif disp >= 0.05 and d_inner_ray <= ray_margin and d_inner_ray <= d_entry_ray:
                self._inner_room_emps.add(eid)
                self._departed_main_door_emps.discard(eid)
                self._recent_main_exit_ts.pop(eid, None)
                self._emp_trajectories.pop(eid, None)
                _retire_departed_emp_tracks(eid)
            elif (
                disp >= 0.05
                and d_entry_ray <= ray_margin
                and (d_entry_ray < early_entry_d - 0.03)
                and (not chair_still_occupied)
            ):
                self._departed_main_door_emps.add(eid)
                self._recent_main_exit_ts[eid] = float(tail[-1][2])
                self._inner_room_emps.discard(eid)
                self._emp_trajectories.pop(eid, None)
                _retire_departed_emp_tracks(eid)
            else:
                # Never fabricate an exit when employee disappeared stationary in front of door or mid-room!
                self._inner_room_emps.discard(eid)
                self._departed_main_door_emps.discard(eid)

        # Physical Main-Door Crossing Correlator for Unlocked / Fast Back-Turned Tracks:
        # If an UNLOCKED track physically walked into M·MAIN DOOR and exited the frame, correlate that real
        # physical door crossing with a known employee who vanished from the room <=25s ago (NOT in INNER_DOOR!).
        # Zero false exits when seated at desk because NO physical track crossed M·MAIN DOOR!
        cur_active = active_tids if active_tids is not None else set()
        for utid, ust in list(self._track_states.items()):
            if (
                utid in cur_active
                or utid in self._processed_unlocked_exit_tids
                or ust.locked_emp_id is not None
                or not ust.foot_history
            ):
                continue
            if (now - ust.last_seen_at) > 8.0:
                continue
            utail = [p for p in ust.foot_history if float(p[2]) >= ust.last_seen_at - 8.0][-8:] or ust.foot_history[-2:]
            if len(utail) < 2:
                continue
            udt = float(utail[-1][2]) - float(utail[0][2])
            if udt < 0.10:
                continue
            uf_disp = math.hypot(float(utail[-1][0]) - float(utail[0][0]), float(utail[-1][1]) - float(utail[0][1]))
            utop_delta = (
                abs(float(utail[-1][4][1]) - float(utail[0][4][1]))
                if (len(utail[0]) >= 5 and len(utail[-1]) >= 5 and utail[0][4] is not None and utail[-1][4] is not None)
                else 0.0
            )
            udisp = max(uf_disp, utop_delta)
            if udisp < 0.04:
                continue
            ud_entry = min((_sample_door_distance(utail[-1], p) for p in entry_polys), default=float("inf"))
            ud_inner = min((_sample_door_distance(utail[-1], p) for p in inner_polys), default=float("inf"))

            # Physical INNER_DOOR Crossing Correlator for Unlocked Tracks:
            # If an unlocked fragment (e.g. Parul after mid-walk occlusion behind Sunil) physically enters
            # pink INNER_DOOR and vanishes, attribute to recently vanished employee (<=25s) AND clear any stale MAIN_EXIT!
            if inner_polys and ud_inner <= (margin + 0.04) and ud_inner < ud_entry:
                self._processed_unlocked_exit_tids.add(utid)
                inner_vanished_cands: list[tuple[Optional[float], int]] = []
                cand_vanish_ts: dict[int, float] = {
                    int(ceid): float(ctraj[-1][2])
                    for ceid, ctraj in self._emp_trajectories.items()
                    if ctraj
                }
                for ceid_m, ts_m in list(self._recent_main_exit_ts.items()):
                    if ceid_m not in cand_vanish_ts:
                        cand_vanish_ts[int(ceid_m)] = float(ts_m)
                for cand_eid, last_vanish_ts in cand_vanish_ts.items():
                    if (
                        cand_eid in present_emp_ids
                        or cand_eid in self._inner_room_emps
                    ):
                        continue
                    if ust.face_vetoed_emps.get(cand_eid, 0) >= 2:
                        continue
                    vanish_age = now - last_vanish_ts
                    if 0.0 <= vanish_age <= 25.0:
                        prof_c = self._profiles.get(cand_eid)
                        sim_c: Optional[float] = None
                        if prof_c is not None and prof_c.body_embeddings and ust.last_body_vecs:
                            sim_c = self._score_body_gallery_multi(ust.last_body_vecs, prof_c.body_embeddings)
                        inner_vanished_cands.append((sim_c, cand_eid))
                if len(inner_vanished_cands) == 1:
                    sim_only, eid_only = inner_vanished_cands[0]
                    if sim_only is None or sim_only >= 0.40:
                        self._inner_room_emps.add(eid_only)
                        self._departed_main_door_emps.discard(eid_only)
                        self._recent_main_exit_ts.pop(eid_only, None)
                        self._emp_trajectories.pop(eid_only, None)
                        _retire_departed_emp_tracks(eid_only)
                        logger.info(
                            "Physical Inner-Door Crossing Correlator: attributed unlocked entry #%d -> employee_id=%d (osnet=%s)",
                            utid,
                            eid_only,
                            f"{sim_only:.3f}" if sim_only is not None else "n/a",
                        )
                elif len(inner_vanished_cands) >= 2:
                    scored_ic = [(s, eid_i) for s, eid_i in inner_vanished_cands if s is not None]
                    scored_ic.sort(key=lambda x: x[0], reverse=True)
                    if len(scored_ic) >= 2 and scored_ic[0][0] >= 0.50 and (scored_ic[0][0] - scored_ic[1][0]) >= 0.05:
                        best_eid = scored_ic[0][1]
                        self._inner_room_emps.add(best_eid)
                        self._departed_main_door_emps.discard(best_eid)
                        self._recent_main_exit_ts.pop(best_eid, None)
                        self._emp_trajectories.pop(best_eid, None)
                        _retire_departed_emp_tracks(best_eid)
                        logger.info(
                            "Physical Inner-Door Crossing Correlator (multi): attributed unlocked entry #%d -> employee_id=%d (osnet=%.3f vs %.3f)",
                            utid,
                            best_eid,
                            scored_ic[0][0],
                            scored_ic[1][0],
                        )
                continue

            if ud_entry > margin or ud_inner <= ud_entry + 0.02:
                continue

            # A real physical human track crossed M·MAIN DOOR and left the camera frame!
            self._processed_unlocked_exit_tids.add(utid)

            # Path A: Dedicated Inner-Room -> Main-Door Fast Corridor Correlator!
            # Works even if the employee worked inside the Inner Room for 2+ hours (NO 25s vanish_age cap!)
            # and sprinted straight out Main Door back-turned without stopping in front of the CCTV!
            originated_from_inner = bool(
                ust.emerged_from_inner_door
                or (
                    inner_polys
                    and min((_sample_door_distance(utail[0], p) for p in inner_polys), default=float("inf")) <= (margin + 0.02)
                )
            )
            if originated_from_inner and self._inner_room_emps:
                inner_exit_cands: list[tuple[float, Optional[float], Optional[float], int]] = []
                for cand_eid in sorted(self._inner_room_emps):
                    if cand_eid in present_emp_ids or cand_eid in self._departed_main_door_emps:
                        continue
                    if ust.face_vetoed_emps.get(cand_eid, 0) >= 2:
                        continue
                    prof_c = self._profiles.get(cand_eid)
                    osnet_c: Optional[float] = None
                    hsv_c: Optional[float] = None
                    if prof_c is not None and prof_c.body_embeddings and ust.last_body_vecs:
                        osnet_c = self._score_body_gallery_multi(ust.last_body_vecs, prof_c.body_embeddings)
                    if prof_c is not None and prof_c.torso_signatures and ust.last_torso_sig is not None:
                        hsv_c = float(np.max(np.stack(prof_c.torso_signatures, axis=0) @ ust.last_torso_sig))
                    if osnet_c is not None and hsv_c is not None:
                        fused_c = 0.75 * osnet_c + 0.25 * hsv_c
                    elif osnet_c is not None:
                        fused_c = osnet_c
                    elif hsv_c is not None:
                        fused_c = hsv_c
                    else:
                        fused_c = -1.0
                    inner_exit_cands.append((fused_c, osnet_c, hsv_c, cand_eid))

                if len(inner_exit_cands) == 1:
                    fused_only, osnet_only, hsv_only, eid_only = inner_exit_cands[0]
                    # Reject random dark-clothes coworker exits (<0.46 OSNet even if both wear black/dark jackets!):
                    # stops a different coworker walking near left desk out Main Door from falsely marking
                    # an Inner-Room employee (e.g. Meethanshu) as 'has left via Main Door'!
                    strong_contradiction = (
                        (osnet_only is not None and osnet_only < 0.46)
                        or (osnet_only is None and hsv_only is not None and hsv_only < 0.45)
                    )
                    if not strong_contradiction:
                        self._departed_main_door_emps.add(eid_only)
                        self._inner_room_emps.discard(eid_only)
                        self._emp_trajectories.pop(eid_only, None)
                        _retire_departed_emp_tracks(eid_only)
                        logger.info(
                            "Inner-Room->Main-Door Correlator (solo): attributed fast exit #%d -> employee_id=%d (osnet=%s, hsv=%s)",
                            utid,
                            eid_only,
                            f"{osnet_only:.3f}" if osnet_only is not None else "n/a",
                            f"{hsv_only:.3f}" if hsv_only is not None else "n/a",
                        )
                        continue
                elif len(inner_exit_cands) >= 2:
                    inner_exit_cands.sort(key=lambda x: x[0], reverse=True)
                    best_f, best_os, best_hs, best_eid = inner_exit_cands[0]
                    sec_f = inner_exit_cands[1][0]
                    if best_f >= 0.48 and (best_f - sec_f) >= 0.05:
                        self._departed_main_door_emps.add(best_eid)
                        self._inner_room_emps.discard(best_eid)
                        self._emp_trajectories.pop(best_eid, None)
                        _retire_departed_emp_tracks(best_eid)
                        logger.info(
                            "Inner-Room->Main-Door Correlator (multi): attributed fast exit #%d -> employee_id=%d (fused=%.3f vs %.3f)",
                            utid,
                            best_eid,
                            best_f,
                            sec_f,
                        )
                        continue

            # Path B: Main-Room Vanished Employee Correlator (<=25s)
            vanished_cands: list[tuple[float, int]] = []
            for cand_eid, ctraj in self._emp_trajectories.items():
                if (
                    cand_eid in present_emp_ids
                    or cand_eid in self._inner_room_emps
                    or cand_eid in self._departed_main_door_emps
                    or not ctraj
                ):
                    continue
                if ust.face_vetoed_emps.get(cand_eid, 0) >= 2:
                    continue
                vanish_age = now - float(ctraj[-1][2])
                if 0.0 <= vanish_age <= 25.0:
                    prof_c = self._profiles.get(cand_eid)
                    sim_c = -1.0
                    if prof_c is not None and prof_c.body_embeddings and ust.last_body_vecs:
                        sim_c = self._score_body_gallery_multi(ust.last_body_vecs, prof_c.body_embeddings)
                    vanished_cands.append((sim_c, cand_eid))

            if len(vanished_cands) == 1:
                sim_only, eid_only = vanished_cands[0]
                if sim_only < 0.0 or sim_only >= 0.45:
                    self._departed_main_door_emps.add(eid_only)
                    self._inner_room_emps.discard(eid_only)
                    self._emp_trajectories.pop(eid_only, None)
                    _retire_departed_emp_tracks(eid_only)
                    logger.info(
                        "Physical Main-Door Crossing Correlator: attributed unlocked exit #%d -> employee_id=%d (osnet=%.3f)",
                        utid,
                        eid_only,
                        sim_only,
                    )
            elif len(vanished_cands) >= 2:
                vanished_cands.sort(key=lambda x: x[0], reverse=True)
                best_s, best_eid = vanished_cands[0]
                sec_s = vanished_cands[1][0]
                if best_s >= 0.55 and (best_s - sec_s) >= 0.06:
                    self._departed_main_door_emps.add(best_eid)
                    self._inner_room_emps.discard(best_eid)
                    self._emp_trajectories.pop(best_eid, None)
                    _retire_departed_emp_tracks(best_eid)
                    logger.info(
                        "Physical Main-Door Crossing Correlator (multi): attributed unlocked exit #%d -> employee_id=%d (osnet=%.3f vs %.3f)",
                        utid,
                        best_eid,
                        best_s,
                        sec_s,
                    )

    def update_departures_when_empty(
        self,
        now: float,
        door_zones: list[dict[str, Any]] | None,
        door_proximity_margin: float = 0.08,
    ) -> None:
        """Keep departure classification fresh even when 0 persons remain in the frame."""
        with self._lock:
            self._classify_departures(
                now=now,
                door_zones=door_zones,
                door_proximity_margin=door_proximity_margin,
                present_emp_ids=set(),
                active_tids=set(),
            )

    def get_departure_summary(self) -> tuple[bool, list[int], list[int]]:
        """Return (exit_gate_configured, departed_via_main_door_emp_ids, inner_room_emp_ids)."""
        with self._lock:
            return (
                bool(self._exit_gate_configured),
                sorted(self._departed_main_door_emps),
                sorted(self._inner_room_emps),
            )
