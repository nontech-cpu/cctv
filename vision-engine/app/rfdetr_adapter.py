"""Drop-in RF-DETR (DINOv2 Vision Transformer, NMS-Free) OpenVINO / PyTorch Object Detector Adapter.

Provides an Ultralytics-compatible `.predict(img, imgsz=..., conf=..., classes=...)` interface so
`tracker_logic.py` and `main.py` seamlessly consume RF-DETR (`rfdetr-nano`, `rfdetr-small`,
`rfdetr-medium`) alongside legacy `yolo11*` detectors with zero duplicated parsing code.

Automatically translates RF-DETR's sparse COCO-91 class IDs (e.g., person=1, chair=62, tv=72,
laptop=73, mouse=74, keyboard=76, cell phone=77) into contiguous YOLO-80 class IDs (0..79).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("vision-engine.rfdetr")

# Exact sparse COCO-91 -> contiguous YOLO-80 class ID map (all 80 Microsoft COCO foreground categories)
COCO91_IDS_SORTED: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
COCO91_TO_YOLO80: dict[int, int] = {coco_id: idx for idx, coco_id in enumerate(COCO91_IDS_SORTED)}

RFDETR_VARIANTS = {"rfdetr-nano", "rfdetr-small", "rfdetr-medium"}


def map_coco91_to_yolo80(class_ids: np.ndarray) -> np.ndarray:
    """Translate RF-DETR sparse COCO-91 class IDs into contiguous 0..79 YOLO COCO IDs."""
    arr = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    return np.array([COCO91_TO_YOLO80.get(int(c), -1) for c in arr], dtype=np.int64)


class _CompatTensor:
    """Minimal tensor wrapper supporting `.cpu().numpy()` like PyTorch/Ultralytics Boxes fields."""

    def __init__(self, data: np.ndarray):
        self._arr = np.asarray(data)

    def cpu(self) -> "_CompatTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def __len__(self) -> int:
        return len(self._arr)


class _CompatBoxes:
    """Ultralytics-compatible Boxes container exposing xyxy, conf, cls and len()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = _CompatTensor(np.asarray(xyxy, dtype=np.float32).reshape(-1, 4))
        self.conf = _CompatTensor(np.asarray(conf, dtype=np.float32).reshape(-1))
        self.cls = _CompatTensor(np.asarray(cls, dtype=np.float32).reshape(-1))

    def __len__(self) -> int:
        return len(self.conf)


class _CompatResult:
    """Ultralytics-compatible single-frame Result wrapper with direct supervision conversion."""

    def __init__(self, boxes: _CompatBoxes):
        self.boxes = boxes

    def to_sv_detections(self) -> Any:
        import supervision as sv

        if len(self.boxes) == 0:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=self.boxes.xyxy.numpy().astype(np.float32),
            confidence=self.boxes.conf.numpy().astype(np.float32),
            class_id=self.boxes.cls.numpy().astype(int),
        )


def is_rfdetr_model_name(name: str) -> bool:
    return str(name or "").strip().lower() in RFDETR_VARIANTS


class RFDETRDetector:
    """Drop-in RF-DETR detector backed by Intel OpenVINO IR (CPU) or PyTorch (CUDA/CPU)."""

    def __init__(
        self,
        variant: str = "rfdetr-small",
        model_cache_dir: Path | str = "./models",
        backend: str = "openvino",
        device: str = "cpu",
        threads: int = 4,
    ):
        self.variant = str(variant or "rfdetr-small").strip().lower()
        if self.variant not in RFDETR_VARIANTS:
            self.variant = "rfdetr-small"
        self.model_cache_dir = Path(model_cache_dir)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.backend = str(backend or "openvino").strip().lower()
        self.device = str(device or "cpu")
        self.threads = max(1, int(threads))

        self._runner: Any = None
        self._is_inference_engine: bool = False
        self._load()

    def _build_pytorch_model(self) -> Any:
        import rfdetr

        cls_map = {
            "rfdetr-nano": rfdetr.RFDETRNano,
            "rfdetr-small": rfdetr.RFDETRSmall,
            "rfdetr-medium": rfdetr.RFDETRMedium,
        }
        cls = cls_map[self.variant]
        pt_device = "cuda" if ("cuda" in self.device and self.backend == "pytorch_cuda") else "cpu"
        return cls(device=pt_device)

    def _ensure_openvino_xml(self) -> Path:
        ov_dir = self.model_cache_dir / "ov_rfdetr" / self.variant
        ov_dir.mkdir(parents=True, exist_ok=True)
        existing_xmls = sorted(ov_dir.glob("*.xml"))
        if existing_xmls:
            return existing_xmls[0]

        logger.info("First-run OpenVINO IR export for %s -> %s ...", self.variant, ov_dir)
        pt_model = self._build_pytorch_model()
        exported = pt_model.export(
            format="openvino",
            openvino_precision="float32",
            output_dir=str(ov_dir),
            output_name=self.variant,
            verbose=False,
        )
        exp_path = Path(exported)
        if exp_path.suffix == ".xml" and exp_path.exists():
            return exp_path
        found = sorted(ov_dir.glob("*.xml"))
        if found:
            return found[0]
        raise FileNotFoundError(f"RF-DETR OpenVINO export did not produce an .xml file in {ov_dir}")

    def _load(self) -> None:
        if self.backend in {"openvino", "openvino_igpu"}:
            try:
                from rfdetr import RFDETRInference

                xml_path = self._ensure_openvino_xml()
                if self.backend == "openvino_igpu":
                    ov_cache = self.model_cache_dir / "ov_gpu_cache"
                    ov_cache.mkdir(parents=True, exist_ok=True)
                    try:
                        self._runner = RFDETRInference(
                            str(xml_path),
                            device="gpu",
                            runtime_options={
                                "config": {
                                    "PERFORMANCE_HINT": "LATENCY",
                                    "CACHE_DIR": str(ov_cache),
                                },
                            },
                        )
                        self._is_inference_engine = True
                        logger.info("RF-DETR OpenVINO IR loaded on Intel iGPU: %s (cache=%s)", xml_path.name, ov_cache)
                        return
                    except Exception as igpu_exc:
                        logger.warning(
                            "RF-DETR OpenVINO iGPU load failed for %s (%s); falling back to OpenVINO CPU",
                            self.variant,
                            igpu_exc,
                        )
                self._runner = RFDETRInference(
                    str(xml_path),
                    device="cpu",
                    runtime_options={
                        "num_threads": self.threads,
                        "config": {"PERFORMANCE_HINT": "LATENCY"},
                    },
                )
                self._is_inference_engine = True
                logger.info("RF-DETR OpenVINO IR loaded on CPU: %s (threads=%d)", xml_path.name, self.threads)
                return
            except Exception as exc:
                logger.warning(
                    "RF-DETR OpenVINO IR load failed for %s (%s); falling back to PyTorch RF-DETR",
                    self.variant,
                    exc,
                )

        pt_model = self._build_pytorch_model()
        try:
            pt_model.optimize_for_inference()
        except Exception:
            pass
        self._runner = pt_model
        self._is_inference_engine = False
        logger.info("RF-DETR PyTorch loaded: %s (device=%s)", self.variant, self.device)

    def predict(
        self,
        source: np.ndarray | Image.Image,
        imgsz: Optional[int] = None,
        conf: float = 0.25,
        classes: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> list[_CompatResult]:
        """Run RF-DETR inference on a BGR OpenCV frame or PIL Image, returning Ultralytics-compatible results."""
        del imgsz, device, half, verbose, kwargs
        if isinstance(source, np.ndarray):
            if source.ndim == 3 and source.shape[2] == 3:
                pil_img = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
            else:
                pil_img = Image.fromarray(source).convert("RGB")
        else:
            pil_img = source.convert("RGB")

        det = self._runner.predict(pil_img, threshold=float(conf))
        if isinstance(det, list):
            det = det[0] if det else None

        # Unwrap RFDETRInference PredictionResult (.detections) vs direct supervision.Detections
        sv_det = getattr(det, "detections", det)
        if sv_det is None or len(sv_det) == 0:
            return [_CompatResult(_CompatBoxes(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))))]

        xyxy = np.asarray(sv_det.xyxy, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(sv_det.confidence, dtype=np.float32).reshape(-1)
        raw_cls = np.asarray(sv_det.class_id, dtype=np.int64).reshape(-1)
        yolo_cls = map_coco91_to_yolo80(raw_cls)

        keep = yolo_cls >= 0
        if classes is not None:
            allowed = {int(c) for c in classes}
            keep &= np.array([int(c) in allowed for c in yolo_cls], dtype=bool)

        if not np.any(keep):
            return [_CompatResult(_CompatBoxes(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))))]

        return [
            _CompatResult(
                _CompatBoxes(
                    xyxy=xyxy[keep],
                    conf=scores[keep],
                    cls=yolo_cls[keep].astype(np.float32),
                )
            )
        ]
