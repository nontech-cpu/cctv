"""Automatic Hardware Profiler & Adaptive AI Model Loader.

Profiles host compute (NVIDIA CUDA, Apple MPS, or Intel/AMD CPU via OpenVINO),
enforces CPU/OpenCV thread caps so POS/billing software stays responsive, and
caches OpenVINO IR exports automatically on first run.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import psutil

logger = logging.getLogger("vision.hardware")


@dataclass
class HardwareProfile:
    backend: str  # pytorch_cuda | pytorch_mps | openvino | pytorch_cpu
    device: str  # cuda:0 | mps | cpu
    device_label: str
    use_fp16: bool
    threads_capped_to: int


class AdaptiveModelManager:
    """Loads and manages yolo11n-pose + yolo11n models on the optimal compute backend."""

    def __init__(self, force_device: str = "auto", model_cache_dir: str = "./models") -> None:
        self.force_device = (force_device or "auto").strip().lower()
        self.model_cache_dir = Path(model_cache_dir).resolve()
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.profile = self._configure_and_profile_hardware()
        self.loaded_imgsz: Optional[int] = None
        self.loaded_pose_model_name: Optional[str] = None
        self.loaded_object_model_name: Optional[str] = None
        self.loaded_object_imgsz: Optional[int] = None
        self.pose_model: Any = None
        self.detect_model: Any = None
        self.hires_autodetect_model: Any = None
        self.hires_pose_model: Any = None
        self.yoloe_autodetect_model: Any = None
        self.clutter_yoloe_model: Any = None
        self.fastsam_model: Any = None
        self._crop_pose_models: dict[int, Any] = {}
        self._phone_roi_models: dict[tuple[str, int], Any] = {}

    def _configure_and_profile_hardware(self) -> HardwareProfile:
        """Apply safe resource throttling and detect optimal compute hardware."""
        logical_cores = os.cpu_count() or 2
        # Keep inference <= 4 threads so RTSP decoding, live MJPEG, and UI remain responsive
        max_threads = max(2, min(4, logical_cores // 3))

        # Prevent OpenCV / PyTorch / OpenMP from saturating billing PC / laptop UI
        cv2.setNumThreads(2)
        os.environ["OMP_NUM_THREADS"] = str(max_threads)
        os.environ["MKL_NUM_THREADS"] = str(max_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(max_threads)

        import torch

        torch.set_num_threads(max_threads)
        try:
            torch.set_num_interop_threads(max(1, min(2, max_threads)))
        except RuntimeError:
            pass

        forced = self.force_device

        # 1. NVIDIA GPU
        if forced in {"auto", "cuda"} and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            label = f"CUDA: {gpu_name}"
            logger.info("Hardware Profiler selected %s (FP16 enabled)", label)
            return HardwareProfile(
                backend="pytorch_cuda",
                device="cuda:0",
                device_label=label,
                use_fp16=True,
                threads_capped_to=max_threads,
            )

        # 2. Apple Silicon MPS
        mps_available = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        if forced in {"auto", "mps"} and mps_available:
            label = "Apple MPS (Metal)"
            logger.info("Hardware Profiler selected %s", label)
            return HardwareProfile(
                backend="pytorch_mps",
                device="mps",
                device_label=label,
                use_fp16=False,
                threads_capped_to=max_threads,
            )

        # 3. Intel / AMD CPU via OpenVINO IR
        cpu_name = platform.processor() or platform.machine() or "x86_64"
        if forced in {"auto", "openvino"}:
            try:
                import openvino as ov

                core = ov.Core()
                try:
                    core.set_property(
                        "CPU",
                        {
                            "INFERENCE_NUM_THREADS": max_threads,
                            "PERFORMANCE_HINT": "LATENCY",
                            "NUM_STREAMS": "1",
                        },
                    )
                except Exception:
                    core.set_property("CPU", {"INFERENCE_NUM_THREADS": max_threads})
                label = f"CPU: OpenVINO ({cpu_name[:32]})"
                logger.info(
                    "Hardware Profiler selected %s (threads capped to %d/%d)",
                    label,
                    max_threads,
                    logical_cores,
                )
                return HardwareProfile(
                    backend="openvino",
                    device="cpu",
                    device_label=label,
                    use_fp16=False,
                    threads_capped_to=max_threads,
                )
            except Exception as exc:
                logger.warning(
                    "OpenVINO initialization failed (%s); falling back to PyTorch CPU",
                    exc,
                )

        # 4. Fallback plain PyTorch CPU
        label = f"CPU: PyTorch ({cpu_name[:32]})"
        logger.info("Hardware Profiler selected %s (threads capped to %d)", label, max_threads)
        return HardwareProfile(
            backend="pytorch_cpu",
            device="cpu",
            device_label=label,
            use_fp16=False,
            threads_capped_to=max_threads,
        )

    def _ensure_pt_model(self, filename: str) -> Path:
        """Ensure base .pt weights live inside model_cache_dir."""
        from ultralytics import YOLO

        target = self.model_cache_dir / filename
        if target.exists():
            return target

        # Let Ultralytics download to cache/cwd, then store under model_cache_dir
        cwd_file = Path(filename)
        model = YOLO(filename)
        ckpt_path = Path(getattr(model, "ckpt_path", filename))
        if ckpt_path.exists():
            shutil.copy2(ckpt_path, target)
            if cwd_file.exists() and cwd_file.resolve() != target.resolve():
                try:
                    cwd_file.unlink()
                except OSError:
                    pass
            return target
        return Path(filename)

    def _ensure_openvino_export(self, pt_filename: str, task: str, imgsz: int) -> Path:
        """Export and cache a YOLO model into Intel OpenVINO IR format for the requested imgsz."""
        from ultralytics import YOLO

        stem = Path(pt_filename).stem
        ov_bucket = self.model_cache_dir / f"ov_{imgsz}"
        ov_bucket.mkdir(parents=True, exist_ok=True)
        cached_ov_dir = ov_bucket / f"{stem}_openvino_model"

        if cached_ov_dir.exists() and any(cached_ov_dir.glob("*.xml")):
            return cached_ov_dir

        pt_path = self._ensure_pt_model(pt_filename)
        logger.info(
            "First-run OpenVINO export for %s (imgsz=%d) -> %s",
            pt_filename,
            imgsz,
            cached_ov_dir,
        )
        base_model = YOLO(str(pt_path), task=task)
        exported_path = Path(
            base_model.export(format="openvino", imgsz=imgsz, half=False)
        )
        if exported_path.resolve() != cached_ov_dir.resolve():
            if cached_ov_dir.exists():
                shutil.rmtree(cached_ov_dir)
            shutil.move(str(exported_path), str(cached_ov_dir))

        return cached_ov_dir

    @staticmethod
    def _normalize_object_model_name(name: str) -> str:
        val = str(name or "").strip().lower()
        if val in {"rfdetr-small", "rfdetr-nano", "rfdetr-medium", "yolo11m", "yolo11s", "yolo11n"}:
            return val
        return "rfdetr-small"

    def _build_object_detector(self, obj_name: str, obj_sz: int) -> Any:
        """Build either an RF-DETR OpenVINO/PyTorch adapter or a YOLO11 OpenVINO/PyTorch model."""
        from app.rfdetr_adapter import RFDETRDetector, is_rfdetr_model_name

        if is_rfdetr_model_name(obj_name):
            try:
                return RFDETRDetector(
                    variant=obj_name,
                    model_cache_dir=self.model_cache_dir,
                    backend=self.profile.backend,
                    device=self.profile.device,
                    threads=self.profile.threads_capped_to,
                )
            except Exception as exc:
                logger.warning(
                    "RF-DETR '%s' failed to initialize (%s); safely falling back to yolo11m",
                    obj_name,
                    exc,
                )
                obj_name = "yolo11m"

        from ultralytics import YOLO

        det_pt_name = f"{obj_name}.pt"
        if self.profile.backend == "openvino":
            det_ov_dir = self._ensure_openvino_export(det_pt_name, task="detect", imgsz=obj_sz)
            return YOLO(str(det_ov_dir), task="detect")
        det_pt = self._ensure_pt_model(det_pt_name)
        return YOLO(str(det_pt), task="detect")

    def load_models(
        self,
        imgsz: int = 640,
        object_model_name: str = "rfdetr-small",
        object_imgsz: Optional[int] = None,
        pose_model_name: str = "yolo11n-pose",
    ) -> None:
        """Load pose and object detection models for the target inference resolutions."""
        p_name = str(pose_model_name or "yolo11n-pose").strip().lower()
        if p_name not in {"yolo11n-pose", "yolo11s-pose"}:
            p_name = "yolo11n-pose"
        obj_name = self._normalize_object_model_name(object_model_name)
        obj_sz = int(object_imgsz) if object_imgsz is not None else max(640, int(imgsz))
        if (
            self.pose_model is not None
            and self.detect_model is not None
            and self.loaded_imgsz == imgsz
            and self.loaded_pose_model_name == p_name
            and self.loaded_object_model_name == obj_name
            and self.loaded_object_imgsz == obj_sz
        ):
            return

        from ultralytics import YOLO

        if self.pose_model is None or self.loaded_imgsz != imgsz or self.loaded_pose_model_name != p_name:
            pose_pt_name = f"{p_name}.pt"
            if self.profile.backend == "openvino":
                pose_ov_dir = self._ensure_openvino_export(pose_pt_name, task="pose", imgsz=imgsz)
                self.pose_model = YOLO(str(pose_ov_dir), task="pose")
            else:
                pose_pt = self._ensure_pt_model(pose_pt_name)
                self.pose_model = YOLO(str(pose_pt), task="pose")

        if (
            self.detect_model is None
            or self.loaded_object_model_name != obj_name
            or self.loaded_object_imgsz != obj_sz
        ):
            self.detect_model = self._build_object_detector(obj_name, obj_sz)

        self.loaded_imgsz = imgsz
        self.loaded_pose_model_name = p_name
        self.loaded_object_model_name = obj_name
        self.loaded_object_imgsz = obj_sz
        logger.info(
            "Models ready on %s (pose=%s@%d, detect=%s@%d, fp16=%s)",
            self.profile.device_label,
            p_name,
            imgsz,
            obj_name,
            obj_sz,
            self.profile.use_fp16,
        )

    def get_phone_roi_model(self, model_name: str = "rfdetr-small", imgsz: int = 320) -> Any:
        """Lazy-load cached small-crop object detector for optional hand/lap phone verification.

        When full-frame object detection uses RF-DETR (512x512 ViT ~650ms on CPU),
        small hand/wrist ROI crops use fast OpenVINO yolo11s @ 320 (~15ms/crop) so
        per-person wrist crops never stall CPU inference or lock real-time tracking.
        """
        obj_name = self._normalize_object_model_name(model_name)
        roi_name = "yolo11s" if obj_name.startswith("rfdetr-") else obj_name
        key = (roi_name, int(imgsz))
        cached = self._phone_roi_models.get(key)
        if cached is not None:
            return cached

        model = self._build_object_detector(roi_name, int(imgsz))
        self._phone_roi_models[key] = model
        logger.info("Hand/Lap phone ROI model (%s @ %d) ready on %s", roi_name, imgsz, self.profile.device_label)
        return model

    def get_hires_autodetect_model(self, imgsz: int = 1280) -> Any:
        """Lazy-load PyTorch yolo11s.pt (supports rect=True without OpenVINO square letterbox drop)."""
        if self.hires_autodetect_model is not None:
            return self.hires_autodetect_model

        from ultralytics import YOLO

        pt_path = self._ensure_pt_model("yolo11s.pt")
        self.hires_autodetect_model = YOLO(str(pt_path), task="detect")
        logger.info(
            "High-resolution auto-detect model (PyTorch yolo11s @ %d, rect=True) ready on %s",
            imgsz,
            self.profile.device,
        )
        return self.hires_autodetect_model

    def get_hires_pose_model(self, imgsz: int = 1280) -> Any:
        """Lazy-load PyTorch yolo11s-pose.pt (rect=True) for seated pose seat inference."""
        if self.hires_pose_model is not None:
            return self.hires_pose_model

        from ultralytics import YOLO

        pt_path = self._ensure_pt_model("yolo11s-pose.pt")
        self.hires_pose_model = YOLO(str(pt_path), task="pose")
        logger.info(
            "High-resolution pose model (PyTorch yolo11s-pose @ %d, rect=True) ready on %s",
            imgsz,
            self.profile.device,
        )
        return self.hires_pose_model

    def get_yoloe_autodetect_model(self) -> Any:
        """Lazy-load YOLOE-11s-seg with cached text embeddings for overhead tables/chairs."""
        if self.yoloe_autodetect_model is not None:
            return self.yoloe_autodetect_model

        from app.furniture_vision import load_cached_yoloe_model

        self.yoloe_autodetect_model = load_cached_yoloe_model(self.model_cache_dir)
        logger.info("YOLOE open-vocabulary furniture model ready (%s)", self.model_cache_dir)
        return self.yoloe_autodetect_model

    def get_clutter_yoloe_model(self) -> Any:
        """Lazy-load YOLOE-11s-seg with cached text embeddings for unworn clothes/clutter alerts."""
        if self.clutter_yoloe_model is not None:
            return self.clutter_yoloe_model

        from app.furniture_vision import load_cached_clutter_yoloe_model

        self.clutter_yoloe_model = load_cached_clutter_yoloe_model(self.model_cache_dir)
        logger.info("YOLOE open-vocabulary clothes/clutter model ready (%s)", self.model_cache_dir)
        return self.clutter_yoloe_model

    def get_fastsam_model(self) -> Any:
        """Lazy-load FastSAM-s.pt for 1-click Magic Snap segmentation in /calibrate."""
        if self.fastsam_model is not None:
            return self.fastsam_model

        from ultralytics import FastSAM
        from app.furniture_vision import FASTSAM_MODEL_NAME

        fs_path = self.model_cache_dir / FASTSAM_MODEL_NAME
        self.fastsam_model = FastSAM(str(fs_path) if fs_path.exists() else FASTSAM_MODEL_NAME)
        logger.info("FastSAM Magic Snap model ready")
        return self.fastsam_model

    def get_crop_pose_model(self, imgsz: int = 480) -> Any:
        """Lazy-load cached crop pose model (yolo11s-pose) for occupied-seat call verification."""
        cached = self._crop_pose_models.get(imgsz)
        if cached is not None:
            return cached

        from ultralytics import YOLO

        if self.profile.backend == "openvino":
            ov_dir = self._ensure_openvino_export("yolo11s-pose.pt", task="pose", imgsz=imgsz)
            model = YOLO(str(ov_dir), task="pose")
        else:
            pt_path = self._ensure_pt_model("yolo11s-pose.pt")
            model = YOLO(str(pt_path), task="pose")

        self._crop_pose_models[imgsz] = model
        logger.info(
            "Occupied-seat crop pose model (yolo11s-pose @ %d) ready on %s",
            imgsz,
            self.profile.device_label,
        )
        return model

    def collect_hardware_stats(
        self,
        fps: float,
        latency_ms: float,
        active_cameras: int,
        staff_tracks_active: int,
        imgsz: int,
    ) -> dict[str, Any]:
        """Collect real-time CPU, RAM, and optional GPU telemetry."""
        gpu_memory_mb: Optional[float] = None
        gpu_util: Optional[float] = None

        if self.profile.backend == "pytorch_cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    gpu_memory_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
                    if hasattr(torch.cuda, "utilization"):
                        gpu_util = float(torch.cuda.utilization(0))
            except Exception:
                pass

        return {
            "device_label": self.profile.device_label,
            "backend": self.profile.backend,
            "fps": round(fps, 2),
            "inference_latency_ms": round(latency_ms, 1),
            "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
            "memory_percent": round(psutil.virtual_memory().percent, 1),
            "gpu_memory_mb": gpu_memory_mb,
            "gpu_utilization_percent": gpu_util,
            "active_cameras": active_cameras,
            "staff_tracks_active": staff_tracks_active,
            "imgsz": imgsz,
            "threads_capped_to": self.profile.threads_capped_to,
        }
