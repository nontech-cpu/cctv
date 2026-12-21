"""Unit tests for PC-spec hardware tiering, CameraStream 4K downscaling & phone occlusion hysteresis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.camera_stream import CameraStream  # noqa: E402
from app.config import DEFAULT_MODELS_DIR, VisionSettings  # noqa: E402
from app.hardware_detector import AdaptiveModelManager  # noqa: E402
from app.vlm_activity import VLMActivityEngine  # noqa: E402


def test_recommend_preset_for_pc_specs_and_camera_scaling():
    lite = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino",
        total_ram_gb=8.0,
        cpu_logical_cores=4,
        vram_gb=0.0,
        num_cameras=1,
    )
    assert lite.tier == "lite"
    assert lite.inference_imgsz == 480
    assert lite.object_detect_imgsz == 640
    assert lite.capture_width == 960
    assert lite.capture_height == 540
    assert lite.vlm_backend == "off"
    assert lite.enable_vlm_activity is False
    assert lite.stream_max_width == 768

    # Even on a 16 GB laptop, if Docker/Hyper-V/apps leave < 6.5 GB free RAM -> must force LITE!
    constrained_16g = AdaptiveModelManager.recommend_preset_for_specs(
        backend="pytorch_cuda",
        total_ram_gb=16.0,
        cpu_logical_cores=12,
        vram_gb=8.0,
        gpu_name="RTX 4060",
        num_cameras=1,
        available_ram_gb=5.4,
    )
    assert constrained_16g.tier == "lite"
    assert constrained_16g.vlm_backend == "off"
    assert constrained_16g.enable_vlm_activity is False
    assert constrained_16g.inference_imgsz == 480

    bal_1 = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino",
        total_ram_gb=16.0,
        cpu_logical_cores=8,
        vram_gb=0.0,
        num_cameras=1,
        available_ram_gb=10.5,
    )
    bal_4 = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino",
        total_ram_gb=16.0,
        cpu_logical_cores=8,
        vram_gb=0.0,
        num_cameras=4,
        available_ram_gb=10.5,
    )
    assert bal_1.tier == "balanced"
    assert bal_1.vlm_backend == "openvino_local"
    assert bal_1.enable_vlm_activity is True
    assert bal_4.target_fps < bal_1.target_fps
    assert bal_4.capture_width <= 960

    gpu = AdaptiveModelManager.recommend_preset_for_specs(
        backend="pytorch_cuda",
        total_ram_gb=32.0,
        cpu_logical_cores=16,
        vram_gb=12.0,
        gpu_name="RTX 4070",
        num_cameras=1,
        available_ram_gb=22.0,
    )
    assert gpu.tier == "high_gpu"
    assert gpu.target_fps == 12.0
    assert gpu.capture_fps == 15.0
    assert gpu.stream_max_width == 1024


def test_vlm_never_downloads_silently_at_runtime_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("VLM_ALLOW_RUNTIME_DOWNLOAD", raising=False)
    vlm = VLMActivityEngine(model_cache_dir=tmp_path)
    pipe = vlm._ensure_openvino_pipeline("llmware/Qwen2.5-VL-3B-Instruct-ov-int4")
    assert pipe is None


def test_camera_stream_downscales_oversized_4k_frames_and_reports_health():
    stream = CameraStream(
        camera_id=7,
        source="rtsp://127.0.0.1:554/stream1",
        name="Test 4K Cam",
        max_width=960,
        max_height=540,
        target_capture_fps=8.0,
    )
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    fitted = stream._fit_frame_budget(frame_4k)
    assert fitted.shape[1] == 960
    assert fitted.shape[0] == 540

    snap = stream.get_health_snapshot()
    assert snap["camera_id"] == 7
    assert snap["capture_res"] == "3840x2160"
    assert snap["connected"] is False


def test_vision_config_anchors_models_dir_independent_of_cwd():
    cfg = VisionSettings(model_cache_dir="./models")
    assert Path(cfg.resolved_model_cache_dir()) == Path(DEFAULT_MODELS_DIR)
