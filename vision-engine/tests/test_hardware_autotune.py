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
from app.vlm_activity import CLIP_PROMPT_VERSION, VLMConfig, VLMActivityEngine  # noqa: E402


def test_recommend_preset_for_pc_specs_and_camera_scaling():
    lite = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino",
        total_ram_gb=8.0,
        cpu_logical_cores=4,
        vram_gb=0.0,
        num_cameras=1,
    )
    assert lite.tier == "lite"
    assert lite.inference_imgsz == 640
    assert lite.object_detect_imgsz == 512
    assert lite.capture_width == 1280
    assert lite.capture_height == 720
    assert lite.target_fps == 4.0
    assert lite.object_detect_model == "rfdetr-small"
    assert lite.pose_model_name == "yolo11n-pose"
    assert lite.vlm_backend == "clip_fast"
    assert lite.enable_vlm_activity is True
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
    assert constrained_16g.vlm_backend == "clip_fast"
    assert constrained_16g.enable_vlm_activity is True
    assert constrained_16g.inference_imgsz == 640
    assert constrained_16g.capture_width == 1280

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
    assert bal_1.object_detect_model == "rfdetr-small"
    assert bal_1.object_detect_imgsz == 512
    assert bal_1.pose_model_name == "yolo11n-pose"
    assert bal_1.vlm_backend == "clip_fast"
    assert bal_1.enable_vlm_activity is True
    assert bal_4.target_fps < bal_1.target_fps
    assert bal_4.object_detect_model == "yolo11n"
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
    assert gpu.object_detect_model == "rfdetr-small"
    assert gpu.pose_model_name == "yolo11s-pose"
    assert gpu.capture_fps == 15.0
    assert gpu.stream_max_width == 1024

    # Intel UHD Graphics 770 (32-EU iGPU) MUST get smooth lag-free 6 FPS / 480px / yolo11n-pose preset,
    # while high-EU Intel Iris Xe keeps 9 FPS / 640px / yolo11s-pose!
    uhd = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino_igpu",
        total_ram_gb=16.0,
        cpu_logical_cores=16,
        gpu_name="Intel(R) UHD Graphics 770 (iGPU)",
        num_cameras=1,
        available_ram_gb=6.0,
    )
    assert uhd.tier == "intel_igpu"
    assert uhd.target_fps == 6.0
    assert uhd.inference_imgsz == 480
    assert uhd.pose_model_name == "yolo11n-pose"
    assert uhd.stream_max_width == 960
    assert uhd.jpeg_quality == 78

    iris = AdaptiveModelManager.recommend_preset_for_specs(
        backend="openvino_igpu",
        total_ram_gb=16.0,
        cpu_logical_cores=12,
        gpu_name="Intel(R) Iris(R) Xe Graphics",
        num_cameras=1,
        available_ram_gb=9.0,
    )
    assert iris.target_fps == 9.0
    assert iris.inference_imgsz == 640
    assert iris.pose_model_name == "yolo11s-pose"


def test_vlm_never_downloads_silently_at_runtime_without_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("VLM_ALLOW_RUNTIME_DOWNLOAD", raising=False)
    vlm = VLMActivityEngine(model_cache_dir=tmp_path)
    pipe = vlm._ensure_openvino_pipeline("llmware/Qwen2.5-VL-3B-Instruct-ov-int4")
    assert pipe is None
    if not (Path.home() / ".cache" / "clip" / "ViT-B-32.pt").exists():
        assert vlm.prepare_clip_fast(allow_download=False) is False


def test_clip_fast_prompt_cache_and_inference(tmp_path, monkeypatch):
    import openvino as ov
    import torch

    monkeypatch.setenv("CLIP_PREFER_CUDA", "0")
    eng = VLMActivityEngine(model_cache_dir=tmp_path, threads=4)
    clip_dir = eng.clip_fast_dir()
    clip_dir.mkdir(parents=True, exist_ok=True)

    class _TinyVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.proj = torch.nn.Linear(3, 512, bias=False)
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.weight[0, 0] = 1.0  # red channel -> dim 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = self.pool(x).flatten(1)
            return self.proj(v)

    ov_mod = ov.convert_model(_TinyVisual().eval(), example_input=torch.zeros(1, 3, 224, 224))
    ov.save_model(ov_mod, str(eng.clip_fast_ir_path()))

    labels = ["Using Phone", "Eating / Drinking", "Working on Laptop"]
    feats = np.zeros((3, 512), dtype=np.float32)
    feats[0, 0] = 1.0
    feats[1, 1] = 1.0
    feats[2, 2] = 1.0
    np.savez(
        eng.clip_fast_pe_path(),
        version=np.array([CLIP_PROMPT_VERSION], dtype=np.int32),
        labels=np.array(labels),
        features=feats,
    )
    assert eng.is_clip_fast_cached() is True

    crop_rgb = np.full((120, 96, 3), 240, dtype=np.uint8)
    out = eng.classify_person_crop(crop_rgb, VLMConfig(enabled=True, backend="clip_fast"))
    assert out is not None
    assert out["activity"] == "Using Phone"
    assert out["using_phone"] is True
    assert out["confidence"] > 0.55
    st = eng.get_status(VLMConfig(enabled=True, backend="clip_fast"))
    assert st["state"] == "ready"
    assert "CLIP ViT-B/32 Active" in st["detail"]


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
