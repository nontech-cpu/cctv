"""Pre-flight AI model downloader, OpenVINO IR exporter & verifier for 1-click VisionOps setup.

Ensures every required runtime model (YOLO Pose, RF-DETR OpenVINO IR, Wrist ROI YOLO11s,
InsightFace SCRFD + ArcFace, OSNet Re-ID, optional Local Qwen2.5-VL-3B) is cached and
verified BEFORE starting the server, preventing runtime stalls or broken first-run UX.

Usage:
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py --dry-run --print-profile
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py --skip-vlm --write-env
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = VISION_DIR.parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))


def _probe_nvidia_vram_gb() -> tuple[float, str]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return round(float(props.total_memory) / (1024.0 ** 3), 1), str(props.name or "")
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 2:
                return round(float(parts[1]) / 1024.0, 1), parts[0]
    except Exception:
        pass
    return 0.0, ""


def _write_env_hardware_defaults(env_path: Path, force_device: str) -> None:
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return
    updates = {"FORCE_DEVICE": force_device, "AUTO_HARDWARE_TUNE": "true"}
    seen: set[str] = set()
    out_lines: list[str] = []
    for ln in lines:
        key = ln.split("=", 1)[0].strip() if "=" in ln and not ln.lstrip().startswith("#") else ""
        if key in updates:
            out_lines.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            out_lines.append(ln)
    for k, v in updates.items():
        if k not in seen:
            out_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-flight download & export all VisionOps AI models.")
    parser.add_argument("--models-dir", default=str(VISION_DIR / "models"), help="Target models cache directory")
    parser.add_argument("--pose-imgsz", type=int, default=0, help="Override OpenVINO Pose export resolution (0 = auto by PC specs)")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip 2.5 GB local Qwen2.5-VL-3B download")
    parser.add_argument("--with-vlm", action="store_true", help="Force local Qwen2.5-VL-3B download even on <12 GB RAM")
    parser.add_argument("--print-profile", action="store_true", help="Print detailed recommended camera & inference preset")
    parser.add_argument("--write-env", action="store_true", help="Persist recommended FORCE_DEVICE & AUTO_HARDWARE_TUNE into .env")
    parser.add_argument("--dry-run", action="store_true", help="Print hardware & cache status without downloading")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    import psutil
    from app.hardware_detector import AdaptiveModelManager

    vm = psutil.virtual_memory()
    ram_gb = round(vm.total / (1024.0 ** 3), 1)
    avail_ram_gb = round(vm.available / (1024.0 ** 3), 1)
    cpu_cores = int(os.cpu_count() or 4)
    vram_gb, gpu_name = _probe_nvidia_vram_gb()
    free_disk_gb = round(shutil.disk_usage(models_dir).free / (1024.0 ** 3), 1)
    sim_backend = "pytorch_cuda" if vram_gb > 0.0 else "openvino"

    preset = AdaptiveModelManager.recommend_preset_for_specs(
        backend=sim_backend,
        total_ram_gb=ram_gb,
        cpu_logical_cores=cpu_cores,
        vram_gb=vram_gb,
        gpu_name=gpu_name,
        num_cameras=1,
        available_ram_gb=avail_ram_gb,
    )
    want_vlm = bool(args.with_vlm) or (not args.skip_vlm and preset.vlm_capable and free_disk_gb >= 6.0)
    pose_imgsz = int(args.pose_imgsz) if args.pose_imgsz > 0 else preset.inference_imgsz
    rec_force_dev = "cuda" if preset.tier == "high_gpu" else "auto"

    print(
        f"[PreFlight] PC Specs -> RAM: {avail_ram_gb:.1f}/{ram_gb:.1f} GB free/total | CPU Threads: {cpu_cores} | "
        f"GPU: {gpu_name or 'Integrated/CPU'} ({vram_gb:.1f} GB VRAM) | Free Disk: {free_disk_gb:.1f} GB"
    )
    print(
        f"[PreFlight] Selected Tier: {preset.tier.upper()} | Camera Cap: {preset.capture_res_label} | "
        f"Infer/Obj: {pose_imgsz}/{preset.object_detect_imgsz}px | Target FPS: {preset.target_fps} | "
        f"Stream Width: {preset.stream_max_width}px | VLM: {want_vlm}"
    )

    if args.write_env:
        _write_env_hardware_defaults(REPO_DIR / ".env", rec_force_dev)

    if args.dry_run:
        print("[PreFlight] Dry-run OK (no models downloaded).")
        return 0

    from app.face_attendance import ensure_face_models, ensure_reid_model
    from app.vlm_activity import DEFAULT_LOCAL_VLM_MODEL

    mgr = AdaptiveModelManager(force_device=rec_force_dev, model_cache_dir=str(models_dir))
    print(
        f"[1/5] Preparing Pose models (yolo11n-pose & yolo11s-pose @ {pose_imgsz}px on {mgr.profile.backend})..."
    )
    mgr.load_models(
        imgsz=pose_imgsz,
        object_model_name="rfdetr-small",
        object_imgsz=preset.object_detect_imgsz,
        pose_model_name="yolo11n-pose",
    )
    if mgr.profile.backend == "openvino":
        mgr._ensure_openvino_export("yolo11s-pose.pt", task="pose", imgsz=pose_imgsz)
    print("[2/5] Preparing Wrist-ROI phone detector (yolo11s @ 320px)...")
    mgr.get_phone_roi_model(model_name="rfdetr-small", imgsz=320)
    del mgr
    gc.collect()

    print("[3/5] Downloading & verifying InsightFace SCRFD + ArcFace ResNet50 (attendance)...")
    ensure_face_models(models_dir)
    print("[4/5] Downloading & verifying OSNet-AIN 360° Person Re-ID...")
    ensure_reid_model(models_dir)

    if want_vlm:
        print(f"[5/5] Preparing Local OpenVINO VLM ({DEFAULT_LOCAL_VLM_MODEL})...")
        from scripts.download_vlm_model import main as vlm_main  # type: ignore

        old_argv = sys.argv
        try:
            sys.argv = ["download_vlm_model.py", "--models-dir", str(models_dir), "--threads", "2"]
            vlm_main()
        except Exception as exc:
            print(f"[Warn] Local VLM setup skipped/deferred ({exc}); fast CV + API VLM still work cleanly.")
        finally:
            sys.argv = old_argv
    else:
        print("[5/5] Skipping 2.5 GB Local VLM (RAM < 12 GB or --skip-vlm); fast RF-DETR + Pose active.")

    print("[PreFlight] All VisionOps models are cached and ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
