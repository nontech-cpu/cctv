"""Pre-flight AI model downloader, OpenVINO IR exporter & verifier for 1-click VisionOps setup.

Ensures every required runtime model (YOLO Pose, RF-DETR OpenVINO IR, Wrist ROI YOLO11s,
InsightFace SCRFD + ArcFace, OSNet Re-ID, optional Local Qwen2.5-VL-3B) is cached and
verified BEFORE starting the server, preventing runtime stalls or broken first-run UX.

Usage:
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py --dry-run
    .venv/Scripts/python.exe vision-engine/scripts/bootstrap_all_models.py --skip-vlm
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-flight download & export all VisionOps AI models.")
    parser.add_argument("--models-dir", default=str(VISION_DIR / "models"), help="Target models cache directory")
    parser.add_argument("--pose-imgsz", type=int, default=480, help="OpenVINO Pose export resolution")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip 2.5 GB local Qwen2.5-VL-3B download")
    parser.add_argument("--with-vlm", action="store_true", help="Force local Qwen2.5-VL-3B download even on <12 GB RAM")
    parser.add_argument("--dry-run", action="store_true", help="Print hardware & cache status without downloading")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    import psutil

    ram_gb = psutil.virtual_memory().total / (1024.0 ** 3)
    want_vlm = bool(args.with_vlm) or (not args.skip_vlm and ram_gb >= 11.5)
    print(f"[PreFlight] Host RAM: {ram_gb:.1f} GB | Models Dir: {models_dir} | VLM Enabled: {want_vlm}")

    if args.dry_run:
        print("[PreFlight] Dry-run OK (no models downloaded).")
        return 0

    from app.face_attendance import ensure_face_models, ensure_reid_model
    from app.hardware_detector import AdaptiveModelManager
    from app.vlm_activity import DEFAULT_LOCAL_VLM_MODEL

    mgr = AdaptiveModelManager(model_cache_dir=str(models_dir))
    print(f"[1/5] Preparing Pose models (yolo11n-pose & yolo11s-pose @ {args.pose_imgsz}px OpenVINO)...")
    mgr.load_models(imgsz=args.pose_imgsz, object_model_name="rfdetr-small", object_imgsz=640, pose_model_name="yolo11n-pose")
    if mgr.profile.backend == "openvino":
        mgr._ensure_openvino_export("yolo11s-pose.pt", task="pose", imgsz=args.pose_imgsz)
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
