"""One-time downloader & OpenVINO CPU verifier for the free local VLM (Qwen2.5-VL-3B-Instruct-ov-int4).

Usage:
    .venv/Scripts/python.exe vision-engine/scripts/download_vlm_model.py
    .venv/Scripts/python.exe vision-engine/scripts/download_vlm_model.py --verify-only
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from app.vlm_activity import DEFAULT_LOCAL_VLM_MODEL  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify local OpenVINO VLM model.")
    parser.add_argument("--model", default=DEFAULT_LOCAL_VLM_MODEL, help="HuggingFace OpenVINO VLM repo id")
    parser.add_argument("--models-dir", default=str(VISION_DIR / "models"), help="Vision models cache directory")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for OpenVINO warmup check")
    parser.add_argument("--verify-only", action="store_true", help="Skip download and verify cached IR only")
    args = parser.parse_args()

    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model.strip())
    local_dir = Path(args.models_dir) / "vlm" / safe_slug
    local_dir.mkdir(parents=True, exist_ok=True)

    has_xml = any(local_dir.glob("*.xml")) or any(local_dir.glob("openvino_*.xml"))
    if not has_xml:
        if args.verify_only:
            print(f"[VLM] Model NOT cached at {local_dir}")
            return 1
        print(f"[VLM] Downloading {args.model} -> {local_dir} (one-time ~2.5 GB download)...")
        from huggingface_hub import snapshot_download

        t0 = time.perf_counter()
        snapshot_download(repo_id=args.model.strip(), local_dir=str(local_dir))
        print(f"[VLM] Download completed in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"[VLM] Cached OpenVINO files already exist at {local_dir}")

    print(f"[VLM] Verifying OpenVINO GenAI VLMPipeline load on CPU (threads={args.threads})...")
    import openvino_genai

    t1 = time.perf_counter()
    try:
        pipe = openvino_genai.VLMPipeline(
            str(local_dir),
            "CPU",
            INFERENCE_NUM_THREADS=max(1, args.threads),
            PERFORMANCE_HINT="LATENCY",
        )
    except TypeError:
        pipe = openvino_genai.VLMPipeline(str(local_dir), "CPU")
    del pipe
    print(f"[VLM] READY! Verified in {time.perf_counter() - t1:.1f}s -> {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
