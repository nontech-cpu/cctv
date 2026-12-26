"""One-time interactive helper to save GEMINI_API_KEY into the local gitignored .env file.

Usage:
    python vision-engine/scripts/configure_gemini_env.py --prompt-if-missing
    python vision-engine/scripts/configure_gemini_env.py --set-key <KEY>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT_DIR / ".env"
ENV_EXAMPLE_PATH = ROOT_DIR / ".env.example"


def read_env_key(env_path: Path, key_name: str = "GEMINI_API_KEY") -> str:
    if not env_path.is_file():
        return ""
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key_name:
            return v.strip().strip('"').strip("'")
    return ""


def write_env_key(env_path: Path, key_name: str, value: str) -> None:
    clean_val = value.strip().strip('"').strip("'")
    if not env_path.exists() and ENV_EXAMPLE_PATH.is_file():
        env_path.write_text(ENV_EXAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines() if env_path.exists() else []
    out: list[str] = []
    updated = False
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k, _ = stripped.split("=", 1)
            if k.strip() == key_name:
                out.append(f"{key_name}={clean_val}")
                updated = True
                continue
        out.append(line)
    if not updated:
        if out and out[-1].strip():
            out.append("")
        out.append(f"{key_name}={clean_val}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Configure local GEMINI_API_KEY in .env")
    parser.add_argument("--prompt-if-missing", action="store_true", help="Prompt once if GEMINI_API_KEY is not yet set")
    parser.add_argument("--set-key", type=str, default="", help="Directly set GEMINI_API_KEY in .env")
    parser.add_argument("--env-file", type=str, default=str(ENV_PATH), help="Path to .env file")
    args = parser.parse_args()

    env_path = Path(args.env_file)

    if args.set_key.strip():
        write_env_key(env_path, "GEMINI_API_KEY", args.set_key)
        print("[OK] Saved GEMINI_API_KEY to .env — Gemini 3.1 Flash Lite will auto-activate on startup.")
        return 0

    existing = read_env_key(env_path, "GEMINI_API_KEY")
    if existing:
        print("[OK] Gemini 3.1 Flash Lite API key already configured in .env.")
        return 0

    if args.prompt_if_missing:
        if not sys.stdin or not sys.stdin.isatty():
            return 0
        print("")
        print("------------------------------------------------------------")
        print("  Optional: Enable Gemini 3.1 Flash Lite Vision AI (0% CPU)")
        print("  Accurate hidden-phone behind laptop & live office actions.")
        print("------------------------------------------------------------")
        try:
            entered = input("Paste Gemini API Key (or press Enter to keep local CLIP): ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            return 0
        if entered:
            write_env_key(env_path, "GEMINI_API_KEY", entered)
            print("[OK] Saved GEMINI_API_KEY to .env — Gemini 3.1 Flash Lite will auto-activate now!")
        else:
            print("[Info] Skipped Gemini API Key (using fast local CLIP). You can add it anytime in Settings or .env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
