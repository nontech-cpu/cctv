"""Async Semantic Activity & Desk Clutter Engine (Fast CLIP ViT-B/32 OpenVINO + Optional Qwen2.5-VL / OpenAI API).

Runs strictly on a background worker thread (0 FPS impact on real-time RF-DETR / YOLO11-Pose / MJPEG)
to classify each tracked person's true real-world activity without fragile hardcoded heuristics:
  - Distinguishes "Using Phone" even when an open laptop sits directly in front of the person.
  - Distinguishes "Talking" with a nearby coworker vs "Working on Laptop" vs "Reading / Writing"
    vs "Eating / Drinking" vs "Grooming" vs "Resting / Sleeping".
  - Detects unattended folded/scattered clothes on desks or floors (`desk_clutter_clothes` in LLM mode).

Backends (configured dynamically via SystemSettings UI / DB):
  - `clip_fast`: Contrastive CLIP ViT-B/32 OpenVINO / CUDA (~338 MB once, ~122 ms CPU / <10 ms GPU, default)
  - `openvino_local`: Optional Local OpenVINO GenAI VLMPipeline (`llmware/Qwen2.5-VL-3B-Instruct-ov-int4`)
  - `openai_compatible`: Any OpenAI-compatible Vision Chat endpoint (Ollama, LM Studio, vLLM, cloud)
  - `off`: Disabled
"""

from __future__ import annotations

import base64
import gc
import json
import logging
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger("vision-engine.vlm")

DEFAULT_CLIP_FAST_MODEL = "CLIP-ViT-B/32-OV"
DEFAULT_LOCAL_VLM_MODEL = "llmware/Qwen2.5-VL-3B-Instruct-ov-int4"
DEFAULT_GEMINI_VLM_MODEL = "gemini-3.1-flash-lite"
_DEPRECATED_GEMINI_MODELS = frozenset({"gemini-2.5-flash", "gemini-2.5-flash-lite"})
OPEN_VOCAB_VLM_BACKENDS: frozenset[str] = frozenset({"gemini_api", "openai_compatible", "openvino_local"})
CLIP_PROMPT_VERSION = 2
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

_CLIP_PROMPT_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Using Phone",
        [
            "a photo of a person holding and looking down at a mobile phone in their hands",
            "someone texting or scrolling on a smartphone in their lap or hands",
        ],
    ),
    (
        "On Phone Call",
        [
            "someone holding a smartphone up to their ear talking on a call",
        ],
    ),
    (
        "Working on Laptop",
        [
            "a photo of an office worker typing on an open laptop keyboard",
            "someone sitting at a desk looking at a computer monitor screen",
        ],
    ),
    (
        "Reading / Writing",
        [
            "someone writing notes on a paper notebook with a pen",
            "someone reading a printed book or paper document",
        ],
    ),
    (
        "Eating / Drinking",
        [
            "a photo of someone eating food or lunch from a lunchbox or bowl at a table",
            "someone drinking from a cup or water bottle",
        ],
    ),
    (
        "Grooming",
        [
            "someone adjusting their hair or glasses with their hand",
        ],
    ),
    (
        "Resting / Sleeping",
        [
            "someone resting with their head down on a table or sleeping",
        ],
    ),
    (
        "Sitting",
        [
            "someone sitting quietly at a table with empty hands doing nothing",
        ],
    ),
]

CANONICAL_ACTIVITIES: tuple[str, ...] = (
    "Using Phone",
    "On Phone Call",
    "Working on Laptop",
    "Talking",
    "Reading / Writing",
    "Eating / Drinking",
    "Grooming",
    "Resting / Sleeping",
    "Walking",
    "Standing",
    "Sitting",
)

VLM_ACTIVITY_PROMPT = (
    "You are an industrial open-vocabulary CCTV behavioral analyst. Judge strictly from the REAL IMAGE — NEVER guess or force a fixed category.\n"
    "If the image has TWO side-by-side panels: LEFT shows the target person inside the CYAN box with desk/coworker context; "
    "RIGHT is a zoomed close-up of that SAME person's hands, lap, and head/ear (for equal front, side, and back accuracy).\n"
    "CRITICAL RULES:\n"
    "- FIRST verify the cyan target box actually contains a REAL HUMAN BEING. If it only frames an empty office chair, chair handle/backrest, backpack, bag, coat, plant, or furniture with NO real person occupying that box, output \"is_human\": false and \"activity\": \"Non-Human Object\"!\n"
    "- Ignore people outside the cyan target box unless the target person is actively turned toward, listening to, or talking with them.\n"
    "- An open laptop or monitor on the desk does NOT mean \"Laptop Work\"!\n"
    "- If the target person is holding, scrolling, or looking at a smartphone in their hand/lap — EVEN directly in front of an open laptop — output \"Using Phone\" (`using_phone: true`).\n"
    "- If the target person holds a phone to their ear (front, side, or back view), output \"On Phone Call\" (`using_phone: true`).\n"
    "- IMPORTANT: Standing or sitting with ARMS CROSSED over the chest and NO phone in hand is NEVER \"Using Phone\" (`using_phone: false` — describe accurately as \"Arms Crossed\" or \"Listening to Coworker\").\n"
    "- OPEN-VOCABULARY RULE: NEVER force a fixed keyword list! Describe WHATEVER the person is genuinely doing in 2-4 specific, natural words based strictly on real visual cues "
    "(for example: headphones/earbuds -> \"Listening to Music\", hand on chin gazing away -> \"Thinking\", chatting with coworker -> \"Talking to Coworker\", arms crossed listening -> \"Arms Crossed\", sipping cup -> \"Drinking Coffee\", eating -> \"Eating Lunch\", writing -> \"Writing Notes\", reading -> \"Reading Book\", typing -> \"Laptop Work\", using smartphone -> \"Using Phone\", packing bag -> \"Packing Bag\", stretching -> \"Stretching\", resting head -> \"Resting\"). "
    "Only use generic \"Standing\" or \"Sitting\" if literally no more specific action or posture cue is visible.\n"
    "Also set \"desk_clutter_clothes\": true ONLY if unworn/folded/scattered clothes lie on a desk, table, or floor.\n"
    "Reply ONLY with valid JSON: "
    "{\"is_human\":true,\"activity\":\"...\",\"using_phone\":false,\"detail\":\"short 3-6 word summary\",\"confidence\":0.0,\"desk_clutter_clothes\":false}"
)

VLM_BATCH_ACTIVITY_PROMPT = (
    "You are an industrial open-vocabulary CCTV behavioral analyst. Judge strictly from the REAL IMAGE — NEVER guess or force a fixed category.\n"
    "The image is a labeled grid of people from the same CCTV frame. Each tile has a top yellow label `ID:<number>` "
    "and TWO side-by-side panels: LEFT shows the target person inside the CYAN box with desk/coworker context; RIGHT is a zoomed "
    "close-up of that SAME person's hands, lap, and head/ear.\n"
    "CRITICAL RULES (apply independently to EVERY `ID:<number>` tile):\n"
    "- FIRST verify whether the tile's cyan target box actually contains a REAL HUMAN BEING. If it only frames an empty office chair, chair handle/backrest, backpack/bag, jacket on chair, plant, or furniture with NO real person occupying that box, set `\"is_human\": false` and `\"activity\": \"Non-Human Object\"`!\n"
    "- Ignore coworkers outside the tile's cyan target box unless the target person is actively turned toward, listening to, or talking with them.\n"
    "- An open laptop or monitor on the desk does NOT mean \"Laptop Work\"!\n"
    "- If the person is holding, scrolling, or looking at a smartphone in hand/lap — EVEN directly behind/beside an open laptop — output \"Using Phone\" (`using_phone: true`).\n"
    "- If holding a phone to their ear (front, side, or back view), output \"On Phone Call\" (`using_phone: true`).\n"
    "- IMPORTANT: Standing or sitting with ARMS CROSSED over the chest and NO phone in hand is NEVER \"Using Phone\" (`using_phone: false` — describe accurately as \"Arms Crossed\", \"Listening to Coworker\", or \"Talking to Coworker\").\n"
    "- If a phone sits flat/untouched on the desk while both hands type on a keyboard/laptop, output \"Laptop Work\" (`using_phone: false`).\n"
    "- OPEN-VOCABULARY RULE: Do NOT limit yourself to a fixed whitelist! Output a specific, honest 2-4 word real-world description for EACH person "
    "(e.g. \"Listening to Music\", \"Thinking\", \"Arms Crossed\", \"Talking to Coworker\", \"Drinking Coffee\", \"Eating Lunch\", \"Writing Notes\", \"Reading Paper\", \"Laptop Work\", \"Using Phone\", \"On Phone Call\", \"Stretching\", \"Packing Bag\"). "
    "Only use generic \"Standing\" or \"Sitting\" if literally no more specific action, posture, or interaction is visible.\n"
    "Reply ONLY with valid JSON containing one entry per tile ID:\n"
    "{\"results\":[{\"id\":1,\"is_human\":true,\"activity\":\"...\",\"using_phone\":false,\"detail\":\"3-6 word visual reason\",\"confidence\":0.9,\"desk_clutter_clothes\":false}]}"
)


def build_vlm_activity_prompt(scene_context: Optional[dict[str, Any]] = None) -> str:
    """Return unbiased human-eye VLM prompt (only passes neutral camera_view, never biased device flags)."""
    if not scene_context:
        return VLM_ACTIVITY_PROMPT
    pose_view = str(scene_context.get("pose_view") or "").strip().lower()
    if pose_view in {"front", "side", "back"}:
        return f"{VLM_ACTIVITY_PROMPT}\nCamera viewing angle of the person: {pose_view}."
    return VLM_ACTIVITY_PROMPT


@dataclass(frozen=True)
class VLMConfig:
    enabled: bool = True
    backend: str = "clip_fast"  # clip_fast | openvino_local | openai_compatible | off
    model_id: str = DEFAULT_CLIP_FAST_MODEL
    api_base_url: str = ""
    api_key: str = ""
    interval_seconds: float = 1.5
    ttl_seconds: float = 12.0
    min_confidence: float = 0.55
    crop_max_dim: int = 384


def extract_person_context_crop(
    frame_bgr: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    max_dim: int = 512,
    spotlight: bool = True,
    pad_x_ratio: float = 0.55,
    pad_y_top: float = 0.14,
    pad_y_bottom: float = 0.28,
) -> Optional[np.ndarray]:
    """Extract a sharp RGB crop around a tracked person with optional cyan target spotlight."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_norm
    bw = max(0.02, float(x2 - x1))
    bh = max(0.02, float(y2 - y1))

    px1 = max(0, int(round((x1 - pad_x_ratio * bw) * w)))
    py1 = max(0, int(round((y1 - pad_y_top * bh) * h)))
    px2 = min(w, int(round((x2 + pad_x_ratio * bw) * w)))
    py2 = min(h, int(round((y2 + pad_y_bottom * bh) * h)))
    if (px2 - px1) < 32 or (py2 - py1) < 32:
        return None

    crop_bgr = frame_bgr[py1:py2, px1:px2].copy()
    if spotlight:
        tx1 = max(0, min(crop_bgr.shape[1] - 2, int(round(x1 * w)) - px1))
        ty1 = max(0, min(crop_bgr.shape[0] - 2, int(round(y1 * h)) - py1))
        tx2 = max(tx1 + 2, min(crop_bgr.shape[1], int(round(x2 * w)) - px1))
        ty2 = max(ty1 + 2, min(crop_bgr.shape[0], int(round(y2 * h)) - py1))
        # Subtle 22% darken outside the target box, leaving the target person crisp & bright
        dimmed = (crop_bgr.astype(np.float32) * 0.78).astype(np.uint8)
        dimmed[ty1:ty2, tx1:tx2] = crop_bgr[ty1:ty2, tx1:tx2]
        crop_bgr = dimmed
        cv2.rectangle(crop_bgr, (tx1, ty1), (tx2 - 1, ty2 - 1), (255, 255, 0), 2, cv2.LINE_AA)

    ch, cw = crop_bgr.shape[:2]
    scale = min(1.0, float(max(128, max_dim)) / float(max(ch, cw)))
    if scale < 1.0:
        crop_bgr = cv2.resize(
            crop_bgr,
            (max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def extract_dual_panel_activity_crop(
    frame_bgr: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    kps_norm: Any = None,
    panel_size: int = 384,
) -> Optional[np.ndarray]:
    """Build a side-by-side Dual-Panel RGB crop (Left=Context+Cyan Spotlight, Right=2.5x Zoomed Hands/Head/Lap).

    Gives open-vocabulary VLMs equal visual clarity on phones, hands, and desk objects across front,
    side, and back camera profiles.
    """
    left_rgb = extract_person_context_crop(frame_bgr, bbox_norm, max_dim=panel_size, spotlight=True)
    if left_rgb is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_norm
    bw = max(0.02, float(x2 - x1))
    bh = max(0.02, float(y2 - y1))

    # Build tight hand + head/ear + lap focus box from pose keypoints (or upper-mid torso fallback for back views)
    focus_pts: list[tuple[float, float]] = []
    if kps_norm is not None and len(kps_norm) >= 11:
        for idx in (0, 3, 4, 7, 8, 9, 10):
            try:
                if float(kps_norm[idx][2]) >= 0.22:
                    focus_pts.append((float(kps_norm[idx][0]), float(kps_norm[idx][1])))
            except Exception:
                pass
    if len(focus_pts) >= 2:
        fx1 = max(0.0, min(p[0] for p in focus_pts) - 0.30 * bw)
        fy1 = max(0.0, min(p[1] for p in focus_pts) - 0.14 * bh)
        fx2 = min(1.0, max(p[0] for p in focus_pts) + 0.30 * bw)
        fy2 = min(1.0, max(p[1] for p in focus_pts) + 0.28 * bh)
    else:
        fx1 = max(0.0, x1 - 0.06 * bw)
        fy1 = max(0.0, y1 + 0.04 * bh)
        fx2 = min(1.0, x2 + 0.06 * bw)
        fy2 = min(1.0, y1 + 0.82 * bh)

    rx1, ry1 = max(0, int(round(fx1 * w))), max(0, int(round(fy1 * h)))
    rx2, ry2 = min(w, int(round(fx2 * w))), min(h, int(round(fy2 * h)))
    if (rx2 - rx1) < 24 or (ry2 - ry1) < 24:
        return left_rgb
    zoom_bgr = frame_bgr[ry1:ry2, rx1:rx2]
    # Mild LAB CLAHE on zoom crop reveals dark phones behind window glare / shadow
    try:
        lab = cv2.cvtColor(zoom_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(l_ch)
        zoom_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    except Exception:
        pass
    right_rgb = cv2.cvtColor(zoom_bgr, cv2.COLOR_BGR2RGB)

    target_h = left_rgb.shape[0]
    rz_h, rz_w = right_rgb.shape[:2]
    scale_r = float(target_h) / float(max(1, rz_h))
    new_rw = max(48, min(panel_size, int(round(rz_w * scale_r))))
    interp_r = cv2.INTER_CUBIC if scale_r > 1.0 else cv2.INTER_AREA
    right_resized = cv2.resize(right_rgb, (new_rw, target_h), interpolation=interp_r)
    divider = np.full((target_h, 3, 3), 240, dtype=np.uint8)
    return np.concatenate([left_rgb, divider, right_resized], axis=1)


def build_batch_activity_contact_sheet(
    frame_bgr: np.ndarray,
    person_entries: list[dict[str, Any]],
    tile_panel_size: int = 256,
    max_persons: int = 6,
) -> tuple[Optional[np.ndarray], list[int]]:
    """Tile up to 6 active people (each dual-panel: context+cyan box | zoomed hands/lap) into 1 labeled RGB grid.

    Allows a single Gemini 3.1 Flash Lite API call (~2.2s, 0% CPU) to classify EVERY person in the room at once!
    """
    if frame_bgr is None or frame_bgr.size == 0 or not person_entries:
        return None, []
    tile_w = int(tile_panel_size) * 2
    tile_h = int(tile_panel_size)
    header_h = 28
    cell_h = tile_h + header_h

    tiles: list[np.ndarray] = []
    included_tids: list[int] = []
    for entry in person_entries[: max(1, int(max_persons))]:
        tid = int(entry["tid"])
        bbox_norm = tuple(entry["bbox_norm"])
        kps_norm = entry.get("kps_norm")
        pose_view = str(entry.get("pose_view") or "front").strip().lower()
        dual_rgb = extract_dual_panel_activity_crop(
            frame_bgr,
            bbox_norm,
            kps_norm=kps_norm,
            panel_size=tile_panel_size,
        )
        if dual_rgb is None or dual_rgb.size == 0:
            continue
        # Fit uniformly inside (tile_w, tile_h) preserving aspect ratio on dark matte background
        dh, dw = dual_rgb.shape[:2]
        sc = min(float(tile_w) / float(max(1, dw)), float(tile_h) / float(max(1, dh)))
        rw = max(16, min(tile_w, int(round(dw * sc))))
        rh = max(16, min(tile_h, int(round(dh * sc))))
        interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(dual_rgb, (rw, rh), interpolation=interp)

        cell = np.full((cell_h, tile_w, 3), 22, dtype=np.uint8)
        # Draw crisp labeled banner at top of tile (RGB color: bright yellow text on dark bar)
        cv2.rectangle(cell, (0, 0), (tile_w - 1, header_h - 1), (18, 22, 32), -1)
        label_txt = f"ID:{tid} ({pose_view})"
        cv2.putText(
            cell,
            label_txt,
            (10, header_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 235, 70),
            2,
            cv2.LINE_AA,
        )
        ox = (tile_w - rw) // 2
        oy = header_h + (tile_h - rh) // 2
        cell[oy : oy + rh, ox : ox + rw] = resized
        cv2.rectangle(cell, (0, 0), (tile_w - 1, cell_h - 1), (110, 120, 140), 2)
        tiles.append(cell)
        included_tids.append(tid)

    if not tiles:
        return None, []
    cols = 1 if len(tiles) == 1 else 2
    rows = (len(tiles) + cols - 1) // cols
    gap = 6
    sheet_h = rows * cell_h + (rows - 1) * gap
    sheet_w = cols * tile_w + (cols - 1) * gap
    sheet = np.full((sheet_h, sheet_w, 3), 12, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        y0 = r * (cell_h + gap)
        x0 = c * (tile_w + gap)
        sheet[y0 : y0 + cell_h, x0 : x0 + tile_w] = tile
    return sheet, included_tids


def parse_vlm_batch_json(raw_text: str, valid_tids: list[int]) -> dict[int, dict[str, Any]]:
    """Parse multi-person batch JSON output safely and filter strictly to valid_tids."""
    txt = str(raw_text or "").strip()
    if not txt:
        return {}
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)

    items: list[dict[str, Any]] = []
    try:
        val = json.loads(txt)
        if isinstance(val, dict) and isinstance(val.get("results"), list):
            items = [x for x in val["results"] if isinstance(x, dict)]
        elif isinstance(val, list):
            items = [x for x in val if isinstance(x, dict)]
        elif isinstance(val, dict) and "id" in val:
            items = [val]
    except Exception:
        m = re.search(r"\[.*\]", txt, flags=re.DOTALL)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    items = [x for x in arr if isinstance(x, dict)]
            except Exception:
                items = []

    valid_set = {int(t) for t in valid_tids}
    out: dict[int, dict[str, Any]] = {}
    for item in items:
        raw_id = item.get("id")
        if raw_id is None:
            continue
        try:
            if isinstance(raw_id, str):
                m_num = re.search(r"-?\d+", raw_id)
                if not m_num:
                    continue
                tid = int(m_num.group(0))
            else:
                tid = int(raw_id)
        except (TypeError, ValueError):
            continue
        if tid not in valid_set:
            continue
        raw_act_str = str(item.get("activity") or item.get("action") or "").strip()
        is_human_raw = item.get("is_human", True)
        is_human = (
            is_human_raw.strip().lower() not in {"false", "no", "0"}
            if isinstance(is_human_raw, str)
            else bool(is_human_raw)
        )
        if any(k in raw_act_str.lower() for k in ("non-human", "non human", "inanimate", "empty chair", "no person")):
            is_human = False
        act = normalize_vlm_activity(raw_act_str)
        open_act = clean_open_vocab_activity(raw_act_str or act)
        if "using_phone" in item:
            up_raw = item.get("using_phone")
            using_phone = up_raw.strip().lower() in {"true", "yes", "1"} if isinstance(up_raw, str) else bool(up_raw)
        else:
            using_phone = act in {"Using Phone", "On Phone Call"}
        detail = re.sub(r"\s+", " ", str(item.get("detail") or item.get("reason") or "")).strip()[:80]
        try:
            conf = float(item.get("confidence", 0.80))
        except (TypeError, ValueError):
            conf = 0.80
        conf = max(0.0, min(1.0, conf))
        clutter_val = item.get("desk_clutter_clothes", False)
        clutter_bool = (
            clutter_val.strip().lower() in {"true", "yes", "1"}
            if isinstance(clutter_val, str)
            else bool(clutter_val)
        )
        out[tid] = {
            "is_human": is_human,
            "activity": act,
            "open_activity": open_act,
            "using_phone": (using_phone and is_human),
            "detail": detail,
            "confidence": conf,
            "desk_clutter_clothes": clutter_bool,
        }
    return out


def normalize_vlm_activity(raw_label: str) -> str:
    """Map free-form VLM activity strings into the clean canonical taxonomy."""
    s = re.sub(r"\s+", " ", str(raw_label or "").strip()).lower()
    if not s:
        return "Sitting"
    if any(k in s for k in ("phone call", "calling on phone", "on call", "ear")):
        return "On Phone Call"
    if any(k in s for k in ("phone", "smartphone", "mobile", "texting", "scrolling")):
        return "Using Phone"
    if any(k in s for k in ("laptop", "computer", "monitor", "typing", "keyboard", "working", "coding", "desk work")):
        return "Working on Laptop"
    if any(k in s for k in ("talk", "speak", "chat", "convers", "discuss", "meeting")):
        return "Talking"
    if any(k in s for k in ("read", "writ", "book", "notebook", "paper", "document")):
        return "Reading / Writing"
    if any(k in s for k in ("eat", "drink", "coffee", "tea", "water", "bottle", "lunch", "snack")):
        return "Eating / Drinking"
    if any(k in s for k in ("groom", "hair", "face", "makeup", "scratch", "adjust")):
        return "Grooming"
    if any(k in s for k in ("sleep", "nap", "rest", "head down", "doz")):
        return "Resting / Sleeping"
    if any(k in s for k in ("walk", "moving", "entering", "exiting")):
        return "Walking"
    if "stand" in s:
        return "Standing"
    return "Sitting"


def clean_open_vocab_activity(raw_label: str) -> str:
    """Keep ANY concise real-world open-vocabulary action the VLM sees (zero fixed whitelist), neatly formatted <= 32 chars."""
    s = re.sub(r"[^a-zA-Z0-9 /&()+-]+", " ", str(raw_label or "")).strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return "Sitting"
    low = s.lower()
    # Keep ONLY core alert/workstation aliases normalized; preserve ALL rich open-vocab actions verbatim!
    if low in {"working on laptop", "typing on laptop", "laptop work", "using laptop"}:
        return "Laptop Work"
    if low in {"working on monitor", "working on computer", "monitor work"}:
        return "Monitor Work"
    if low in {"using phone", "on phone call", "on phone", "phone call"}:
        return "On Phone"
    if low in {"reading / writing", "reading/writing"}:
        return "Reading/Writing"
    if low in {"eating / drinking", "eating/drinking"}:
        return "Eating/Drinking"
    if low in {"resting / sleeping", "resting/sleeping"}:
        return "Resting"
    # Preserve arbitrary real-world open-vocabulary actions (e.g. "Listening to Music", "Arms Crossed",
    # "Talking to Coworker", "Drinking Coffee", "Thinking", "Writing Notes", "Packing Bag")
    _minor = {"to", "on", "at", "in", "of", "with", "a", "the"}
    words = s.split(" ")[:4]
    formatted: list[str] = []
    for idx_w, w in enumerate(words):
        if w.isupper() and len(w) <= 4:
            formatted.append(w)
        elif idx_w > 0 and w.lower() in _minor:
            formatted.append(w.lower())
        else:
            formatted.append(w.capitalize())
    out = " ".join(formatted).strip()
    return out[:32] if out else "Sitting"


def parse_vlm_activity_json(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse structured VLM JSON output safely even when wrapped in markdown fences or extra prose."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip markdown code fences if present
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)

    parsed: Optional[dict[str, Any]] = None
    try:
        val = json.loads(txt)
        if isinstance(val, dict):
            parsed = val
    except Exception:
        match = re.search(r"\{[^{}]*\}", txt, flags=re.DOTALL)
        if match:
            try:
                val = json.loads(match.group(0))
                if isinstance(val, dict):
                    parsed = val
            except Exception:
                parsed = None

    if parsed is None:
        # Fallback keyword extraction so a plain text reply still resolves cleanly
        act = normalize_vlm_activity(txt)
        return {
            "activity": act,
            "open_activity": clean_open_vocab_activity(act),
            "using_phone": act in {"Using Phone", "On Phone Call"},
            "detail": txt[:72],
            "confidence": 0.62,
            "desk_clutter_clothes": ("clutter" in txt.lower() and "cloth" in txt.lower() and "true" in txt.lower()),
        }

    raw_act_str = str(parsed.get("activity") or parsed.get("action") or "").strip()
    is_human_raw = parsed.get("is_human", True)
    is_human = (
        is_human_raw.strip().lower() not in {"false", "no", "0"}
        if isinstance(is_human_raw, str)
        else bool(is_human_raw)
    )
    if any(k in raw_act_str.lower() for k in ("non-human", "non human", "inanimate", "empty chair", "no person")):
        is_human = False
    act = normalize_vlm_activity(raw_act_str)
    open_act = clean_open_vocab_activity(raw_act_str or act)
    if "using_phone" in parsed:
        up_raw = parsed.get("using_phone")
        using_phone = up_raw.strip().lower() in {"true", "yes", "1"} if isinstance(up_raw, str) else bool(up_raw)
    else:
        using_phone = act in {"Using Phone", "On Phone Call"}
    detail = re.sub(r"\s+", " ", str(parsed.get("detail") or parsed.get("reason") or "")).strip()[:80]
    try:
        conf = float(parsed.get("confidence", 0.78))
    except (TypeError, ValueError):
        conf = 0.78
    conf = max(0.0, min(1.0, conf))
    clutter_val = parsed.get("desk_clutter_clothes", False)
    if isinstance(clutter_val, str):
        clutter_bool = clutter_val.strip().lower() in {"true", "yes", "1"}
    else:
        clutter_bool = bool(clutter_val)
    return {
        "is_human": is_human,
        "activity": act,
        "open_activity": open_act,
        "using_phone": (using_phone and is_human),
        "detail": detail,
        "confidence": conf,
        "desk_clutter_clothes": clutter_bool,
    }


class VLMActivityEngine:
    """Thread-safe plug-and-play semantic activity classifier (CLIP OpenVINO/CUDA, Qwen OpenVINO, or API)."""

    def __init__(self, model_cache_dir: Path | str = "./models", threads: int = 4):
        self.model_cache_dir = Path(model_cache_dir)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.threads = max(1, int(threads))
        self._lock = threading.Lock()
        self._ov_pipe: Any = None
        self._loaded_model_id: str = ""
        self._load_failed_until: float = 0.0
        self._last_error: str = ""
        self._last_ok_at: float = 0.0
        # Fast CLIP ViT-B/32 OpenVINO / CUDA engine state
        self._clip_ov_compiled: Any = None
        self._clip_torch_visual: Any = None
        self._clip_device: str = "CPU"
        self._clip_text_features: Optional[np.ndarray] = None
        self._clip_labels: list[str] = []
        self._clip_failed_until: float = 0.0
        self._clip_error: str = ""

    def clip_fast_dir(self) -> Path:
        return self.model_cache_dir / "clip_fast_vitb32_ov"

    def clip_fast_ir_path(self) -> Path:
        return self.clip_fast_dir() / "clip_visual.xml"

    def clip_fast_pe_path(self) -> Path:
        return self.clip_fast_dir() / "clip_activity_pe.npz"

    def is_clip_fast_cached(self) -> bool:
        return self.clip_fast_ir_path().exists() and self.clip_fast_pe_path().exists()

    def local_model_dir(self, model_id: str = DEFAULT_LOCAL_VLM_MODEL) -> Path:
        resolved_id = (model_id or DEFAULT_LOCAL_VLM_MODEL).strip()
        if resolved_id == DEFAULT_CLIP_FAST_MODEL:
            resolved_id = DEFAULT_LOCAL_VLM_MODEL
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", resolved_id)
        return self.model_cache_dir / "vlm" / safe_slug

    def is_local_model_cached(self, model_id: str = DEFAULT_LOCAL_VLM_MODEL) -> bool:
        local_dir = self.local_model_dir(model_id)
        if not local_dir.exists():
            return False
        return any(local_dir.glob("*.xml")) or any(local_dir.glob("openvino_*.xml"))

    def get_status(self, cfg: Optional[VLMConfig] = None) -> dict[str, Any]:
        """Return live VLM health summary for telemetry & UI status badge."""
        backend = (cfg.backend if cfg else "clip_fast").strip().lower()
        enabled = bool(cfg.enabled) if cfg else True
        model_id = (cfg.model_id if cfg else DEFAULT_CLIP_FAST_MODEL).strip()
        if not enabled or backend == "off":
            return {"state": "off", "detail": "VLM disabled (pose/RF-DETR fallback)", "model": model_id}
        if backend == "clip_fast":
            if self._clip_ov_compiled is not None or self._clip_torch_visual is not None:
                return {
                    "state": "ready",
                    "detail": f"CLIP ViT-B/32 Active ({self._clip_device})",
                    "model": DEFAULT_CLIP_FAST_MODEL,
                }
            if self.is_clip_fast_cached():
                if self._clip_error:
                    return {
                        "state": "error",
                        "detail": f"CLIP load error: {self._clip_error[:70]}",
                        "model": DEFAULT_CLIP_FAST_MODEL,
                    }
                return {
                    "state": "loading",
                    "detail": "CLIP ViT-B/32 cached — warming up",
                    "model": DEFAULT_CLIP_FAST_MODEL,
                }
            return {
                "state": "missing",
                "detail": "CLIP cache missing — run bootstrap_all_models.py (~338 MB once)",
                "model": DEFAULT_CLIP_FAST_MODEL,
            }
        if backend == "gemini_api":
            env_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not env_key:
                try:
                    from app.config import get_vision_settings

                    env_key = (get_vision_settings().gemini_api_key or "").strip()
                except Exception:
                    env_key = ""
            has_key = bool((cfg.api_key if cfg else "").strip() or env_key)
            g_model = (
                DEFAULT_GEMINI_VLM_MODEL
                if (
                    not model_id
                    or model_id in {DEFAULT_CLIP_FAST_MODEL, DEFAULT_LOCAL_VLM_MODEL}
                    or model_id in _DEPRECATED_GEMINI_MODELS
                )
                else model_id
            )
            if not has_key:
                return {"state": "missing", "detail": "Gemini API Key not set (Settings -> Activity AI)", "model": g_model}
            if self._last_error:
                return {"state": "error", "detail": self._last_error[:90], "model": g_model}
            return {"state": "ready", "detail": f"Gemini Vision Active ({g_model})", "model": g_model}
        if backend == "openai_compatible":
            has_url = bool((cfg.api_base_url if cfg else "").strip())
            if not has_url:
                return {"state": "missing", "detail": "API Base URL not configured", "model": model_id}
            if self._last_error:
                return {"state": "error", "detail": self._last_error[:90], "model": model_id}
            return {"state": "ready", "detail": f"API Active ({model_id})", "model": model_id}
        # openvino_local
        qwen_id = DEFAULT_LOCAL_VLM_MODEL if model_id == DEFAULT_CLIP_FAST_MODEL else model_id
        if self._ov_pipe is not None and self._loaded_model_id == qwen_id:
            return {"state": "ready", "detail": f"Local OpenVINO VLM Active ({qwen_id})", "model": qwen_id}
        if self.is_local_model_cached(qwen_id):
            if self._last_error:
                return {"state": "error", "detail": f"Cached but failed load: {self._last_error[:70]}", "model": qwen_id}
            return {"state": "loading", "detail": f"Cached — warming up {qwen_id}", "model": qwen_id}
        return {
            "state": "missing",
            "detail": "Not downloaded yet — run setup_local_vlm.bat (~2.5 GB once)",
            "model": qwen_id,
        }

    @staticmethod
    def _build_clip_text_prototypes(clip_mod: Any, clip_model: Any, torch_mod: Any) -> tuple[list[str], np.ndarray]:
        labels: list[str] = []
        vecs: list[np.ndarray] = []
        with torch_mod.no_grad():
            for label, prompts in _CLIP_PROMPT_GROUPS:
                tokens = clip_mod.tokenize(prompts)
                emb = clip_model.encode_text(tokens).float()
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                proto = emb.mean(dim=0)
                proto = proto / proto.norm().clamp_min(1e-6)
                labels.append(label)
                vecs.append(proto.cpu().numpy().astype(np.float32))
        mat = np.stack(vecs, axis=0).astype(np.float32)
        return labels, mat

    def prepare_clip_fast(self, allow_download: bool = True) -> bool:
        """Export OpenVINO visual encoder IR and cached text prototypes for CLIP ViT-B/32."""
        with self._lock:
            clip_dir = self.clip_fast_dir()
            clip_dir.mkdir(parents=True, exist_ok=True)
            ir_path = self.clip_fast_ir_path()
            pe_path = self.clip_fast_pe_path()

            if ir_path.exists() and pe_path.exists():
                try:
                    data = np.load(pe_path, allow_pickle=False)
                    if int(data["version"][0]) == CLIP_PROMPT_VERSION:
                        return True
                except Exception:
                    pass

            pt_cached = (clip_dir / "ViT-B-32.pt").exists() or (Path.home() / ".cache" / "clip" / "ViT-B-32.pt").exists()
            if not allow_download and not pt_cached:
                return False

            import clip  # type: ignore
            import openvino as ov  # type: ignore
            import torch  # type: ignore

            dl_root = clip_dir if (clip_dir / "ViT-B-32.pt").exists() or not pt_cached else (Path.home() / ".cache" / "clip")
            model, _ = clip.load("ViT-B/32", device="cpu", download_root=str(dl_root))
            model.eval()
            labels, feats = self._build_clip_text_prototypes(clip, model, torch)
            np.savez(
                pe_path,
                version=np.array([CLIP_PROMPT_VERSION], dtype=np.int32),
                labels=np.array(labels),
                features=feats,
            )
            if not ir_path.exists():
                visual = model.visual.float().eval()
                ov_model = ov.convert_model(visual, example_input=torch.zeros(1, 3, 224, 224, dtype=torch.float32))
                ov.save_model(ov_model, str(ir_path))
                del ov_model
            del model
            gc.collect()
            return ir_path.exists() and pe_path.exists()

    def _ensure_clip_fast_engine(self) -> bool:
        now = time.monotonic()
        if (self._clip_ov_compiled is not None or self._clip_torch_visual is not None) and self._clip_text_features is not None:
            return True
        if now < self._clip_failed_until:
            return False

        allow_dl = str(os.environ.get("VLM_ALLOW_RUNTIME_DOWNLOAD", "")).strip().lower() in {"1", "true", "yes"}
        try:
            need_prepare = not self.is_clip_fast_cached()
            if not need_prepare:
                try:
                    pe_chk = np.load(self.clip_fast_pe_path(), allow_pickle=False)
                    if int(pe_chk["version"][0]) != CLIP_PROMPT_VERSION:
                        self.prepare_clip_fast(allow_download=allow_dl)
                except Exception:
                    pass
            if need_prepare:
                prepared = self.prepare_clip_fast(allow_download=allow_dl)
                if not prepared:
                    self._clip_failed_until = time.monotonic() + 300.0
                    logger.info(
                        "CLIP ViT-B/32 cache missing at %s — run bootstrap_all_models.py to enable clip_fast.",
                        self.clip_fast_dir(),
                    )
                    return False

            with self._lock:
                if (self._clip_ov_compiled is not None or self._clip_torch_visual is not None) and self._clip_text_features is not None:
                    return True

                pe_data = np.load(self.clip_fast_pe_path(), allow_pickle=False)
                self._clip_labels = [str(x) for x in pe_data["labels"].tolist()]
                self._clip_text_features = np.asarray(pe_data["features"], dtype=np.float32)

                # Optional CUDA fast path if torch+cuda and cached CLIP weights exist locally
                prefer_cuda = str(os.environ.get("CLIP_PREFER_CUDA", "1")).strip().lower() not in {"0", "false", "no"}
                if prefer_cuda:
                    try:
                        import torch  # type: ignore

                        if torch.cuda.is_available():
                            pt_local = self.clip_fast_dir() / "ViT-B-32.pt"
                            pt_home = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
                            if pt_local.exists() or pt_home.exists():
                                import clip  # type: ignore

                                dl_root = self.clip_fast_dir() if pt_local.exists() else (Path.home() / ".cache" / "clip")
                                m, _ = clip.load("ViT-B/32", device="cuda", download_root=str(dl_root))
                                visual = m.visual.eval().half()
                                # Release text weights so GPU stays ultra-lean (<180 MB)
                                if hasattr(m, "transformer"):
                                    del m.transformer
                                if hasattr(m, "token_embedding"):
                                    del m.token_embedding
                                torch.cuda.empty_cache()
                                self._clip_torch_visual = visual
                                self._clip_device = "CUDA"
                                self._clip_error = ""
                                logger.info("CLIP ViT-B/32 activity classifier ready on CUDA")
                                return True
                    except Exception as cuda_exc:
                        logger.debug("CLIP CUDA init skipped, falling back to OpenVINO CPU: %s", cuda_exc)

                import openvino as ov  # type: ignore

                clip_threads = max(1, min(2, self.threads // 2))
                core = ov.Core()
                ov_model = core.read_model(str(self.clip_fast_ir_path()))
                self._clip_ov_compiled = core.compile_model(
                    ov_model,
                    "CPU",
                    {
                        "INFERENCE_NUM_THREADS": str(clip_threads),
                        "PERFORMANCE_HINT": "LATENCY",
                    },
                )
                self._clip_device = f"OpenVINO CPU {clip_threads}T"
                self._clip_error = ""
                logger.info("CLIP ViT-B/32 OpenVINO activity classifier ready (%s)", self._clip_device)
                return True
        except Exception as exc:
            self._clip_error = str(exc)
            self._clip_failed_until = time.monotonic() + 120.0
            logger.warning("CLIP ViT-B/32 engine unavailable (%s); falling back to pose/RF-DETR", exc)
            return False

    @staticmethod
    def _preprocess_clip_rgb(crop_rgb: np.ndarray) -> np.ndarray:
        """Aspect-preserving square letterbox pad + resize to 224x224 with OpenAI CLIP normalization."""
        ch, cw = crop_rgb.shape[:2]
        side = max(1, ch, cw)
        canvas = np.full((side, side, 3), 114, dtype=np.uint8)
        y0 = (side - ch) // 2
        x0 = (side - cw) // 2
        canvas[y0 : y0 + ch, x0 : x0 + cw] = crop_rgb
        interp = cv2.INTER_AREA if side > 224 else cv2.INTER_CUBIC
        resized = cv2.resize(canvas, (224, 224), interpolation=interp)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _CLIP_MEAN) / _CLIP_STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def _infer_clip_fast(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        _ = (cfg, scene_context)
        if not self._ensure_clip_fast_engine() or self._clip_text_features is None or not self._clip_labels:
            return None
        try:
            inp = self._preprocess_clip_rgb(crop_rgb)
            if self._clip_torch_visual is not None:
                import torch  # type: ignore

                with torch.no_grad():
                    t_in = torch.from_numpy(inp).to(device="cuda", dtype=torch.float16)
                    feat_t = self._clip_torch_visual(t_in).float()
                    feat_np = feat_t.cpu().numpy().astype(np.float32)
            else:
                with self._lock:
                    res = self._clip_ov_compiled([inp])
                first_out = next(iter(res.values()))
                feat_np = np.asarray(first_out, dtype=np.float32)

            norm = float(np.linalg.norm(feat_np))
            if norm <= 1e-6:
                return None
            feat_norm = (feat_np / norm)[0]
            sims = (self._clip_text_features @ feat_norm).astype(np.float32)
            logits = (sims - float(np.max(sims))) * 45.0
            exps = np.exp(logits)
            probs = exps / max(1e-6, float(np.sum(exps)))
            best_idx = int(np.argmax(probs))
            best_label = self._clip_labels[best_idx]
            best_prob = float(probs[best_idx])
            conf = round(min(0.95, best_prob), 3)
            return {
                "activity": best_label,
                "open_activity": clean_open_vocab_activity(best_label),
                "using_phone": best_label in {"Using Phone", "On Phone Call"},
                "detail": f"clip sim={float(sims[best_idx]):.2f} p={best_prob:.2f}",
                "confidence": conf,
                "desk_clutter_clothes": False,
            }
        except Exception as exc:
            logger.debug("CLIP fast inference error: %s", exc)
            return None

    def _ensure_openvino_pipeline(self, model_id: str) -> Any:
        now = time.monotonic()
        if self._ov_pipe is not None and self._loaded_model_id == model_id:
            return self._ov_pipe
        if now < self._load_failed_until:
            return None

        with self._lock:
            if self._ov_pipe is not None and self._loaded_model_id == model_id:
                return self._ov_pipe
            try:
                import openvino_genai  # type: ignore
                from huggingface_hub import snapshot_download  # type: ignore

                safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id.strip())
                local_dir = self.model_cache_dir / "vlm" / safe_slug
                local_dir.mkdir(parents=True, exist_ok=True)

                has_model_files = any(local_dir.glob("*.xml")) or any(local_dir.glob("openvino_*.xml"))
                if not has_model_files:
                    allow_dl = str(os.environ.get("VLM_ALLOW_RUNTIME_DOWNLOAD", "")).strip().lower() in {"1", "true", "yes"}
                    if not allow_dl:
                        logger.info(
                            "Local OpenVINO VLM '%s' not cached at %s — keeping Lite CV mode active (run setup_local_vlm.bat to enable VLM).",
                            model_id,
                            local_dir,
                        )
                        self._load_failed_until = time.monotonic() + 300.0
                        return None
                    logger.warning(
                        "Local OpenVINO VLM '%s' downloading to %s ...",
                        model_id,
                        local_dir,
                    )
                    snapshot_download(repo_id=model_id.strip(), local_dir=str(local_dir))

                vlm_threads = max(1, min(2, self.threads // 2))
                logger.info(
                    "Loading OpenVINO GenAI VLMPipeline on CPU from %s (threads=%d) ...",
                    local_dir,
                    vlm_threads,
                )
                try:
                    self._ov_pipe = openvino_genai.VLMPipeline(
                        str(local_dir),
                        "CPU",
                        INFERENCE_NUM_THREADS=vlm_threads,
                        PERFORMANCE_HINT="LATENCY",
                    )
                except TypeError:
                    self._ov_pipe = openvino_genai.VLMPipeline(str(local_dir), "CPU")
                self._loaded_model_id = model_id
                self._last_error = ""
                logger.info("OpenVINO GenAI VLM ready (%s)", model_id)
                return self._ov_pipe
            except Exception as exc:
                self._last_error = str(exc)
                self._load_failed_until = time.monotonic() + 120.0
                logger.warning(
                    "OpenVINO local VLM '%s' unavailable (%s); will retry in 120s (pose/object fallback active)",
                    model_id,
                    exc,
                )
                return None

    def _infer_openvino_local(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        pipe_model_id = DEFAULT_LOCAL_VLM_MODEL if (not cfg.model_id or cfg.model_id == DEFAULT_CLIP_FAST_MODEL) else cfg.model_id
        pipe = self._ensure_openvino_pipeline(pipe_model_id)
        if pipe is None:
            return None
        try:
            import openvino as ov

            img_u8 = np.ascontiguousarray(crop_rgb, dtype=np.uint8)
            ov_tensor = ov.Tensor(img_u8[None, ...])
            prompt = build_vlm_activity_prompt(scene_context)
            with self._lock:
                res = pipe.generate(prompt, image=ov_tensor, max_new_tokens=96)
            raw_text = ""
            if hasattr(res, "texts") and res.texts:
                raw_text = str(res.texts[0])
            else:
                raw_text = str(res)
            return parse_vlm_activity_json(raw_text)
        except Exception as exc:
            logger.debug("OpenVINO VLM inference error: %s", exc)
            return None

    def _infer_openai_compatible(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        base_url = (cfg.api_base_url or "").strip().rstrip("/")
        if not base_url:
            return None
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

        bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        b64_img = base64.b64encode(bytes(enc)).decode("ascii")
        prompt = build_vlm_activity_prompt(scene_context)

        body = {
            "model": (cfg.model_id or "qwen2.5vl:3b").strip(),
            "temperature": 0.1,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json", "User-Agent": "VisionOps-CCTV/1.0"}
        if cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.api_key.strip()}"

        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = (
                ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                or ""
            )
            if isinstance(content, list):
                content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            return parse_vlm_activity_json(str(content))
        except Exception as exc:
            logger.debug("OpenAI-compatible VLM request failed (%s): %s", endpoint, exc)
            return None

    def _infer_gemini_api(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Query Google Gemini Vision REST API directly (zero extra deps, ~0.4s latency, 0% local CPU load)."""
        api_key = (cfg.api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            try:
                from app.config import get_vision_settings

                api_key = (get_vision_settings().gemini_api_key or "").strip()
            except Exception:
                api_key = ""
        if not api_key:
            return None
        model_name = (cfg.model_id or "").strip()
        if (
            not model_name
            or model_name in {DEFAULT_CLIP_FAST_MODEL, DEFAULT_LOCAL_VLM_MODEL}
            or model_name in _DEPRECATED_GEMINI_MODELS
        ):
            model_name = DEFAULT_GEMINI_VLM_MODEL
        base_override = (cfg.api_base_url or "").strip().rstrip("/")
        if base_override and "generativelanguage.googleapis.com" in base_override:
            endpoint = f"{base_override}/{model_name}:generateContent?key={api_key}"
        else:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"

        bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        b64_img = base64.b64encode(bytes(enc)).decode("ascii")
        prompt = build_vlm_activity_prompt(scene_context)

        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 140,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "VisionOps-CCTV/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            raw_text = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
            return parse_vlm_activity_json(raw_text)
        except Exception as exc:
            self._last_error = f"Gemini API error: {exc}"
            logger.debug("Gemini Vision request failed (%s): %s", model_name, exc)
            return None

    def classify_person_crop(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Classify a single RGB person context crop using the configured VLM backend."""
        if not cfg.enabled or cfg.backend == "off" or crop_rgb is None or crop_rgb.size == 0:
            return None
        backend = (cfg.backend or "clip_fast").strip().lower()
        if backend == "clip_fast":
            out = self._infer_clip_fast(crop_rgb, cfg, scene_context=scene_context)
        elif backend == "gemini_api":
            out = self._infer_gemini_api(crop_rgb, cfg, scene_context=scene_context)
        elif backend == "openai_compatible":
            out = self._infer_openai_compatible(crop_rgb, cfg, scene_context=scene_context)
        elif backend == "openvino_local":
            out = self._infer_openvino_local(crop_rgb, cfg, scene_context=scene_context)
        else:
            out = None
        if out is not None:
            self._last_ok_at = time.monotonic()
            self._last_error = ""
        return out

    def classify_batch_persons(
        self,
        frame_bgr: np.ndarray,
        person_entries: list[dict[str, Any]],
        cfg: VLMConfig,
        max_persons: int = 6,
    ) -> dict[int, dict[str, Any]]:
        """Classify up to 6 active persons simultaneously in ONE Gemini 3.1 Flash Lite API call (~2.2s, 0% CPU)."""
        if not cfg.enabled or (cfg.backend or "").strip().lower() != "gemini_api" or not person_entries:
            return {}
        api_key = (cfg.api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            try:
                from app.config import get_vision_settings

                api_key = (get_vision_settings().gemini_api_key or "").strip()
            except Exception:
                api_key = ""
        if not api_key:
            return {}

        sheet_rgb, included_tids = build_batch_activity_contact_sheet(
            frame_bgr,
            person_entries,
            tile_panel_size=320,
            max_persons=max_persons,
        )
        if sheet_rgb is None or not included_tids:
            return {}

        model_name = (cfg.model_id or "").strip()
        if (
            not model_name
            or model_name in {DEFAULT_CLIP_FAST_MODEL, DEFAULT_LOCAL_VLM_MODEL}
            or model_name in _DEPRECATED_GEMINI_MODELS
        ):
            model_name = DEFAULT_GEMINI_VLM_MODEL
        base_override = (cfg.api_base_url or "").strip().rstrip("/")
        if base_override and "generativelanguage.googleapis.com" in base_override:
            endpoint = f"{base_override}/{model_name}:generateContent?key={api_key}"
        else:
            endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"

        bgr = cv2.cvtColor(sheet_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {}
        b64_img = base64.b64encode(bytes(enc)).decode("ascii")

        body = {
            "contents": [
                {
                    "parts": [
                        {"text": VLM_BATCH_ACTIVITY_PROMPT},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": min(768, 128 * len(included_tids)),
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "VisionOps-CCTV/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            raw_text = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
            results = parse_vlm_batch_json(raw_text, included_tids)
            if results:
                self._last_ok_at = time.monotonic()
                self._last_error = ""
            return results
        except Exception as exc:
            self._last_error = f"Gemini batch error: {exc}"
            logger.debug("Gemini Vision batch request failed (%s): %s", model_name, exc)
            return {}
