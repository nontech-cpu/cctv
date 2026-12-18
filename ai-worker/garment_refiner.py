"""Pure garment & portrait preprocessing utilities for multi-image Virtual Try-On.

Handles:
1. Unlimited cloth image/screenshot refinement: cleans mobile UI chrome/solid margins via
   foreground salience segmentation without mutating prints, logos, or fabric textures.
2. Multi-reference conditioning assembly: maps unlimited cloth images into primary Front,
   optional Back, Side, and high-res Print/Texture Detail crops (more images -> finer lock).
3. Person photo inspection: detects full/half-body vs close-up face portrait and computes
   category-driven agnostic masks (upper_body, lower_body, full_body, overall).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import cv2
import numpy as np

GarmentCategory = Literal["upper_body", "lower_body", "full_body", "overall"]


@dataclass
class PreparedClothPack:
    primary_front_rgb: np.ndarray
    back_ref_rgb: np.ndarray | None
    side_ref_rgb: np.ndarray | None
    detail_crops_rgb: list[np.ndarray]
    refinement_score: float
    total_references: int


def extract_clean_garment_rgb(
    img_rgb: np.ndarray, target_size: tuple[int, int] = (768, 1024)
) -> np.ndarray:
    """Trim uniform e-commerce/screenshot padding while preserving exact garment prints & pixels."""
    if img_rgb is None or img_rgb.size == 0:
        raise ValueError("Empty garment image.")
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Estimate border background color from 4 corners & find non-background foreground bounding box
    border_pixels = np.concatenate(
        [gray[:6, :].ravel(), gray[-6:, :].ravel(), gray[:, :6].ravel(), gray[:, -6:].ravel()]
    )
    bg_luma = float(np.median(border_pixels))
    diff = np.abs(gray.astype(np.float32) - bg_luma)
    fg_mask = diff > 14.0

    # Strip thin top/bottom mobile status bars when screenshot aspect is tall (> 1.65)
    top_trim = int(h * 0.06) if (h / max(1, w)) > 1.65 else 0
    bot_trim = int(h * 0.94) if (h / max(1, w)) > 1.65 else h
    fg_sub = fg_mask[top_trim:bot_trim, :]
    ys, xs = np.where(fg_sub)
    if len(xs) > 0 and len(ys) > 0:
        x1 = max(0, int(np.min(xs)) - int(w * 0.03))
        x2 = min(w, int(np.max(xs)) + int(w * 0.03))
        y1 = max(top_trim, top_trim + int(np.min(ys)) - int(h * 0.03))
        y2 = min(bot_trim, top_trim + int(np.max(ys)) + int(h * 0.03))
        if (x2 - x1) >= max(48, int(w * 0.22)) and (y2 - y1) >= max(48, int(h * 0.22)):
            cropped = img_rgb[y1:y2, x1:x2]
        else:
            cropped = img_rgb
    else:
        cropped = img_rgb

    # Letterbox into target canvas using neutral light studio padding (never distorts logo aspect ratio)
    tw, th = target_size
    ch, cw = cropped.shape[:2]
    scale = min(tw / max(1, cw), th / max(1, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)

    canvas = np.full((th, tw, 3), 246, dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def extract_detail_patches(img_rgb: np.ndarray, patch_size: int = 384) -> list[np.ndarray]:
    """Extract high-salience texture/print/collar crops from cloth references for IP-Adapter locking."""
    h, w = img_rgb.shape[:2]
    patches: list[np.ndarray] = []
    # Center chest / logo patch + upper collar/shoulder patch
    rois = [
        (int(w * 0.22), int(h * 0.20), int(w * 0.78), int(h * 0.70)),
        (int(w * 0.25), int(h * 0.05), int(w * 0.75), int(h * 0.40)),
    ]
    for x1, y1, x2, y2 in rois:
        if (x2 - x1) >= 48 and (y2 - y1) >= 48:
            crop = img_rgb[y1:y2, x1:x2]
            patches.append(cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_LANCZOS4))
    return patches


def assemble_cloth_pack(
    references: Sequence[tuple[np.ndarray, str]],
    target_size: tuple[int, int] = (768, 1024),
) -> PreparedClothPack:
    """Fuse unlimited uploaded cloth photos/screenshots into structured conditioning tensors."""
    if not references:
        raise ValueError("At least 1 cloth reference image is required.")

    primary_front: np.ndarray | None = None
    back_ref: np.ndarray | None = None
    side_ref: np.ndarray | None = None
    detail_crops: list[np.ndarray] = []

    for idx, (raw_rgb, raw_hint) in enumerate(references):
        hint = (raw_hint or "auto").strip().lower()
        cleaned = extract_clean_garment_rgb(raw_rgb, target_size=target_size)
        if hint == "front" or (primary_front is None and hint in {"auto", ""}):
            if primary_front is None:
                primary_front = cleaned
            else:
                detail_crops.extend(extract_detail_patches(cleaned)[:1])
        elif hint == "back":
            if back_ref is None:
                back_ref = cleaned
            else:
                detail_crops.extend(extract_detail_patches(cleaned)[:1])
        elif hint == "side":
            if side_ref is None:
                side_ref = cleaned
            else:
                detail_crops.extend(extract_detail_patches(cleaned)[:1])
        else:
            detail_crops.extend(extract_detail_patches(cleaned))

        if idx == 0 and not detail_crops:
            detail_crops.extend(extract_detail_patches(cleaned))

    if primary_front is None:
        primary_front = extract_clean_garment_rgb(references[0][0], target_size=target_size)

    # Refinement strength scales monotonically as user adds more garment angles & detail screenshots
    n = len(references)
    refinement_score = round(min(1.0, 0.55 + 0.15 * math.log2(max(1, n) + 1)), 3)
    return PreparedClothPack(
        primary_front_rgb=primary_front,
        back_ref_rgb=back_ref,
        side_ref_rgb=side_ref,
        detail_crops_rgb=detail_crops[:6],
        refinement_score=refinement_score,
        total_references=n,
    )


def validate_person_photo(
    img_rgb: np.ndarray,
    declared_type: str = "auto",
    min_dim: int = 256,
) -> dict[str, Any]:
    """Validate user upload resolution/aspect ratio and classify face_portrait vs full_or_half_body."""
    if img_rgb is None or img_rgb.size == 0:
        raise ValueError("Empty person image.")
    h, w = img_rgb.shape[:2]
    if min(h, w) < min_dim:
        raise ValueError(
            f"Person photo resolution ({w}x{h}) is too small; minimum short edge is {min_dim}px."
        )
    aspect = h / max(1, w)
    if aspect < 0.35 or aspect > 4.0:
        raise ValueError(f"Unsupported person photo aspect ratio ({w}:{h}).")

    photo_type = (declared_type or "auto").strip().lower()
    if photo_type == "auto":
        # Close-up selfies usually have near-square/wide crop with large centered face; body shots are taller
        photo_type = "face_portrait" if aspect < 1.05 and max(h, w) <= 1200 else "full_or_half_body"

    return {
        "width": w,
        "height": h,
        "aspect": round(aspect, 3),
        "resolved_photo_type": photo_type,
    }


def build_category_agnostic_mask(
    height: int,
    width: int,
    garment_category: GarmentCategory,
    parsing_map: np.ndarray | None = None,
) -> np.ndarray:
    """Create binary uint8 mask (255 = garment region to replace, 0 = strictly preserved identity/bg)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cat = (garment_category or "upper_body").strip().lower()

    if parsing_map is not None and parsing_map.shape[:2] == (height, width):
        # ATR / LIP semantic labels:
        # 4=upper_clothes, 5=skirt, 6=pants, 7=dress, 14=left_arm, 15=right_arm (preserve face=1,2,11,13)
        if cat == "upper_body":
            target_labels = {4, 14, 15}
        elif cat == "lower_body":
            target_labels = {5, 6}
        else:
            target_labels = {4, 5, 6, 7, 14, 15}
        for lbl in target_labels:
            mask[parsing_map == lbl] = 255
        # Protect face/hair labels strictly
        for keep_lbl in (1, 2, 11, 13):
            mask[parsing_map == keep_lbl] = 0
        if np.any(mask > 0):
            kernel = np.ones((max(7, width // 48), max(7, width // 48)), dtype=np.uint8)
            return cv2.dilate(mask, kernel, iterations=1)

    # Geometric torso/garment box fallback when semantic parsing label map is unavailable
    if cat == "upper_body":
        y1, y2 = int(height * 0.22), int(height * 0.68)
        x1, x2 = int(width * 0.16), int(width * 0.84)
    elif cat == "lower_body":
        y1, y2 = int(height * 0.48), int(height * 0.94)
        x1, x2 = int(width * 0.20), int(width * 0.80)
    else:
        y1, y2 = int(height * 0.22), int(height * 0.93)
        x1, x2 = int(width * 0.15), int(width * 0.85)
    mask[y1:y2, x1:x2] = 255
    return mask
