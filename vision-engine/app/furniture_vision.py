"""Shared YOLOE open-vocabulary furniture detector and FastSAM 1-click Magic Snap extractor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

PERSON_CLASS_ID = 0
CHAIR_CLASS_ID = 56
DINING_TABLE_CLASS_ID = 60

YOLOE_MODEL_NAME = "yoloe-11s-seg.pt"
YOLOE_PE_CACHE_NAME = "yoloe_furniture_pe.pt"
YOLOE_CLUTTER_PE_CACHE_NAME = "yoloe_clutter_pe.pt"
FASTSAM_MODEL_NAME = "FastSAM-s.pt"

YOLOE_TABLE_PROMPTS = {"dining table", "wooden table", "office desk"}
YOLOE_SEAT_PROMPTS = {"chair", "office chair", "wooden chair", "stool", "bean bag"}
YOLOE_CLUTTER_PROMPTS = [
    "folded clothes",
    "pile of clothes",
    "scattered clothes",
    "shirt",
    "t-shirt",
    "jeans",
    "trousers",
    "garment",
    "towel",
]
YOLOE_ALL_PROMPTS = [
    "dining table",
    "wooden table",
    "office desk",
    "chair",
    "office chair",
    "wooden chair",
    "stool",
    "bean bag",
    "person",
]


def _load_cached_yoloe_with_prompts(
    model_cache_dir: Path,
    pe_filename: str,
    prompts: list[str],
) -> Any:
    """Load YOLOE-11s-seg with cached ~20KB text embeddings for instant zero-CLIP startup."""
    import torch
    from ultralytics import YOLOE

    model_path = model_cache_dir / YOLOE_MODEL_NAME
    model_ref = str(model_path) if model_path.exists() else YOLOE_MODEL_NAME
    pe_path = model_cache_dir / pe_filename

    model = YOLOE(model_ref)
    if pe_path.exists():
        cached = torch.load(str(pe_path), map_location="cpu")
        if cached.get("classes") == prompts and cached.get("pe") is not None:
            model.set_classes(cached["classes"], cached["pe"])
            return model

    pe = model.get_text_pe(prompts)
    model.set_classes(prompts, pe)
    try:
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"classes": prompts, "pe": pe.cpu()}, str(pe_path))
    except Exception:
        pass
    return model


def load_cached_yoloe_model(model_cache_dir: Path) -> Any:
    """Load YOLOE-11s-seg configured for table/seat open-vocabulary detection."""
    return _load_cached_yoloe_with_prompts(model_cache_dir, YOLOE_PE_CACHE_NAME, YOLOE_ALL_PROMPTS)


def load_cached_clutter_yoloe_model(model_cache_dir: Path) -> Any:
    """Load YOLOE-11s-seg configured for folded/scattered clothes & garment clutter detection."""
    return _load_cached_yoloe_with_prompts(
        model_cache_dir, YOLOE_CLUTTER_PE_CACHE_NAME, YOLOE_CLUTTER_PROMPTS
    )


def detect_unworn_clothes_clutter(
    yoloe_model: Any,
    frame_bgr: np.ndarray,
    person_boxes_px: Optional[np.ndarray] = None,
    confidence: float = 0.28,
    imgsz: int = 640,
) -> list[dict[str, Any]]:
    """Detect folded or scattered clothes not worn by any tracked person."""
    if yoloe_model is None or frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []

    res_list = yoloe_model.predict(
        frame_bgr,
        imgsz=imgsz,
        conf=max(0.10, float(confidence)),
        iou=0.45,
        rect=True,
        verbose=False,
    )
    if not res_list or res_list[0].boxes is None or len(res_list[0].boxes) == 0:
        return []

    res = res_list[0]
    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()

    p_norms: list[tuple[float, float, float, float]] = []
    if person_boxes_px is not None and len(person_boxes_px) > 0:
        for pb in person_boxes_px:
            p_norms.append(
                (
                    float(pb[0]) / w,
                    float(pb[1]) / h,
                    float(pb[2]) / w,
                    float(pb[3]) / h,
                )
            )

    clutter_boxes: list[dict[str, Any]] = []
    for xyxy, cid_raw, conf_val in zip(boxes_xyxy, cls_ids, confs):
        x1 = min(1.0, max(0.0, float(xyxy[0]) / w))
        y1 = min(1.0, max(0.0, float(xyxy[1]) / h))
        x2 = min(1.0, max(0.0, float(xyxy[2]) / w))
        y2 = min(1.0, max(0.0, float(xyxy[3]) / h))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if not (0.0015 <= area <= 0.42):
            continue

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        is_worn = False
        for px1, py1, px2, py2 in p_norms:
            ix1, iy1 = max(x1, px1), max(y1, py1)
            ix2, iy2 = min(x2, px2), min(y2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            p_area = max(1e-6, (px2 - px1) * (py2 - py1))
            containment = inter / max(1e-6, area)
            iou = inter / max(1e-6, area + p_area - inter)
            in_person_torso = px1 <= cx <= px2 and py1 <= cy <= (py1 + 0.85 * (py2 - py1))
            if containment >= 0.45 or iou >= 0.22 or in_person_torso:
                is_worn = True
                break
        if is_worn:
            continue

        label = str(res.names[int(cid_raw)]) if res.names else "clothes"
        clutter_boxes.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": cx,
                "cy": cy,
                "confidence": float(conf_val),
                "label": label,
            }
        )
    return clutter_boxes


def run_yoloe_furniture_boxes(
    yoloe_model: Any,
    frame_bgr: np.ndarray,
    confidence: float = 0.14,
    iou: float = 0.35,
    imgsz: int = 1280,
) -> list[dict[str, Any]]:
    """Run open-vocabulary YOLOE segmentation (rect=True) for overhead tables, desks, and chairs."""
    if yoloe_model is None or frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []

    ye_conf = min(float(confidence), 0.14)
    res_list = yoloe_model.predict(
        frame_bgr,
        imgsz=imgsz,
        conf=ye_conf,
        iou=iou,
        rect=True,
        verbose=False,
    )
    if not res_list or res_list[0].boxes is None or len(res_list[0].boxes) == 0:
        return []

    res = res_list[0]
    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    masks_data = (
        res.masks.data.cpu().numpy()
        if res.masks is not None and res.masks.data is not None
        else None
    )

    out: list[dict[str, Any]] = []
    for idx, (xyxy, cid_raw, conf_val) in enumerate(zip(boxes_xyxy, cls_ids, confs)):
        cname = str(res.names[int(cid_raw)]).lower()
        if cname in YOLOE_TABLE_PROMPTS:
            mapped_cid = DINING_TABLE_CLASS_ID
        elif cname in YOLOE_SEAT_PROMPTS:
            mapped_cid = CHAIR_CLASS_ID
        else:
            continue

        x1, y1 = float(xyxy[0]) / w, float(xyxy[1]) / h
        x2, y2 = float(xyxy[2]) / w, float(xyxy[3]) / h
        if masks_data is not None and idx < len(masks_data):
            m = masks_data[idx]
            ys, xs = np.where(m > 0.5)
            if len(xs) > 16 and len(ys) > 16:
                mh, mw = m.shape[:2]
                mx1, my1 = float(xs.min()) / mw, float(ys.min()) / mh
                mx2, my2 = float(xs.max() + 1) / mw, float(ys.max() + 1) / mh
                if (mx2 - mx1) * (my2 - my1) >= 0.004:
                    x1, y1, x2, y2 = mx1, my1, mx2, my2

        x1, y1 = min(1.0, max(0.0, x1)), min(1.0, max(0.0, y1))
        x2, y2 = min(1.0, max(0.0, x2)), min(1.0, max(0.0, y2))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if mapped_cid == DINING_TABLE_CLASS_ID and not (0.015 <= area <= 0.85):
            continue
        if mapped_cid == CHAIR_CLASS_ID and not (0.004 <= area <= 0.35):
            continue

        out.append(
            {
                "class_id": mapped_cid,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": float(conf_val),
                "source_label": cname,
            }
        )
    return out


def extract_snap_candidates_from_frame(
    frame_bgr: np.ndarray,
    x_norm: float,
    y_norm: float,
    fastsam_model: Any = None,
    yoloe_model: Any = None,
) -> list[dict[str, Any]]:
    """Extract FastSAM mask candidates & YOLOE semantic furniture boxes covering click (x_norm, y_norm)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return []

    candidates: list[dict[str, Any]] = []

    if yoloe_model is not None:
        for ye_box in run_yoloe_furniture_boxes(yoloe_model, frame_bgr, confidence=0.10):
            if (
                ye_box["x1"] - 0.015 <= x_norm <= ye_box["x2"] + 0.015
                and ye_box["y1"] - 0.015 <= y_norm <= ye_box["y2"] + 0.015
            ):
                area = max(0.0, ye_box["x2"] - ye_box["x1"]) * max(
                    0.0, ye_box["y2"] - ye_box["y1"]
                )
                candidates.append(
                    {
                        "x1": ye_box["x1"],
                        "y1": ye_box["y1"],
                        "x2": ye_box["x2"],
                        "y2": ye_box["y2"],
                        "area": area,
                        "confidence": ye_box["confidence"],
                        "kind": "table"
                        if ye_box["class_id"] == DINING_TABLE_CLASS_ID
                        else "seat",
                        "source_label": f"Magic Snap ({ye_box['source_label']})",
                        "provider": "yoloe",
                    }
                )

    if fastsam_model is not None:
        fs_res = fastsam_model.predict(
            frame_bgr,
            imgsz=640,
            conf=0.15,
            iou=0.70,
            retina_masks=True,
            verbose=False,
        )
        if fs_res and fs_res[0].masks is not None and fs_res[0].boxes is not None:
            masks = fs_res[0].masks.data.cpu().numpy()
            boxes = fs_res[0].boxes.xyxy.cpu().numpy()
            confs = fs_res[0].boxes.conf.cpu().numpy()
            mh, mw = masks.shape[1], masks.shape[2]
            px = min(mw - 1, max(0, int(round(x_norm * (mw - 1)))))
            py = min(mh - 1, max(0, int(round(y_norm * (mh - 1)))))
            y_lo, y_hi = max(0, py - 4), min(mh, py + 5)
            x_lo, x_hi = max(0, px - 4), min(mw, px + 5)

            for idx in range(len(masks)):
                patch = masks[idx, y_lo:y_hi, x_lo:x_hi]
                if not np.any(patch > 0.5):
                    continue
                bx1, by1, bx2, by2 = boxes[idx]
                nx1, ny1 = min(1.0, max(0.0, float(bx1) / w)), min(1.0, max(0.0, float(by1) / h))
                nx2, ny2 = min(1.0, max(0.0, float(bx2) / w)), min(1.0, max(0.0, float(by2) / h))
                bw, bh = max(1e-4, nx2 - nx1), max(1e-4, ny2 - ny1)
                area = bw * bh
                aspect = max(bw / bh, bh / bw)
                if not (0.004 <= area <= 0.65) or aspect > 8.0:
                    continue
                candidates.append(
                    {
                        "x1": nx1,
                        "y1": ny1,
                        "x2": nx2,
                        "y2": ny2,
                        "area": area,
                        "confidence": float(confs[idx]),
                        "kind": "mask",
                        "source_label": "Magic Snap (FastSAM)",
                        "provider": "fastsam",
                    }
                )

    return candidates
