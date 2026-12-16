"""Industrial Restaurant Auto-Detection: CLAHE+Gamma, yolo11s + yolo11s-pose, Seat Inference & Top-Down Clustering."""

from __future__ import annotations

import importlib.util
import math
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.schemas import AutoDetectedZoneOut, AutoDetectMode

PERSON_CLASS_ID = 0
BENCH_CLASS_ID = 13
CHAIR_CLASS_ID = 56
COUCH_CLASS_ID = 57
DINING_TABLE_CLASS_ID = 60
SEAT_OBJECT_CLASS_IDS = {CHAIR_CLASS_ID, COUCH_CLASS_ID, BENCH_CLASS_ID}

# COCO 17-Keypoint indices
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14

AUTODETECT_MODEL_NAME = "yolo11s.pt"
AUTODETECT_POSE_MODEL_NAME = "yolo11s-pose.pt"
YOLOE_MODEL_NAME = "yoloe-11s-seg.pt"
YOLOE_PE_CACHE_NAME = "yoloe_furniture_pe.pt"
FASTSAM_MODEL_NAME = "FastSAM-s.pt"
AUTODETECT_IMGSZ = 1280
AUTODETECT_IOU = 0.35
DEFAULT_AUTODETECT_CONF = 0.20

YOLOE_TABLE_PROMPTS = {"dining table", "wooden table", "office desk"}
YOLOE_SEAT_PROMPTS = {"chair", "office chair", "wooden chair", "stool", "bean bag"}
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

_FALLBACK_MODEL_LOCK = threading.Lock()
_FALLBACK_DETECT_MODEL: Any = None
_FALLBACK_POSE_MODEL: Any = None
_FALLBACK_YOLOE_MODEL: Any = None
_FALLBACK_FASTSAM_MODEL: Any = None


@dataclass
class FurnitureBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source_label: str = ""
    keypoints: Optional[list[list[float]]] = None  # [[nx, ny, conf], ...]

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.001, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.001, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


def enhance_low_light_clahe(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.5,
    gamma: float = 1.15,
) -> np.ndarray:
    """Apply LAB L-channel CLAHE (clipLimit=2.5) + gamma boost (1.15) for dark/tucked chairs."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    cl = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((cl, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    if gamma and abs(gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** inv_gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        enhanced = cv2.LUT(enhanced, lut)
    return enhanced


def _intersection_area(a: FurnitureBox, b: FurnitureBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _box_iou_and_containment(a: FurnitureBox, b: FurnitureBox) -> tuple[float, float]:
    """Return (IoU, intersection / min(area_a, area_b))."""
    inter = _intersection_area(a, b)
    if inter <= 0.0:
        return 0.0, 0.0
    union = a.area + b.area - inter
    iou = inter / max(1e-6, union)
    containment = inter / max(1e-6, min(a.area, b.area))
    return iou, containment


def suppress_overlapping_boxes(
    boxes: list[FurnitureBox],
    iou_thresh: float = 0.30,
    containment_thresh: float = 0.60,
) -> list[FurnitureBox]:
    """Suppress duplicate same-class detections when IoU > 0.30 or containment > 60%."""
    kept: list[FurnitureBox] = []
    ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            if existing.class_id != candidate.class_id:
                continue
            iou, containment = _box_iou_and_containment(existing, candidate)
            if iou > iou_thresh or containment > containment_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def _extract_sitting_hip_and_torso(
    person: FurnitureBox,
    sitting_hip_knee_ratio: float = 0.55,
    kp_conf_thresh: float = 0.25,
) -> Optional[tuple[float, float, float]]:
    """Return normalized (hip_x, hip_y, torso_h) if person pose indicates sitting, else None."""
    kps = person.keypoints
    if not kps or len(kps) <= RIGHT_KNEE:
        return None

    hips = [kps[idx] for idx in (LEFT_HIP, RIGHT_HIP) if float(kps[idx][2]) >= kp_conf_thresh]
    if not hips:
        return None

    hip_x = sum(float(p[0]) for p in hips) / len(hips)
    hip_y = sum(float(p[1]) for p in hips) / len(hips)

    shoulders = [
        kps[idx] for idx in (LEFT_SHOULDER, RIGHT_SHOULDER) if float(kps[idx][2]) >= kp_conf_thresh
    ]
    knees = [
        kps[idx] for idx in (LEFT_KNEE, RIGHT_KNEE) if float(kps[idx][2]) >= kp_conf_thresh
    ]

    shoulder_y = (
        sum(float(p[1]) for p in shoulders) / len(shoulders)
        if shoulders
        else (hip_y - person.height * 0.35)
    )
    torso_h = max(0.03, min(0.22, abs(hip_y - shoulder_y)))

    # Knees occluded under a table while shoulders + hips are visible -> seated
    if not knees:
        return (hip_x, hip_y, torso_h) if shoulders else None

    knee_y = sum(float(p[1]) for p in knees) / len(knees)
    hip_to_knee_dy = max(0.0, knee_y - hip_y)
    # Also accept compact seated forward-slanted thighs (low chairs / beanbags)
    if (hip_to_knee_dy / torso_h) <= max(sitting_hip_knee_ratio, 0.72) and (person.height / max(0.01, person.width)) < 2.2:
        return (hip_x, hip_y, torso_h)
    return None


def _extract_sitting_hip_center(
    person: FurnitureBox,
    sitting_hip_knee_ratio: float = 0.55,
    kp_conf_thresh: float = 0.25,
) -> Optional[tuple[float, float]]:
    res = _extract_sitting_hip_and_torso(person, sitting_hip_knee_ratio, kp_conf_thresh)
    return (res[0], res[1]) if res is not None else None


def _point_in_box(px: float, py: float, box: FurnitureBox, margin: float = 0.015) -> bool:
    return (
        (box.x1 - margin) <= px <= (box.x2 + margin)
        and (box.y1 - margin) <= py <= (box.y2 + margin)
    )


def synthesize_seats_from_poses(
    persons: list[FurnitureBox],
    chairs: list[FurnitureBox],
    sitting_hip_knee_ratio: float = 0.55,
) -> list[FurnitureBox]:
    """Synthesize tight seat boxes anchored by torso_h for seated guests hiding chairs."""
    inferred: list[FurnitureBox] = []
    for person in persons:
        res = _extract_sitting_hip_and_torso(person, sitting_hip_knee_ratio=sitting_hip_knee_ratio)
        if res is None:
            continue
        hip_x, hip_y, torso_h = res

        # Skip if an existing detected chair already covers this seated hip
        if any(_point_in_box(hip_x, hip_y, ch) for ch in chairs):
            continue

        # Size seat tightly from torso span so clipped or stretched person bboxes never bloat zones
        half_w = min(0.11, max(0.055, torso_h * 0.85, person.width * 0.34))
        half_h_up = min(0.10, max(0.045, torso_h * 0.55))
        half_h_dn = min(0.11, max(0.050, torso_h * 0.65))
        sx1 = max(0.0, hip_x - half_w)
        sy1 = max(0.0, hip_y - half_h_up)
        sx2 = min(1.0, hip_x + half_w)
        sy2 = min(1.0, hip_y + half_h_dn)

        inferred.append(
            FurnitureBox(
                class_id=CHAIR_CLASS_ID,
                x1=sx1,
                y1=sy1,
                x2=max(sx1 + 0.02, sx2),
                y2=max(sy1 + 0.02, sy2),
                confidence=person.confidence,
                source_label="inferred seated guest",
            )
        )
    return inferred


def _person_hip_torso_footprint(person: FurnitureBox) -> FurnitureBox:
    """Extract tight seated hip/cushion footprint from a full person bounding box."""
    hx1 = person.x1 + person.width * 0.16
    hx2 = person.x2 - person.width * 0.16
    hy1 = person.y1 + person.height * 0.44
    hy2 = min(person.y2, person.y1 + person.height * 0.78)
    return FurnitureBox(
        class_id=PERSON_CLASS_ID,
        x1=hx1,
        y1=hy1,
        x2=max(hx1 + 0.01, hx2),
        y2=max(hy1 + 0.01, hy2),
        confidence=person.confidence,
    )


def align_chairs_with_seated_persons(
    chairs: list[FurnitureBox],
    persons: list[FurnitureBox],
    sitting_hip_knee_ratio: float = 0.55,
) -> list[tuple[FurnitureBox, str]]:
    """Expand detected chair boxes to cover confirmed seated person hip/cushion footprint."""
    aligned: list[tuple[FurnitureBox, str]] = []
    for chair in chairs:
        if chair.source_label == "inferred seated guest":
            aligned.append((chair, "inferred seated guest"))
            continue

        matched_person: Optional[FurnitureBox] = None
        best_overlap = 0.0
        for person in persons:
            # Never inflate a chair box around a standing passerby or waiter
            if person.keypoints and _extract_sitting_hip_center(person, sitting_hip_knee_ratio) is None:
                continue
            inter_full = _intersection_area(chair, person)
            if inter_full <= 0.0:
                continue
            torso = _person_hip_torso_footprint(person)
            inter_torso = _intersection_area(chair, torso)
            overlap_score = max(inter_full / chair.area, inter_torso / chair.area)
            if overlap_score >= 0.12 and overlap_score > best_overlap:
                best_overlap = overlap_score
                matched_person = torso

        if matched_person is not None:
            merged = FurnitureBox(
                class_id=chair.class_id,
                x1=min(chair.x1, matched_person.x1),
                y1=min(chair.y1, matched_person.y1),
                x2=max(chair.x2, matched_person.x2),
                y2=max(chair.y2, matched_person.y2),
                confidence=chair.confidence,
            )
            aligned.append((merged, "chair + seated hip"))
        else:
            aligned.append((chair, "chair"))
    return aligned


def _box_edge_distance(a: FurnitureBox, b: FurnitureBox) -> float:
    """Normalized Euclidean distance between two axis-aligned boxes (0.0 if overlapping)."""
    dx = max(0.0, a.x1 - b.x2, b.x1 - a.x2)
    dy = max(0.0, a.y1 - b.y2, b.y1 - a.y2)
    return math.hypot(dx, dy)


def _expand_and_clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    padding_ratio: float,
) -> list[list[float]]:
    """Expand bounding box outward around its centroid by padding_ratio and return 4 polygon points."""
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half_w = (x2 - x1) * 0.5 * (1.0 + padding_ratio)
    half_h = (y2 - y1) * 0.5 * (1.0 + padding_ratio)

    nx1 = round(min(1.0, max(0.0, cx - half_w)), 4)
    ny1 = round(min(1.0, max(0.0, cy - half_h)), 4)
    nx2 = round(min(1.0, max(0.0, cx + half_w)), 4)
    ny2 = round(min(1.0, max(0.0, cy + half_h)), 4)

    return [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]]


def _sort_zones_reading_order(
    items: list[tuple[float, float, AutoDetectedZoneOut]],
) -> list[AutoDetectedZoneOut]:
    """Sort zones top-to-bottom (row-bucketed) then left-to-right."""
    items.sort(key=lambda item: (round(item[1] * 5.0), item[0]))
    return [item[2] for item in items]


def _merge_person_and_pose_detections(raw_boxes: list[dict[str, Any]]) -> list[FurnitureBox]:
    """Merge yolo11s person boxes with yolo11s-pose boxes/keypoints so each person keeps keypoints."""
    furniture_and_det_persons: list[FurnitureBox] = []
    pose_persons: list[FurnitureBox] = []

    for item in raw_boxes:
        raw_cid = int(item["class_id"])
        if raw_cid not in (SEAT_OBJECT_CLASS_IDS | {PERSON_CLASS_ID, DINING_TABLE_CLASS_ID}):
            continue
        # Normalize chairs, benches, and compact beanbags/couches into unified CHAIR_CLASS_ID seats
        cid = CHAIR_CLASS_ID if raw_cid in SEAT_OBJECT_CLASS_IDS else raw_cid
        kps = item.get("keypoints")
        x1 = min(1.0, max(0.0, float(item["x1"])))
        y1 = min(1.0, max(0.0, float(item["y1"])))
        x2 = min(1.0, max(0.0, float(item["x2"])))
        y2 = min(1.0, max(0.0, float(item["y2"])))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        # Drop giant room-wide false chair/couch boxes
        if cid == CHAIR_CLASS_ID and area > 0.35:
            continue
        default_src = (
            "couch/beanbag"
            if raw_cid == COUCH_CLASS_ID
            else ("bench" if raw_cid == BENCH_CLASS_ID else "")
        )
        src_lbl = str(item.get("source_label") or default_src)
        box = FurnitureBox(
            class_id=cid,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=float(item.get("confidence", DEFAULT_AUTODETECT_CONF)),
            source_label=src_lbl,
            keypoints=kps,
        )
        if cid == PERSON_CLASS_ID and kps:
            pose_persons.append(box)
        else:
            furniture_and_det_persons.append(box)

    # Prefer pose_persons when matching det_persons overlap, preserving keypoints
    det_persons = [b for b in furniture_and_det_persons if b.class_id == PERSON_CLASS_ID]
    non_persons = [b for b in furniture_and_det_persons if b.class_id != PERSON_CLASS_ID]

    merged_persons = list(pose_persons)
    for dp in det_persons:
        matched = False
        for pp in pose_persons:
            iou, _ = _box_iou_and_containment(dp, pp)
            if iou > 0.35:
                matched = True
                break
        if not matched:
            merged_persons.append(dp)

    return non_persons + merged_persons


def cluster_furniture_to_zones(
    raw_boxes: list[dict[str, Any]],
    mode: AutoDetectMode,
    zone_padding_ratio: float = 0.15,
    sitting_hip_knee_ratio: float = 0.55,
) -> tuple[list[AutoDetectedZoneOut], int, int]:
    """Suppress duplicates, infer hidden seats from seated poses, and cluster into draft zones."""
    parsed_boxes = _merge_person_and_pose_detections(raw_boxes)

    # 1. Strict post-processing NMS + containment suppression (>0.30 IoU or >60% containment)
    clean_boxes = suppress_overlapping_boxes(
        parsed_boxes, iou_thresh=0.30, containment_thresh=0.60
    )

    tables = [b for b in clean_boxes if b.class_id == DINING_TABLE_CLASS_ID]
    chairs = [b for b in clean_boxes if b.class_id == CHAIR_CLASS_ID]
    persons = [b for b in clean_boxes if b.class_id == PERSON_CLASS_ID]

    # 2. Synthesize seat boxes for seated guests whose chair was completely hidden
    inferred_seats = synthesize_seats_from_poses(
        persons=persons,
        chairs=chairs,
        sitting_hip_knee_ratio=sitting_hip_knee_ratio,
    )
    all_seats = suppress_overlapping_boxes(
        chairs + inferred_seats, iou_thresh=0.30, containment_thresh=0.60
    )

    if mode == "individual_chairs":
        aligned_seats = align_chairs_with_seated_persons(
            all_seats, persons, sitting_hip_knee_ratio=sitting_hip_knee_ratio
        )
        sortable: list[tuple[float, float, AutoDetectedZoneOut]] = []
        # Save tight un-inflated chair polygons (runtime zone_padding_ratio expands them dynamically)
        saved_padding = 0.0
        for ch, src_label in aligned_seats:
            pts = _expand_and_clamp_box(ch.x1, ch.y1, ch.x2, ch.y2, saved_padding)
            zone = AutoDetectedZoneOut(
                temp_id=uuid.uuid4().hex[:10],
                name="",
                zone_type="table",
                points=pts,
                source_class=src_label,
                chair_count=1,
                confidence=round(ch.confidence, 3),
            )
            sortable.append((ch.cx, ch.cy, zone))

        ordered = _sort_zones_reading_order(sortable)
        for idx, z in enumerate(ordered, start=1):
            z.name = f"Seat {idx}"
        return ordered, len(tables), len(all_seats)

    # Mode: "group_by_table"
    assigned_seat_indices: set[int] = set()
    table_groups: list[tuple[FurnitureBox, list[FurnitureBox]]] = [(tbl, []) for tbl in tables]

    for s_idx, seat in enumerate(all_seats):
        best_tbl_idx: Optional[int] = None
        best_dist = 999.0
        for tbl_idx, (tbl, _) in enumerate(table_groups):
            reach = max(0.10, max(tbl.width, tbl.height) * 0.55)
            dist = _box_edge_distance(tbl, seat)
            if dist <= reach and dist < best_dist:
                best_dist = dist
                best_tbl_idx = tbl_idx
        if best_tbl_idx is not None:
            table_groups[best_tbl_idx][1].append(seat)
            assigned_seat_indices.add(s_idx)

    sortable_tables: list[tuple[float, float, AutoDetectedZoneOut]] = []

    for tbl, grouped_seats in table_groups:
        # Directly detected physical tables keep their tight exact rectangle (zero bloat over aisles/chairs)
        if tbl.area >= 0.025 or not grouped_seats:
            mx1, my1, mx2, my2 = tbl.x1, tbl.y1, tbl.x2, tbl.y2
            pts = _expand_and_clamp_box(mx1, my1, mx2, my2, 0.0)
            avg_conf = tbl.confidence
        else:
            all_boxes = [tbl, *grouped_seats]
            mx1 = min(b.x1 for b in all_boxes)
            my1 = min(b.y1 for b in all_boxes)
            mx2 = max(b.x2 for b in all_boxes)
            my2 = max(b.y2 for b in all_boxes)
            pts = _expand_and_clamp_box(mx1, my1, mx2, my2, zone_padding_ratio)
            avg_conf = sum(b.confidence for b in all_boxes) / len(all_boxes)
        cx = (mx1 + mx2) * 0.5
        cy = (my1 + my2) * 0.5
        sortable_tables.append(
            (
                cx,
                cy,
                AutoDetectedZoneOut(
                    temp_id=uuid.uuid4().hex[:10],
                    name="",
                    zone_type="table",
                    points=pts,
                    source_class=tbl.source_label or "dining table",
                    chair_count=len(grouped_seats),
                    confidence=round(avg_conf, 3),
                ),
            )
        )

    # Top-Down Table Inference: cluster facing unassigned chairs/inferred seats within max(0.18, 1.8 * max_dim)
    unassigned = [all_seats[i] for i in range(len(all_seats)) if i not in assigned_seat_indices]
    visited = [False] * len(unassigned)

    for i in range(len(unassigned)):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        cluster: list[FurnitureBox] = []
        while queue:
            curr_idx = queue.pop()
            curr = unassigned[curr_idx]
            cluster.append(curr)
            for j in range(len(unassigned)):
                if visited[j]:
                    continue
                other = unassigned[j]
                prox = max(0.18, max(curr.width, curr.height, other.width, other.height) * 1.8)
                if _box_edge_distance(curr, other) <= prox:
                    visited[j] = True
                    queue.append(j)

        mx1 = min(b.x1 for b in cluster)
        my1 = min(b.y1 for b in cluster)
        mx2 = max(b.x2 for b in cluster)
        my2 = max(b.y2 for b in cluster)

        # Ensure inferred multi-seat table box also spans generous inner table surface for dishware
        if len(cluster) >= 2:
            span_w = mx2 - mx1
            span_h = my2 - my1
            min_inner = max(0.10, max(b.width for b in cluster) * 1.2)
            if span_w < min_inner:
                pad_w = (min_inner - span_w) * 0.5
                mx1 = max(0.0, mx1 - pad_w)
                mx2 = min(1.0, mx2 + pad_w)
            if span_h < min_inner:
                pad_h = (min_inner - span_h) * 0.5
                my1 = max(0.0, my1 - pad_h)
                my2 = min(1.0, my2 + pad_h)

        pts = _expand_and_clamp_box(mx1, my1, mx2, my2, zone_padding_ratio)
        avg_conf = sum(b.confidence for b in cluster) / len(cluster)
        cx = (mx1 + mx2) * 0.5
        cy = (my1 + my2) * 0.5
        has_inferred = any(b.source_label == "inferred seated guest" for b in cluster)
        src_desc = "inferred table (seated + chairs)" if has_inferred else "inferred table (chair cluster)"
        sortable_tables.append(
            (
                cx,
                cy,
                AutoDetectedZoneOut(
                    temp_id=uuid.uuid4().hex[:10],
                    name="",
                    zone_type="table",
                    points=pts,
                    source_class=src_desc,
                    chair_count=len(cluster),
                    confidence=round(avg_conf, 3),
                ),
            )
        )

    ordered_tables = _sort_zones_reading_order(sortable_tables)
    for idx, z in enumerate(ordered_tables, start=1):
        z.name = f"Table {idx}"
    return ordered_tables, len(tables), len(all_seats)


def _resolve_model_ref(filename: str) -> str:
    candidates = [
        Path("./models") / filename,
        Path("../models") / filename,
        Path("../vision-engine/models") / filename,
        Path(__file__).resolve().parents[2] / "vision-engine" / "models" / filename,
    ]
    return next((str(p) for p in candidates if p.exists()), filename)


def _load_furniture_vision():
    repo_root = Path(__file__).resolve().parents[2]
    fv_path = repo_root / "vision-engine" / "app" / "furniture_vision.py"
    spec = importlib.util.spec_from_file_location("vision_furniture_vision", str(fv_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot locate furniture_vision at {fv_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_cached_yoloe_model() -> Any:
    """Load YOLOE-11s-seg with cached ~20KB text embeddings via shared vision helper."""
    fv = _load_furniture_vision()
    models_dir = Path(_resolve_model_ref(YOLOE_MODEL_NAME)).parent
    if not models_dir.exists() or str(models_dir) == ".":
        models_dir = Path(__file__).resolve().parents[2] / "vision-engine" / "models"
    return fv.load_cached_yoloe_model(models_dir)


def run_yoloe_furniture_boxes(
    yoloe_model: Any,
    frame_bgr: np.ndarray,
    confidence: float = 0.14,
    iou: float = AUTODETECT_IOU,
    imgsz: int = AUTODETECT_IMGSZ,
) -> list[dict[str, Any]]:
    return _load_furniture_vision().run_yoloe_furniture_boxes(
        yoloe_model, frame_bgr, confidence=confidence, iou=iou, imgsz=imgsz
    )


def extract_snap_candidates_from_frame(
    frame_bgr: np.ndarray,
    x_norm: float,
    y_norm: float,
    fastsam_model: Any = None,
    yoloe_model: Any = None,
) -> list[dict[str, Any]]:
    return _load_furniture_vision().extract_snap_candidates_from_frame(
        frame_bgr, x_norm, y_norm, fastsam_model=fastsam_model, yoloe_model=yoloe_model
    )


def _get_fallback_models() -> tuple[Any, Any, Any, Any]:
    """Lazy-load PyTorch yolo11s, yolo11s-pose, YOLOE, and FastSAM when Vision Engine is offline."""
    global _FALLBACK_DETECT_MODEL, _FALLBACK_POSE_MODEL, _FALLBACK_YOLOE_MODEL, _FALLBACK_FASTSAM_MODEL
    with _FALLBACK_MODEL_LOCK:
        from ultralytics import FastSAM, YOLO

        if _FALLBACK_DETECT_MODEL is None:
            _FALLBACK_DETECT_MODEL = YOLO(_resolve_model_ref(AUTODETECT_MODEL_NAME), task="detect")
        if _FALLBACK_POSE_MODEL is None:
            _FALLBACK_POSE_MODEL = YOLO(_resolve_model_ref(AUTODETECT_POSE_MODEL_NAME), task="pose")
        if _FALLBACK_YOLOE_MODEL is None:
            try:
                _FALLBACK_YOLOE_MODEL = load_cached_yoloe_model()
            except Exception:
                _FALLBACK_YOLOE_MODEL = None
        if _FALLBACK_FASTSAM_MODEL is None:
            try:
                _FALLBACK_FASTSAM_MODEL = FastSAM(_resolve_model_ref(FASTSAM_MODEL_NAME))
            except Exception:
                _FALLBACK_FASTSAM_MODEL = None
        return _FALLBACK_DETECT_MODEL, _FALLBACK_POSE_MODEL, _FALLBACK_YOLOE_MODEL, _FALLBACK_FASTSAM_MODEL


def detect_furniture_from_jpeg_bytes(
    jpeg_bytes: bytes,
    confidence: float = DEFAULT_AUTODETECT_CONF,
    imgsz: int = AUTODETECT_IMGSZ,
    iou: float = AUTODETECT_IOU,
) -> list[dict[str, Any]]:
    """Decode JPEG in RAM, apply CLAHE+gamma, and fuse PyTorch yolo11s + YOLOE + yolo11s-pose (rect=True)."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return []
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return []

    enhanced = enhance_low_light_clahe(frame, clip_limit=2.5, gamma=1.15)
    det_model, pose_model, yoloe_model, _ = _get_fallback_models()

    # 2-Pass Original + CLAHE fusion with rect=True preserves widescreen aspect & boosts dark chairs
    seat_conf = min(confidence, 0.16)
    target_classes = [PERSON_CLASS_ID, BENCH_CLASS_ID, CHAIR_CLASS_ID, COUCH_CLASS_ID, DINING_TABLE_CLASS_ID]
    det_orig = det_model.predict(
        frame,
        imgsz=imgsz,
        conf=seat_conf,
        iou=iou,
        classes=target_classes,
        rect=True,
        verbose=False,
    )
    det_enh = det_model.predict(
        enhanced,
        imgsz=imgsz,
        conf=seat_conf,
        iou=iou,
        classes=target_classes,
        rect=True,
        verbose=False,
    )
    pose_results = pose_model.predict(
        enhanced,
        imgsz=imgsz,
        conf=confidence,
        iou=iou,
        rect=True,
        verbose=False,
    )

    out: list[dict[str, Any]] = []
    if yoloe_model is not None:
        out.extend(run_yoloe_furniture_boxes(yoloe_model, frame, confidence=confidence, iou=iou, imgsz=imgsz))
        out.extend(run_yoloe_furniture_boxes(yoloe_model, enhanced, confidence=confidence, iou=iou, imgsz=imgsz))

    for det_results in (det_orig, det_enh):
        if det_results and det_results[0].boxes is not None and len(det_results[0].boxes) > 0:
            boxes_xyxy = det_results[0].boxes.xyxy.cpu().numpy()
            classes = det_results[0].boxes.cls.cpu().numpy()
            confs = det_results[0].boxes.conf.cpu().numpy()
            for xyxy, cls_id, conf_val in zip(boxes_xyxy, classes, confs):
                cid = int(cls_id)
                if cid in {PERSON_CLASS_ID, DINING_TABLE_CLASS_ID} and float(conf_val) < confidence:
                    continue
                out.append(
                    {
                        "class_id": cid,
                        "x1": float(xyxy[0]) / w,
                        "y1": float(xyxy[1]) / h,
                        "x2": float(xyxy[2]) / w,
                        "y2": float(xyxy[3]) / h,
                        "confidence": float(conf_val),
                    }
                )

    if pose_results and pose_results[0].boxes is not None and len(pose_results[0].boxes) > 0:
        p_boxes = pose_results[0].boxes.xyxy.cpu().numpy()
        p_confs = pose_results[0].boxes.conf.cpu().numpy()
        p_kps = (
            pose_results[0].keypoints.data.cpu().numpy()
            if pose_results[0].keypoints is not None and pose_results[0].keypoints.data is not None
            else None
        )
        for idx, (xyxy, conf_val) in enumerate(zip(p_boxes, p_confs)):
            kps_norm = None
            if p_kps is not None and idx < len(p_kps):
                kps_norm = [
                    [float(kp[0]) / w, float(kp[1]) / h, float(kp[2])]
                    for kp in p_kps[idx]
                ]
            out.append(
                {
                    "class_id": PERSON_CLASS_ID,
                    "x1": float(xyxy[0]) / w,
                    "y1": float(xyxy[1]) / h,
                    "x2": float(xyxy[2]) / w,
                    "y2": float(xyxy[3]) / h,
                    "confidence": float(conf_val),
                    "keypoints": kps_norm,
                }
            )
    return out





def select_best_snap_candidate(
    candidates: list[dict[str, Any]],
    x_norm: float,
    y_norm: float,
    mode: AutoDetectMode = "group_by_table",
) -> AutoDetectedZoneOut:
    """Choose the best segmented table/chair rectangle around (x_norm, y_norm), with smart default fallback."""
    chosen: Optional[dict[str, Any]] = None

    if mode == "group_by_table":
        ye_tables = [c for c in candidates if c.get("provider") == "yoloe" and c.get("kind") == "table"]
        if ye_tables:
            # Prefer physical desk/table box over tiny accessories sitting on top
            chosen = max(ye_tables, key=lambda c: float(c.get("area", 0.0)))
        else:
            table_masks = [
                c
                for c in candidates
                if c.get("provider") == "fastsam" and 0.035 <= float(c.get("area", 0.0)) <= 0.60
            ]
            if table_masks:
                chosen = min(table_masks, key=lambda c: float(c.get("area", 1.0)))
            else:
                any_valid = [c for c in candidates if float(c.get("area", 0.0)) >= 0.008]
                if any_valid:
                    chosen = max(any_valid, key=lambda c: float(c.get("confidence", 0.0)))
    else:
        ye_seats = [
            c
            for c in candidates
            if c.get("provider") == "yoloe" and c.get("kind") == "seat" and float(c.get("area", 0.0)) <= 0.30
        ]
        if ye_seats:
            chosen = max(ye_seats, key=lambda c: float(c.get("confidence", 0.0)))
        else:
            chair_masks = [
                c
                for c in candidates
                if c.get("provider") == "fastsam" and 0.006 <= float(c.get("area", 0.0)) <= 0.22
            ]
            if chair_masks:
                # Prefer realistic seat-sized masks (0.012..0.16) centered near the user click
                preferred = [c for c in chair_masks if 0.012 <= float(c.get("area", 0.0)) <= 0.16]
                pool = preferred or chair_masks
                chosen = min(
                    pool,
                    key=lambda c: math.hypot(
                        (float(c["x1"]) + float(c["x2"])) * 0.5 - x_norm,
                        (float(c["y1"]) + float(c["y2"])) * 0.5 - y_norm,
                    ),
                )

    if chosen is not None:
        pts = _expand_and_clamp_box(
            float(chosen["x1"]),
            float(chosen["y1"]),
            float(chosen["x2"]),
            float(chosen["y2"]),
            0.0,
        )
        src_lbl = str(chosen.get("source_label") or "Magic Snap")
        conf = float(chosen.get("confidence", 0.5))
    else:
        half_w = 0.11 if mode == "group_by_table" else 0.065
        half_h = 0.12 if mode == "group_by_table" else 0.085
        pts = _expand_and_clamp_box(
            max(0.0, x_norm - half_w),
            max(0.0, y_norm - half_h),
            min(1.0, x_norm + half_w),
            min(1.0, y_norm + half_h),
            0.0,
        )
        src_lbl = "Magic Snap (smart box)"
        conf = 0.35

    prefix = "Seat" if mode == "individual_chairs" else "Table"
    return AutoDetectedZoneOut(
        temp_id=f"snap-{uuid.uuid4().hex[:8]}",
        name=prefix,
        zone_type="table",
        points=pts,
        source_class=src_lbl,
        chair_count=1 if mode == "individual_chairs" else 0,
        confidence=round(conf, 3),
    )


def magic_snap_from_jpeg_bytes(
    jpeg_bytes: bytes,
    x_norm: float,
    y_norm: float,
    mode: AutoDetectMode = "group_by_table",
) -> AutoDetectedZoneOut:
    """Offline fallback for Magic Snap using FastSAM + YOLOE on a JPEG RAM frame."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return select_best_snap_candidate([], x_norm, y_norm, mode=mode)
    _, _, yoloe_model, fastsam_model = _get_fallback_models()
    candidates = extract_snap_candidates_from_frame(
        frame, x_norm, y_norm, fastsam_model=fastsam_model, yoloe_model=yoloe_model
    )
    return select_best_snap_candidate(candidates, x_norm, y_norm, mode=mode)
