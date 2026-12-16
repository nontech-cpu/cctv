"""Tests for industrial auto-detection: pose seat inference, top-down tables, CLAHE+gamma, NMS, and batch save."""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
os.environ["DATABASE_URL"] = "sqlite:///./test_cctv_autodetect.db"

from app.auto_detect import (  # noqa: E402
    BENCH_CLASS_ID,
    CHAIR_CLASS_ID,
    COUCH_CLASS_ID,
    DINING_TABLE_CLASS_ID,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    PERSON_CLASS_ID,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    FurnitureBox,
    cluster_furniture_to_zones,
    enhance_low_light_clahe,
    select_best_snap_candidate,
    suppress_overlapping_boxes,
)
from app.database import Base, engine, init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    init_db()
    yield
    Base.metadata.drop_all(bind=engine)


def _make_norm_kps(cx: float, shoulder_y: float, hip_y: float, knee_y: float, knee_conf: float = 0.9) -> list[list[float]]:
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps[LEFT_SHOULDER] = [cx - 0.03, shoulder_y, 0.95]
    kps[RIGHT_SHOULDER] = [cx + 0.03, shoulder_y, 0.95]
    kps[LEFT_HIP] = [cx - 0.02, hip_y, 0.95]
    kps[RIGHT_HIP] = [cx + 0.02, hip_y, 0.95]
    kps[LEFT_KNEE] = [cx - 0.02, knee_y, knee_conf]
    kps[RIGHT_KNEE] = [cx + 0.02, knee_y, knee_conf]
    return kps


def test_duplicate_nms_and_containment_suppression():
    boxes = [
        FurnitureBox(CHAIR_CLASS_ID, 0.10, 0.20, 0.25, 0.40, 0.82),
        FurnitureBox(CHAIR_CLASS_ID, 0.12, 0.22, 0.26, 0.41, 0.41),  # Duplicate IoU > 0.30
        FurnitureBox(CHAIR_CLASS_ID, 0.13, 0.25, 0.20, 0.35, 0.35),  # >60% contained
        FurnitureBox(CHAIR_CLASS_ID, 0.40, 0.20, 0.55, 0.40, 0.70),  # Separate chair
        FurnitureBox(DINING_TABLE_CLASS_ID, 0.08, 0.18, 0.35, 0.48, 0.75),  # Cross-class table kept
    ]
    kept = suppress_overlapping_boxes(boxes, iou_thresh=0.30, containment_thresh=0.60)
    kept_chairs = [b for b in kept if b.class_id == CHAIR_CLASS_ID]
    kept_tables = [b for b in kept if b.class_id == DINING_TABLE_CLASS_ID]
    assert len(kept_chairs) == 2
    assert kept_chairs[0].confidence == 0.82
    assert kept_chairs[1].confidence == 0.70
    assert len(kept_tables) == 1


def test_clahe_and_gamma_low_light_enhancement():
    dark = np.full((120, 160, 3), 12, dtype=np.uint8)
    dark[30:90, 40:110] = 28
    enhanced = enhance_low_light_clahe(dark, clip_limit=2.5, gamma=1.15)

    assert enhanced.shape == dark.shape
    assert enhanced.dtype == np.uint8

    dark_l = cv2.cvtColor(dark, cv2.COLOR_BGR2LAB)[:, :, 0]
    enh_l = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)[:, :, 0]
    assert float(enh_l.mean()) > float(dark_l.mean())
    assert float(enh_l.std()) > float(dark_l.std())


def test_seated_person_hiding_chair_generates_inferred_seat():
    # Healthy/larger guest completely hides the chair underneath (NO class 56 chair detected!)
    # Sitting pose: shoulder_y=0.22, hip_y=0.34, knee_y=0.36 -> ratio = 0.02/0.12 = 0.167 <= 0.55
    seated_kps = _make_norm_kps(cx=0.30, shoulder_y=0.22, hip_y=0.34, knee_y=0.36)
    # Standing walker on the right (shoulder_y=0.20, hip_y=0.32, knee_y=0.45 -> ratio=1.08 > 0.55)
    standing_kps = _make_norm_kps(cx=0.75, shoulder_y=0.20, hip_y=0.32, knee_y=0.45)

    raw_boxes = [
        {"class_id": PERSON_CLASS_ID, "x1": 0.22, "y1": 0.16, "x2": 0.38, "y2": 0.48, "confidence": 0.90, "keypoints": seated_kps},
        {"class_id": PERSON_CLASS_ID, "x1": 0.70, "y1": 0.14, "x2": 0.80, "y2": 0.55, "confidence": 0.88, "keypoints": standing_kps},
    ]

    seats, tbl_cnt, seat_cnt = cluster_furniture_to_zones(
        raw_boxes, mode="individual_chairs", zone_padding_ratio=0.15, sitting_hip_knee_ratio=0.55
    )
    assert tbl_cnt == 0
    assert seat_cnt == 1  # Seated guest generated Seat 1; standing walker ignored!
    assert len(seats) == 1
    assert seats[0].name == "Seat 1"
    assert seats[0].source_class == "inferred seated guest"
    xs = [p[0] for p in seats[0].points]
    ys = [p[1] for p in seats[0].points]
    # Covers hip center (0.30, 0.34)
    assert min(xs) < 0.30 < max(xs)
    assert min(ys) < 0.34 < max(ys)


def test_top_down_facing_chairs_with_occluded_table_cluster_together():
    # No class 60 dining table detected (covered with menus/laptops/plates),
    # 1 detected empty chair + 1 seated person hiding chair facing each other across the table
    seated_kps = _make_norm_kps(cx=0.46, shoulder_y=0.25, hip_y=0.34, knee_y=0.35, knee_conf=0.1)  # knees occluded under table
    raw_boxes = [
        {"class_id": CHAIR_CLASS_ID, "x1": 0.22, "y1": 0.28, "x2": 0.30, "y2": 0.40, "confidence": 0.42},
        {"class_id": PERSON_CLASS_ID, "x1": 0.40, "y1": 0.20, "x2": 0.52, "y2": 0.44, "confidence": 0.85, "keypoints": seated_kps},
    ]

    tables, tbl_cnt, seat_cnt = cluster_furniture_to_zones(
        raw_boxes, mode="group_by_table", zone_padding_ratio=0.15, sitting_hip_knee_ratio=0.55
    )
    assert tbl_cnt == 0
    assert seat_cnt == 2
    assert len(tables) == 1
    assert tables[0].name == "Table 1"
    assert tables[0].chair_count == 2
    assert "inferred table" in tables[0].source_class
    # Polygon spans across both the left chair (0.22) and right seated guest (0.52), covering the table center (0.36)
    xs = [p[0] for p in tables[0].points]
    assert min(xs) <= 0.22
    assert max(xs) >= 0.50


def test_auto_detect_endpoint_and_batch_save():
    sample_boxes = [
        {"class_id": DINING_TABLE_CLASS_ID, "x1": 0.20, "y1": 0.20, "x2": 0.40, "y2": 0.45, "confidence": 0.65},
        {"class_id": CHAIR_CLASS_ID, "x1": 0.14, "y1": 0.25, "x2": 0.21, "y2": 0.40, "confidence": 0.33},
    ]

    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()
        cam_id = cams[0]["id"]

        with patch("app.main.ws_manager.request_furniture_boxes", new=AsyncMock(return_value=sample_boxes)):
            resp = client.post(
                f"/api/cameras/{cam_id}/auto-detect",
                json={"mode": "group_by_table"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["confidence"] == 0.20
            assert data["zone_padding_ratio"] == 0.10
            assert len(data["zones"]) == 1
            assert data["zones"][0]["name"] == "Table 1"

        renamed_payload = {
            "zones": [
                {
                    "camera_id": cam_id,
                    "name": "VIP Table",
                    "zone_type": "table",
                    "points": data["zones"][0]["points"],
                }
            ]
        }
        batch_resp = client.post("/api/zones/batch", json=renamed_payload)
        assert batch_resp.status_code == 201
        saved = batch_resp.json()
        assert len(saved) == 1
        assert saved[0]["name"] == "VIP Table"


def test_beanbag_couch_recovery_giant_filter_and_tight_no_double_pad():
    # Small beanbag/armchair (class 57) + giant room-wide false chair (area=0.49 > 0.35 -> dropped) + bench (class 13)
    raw_boxes = [
        {"class_id": COUCH_CLASS_ID, "x1": 0.15, "y1": 0.10, "x2": 0.32, "y2": 0.29, "confidence": 0.30},
        {"class_id": CHAIR_CLASS_ID, "x1": 0.10, "y1": 0.10, "x2": 0.80, "y2": 0.80, "confidence": 0.45},
        {"class_id": BENCH_CLASS_ID, "x1": 0.55, "y1": 0.40, "x2": 0.70, "y2": 0.58, "confidence": 0.25},
    ]

    seats, _, seat_cnt = cluster_furniture_to_zones(
        raw_boxes, mode="individual_chairs", zone_padding_ratio=0.15
    )
    assert seat_cnt == 2
    assert len(seats) == 2
    # Saved polygon stays strictly tight on the detected bounds (no double-padding in individual_chairs mode!)
    xs0 = [p[0] for p in seats[0].points]
    ys0 = [p[1] for p in seats[0].points]
    assert round(min(xs0), 4) == 0.15
    assert round(max(xs0), 4) == 0.32
    assert round(min(ys0), 4) == 0.10
    assert round(max(ys0), 4) == 0.29


def test_direct_table_keeps_tight_exact_bounds():
    # Direct office desk/dining table should stay tight on its physical bounds instead of bloating over far chairs
    raw_boxes = [
        {
            "class_id": DINING_TABLE_CLASS_ID,
            "x1": 0.45,
            "y1": 0.22,
            "x2": 0.78,
            "y2": 0.80,
            "confidence": 0.45,
            "source_label": "office desk",
        },
        {"class_id": CHAIR_CLASS_ID, "x1": 0.22, "y1": 0.30, "x2": 0.36, "y2": 0.75, "confidence": 0.47},
        {"class_id": CHAIR_CLASS_ID, "x1": 0.76, "y1": 0.38, "x2": 0.86, "y2": 0.90, "confidence": 0.41},
    ]
    tables, tbl_cnt, seat_cnt = cluster_furniture_to_zones(
        raw_boxes, mode="group_by_table", zone_padding_ratio=0.15
    )
    assert tbl_cnt == 1
    assert seat_cnt == 2
    assert len(tables) == 1
    assert tables[0].source_class == "office desk"
    assert tables[0].chair_count == 2
    xs = [p[0] for p in tables[0].points]
    ys = [p[1] for p in tables[0].points]
    assert round(min(xs), 4) == 0.45
    assert round(max(xs), 4) == 0.78
    assert round(min(ys), 4) == 0.22
    assert round(max(ys), 4) == 0.80


def test_magic_snap_candidate_selection_and_endpoint():
    # Laptop mask inside table vs full YOLOE office desk: group_by_table must prefer the desk box
    candidates = [
        {
            "x1": 0.54,
            "y1": 0.41,
            "x2": 0.62,
            "y2": 0.59,
            "area": 0.014,
            "confidence": 0.36,
            "kind": "mask",
            "source_label": "Magic Snap (FastSAM)",
            "provider": "fastsam",
        },
        {
            "x1": 0.46,
            "y1": 0.24,
            "x2": 0.78,
            "y2": 0.80,
            "area": 0.179,
            "confidence": 0.28,
            "kind": "table",
            "source_label": "Magic Snap (office desk)",
            "provider": "yoloe",
        },
    ]
    snapped_table = select_best_snap_candidate(candidates, 0.58, 0.48, mode="group_by_table")
    assert snapped_table.source_class == "Magic Snap (office desk)"
    assert snapped_table.points[0] == [0.46, 0.24]

    # Individual seat click prefers FastSAM seat-sized mask when no YOLOE seat matches
    seat_candidates = [
        {
            "x1": 0.56,
            "y1": 0.84,
            "x2": 0.71,
            "y2": 0.94,
            "area": 0.015,
            "confidence": 0.51,
            "kind": "mask",
            "source_label": "Magic Snap (FastSAM)",
            "provider": "fastsam",
        }
    ]
    snapped_seat = select_best_snap_candidate(seat_candidates, 0.58, 0.90, mode="individual_chairs")
    assert snapped_seat.source_class == "Magic Snap (FastSAM)"
    assert snapped_seat.points[0] == [0.56, 0.84]

    # API endpoint verification with mocked WS response
    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()
        cam_id = cams[0]["id"]
        with patch("app.main.ws_manager.request_magic_snap", new=AsyncMock(return_value=candidates)):
            resp = client.post(
                f"/api/cameras/{cam_id}/magic-snap",
                json={"x": 0.58, "y": 0.48, "mode": "group_by_table"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["zone"]["source_class"] == "Magic Snap (office desk)"
            assert body["zone"]["points"][0] == [0.46, 0.24]
