"""
Comprehensive 15-Scenario Restaurant End-to-End Simulation Test Suite.

Exercises Vision Engine (`CameraZoneAnalyzer`, 5-class `ActionSequenceClassifier`,
CLAHE+gamma preprocessing) wired directly into Backend Rule Engine (`apply_zone_observation`,
SQLAlchemy SQLite DB, AlertEvent persistence) across Categories A, B, C, and D,
including industrial edge cases for each scenario.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
VISION_DIR = REPO_ROOT / "vision-engine"

# Load backend `app` package cleanly
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_cctv_backend.db")

from app.database import Base, SessionLocal, engine, init_db  # noqa: E402
from app.models import AlertEvent, Camera, SystemSettings, Zone, utcnow  # noqa: E402
from app.rule_engine import apply_zone_observation  # noqa: E402
from app.schemas import ZoneObservation  # noqa: E402


def _load_vision_package() -> ModuleType:
    """Import `vision-engine/app` under alias `vision_app` without polluting backend `sys.modules['app']`."""
    if "vision_app.main" in sys.modules:
        return sys.modules["vision_app"]

    saved_app_mods = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
    for k in list(saved_app_mods.keys()):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(VISION_DIR))
    try:
        spec = importlib.util.spec_from_file_location(
            "vision_app",
            str(VISION_DIR / "app" / "__init__.py"),
            submodule_search_locations=[str(VISION_DIR / "app")],
        )
        assert spec is not None and spec.loader is not None
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["vision_app"] = pkg
        sys.modules["app"] = pkg
        spec.loader.exec_module(pkg)
        importlib.import_module("vision_app.tracker_logic")
        importlib.import_module("vision_app.main")
        return pkg
    finally:
        if str(VISION_DIR) in sys.path:
            sys.path.remove(str(VISION_DIR))
        for k in list(sys.modules.keys()):
            if k == "app" or k.startswith("app."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_app_mods)


_load_vision_package()
from vision_app.main import _enhance_low_light_clahe  # noqa: E402
from vision_app.tracker_logic import (  # noqa: E402
    CameraZoneAnalyzer,
    DynamicThresholds,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    ZoneConfig,
)

RIGHT_EAR = 4
LEFT_ELBOW = 7
RIGHT_ELBOW = 8


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    init_db()
    yield
    Base.metadata.drop_all(bind=engine)


def _setup_db_table(
    name: str = "Table 1",
    points: list[list[float]] | None = None,
    unattended_s: float = 120.0,
    dirty_s: float = 0.0,
    empty_baseline_s: float = 15.0,
):
    db = SessionLocal()
    settings = SystemSettings(
        id=1,
        unattended_alert_seconds=unattended_s,
        dirty_table_alert_seconds=dirty_s,
        empty_baseline_seconds=empty_baseline_s,
        baseline_prop_match_radius=0.06,
    )
    db.add(settings)
    cam = Camera(name="Dining Cam", source="0", location="Main Floor", enabled=True)
    db.add(cam)
    db.flush()
    pts = points or [[0.15, 0.20], [0.55, 0.20], [0.55, 0.70], [0.15, 0.70]]
    zone = Zone(
        camera_id=cam.id,
        name=name,
        zone_type="table",
        points_json=json.dumps(pts),
        state="EMPTY",
    )
    db.add(zone)
    db.commit()
    db.refresh(zone)
    zc = ZoneConfig(id=zone.id, camera_id=cam.id, name=name, zone_type="table", points=pts, state="EMPTY")
    return db, settings, zone, zc


def _make_pose(boxes: list[list[float]], kps_list: list[np.ndarray], confs: list[float]) -> Results:
    orig = np.zeros((720, 1280, 3), dtype=np.uint8)
    b_arr = (
        np.array([[*b, c, 0.0] for b, c in zip(boxes, confs)], dtype=np.float32)
        if boxes
        else np.empty((0, 6), dtype=np.float32)
    )
    k_arr = np.array(kps_list, dtype=np.float32) if kps_list else np.empty((0, 17, 3), dtype=np.float32)
    return Results(
        orig_img=orig,
        path="ram://frame",
        names={0: "person"},
        boxes=torch.from_numpy(b_arr),
        keypoints=torch.from_numpy(k_arr) if kps_list else None,
    )


def _empty_pose() -> Results:
    return _make_pose([], [], [])


def _make_det(boxes: list[list[float]], cls_ids: list[int], confs: list[float]) -> Results:
    orig = np.zeros((720, 1280, 3), dtype=np.uint8)
    names = {
        0: "person",
        39: "bottle",
        40: "wine glass",
        41: "cup",
        42: "fork",
        43: "knife",
        44: "spoon",
        45: "bowl",
        67: "cell phone",
        73: "book",
    }
    b_arr = (
        np.array([[*b, c, float(cid)] for b, c, cid in zip(boxes, confs, cls_ids)], dtype=np.float32)
        if boxes
        else np.empty((0, 6), dtype=np.float32)
    )
    return Results(orig_img=orig, path="ram://frame", names=names, boxes=torch.from_numpy(b_arr))


def _person_kps(
    cx: float,
    shoulder_y: float = 220.0,
    hip_y: float = 320.0,
    knee_y: float = 340.0,
    left_wrist: tuple[float, float] | None = None,
    right_wrist: tuple[float, float] | None = None,
    left_elbow: tuple[float, float] | None = None,
    right_elbow: tuple[float, float] | None = None,
) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[:, 2] = 0.92
    torso_h = max(30.0, hip_y - shoulder_y)
    kps[NOSE] = [cx, shoulder_y - torso_h * 0.25, 0.95]
    kps[1] = [cx - 10, kps[NOSE][1] - 4, 0.9]
    kps[2] = [cx + 10, kps[NOSE][1] - 4, 0.9]
    kps[3] = [cx - 22, kps[NOSE][1] - 1, 0.9]
    kps[RIGHT_EAR] = [cx + 22, kps[NOSE][1] - 1, 0.9]
    kps[LEFT_SHOULDER] = [cx - 42, shoulder_y, 0.95]
    kps[RIGHT_SHOULDER] = [cx + 42, shoulder_y, 0.95]
    kps[LEFT_ELBOW] = [*(left_elbow or (cx - 52, shoulder_y + torso_h * 0.45)), 0.92]
    kps[RIGHT_ELBOW] = [*(right_elbow or (cx + 52, shoulder_y + torso_h * 0.45)), 0.92]
    kps[LEFT_WRIST] = [*(left_wrist or (cx - 40, shoulder_y + torso_h * 0.65)), 0.92]
    kps[RIGHT_WRIST] = [*(right_wrist or (cx + 40, shoulder_y + torso_h * 0.65)), 0.92]
    kps[LEFT_HIP] = [cx - 30, hip_y, 0.95]
    kps[RIGHT_HIP] = [cx + 30, hip_y, 0.95]
    kps[LEFT_KNEE] = [cx - 32, knee_y, 0.90]
    kps[RIGHT_KNEE] = [cx + 32, knee_y, 0.90]
    kps[15] = [cx - 32, knee_y + torso_h * 0.5, 0.85]
    kps[16] = [cx + 32, knee_y + torso_h * 0.5, 0.85]
    return kps


def _sync_step(
    db,
    analyzer: CameraZoneAnalyzer,
    zone: Zone,
    zc: ZoneConfig,
    settings: SystemSettings,
    thresholds: DynamicThresholds,
    pose_res: Results,
    det_res: Results | None,
    t_mono: float,
    t_dt,
) -> list[AlertEvent]:
    obs_list, _ = analyzer.process_frame((720, 1280), pose_res, det_res, thresholds, now=t_mono)
    obs = obs_list[0]
    obs_schema = ZoneObservation(
        zone_id=zone.id,
        occupied_confirmed=obs["occupied_confirmed"],
        occupant_count=obs["occupant_count"],
        hand_raise_confirmed=obs["hand_raise_confirmed"],
        staff_present_near_zone=obs["staff_present_near_zone"],
        dishware_count=obs["dishware_count"],
        active_track_ids=obs["active_track_ids"],
    )
    _, alerts = apply_zone_observation(db, zone, obs_schema, settings, now=t_dt)
    zc.state = zone.state
    return alerts


# =====================================================================
# CATEGORY A: Static Table-Prop Baseline Subtraction & Cleaning (1-4)
# =====================================================================


def test_scenario_01_static_table_props_and_cutlery_never_trigger_cleaning():
    """Scenario 1 + Edge: Baseline bottle (39) + fork(42)/knife(43)/spoon(44)/menu(73) + nudged bottle -> EMPTY; extra cup -> NEEDS_CLEANING."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0, empty_baseline_s=15.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(
            occupancy_dwell_seconds=2.0,
            vacate_grace_seconds=0.0,
            empty_baseline_seconds=15.0,
            baseline_prop_match_radius=0.06,
        )

        # Static salt-pepper/bottle prop at (400, 320) -> norm (0.3125, 0.444), plus permanent fork(42), spoon(44), menu(73)
        static_det = _make_det(
            [[385, 300, 415, 340], [430, 310, 445, 335], [450, 310, 465, 335], [470, 300, 520, 350]],
            [39, 42, 44, 73],
            [0.85, 0.85, 0.85, 0.85],
        )
        t0 = utcnow()
        # Cleanly empty for 16s (>= 15.0s) locks static prop (39) into baseline
        for sec in [0.0, 6.0, 16.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), static_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "EMPTY"
        assert zone.dishware_count == 0

        # Guest sits from t=20..25 with same static props + cutlery/menu
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415)], [0.92])
        for sec in [20.0, 23.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, static_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        # Edge case: guest slightly nudged condiment bottle (~0.04 norm) & left cutlery/menu -> still 0 dirty items -> EMPTY!
        nudged_det = _make_det(
            [[425, 305, 455, 345], [430, 310, 445, 335], [470, 300, 520, 350]],
            [39, 43, 73],
            [0.85, 0.85, 0.85],
        )
        alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), nudged_det, 26.0, t0 + timedelta(seconds=26))
        assert zone.state == "EMPTY"
        assert zone.dishware_count == 0
        assert len(alerts) == 0

        # Edge case 1b (1-to-1 matching): if guest sits again & leaves a SECOND bottle beside baseline bottle -> count=1 NEEDS_CLEANING!
        for sec in [30.0, 33.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, static_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"
        two_bottles = _make_det([[385, 300, 415, 340], [395, 305, 425, 345]], [39, 39], [0.85, 0.85])
        alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), two_bottles, 36.0, t0 + timedelta(seconds=36))
        assert zone.state == "NEEDS_CLEANING"
        assert zone.dishware_count == 1
        assert len(alerts) == 1
    finally:
        db.close()


def test_scenario_02_departure_with_dirty_dishware_fires_cleaning_alert():
    """Scenario 2: Full table departure with dirty cups/bowls fires NEEDS_CLEANING alert."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=0.0)
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415)], [0.92])
        dirty_det = _make_det([[380, 310, 415, 345], [440, 315, 480, 355]], [41, 45], [0.88, 0.82])
        t0 = utcnow()
        for sec in [0.0, 2.5]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, dirty_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), dirty_det, 4.0, t0 + timedelta(seconds=4))
        assert zone.state == "NEEDS_CLEANING"
        assert zone.dishware_count == 2
        assert len(alerts) == 1
        assert alerts[0].event_type == "NEEDS_CLEANING"
    finally:
        db.close()


def test_scenario_03_clean_departure_returns_directly_to_empty():
    """Scenario 3: Full table departure with 0 items goes directly OCCUPIED -> EMPTY."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=0.0)
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415)], [0.92])
        t0 = utcnow()
        for sec in [0.0, 2.5]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, _make_det([], [], []), sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), _make_det([], [], []), 4.0, t0 + timedelta(seconds=4))
        assert zone.state == "EMPTY"
        assert len(alerts) == 0
    finally:
        db.close()


def test_scenario_04_waiter_clears_dishes_auto_resets_with_flicker_protection():
    """Scenario 4 + Edge: Clearing dirty cups resets NEEDS_CLEANING -> EMPTY only after continuous vacate_grace_seconds."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0, empty_baseline_s=10.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=5.0, empty_baseline_seconds=10.0)
        t0 = utcnow()

        # Baseline condiment bottle at (320, 320)
        base_det = _make_det([[305, 300, 335, 340]], [39], [0.85])
        for sec in [0.0, 5.0, 11.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), base_det, sec, t0 + timedelta(seconds=sec))

        # Guest sits & leaves 1 dirty cup (41) at (450, 330)
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415)], [0.92])
        dirty_det = _make_det([[305, 300, 335, 340], [435, 315, 465, 350]], [39, 41], [0.85, 0.88])
        for sec in [14.0, 17.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, dirty_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        # Wait past 5s vacate grace -> enters NEEDS_CLEANING (dishware_count=1)
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), dirty_det, 18.0, t0 + timedelta(seconds=18))
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), dirty_det, 24.0, t0 + timedelta(seconds=24))
        assert zone.state == "NEEDS_CLEANING"
        assert zone.dishware_count == 1

        # Waiter clears cup leaving baseline bottle: 2.0s < 5.0s flicker check keeps NEEDS_CLEANING!
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), base_det, 25.0, t0 + timedelta(seconds=25))
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), base_det, 27.0, t0 + timedelta(seconds=27))
        assert zone.state == "NEEDS_CLEANING"

        # Continuous >= 5.0s (25.0 -> 30.5) auto-resets NEEDS_CLEANING -> EMPTY cleanly!
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), base_det, 30.5, t0 + timedelta(seconds=30.5))
        assert zone.state == "EMPTY"
        assert zone.dishware_count == 0
        resolved = db.query(AlertEvent).filter(AlertEvent.zone_id == zone.id, AlertEvent.event_type == "NEEDS_CLEANING").first()
        assert resolved is not None and resolved.status == "RESOLVED" and resolved.resolved_by == "Table Cleared"
    finally:
        db.close()


# =====================================================================
# CATEGORY B: Occupancy & Guest Movement (5-9)
# =====================================================================


def test_scenario_05_partial_departure_stays_occupied():
    """Scenario 5: 4 guests seated -> 2 depart, 2 stay -> remains OCCUPIED (occupant_count=2), 0 alerts."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=5.0)
        t0 = utcnow()

        xs = [270.0, 370.0, 490.0, 600.0]
        pose_4 = _make_pose([[x - 50, 180, x + 50, 410] for x in xs], [_person_kps(x) for x in xs], [0.92] * 4)
        for sec in [0.0, 2.5]:
            alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_4, None, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"
        assert zone.occupant_count == 4

        # 2 guests leave; 2 stay seated
        xs_2 = [270.0, 370.0]
        pose_2 = _make_pose([[x - 50, 180, x + 50, 410] for x in xs_2], [_person_kps(x) for x in xs_2], [0.92] * 2)
        for sec in [4.0, 12.0]:
            alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_2, _make_det([[300, 300, 330, 340]], [41], [0.85]), sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"
        assert zone.occupant_count == 2
        assert len(alerts) == 0
    finally:
        db.close()


def test_scenario_06_standing_staff_visits_empty_and_occupied_tables():
    """Scenario 6: Standing STAFF beside empty table -> stays EMPTY; beside occupied table -> count unchanged & staff_visit logged."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, staff_min_travel_norm=0.35, staff_proximity_radius=0.15)
        t0 = utcnow()

        # Walk waiter across floor from x=120 -> x=720 (triggers STAFF), then stand beside empty Table 1 for 15s
        for idx, cx in enumerate(range(120, 740, 40)):
            w_pose = _make_pose([[cx - 50, 130, cx + 50, 470]], [_person_kps(float(cx), shoulder_y=180, hip_y=290, knee_y=400)], [0.9])
            _sync_step(db, analyzer, zone, zc, settings, thresholds, w_pose, None, idx * 0.25, t0 + timedelta(seconds=idx * 0.25))
        stand_beside_pose = _make_pose([[670, 130, 770, 470]], [_person_kps(720.0, shoulder_y=180, hip_y=290, knee_y=400)], [0.9])
        for sec in [6.0, 12.0, 21.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, stand_beside_pose, None, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "EMPTY"

        # Now seat 1 guest at Table 1 while waiter approaches again -> OCCUPIED with occupant_count=1 & last_staff_visit_at updated
        guest_kps = _person_kps(360.0)
        staff_kps = _person_kps(720.0, shoulder_y=180, hip_y=290, knee_y=400)
        both_pose = _make_pose([[310, 180, 410, 410], [670, 130, 770, 470]], [guest_kps, staff_kps], [0.92, 0.90])
        for sec in [25.0, 25.5, 27.5, 28.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, both_pose, None, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"
        assert zone.occupant_count == 1
        assert zone.last_staff_visit_at is not None
    finally:
        db.close()


def test_scenario_07_standing_visitor_on_phone_keeps_table_empty():
    """Scenario 7: Standing visitor on phone beside empty table -> standing_or_walking, stays EMPTY, 0 alerts."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0)
        t0 = utcnow()

        # Standing pose beside/overlapping Table 1 (phone held at right ear with dropped elbow)
        kps = _person_kps(
            420.0,
            shoulder_y=170.0,
            hip_y=290.0,
            knee_y=410.0,  # straight vertical standing legs (dy_thigh = 1.0)
            right_elbow=(478.0, 225.0),
            right_wrist=(444.0, 142.0),
        )
        stand_phone = _make_pose([[360, 110, 480, 480]], [kps], [0.92])
        det_phone = _make_det([[435, 130, 465, 165]], [67], [0.8])
        for sec in [0.0, 1.5, 3.0, 5.0]:
            alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, stand_phone, det_phone, sec, t0 + timedelta(seconds=sec))
            assert zone.state == "EMPTY"
            assert len(alerts) == 0
    finally:
        db.close()


def test_scenario_08_guest_steps_away_briefly_and_returns_resumes_occupied():
    """Scenario 8 + Edge: Guest steps away leaving cup (enters NEEDS_CLEANING after vacate) then returns -> resumes OCCUPIED cleanly."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, vacate_grace_seconds=4.0, empty_baseline_seconds=5.0)
        t0 = utcnow()
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415)], [0.92])
        cup_det = _make_det([[410, 315, 440, 350]], [41], [0.85])

        for sec in [0.0, 2.5]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, cup_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        # Step away past 4s vacate grace -> NEEDS_CLEANING (cup remains on table, MUST NOT pollute empty baseline!)
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), cup_det, 3.0, t0 + timedelta(seconds=3))
        _sync_step(db, analyzer, zone, zc, settings, thresholds, _empty_pose(), cup_det, 8.0, t0 + timedelta(seconds=8))
        assert zone.state == "NEEDS_CLEANING"

        # Guest returns & sits -> auto-clears NEEDS_CLEANING and resumes OCCUPIED
        for sec in [10.0, 12.5]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, cup_det, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"
        assert zone.occupant_count == 1
    finally:
        db.close()


def test_scenario_09_adjacent_overlapping_chairs_keep_empty_chair_empty():
    """Scenario 9: Adjacent overlapping chairs with 1 guest keep empty neighbor EMPTY via 1-person-1-zone assignment."""
    db = SessionLocal()
    try:
        settings = SystemSettings(id=1)
        db.add(settings)
        cam = Camera(name="Cam", source="0", location="Floor", enabled=True)
        db.add(cam)
        db.flush()
        pts1 = [[0.20, 0.25], [0.46, 0.25], [0.46, 0.65], [0.20, 0.65]]
        pts2 = [[0.40, 0.25], [0.68, 0.25], [0.68, 0.65], [0.40, 0.65]]
        z1 = Zone(camera_id=cam.id, name="Seat 1", zone_type="desk", points_json=json.dumps(pts1), state="EMPTY")
        z2 = Zone(camera_id=cam.id, name="Seat 2", zone_type="desk", points_json=json.dumps(pts2), state="EMPTY")
        db.add_all([z1, z2])
        db.commit()
        db.refresh(z1)
        db.refresh(z2)

        analyzer = CameraZoneAnalyzer(camera_id=cam.id)
        analyzer.update_zones([
            ZoneConfig(id=z1.id, camera_id=cam.id, name="Seat 1", zone_type="desk", points=pts1),
            ZoneConfig(id=z2.id, camera_id=cam.id, name="Seat 2", zone_type="desk", points=pts2),
        ])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5, zone_padding_ratio=0.10)
        # Hips sit in overlap region (cx=535px -> 0.418) but closer to Seat 1 centroid (0.33) than Seat 2 (0.54)
        pose = _make_pose([[460, 180, 610, 410]], [_person_kps(535.0)], [0.92])
        t0 = utcnow()
        for sec in [0.0, 2.0]:
            obs_list, _ = analyzer.process_frame((720, 1280), pose, None, thresholds, now=sec)
            for ob in obs_list:
                target_z = z1 if ob["zone_id"] == z1.id else z2
                apply_zone_observation(
                    db,
                    target_z,
                    ZoneObservation(
                        zone_id=ob["zone_id"],
                        occupied_confirmed=ob["occupied_confirmed"],
                        occupant_count=ob["occupant_count"],
                    ),
                    settings,
                    now=t0 + timedelta(seconds=sec),
                )
        assert z1.state == "OCCUPIED"
        assert z2.state == "EMPTY"
    finally:
        db.close()


# =====================================================================
# CATEGORY C: Hand-Raise vs. Human Habits (10-13)
# =====================================================================


def test_scenarios_10_to_13_habits_vs_waiter_call_and_cooldown():
    """Scenarios 10-13: Hair/phone -> no alert; Two-hand stretch -> no alert; Waiter call -> alert; Post-attend arm lowering -> 0 double-alerts."""
    db, settings, zone, zc = _setup_db_table(dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=1.5, hand_raise_hold_seconds=1.5)
        t0 = utcnow()

        # First confirm table OCCUPIED
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415.0)], [0.92])
        for sec in [0.0, 2.0]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, None, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        # Scenario 10: Hair-fixing & phone-to-ear (near nose/ear, jittery) -> 0 alerts
        for idx in range(8):
            jx = 48.0 if idx % 2 == 0 else -48.0
            hair_kps = _person_kps(415.0, left_elbow=(355.0, 222.0), left_wrist=(398.0 + jx, 185.0))
            alerts = _sync_step(
                db,
                analyzer,
                zone,
                zc,
                settings,
                thresholds,
                _make_pose([[340, 180, 490, 420]], [hair_kps], [0.92]),
                None,
                3.0 + idx * 0.35,
                t0 + timedelta(seconds=3.0 + idx * 0.35),
            )
            assert zone.state == "OCCUPIED"
            assert len(alerts) == 0

        # Scenario 11: Two-hand stretching -> 0 alerts
        stretch_kps = _person_kps(
            415.0,
            left_elbow=(345.0, 200.0),
            right_elbow=(485.0, 200.0),
            left_wrist=(330.0, 145.0),
            right_wrist=(500.0, 145.0),
        )
        for idx in range(8):
            alerts = _sync_step(
                db,
                analyzer,
                zone,
                zc,
                settings,
                thresholds,
                _make_pose([[340, 180, 490, 420]], [stretch_kps], [0.92]),
                None,
                7.0 + idx * 0.35,
                t0 + timedelta(seconds=7.0 + idx * 0.35),
            )
            assert zone.state == "OCCUPIED"
            assert len(alerts) == 0

        # Scenario 12: Deliberate single-hand waiter call -> fires CALLING_WAITER
        call_kps = _person_kps(
            415.0,
            left_elbow=(340.0, 205.0),
            left_wrist=(315.0, 130.0),
        )
        call_pose = _make_pose([[310, 120, 490, 420]], [call_kps], [0.92])
        fired = False
        for idx in range(10):
            ts = 11.0 + idx * 0.3
            alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, call_pose, None, ts, t0 + timedelta(seconds=ts))
            if any(a.event_type == "CALLING_WAITER" for a in alerts):
                fired = True
                break
        assert fired is True
        assert zone.state == "CALLING_WAITER"

        # Scenario 13: Mark Attended + 5s Cooldown while guest slowly lowers raised arm -> 0 double alerts!
        zone.state = "OCCUPIED"
        zc.state = "OCCUPIED"
        attend_t = 15.0
        analyzer.apply_attend_cooldown(zone_id=zone.id, cooldown_seconds=5.0, now=attend_t)
        # Slowly descending arm from y=135 -> y=270 over 4s inside cooldown
        for idx in range(8):
            wy = 135.0 + idx * 18.0
            lower_kps = _person_kps(415.0, left_elbow=(340.0, 205.0), left_wrist=(315.0, wy))
            alerts = _sync_step(
                db,
                analyzer,
                zone,
                zc,
                settings,
                thresholds,
                _make_pose([[310, 120, 490, 420]], [lower_kps], [0.92]),
                None,
                attend_t + idx * 0.5,
                t0 + timedelta(seconds=attend_t + idx * 0.5),
            )
            assert zone.state == "OCCUPIED"
            assert len(alerts) == 0
    finally:
        db.close()


# =====================================================================
# CATEGORY D: Unattended Service & Low-Light CLAHE (14-15)
# =====================================================================


def test_scenario_14_unattended_guest_triggers_service_alert():
    """Scenario 14: Seated guest with no staff proximity >= unattended_alert_seconds fires UNATTENDED_ALERT."""
    db, settings, zone, zc = _setup_db_table(unattended_s=20.0, dirty_s=0.0)
    try:
        analyzer = CameraZoneAnalyzer(camera_id=1)
        analyzer.update_zones([zc])
        thresholds = DynamicThresholds(occupancy_dwell_seconds=2.0, unattended_alert_seconds=20.0)
        pose_sit = _make_pose([[340, 180, 490, 420]], [_person_kps(415.0)], [0.92])
        t0 = utcnow()

        for sec in [0.0, 2.5]:
            _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, None, sec, t0 + timedelta(seconds=sec))
        assert zone.state == "OCCUPIED"

        alerts = _sync_step(db, analyzer, zone, zc, settings, thresholds, pose_sit, None, 25.0, t0 + timedelta(seconds=25))
        assert zone.state == "UNATTENDED_ALERT"
        assert len(alerts) == 1
        assert alerts[0].event_type == "UNATTENDED_ALERT"
    finally:
        db.close()


def test_scenario_15_dim_restaurant_clahe_gamma_and_bright_passthrough():
    """Scenario 15: Dim/shadowed frame (p25(L) < 78) triggers CLAHE+gamma brightness boost; bright frame passes unchanged."""
    dark_bgr = np.full((240, 320, 3), 24, dtype=np.uint8)
    dark_bgr[60:180, 90:230] = 48  # low-contrast tucked dark chairs/table
    lab_before = cv2.cvtColor(dark_bgr, cv2.COLOR_BGR2LAB)
    l_before = lab_before[:, :, 0]
    assert float(np.percentile(l_before, 25)) < 78.0

    enhanced = _enhance_low_light_clahe(dark_bgr, only_if_dark=True, clip_limit=2.5, gamma=1.15)
    l_after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)[:, :, 0]
    assert float(np.mean(l_after)) > float(np.mean(l_before)) + 8.0
    assert float(np.std(l_after)) >= float(np.std(l_before))

    bright_bgr = np.full((240, 320, 3), 175, dtype=np.uint8)
    passthrough = _enhance_low_light_clahe(bright_bgr, only_if_dark=True)
    assert np.array_equal(passthrough, bright_bgr)
