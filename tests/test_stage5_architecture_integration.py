"""Stage 5 tests: headless controllers, config precedence, FlashAnalyzer GD&T & hole ordering, NG Homography."""

import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure import VISPEC_VERSION
from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.camera import generate_flash_test_image
from flash_measure.config_loader import resolve_effective_config
from flash_measure.controllers import CalibrationController, InspectionController
from flash_measure.engine import DEFAULT_FEATURE_ROLES, FlashAnalyzer, NGDimensionAnalyzer, ToleranceSpec, save_task_recipe
from flash_measure.workers.vispec_worker import ProcessingSnapshot, TaskMetadata


def _make_calib(w: int = 640, h: int = 480, scale_mm_per_px: float = 0.05) -> CalibrationData:
    K = np.array([[800.0, 0.0, w / 2.0], [0.0, 800.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    H = np.array([[scale_mm_per_px, 0.0, 0.0], [0.0, scale_mm_per_px, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CalibrationData(
        camera_matrix=K, dist_coeffs=D, homography=H,
        image_width=w, image_height=h, chessboard_rows=6, chessboard_cols=9,
        square_size_mm=2.0, mean_reprojection_error_px=0.08, rms_reprojection_error_px=0.09,
        camera_model="MV-CE200-10GM", camera_serial="SN-001", mm_per_pixel=scale_mm_per_px,
    )


def test_stage5_headless_inspection_and_calibration_controllers(tmp_path: Path):
    """Controllers orchestrate tasks, counters, persistence, and camera validation without PyQt UI."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    ctrl = InspectionController(tmp_path / "ctrl_hist.db")
    ctrl.start()

    img = generate_flash_test_image(640, 480)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    ev = threading.Event()
    results_got = []
    ctrl.worker.result_ready.connect(lambda p: (ctrl.apply_result_package(p), results_got.append(p)))

    tid = ctrl.submit_formal_task(
        img, snap, source_mode="real_camera", record_history=True,
        metadata=TaskMetadata(source_mode="real_camera", camera_model="MV-CE200-10GM", camera_serial="SN-001"),
        done_event=ev,
    )
    assert tid == 1
    assert ev.wait(timeout=10.0)
    qapp.processEvents()
    assert len(results_got) == 1
    assert ctrl.counters.cum_measured == 1 and ctrl.counters.demo_measured == 0
    assert ctrl.shutdown(timeout_ms=5000) is True

    calib = _make_calib(640, 480)
    ok_chk = CalibrationController.validate_against_camera(calib, width=640, height=480, model="MV-CE200-10GM", serial="SN-001")
    assert ok_chk.is_valid is True and ok_chk.scale_source == "calibration.json"
    bad_chk = CalibrationController.validate_against_camera(calib, width=1280, height=720, model="MV-CE200-10GM", serial="SN-001")
    assert bad_chk.is_valid is False and bad_chk.scale_source == "uncalibrated"


def test_stage5_config_precedence_and_version(tmp_path: Path):
    """Verify machine_config.yaml -> calibration.json -> recipe -> user_prefs.json precedence and version."""
    assert VISPEC_VERSION == "1.0.0"
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "config" / "machine_config.yaml").write_text(
        "camera:\n  exposure_us: 15000.0\ncalibration:\n  mm_per_pixel: 0.025\ndefault_task:\n  min_area_px: 1500\n",
        encoding="utf-8",
    )
    calib = _make_calib(640, 480, scale_mm_per_px=0.0052)
    calib.save_json(str(tmp_path / "data" / "calibration.json"))
    recipe_p = tmp_path / "part_a.json"
    save_task_recipe(
        recipe_p, "PartA", 0.01, 2200.0,
        {"width": ToleranceSpec(12.0, 0.1, -0.1)},
        dict(DEFAULT_FEATURE_ROLES, parallelism="required"),
    )
    prefs_p = tmp_path / "config" / "user_prefs.json"
    prefs_p.write_text(json.dumps({"exposure_us": 5451.0, "mm_per_pixel": 0.099}), encoding="utf-8")

    eff = resolve_effective_config(tmp_path, recipe_path=recipe_p, prefs_path=prefs_p)
    assert eff.version == VISPEC_VERSION
    assert eff.exposure_us == 5451.0  # user_prefs overrides machine_config
    assert eff.calibration_verified is True and eff.scale_source == "calibration.json"
    assert abs(eff.mm_per_pixel - 0.0052) < 1e-9  # calibration.json beats stale user_prefs mm_per_pixel
    assert eff.min_area_px == 2200.0 and eff.recipe_name == "PartA"
    assert eff.feature_roles["parallelism"] == "required"


def test_stage5_flash_analyzer_gdt_and_stable_multi_hole_order():
    """FlashAnalyzer emits parallelism/perpendicularity/corner_angle & local-frame deterministic hole IDs."""
    w, h = 800, 600
    img = np.full((h, w), 240, dtype=np.uint8)
    # Draw rotated rectangle (30 deg) with 2 equal-size holes along local u-axis
    center = (400.0, 300.0)
    rect_pts = cv2.boxPoints((center, (240.0, 160.0), 30.0)).astype(np.int32)
    cv2.fillPoly(img, [rect_pts], 25)
    th = np.deg2rad(30.0)
    c, s = np.cos(th), np.sin(th)
    p_left = (int(round(center[0] - 60 * c)), int(round(center[1] - 60 * s)))
    p_right = (int(round(center[0] + 60 * c)), int(round(center[1] + 60 * s)))
    cv2.circle(img, p_left, 20, 240, -1)
    cv2.circle(img, p_right, 20, 240, -1)

    analyzer = FlashAnalyzer(mm_per_pixel=0.05, dark_on_light=True, calibration_verified=True)
    wps = analyzer.analyze(img)
    assert len(wps) == 1
    wp = wps[0]
    imap = {it.feature_key: it for it in wp.items}
    assert "parallelism" in imap and imap["parallelism"].actual_mm < 0.3
    assert "perpendicularity" in imap
    assert "corner_angle" in imap and abs(imap["corner_angle"].actual_mm - 90.0) < 1.5
    assert imap["corner_angle"].unit == "°"
    assert len(wp.hole_details) == 2
    # Local u-coordinate of hole 1 must be strictly less than hole 2 regardless of global orientation
    h1_u = c * (wp.hole_details[0]["cx_px"] - center[0]) + s * (wp.hole_details[0]["cy_px"] - center[1])
    h2_u = c * (wp.hole_details[1]["cx_px"] - center[0]) + s * (wp.hole_details[1]["cy_px"] - center[1])
    assert h1_u < h2_u


def test_stage5_ng_analyzer_homography_and_uncalibrated_guard():
    """NGDimensionAnalyzer uses Homography world coords when calibrated and blocks OK when uncalibrated."""
    w, h = 640, 480
    img = np.full((h, w), 240, dtype=np.uint8)
    cv2.rectangle(img, (120, 140), (320, 240), 25, -1)  # 200 x 100 px

    calib = _make_calib(w, h, scale_mm_per_px=0.05)  # 200px * 0.05 = 10.00mm
    ng_cal = NGDimensionAnalyzer(nominal_mm=10.0, tolerance_mm=0.2, calib_data=calib, calibration_verified=True)
    res_cal = ng_cal.analyze(img, mode="length")
    assert len(res_cal) == 1
    assert res_cal[0].coord_source == "homography_world"
    assert res_cal[0].is_ok is True

    ng_uncal = NGDimensionAnalyzer(mm_per_pixel=0.0, nominal_mm=10.0, calibration_verified=False)
    res_uncal = ng_uncal.analyze(img, mode="length")
    assert len(res_uncal) == 1
    assert res_uncal[0].coord_source == "pixel_uncalibrated"
    assert res_uncal[0].is_ok is False
    assert "需标定" in res_uncal[0].mode_name
