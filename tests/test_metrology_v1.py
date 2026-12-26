"""Metrology accuracy, tolerance states (OK/NG/MEASURED/CALIBRATION_REQUIRED), and FlashAnalyzer tests."""

import numpy as np

from flash_measure.calibration.homography_calib import CameraCalibrator
from flash_measure.camera import VirtualMockCamera
from flash_measure.engine import FlashAnalyzer, ToleranceSpec


def test_flash_analyzer_tolerance_states():
    cam = VirtualMockCamera({"width": 1024, "height": 768, "random_seed": 7})
    cam.open()
    frame, gt = cam.render_part_deterministic("rect_stamping", is_ng=False, angle_deg=15.0, offset_x_mm=0.0, offset_y_mm=0.0)
    bgr = frame.to_bgr_uint8()
    scale = cam.fov_width_mm / cam.width
    cam.close()

    # 1. check_tolerance=False MUST report MEASURED, never OK (is_ok MUST be False)
    fa_meas = FlashAnalyzer(mm_per_pixel=scale, check_tolerance=False, calibration_verified=True)
    res_meas = fa_meas.analyze(bgr)
    assert len(res_meas) == 1
    assert res_meas[0].status == "MEASURED"
    assert res_meas[0].is_ok is False
    assert all(it.status == "MEASURED" and it.is_ok is False for it in res_meas[0].items)

    # 2. calibration_verified=False MUST report CALIBRATION_REQUIRED
    fa_uncal = FlashAnalyzer(mm_per_pixel=None, check_tolerance=True, calibration_verified=False)
    res_uncal = fa_uncal.analyze(bgr)
    assert len(res_uncal) == 1
    assert res_uncal[0].status == "CALIBRATION_REQUIRED"


def test_flash_analyzer_homography_accuracy_good_and_ng():
    cam = VirtualMockCamera({
        "width": 2048, "height": 1536, "fov_width_mm": 100.0, "fov_height_mm": 75.0,
        "working_distance_mm": 250.0, "distortion_k1": -0.08, "distortion_k2": 0.02,
        "noise_std": 2.0, "blur_sigma": 0.8, "random_seed": 2026,
    })
    cam.open()
    cframes = cam.generate_calibration_sequence(count=15)
    calib = CameraCalibrator().full_calibrate(
        [f.to_gray_uint8() for f in cframes],
        rows=cam.chessboard_rows, cols=cam.chessboard_cols,
        square_size_mm=cam.square_size_mm, plane_image=cframes[0].to_gray_uint8(),
    )

    tols = {
        "width": ToleranceSpec(40.00, 0.15, -0.15),
        "height": ToleranceSpec(60.00, 0.15, -0.15),
        "inner_diameter": ToleranceSpec(10.00, 0.15, -0.15),
        "hole_2_diameter": ToleranceSpec(8.00, 0.15, -0.15),
        "hole_3_diameter": ToleranceSpec(6.00, 0.15, -0.15),
        "hole_distance": ToleranceSpec(float(np.hypot(30.0, 2.0)), 0.15, -0.15),
    }
    fa = FlashAnalyzer(
        mm_per_pixel=calib.mm_per_pixel,
        min_area_px=5000.0,
        check_tolerance=True,
        tolerances=tols,
        calib_data=calib,
        calibration_verified=True,
        already_undistorted=False,
    )

    errs = []
    for i, ang in enumerate([0.0, 33.5, 118.0, 245.0, 312.0]):
        frame, gt = cam.render_part_deterministic("rect_stamping", is_ng=False, angle_deg=ang, offset_x_mm=3.0 - i, offset_y_mm=-2.0 + i * 0.5)
        res = fa.analyze(frame.to_bgr_uint8())
        assert len(res) == 1
        assert res[0].coord_source == "homography_world"
        assert res[0].status == "OK"
        by_name = {it.name: it.actual_mm for it in res[0].items}
        errs.append(abs(by_name["外廓长边"] - gt.dimensions_mm["length_mm"]))
        errs.append(abs(by_name["外廓短边"] - gt.dimensions_mm["width_mm"]))

    # Verify NG detection on length_over (+0.35mm)
    f_ng, _ = cam.render_part_deterministic("rect_stamping", is_ng=True, angle_deg=47.0, offset_x_mm=0.0, offset_y_mm=0.0, ng_defect_type="length_over")
    res_ng = fa.analyze(f_ng.to_bgr_uint8())
    assert res_ng[0].status == "NG"
    cam.close()

    assert float(np.max(errs)) <= 0.05, f"Max error {np.max(errs):.4f} mm > 0.05 mm"


def test_tolerance_evaluator_unconfigured_and_invalid_bounds():
    from flash_measure.engine.tolerance import (
        MeasurementStatus,
        ToleranceEvaluator,
        ToleranceSpecExt,
    )

    # 1 & 2. Configured OK and NG
    ev_ok = ToleranceEvaluator({"length_mm": ToleranceSpecExt("length_mm", 60.0, 0.15, -0.15)})
    f_ok = ev_ok.evaluate_feature("length_mm", 60.05)
    assert f_ok.status == MeasurementStatus.OK
    f_ng = ev_ok.evaluate_feature("length_mm", 60.30)
    assert f_ng.status == MeasurementStatus.NG

    # 3. Missing specs (None) -> UNCONFIGURED, never OK or fabricated 0.0 nominal/limits
    ev_none = ToleranceEvaluator(None)
    f_none = ev_none.evaluate_feature("length_mm", 60.0)
    assert f_none.status == MeasurementStatus.UNCONFIGURED
    assert f_none.physical_value_mm == 60.0
    assert f_none.nominal_mm is None
    assert f_none.lsl_mm is None
    assert f_none.usl_mm is None
    assert f_none.actual_deviation_mm is None

    # 4. Empty dict -> UNCONFIGURED
    ev_empty = ToleranceEvaluator({})
    f_empty = ev_empty.evaluate_feature("width_mm", 40.0)
    assert f_empty.status == MeasurementStatus.UNCONFIGURED
    assert ToleranceEvaluator.aggregate_overall_status([f_empty]) == MeasurementStatus.UNCONFIGURED

    # 5. Missing feature key -> UNCONFIGURED; mixed OK + UNCONFIGURED != OK
    f_missing = ev_ok.evaluate_feature("width_mm", 40.0)
    assert f_missing.status == MeasurementStatus.UNCONFIGURED
    assert ToleranceEvaluator.aggregate_overall_status([f_ok, f_missing]) == MeasurementStatus.UNCONFIGURED
    assert ToleranceEvaluator.aggregate_overall_status([f_ok, f_ng, f_missing]) == MeasurementStatus.NG

    # 6. Invalid bounds (lsl > usl or NaN) -> UNCONFIGURED
    ev_bad = ToleranceEvaluator({
        "inverted": ToleranceSpecExt("inverted", 20.0, -0.10, 0.10),  # LSL=20.1 > USL=19.9
        "nan_spec": ToleranceSpecExt("nan_spec", float("nan"), 0.1, -0.1),
    })
    assert ev_bad.evaluate_feature("inverted", 20.0).status == MeasurementStatus.UNCONFIGURED
    assert ev_bad.evaluate_feature("nan_spec", 20.0).status == MeasurementStatus.UNCONFIGURED

    # 7. FlashAnalyzer with tolerances={} and invalid ToleranceSpec -> UNCONFIGURED, is_ok=False
    cam = VirtualMockCamera({"width": 1024, "height": 768, "random_seed": 11})
    cam.open()
    frame, _ = cam.render_part_deterministic("rect_stamping", is_ng=False, angle_deg=0.0, offset_x_mm=0.0, offset_y_mm=0.0)
    bgr = frame.to_bgr_uint8()
    scale = cam.fov_width_mm / cam.width
    cam.close()

    fa_empty = FlashAnalyzer(mm_per_pixel=scale, check_tolerance=True, tolerances={}, calibration_verified=True)
    res_empty = fa_empty.analyze(bgr)
    assert len(res_empty) == 1
    assert res_empty[0].status == "UNCONFIGURED"
    assert res_empty[0].is_ok is False
    assert all(it.status == "UNCONFIGURED" and it.is_ok is False for it in res_empty[0].items)

    fa_bad_bounds = FlashAnalyzer(
        mm_per_pixel=scale,
        check_tolerance=True,
        tolerances={"width": ToleranceSpec(40.0, tol_plus=-0.2, tol_minus=0.2)},
        calibration_verified=True,
    )
    res_bad = fa_bad_bounds.analyze(bgr)
    assert res_bad[0].status == "UNCONFIGURED"
    assert res_bad[0].is_ok is False


def test_flash_analyzer_mixed_status_aggregation_rules():
    from flash_measure.engine.flash_analyzer import MeasureItemResult

    def _item(name: str, status: str, is_ok: bool, is_aux: bool = False) -> MeasureItemResult:
        return MeasureItemResult(
            name=name, actual_mm=10.0,
            nominal_mm=10.0 if status in ("OK", "NG") else None,
            diff_mm=0.0 if status in ("OK", "NG") else None,
            tol_plus=0.1 if status in ("OK", "NG") else None,
            tol_minus=-0.1 if status in ("OK", "NG") else None,
            is_ok=is_ok, status=status, is_auxiliary=is_aux,
            role="auxiliary" if is_aux else "required",
        )

    # 1. OK + UNCONFIGURED (required) MUST NOT return OK
    assert FlashAnalyzer.aggregate_workpiece_status([
        _item("外圆直径", "OK", True),
        _item("两孔中心距", "UNCONFIGURED", False),
    ]) == "UNCONFIGURED"

    # 2. OK + MEASURED (required) MUST NOT return OK
    assert FlashAnalyzer.aggregate_workpiece_status([
        _item("外圆直径", "OK", True),
        _item("内圆直径", "MEASURED", False),
    ]) == "MEASURED"

    # 3. Empty feature list MUST NOT return OK; all-auxiliary list MUST NOT return OK
    assert FlashAnalyzer.aggregate_workpiece_status([]) == "ERROR"
    assert FlashAnalyzer.aggregate_workpiece_status([
        _item("外廓周长", "OK", True, is_aux=True),
    ]) == "UNCONFIGURED"

    # 4. NG + UNCONFIGURED MUST return NG (NG takes precedence over UNCONFIGURED)
    assert FlashAnalyzer.aggregate_workpiece_status([
        _item("外圆直径", "NG", False),
        _item("两孔中心距", "UNCONFIGURED", False),
    ]) == "NG"

    # 5. Required all OK + auxiliary UNCONFIGURED -> OK
    assert FlashAnalyzer.aggregate_workpiece_status([
        _item("外圆直径", "OK", True, is_aux=False),
        _item("外廓周长", "UNCONFIGURED", False, is_aux=True),
        _item("截面面积(mm²)", "UNCONFIGURED", False, is_aux=True),
    ]) == "OK"

    # 6. End-to-end FlashAnalyzer.analyze(): partial tolerances (OK + missing hole_distance -> UNCONFIGURED)
    cam = VirtualMockCamera({"width": 1024, "height": 768, "random_seed": 7})
    cam.open()
    frame, _ = cam.render_part_deterministic("rect_stamping", is_ng=False, angle_deg=0.0, offset_x_mm=0.0, offset_y_mm=0.0)
    bgr = frame.to_bgr_uint8()
    scale = cam.fov_width_mm / cam.width
    cam.close()

    partial_tols = {
        "width": ToleranceSpec(40.0, 0.5, -0.5),
        "height": ToleranceSpec(60.0, 0.5, -0.5),
        "inner_diameter": ToleranceSpec(10.0, 0.5, -0.5),
        "hole_2_diameter": ToleranceSpec(8.0, 0.5, -0.5),
        "hole_3_diameter": ToleranceSpec(6.0, 0.5, -0.5),
    }
    res_partial = FlashAnalyzer(mm_per_pixel=scale, check_tolerance=True, tolerances=partial_tols, calibration_verified=True).analyze(bgr)
    assert len(res_partial) == 1
    assert res_partial[0].status == "UNCONFIGURED"
    assert res_partial[0].is_ok is False
    unconf_hd = [it for it in res_partial[0].items if it.feature_key == "hole_distance"][0]
    assert unconf_hd.nominal_mm is None and unconf_hd.lsl is None and unconf_hd.usl is None

    # 7. Switching perimeter (auxiliary -> required) without tolerance MUST make part UNCONFIGURED
    full_rect_tols = dict(partial_tols, hole_distance=ToleranceSpec(float(np.hypot(30.0, 2.0)), 0.5, -0.5))
    res_aux_req = FlashAnalyzer(
        mm_per_pixel=scale, check_tolerance=True, tolerances=full_rect_tols,
        calibration_verified=True, feature_roles={"perimeter": "required"},
    ).analyze(bgr)
    assert res_aux_req[0].status == "UNCONFIGURED" and res_aux_req[0].is_ok is False

    # 8. All features set to auxiliary -> no required features -> UNCONFIGURED (never OK)
    all_aux = {k: "auxiliary" for k in ("width", "height", "inner_diameter", "hole_2_diameter", "hole_3_diameter", "hole_distance", "perimeter", "area")}
    res_no_req = FlashAnalyzer(
        mm_per_pixel=scale, check_tolerance=True, tolerances=full_rect_tols,
        calibration_verified=True, feature_roles=all_aux,
    ).analyze(bgr)
    assert res_no_req[0].status == "UNCONFIGURED" and res_no_req[0].is_ok is False


def test_recipe_feature_roles_and_csv_none_export(tmp_path):
    import csv
    import json
    from flash_measure.engine import DEFAULT_FEATURE_ROLES, load_task_recipe, save_task_recipe
    from flash_measure.engine.tolerance import MeasurementRecord, MeasurementStatus, ToleranceEvaluator
    from flash_measure.workers.export_worker import export_records_to_csv

    # 1. Save & reload Recipe with feature_roles
    rpath = tmp_path / "part_a.json"
    roles_a = dict(DEFAULT_FEATURE_ROLES, hole_distance="auxiliary", perimeter="required")
    tols_a = {"width": ToleranceSpec(20.0, 0.1, -0.1)}
    save_task_recipe(rpath, "PartA", 0.02, 1800.0, tols_a, feature_roles=roles_a)
    loaded = load_task_recipe(rpath)
    assert loaded["feature_roles"]["hole_distance"] == "auxiliary"
    assert loaded["feature_roles"]["perimeter"] == "required"
    assert loaded["tolerances"]["width"].nominal == 20.0

    # 2. Legacy Recipe without feature_roles migrates cleanly without fabricating tolerances
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps({
        "task_name": "LegacyPart",
        "mm_per_pixel": 0.025,
        "min_area_px": 1500,
        "tolerances": {"outer_diameter": {"nominal": 18.0, "tol_plus": 0.05, "tol_minus": -0.05}, "width": {}},
    }), encoding="utf-8")
    leg = load_task_recipe(legacy_path)
    assert leg["feature_roles"]["outer_diameter"] == "required"
    assert leg["feature_roles"]["perimeter"] == "auxiliary"
    assert "outer_diameter" in leg["tolerances"] and leg["tolerances"]["outer_diameter"].nominal == 18.0
    assert "width" not in leg["tolerances"]

    # 3. CSV export handles None nominal/lsl/usl/dev safely without 0.0000 or "None"
    ev = ToleranceEvaluator({})
    feat_unconf = ev.evaluate_feature("length_mm", 60.1234)
    rec = MeasurementRecord(1, "2026-12-15 14:40:00", "Mock", "rect", MeasurementStatus.UNCONFIGURED, 5.0, features=[feat_unconf])
    csv_path = tmp_path / "out.csv"
    export_records_to_csv([rec], str(csv_path))
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[1][7] == "60.1234"
    assert rows[1][8] == "" and rows[1][9] == "" and rows[1][10] == "" and rows[1][11] == ""
    assert rows[1][12] == "UNCONFIGURED"


def test_stage1b_hex_ransac_undistort_and_serial_guard():
    import cv2
    from flash_measure.engine.metrology_engine import MetrologyConfig, MetrologyEngine

    # 1. CalibrationData with empty camera_serial must NOT silently match an active serial
    cam = VirtualMockCamera({
        "width": 2048, "height": 1536, "fov_width_mm": 100.0, "fov_height_mm": 75.0,
        "working_distance_mm": 250.0, "distortion_k1": -0.12, "distortion_k2": 0.03,
        "noise_std": 1.0, "blur_sigma": 0.6, "random_seed": 99,
    })
    cam.open()
    cframes = cam.generate_calibration_sequence(count=15)
    calib = CameraCalibrator().full_calibrate(
        [f.to_gray_uint8() for f in cframes],
        rows=cam.chessboard_rows, cols=cam.chessboard_cols,
        square_size_mm=cam.square_size_mm, plane_image=cframes[0].to_gray_uint8(),
    )
    assert calib.camera_serial == ""
    assert calib.matches_camera(serial="00G94152801") is False
    assert calib.matches_camera(serial="") is True
    calib.camera_serial = "00G94152801"
    calib.camera_model = "MV-CE200-10GM"
    assert calib.matches_camera(model="MV-CE200-10GM", serial="00G94152801") is True
    assert calib.matches_camera(model="MV-CE200-10GM", serial="OTHER_SN") is False
    assert calib.matches_camera(model="OTHER_MODEL", serial="00G94152801") is False
    assert calib.matches_resolution(2048, 1536) is True
    assert calib.matches_resolution(5472, 3648) is False

    # 2. MetrologyEngine: both use_undistort=True and use_undistort=False must be accurate & consistent (no double/missed undistort)
    frame, gt = cam.render_part_deterministic("rect_stamping", is_ng=False, angle_deg=12.0, offset_x_mm=10.0, offset_y_mm=-6.0)
    cam.close()
    rec_remap = MetrologyEngine(MetrologyConfig(use_undistort=True)).measure(frame, calib, part_type="rect_stamping")
    rec_no_remap = MetrologyEngine(MetrologyConfig(use_undistort=False)).measure(frame, calib, part_type="rect_stamping")
    f_remap = {f.feature_name: f.physical_value_mm for f in rec_remap.features}
    f_no_remap = {f.feature_name: f.physical_value_mm for f in rec_no_remap.features}
    for key in ("length_mm", "width_mm", "hole_1_diameter_mm"):
        assert abs(f_remap[key] - gt.dimensions_mm[key]) <= 0.05
        assert abs(f_no_remap[key] - gt.dimensions_mm[key]) <= 0.05
        assert abs(f_remap[key] - f_no_remap[key]) <= 0.03

    # 3. Hex nut with edge burr: physical RANSAC threshold rejects burr cleanly
    scale = 0.02
    img_hex = np.full((1200, 1600), 235, dtype=np.uint8)
    s_mm = 16.0
    r_px = (s_mm / np.sqrt(3.0)) / scale
    cx, cy = 800.0, 600.0
    verts = np.array([
        [cx + r_px * np.cos(a), cy + r_px * np.sin(a)]
        for a in np.deg2rad([0, 60, 120, 180, 240, 300])
    ], dtype=np.int32)
    cv2.fillPoly(img_hex, [verts], 20)
    cv2.circle(img_hex, (int(cx), int(cy)), int(round(4.0 / scale)), 235, -1)
    # Add localized burr on top-right flat edge
    cv2.circle(img_hex, (int(cx + r_px * 0.43), int(cy - r_px * 0.72)), 14, 20, -1)
    res_hex = FlashAnalyzer(mm_per_pixel=scale, check_tolerance=False, calibration_verified=True).analyze(img_hex)
    assert len(res_hex) == 1
    s_meas = [it.actual_mm for it in res_hex[0].items if "对边宽" in it.name][0]
    assert abs(s_meas - s_mm) <= 0.08

    # 4. Hex uncalibrated mode must stay in px / CALIBRATION_REQUIRED; s=None must propagate as ERROR (never 0.0 or OK)
    res_hex_uncal = FlashAnalyzer(mm_per_pixel=None, check_tolerance=True, calibration_verified=False).analyze(img_hex)
    assert res_hex_uncal[0].status == "CALIBRATION_REQUIRED"
    assert all(it.unit in ("px", "px²") for it in res_hex_uncal[0].items)

    fa_err = FlashAnalyzer(mm_per_pixel=scale, check_tolerance=True, calibration_verified=True)
    it_none = fa_err._eval_item("width", "对边宽 (S)", None, "pixel_scale")
    assert it_none.status == "ERROR" and it_none.actual_mm is None and it_none.is_ok is False
    assert FlashAnalyzer.aggregate_workpiece_status([it_none]) == "ERROR"
