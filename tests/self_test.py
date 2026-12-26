"""End-to-end calibration, metrology, and OK/NG verification for E:\检测仪."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from flash_measure.calibration import CameraCalibrator
from flash_measure.camera import VirtualMockCamera
from flash_measure.engine import FlashAnalyzer, MeasurementStatus, MetrologyEngine, ToleranceSpec
from flash_measure.workers import export_records_to_csv


def run_self_test(width: int = 2048, height: int = 1536, num_parts: int = 30):
    t0 = time.perf_counter()
    cam = VirtualMockCamera({
        "width": width, "height": height, "fov_width_mm": 100.0, "fov_height_mm": 75.0,
        "working_distance_mm": 250.0, "distortion_k1": -0.08, "distortion_k2": 0.02,
        "noise_std": 2.0, "blur_sigma": 0.8, "random_seed": 2026,
    })
    cam.open()
    calib_frames = cam.generate_calibration_sequence(count=15)
    calibrator = CameraCalibrator()
    calib = calibrator.full_calibrate(
        [f.to_gray_uint8() for f in calib_frames],
        rows=cam.chessboard_rows, cols=cam.chessboard_cols,
        square_size_mm=cam.square_size_mm, plane_image=calib_frames[0].to_gray_uint8(),
    )

    engine = MetrologyEngine()
    prod_analyzer = FlashAnalyzer(
        calib_data=calib,
        dark_on_light=True,
        already_undistorted=False,
        check_tolerance=True,
        calibration_verified=True,
        tolerances={
            "width": ToleranceSpec(40.00, 0.15, -0.15),
            "height": ToleranceSpec(60.00, 0.15, -0.15),
            "inner_diameter": ToleranceSpec(10.00, 0.15, -0.15),
            "hole_2_diameter": ToleranceSpec(8.00, 0.15, -0.15),
            "hole_3_diameter": ToleranceSpec(6.00, 0.15, -0.15),
            "hole_distance": ToleranceSpec(30.0666, 0.20, -0.20),
        },
    )
    rng = np.random.default_rng(42)
    records, errs, prod_errs = [], [], []
    tp = tn = fp = fn = err_cnt = 0
    prod_tp = prod_tn = prod_fp = prod_fn = prod_err = 0
    defects = ["length_over", "length_under", "hole1_small", "hole2_large", "hole1_shift"]

    for i in range(num_parts):
        is_ng = i >= (num_parts * 2 // 3)
        frame, gt = cam.render_part_deterministic(
            "rect_stamping", is_ng=is_ng, angle_deg=float((i * 19.7) % 360.0),
            offset_x_mm=float(rng.uniform(-8.0, 8.0)), offset_y_mm=float(rng.uniform(-6.0, 6.0)),
            ng_defect_type=defects[i % len(defects)] if is_ng else None,
        )
        rec = engine.measure(frame, calib, part_type="rect_stamping")
        records.append(rec)
        if rec.overall_status == MeasurementStatus.ERROR:
            err_cnt += 1
        else:
            for f in rec.features:
                if f.feature_name in gt.dimensions_mm and f.physical_value_mm is not None:
                    errs.append(abs(f.physical_value_mm - gt.dimensions_mm[f.feature_name]))
            pred_ng = rec.overall_status == MeasurementStatus.NG
            if is_ng and pred_ng:
                tp += 1
            elif not is_ng and not pred_ng:
                tn += 1
            elif not is_ng and pred_ng:
                fp += 1
            else:
                fn += 1

        # Also verify production FlashAnalyzer pipeline end-to-end
        wps = prod_analyzer.analyze(frame.to_bgr_uint8())
        if len(wps) != 1 or wps[0].status == "ERROR":
            prod_err += 1
        else:
            wp = wps[0]
            imap = {it.feature_key: it.actual_mm for it in wp.items if it.actual_mm is not None}
            gt_map = {
                "height": gt.dimensions_mm["length_mm"],
                "width": gt.dimensions_mm["width_mm"],
            }
            if not wp.touches_border:
                for k, gv in gt_map.items():
                    if k in imap:
                        prod_errs.append(abs(imap[k] - gv))
                # Compare hole diameters as sorted set when NG defects swap largest-hole order
                meas_holes = sorted([imap[k] for k in ("inner_diameter", "hole_2_diameter", "hole_3_diameter") if k in imap], reverse=True)
                gt_holes = sorted([gt.dimensions_mm[k] for k in ("hole_1_diameter_mm", "hole_2_diameter_mm", "hole_3_diameter_mm") if k in gt.dimensions_mm], reverse=True)
                for mh, gh in zip(meas_holes, gt_holes):
                    prod_errs.append(abs(mh - gh))
            p_ng = wp.status == "NG"
            if is_ng and p_ng:
                prod_tp += 1
            elif not is_ng and not p_ng:
                prod_tn += 1
            elif not is_ng and p_ng:
                prod_fp += 1
            else:
                prod_fn += 1

    cam.close()
    os.makedirs("data/reports", exist_ok=True)
    calibrator.save_calibration(calib, "data/calibration_example.json")
    export_records_to_csv(records, "data/reports/flash_report_example.csv")

    report = {
        "duration_s": round(time.perf_counter() - t0, 2),
        "resolution": f"{width}x{height}",
        "mean_reproj_px": calib.mean_reprojection_error_px,
        "rms_reproj_px": calib.rms_reprojection_error_px,
        "homography_err_mm": calib.homography_reprojection_error_mm,
        "mae_mm": float(np.mean(errs)),
        "rmse_mm": float(np.sqrt(np.mean(np.square(errs)))),
        "max_error_mm": float(np.max(errs)),
        "prod_max_error_mm": float(np.max(prod_errs)) if prod_errs else 999.0,
        "confusion": {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "ERR": err_cnt},
        "prod_confusion": {"TP": prod_tp, "TN": prod_tn, "FP": prod_fp, "FN": prod_fn, "ERR": prod_err},
        "passed": (
            calib.mean_reprojection_error_px <= 0.20
            and calib.rms_reprojection_error_px <= 0.30
            and float(np.max(errs)) <= 0.05
            and (float(np.max(prod_errs)) <= 0.05 if prod_errs else False)
            and fp == 0 and fn == 0 and err_cnt == 0
            and prod_fp == 0 and prod_fn == 0 and prod_err == 0
        ),
    }
    Path("data/reports/v1_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    r = run_self_test()
    sys.exit(0 if r["passed"] else 1)
