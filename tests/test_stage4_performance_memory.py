"""Stage 4 tests: stage timings, bit-exact LUT bg_clean, Mono8 zero-expansion trigger, and calibrator cache reuse."""

import sys
import time
from typing import Any

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.camera import CameraFrame
from flash_measure.engine.flash_analyzer import FlashAnalyzer
from flash_measure.workers.vispec_worker import CameraGrabThread, FrameProcessor, ProcessingSnapshot


def test_stage4_bg_clean_lut_bit_exact_and_20mp_equivalence():
    """Verify cv2.LUT _apply_bg_clean is bit-identical to float32 scaling and < 1e-6 mm measurement diff."""
    w, h = 1024, 768
    rng = np.random.default_rng(42)
    bg_ref = rng.integers(180, 230, size=(h, w), dtype=np.uint8)
    cv2.line(bg_ref, (50, 50), (900, 700), 150, 3)

    gain_target = 1.12
    img = np.clip(bg_ref.astype(np.float32) * gain_target, 0, 255).astype(np.uint8)
    cv2.circle(img, (512, 384), 160, 25, -1)
    cv2.circle(img, (512, 384), 80, 225, -1)

    fp = FrameProcessor()
    fp.set_bg_reference(bg_ref)
    snap = ProcessingSnapshot(
        realtime_measure=True,
        use_bg_clean=True,
        dark_on_light=True,
        mm_per_pixel=0.05,
        calibration_verified=True,
    )

    # Reference float32 calculation
    ref_level = float(np.percentile(bg_ref[::16, ::16], 90))
    cur_level = float(np.percentile(img[::16, ::16], 90))
    gain = cur_level / ref_level
    assert abs(gain - 1.0) > 0.05
    bg_scaled_ref = np.clip(bg_ref.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    tol = max(24, int(round(cur_level * 0.16)))
    fg_floor = max(40, int(round(cur_level * 0.42)))
    diff_ref = cv2.subtract(bg_scaled_ref, img)
    mask_ref = (diff_ref <= tol) & (img >= fg_floor)
    expected = img.copy()
    expected[mask_ref] = int(round(cur_level))

    actual = fp._apply_bg_clean(img, snap)
    assert np.array_equal(actual, expected), "cv2.LUT bg_clean must be bit-identical to float32 reference"

    # Measurement equivalence < 1e-6 mm
    analyzer = FlashAnalyzer(mm_per_pixel=0.05, dark_on_light=True, calibration_verified=True)
    res_exp = analyzer.analyze(expected)
    res_act = analyzer.analyze(actual)
    assert len(res_exp) == 1 and len(res_act) == 1
    for it_e, it_a in zip(res_exp[0].items, res_act[0].items):
        if it_e.actual_mm is not None and it_a.actual_mm is not None:
            assert abs(it_e.actual_mm - it_a.actual_mm) < 1e-6


def test_stage4_per_stage_timings_populated():
    """FrameProcessor.process returns complete stage_timings_ms breakdown."""
    img = np.full((480, 640), 235, dtype=np.uint8)
    cv2.circle(img, (320, 240), 100, 30, -1)
    cv2.circle(img, (320, 240), 40, 235, -1)

    fp = FrameProcessor()
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    pkg = fp.process(img, snap, task_id=1, force_measure=True)
    timings = pkg.get("stage_timings_ms")
    assert isinstance(timings, dict)
    for k in ("undistort_ms", "bg_clean_ms", "measure_ms", "yolo_ms", "ng_ms", "overlay_ms", "qimage_ms", "total_ms"):
        assert k in timings and timings[k] >= 0.0
    assert timings["total_ms"] >= timings["measure_ms"]


def test_stage4_software_trigger_keeps_mono8_2d_zero_expansion():
    """Per-part software trigger path passes 2D Mono8 image without inflating to 3-channel BGR."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    mono8_img = np.full((480, 640), 230, dtype=np.uint8)
    cv2.circle(mono8_img, (320, 240), 90, 25, -1)

    class _Mono8TriggerCam:
        def software_trigger(self, timeout_ms=2000):
            return CameraFrame(mono8_img.copy(), 640, 480, "Mono8", time.time(), 1)

    seen_ndims = []

    class _SpyProcessor(FrameProcessor):
        def process(self, frame: np.ndarray, snap: ProcessingSnapshot, task_id: Any = None, force_measure: bool = False):
            seen_ndims.append(frame.ndim)
            return super().process(frame, snap, task_id=task_id, force_measure=force_measure)

    spy = _SpyProcessor()
    thread = CameraGrabThread(_Mono8TriggerCam(), processor=spy, per_part_mode=True)
    emitted = []
    thread.triggered_result_ready.connect(emitted.append)
    thread.start()
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    assert thread.enqueue_trigger(1, snap, source_mode="real_camera")
    assert thread.stop(timeout_ms=5000, emergency=False) is True
    qapp.processEvents()

    assert seen_ndims == [2]
    assert len(emitted) == 1
    assert "grab_ms" in emitted[0]["stage_timings_ms"]


def test_stage4_flash_analyzer_reuses_calibrator_undistort_cache():
    """FlashAnalyzer reuses internal CameraCalibrator instance so remap cache persists across calls."""
    w, h = 640, 480
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([-0.05, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)
    H_mat = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    calib = CalibrationData(
        camera_matrix=K, dist_coeffs=D, homography=H_mat,
        image_width=w, image_height=h, chessboard_rows=6, chessboard_cols=9,
        square_size_mm=2.0, mean_reprojection_error_px=0.1, rms_reprojection_error_px=0.1,
    )
    img = np.full((h, w), 235, dtype=np.uint8)
    cv2.circle(img, (320, 240), 100, 25, -1)

    analyzer = FlashAnalyzer(calib_data=calib, already_undistorted=False, calibration_verified=True)
    assert analyzer._calibrator._undistort_map_cache is None
    _ = analyzer.analyze(img)
    cache_after_1 = analyzer._calibrator._undistort_map_cache
    assert cache_after_1 is not None
    _ = analyzer.analyze(img)
    assert analyzer._calibrator._undistort_map_cache is cache_after_1


def test_bg_reference_validation_rejects_workpiece_and_accepts_empty_stage():
    """validate_bg_reference rejects contaminated stage images and accepts clean backlight stages."""
    empty_bg = np.full((768, 1024), 220, dtype=np.uint8)
    cv2.line(empty_bg, (50, 50), (400, 300), 170, 2)
    cv2.circle(empty_bg, (100, 680), 18, 115, -1)  # translucent dust smudge
    ok, _ = FrameProcessor.validate_bg_reference(empty_bg, dark_on_light=True)
    assert ok is True

    contaminated = empty_bg.copy()
    cv2.circle(contaminated, (600, 400), 140, 15, -1)
    cv2.circle(contaminated, (600, 400), 75, 220, -1)
    ok_bad, reason = FrameProcessor.validate_bg_reference(contaminated, dark_on_light=True)
    assert ok_bad is False and "零件" in reason


def test_bg_clean_no_ghost_and_empty_stage_no_false_positive():
    """Empty stage with slight vignetting and translucent dirt produces zero detections under both Otsu and manual thresh."""
    h, w = 768, 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 222.0 - 20.0 * (((xx - w * 0.5) / (w * 0.5)) ** 2 + ((yy - h * 0.5) / (h * 0.5)) ** 2)
    empty_stage = np.clip(vignette, 180, 230).astype(np.uint8)
    # Translucent dirt smudge (gray ~115, similar to real glass stage debris)
    cv2.ellipse(empty_stage, (80, 680), (26, 36), 15, 0, 360, 118, -1)

    for mth in (None, 143):
        fa = FlashAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0, dark_on_light=True, manual_thresh=mth, calibration_verified=True)
        assert fa.analyze(empty_stage) == []

    # Even if bg_ref had a darker region than the empty frame, _apply_bg_clean leaves no ghost
    bad_bg = empty_stage.copy()
    cv2.circle(bad_bg, (512, 384), 120, 15, -1)
    fp = FrameProcessor()
    fp.set_bg_reference(bad_bg)
    snap = ProcessingSnapshot(realtime_measure=True, use_bg_clean=True, dark_on_light=True)
    cleaned = fp._apply_bg_clean(empty_stage, snap)
    # Interior of old circle is bright empty stage -> must be cleaned uniformly with no ghost silhouette
    assert abs(float(cleaned[384, 512]) - float(cleaned[100, 100])) <= 1.0


def test_manual_thresh_above_dim_background_does_not_detect_full_frame_rectangle():
    """When backlight dims below manual_thresh (e.g. bg=125, manual_thresh=143), fallback to Otsu detects real parts instead of a full-frame rectangle."""
    h, w = 768, 1024
    dim_img = np.full((h, w), 128, dtype=np.uint8)
    # Draw a dark ring on dimmed gray background
    cv2.circle(dim_img, (340, 384), 130, 12, -1)
    cv2.circle(dim_img, (340, 384), 68, 128, -1)
    # Draw a dark hex nut
    pts = np.array(
        [[int(700 + 100 * np.cos(a)), int(384 + 100 * np.sin(a))] for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)],
        dtype=np.int32,
    )
    cv2.fillPoly(dim_img, [pts], 12)
    cv2.circle(dim_img, (700, 384), 45, 128, -1)

    fa = FlashAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0, dark_on_light=True, manual_thresh=143, calibration_verified=True)
    res = fa.analyze(dim_img)
    shapes = sorted(r.shape_type for r in res)
    assert shapes == ["六角螺母", "圆环"], f"Expected hex nut and ring, got {shapes}"


def test_dust_specks_do_not_trigger_chessboard_guard_while_real_chessboard_does():
    """30 small dust specks on glass stage must not falsely trigger CALIBRATION_BOARD_DETECTED, while a real chessboard still does."""
    h, w = 1200, 1800
    img = np.full((h, w), 160, dtype=np.uint8)
    # Real ring and hex nut
    cv2.circle(img, (550, 600), 220, 12, -1)
    cv2.circle(img, (550, 600), 115, 160, -1)
    pts = np.array(
        [[int(1150 + 160 * np.cos(a)), int(600 + 160 * np.sin(a))] for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], 12)
    cv2.circle(img, (1150, 600), 70, 160, -1)
    # 30 small dark dust specks (~16x16 px each, area ~200 px) scattered on glass
    rng = np.random.default_rng(7)
    for _ in range(30):
        x = int(rng.integers(50, w - 50))
        y = int(rng.integers(900, h - 40))
        cv2.circle(img, (x, y), 8, 25, -1)

    fa = FlashAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0, dark_on_light=True, calibration_verified=True)
    res = fa.analyze(img)
    assert sorted(r.shape_type for r in res) == ["六角螺母", "圆环"]

    # Real 8x6 chessboard still triggers CALIBRATION_BOARD_DETECTED
    board = np.full((768, 1024), 235, dtype=np.uint8)
    sq = 70
    for r in range(8):
        for c in range(10):
            if (r + c) % 2 == 0:
                x0, y0 = 120 + c * sq, 100 + r * sq
                board[y0 : y0 + sq, x0 : x0 + sq] = 20
    res_board = fa.analyze(board)
    assert len(res_board) == 1 and res_board[0].status == "CALIBRATION_BOARD_DETECTED"
