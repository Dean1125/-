"""End-to-end verification of the 3 precision upgrades:
1. Multi-frame float32 temporal synthesis & motion/exposure guard;
2. Irregular / C-clip retaining ring & slotted disc arc/line primitive decomposition;
3. Full-FOV 2D distortion residual grid LUT (including clipped chessboard) & gauge optical edge-offset compensation.
"""

from pathlib import Path
import numpy as np

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator
from flash_measure.calibration.telecentric_calib import calibrate_2d_lut_by_chessboard
from flash_measure.engine.flash_analyzer import FlashAnalyzer
from flash_measure.workers.vispec_worker import CameraGrabThread, synthesize_temporal_frames


def test_stage1_temporal_synthesis_denoising_and_motion_guard():
    h, w = 320, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = np.hypot(xx - 160.37, yy - 159.62) - 92.45
    clean = 230.0 - 200.0 * np.clip(0.5 - d / 2.2, 0.0, 1.0)
    rng = np.random.default_rng(20261226)

    az = FlashAnalyzer(mm_per_pixel=0.01, dark_on_light=True, calibration_verified=True)
    single_vals = []
    synth_vals = []
    for _ in range(24):
        frames = [
            np.clip(np.round(clean + rng.normal(0.0, 5.5, clean.shape)), 0, 255).astype(np.uint8)
            for _ in range(4)
        ]
        single_vals.append(az.analyze(frames[-1])[0].items[0].actual_mm)
        avg_f, n_fused = synthesize_temporal_frames(frames)
        assert n_fused == 4 and avg_f.dtype == np.float32
        synth_vals.append(az.analyze(avg_f)[0].items[0].actual_mm)

    assert float(np.std(synth_vals)) < float(np.std(single_vals)) * 0.72

    # Motion guard must truncate older displaced frames
    f_ref = np.clip(np.round(clean), 0, 255).astype(np.uint8)
    f_moved = np.roll(f_ref, 6, axis=1)
    _, n_motion = synthesize_temporal_frames([f_moved, f_ref, f_ref])
    assert n_motion == 2

    # Exposure jump guard must reject frames from previous brightness setting
    f_dim = np.clip(f_ref.astype(np.int16) - 25, 0, 255).astype(np.uint8)
    _, n_exp = synthesize_temporal_frames([f_dim, f_ref])
    assert n_exp == 1

    # Rolling ring buffer inside CameraGrabThread
    grab = CameraGrabThread(cam=None)
    grab._record_recent_frame(f_ref)
    grab._record_recent_frame(f_ref)
    synth_buf, cnt_buf = grab.get_synthesized_recent_frame(max_frames=4)
    assert synth_buf is not None and cnt_buf == 2
    grab.clear_recent_frames()
    synth_empty, cnt_empty = grab.get_synthesized_recent_frame()
    assert synth_empty is None and cnt_empty == 0


def test_stage2_c_clip_and_notched_disc_arc_decomposition():
    h, w = 800, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    scale = 0.02

    # 1. Eccentric DIN-471 C-clip retaining ring (outer D=10.000mm, inner D=7.400mm, gap=1.200mm, 2 lug holes)
    d_out = np.hypot(xx - 400.3, yy - 390.4) - 250.0
    d_in = 185.0 - np.hypot(xx - 400.3, yy - 405.4)
    body = np.maximum(d_out, d_in)
    lug_l = np.hypot(xx - 340.3, yy - 592.0) - 38.0
    lug_r = np.hypot(xx - 460.3, yy - 592.0) - 38.0
    solid = np.minimum(body, np.minimum(lug_l, lug_r))
    slot = np.maximum(np.abs(xx - 400.3) - 30.0, 520.0 - yy)
    sdf = np.maximum(solid, -slot)
    h_l = 15.0 - np.hypot(xx - 340.3, yy - 595.0)
    h_r = 15.0 - np.hypot(xx - 460.3, yy - 595.0)
    sdf = np.maximum(sdf, np.maximum(h_l, h_r))
    img_clip = np.clip(235.0 - 210.0 * np.clip(0.5 - sdf / 2.0, 0.0, 1.0), 0, 255).astype(np.uint8)

    az = FlashAnalyzer(mm_per_pixel=scale, dark_on_light=True, calibration_verified=True)
    parts = az.analyze(img_clip)
    assert len(parts) == 1
    p = parts[0]
    assert p.shape_type == "异形件"
    assert p.fitted_outer_circle is None  # Must NEVER draw a fake closed circle over the C-clip gap!
    assert len(p.fitted_arcs) == 2
    items = {it.name: it.actual_mm for it in p.items}
    assert abs(items["外弧直径"] - 10.000) < 0.006
    assert abs(items["内弧直径"] - 7.400) < 0.006
    assert abs(items["开口间隙"] - 1.200) < 0.015
    assert abs(items["两孔中心距"] - 2.400) < 0.006

    # 2. Slotted disc split into 2 separate co-circular outer arcs by top & bottom keyways
    d_disc = np.hypot(xx - 400.2, yy - 400.6) - 200.0  # D = 8.000 mm
    key_top = np.maximum(np.abs(xx - 400.2) - 45.0, yy - 260.0)
    key_bot = np.maximum(np.abs(xx - 400.2) - 45.0, 540.0 - yy)
    sdf_slot_disc = np.maximum(d_disc, -np.minimum(key_top, key_bot))
    img_disc = np.clip(235.0 - 210.0 * np.clip(0.5 - sdf_slot_disc / 2.0, 0.0, 1.0), 0, 255).astype(np.uint8)
    parts_d = az.analyze(img_disc)
    assert len(parts_d) == 1
    pd = parts_d[0]
    items_d = {it.name: it.actual_mm for it in pd.items}
    assert abs(items_d["外弧直径"] - 8.000) < 0.006
    outer_arc = next(a for a in pd.fitted_arcs if a["kind"] == "outer_arc")
    assert len(outer_arc["segments_rad"]) == 2  # Two disjoint arc spans, not bridging across keyways!


def test_stage3_full_fov_2d_lut_and_gauge_edge_offset(tmp_path: Path):
    # 1. Simulate a 1200x900 FOV with radial barrel + asymmetric keystone distortion on a clipped chessboard
    h, w = 900, 1200
    true_scale = 0.02  # mm/px at center
    cx0, cy0 = w * 0.5, h * 0.5

    def _true_world_from_uv(u: np.ndarray, v: np.ndarray):
        dx = (u - cx0) / 600.0
        dy = (v - cy0) / 600.0
        r2 = dx * dx + dy * dy
        # Non-linear optical barrel + slight asymmetric decentering (~0.45 mm shift near corners!)
        xw = u * true_scale * (1.0 + 0.018 * r2 + 0.004 * dx)
        yw = v * true_scale * (1.0 + 0.018 * r2 - 0.003 * dy)
        return xw, yw

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xw_grid, yw_grid = _true_world_from_uv(xx, yy)

    # Render full-FOV clipped 2.000 mm chessboard (no outer white margin, testing Path 2 black-square lattice BFS!)
    sq_mm = 2.0
    ix = np.floor(xw_grid / sq_mm).astype(np.int32)
    iy = np.floor(yw_grid / sq_mm).astype(np.int32)
    is_black = ((ix + iy) & 1) == 0
    board_img = np.where(is_black, 30, 235).astype(np.uint8)
    import cv2

    board_img = cv2.GaussianBlur(board_img, (5, 5), 0.9)

    scale_est, desc, _vis, calib_lut = calibrate_2d_lut_by_chessboard(
        board_img, square_size_mm=sq_mm, camera_serial="SN_LUT_TEST"
    )
    assert calib_lut is not None and "2D网格LUT" in desc
    json_path = tmp_path / "calibration_SN_LUT_TEST.json"
    CameraCalibrator.save_calibration(calib_lut, str(json_path))
    reloaded = CalibrationData.load_json(str(json_path))
    assert reloaded.lut_dx_mm is not None and reloaded.lut_dy_mm is not None

    # Render two identical 3.200 mm physical circles: one at FOV center, one near upper-right corner!
    r_true_mm = 1.600  # D = 3.200 mm
    xc_c, yc_c = _true_world_from_uv(np.array(600.0), np.array(450.0))
    xc_k, yc_k = _true_world_from_uv(np.array(980.0), np.array(210.0))
    d1 = np.hypot(xw_grid - xc_c, yw_grid - yc_c) - r_true_mm
    d2 = np.hypot(xw_grid - xc_k, yw_grid - yc_k) - r_true_mm
    sdf_two = np.minimum(d1, d2)
    two_circles_img = np.clip(235.0 - 205.0 * np.clip(0.5 - sdf_two / (2.0 * true_scale), 0.0, 1.0), 0, 255).astype(np.uint8)

    # Scalar scale measurement suffers large center-vs-corner discrepancy
    az_scalar = FlashAnalyzer(mm_per_pixel=scale_est, dark_on_light=True, calibration_verified=True)
    res_scalar = az_scalar.analyze(two_circles_img)
    assert len(res_scalar) == 2
    d_scalar = [r.items[0].actual_mm for r in res_scalar]
    err_scalar_max = max(abs(d - 3.200) for d in d_scalar)

    # 2D LUT calibrated measurement eliminates field distortion across center and corner!
    az_lut = FlashAnalyzer(mm_per_pixel=scale_est, dark_on_light=True, calib_data=reloaded, calibration_verified=True)
    res_lut = az_lut.analyze(two_circles_img)
    assert len(res_lut) == 2
    d_lut = [r.items[0].actual_mm for r in res_lut]
    err_lut_max = max(abs(d - 3.200) for d in d_lut)
    assert err_lut_max < err_scalar_max * 0.25 and err_lut_max < 0.008, (d_scalar, d_lut)

    # 2. Gauge optical edge-offset compensation: outer +8.0 um, inner -5.0 um
    yy_r, xx_r = np.mgrid[0:400, 0:400].astype(np.float64)
    d_ring = np.maximum(np.hypot(xx_r - 200.2, yy_r - 199.8) - 120.0, 60.0 - np.hypot(xx_r - 201.2, yy_r - 199.8))
    ring_img = np.clip(235.0 - 205.0 * np.clip(0.5 - d_ring / 2.0, 0.0, 1.0), 0, 255).astype(np.uint8)

    az_raw = FlashAnalyzer(mm_per_pixel=0.02, dark_on_light=True, calibration_verified=True)
    az_off = FlashAnalyzer(
        mm_per_pixel=0.02, dark_on_light=True, calibration_verified=True, outer_offset_um=8.0, inner_offset_um=-5.0
    )
    m_raw = {it.name: it.actual_mm for it in az_raw.analyze(ring_img)[0].items}
    m_off = {it.name: it.actual_mm for it in az_off.analyze(ring_img)[0].items}

    assert abs((m_off["外圆直径"] - m_raw["外圆直径"]) - 0.0080) < 1e-6
    assert abs((m_off["内圆直径"] - m_raw["内圆直径"]) - (-0.0050)) < 1e-6
    assert abs((m_off["平均壁厚"] - m_raw["平均壁厚"]) - 0.0065) < 1e-6
    # Concentricity must be 100% invariant to diameter edge offsets!
    assert abs(m_off["同心度(2×圆心距)"] - m_raw["同心度(2×圆心距)"]) < 1e-9
