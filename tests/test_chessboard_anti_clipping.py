"""防裁切棋盘格角点检测与无留白满屏子网格标定测试。"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_measure.calibration.homography_calib import CameraCalibrator, apply_white_border_mask
from flash_measure.calibration.telecentric_calib import (
    calibrate_pixel_scale_by_chessboard,
    detect_chessboard_corners_fast,
)


def _make_clipped_full_fov_chessboard(
    width: int = 1420,
    height: int = 950,
    square_px: int = 100,
    offset_x: int = 35,
    offset_y: int = 25,
) -> np.ndarray:
    """
    构造铺满整个视野、四边均被裁出半截方格、无白色边框的棋盘格图像
    (模拟 28.5x19.0 mm 视野拍摄 100x100 mm / 2.0 mm 标定板)。
    """
    yy, xx = np.mgrid[0:height, 0:width]
    gx = (xx + offset_x) // square_px
    gy = (yy + offset_y) // square_px
    board = np.where(((gx + gy) % 2) == 0, 235, 25).astype(np.uint8)
    return board


def test_white_border_mask_preserves_interior():
    gray = np.zeros((400, 600), dtype=np.uint8)
    masked = apply_white_border_mask(gray, border_px=20)
    assert np.all(masked[:20, :] == 255)
    assert np.all(masked[-20:, :] == 255)
    assert np.all(masked[:, :20] == 255)
    assert np.all(masked[:, -20:] == 255)
    assert np.all(masked[20:-20, 20:-20] == 0)


def test_clipped_full_fov_chessboard_auto_and_10x6_subgrid():
    # Scene A: 14.2 x 9.5 squares full-FOV clipped chessboard (no white margin)
    img_full = _make_clipped_full_fov_chessboard(width=1420, height=950, square_px=100, offset_x=35, offset_y=25)

    # Auto grid detection finds the largest clean interior grid via white-border anti-clipping mask
    found, grid, corners_fast = detect_chessboard_corners_fast(img_full)
    assert found
    assert grid[0] >= 10 and grid[1] >= 6
    assert corners_fast is not None and corners_fast.shape[0] == grid[0] * grid[1]

    # Single-frame quick pixel scale (2.000 mm / 100 px = 0.02000 mm/px)
    scale, desc, _vis = calibrate_pixel_scale_by_chessboard(img_full, square_size_mm=2.0, fast_live=False)
    assert abs(scale - 0.02000) < 0.0002
    assert f"{grid[0]}x{grid[1]}" in desc

    # CameraCalibrator detects the interior grid reliably on the clipped image
    calibrator = CameraCalibrator()
    res_auto = calibrator.detect_chessboard_corners(img_full, rows=grid[1], cols=grid[0], draw_visualization=False)
    assert res_auto.success, res_auto.reason
    pts = res_auto.corners.reshape(grid[1], grid[0], 2)
    dx = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=2)
    dy = np.linalg.norm(pts[1:, :, :] - pts[:-1, :, :], axis=2)
    assert abs(float(np.median(dx)) - 100.0) < 0.2
    assert abs(float(np.median(dy)) - 100.0) < 0.2

    # Scene B: 11x7 squares (10x6 inner corners) with clipped noisy border squares on edges
    img_10x6 = _make_clipped_full_fov_chessboard(width=1180, height=780, square_px=100, offset_x=60, offset_y=60)
    res_10x6 = calibrator.detect_chessboard_corners(img_10x6, rows=6, cols=10, draw_visualization=False)
    assert res_10x6.success, res_10x6.reason
    assert res_10x6.corners is not None and res_10x6.corners.shape[0] == 60


def test_tilted_partial_fov_chessboard_multi_angle_and_subgrid_slice():
    """模拟视野照不全整块棋盘格且倾斜旋转 (-25° / 0° / +15°) 时，多角度采样均能检出并对齐同一子网格。"""
    import cv2

    sq = 96
    bw, bh = 30 * sq, 30 * sq
    yy, xx = np.mgrid[0:bh, 0:bw]
    big = np.where(((xx // sq + yy // sq) % 2) == 0, 230, 25).astype(np.uint8)

    for angle in (0.0, 15.0, -25.0):
        w, h = 1368, 912
        M = cv2.getRotationMatrix2D((bw * 0.5, bh * 0.5), angle, 1.0)
        M[0, 2] += w * 0.5 - bw * 0.5
        M[1, 2] += h * 0.5 - bh * 0.5
        fov_img = cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=230)

        found, grid, corners = detect_chessboard_corners_fast(fov_img)
        assert found, f"Failed at angle={angle}"
        assert corners is not None and corners.shape[0] == grid[0] * grid[1]

        # If preferred_grid=(7, 5) is locked from an earlier tilted shot, even larger views slice cleanly to (7, 5)
        f_pref, g_pref, c_pref = detect_chessboard_corners_fast(fov_img, preferred_grid=(7, 5))
        assert f_pref and g_pref == (7, 5)
        assert c_pref is not None and c_pref.shape[0] == 35
