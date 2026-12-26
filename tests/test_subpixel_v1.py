"""Controllable synthetic sub-pixel edge tests (horizontal, vertical, slanted, circle, occluded arc)."""

import numpy as np

from flash_measure.engine.geometry import fit_circle_ransac, fit_line_ransac
from flash_measure.engine.subpixel_edge import refine_edge_points_subpixel


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def test_synthetic_horizontal_vertical_slanted_edges():
    h, w = 300, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    # 1. Horizontal edge at exact y = 123.37
    y_true = 123.37
    img_h = (230.0 - 190.0 * _smoothstep(-1.2, 1.2, yy - y_true)).astype(np.float32)
    xs = np.linspace(40.0, 260.0, 80)
    pts_h = np.column_stack([xs, np.full_like(xs, round(y_true) + 1.0)])
    norms_h = np.tile([0.0, 1.0], (len(pts_h), 1))
    ref_h, _ = refine_edge_points_subpixel(img_h, pts_h, norms_h, half_window_px=4.0)
    int_err = float(np.mean(np.abs(pts_h[:, 1] - y_true)))
    sub_err = float(np.mean(np.abs(ref_h[:, 1] - y_true)))
    assert sub_err < 0.03 and sub_err < int_err

    # 2. Vertical edge at exact x = 178.64
    x_true = 178.64
    img_v = (230.0 - 190.0 * _smoothstep(-1.2, 1.2, xx - x_true)).astype(np.float32)
    ys = np.linspace(40.0, 260.0, 80)
    pts_v = np.column_stack([np.full_like(ys, round(x_true) - 1.0), ys])
    norms_v = np.tile([1.0, 0.0], (len(pts_v), 1))
    ref_v, _ = refine_edge_points_subpixel(img_v, pts_v, norms_v, half_window_px=4.0)
    assert float(np.mean(np.abs(ref_v[:, 0] - x_true))) < 0.03

    # 3. Slanted edge at 32.5 degrees
    ang = np.deg2rad(32.5)
    nx, ny = np.sin(ang), -np.cos(ang)
    p0 = np.array([150.0, 150.32])
    signed = (xx - p0[0]) * nx + (yy - p0[1]) * ny
    img_s = (230.0 - 190.0 * _smoothstep(-1.2, 1.2, signed)).astype(np.float32)
    ts = np.linspace(-80.0, 80.0, 90)
    dir_v = np.array([np.cos(ang), np.sin(ang)])
    pts_s = np.round(p0[None, :] + ts[:, None] * dir_v[None, :])
    ref_s, _ = refine_edge_points_subpixel(img_s, pts_s, np.tile([nx, ny], (len(pts_s), 1)), half_window_px=4.0)
    line = fit_line_ransac(ref_s, threshold=0.2)
    perp_err = float(np.mean(line.distance_to_points(np.array([p0]))))
    assert perp_err < 0.03


def test_synthetic_circle_and_occluded_arc_ransac():
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx_t, cy_t, r_t = 200.42, 199.68, 95.35
    d = np.hypot(xx - cx_t, yy - cy_t) - r_t
    img = (230.0 - 190.0 * _smoothstep(-1.2, 1.2, -d)).astype(np.float32)

    # Full circle sampling
    thetas = np.linspace(0, 2 * np.pi, 140, endpoint=False)
    pts = np.column_stack([cx_t + np.round(r_t * np.cos(thetas)), cy_t + np.round(r_t * np.sin(thetas))])
    norms = pts - np.array([[cx_t, cy_t]])
    ref, _ = refine_edge_points_subpixel(img, pts, norms, half_window_px=4.0)
    c_full = fit_circle_ransac(ref, threshold=0.2)
    assert abs(c_full.radius - r_t) < 0.05
    assert np.hypot(c_full.cx - cx_t, c_full.cy - cy_t) < 0.05

    # Partially occluded arc (only 210 deg visible + 10% outlier burrs)
    arc_thetas = np.linspace(0, np.deg2rad(210), 100)
    arc_pts = np.column_stack([cx_t + r_t * np.cos(arc_thetas), cy_t + r_t * np.sin(arc_thetas)])
    arc_pts[:10] += 8.0  # Inject 8px burr outliers
    c_occ = fit_circle_ransac(arc_pts, iterations=300, threshold=0.5)
    assert abs(c_occ.radius - r_t) < 0.10
    assert np.hypot(c_occ.cx - cx_t, c_occ.cy - cy_t) < 0.10
