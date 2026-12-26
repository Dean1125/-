"""亚像素边缘精定位与鲁棒几何拟合工具（ROI 梯度重心 + 法线抛物线插值 + RANSAC/几何最小二乘）。"""

from typing import Tuple
import cv2
import numpy as np

from .geometry import fit_circle_ransac


def refine_contour_subpixel(
    gray: np.ndarray, contour: np.ndarray, max_points: int = 800
) -> np.ndarray:
    """
    基于局部 ROI 梯度重心法对轮廓点进行亚像素精定位，返回 Nx2 float64 坐标。
    """
    pts = contour.reshape(-1, 2)
    if pts.shape[0] < 5:
        return pts.astype(np.float64)

    if pts.shape[0] > max_points:
        step = max(1, pts.shape[0] // max_points)
        pts = pts[::step]

    h, w = gray.shape[:2]
    x_min = max(0, int(np.min(pts[:, 0])) - 3)
    y_min = max(0, int(np.min(pts[:, 1])) - 3)
    x_max = min(w, int(np.max(pts[:, 0])) + 4)
    y_max = min(h, int(np.max(pts[:, 1])) + 4)

    roi = gray[y_min:y_max, x_min:x_max]
    if roi.shape[0] < 5 or roi.shape[1] < 5:
        return pts.astype(np.float64)

    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    lx = pts[:, 0].astype(np.int32) - x_min
    ly = pts[:, 1].astype(np.int32) - y_min
    rh, rw = roi.shape
    valid = (lx >= 1) & (lx < rw - 1) & (ly >= 1) & (ly < rh - 1)

    refined = pts.astype(np.float64)
    if not np.any(valid):
        return refined

    vx = lx[valid]
    vy = ly[valid]

    ox_num = np.zeros(vx.shape[0], dtype=np.float64)
    oy_num = np.zeros(vx.shape[0], dtype=np.float64)
    total = np.zeros(vx.shape[0], dtype=np.float64)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w_val = mag[vy + dy, vx + dx].astype(np.float64)
            total += w_val
            if dx != 0:
                ox_num += dx * w_val
            if dy != 0:
                oy_num += dy * w_val

    nz = total > 1e-6
    ox = np.zeros_like(total)
    oy = np.zeros_like(total)
    ox[nz] = ox_num[nz] / total[nz]
    oy[nz] = oy_num[nz] / total[nz]

    refined_valid = refined[valid]
    refined_valid[:, 0] = vx + x_min + ox
    refined_valid[:, 1] = vy + y_min + oy
    refined[valid] = refined_valid
    return refined


def _algebric_circle(points: np.ndarray) -> Tuple[float, float, float]:
    x = points[:, 0]
    y = points[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x ** 2 + y ** 2)
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = float(-c[0] / 2.0)
    cy = float(-c[1] / 2.0)
    radius = float(np.sqrt(max(0.0, cx ** 2 + cy ** 2 - c[2])))
    return cx, cy, radius


def fit_circle_subpixel(points: np.ndarray) -> Tuple[float, float, float, float]:
    """
    鲁棒 RANSAC + 几何最小二乘亚像素圆拟合。
    自动剔除边缘灰尘、缺口、毛刺异常点，返回 (cx, cy, radius, roundness_err)。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 6:
        raise ValueError(f"圆拟合有效边缘点不足 ({pts.shape[0]} < 6)")

    # Estimate scale-adaptive RANSAC threshold (~1.5% of rough radius, clamped)
    cx0, cy0, r0 = _algebric_circle(pts)
    thr = max(0.03, min(2.5, r0 * 0.04)) if r0 > 0 else 1.5
    c2d = fit_circle_ransac(pts, iterations=200, threshold=thr)
    dists = np.hypot(pts[:, 0] - c2d.cx, pts[:, 1] - c2d.cy)
    res = np.abs(dists - c2d.radius)
    # Use 95th-5th percentile spread or RMS-based roundness to stay immune to isolated outliers
    inlier_res = res[res <= thr * 1.5]
    if inlier_res.size >= 6:
        roundness_err = float(np.max(inlier_res) - np.min(inlier_res))
    else:
        roundness_err = float(c2d.rms_residual * 2.0)
    return float(c2d.cx), float(c2d.cy), float(c2d.radius), roundness_err


def _erf_approx(x: np.ndarray) -> np.ndarray:
    """Fast vectorized erf(x) via Abramowitz-Stegun 7.1.26 (max abs error < 1.5e-7)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t * np.exp(-ax * ax)
    return sign * y


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation directly on uint8 or float32 image (avoids full-frame cast)."""
    h, w = img.shape[:2]
    x = np.clip(xs, 0.0, w - 1.001)
    y = np.clip(ys, 0.0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    v00 = img[y0, x0].astype(np.float64)
    v10 = img[y0, x1].astype(np.float64)
    v01 = img[y1, x0].astype(np.float64)
    v11 = img[y1, x1].astype(np.float64)
    return (
        v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
    )


def _bicubic_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized Catmull-Rom bicubic interpolation (eliminates bilinear pixel-locking)."""
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return _bilinear_sample(img, xs, ys)
    x = np.clip(xs, 1.0, w - 2.001)
    y = np.clip(ys, 1.0, h - 2.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = x - x0
    fy = y - y0

    fx2 = fx * fx
    fx3 = fx2 * fx
    wx0 = -0.5 * fx3 + fx2 - 0.5 * fx
    wx1 = 1.5 * fx3 - 2.5 * fx2 + 1.0
    wx2 = -1.5 * fx3 + 2.0 * fx2 + 0.5 * fx
    wx3 = 0.5 * fx3 - 0.5 * fx2

    fy2 = fy * fy
    fy3 = fy2 * fy
    wy0 = -0.5 * fy3 + fy2 - 0.5 * fy
    wy1 = 1.5 * fy3 - 2.5 * fy2 + 1.0
    wy2 = -1.5 * fy3 + 2.0 * fy2 + 0.5 * fy
    wy3 = 0.5 * fy3 - 0.5 * fy2

    xm1, xp1, xp2 = x0 - 1, x0 + 1, x0 + 2
    ym1, yp1, yp2 = y0 - 1, y0 + 1, y0 + 2

    r0 = wx0 * img[ym1, xm1] + wx1 * img[ym1, x0] + wx2 * img[ym1, xp1] + wx3 * img[ym1, xp2]
    r1 = wx0 * img[y0, xm1] + wx1 * img[y0, x0] + wx2 * img[y0, xp1] + wx3 * img[y0, xp2]
    r2 = wx0 * img[yp1, xm1] + wx1 * img[yp1, x0] + wx2 * img[yp1, xp1] + wx3 * img[yp1, xp2]
    r3 = wx0 * img[yp2, xm1] + wx1 * img[yp2, x0] + wx2 * img[yp2, xp1] + wx3 * img[yp2, xp2]
    return wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3


def refine_edge_points_subpixel(
    gray_f: np.ndarray,
    points_uv: np.ndarray,
    normals_uv: np.ndarray,
    half_window_px: float = 5.0,
    step_px: float = 0.5,
    min_gradient: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """沿法线粗定位 + 双三次插值 + 1D Erf 光学阶跃边缘模型高斯-牛顿亚像素精定位。"""
    pts = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
    norms = np.asarray(normals_uv, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts, np.zeros(0, dtype=bool)
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = norms / np.where(n_len < 1e-9, 1.0, n_len)

    # 1. Fast coarse normal profile peak + gradient-squared centroid (robust initial guess & fallback)
    s_vals = np.arange(-half_window_px, half_window_px + 1e-6, step_px, dtype=np.float64)
    sx = pts[:, 0:1] + norms[:, 0:1] * s_vals[None, :]
    sy = pts[:, 1:2] + norms[:, 1:2] * s_vals[None, :]
    intensities = _bilinear_sample(gray_f, sx, sy)
    grad = np.abs(intensities[:, 2:] - intensities[:, :-2]) / (2.0 * step_px)
    s_inner = s_vals[1:-1]

    peak_idx = np.argmax(grad, axis=1)
    row_idx = np.arange(len(pts))
    peak_grad = grad[row_idx, peak_idx]
    valid = (peak_grad >= min_gradient) & (peak_idx > 0) & (peak_idx < grad.shape[1] - 1)

    refined = pts.copy()
    if not np.any(valid):
        return refined[valid], valid

    idx_grid = np.arange(grad.shape[1])[None, :]
    near_peak = np.abs(idx_grid - peak_idx[:, None]) <= int(round(2.5 / step_px))
    strong = grad >= (0.35 * peak_grad[:, None])
    w = np.where(near_peak & strong, grad ** 2, 0.0)
    w_sum = np.sum(w, axis=1)
    valid = valid & (w_sum > 1e-9)
    if not np.any(valid):
        return refined[valid], valid

    v_idx = np.where(valid)[0]
    s_init = np.sum(w[v_idx] * s_inner[None, :], axis=1) / w_sum[v_idx]

    # 2. Symmetric local bicubic window centered at s_init + vectorized 1D Erf Gauss-Newton fit
    loc_half = min(3.5, max(2.0, half_window_px - 0.5))
    u_rel = np.arange(-loc_half, loc_half + 1e-6, 0.5, dtype=np.float64)
    s_loc = s_init[:, None] + u_rel[None, :]
    sx_l = pts[v_idx, 0:1] + norms[v_idx, 0:1] * s_loc
    sy_l = pts[v_idx, 1:2] + norms[v_idx, 1:2] * s_loc
    y_obs = _bicubic_sample(gray_f, sx_l, sy_l)

    n_pts = y_obs.shape[0]
    A = np.mean(y_obs[:, :3], axis=1)
    B = np.mean(y_obs[:, -3:], axis=1) - A
    pg_v = peak_grad[v_idx]
    sigma = np.clip(np.abs(B) / np.maximum(np.sqrt(2.0 * np.pi) * pg_v, 1e-3), 0.45, 3.0)
    ds = np.zeros(n_pts, dtype=np.float64)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    inv_sqrt2pi = 1.0 / np.sqrt(2.0 * np.pi)
    inv_sqrtpi = 1.0 / np.sqrt(np.pi)
    eye4 = np.eye(4, dtype=np.float64)[None, :, :] * 1e-3

    for _ in range(5):
        inv_sig = 1.0 / np.maximum(sigma, 0.25)
        z = (u_rel[None, :] - ds[:, None]) * (inv_sqrt2 * inv_sig[:, None])
        phi = 0.5 * (1.0 + _erf_approx(z))
        res = y_obs - (A[:, None] + B[:, None] * phi)

        exp_z2 = np.exp(-z * z)
        jA = np.ones_like(z)
        jB = phi
        jds = -B[:, None] * inv_sqrt2pi * inv_sig[:, None] * exp_z2
        jsig = -B[:, None] * inv_sqrtpi * inv_sig[:, None] * z * exp_z2

        J = np.stack([jA, jB, jds, jsig], axis=2)
        JTJ = np.einsum("nmi,nmj->nij", J, J) + eye4
        JTr = np.einsum("nmi,nm->ni", J, res)
        try:
            step = np.linalg.solve(JTJ, JTr[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break

        A = A + np.clip(step[:, 0], -50.0, 50.0)
        B = B + np.clip(step[:, 1], -80.0, 80.0)
        ds = np.clip(ds + np.clip(step[:, 2], -0.6, 0.6), -1.2, 1.2)
        sigma = np.clip(sigma + np.clip(step[:, 3], -0.5, 0.5), 0.30, 4.0)

    ok_erf = (np.abs(B) >= min_gradient * 1.2) & (np.abs(ds) < 1.1) & np.isfinite(ds)
    s_final = np.where(ok_erf, s_init + ds, s_init)

    refined[v_idx, 0] = pts[v_idx, 0] + norms[v_idx, 0] * s_final
    refined[v_idx, 1] = pts[v_idx, 1] + norms[v_idx, 1] * s_final
    return refined[valid], valid
