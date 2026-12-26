"""2D RANSAC geometric fitting (line/circle) and GD&T calculations."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Line2D:
    point: np.ndarray
    direction: np.ndarray
    normal: np.ndarray
    inlier_count: int
    total_count: int
    rms_residual: float

    def distance_to_points(self, pts: np.ndarray) -> np.ndarray:
        return np.abs((pts - self.point[None, :]) @ self.normal)

    def signed_distance_to_points(self, pts: np.ndarray) -> np.ndarray:
        return (pts - self.point[None, :]) @ self.normal


@dataclass
class Circle2D:
    cx: float
    cy: float
    radius: float
    inlier_count: int
    total_count: int
    rms_residual: float

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius


def fit_line_tls(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    direction = vt[0] / np.linalg.norm(vt[0])
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    return mean, direction, normal


def _fit_line_irls(
    pts: np.ndarray,
    p0: np.ndarray,
    d: np.ndarray,
    norm: np.ndarray,
    sigma_floor: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-stage Huber -> Tukey Biweight IRLS line polish (suppresses micro-burrs inside RANSAC band)."""
    if len(pts) < 5:
        return p0, d, norm
    for it in range(8):
        res = (pts - p0[None, :]) @ norm
        abs_r = np.abs(res)
        sigma = max(1.4826 * float(np.median(abs_r)), sigma_floor)
        if it < 3:
            delta = 1.345 * sigma
            w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        else:
            c = 4.685 * sigma
            u = abs_r / c
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        w_sum = float(np.sum(w))
        if w_sum < 1e-9 or int(np.sum(w > 1e-6)) < 3:
            break
        mean = np.sum(pts * w[:, None], axis=0) / w_sum
        centered = pts - mean[None, :]
        cov = (centered * w[:, None]).T @ centered
        _, eigvecs = np.linalg.eigh(cov)
        new_d = eigvecs[:, 1]
        new_d = new_d / max(float(np.linalg.norm(new_d)), 1e-12)
        if float(np.dot(new_d, d)) < 0.0:
            new_d = -new_d
        new_norm = np.array([-new_d[1], new_d[0]], dtype=np.float64)
        shift = float(np.linalg.norm(mean - p0)) + float(np.linalg.norm(new_d - d))
        p0, d, norm = mean, new_d, new_norm
        if shift < 1e-9:
            break
    return p0, d, norm


def fit_line_ransac(pts: np.ndarray, iterations: int = 200, threshold: float = 0.05, seed: int = 42) -> Line2D:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 2:
        raise ValueError("At least 2 points are required to fit a line")
    if n <= 3:
        p0, d, norm = fit_line_tls(pts)
        res = np.abs((pts - p0) @ norm)
        return Line2D(p0, d, norm, n, n, float(np.sqrt(np.mean(res**2))))

    rng = np.random.default_rng(seed)
    best_inliers = np.ones(n, dtype=bool)
    best_count = -1
    for _ in range(iterations):
        i1, i2 = rng.choice(n, size=2, replace=False)
        d = pts[i2] - pts[i1]
        length = np.linalg.norm(d)
        if length < 1e-9:
            continue
        norm = np.array([-d[1] / length, d[0] / length], dtype=np.float64)
        inliers = np.abs((pts - pts[i1]) @ norm) < threshold
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count, best_inliers = cnt, inliers

    inlier_pts = pts[best_inliers] if best_count >= 2 else pts
    p0, d, norm = fit_line_tls(inlier_pts)
    p0, d, norm = _fit_line_irls(inlier_pts, p0, d, norm, sigma_floor=max(threshold * 1e-3, 1e-7))
    res = np.abs((inlier_pts - p0) @ norm)
    return Line2D(p0, d, norm, len(inlier_pts), n, float(np.sqrt(np.mean(res**2))))


def _fit_circle_algebraic(pts: np.ndarray) -> Tuple[float, float, float]:
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    sol, _, _, _ = np.linalg.lstsq(A, -(x**2 + y**2), rcond=None)
    cx, cy = -0.5 * sol[0], -0.5 * sol[1]
    return float(cx), float(cy), float(np.sqrt(max(cx**2 + cy**2 - sol[2], 1e-12)))


def _fit_circle_geometric(
    pts: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    max_iter: int = 25,
    sigma_floor: float = 1e-5,
) -> Tuple[float, float, float]:
    """Geometric Gauss-Newton circle polish with Huber -> Tukey Biweight IRLS."""
    n = len(pts)
    for it in range(max_iter):
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        dist = np.maximum(np.hypot(dx, dy), 1e-9)
        res = dist - r
        if it >= 2 and n >= 8:
            abs_r = np.abs(res)
            sigma = max(1.4826 * float(np.median(abs_r)), sigma_floor)
            if it < 6:
                delta = 1.345 * sigma
                w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
            else:
                c = 4.685 * sigma
                u = abs_r / c
                w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
            if int(np.sum(w > 1e-6)) < 5:
                w = np.ones_like(res)
            sw = np.sqrt(w)
        else:
            sw = np.ones_like(res)
        J = np.column_stack([-dx / dist, -dy / dist, -np.ones_like(dist)])
        step, _, _, _ = np.linalg.lstsq(J * sw[:, None], -res * sw, rcond=None)
        cx += float(step[0])
        cy += float(step[1])
        r += float(step[2])
        if np.linalg.norm(step) < 1e-8 and it >= 8:
            break
    return cx, cy, abs(r)


def fit_circle_ransac(pts: np.ndarray, iterations: int = 250, threshold: float = 0.05, seed: int = 42) -> Circle2D:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        raise ValueError("At least 3 points are required to fit a circle")

    rng = np.random.default_rng(seed)
    best_inliers = np.ones(n, dtype=bool)
    best_count = -1
    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        temp = p2[0] ** 2 + p2[1] ** 2
        bc = (p1[0] ** 2 + p1[1] ** 2 - temp) / 2.0
        cd = (temp - p3[0] ** 2 - p3[1] ** 2) / 2.0
        det = (p1[0] - p2[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p2[1])
        if abs(det) < 1e-9:
            continue
        cx = (bc * (p2[1] - p3[1]) - cd * (p1[1] - p2[1])) / det
        cy = ((p1[0] - p2[0]) * cd - (p2[0] - p3[0]) * bc) / det
        r = np.hypot(cx - p1[0], cy - p1[1])
        inliers = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < threshold
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count, best_inliers = cnt, inliers

    inlier_pts = pts[best_inliers] if best_count >= 3 else pts
    ax, ay, ar = _fit_circle_algebraic(inlier_pts)
    cx, cy, r = _fit_circle_geometric(inlier_pts, ax, ay, ar, sigma_floor=max(threshold * 1e-3, 1e-7))
    res = np.hypot(inlier_pts[:, 0] - cx, inlier_pts[:, 1] - cy) - r
    return Circle2D(cx, cy, r, len(inlier_pts), n, float(np.sqrt(np.mean(res**2))))


def distance_between_parallel_lines(line1: Line2D, line2: Line2D, pts1: np.ndarray, pts2: np.ndarray) -> float:
    return 0.5 * (float(np.mean(line2.distance_to_points(pts1))) + float(np.mean(line1.distance_to_points(pts2))))


def angle_between_lines_deg(line1: Line2D, line2: Line2D) -> float:
    return float(np.rad2deg(np.arccos(float(np.clip(abs(np.dot(line1.direction, line2.direction)), 0.0, 1.0)))))


def line_parallelism_mm(ref_line: Line2D, line_pts: np.ndarray) -> float:
    signed = ref_line.signed_distance_to_points(line_pts)
    return float(np.max(signed) - np.min(signed))


def line_perpendicularity_mm(ref_line: Line2D, line_pts: np.ndarray) -> float:
    proj = (line_pts - line_pts[0]) @ ref_line.direction
    return float(np.max(proj) - np.min(proj))


def circle_center_distance(c1: Circle2D, c2: Circle2D) -> float:
    return float(np.hypot(c1.cx - c2.cx, c1.cy - c2.cy))


def concentricity_mm(c1: Circle2D, c2: Circle2D) -> float:
    return 2.0 * circle_center_distance(c1, c2)
