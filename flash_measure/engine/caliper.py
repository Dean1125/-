"""V3.0 阶段一：交互式测量卡尺（Line / Arc / Circle Caliper）与无治具局部坐标系跟随算法。

所有几何拟合与残差均在畸变矫正并由 Homography 映射后的物理平面坐标系（mm）中完成。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator
from flash_measure.engine.geometry import Circle2D, Line2D, fit_circle_ransac, fit_line_ransac
from flash_measure.engine.subpixel_edge import _bilinear_sample


class CaliperType(str, Enum):
    LINE = "line"
    ARC = "arc"
    CIRCLE = "circle"


class EdgePolarity(str, Enum):
    DARK_TO_LIGHT = "DARK_TO_LIGHT"
    LIGHT_TO_DARK = "LIGHT_TO_DARK"
    ALL_EDGES = "ALL_EDGES"


class EdgeSelection(str, Enum):
    FIRST = "FIRST"
    LAST = "LAST"
    STRONGEST = "STRONGEST"


@dataclass(frozen=True)
class FixturePose:
    """工件在物理平面（mm）上的局部基准坐标系（平移 + 旋转）。"""

    origin_mm: Tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0

    def local_to_world(self, pts_local: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_local, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        rad = np.deg2rad(self.angle_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        ox, oy = float(self.origin_mm[0]), float(self.origin_mm[1])
        wx = ox + pts[:, 0] * c - pts[:, 1] * s
        wy = oy + pts[:, 0] * s + pts[:, 1] * c
        return np.column_stack([wx, wy])

    def world_to_local(self, pts_world: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        rad = np.deg2rad(-self.angle_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        dx = pts[:, 0] - float(self.origin_mm[0])
        dy = pts[:, 1] - float(self.origin_mm[1])
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        return np.column_stack([lx, ly])

    def local_angle_to_world(self, angle_local_deg: float) -> float:
        return float((angle_local_deg + self.angle_deg) % 360.0)


@dataclass
class CaliperROI:
    """绑定到工件局部基准坐标系（mm）的交互式卡尺 ROI 参数（完整支持 JSON 序列化）。"""

    caliper_id: str
    name: str
    caliper_type: str = CaliperType.LINE.value
    center_local_mm: Tuple[float, float] = (0.0, 0.0)
    # Line caliper geometry (in local mm frame):
    # angle_local_deg is the scan direction angle; the fitted edge runs perpendicular to scan direction.
    length_mm: float = 8.0
    search_width_mm: float = 2.0
    angle_local_deg: float = 0.0
    # Arc / Circle caliper geometry (in local mm frame):
    inner_radius_mm: float = 2.0
    outer_radius_mm: float = 4.0
    start_angle_local_deg: float = 0.0
    end_angle_local_deg: float = 360.0
    scan_inward: bool = False
    # 1D edge extraction & fitting parameters:
    num_rays: int = 30
    filter_type: str = "gaussian"  # "gaussian" | "box"
    filter_width: int = 3
    polarity: str = EdgePolarity.ALL_EDGES.value
    selection: str = EdgeSelection.STRONGEST.value
    grad_threshold: float = 12.0
    ransac_threshold_mm: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return {
            "caliper_id": self.caliper_id,
            "name": self.name,
            "caliper_type": str(self.caliper_type),
            "center_local_mm": [float(self.center_local_mm[0]), float(self.center_local_mm[1])],
            "length_mm": float(self.length_mm),
            "search_width_mm": float(self.search_width_mm),
            "angle_local_deg": float(self.angle_local_deg),
            "inner_radius_mm": float(self.inner_radius_mm),
            "outer_radius_mm": float(self.outer_radius_mm),
            "start_angle_local_deg": float(self.start_angle_local_deg),
            "end_angle_local_deg": float(self.end_angle_local_deg),
            "scan_inward": bool(self.scan_inward),
            "num_rays": int(self.num_rays),
            "filter_type": str(self.filter_type),
            "filter_width": int(self.filter_width),
            "polarity": str(self.polarity),
            "selection": str(self.selection),
            "grad_threshold": float(self.grad_threshold),
            "ransac_threshold_mm": float(self.ransac_threshold_mm),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaliperROI":
        c_raw = data.get("center_local_mm", [0.0, 0.0])
        cx, cy = (float(c_raw[0]), float(c_raw[1])) if isinstance(c_raw, (list, tuple)) and len(c_raw) >= 2 else (0.0, 0.0)
        return cls(
            caliper_id=str(data.get("caliper_id", "Cal_1")),
            name=str(data.get("name", data.get("caliper_id", "卡尺"))),
            caliper_type=str(data.get("caliper_type", CaliperType.LINE.value)),
            center_local_mm=(cx, cy),
            length_mm=float(data.get("length_mm", 8.0)),
            search_width_mm=float(data.get("search_width_mm", 2.0)),
            angle_local_deg=float(data.get("angle_local_deg", 0.0)),
            inner_radius_mm=float(data.get("inner_radius_mm", 2.0)),
            outer_radius_mm=float(data.get("outer_radius_mm", 4.0)),
            start_angle_local_deg=float(data.get("start_angle_local_deg", 0.0)),
            end_angle_local_deg=float(data.get("end_angle_local_deg", 360.0)),
            scan_inward=bool(data.get("scan_inward", False)),
            num_rays=max(10, min(200, int(data.get("num_rays", 30)))),
            filter_type=str(data.get("filter_type", "gaussian")),
            filter_width=max(1, int(data.get("filter_width", 3))),
            polarity=str(data.get("polarity", EdgePolarity.ALL_EDGES.value)),
            selection=str(data.get("selection", EdgeSelection.STRONGEST.value)),
            grad_threshold=float(data.get("grad_threshold", 12.0)),
            ransac_threshold_mm=float(data.get("ransac_threshold_mm", 0.05)),
        )


@dataclass
class CaliperMeasurementResult:
    """卡尺测量结果（所有几何模型与残差均以物理 mm 表达）。"""

    caliper_id: str
    name: str
    caliper_type: str
    success: bool
    error_message: str = ""
    edge_points_px: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    edge_points_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    inlier_mask: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=bool))
    line: Optional[Line2D] = None
    circle: Optional[Circle2D] = None
    rms_residual_mm: float = 0.0
    valid_ray_count: int = 0
    total_ray_count: int = 0
    measured_value_mm: Optional[float] = None
    ray_segments_px: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)


def pixels_to_world_mm(
    pts_uv: np.ndarray,
    calib_data: Optional[CalibrationData] = None,
    mm_per_pixel: float = 0.05,
    already_undistorted: bool = False,
) -> np.ndarray:
    """将图像像素点集批量映射到物理平面坐标 (mm)。"""
    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    if calib_data is not None and calib_data.is_valid and calib_data.homography is not None:
        return CameraCalibrator.pixels_to_world_batch(pts, calib_data, already_undistorted=already_undistorted)
    return pts * float(mm_per_pixel)


def world_mm_to_pixels(
    pts_mm: np.ndarray,
    calib_data: Optional[CalibrationData] = None,
    mm_per_pixel: float = 0.05,
    distort: bool = False,
) -> np.ndarray:
    """将物理平面点集 (mm) 批量反映射到图像像素坐标 (u, v)。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    if calib_data is not None and calib_data.is_valid and calib_data.homography is not None:
        H_inv = np.linalg.inv(calib_data.homography)
        undist_uv = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        if not distort:
            return undist_uv
        K_inv = np.linalg.inv(calib_data.camera_matrix)
        hom = np.column_stack([undist_uv, np.ones((len(undist_uv), 1), dtype=np.float64)])
        norm_pts = (K_inv @ hom.T).T
        obj3d = np.column_stack([norm_pts[:, 0], norm_pts[:, 1], np.ones((len(undist_uv), 1), dtype=np.float64)])
        proj, _ = cv2.projectPoints(
            obj3d, np.zeros((3, 1)), np.zeros((3, 1)), calib_data.camera_matrix, calib_data.dist_coeffs
        )
        return proj.reshape(-1, 2)
    inv_sc = 1.0 / max(float(mm_per_pixel), 1e-12)
    return pts * inv_sc


def _smooth_1d(profile: np.ndarray, filter_type: str = "gaussian", filter_width: int = 3) -> np.ndarray:
    fw = max(1, int(filter_width))
    if fw <= 1 or profile.size < 3:
        return profile
    ksize = fw if (fw % 2 == 1) else (fw + 1)
    if filter_type.lower() == "box":
        kernel = np.ones(ksize, dtype=np.float64) / float(ksize)
    else:
        sigma = max(0.5, ksize / 4.0)
        half = ksize // 2
        x = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= np.sum(kernel)
    padded = np.pad(profile, ksize // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def extract_1d_edge_subpixel(
    profile: np.ndarray,
    polarity: str = EdgePolarity.ALL_EDGES.value,
    selection: str = EdgeSelection.STRONGEST.value,
    grad_threshold: float = 12.0,
    filter_type: str = "gaussian",
    filter_width: int = 3,
) -> Optional[float]:
    """
    从 1D 灰度剖面中提取单个亚像素边缘位置（索引单位，float）。
    支持极性过滤 (DARK_TO_LIGHT / LIGHT_TO_DARK / ALL_EDGES)、
    候选筛选 (FIRST / LAST / STRONGEST) 及三点抛物线亚像素插值。
    """
    n = len(profile)
    if n < 5:
        return None
    smooth = _smooth_1d(profile.astype(np.float64), filter_type=filter_type, filter_width=filter_width)
    # Central difference 1st derivative G(x)
    grad = np.zeros(n, dtype=np.float64)
    grad[1:-1] = 0.5 * (smooth[2:] - smooth[:-2])

    pol = str(polarity).upper()
    sel = str(selection).upper()
    thr = float(grad_threshold)

    candidates: List[Tuple[int, float]] = []
    for i in range(2, n - 2):
        g = grad[i]
        if pol == EdgePolarity.DARK_TO_LIGHT.value:
            if g > thr and g >= grad[i - 1] and g >= grad[i + 1] and (g > grad[i - 1] or g > grad[i + 1]):
                candidates.append((i, abs(g)))
        elif pol == EdgePolarity.LIGHT_TO_DARK.value:
            if g < -thr and g <= grad[i - 1] and g <= grad[i + 1] and (g < grad[i - 1] or g < grad[i + 1]):
                candidates.append((i, abs(g)))
        else:
            ag = abs(g)
            if ag > thr and ag >= abs(grad[i - 1]) and ag >= abs(grad[i + 1]) and (ag > abs(grad[i - 1]) or ag > abs(grad[i + 1])):
                candidates.append((i, ag))

    if not candidates:
        return None

    if sel == EdgeSelection.FIRST.value:
        best_idx = candidates[0][0]
    elif sel == EdgeSelection.LAST.value:
        best_idx = candidates[-1][0]
    else:
        best_idx = max(candidates, key=lambda item: item[1])[0]

    # Three-point parabolic interpolation around best_idx
    g_m = abs(grad[best_idx - 1]) if pol == EdgePolarity.ALL_EDGES.value else grad[best_idx - 1]
    g_0 = abs(grad[best_idx]) if pol == EdgePolarity.ALL_EDGES.value else grad[best_idx]
    g_p = abs(grad[best_idx + 1]) if pol == EdgePolarity.ALL_EDGES.value else grad[best_idx + 1]
    denom = g_m - 2.0 * g_0 + g_p
    delta = 0.0
    if abs(denom) > 1e-9:
        delta = float(np.clip(0.5 * (g_m - g_p) / denom, -0.5, 0.5))
    return float(best_idx) + delta


def build_caliper_rays_world_mm(
    roi: CaliperROI,
    fixture: FixturePose,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """根据局部坐标系 FixturePose 生成物理平面（mm）上的卡尺采样射线起止点列表。"""
    n_rays = max(10, min(200, int(roi.num_rays)))
    cx_l, cy_l = float(roi.center_local_mm[0]), float(roi.center_local_mm[1])
    ctype = str(roi.caliper_type).lower()
    local_starts: List[Tuple[float, float]] = []
    local_ends: List[Tuple[float, float]] = []

    if ctype == CaliperType.LINE.value:
        scan_rad = np.deg2rad(roi.angle_local_deg)
        sx, sy = float(np.cos(scan_rad)), float(np.sin(scan_rad))
        # Edge tangent direction is perpendicular to scan direction
        tx, ty = -sy, sx
        half_len = max(0.1, float(roi.length_mm) * 0.5)
        half_w = max(0.1, float(roi.search_width_mm) * 0.5)
        offsets = np.linspace(-half_len, half_len, n_rays)
        for off in offsets:
            bx = cx_l + off * tx
            by = cy_l + off * ty
            local_starts.append((bx - half_w * sx, by - half_w * sy))
            local_ends.append((bx + half_w * sx, by + half_w * sy))
    else:
        r_in = max(0.05, float(min(roi.inner_radius_mm, roi.outer_radius_mm)))
        r_out = max(r_in + 0.1, float(max(roi.inner_radius_mm, roi.outer_radius_mm)))
        if ctype == CaliperType.CIRCLE.value:
            angles_deg = np.linspace(0.0, 360.0, n_rays, endpoint=False)
        else:
            a0 = float(roi.start_angle_local_deg)
            a1 = float(roi.end_angle_local_deg)
            if a1 <= a0:
                a1 += 360.0
            angles_deg = np.linspace(a0, a1, n_rays, endpoint=True)
        r_start, r_end = (r_out, r_in) if roi.scan_inward else (r_in, r_out)
        for ang in angles_deg:
            rad = np.deg2rad(ang)
            ca, sa = float(np.cos(rad)), float(np.sin(rad))
            local_starts.append((cx_l + r_start * ca, cy_l + r_start * sa))
            local_ends.append((cx_l + r_end * ca, cy_l + r_end * sa))

    world_starts = fixture.local_to_world(np.asarray(local_starts, dtype=np.float64))
    world_ends = fixture.local_to_world(np.asarray(local_ends, dtype=np.float64))
    return [(world_starts[i], world_ends[i]) for i in range(len(world_starts))]


def measure_caliper(
    image: np.ndarray,
    roi: CaliperROI,
    fixture: Optional[FixturePose] = None,
    calib_data: Optional[CalibrationData] = None,
    mm_per_pixel: float = 0.05,
    already_undistorted: bool = False,
) -> CaliperMeasurementResult:
    """
    执行单条交互式卡尺测量：
      1. 按工件局部坐标系 FixturePose 将卡尺采样线变换至世界平面 (mm) 并映射至图像像素坐标；
      2. 沿每条射线做双线性采样 + 1D 平滑 + 一阶梯度极性过滤 + 三点抛物线亚像素定位；
      3. 将检出的亚像素边缘点映射至物理平面 (mm)，使用 RANSAC + 最小二乘拟合直线或圆。
    """
    if image is None or image.size == 0:
        return CaliperMeasurementResult(roi.caliper_id, roi.name, roi.caliper_type, False, "输入图像为空")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.dtype != np.uint8:
        denom = 65535.0 if gray.dtype == np.uint16 else 255.0
        gray = np.clip((gray.astype(np.float32) / denom) * 255.0, 0, 255).astype(np.uint8)

    h, w = gray.shape[:2]
    pose = fixture if fixture is not None else FixturePose()
    rays_mm = build_caliper_rays_world_mm(roi, pose)
    starts_mm = np.asarray([r[0] for r in rays_mm], dtype=np.float64)
    ends_mm = np.asarray([r[1] for r in rays_mm], dtype=np.float64)

    distort_proj = bool(calib_data is not None and calib_data.is_valid and not already_undistorted)
    starts_px = world_mm_to_pixels(starts_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)
    ends_px = world_mm_to_pixels(ends_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)

    ray_segments_px: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    detected_px: List[Tuple[float, float]] = []

    for i in range(len(rays_mm)):
        p0, p1 = starts_px[i], ends_px[i]
        ray_segments_px.append(((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))))
        ray_len_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if ray_len_px < 3.0:
            continue
        # Sample at 0.5 px spacing for high subpixel precision
        n_steps = max(7, int(np.ceil(ray_len_px * 2.0)) + 1)
        ts = np.linspace(0.0, 1.0, n_steps)
        xs = p0[0] + ts * (p1[0] - p0[0])
        ys = p0[1] + ts * (p1[1] - p0[1])

        in_bounds = (xs >= 1.0) & (xs <= w - 2.0) & (ys >= 1.0) & (ys <= h - 2.0)
        if np.count_nonzero(in_bounds) < 5:
            continue

        profile = _bilinear_sample(gray, xs, ys)
        sub_idx = extract_1d_edge_subpixel(
            profile,
            polarity=roi.polarity,
            selection=roi.selection,
            grad_threshold=roi.grad_threshold,
            filter_type=roi.filter_type,
            filter_width=roi.filter_width,
        )
        if sub_idx is None:
            continue
        t_edge = float(sub_idx) / float(n_steps - 1)
        ex = float(p0[0] + t_edge * (p1[0] - p0[0]))
        ey = float(p0[1] + t_edge * (p1[1] - p0[1]))
        if 0.0 <= ex < w and 0.0 <= ey < h:
            detected_px.append((ex, ey))

    pts_px = np.asarray(detected_px, dtype=np.float64).reshape(-1, 2) if detected_px else np.empty((0, 2), dtype=np.float64)
    pts_mm = pixels_to_world_mm(
        pts_px, calib_data=calib_data, mm_per_pixel=mm_per_pixel, already_undistorted=already_undistorted
    )

    ctype = str(roi.caliper_type).lower()
    min_pts = 3 if ctype == CaliperType.LINE.value else 5
    if len(pts_mm) < min_pts:
        return CaliperMeasurementResult(
            caliper_id=roi.caliper_id,
            name=roi.name,
            caliper_type=ctype,
            success=False,
            error_message=f"有效边缘点不足 ({len(pts_mm)} < {min_pts})",
            edge_points_px=pts_px,
            edge_points_mm=pts_mm,
            valid_ray_count=len(pts_mm),
            total_ray_count=len(rays_mm),
            ray_segments_px=ray_segments_px,
        )

    thr = max(1e-4, float(roi.ransac_threshold_mm))
    if ctype == CaliperType.LINE.value:
        line = fit_line_ransac(pts_mm, iterations=200, threshold=thr)
        dists = line.distance_to_points(pts_mm)
        inliers = dists <= thr
        # Compute fitted span length along line direction
        proj = (pts_mm[inliers] - line.point[None, :]) @ line.direction if np.any(inliers) else np.zeros(1)
        span_mm = float(np.max(proj) - np.min(proj)) if proj.size >= 2 else 0.0
        return CaliperMeasurementResult(
            caliper_id=roi.caliper_id,
            name=roi.name,
            caliper_type=ctype,
            success=True,
            edge_points_px=pts_px,
            edge_points_mm=pts_mm,
            inlier_mask=inliers,
            line=line,
            rms_residual_mm=float(line.rms_residual),
            valid_ray_count=int(np.count_nonzero(inliers)),
            total_ray_count=len(rays_mm),
            measured_value_mm=span_mm,
            ray_segments_px=ray_segments_px,
        )

    circle = fit_circle_ransac(pts_mm, iterations=250, threshold=thr)
    radii = np.hypot(pts_mm[:, 0] - circle.cx, pts_mm[:, 1] - circle.cy)
    inliers = np.abs(radii - circle.radius) <= thr
    return CaliperMeasurementResult(
        caliper_id=roi.caliper_id,
        name=roi.name,
        caliper_type=ctype,
        success=True,
        edge_points_px=pts_px,
        edge_points_mm=pts_mm,
        inlier_mask=inliers,
        circle=circle,
        rms_residual_mm=float(circle.rms_residual),
        valid_ray_count=int(np.count_nonzero(inliers)),
        total_ray_count=len(rays_mm),
        measured_value_mm=float(circle.diameter),
        ray_segments_px=ray_segments_px,
    )
