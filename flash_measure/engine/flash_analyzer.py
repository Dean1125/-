"""一键闪测核心引擎：无治具多工件自动配准、法线亚像素几何拟合与公差判定。"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator
from .geometry import (
    angle_between_lines_deg,
    distance_between_parallel_lines,
    fit_circle_ransac,
    fit_line_ransac,
    line_parallelism_mm,
    line_perpendicularity_mm,
)
from .subpixel_edge import refine_contour_subpixel, refine_edge_points_subpixel


@dataclass(frozen=True)
class ToleranceSpec:
    """单项尺寸公差规范 (mm)。"""

    nominal: float
    tol_plus: float = 0.05
    tol_minus: float = -0.05

    @property
    def lsl(self) -> float:
        return self.nominal + self.tol_minus

    @property
    def usl(self) -> float:
        return self.nominal + self.tol_plus

    def is_valid(self) -> bool:
        return (
            math.isfinite(self.nominal)
            and math.isfinite(self.tol_plus)
            and math.isfinite(self.tol_minus)
            and math.isfinite(self.lsl)
            and math.isfinite(self.usl)
            and self.lsl <= self.usl
        )

    def check(self, actual_mm: float) -> Tuple[bool, float]:
        diff = actual_mm - self.nominal
        ok = self.lsl <= actual_mm <= self.usl
        return ok, diff


DEFAULT_FEATURE_ROLES: Dict[str, str] = {
    "outer_diameter": "required",
    "inner_diameter": "required",
    "width": "required",
    "height": "required",
    "hole_distance": "required",
    "outer_arc_diameter": "auxiliary",
    "inner_arc_diameter": "auxiliary",
    "gap_width": "auxiliary",
    "wall_thickness": "auxiliary",
    "concentricity": "auxiliary",
    "parallelism": "auxiliary",
    "perpendicularity": "auxiliary",
    "corner_angle": "auxiliary",
    "perimeter": "auxiliary",
    "area": "auxiliary",
}


@dataclass
class MeasureItemResult:
    """单个测量要素结果（区分 OK / NG / MEASURED / UNCONFIGURED / ERROR / CALIBRATION_REQUIRED）。"""

    name: str
    actual_mm: Optional[float]
    nominal_mm: Optional[float]
    diff_mm: Optional[float]
    tol_plus: Optional[float]
    tol_minus: Optional[float]
    is_ok: bool
    status: str = "OK"  # OK | NG | MEASURED | UNCONFIGURED | ERROR | CALIBRATION_REQUIRED
    unit: str = "mm"
    lsl: Optional[float] = None
    usl: Optional[float] = None
    fit_residual: Optional[float] = None
    coord_source: str = "pixel_scale"
    is_auxiliary: bool = False
    feature_key: str = ""
    role: str = "required"
    element_type: str = ""
    fit_method: str = ""


@dataclass
class WorkpieceResult:
    """单个工件的批量闪测结果。"""

    part_id: int
    shape_type: str
    center_px: Tuple[float, float]
    angle_deg: float
    is_ok: bool
    touches_border: bool = False
    items: List[MeasureItemResult] = field(default_factory=list)
    outer_contour: Optional[np.ndarray] = None
    inner_contours: List[np.ndarray] = field(default_factory=list)
    fitted_outer_circle: Optional[Tuple[float, float, float]] = None
    fitted_inner_circle: Optional[Tuple[float, float, float]] = None
    status: str = "OK"  # OK | NG | MEASURED | ERROR | CALIBRATION_REQUIRED
    fitted_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)
    fitted_arcs: List[Dict[str, Any]] = field(default_factory=list)
    hole_details: List[Dict[str, Any]] = field(default_factory=list)
    physical_center_mm: Optional[Tuple[float, float]] = None
    coord_source: str = "pixel_scale"
    error_message: str = ""


class FlashAnalyzer:
    """高精度一键闪测批量分析器（法线亚像素边缘 + RANSAC 直线/圆拟合 + Homography 物理坐标）。"""

    def __init__(
        self,
        mm_per_pixel: Optional[float] = 0.05,
        min_area_px: float = 1500.0,
        dark_on_light: bool = True,
        check_tolerance: bool = False,
        manual_thresh: Optional[int] = None,
        tolerances: Optional[Dict[str, ToleranceSpec]] = None,
        calib_data: Optional[CalibrationData] = None,
        calibration_verified: bool = True,
        already_undistorted: bool = True,
        feature_roles: Optional[Dict[str, str]] = None,
        outer_offset_um: float = 0.0,
        inner_offset_um: float = 0.0,
    ):
        self.mm_per_pixel = float(mm_per_pixel) if mm_per_pixel is not None else 0.0
        self.min_area_px = float(min_area_px)
        self.dark_on_light = dark_on_light
        self.check_tolerance = check_tolerance
        self.manual_thresh = manual_thresh
        self.calib_data = calib_data
        self._calibrator = CameraCalibrator()
        self.calibration_verified = calibration_verified and (
            (calib_data is not None and calib_data.is_valid)
            or (mm_per_pixel is not None and float(mm_per_pixel) > 0)
        )
        self.already_undistorted = already_undistorted
        self.outer_offset_um = float(outer_offset_um)
        self.inner_offset_um = float(inner_offset_um)
        self.last_warning: str = ""
        self.tolerances = (
            tolerances
            if tolerances is not None
            else {
                "outer_diameter": ToleranceSpec(nominal=14.10, tol_plus=0.15, tol_minus=-0.15),
                "inner_diameter": ToleranceSpec(nominal=5.65, tol_plus=0.15, tol_minus=-0.15),
                "width": ToleranceSpec(nominal=14.00, tol_plus=0.20, tol_minus=-0.20),
                "height": ToleranceSpec(nominal=14.00, tol_plus=0.20, tol_minus=-0.20),
            }
        )
        self.feature_roles: Dict[str, str] = dict(DEFAULT_FEATURE_ROLES)
        if feature_roles is not None:
            for k, r in feature_roles.items():
                self.feature_roles[k] = "auxiliary" if str(r) == "auxiliary" else "required"

    def _active_coord_source(self, img_w: int, img_h: int) -> str:
        if (
            self.calib_data is not None
            and self.calib_data.is_valid
            and self.calib_data.homography is not None
            and self.calib_data.matches_resolution(img_w, img_h)
        ):
            return "homography_world"
        if self.calibration_verified and self.mm_per_pixel > 0:
            return "undistorted_scale" if self.calib_data is not None else "pixel_scale"
        return "pixel_uncalibrated"

    def _effective_offsets_mm(self, coord_source: str) -> Tuple[float, float]:
        """Return (outer_offset_mm, inner_offset_mm) for calibrated physical measurements (0.0 in uncalibrated px mode)."""
        if coord_source == "pixel_uncalibrated":
            return 0.0, 0.0
        out_um = self.outer_offset_um
        in_um = self.inner_offset_um
        if out_um == 0.0 and in_um == 0.0 and self.calib_data is not None:
            out_um = float(getattr(self.calib_data, "outer_offset_um", 0.0))
            in_um = float(getattr(self.calib_data, "inner_offset_um", 0.0))
        return float(out_um) * 1e-3, float(in_um) * 1e-3

    def _to_physical_points(self, pts_uv: np.ndarray, coord_source: str) -> np.ndarray:
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        if coord_source == "homography_world" and self.calib_data is not None:
            undist_flag = getattr(self, "_tmp_already_undistorted", self.already_undistorted)
            return CameraCalibrator.pixels_to_world_batch(
                pts, self.calib_data, already_undistorted=undist_flag
            )
        if coord_source in ("undistorted_scale", "pixel_scale"):
            return pts * float(self.mm_per_pixel)
        return pts  # uncalibrated pixels

    def _resolve_role(self, key: str, is_auxiliary: bool = False) -> str:
        if key in self.feature_roles:
            return "auxiliary" if self.feature_roles[key] == "auxiliary" else "required"
        return "auxiliary" if is_auxiliary else "required"

    @staticmethod
    def _infer_element_and_fit(key: str, label: str, fit_residual: Optional[float]) -> Tuple[str, str]:
        if "arc_diameter" in key or "弧" in label:
            return "圆弧", "RANSAC圆弧拟合"
        if key == "gap_width" or "间隙" in label:
            return "间隙", "亚像素卡口最小距"
        if "diameter" in key or "圆" in label or ("孔" in label and "距" not in label):
            return "圆", ("RANSAC圆拟合" if fit_residual is not None else "轮廓等效圆")
        if key in ("width", "height", "side_length"):
            if "对边" in label or "对角" in label:
                return "六边形", ("RANSAC直边拟合" if fit_residual is not None else "多边形顶点")
            return "直线/边长", ("法线亚像素直边" if fit_residual is not None else "最小外接矩形")
        if "distance" in key or "距" in label:
            return "距离", "圆心欧氏距"
        if "concentricity" in key or "同心度" in label:
            return "同心度", "2×圆心距"
        if "parallelism" in key:
            return "平行度", "RANSAC基准线距"
        if "perpendicularity" in key:
            return "垂直度", "RANSAC正交投影"
        if "angle" in key or "夹角" in label:
            return "角度", "直线方向夹角"
        if "wall_thickness" in key:
            return "壁厚", "同心半径差"
        if "perimeter" in key or "area" in key:
            return "轮廓", "物理轮廓积分"
        return "几何", "亚像素拟合"

    def _eval_item(
        self,
        key: str,
        label: str,
        actual_val: Optional[float],
        coord_source: str,
        fit_residual: Optional[float] = None,
        is_area: bool = False,
        is_auxiliary: bool = False,
    ) -> MeasureItemResult:
        role = self._resolve_role(key, is_auxiliary)
        is_aux_flag = role == "auxiliary"
        uncal = coord_source == "pixel_uncalibrated"
        unit = ("px²" if is_area else "px") if uncal else ("mm²" if is_area else "mm")
        elem_type, fit_meth = self._infer_element_and_fit(key, label, fit_residual)

        if actual_val is None or not np.isfinite(actual_val):
            spec = self.tolerances.get(key) if self.check_tolerance else None
            spec_ok = spec is not None and spec.is_valid()
            return MeasureItemResult(
                name=label,
                actual_mm=None,
                nominal_mm=spec.nominal if spec_ok else None,
                diff_mm=None,
                tol_plus=spec.tol_plus if spec_ok else None,
                tol_minus=spec.tol_minus if spec_ok else None,
                lsl=spec.lsl if spec_ok else None,
                usl=spec.usl if spec_ok else None,
                is_ok=False,
                status="ERROR",
                unit=unit,
                fit_residual=fit_residual,
                coord_source=coord_source,
                is_auxiliary=is_aux_flag,
                feature_key=key,
                role=role,
                element_type=elem_type,
                fit_method=fit_meth,
            )

        if uncal:
            return MeasureItemResult(
                name=label, actual_mm=float(actual_val), nominal_mm=None, diff_mm=None,
                tol_plus=None, tol_minus=None, is_ok=False,
                status="CALIBRATION_REQUIRED", unit=unit, fit_residual=fit_residual, coord_source=coord_source,
                is_auxiliary=is_aux_flag, feature_key=key, role=role,
                element_type=elem_type, fit_method=fit_meth,
            )

        if not self.check_tolerance:
            return MeasureItemResult(
                name=label, actual_mm=float(actual_val), nominal_mm=None, diff_mm=None,
                tol_plus=None, tol_minus=None, is_ok=False,
                status="MEASURED", unit=unit, fit_residual=fit_residual, coord_source=coord_source,
                is_auxiliary=is_aux_flag, feature_key=key, role=role,
                element_type=elem_type, fit_method=fit_meth,
            )

        spec = self.tolerances.get(key)
        if spec is None or not spec.is_valid():
            return MeasureItemResult(
                name=label, actual_mm=float(actual_val), nominal_mm=None, diff_mm=None,
                tol_plus=None, tol_minus=None, is_ok=False,
                status="UNCONFIGURED", unit=unit, fit_residual=fit_residual, coord_source=coord_source,
                is_auxiliary=is_aux_flag, feature_key=key, role=role,
                element_type=elem_type, fit_method=fit_meth,
            )

        ok, diff = spec.check(float(actual_val))
        return MeasureItemResult(
            name=label,
            actual_mm=float(actual_val),
            nominal_mm=spec.nominal,
            diff_mm=diff,
            tol_plus=spec.tol_plus,
            tol_minus=spec.tol_minus,
            is_ok=ok,
            status="OK" if ok else "NG",
            unit=unit,
            lsl=spec.lsl,
            usl=spec.usl,
            fit_residual=fit_residual,
            coord_source=coord_source,
            is_auxiliary=is_aux_flag,
            feature_key=key,
            role=role,
            element_type=elem_type,
            fit_method=fit_meth,
        )

    @staticmethod
    def aggregate_workpiece_status(items: List[MeasureItemResult]) -> str:
        """严格聚合整件状态：ERROR > CALIBRATION_REQUIRED > NG(必要) > UNCONFIGURED(必要) > MEASURED(必要) > OK(全部必要通过)。"""
        if not items:
            return "ERROR"
        all_statuses = {it.status for it in items}
        if "ERROR" in all_statuses:
            return "ERROR"
        if "CALIBRATION_REQUIRED" in all_statuses:
            return "CALIBRATION_REQUIRED"
        required = [it for it in items if it.role != "auxiliary" and not it.is_auxiliary]
        if not required:
            return "UNCONFIGURED"
        req_statuses = {it.status for it in required}
        if "NG" in req_statuses:
            return "NG"
        if "UNCONFIGURED" in req_statuses:
            return "UNCONFIGURED"
        if "MEASURED" in req_statuses:
            return "MEASURED"
        if req_statuses == {"OK"}:
            return "OK"
        return "UNCONFIGURED"

    @staticmethod
    def _classify_shape(
        cnt: np.ndarray, area: float, peri_px: float, short_px: float, long_px: float,
    ) -> Tuple[str, Optional[float]]:
        circularity = float(4.0 * np.pi * area / (peri_px * peri_px + 1e-5))
        rectangularity = float(area / (short_px * long_px + 1e-5))
        aspect = float(long_px / max(short_px, 1e-5))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        hull_peri = float(cv2.arcLength(hull, True))
        hull_circ = float(4.0 * np.pi * hull_area / (hull_peri * hull_peri + 1e-5))
        solidity = float(area / max(hull_area, 1e-5))

        approx = cv2.approxPolyDP(cnt, 0.025 * peri_px, True)
        approx_fine = cv2.approxPolyDP(cnt, 0.012 * peri_px, True)
        n_verts = len(approx)
        n_fine = len(approx_fine)

        def _mean_edge_px(poly: np.ndarray) -> float:
            pts = poly.reshape(-1, 2).astype(np.float64)
            rolled = np.roll(pts, -1, axis=0)
            return float(np.median(np.hypot(pts[:, 0] - rolled[:, 0], pts[:, 1] - rolled[:, 1])))

        # Use convex-hull circularity so 20MP CHAIN_APPROX_NONE staircase perimeter noise never demotes large circles to 8-gons,
        # while solidity >= 0.92 still strictly blocks concave C-clips / notched discs.
        if (
            solidity >= 0.92
            and hull_circ >= 0.90
            and (n_fine >= 9 or hull_circ >= 0.96 or circularity >= 0.89)
            and n_verts >= 7
            and aspect <= 1.12
        ):
            return "圆形", None
        if n_verts == 3 and solidity >= 0.88:
            return "三角形", _mean_edge_px(approx)
        if n_verts == 4 and rectangularity >= 0.84:
            if aspect <= 1.08:
                return "正方形", _mean_edge_px(approx)
            return "矩形", None
        if n_verts == 5 and solidity >= 0.88:
            return "五边形", _mean_edge_px(approx)
        if n_verts == 6 and n_fine <= 8 and solidity >= 0.88:
            return "六边形", _mean_edge_px(approx)
        if aspect >= 1.35 and solidity >= 0.92 and n_verts >= 6:
            return "腰形", None
        if n_verts in (7, 8) and solidity >= 0.90:
            return f"{n_verts}边形", _mean_edge_px(approx)
        return "异形件", None

    def _fit_circle_subpixel_phys(
        self, gray_f: np.ndarray, cnt: np.ndarray, coord_source: str,
    ) -> Tuple[bool, float, float, float, float, float, float]:
        """
        法线方向亚像素边缘提取 -> 物理坐标转换 -> RANSAC 几何圆拟合。
        返回 (fit_ok, cx_px, cy_px, r_px, diam_phys, cx_phys, cy_phys, residual_phys) -> packed in tuple.
        """
        pts = cnt.reshape(-1, 2).astype(np.float64)
        if len(pts) < 12:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        step = max(1, len(pts) // 180)
        sample = pts[::step]
        center_est = np.mean(sample, axis=0)
        normals = sample - center_est[None, :]
        refined_uv, _ = refine_edge_points_subpixel(gray_f, sample, normals, half_window_px=4.5, min_gradient=10.0)
        if len(refined_uv) < 8:
            return False, float(center_est[0]), float(center_est[1]), 0.0, 0.0, 0.0, 0.0

        # Pixel-space circle for overlay drawing
        px_thr = max(1.0, float(np.mean(np.linalg.norm(refined_uv - center_est, axis=1))) * 0.04)
        c_px = fit_circle_ransac(refined_uv, iterations=180, threshold=px_thr)

        # Physical-space circle (map points to physical plane BEFORE fitting)
        pts_phys = self._to_physical_points(refined_uv, coord_source)
        scale_est = float(np.mean(np.linalg.norm(pts_phys - np.mean(pts_phys, axis=0), axis=1)))
        phys_thr = max(0.03, scale_est * 0.04)
        c_phys = fit_circle_ransac(pts_phys, iterations=180, threshold=phys_thr)

        fit_ok = (c_phys.inlier_count >= 8) and (c_phys.radius > 0) and (c_phys.rms_residual < c_phys.radius * 0.12)
        return (
            fit_ok,
            float(c_px.cx),
            float(c_px.cy),
            float(c_px.radius),
            float(c_phys.diameter),
            float(c_phys.rms_residual),
            float(c_phys.cx),
        )

    def _fit_circle_full(
        self, gray: np.ndarray, gray_f: np.ndarray, cnt: np.ndarray, coord_source: str,
    ) -> Dict[str, Any]:
        pts = cnt.reshape(-1, 2).astype(np.float64)
        if len(pts) < 12:
            return {"fit_ok": False}
        w_img = gray_f.shape[1]
        half_win = max(6.0, w_img / 450.0)
        sample = pts[::max(1, len(pts) // 180)]
        center_est = np.mean(sample, axis=0)
        normals = sample - center_est[None, :]
        refined_uv, _ = refine_edge_points_subpixel(
            gray_f, sample, normals, half_window_px=half_win, min_gradient=6.0
        )
        if len(refined_uv) < 12:
            refined_uv = refine_contour_subpixel(gray, cnt, max_points=240)
        if len(refined_uv) < 8:
            return {"fit_ok": False}

        px_thr = max(1.0, float(np.mean(np.linalg.norm(refined_uv - center_est, axis=1))) * 0.04)
        c_px = fit_circle_ransac(refined_uv, iterations=180, threshold=px_thr)
        pts_phys = self._to_physical_points(refined_uv, coord_source)
        scale_est = float(np.mean(np.linalg.norm(pts_phys - np.mean(pts_phys, axis=0), axis=1)))
        phys_thr = max(0.03, scale_est * 0.04)
        c_phys = fit_circle_ransac(pts_phys, iterations=180, threshold=phys_thr)

        # Check angular span (reject tiny spurious arcs < 90 deg) & true circularity (detect occluded/indented/non-circular holes)
        angles = np.arctan2(refined_uv[:, 1] - c_px.cy, refined_uv[:, 0] - c_px.cx)
        hist, _ = np.histogram(angles, bins=12, range=(-np.pi, np.pi))
        occupied_bins = int(np.sum(hist > 0))
        fit_ok = (c_phys.inlier_count >= 8) and (c_phys.radius > 0) and (c_phys.rms_residual < c_phys.radius * 0.15) and (occupied_bins >= 4)

        h_area = float(cv2.contourArea(cnt))
        h_hull = cv2.convexHull(cnt)
        h_hull_area = float(cv2.contourArea(h_hull))
        h_hull_peri = float(cv2.arcLength(h_hull, True))
        h_solidity = float(h_area / max(h_hull_area, 1e-5))
        h_hull_circ = float(4.0 * np.pi * h_hull_area / (h_hull_peri * h_hull_peri + 1e-5))
        inlier_ratio = float(c_px.inlier_count) / float(max(1, c_px.total_count))
        is_circular = bool(fit_ok and h_solidity >= 0.90 and h_hull_circ >= 0.88 and inlier_ratio >= 0.72)
        return {
            "fit_ok": fit_ok,
            "is_circular": is_circular,
            "cx_px": float(c_px.cx), "cy_px": float(c_px.cy), "r_px": float(c_px.radius),
            "cx_mm": float(c_phys.cx), "cy_mm": float(c_phys.cy),
            "diameter": float(c_phys.diameter), "residual": float(c_phys.rms_residual),
        }

    def _measure_rect_subpixel(
        self, gray_f: np.ndarray, cnt: np.ndarray, coord_source: str,
    ) -> Optional[Dict[str, Any]]:
        """minAreaRect 仅作初定位，四边分区法线亚像素定位 + RANSAC 直线拟合求对边距离。"""
        pts = cnt.reshape(-1, 2).astype(np.float64)
        (rcx, rcy), (rw, rh), rangle = cv2.minAreaRect(cnt.astype(np.float32))
        if rw < 10 or rh < 10:
            return None
        theta = np.deg2rad(rangle)
        c, s = np.cos(theta), np.sin(theta)
        u_loc = c * (pts[:, 0] - rcx) + s * (pts[:, 1] - rcy)
        v_loc = -s * (pts[:, 0] - rcx) + c * (pts[:, 1] - rcy)

        sides = [
            ("top", (v_loc < -0.35 * rh) & (np.abs(u_loc) < 0.36 * rw), np.array([s, -c])),
            ("bottom", (v_loc > 0.35 * rh) & (np.abs(u_loc) < 0.36 * rw), np.array([-s, c])),
            ("left", (u_loc < -0.35 * rw) & (np.abs(v_loc) < 0.36 * rh), np.array([-c, -s])),
            ("right", (u_loc > 0.35 * rw) & (np.abs(v_loc) < 0.36 * rh), np.array([c, s])),
        ]
        lines_phys, pts_phys_map, line_segs_px = {}, {}, []
        for name, mask, nvec in sides:
            spts = pts[mask]
            if len(spts) < 10:
                return None
            half_win = max(6.0, gray_f.shape[1] / 450.0)
            sample = spts[::max(1, len(spts) // 140)]
            refined_uv, _ = refine_edge_points_subpixel(
                gray_f, sample, np.tile(nvec, (len(sample), 1)), half_window_px=half_win, min_gradient=6.0
            )
            if len(refined_uv) < 6:
                return None
            l_px = fit_line_ransac(refined_uv, iterations=120, threshold=1.5)
            proj = (refined_uv - l_px.point) @ l_px.direction
            p1 = l_px.point + np.min(proj) * l_px.direction
            p2 = l_px.point + np.max(proj) * l_px.direction
            line_segs_px.append(((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))))

            p_phys = self._to_physical_points(refined_uv, coord_source)
            pts_phys_map[name] = p_phys
            thr_phys = max(0.03, float(np.ptp(p_phys[:, 0]) + np.ptp(p_phys[:, 1])) * 0.004)
            lines_phys[name] = fit_line_ransac(p_phys, iterations=150, threshold=thr_phys)

        d_tb = distance_between_parallel_lines(lines_phys["top"], lines_phys["bottom"], pts_phys_map["top"], pts_phys_map["bottom"])
        d_lr = distance_between_parallel_lines(lines_phys["left"], lines_phys["right"], pts_phys_map["left"], pts_phys_map["right"])
        short_val, long_val = min(d_tb, d_lr), max(d_tb, d_lr)
        par_tb = line_parallelism_mm(lines_phys["top"], pts_phys_map["bottom"])
        par_lr = line_parallelism_mm(lines_phys["left"], pts_phys_map["right"])
        parallelism_val = float(max(par_tb, par_lr))
        perp_l = line_perpendicularity_mm(lines_phys["top"], pts_phys_map["left"])
        perp_r = line_perpendicularity_mm(lines_phys["top"], pts_phys_map["right"])
        perpendicularity_val = float(max(perp_l, perp_r))
        ang_l = angle_between_lines_deg(lines_phys["top"], lines_phys["left"])
        ang_r = angle_between_lines_deg(lines_phys["top"], lines_phys["right"])
        corner_angle_deg = float(0.5 * (ang_l + ang_r))
        res = float(np.mean([l.rms_residual for l in lines_phys.values()]))
        return {
            "short": short_val,
            "long": long_val,
            "residual": res,
            "lines_px": line_segs_px,
            "parallelism": parallelism_val,
            "perpendicularity": perpendicularity_val,
            "corner_angle_deg": corner_angle_deg,
        }

    def _measure_hex_s_e(
        self, gray_f: np.ndarray, cnt: np.ndarray, peri_px: float,
        fallback_short: float, fallback_long: float, coord_source: str,
    ) -> Dict[str, Any]:
        """对六边形/六角螺母进行亚像素直边拟合，输出对边宽 S、对角长 e 与拟合线段。"""
        approx = cv2.approxPolyDP(cnt, 0.025 * peri_px, True)
        pts = cnt.reshape(-1, 2).astype(np.float64)
        m = cv2.moments(cnt)
        cx_px = float(m["m10"] / m["m00"]) if m["m00"] > 1e-6 else float(np.mean(pts[:, 0]))
        cy_px = float(m["m01"] / m["m00"]) if m["m00"] > 1e-6 else float(np.mean(pts[:, 1]))

        if len(approx) != 6:
            found_approx = None
            for eps in (0.02, 0.03, 0.015, 0.035, 0.04, 0.05):
                cand = cv2.approxPolyDP(cnt, eps * peri_px, True)
                if len(cand) == 6:
                    found_approx = cand
                    break
            if found_approx is None:
                hull = cv2.convexHull(cnt)
                hull_peri = float(cv2.arcLength(hull, True))
                for eps in (0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06):
                    cand = cv2.approxPolyDP(hull, eps * hull_peri, True)
                    if len(cand) == 6:
                        found_approx = cand
                        break
            if found_approx is not None:
                approx = found_approx

        if len(approx) != 6:
            scale = 1.0 if coord_source == "pixel_uncalibrated" else self.mm_per_pixel
            return {"s": fallback_short * scale, "e": fallback_long * scale, "cx_px": cx_px, "cy_px": cy_px, "lines_px": [], "residual": 0.0}

        verts = approx.reshape(6, 2).astype(np.float64)
        # Sort 6 vertices consistently CCW around centroid
        raw_cx, raw_cy = float(np.mean(verts[:, 0])), float(np.mean(verts[:, 1]))
        ang_order = np.argsort(np.arctan2(verts[:, 1] - raw_cy, verts[:, 0] - raw_cx))
        verts = verts[ang_order]
        cx_px, cy_px = raw_cx, raw_cy
        verts_phys = self._to_physical_points(verts, coord_source)

        edge_lines_px, edge_lines_phys, edge_pts_phys, line_segs_px = [], [], [], []
        for k in range(6):
            p1, p2 = verts[k], verts[(k + 1) % 6]
            vec = p2 - p1
            L = float(np.hypot(vec[0], vec[1]))
            if L < 10.0:
                edge_lines_px.append(None)
                edge_lines_phys.append(None)
                edge_pts_phys.append(None)
                continue
            d_unit = vec / L
            n_out = np.array([d_unit[1], -d_unit[0]], dtype=np.float64)
            if np.dot(n_out, (0.5 * (p1 + p2)) - np.array([cx_px, cy_px])) < 0:
                n_out = -n_out
            # Select contour points strictly on the flat central 60% of edge k (avoiding rounded chamfers)
            rel = pts - p1[None, :]
            along = rel @ d_unit
            perp = np.abs(rel @ n_out)
            mask = (along > 0.20 * L) & (along < 0.80 * L) & (perp < max(6.0, L * 0.08))
            epts = pts[mask]
            if len(epts) < 8:
                mask = (along > 0.15 * L) & (along < 0.85 * L) & (perp < max(6.0, L * 0.08))
                epts = pts[mask]
            if len(epts) >= 8:
                sample = epts[::max(1, len(epts) // 80)]
                ref_uv, _ = refine_edge_points_subpixel(gray_f, sample, np.tile(n_out, (len(sample), 1)), 6.0, min_gradient=8.0)
                fit_pts = ref_uv if len(ref_uv) >= 5 else sample
                if len(fit_pts) >= 5:
                    l_px = fit_line_ransac(fit_pts, iterations=120, threshold=1.5)
                    proj = (fit_pts - l_px.point) @ l_px.direction
                    sp1 = l_px.point + np.min(proj) * l_px.direction
                    sp2 = l_px.point + np.max(proj) * l_px.direction
                    line_segs_px.append(((float(sp1[0]), float(sp1[1])), (float(sp2[0]), float(sp2[1]))))
                    edge_lines_px.append(l_px)
                    ep = self._to_physical_points(fit_pts, coord_source)
                    edge_pts_phys.append(ep)
                    L_phys = float(np.hypot(*(verts_phys[(k + 1) % 6] - verts_phys[k])))
                    thr_hex = max(1.5, L * 0.004) if coord_source == "pixel_uncalibrated" else max(0.025, L_phys * 0.004)
                    edge_lines_phys.append(fit_line_ransac(ep, iterations=120, threshold=thr_hex))
                    continue
            edge_lines_px.append(None)
            edge_lines_phys.append(None)
            edge_pts_phys.append(None)

        # Compute exact corner intersections from fitted straight lines for stable center & diagonal e
        fitted_corners_px = []
        for k in range(6):
            la, lb = edge_lines_px[k], edge_lines_px[(k + 1) % 6]
            if la is not None and lb is not None:
                n1, n2 = la.normal, lb.normal
                det = float(n1[0] * n2[1] - n1[1] * n2[0])
                if abs(det) > 1e-4:
                    c1 = float(np.dot(n1, la.point))
                    c2 = float(np.dot(n2, lb.point))
                    ix = (c1 * n2[1] - c2 * n1[1]) / det
                    iy = (n1[0] * c2 - n2[0] * c1) / det
                    fitted_corners_px.append(np.array([ix, iy], dtype=np.float64))
                    continue
            fitted_corners_px.append(None)

        if all(c is not None for c in fitted_corners_px):
            fc_arr = np.vstack(fitted_corners_px)
            cx_px, cy_px = float(np.mean(fc_arr[:, 0])), float(np.mean(fc_arr[:, 1]))
            fc_phys = self._to_physical_points(fc_arr, coord_source)
            e_val = float(np.median([np.hypot(*(fc_phys[k] - fc_phys[k + 3])) for k in range(3)]))
        else:
            e_val = float(np.median([np.hypot(*(verts_phys[k] - verts_phys[k + 3])) for k in range(3)]))

        s_vals, res_vals = [], []
        for k in range(3):
            l1, l2 = edge_lines_phys[k], edge_lines_phys[k + 3]
            p1, p2 = edge_pts_phys[k], edge_pts_phys[k + 3]
            if l1 is not None and l2 is not None and p1 is not None and p2 is not None:
                s_vals.append(distance_between_parallel_lines(l1, l2, p1, p2))
                res_vals.extend([l1.rms_residual, l2.rms_residual])
            else:
                q1, q2 = verts_phys[k], verts_phys[(k + 1) % 6]
                r1, r2 = verts_phys[(k + 3) % 6], verts_phys[(k + 4) % 6]
                dv = q2 - q1
                lv = float(np.hypot(dv[0], dv[1]))
                if lv > 1e-6:
                    nv = np.array([-dv[1] / lv, dv[0] / lv])
                    s_vals.append(float(abs(np.dot(0.5 * (r1 + r2) - q1, nv))))

        s_final: Optional[float] = float(np.median(s_vals)) if s_vals else None
        res_final = float(np.mean(res_vals)) if res_vals else 0.0
        return {"s": s_final, "e": e_val, "cx_px": cx_px, "cy_px": cy_px, "lines_px": line_segs_px, "residual": res_final}

    def _decompose_irregular_primitives(
        self,
        gray_f: np.ndarray,
        cnt: np.ndarray,
        peri_px: float,
        coord_source: str,
    ) -> Dict[str, Any]:
        """
        异形件（如开口卡簧、缺口垫片、D形轴）曲率拐点自动拆解：
        将闭合外轮廓按拐角与凹凸曲率跳变切分为平滑链段，分别做亚像素直线 / 圆弧假设检验与同心圆弧合并，
        精准提取外圆弧直径、内圆弧直径、直边线段及开口卡簧缺口间隙（严禁强套假闭合整圆）。
        """
        empty: Dict[str, Any] = {
            "arcs": [],
            "lines_px": [],
            "outer_arc": None,
            "inner_arc": None,
            "gap_width": None,
            "gap_pair_px": None,
        }
        pts_raw = cnt.reshape(-1, 2).astype(np.float64)
        if len(pts_raw) < 28 or peri_px < 90.0:
            return empty

        # 1. Uniform arc-length resampling around closed contour loop
        closed = np.vstack([pts_raw, pts_raw[0:1]])
        seg_d = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
        cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
        total_s = float(cum_s[-1])
        if total_s < 80.0:
            return empty

        m_samples = int(np.clip(round(total_s / 4.5), 120, 900))
        target_s = np.linspace(0.0, total_s, m_samples, endpoint=False)
        px_u = np.interp(target_s, cum_s, closed[:, 0])
        py_u = np.interp(target_s, cum_s, closed[:, 1])
        P = np.column_stack([px_u, py_u])

        tang = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
        t_len = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)
        normals = np.column_stack([-tang[:, 1] / t_len, tang[:, 0] / t_len])

        # 2. Signed curvature & corner-spike / inflection breakpoint segmentation
        # Short chord k_s (~12-18px) detects true localized corner vertices without firing on smooth tight circles!
        k_s = 3
        vs1 = P - np.roll(P, k_s, axis=0)
        vs2 = np.roll(P, -k_s, axis=0) - P
        dtheta_s = np.arctan2(vs1[:, 0] * vs2[:, 1] - vs1[:, 1] * vs2[:, 0], vs1[:, 0] * vs2[:, 0] + vs1[:, 1] * vs2[:, 1])
        base_dtheta = 0.5 * (np.roll(dtheta_s, 5) + np.roll(dtheta_s, -5))
        sharp_corner = (np.abs(dtheta_s) >= np.deg2rad(20.0)) & (np.abs(dtheta_s - base_dtheta) >= np.deg2rad(14.0))

        k_w = 6
        v1 = P - np.roll(P, k_w, axis=0)
        v2 = np.roll(P, -k_w, axis=0) - P
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        dtheta = np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1])
        kappa = dtheta / np.maximum(0.5 * (l1 + l2), 1.0)
        kappa_s = np.median(
            np.column_stack([np.roll(kappa, 1), kappa, np.roll(kappa, -1)]),
            axis=1,
        )

        k_prev = np.roll(kappa_s, 1)
        inflection = (kappa_s * k_prev < 0.0) & ((np.abs(kappa_s) + np.abs(k_prev)) > 0.0025)
        k_a, k_b = np.roll(kappa_s, 3), np.roll(kappa_s, -3)
        curv_step = np.abs(k_b - k_a) > (0.65 * np.minimum(np.abs(k_a), np.abs(k_b)) + 0.008)
        raw_break = sharp_corner | inflection | curv_step
        is_break = raw_break | np.roll(raw_break, 1) | np.roll(raw_break, -1)

        if np.all(is_break):
            return empty

        # Extract contiguous non-break index chains on cyclic ring
        chains: List[np.ndarray] = []
        if not np.any(is_break):
            chains.append(np.arange(m_samples, dtype=np.int32))
        else:
            first_brk = int(np.argmax(is_break))
            cur_chain: List[int] = []
            for step_i in range(m_samples):
                idx_c = (first_brk + 1 + step_i) % m_samples
                if is_break[idx_c]:
                    if len(cur_chain) >= 10:
                        chains.append(np.array(cur_chain, dtype=np.int32))
                    cur_chain = []
                else:
                    cur_chain.append(idx_c)
            if len(cur_chain) >= 10:
                chains.append(np.array(cur_chain, dtype=np.int32))

        ds_step = total_s / float(m_samples)
        lines_px: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        raw_arcs: List[Dict[str, Any]] = []

        # 3. Subpixel edge refinement & iterative contiguous primitive peeling (handles C1 tangent arc-to-fillet/line blends!)
        def _longest_true_run(mask: np.ndarray) -> Tuple[int, int]:
            best_s, best_e, cur_s = 0, 0, -1
            for idx_m, flag_m in enumerate(mask):
                if flag_m:
                    if cur_s < 0:
                        cur_s = idx_m
                    if idx_m + 1 - cur_s > best_e - best_s:
                        best_s, best_e = cur_s, idx_m + 1
                else:
                    cur_s = -1
            return best_s, best_e

        work_queue: List[np.ndarray] = list(chains)
        max_total_ops = max(16, len(chains) * 3)
        ops_done = 0
        while work_queue and ops_done < max_total_ops:
            ops_done += 1
            ch = work_queue.pop(0)
            if len(ch) * ds_step < max(24.0, 0.045 * total_s) or len(ch) < 10:
                continue
            trim = max(1, min(3, len(ch) // 16))
            core = ch[trim : len(ch) - trim] if len(ch) - 2 * trim >= 8 else ch
            ref_uv, valid_mask = refine_edge_points_subpixel(
                gray_f, P[core], normals[core], half_window_px=3.5, min_gradient=10.0
            )
            if len(ref_uv) < 8:
                continue
            core_valid = core[valid_mask]

            # 3a. Straight line hypothesis (full chain or dominant contiguous straight run)
            l_px = fit_line_ransac(ref_uv, iterations=120, threshold=1.0)
            l_in = l_px.distance_to_points(ref_uv) <= 1.1
            ls0, le0 = _longest_true_run(l_in)
            if le0 - ls0 >= max(8, int(0.75 * len(ref_uv))):
                run_uv = ref_uv[ls0:le0]
                chord = float(np.hypot(run_uv[-1, 0] - run_uv[0, 0], run_uv[-1, 1] - run_uv[0, 1]))
                l_run = fit_line_ransac(run_uv, iterations=80, threshold=1.0)
                sd = l_run.signed_distance_to_points(run_uv)
                q_n = max(2, len(sd) // 4)
                mid_slice = sd[len(sd) // 3 : max(len(sd) // 3 + 1, 2 * len(sd) // 3)]
                sagitta = abs(float(np.mean(mid_slice)) - 0.5 * float(np.mean(sd[:q_n]) + np.mean(sd[-q_n:])))
                if chord >= max(32.0, 0.055 * total_s) and l_run.rms_residual <= 0.65 and sagitta <= 1.1:
                    proj_t = (run_uv - l_run.point[None, :]) @ l_run.direction
                    p_start = l_run.point + float(np.min(proj_t)) * l_run.direction
                    p_end = l_run.point + float(np.max(proj_t)) * l_run.direction
                    lines_px.append(((float(p_start[0]), float(p_start[1])), (float(p_end[0]), float(p_end[1]))))
                    if ls0 >= 10:
                        work_queue.append(core_valid[:ls0])
                    if len(ref_uv) - le0 >= 10:
                        work_queue.append(core_valid[le0:])
                    continue

            # 3b. Circular arc hypothesis (peels longest contiguous arc run even when tangent-blended into lug jaws)
            c_px = fit_circle_ransac(ref_uv, iterations=200, threshold=1.5)
            if not (10.0 <= c_px.radius <= total_s * 1.1):
                continue
            rad_err = np.abs(np.hypot(ref_uv[:, 0] - c_px.cx, ref_uv[:, 1] - c_px.cy) - c_px.radius)
            cs0, ce0 = _longest_true_run(rad_err <= 1.65)
            if ce0 - cs0 < 12:
                continue
            pts_run = ref_uv[cs0:ce0]
            # Trim 1 point at each peeled boundary to avoid fillet pull
            if len(pts_run) >= 16:
                pts_run = pts_run[1:-1]
            c_run = fit_circle_ransac(pts_run, iterations=120, threshold=1.4)
            if not (10.0 <= c_run.radius <= total_s * 1.1):
                continue
            max_arc_rms = min(1.30, max(0.38, c_run.radius * 0.007))
            if c_run.rms_residual > max_arc_rms:
                continue

            angs = np.unwrap(np.arctan2(pts_run[:, 1] - c_run.cy, pts_run[:, 0] - c_run.cx))
            a_min, a_max = float(np.min(angs)), float(np.max(angs))
            span_deg = float(np.rad2deg(a_max - a_min))
            if 48.0 <= span_deg <= 358.0:
                raw_arcs.append({
                    "cx_px": float(c_run.cx),
                    "cy_px": float(c_run.cy),
                    "r_px": float(c_run.radius),
                    "pts_uv": pts_run,
                    "segments_rad": [(a_min, a_max)],
                    "span_deg": span_deg,
                })
                if cs0 >= 10:
                    work_queue.append(core_valid[:cs0])
                if len(ref_uv) - ce0 >= 10:
                    work_queue.append(core_valid[ce0:])

        if not raw_arcs and not lines_px:
            return empty

        # 4. Merge co-circular arcs (e.g. notched disc split into 2+ arcs of the same circle)
        merged_groups: List[Dict[str, Any]] = []
        used = [False] * len(raw_arcs)
        for i_a, a in enumerate(raw_arcs):
            if used[i_a]:
                continue
            used[i_a] = True
            grp_pts = [a["pts_uv"]]
            grp_segs = list(a["segments_rad"])
            grp_span = a["span_deg"]
            for j_a in range(i_a + 1, len(raw_arcs)):
                if used[j_a]:
                    continue
                b = raw_arcs[j_a]
                r_ref = 0.5 * (a["r_px"] + b["r_px"])
                if (
                    float(np.hypot(a["cx_px"] - b["cx_px"], a["cy_px"] - b["cy_px"])) <= max(3.0, 0.022 * r_ref)
                    and abs(a["r_px"] - b["r_px"]) <= max(2.5, 0.018 * r_ref)
                ):
                    used[j_a] = True
                    grp_pts.append(b["pts_uv"])
                    grp_segs.extend(b["segments_rad"])
                    grp_span += b["span_deg"]
            merged_groups.append({
                "pts_uv": np.vstack(grp_pts),
                "segments_rad": grp_segs,
                "span_deg": min(358.0, grp_span),
            })

        valid_arcs: List[Dict[str, Any]] = []
        for grp in merged_groups:
            if grp["span_deg"] < 85.0:
                continue
            pts_u = grp["pts_uv"]
            c_px = fit_circle_ransac(pts_u, iterations=180, threshold=1.5)
            max_arc_rms = min(1.35, max(0.40, c_px.radius * 0.007))
            if c_px.rms_residual > max_arc_rms:
                continue

            # Fit in physical plane BEFORE computing metric arc diameter
            pts_phys = self._to_physical_points(pts_u, coord_source)
            scale_est = max(1e-6, float(np.mean(np.hypot(pts_phys[:, 0] - np.mean(pts_phys[:, 0]), pts_phys[:, 1] - np.mean(pts_phys[:, 1])))))
            c_phys = fit_circle_ransac(pts_phys, iterations=180, threshold=max(0.03, scale_est * 0.04))
            if c_phys.inlier_count < 8 or c_phys.radius <= 0 or c_phys.rms_residual > c_phys.radius * 0.02:
                continue

            # Recompute segment angle spans around final (c_px.cx, c_px.cy)
            longest_seg = max(grp["segments_rad"], key=lambda s: s[1] - s[0])
            mid_rad = 0.5 * (longest_seg[0] + longest_seg[1])
            seg_span_rad = longest_seg[1] - longest_seg[0]

            # Topological test: step from an actual arc point toward circle center to distinguish outer vs inner arc
            p_on = pts_u[len(pts_u) // 2]
            vec_to_c = np.array([c_px.cx - p_on[0], c_px.cy - p_on[1]], dtype=np.float64)
            v_norm = max(1e-6, float(np.hypot(vec_to_c[0], vec_to_c[1])))
            step_t = min(4.5, max(2.0, c_px.radius * 0.04))
            probe_pt = (float(p_on[0] + (vec_to_c[0] / v_norm) * step_t), float(p_on[1] + (vec_to_c[1] / v_norm) * step_t))
            inside = cv2.pointPolygonTest(cnt, probe_pt, False)
            kind = "outer_arc" if inside >= 0 else "inner_arc"

            valid_arcs.append({
                "kind": kind,
                "cx_px": float(c_px.cx),
                "cy_px": float(c_px.cy),
                "r_px": float(c_px.radius),
                "cx_mm": float(c_phys.cx),
                "cy_mm": float(c_phys.cy),
                "diameter": float(2.0 * c_phys.radius),
                "residual": float(c_phys.rms_residual),
                "span_deg": float(grp["span_deg"]),
                "mid_rad": float(mid_rad),
                "seg_span_rad": float(seg_span_rad),
                "segments_rad": grp["segments_rad"],
            })

        outer_cands = [a for a in valid_arcs if a["kind"] == "outer_arc"]
        inner_cands = [a for a in valid_arcs if a["kind"] == "inner_arc"]
        outer_cands.sort(key=lambda a: a["r_px"] * a["span_deg"], reverse=True)
        inner_cands.sort(key=lambda a: a["r_px"] * a["span_deg"], reverse=True)

        best_outer = outer_cands[0] if outer_cands else None
        best_inner = None
        if inner_cands:
            if best_outer is not None:
                for ic in inner_cands:
                    if ic["r_px"] < best_outer["r_px"] * 0.96:
                        best_inner = ic
                        break
            else:
                best_inner = inner_cands[0]

        chosen_arcs = [a for a in (best_outer, best_inner) if a is not None]

        # 5. Opening gap width for open C-rings (when both outer arc & inner arc exist with a single opening sector)
        gap_width: Optional[float] = None
        gap_pair_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
        if (
            best_outer is not None
            and best_inner is not None
            and best_outer["span_deg"] >= 150.0
            and best_inner["span_deg"] >= 120.0
            and len(best_inner["segments_rad"]) == 1
            and float(np.hypot(best_outer["cx_px"] - best_inner["cx_px"], best_outer["cy_px"] - best_inner["cy_px"]))
            <= 0.40 * best_outer["r_px"]
        ):
            icx, icy, ir_px = best_inner["cx_px"], best_inner["cy_px"], best_inner["r_px"]
            gap_rad = best_inner["mid_rad"] + np.pi
            half_gap_ang = np.deg2rad(max(18.0, (360.0 - best_inner["span_deg"]) * 0.5 + 8.0))
            dx_all = pts_raw[:, 0] - icx
            dy_all = pts_raw[:, 1] - icy
            r_all = np.hypot(dx_all, dy_all)
            rel_ang = np.arctan2(
                np.sin(np.arctan2(dy_all, dx_all) - gap_rad),
                np.cos(np.arctan2(dy_all, dx_all) - gap_rad),
            )
            in_wedge = (
                (np.abs(rel_ang) <= half_gap_ang)
                & (r_all >= 0.82 * ir_px)
                & (r_all <= 1.15 * best_outer["r_px"])
            )
            left_pts = pts_raw[in_wedge & (rel_ang > np.deg2rad(1.5))]
            right_pts = pts_raw[in_wedge & (rel_ang < -np.deg2rad(1.5))]
            if len(left_pts) >= 4 and len(right_pts) >= 4:
                lp = left_pts[:: max(1, len(left_pts) // 80)]
                rp = right_pts[:: max(1, len(right_pts) // 80)]
                dmat_px = np.hypot(lp[:, None, 0] - rp[None, :, 0], lp[:, None, 1] - rp[None, :, 1])
                min_flat = int(np.argmin(dmat_px))
                i_l, i_r = divmod(min_flat, len(rp))
                p_l, p_r = lp[i_l], rp[i_r]
                g_vec = p_r - p_l
                g_px = float(np.hypot(g_vec[0], g_vec[1]))
                if 3.0 <= g_px <= 1.5 * ir_px:
                    # Subpixel refine the two facing jaw points along the jaw-to-jaw axis
                    u_g = g_vec / g_px
                    ref_jaws, ok_j = refine_edge_points_subpixel(
                        gray_f,
                        np.array([p_l, p_r], dtype=np.float64),
                        np.array([u_g, -u_g], dtype=np.float64),
                        half_window_px=3.0,
                        min_gradient=10.0,
                    )
                    j_pts = np.array([p_l, p_r], dtype=np.float64)
                    if len(ok_j) == 2 and ok_j[0] and ok_j[1]:
                        j_pts = ref_jaws
                    j_phys = self._to_physical_points(j_pts, coord_source)
                    gap_width = float(np.hypot(j_phys[1, 0] - j_phys[0, 0], j_phys[1, 1] - j_phys[0, 1]))
                    gap_pair_px = ((float(j_pts[0, 0]), float(j_pts[0, 1])), (float(j_pts[1, 0]), float(j_pts[1, 1])))

        return {
            "arcs": chosen_arcs,
            "lines_px": lines_px,
            "outer_arc": best_outer,
            "inner_arc": best_inner,
            "gap_width": gap_width,
            "gap_pair_px": gap_pair_px,
        }

    def analyze(self, bgr_image: np.ndarray, bit_depth: Optional[int] = None) -> List[WorkpieceResult]:
        """对整张大视野图像执行一键批量闪测，自动配准所有工件并输出亚像素测量结果（支持 float32 多帧合成与 10/12/16-bit 亚灰度精度保留）。"""
        if bgr_image is None or bgr_image.size == 0:
            return []
        if bgr_image.ndim == 3:
            if bgr_image.dtype in (np.float32, np.float64):
                raw_gray = cv2.cvtColor(bgr_image.astype(np.float32, copy=False), cv2.COLOR_BGR2GRAY)
            else:
                raw_gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        else:
            raw_gray = bgr_image

        h_img, w_img = raw_gray.shape[:2]
        coord_source = self._active_coord_source(w_img, h_img)
        need_undist = (
            coord_source == "homography_world"
            and self.calib_data is not None
            and not self.already_undistorted
            and not np.allclose(self.calib_data.dist_coeffs, 0.0)
        )

        if raw_gray.dtype == np.uint8 and bit_depth is None:
            gray = self._calibrator.undistort_image(raw_gray, self.calib_data) if need_undist else raw_gray
            gray_f: np.ndarray = gray  # zero-copy uint8 in live single-frame mode (saves 80MB at 20MP)
        else:
            if bit_depth is not None:
                denom = float((1 << int(bit_depth)) - 1)
                gray_hp = np.clip((raw_gray.astype(np.float32) / denom) * 255.0, 0.0, 255.0)
            elif raw_gray.dtype == np.uint16:
                gray_hp = np.clip((raw_gray.astype(np.float32) / 65535.0) * 255.0, 0.0, 255.0)
            else:
                # float32 / float64 multi-frame temporal average already on [0.0, 255.0] scale
                max_probe = float(np.max(raw_gray[::16, ::16])) if raw_gray.size > 0 else 255.0
                if max_probe > 256.0:
                    gray_hp = np.clip((raw_gray.astype(np.float32) / 65535.0) * 255.0, 0.0, 255.0)
                else:
                    gray_hp = np.clip(raw_gray.astype(np.float32, copy=False), 0.0, 255.0)
            if need_undist:
                gray_hp = self._calibrator.undistort_image(gray_hp, self.calib_data)
            gray = np.clip(np.round(gray_hp), 0, 255).astype(np.uint8)
            gray_f = gray_hp  # retain full float32 sub-LSB precision for subpixel Erf edge fitting

        self._tmp_already_undistorted = True if need_undist else self.already_undistorted
        self.last_warning = ""

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        bg_val = float(np.percentile(blurred[::16, ::16], 90 if self.dark_on_light else 10))
        # Foolproof dark-stage guard: in backlight mode, if the brightest 10% of the frame is still < 78,
        # the backlight is off / covered / switched to dim surface light; abort instead of chopping metal grain into fake parts.
        if self.dark_on_light and bg_val < 78.0:
            self.last_warning = f"背光亮度过低（亮区灰度 {bg_val:.0f} < 78），已自动拦截噪点误检；请检查底光电源或调高曝光"
            return []
        flag = cv2.THRESH_BINARY_INV if self.dark_on_light else cv2.THRESH_BINARY
        use_otsu = self.manual_thresh is None
        if not use_otsu:
            mt = float(self.manual_thresh)
            # If manual_thresh is above (dark_on_light) or below (light_on_dark) the actual background brightness,
            # thresholding would flood the entire image into one giant full-frame rectangle; fall back to Otsu.
            if self.dark_on_light and bg_val > 30.0 and mt >= bg_val - 12.0:
                use_otsu = True
            elif (not self.dark_on_light) and bg_val < 225.0 and mt <= bg_val + 12.0:
                use_otsu = True
        if not use_otsu:
            _, binary = cv2.threshold(blurred, int(self.manual_thresh), 255, flag)
        else:
            otsu_t, binary = cv2.threshold(blurred, 0, 255, flag | cv2.THRESH_OTSU)
            # On an empty backlight stage with no dark workpiece, Otsu splits uneven illumination noise near bg_val.
            if self.dark_on_light and bg_val > 60.0:
                max_valid_t = bg_val - max(30.0, bg_val * 0.20)
                if otsu_t > max_valid_t:
                    _, binary = cv2.threshold(blurred, int(round(max_valid_t)), 255, flag)

        k_size = max(3, min(7, (w_img // 1500) * 2 + 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or len(contours) == 0:
            return []

        hier = hierarchy[0]

        # Chessboard guard: require >=16 aligned square/rounded-square cells of consistent size
        # (supports low-mag 2mm squares ~7600px^2 on 20MP as well as slightly out-of-focus rounded squares).
        if len(contours) >= 16:
            min_sq_area = max(225.0, float(w_img * h_img) * 0.00004)
            sq_candidates: List[Tuple[float, float]] = []
            for c in contours:
                ca = float(cv2.contourArea(c))
                if ca < min_sq_area:
                    continue
                (_, _), (rw, rh), ang = cv2.minAreaRect(c)
                if min(rw, rh) <= 14.0 or (min(rw, rh) / max(rw, rh)) < 0.76:
                    continue
                if ca / float(rw * rh) < 0.74:
                    continue
                peri = float(cv2.arcLength(c, True))
                approx = cv2.approxPolyDP(c, 0.045 * peri, True)
                if 4 <= len(approx) <= 8 and cv2.isContourConvex(approx):
                    sq_candidates.append((ca, float(ang) % 90.0))
            if len(sq_candidates) >= 16:
                med_a = float(np.median([a for a, _ in sq_candidates]))
                size_ok = [(a, ang) for a, ang in sq_candidates if 0.65 * med_a <= a <= 1.45 * med_a]
                if len(size_ok) >= 16:
                    # Check 90-deg periodic orientation alignment of squares
                    rad4 = np.deg2rad([ang * 4.0 for _, ang in size_ok])
                    mean_ang4 = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad4)), np.mean(np.cos(rad4)))))
                    aligned = 0
                    for _, ang in size_ok:
                        diff4 = abs(((ang * 4.0 - mean_ang4 + 180.0) % 360.0) - 180.0)
                        if diff4 <= 40.0:  # within ±10 deg
                            aligned += 1
                    if aligned >= 16:
                        return [
                            WorkpieceResult(
                                part_id=1,
                                shape_type="标定板(棋盘格)",
                                center_px=(w_img * 0.5, h_img * 0.5),
                                angle_deg=0.0,
                                is_ok=False,
                                status="CALIBRATION_BOARD_DETECTED",
                                coord_source=coord_source,
                                error_message="检测到棋盘格标定板，请切换至【标定模式】执行标定或移走标定板后再测工件",
                            )
                        ]

        results: List[WorkpieceResult] = []
        part_idx = 0
        small_area_thresh = max(self.min_area_px * 6.0, w_img * h_img * 0.0025)
        contrast_area_thresh = w_img * h_img * 0.02
        top_candidates: List[Tuple[int, float]] = []
        for k in range(len(contours)):
            if hier[k][3] != -1:
                continue
            kbx, kby, kbw, kbh = cv2.boundingRect(contours[k])
            k_touches = (kbx <= 3 or kby <= 3 or kbx + kbw >= w_img - 3 or kby + kbh >= h_img - 3)
            if k_touches and (kbh >= h_img * 0.75 or kbw >= w_img * 0.75):
                continue
            ka = float(cv2.contourArea(contours[k]))
            if ka >= self.min_area_px:
                top_candidates.append((k, ka))
        top_candidates.sort(key=lambda item: item[1], reverse=True)
        max_top_area = top_candidates[0][1] if top_candidates else 0.0
        tiny_fov_thresh = w_img * h_img * 0.001

        # Cap per-frame measured workpieces at 32 largest contours so pathological fragmented scenes never stall the GIL
        for i, area in top_candidates[:32]:
            cnt = contours[i]
            if area < tiny_fov_thresh and max_top_area > area * 250.0:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Reject full-frame flood contour (entire image border mistakenly segmented as a giant rectangle)
            if area >= w_img * h_img * 0.92 and bw >= w_img - 6 and bh >= h_img - 6:
                continue
            (rcx, rcy), (w_px, h_px), angle = cv2.minAreaRect(cnt)
            short_px, long_px = min(w_px, h_px), max(w_px, h_px)

            # Reject thin hairline scratches & low-solidity dust streaks on glass stage
            if area < small_area_thresh:
                if short_px < max(10.0, w_img * 0.0022):
                    continue
                hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
                if hull_area > 0 and (area / hull_area) < 0.30 and short_px < max(28.0, w_img * 0.008):
                    continue

            # Reject shallow-gray glass scratches & translucent dust smudges at any backlight brightness using relative contrast
            if self.dark_on_light and bg_val > 60.0 and area < contrast_area_thresh and bw > 0 and bh > 0:
                roi_mask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.drawContours(roi_mask, [cnt], -1, 255, -1, offset=(-bx, -by))
                fg_pixels = blurred[by : by + bh, bx : bx + bw][roi_mask > 0]
                min_contrast = max(45.0, bg_val * 0.55)
                if fg_pixels.size > 0 and (bg_val - float(np.percentile(fg_pixels, 25))) < min_contrast:
                    continue

            touches_border = (bx <= 3 or by <= 3 or bx + bw >= w_img - 3 or by + bh >= h_img - 3)
            # Filter out giant lens-vignetting dark border crescents (e.g. 2/3" lens on 1" sensor)
            if touches_border and (bh >= h_img * 0.75 or bw >= w_img * 0.75):
                continue
            part_idx += 1
            peri_px = float(cv2.arcLength(cnt, True))
            outer_shape, mean_edge_px = self._classify_shape(cnt, area, peri_px, short_px, long_px)

            # Collect direct child hole contours verified to lie inside outer contour
            inner_cnts: List[np.ndarray] = []
            min_hole_area = max(200.0, area * 0.0025)
            child_idx = hier[i][2]
            while child_idx != -1:
                c_cnt = contours[child_idx]
                if cv2.contourArea(c_cnt) >= min_hole_area:
                    hm = cv2.moments(c_cnt)
                    if hm["m00"] > 0:
                        hcx, hcy = hm["m10"] / hm["m00"], hm["m01"] / hm["m00"]
                        if cv2.pointPolygonTest(cnt, (hcx, hcy), False) >= 0:
                            inner_cnts.append(c_cnt)
                child_idx = hier[child_idx][0]
            # Sort holes deterministically: distinct-size holes keep largest-first, equal-size holes sort in workpiece local (u, v) frame
            theta_loc = np.deg2rad(angle)
            cos_l, sin_l = float(np.cos(theta_loc)), float(np.sin(theta_loc))

            def _hole_sort_key(hc: np.ndarray) -> Tuple[int, float, float]:
                ha = float(cv2.contourArea(hc))
                hm2 = cv2.moments(hc)
                if hm2["m00"] > 0:
                    hx, hy = hm2["m10"] / hm2["m00"], hm2["m01"] / hm2["m00"]
                else:
                    hx, hy = float(np.mean(hc[:, 0, 0])), float(np.mean(hc[:, 0, 1]))
                dx, dy = hx - rcx, hy - rcy
                u_loc = cos_l * dx + sin_l * dy
                v_loc = -sin_l * dx + cos_l * dy
                return (-int(round(ha / 100.0)), round(u_loc, 1), round(v_loc, 1))

            inner_cnts.sort(key=_hole_sort_key)

            shape_type = outer_shape
            if outer_shape == "圆形":
                if len(inner_cnts) == 1:
                    shape_type = "圆环"
                elif len(inner_cnts) >= 2:
                    shape_type = "多孔圆盘"
            elif outer_shape == "六边形" and len(inner_cnts) == 1:
                shape_type = "六角螺母"

            items: List[MeasureItemResult] = []
            fitted_outer = None
            fitted_inner = None
            fitted_lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            fitted_arcs: List[Dict[str, Any]] = []
            hole_details: List[Dict[str, Any]] = []
            cx, cy = float(rcx), float(rcy)
            err_msgs: List[str] = []

            # Physical area and perimeter on physical plane coordinates
            cnt_phys = self._to_physical_points(cnt.reshape(-1, 2), coord_source).astype(np.float32)
            phys_area = float(cv2.contourArea(cnt_phys))
            phys_peri = float(cv2.arcLength(cnt_phys, True))
            scale_factor = 1.0 if coord_source == "pixel_uncalibrated" else self.mm_per_pixel
            off_out_mm, off_in_mm = self._effective_offsets_mm(coord_source)

            # Fit all valid holes in physical coordinates (apply inner optical edge offset to diameter, keeping center invariant)
            for h_idx, h_cnt in enumerate(inner_cnts, start=1):
                hfit = self._fit_circle_full(gray, gray_f, h_cnt, coord_source)
                if hfit.get("fit_ok") and off_in_mm != 0.0:
                    hfit["diameter"] = max(1e-4, float(hfit["diameter"]) + off_in_mm)
                hfit["hole_id"] = h_idx
                hole_details.append(hfit)
                if h_idx == 1 and hfit.get("fit_ok"):
                    fitted_inner = (hfit["cx_px"], hfit["cy_px"], hfit["r_px"])

            main_hole = hole_details[0] if hole_details else None

            if outer_shape == "圆形":
                ofit = self._fit_circle_full(gray, gray_f, cnt, coord_source)
                if ofit.get("fit_ok"):
                    cx, cy = ofit["cx_px"], ofit["cy_px"]
                    fitted_outer = (cx, cy, ofit["r_px"])
                    outer_d_val: Optional[float] = max(1e-4, float(ofit["diameter"]) + off_out_mm)
                    outer_res: Optional[float] = ofit["residual"]
                else:
                    outer_d_val, outer_res = None, None
                    err_msgs.append("外圆亚像素拟合失败")

                items.append(self._eval_item("outer_diameter", "外圆直径", outer_d_val, coord_source, outer_res))

                if main_hole is not None:
                    in_val = main_hole["diameter"] if main_hole.get("fit_ok") else None
                    in_res = main_hole.get("residual")
                    if not main_hole.get("fit_ok"):
                        err_msgs.append("主内孔拟合失败")
                    items.append(self._eval_item("inner_diameter", "内圆直径", in_val, coord_source, in_res))

                    if shape_type == "圆环" and outer_d_val is not None and in_val is not None:
                        items.append(self._eval_item("wall_thickness", "平均壁厚", max(0.0, (outer_d_val - in_val) * 0.5), coord_source))

                    if ofit.get("fit_ok") and main_hole.get("fit_ok"):
                        conc_val = float(2.0 * np.hypot(ofit["cx_mm"] - main_hole["cx_mm"], ofit["cy_mm"] - main_hole["cy_mm"]))
                        items.append(self._eval_item("concentricity", "同心度(2×圆心距)", conc_val, coord_source))
                else:
                    items.append(self._eval_item("width", "外廓短边", max(1e-4, short_px * scale_factor + off_out_mm), coord_source))
                    items.append(self._eval_item("height", "外廓长边", max(1e-4, long_px * scale_factor + off_out_mm), coord_source))

                # Multi-hole reporting
                for hinfo in hole_details[1:]:
                    hid = hinfo["hole_id"]
                    items.append(self._eval_item(f"hole_{hid}_diameter", f"孔{hid}直径", hinfo["diameter"] if hinfo.get("fit_ok") else None, coord_source, hinfo.get("residual")))
                    if main_hole and main_hole.get("fit_ok") and hinfo.get("fit_ok"):
                        dist_val = float(np.hypot(hinfo["cx_mm"] - main_hole["cx_mm"], hinfo["cy_mm"] - main_hole["cy_mm"]))
                        items.append(self._eval_item(f"hole_1_{hid}_distance", f"孔1-{hid}中心距", dist_val, coord_source))

            elif outer_shape == "六边形":
                hex_res = self._measure_hex_s_e(gray_f, cnt, peri_px, short_px, long_px, coord_source)
                cx, cy = hex_res["cx_px"], hex_res["cy_px"]
                fitted_lines = hex_res["lines_px"]
                if hex_res["s"] is None:
                    err_msgs.append("六边形对边宽(S)拟合失败")
                s_comp = max(1e-4, float(hex_res["s"]) + off_out_mm) if hex_res["s"] is not None else None
                e_comp = (
                    max(1e-4, float(hex_res["e"]) + off_out_mm * (2.0 / float(np.sqrt(3.0))))
                    if hex_res["e"] is not None
                    else None
                )
                items.append(self._eval_item("width", "对边宽 (S)", s_comp, coord_source, hex_res["residual"]))
                items.append(self._eval_item("height", "对角长 (e)", e_comp, coord_source, hex_res["residual"]))
                if main_hole is not None:
                    in_val = main_hole["diameter"] if main_hole.get("fit_ok") else None
                    items.append(self._eval_item("inner_diameter", "内孔直径", in_val, coord_source, main_hole.get("residual")))
                    if main_hole.get("fit_ok"):
                        c_phys = self._to_physical_points(np.array([[cx, cy]]), coord_source)[0]
                        conc_val = float(2.0 * np.hypot(c_phys[0] - main_hole["cx_mm"], c_phys[1] - main_hole["cy_mm"]))
                        items.append(self._eval_item("concentricity", "同心度(2×圆心距)", conc_val, coord_source))
                if mean_edge_px is not None:
                    items.append(
                        self._eval_item(
                            "side_length",
                            "平均单边长",
                            max(1e-4, mean_edge_px * scale_factor + off_out_mm / float(np.sqrt(3.0))),
                            coord_source,
                        )
                    )
                if shape_type == "六边形":
                    items.append(self._eval_item("perimeter", "外廓周长", phys_peri, coord_source, is_auxiliary=True))
                    items.append(self._eval_item("area", "截面面积(mm²)", phys_area, coord_source, is_area=True, is_auxiliary=True))

            elif outer_shape in ("矩形", "正方形"):
                rect_res = self._measure_rect_subpixel(gray_f, cnt, coord_source)
                if rect_res is not None:
                    short_val = max(1e-4, float(rect_res["short"]) + off_out_mm)
                    long_val = max(1e-4, float(rect_res["long"]) + off_out_mm)
                    r_res = rect_res["residual"]
                    fitted_lines = rect_res["lines_px"]
                else:
                    short_val = max(1e-4, short_px * scale_factor + off_out_mm)
                    long_val = max(1e-4, long_px * scale_factor + off_out_mm)
                    r_res = None
                if mean_edge_px is not None:
                    items.append(self._eval_item("side_length", "平均单边长", (short_val + long_val) * 0.5, coord_source, r_res))
                items.append(self._eval_item("width", "外廓短边", short_val, coord_source, r_res))
                items.append(self._eval_item("height", "外廓长边", long_val, coord_source, r_res))
                if rect_res is not None:
                    items.append(self._eval_item("parallelism", "平行度", rect_res["parallelism"], coord_source, r_res, is_auxiliary=True))
                    items.append(self._eval_item("perpendicularity", "垂直度", rect_res["perpendicularity"], coord_source, r_res, is_auxiliary=True))
                    ang_item = self._eval_item("corner_angle", "相邻边夹角", rect_res["corner_angle_deg"], coord_source, r_res, is_auxiliary=True)
                    ang_item.unit = "°"
                    items.append(ang_item)
                items.append(self._eval_item("perimeter", "外廓周长", phys_peri, coord_source, is_auxiliary=True))
                items.append(self._eval_item("area", "截面面积(mm²)", phys_area, coord_source, is_area=True, is_auxiliary=True))
                for hinfo in hole_details:
                    hid = hinfo["hole_id"]
                    lbl = "内圆直径" if len(hole_details) == 1 else f"孔{hid}直径"
                    key = "inner_diameter" if hid == 1 else f"hole_{hid}_diameter"
                    items.append(self._eval_item(key, lbl, hinfo["diameter"] if hinfo.get("fit_ok") else None, coord_source, hinfo.get("residual")))
                if len(hole_details) >= 2 and hole_details[0].get("fit_ok") and hole_details[1].get("fit_ok"):
                    d12 = float(np.hypot(hole_details[1]["cx_mm"] - hole_details[0]["cx_mm"], hole_details[1]["cy_mm"] - hole_details[0]["cy_mm"]))
                    items.append(self._eval_item("hole_distance", "两孔中心距", d12, coord_source))

            else:
                decomp = (
                    self._decompose_irregular_primitives(gray_f, cnt, peri_px, coord_source)
                    if outer_shape == "异形件"
                    else {"arcs": [], "lines_px": [], "outer_arc": None, "inner_arc": None, "gap_width": None, "gap_pair_px": None}
                )
                fitted_arcs = decomp["arcs"]
                if decomp["lines_px"]:
                    fitted_lines = decomp["lines_px"]
                if decomp["outer_arc"] is not None:
                    oa = decomp["outer_arc"]
                    oa["diameter"] = max(1e-4, float(oa["diameter"]) + off_out_mm)
                    cx, cy = oa["cx_px"], oa["cy_px"]
                    items.append(
                        self._eval_item("outer_arc_diameter", "外弧直径", oa["diameter"], coord_source, oa["residual"], is_auxiliary=True)
                    )
                if decomp["inner_arc"] is not None:
                    ia = decomp["inner_arc"]
                    ia["diameter"] = max(1e-4, float(ia["diameter"]) + off_in_mm)
                    items.append(
                        self._eval_item("inner_arc_diameter", "内弧直径", ia["diameter"], coord_source, ia["residual"], is_auxiliary=True)
                    )
                if decomp["gap_width"] is not None:
                    gap_comp = max(1e-4, float(decomp["gap_width"]) - off_out_mm)
                    if decomp["gap_pair_px"] is not None and fitted_arcs:
                        fitted_arcs[0]["gap_pair_px"] = decomp["gap_pair_px"]
                    items.append(
                        self._eval_item("gap_width", "开口间隙", gap_comp, coord_source, is_auxiliary=True)
                    )
                if mean_edge_px is not None:
                    items.append(self._eval_item("side_length", "平均单边长", max(1e-4, mean_edge_px * scale_factor + off_out_mm), coord_source))
                items.append(self._eval_item("width", "外廓短边", max(1e-4, short_px * scale_factor + off_out_mm), coord_source))
                items.append(self._eval_item("height", "外廓长边", max(1e-4, long_px * scale_factor + off_out_mm), coord_source))
                items.append(self._eval_item("perimeter", "外廓周长", phys_peri, coord_source, is_auxiliary=True))
                items.append(self._eval_item("area", "截面面积(mm²)", phys_area, coord_source, is_area=True, is_auxiliary=True))
                for hinfo in hole_details:
                    hid = hinfo["hole_id"]
                    lbl = "内圆直径" if len(hole_details) == 1 else f"孔{hid}直径"
                    key = "inner_diameter" if hid == 1 else f"hole_{hid}_diameter"
                    items.append(self._eval_item(key, lbl, hinfo["diameter"] if hinfo.get("fit_ok") else None, coord_source, hinfo.get("residual")))
                if len(hole_details) >= 2 and hole_details[0].get("fit_ok") and hole_details[1].get("fit_ok"):
                    d12 = float(np.hypot(hole_details[1]["cx_mm"] - hole_details[0]["cx_mm"], hole_details[1]["cy_mm"] - hole_details[0]["cy_mm"]))
                    items.append(self._eval_item("hole_distance", "两孔中心距", d12, coord_source))

            if touches_border:
                err_msgs.append("工件触碰图像边缘，测量可能不完整")

            overall_status = self.aggregate_workpiece_status(items)
            part_ok = overall_status == "OK"
            phys_center = self._to_physical_points(np.array([[cx, cy]]), coord_source)[0]

            results.append(
                WorkpieceResult(
                    part_id=part_idx,
                    shape_type=shape_type,
                    center_px=(cx, cy),
                    angle_deg=float(angle),
                    is_ok=part_ok,
                    touches_border=touches_border,
                    items=items,
                    outer_contour=cnt,
                    inner_contours=inner_cnts,
                    fitted_outer_circle=fitted_outer,
                    fitted_inner_circle=fitted_inner,
                    status=overall_status,
                    fitted_lines=fitted_lines,
                    fitted_arcs=fitted_arcs,
                    hole_details=hole_details,
                    physical_center_mm=(float(phys_center[0]), float(phys_center[1])),
                    coord_source=coord_source,
                    error_message="; ".join(err_msgs),
                )
            )

        results.sort(key=lambda r: (round(r.center_px[1] / 120.0), r.center_px[0]))
        for idx, r in enumerate(results, start=1):
            r.part_id = idx
        return results

    @staticmethod
    def draw_overlay(
        bgr_image: np.ndarray,
        results: List[WorkpieceResult],
        show_dimensions: bool = False,
    ) -> np.ndarray:
        """在图像上叠加亚像素拟合直线/圆、内孔与编号状态。"""
        vis = bgr_image.copy() if bgr_image.ndim == 3 else cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
        w_img = vis.shape[1]
        line_thick = max(2, w_img // 600)
        font_scale = max(0.75, w_img / 1600.0)
        font_thick = max(2, w_img // 900)
        step_y = int(34 * font_scale)

        for r in results:
            if r.status == "OK":
                color = (0, 210, 0)
            elif r.status == "NG":
                color = (0, 0, 255)
            elif r.status in ("ERROR", "CALIBRATION_REQUIRED", "CALIBRATION_BOARD_DETECTED", "UNCONFIGURED"):
                color = (0, 165, 255)
            else:  # MEASURED
                color = (0, 210, 0) if not r.touches_border else (0, 165, 255)

            if r.fitted_outer_circle is not None:
                ocx, ocy, orad = r.fitted_outer_circle
                cv2.circle(vis, (int(round(ocx)), int(round(ocy))), int(round(orad)), color, line_thick, cv2.LINE_AA)
            elif r.outer_contour is not None:
                cv2.drawContours(vis, [r.outer_contour], -1, color, line_thick, cv2.LINE_AA)

            for p1, p2 in r.fitted_lines:
                cv2.line(vis, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), (0, 255, 140), line_thick, cv2.LINE_AA)

            for hinfo in r.hole_details:
                if hinfo.get("fit_ok"):
                    cv2.circle(vis, (int(round(hinfo["cx_px"])), int(round(hinfo["cy_px"]))), int(round(hinfo["r_px"])), (255, 200, 0), line_thick, cv2.LINE_AA)
            if not r.hole_details:
                for hc in r.inner_contours:
                    cv2.drawContours(vis, [hc], -1, (255, 200, 0), line_thick, cv2.LINE_AA)

            cx, cy = int(round(r.center_px[0])), int(round(r.center_px[1]))
            cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, int(22 * font_scale), line_thick)

            if not show_dimensions:
                continue

            shape_en = {
                "圆形": "Circle", "圆环": "Ring", "多孔圆盘": "Flange", "六角螺母": "HexNut",
                "三角形": "Triangle", "正方形": "Square", "矩形": "Rect", "五边形": "Pentagon",
                "六边形": "Hexagon", "7边形": "Heptagon", "8边形": "Octagon", "腰形": "Slot", "异形件": "Irregular", "标定板(棋盘格)": "Chessboard",
            }.get(r.shape_type, "Part")
            lines = [f"#{r.part_id} {shape_en} [{r.status}]"]
            for it in r.items:
                short_name = {
                    "外圆直径": "D_out", "内圆直径": "D_in", "内孔直径": "D_in",
                    "对边宽 (S)": "S", "对角长 (e)": "e", "平均壁厚": "Wall",
                    "同心度": "Conc", "外廓短边": "W", "外廓长边": "H",
                }.get(it.name, it.name)
                val_str = f"{it.actual_mm:.2f} {it.unit}" if it.actual_mm is not None else "--"
                lines.append(f"{short_name}: {val_str}")

            tx = max(10, cx - int(110 * font_scale))
            ty = max(step_y + 10, cy - int(len(lines) * step_y * 0.5))
            for idx, txt in enumerate(lines):
                y_pos = ty + idx * step_y
                cv2.putText(vis, txt, (tx, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick + 3, cv2.LINE_AA)
                cv2.putText(vis, txt, (tx, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thick, cv2.LINE_AA)
        return vis
