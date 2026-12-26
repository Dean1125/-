"""Precision Homography + RANSAC metrology engine (integrated alongside FlashAnalyzer)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import time

import cv2
import numpy as np

from flash_measure.calibration.homography_calib import (
    CalibrationData,
    CalibrationError,
    CameraCalibrator,
)
from flash_measure.camera.camera_base import CameraFrame
from flash_measure.engine.geometry import (
    Circle2D,
    Line2D,
    angle_between_lines_deg,
    circle_center_distance,
    concentricity_mm,
    distance_between_parallel_lines,
    fit_circle_ransac,
    fit_line_ransac,
    line_parallelism_mm,
    line_perpendicularity_mm,
)
from flash_measure.engine.subpixel_edge import refine_edge_points_subpixel
from flash_measure.engine.tolerance import (
    DEFAULT_FLANGE_TOLERANCES,
    DEFAULT_RECT_TOLERANCES,
    FeatureResult,
    MeasurementRecord,
    MeasurementStatus,
    ToleranceEvaluator,
    ToleranceSpecExt,
)


@dataclass
class MetrologyConfig:
    use_undistort: bool = True
    ransac_iterations: int = 200
    ransac_threshold_mm: float = 0.05
    min_contour_area_px: int = 5000
    min_hole_area_px: int = 200
    subpixel_window: float = 5.0
    min_edge_gradient: float = 12.0


class MetrologyEngine:
    """Extracts physical geometric dimensions from CameraFrames using Homography calibration."""

    def __init__(self, config: Optional[MetrologyConfig] = None) -> None:
        self.config = config or MetrologyConfig()
        self._calibrator = CameraCalibrator()
        self._counter = 0

    def measure(
        self,
        frame: CameraFrame,
        calib: Optional[CalibrationData],
        part_type: str = "rect_stamping",
        camera_name: str = "VirtualMockCamera",
        tolerances: Optional[Dict[str, ToleranceSpecExt]] = None,
    ) -> MeasurementRecord:
        t0 = time.perf_counter()
        self._counter += 1
        mid = self._counter
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        if frame is None or frame.image is None or frame.image.size == 0:
            return MeasurementRecord(mid, ts, camera_name, part_type, MeasurementStatus.IMAGE_ERROR, 0.0, error_message="输入图像为空")

        if calib is None or not calib.is_valid or calib.homography is None:
            return MeasurementRecord(mid, ts, camera_name, part_type, MeasurementStatus.CALIBRATION_REQUIRED, (time.perf_counter() - t0) * 1000.0, error_message="标定参数无效或未加载标定文件")

        if not calib.matches_resolution(frame.width, frame.height):
            return MeasurementRecord(mid, ts, camera_name, part_type, MeasurementStatus.CALIBRATION_REQUIRED, (time.perf_counter() - t0) * 1000.0, error_message="图像分辨率与标定不匹配")

        try:
            gray_u8 = frame.to_gray_uint8()
            gray_f = frame.to_gray_float32()
            if self.config.use_undistort:
                gray_u8 = self._calibrator.undistort_image(gray_u8, calib)
                gray_f = self._calibrator.undistort_image(gray_f, calib)

            blurred = cv2.GaussianBlur(gray_u8, (3, 3), 0)
            border = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
            flag = cv2.THRESH_BINARY_INV if float(np.median(border)) > 127.0 else cv2.THRESH_BINARY
            _, binary = cv2.threshold(blurred, 0, 255, flag | cv2.THRESH_OTSU)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

            contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if not contours or hierarchy is None:
                raise RuntimeError("未检测到任何轮廓")

            hier = hierarchy[0]
            outer_idx, max_area = -1, 0.0
            for i, cnt in enumerate(contours):
                if hier[i][3] == -1:
                    area = cv2.contourArea(cnt)
                    if area >= self.config.min_contour_area_px and area > max_area:
                        max_area, outer_idx = area, i
            if outer_idx < 0:
                raise RuntimeError("未检测到满足最小面积的零件外轮廓")

            outer_cnt = contours[outer_idx].reshape(-1, 2).astype(np.float64)
            hole_cnts = [
                cnt.reshape(-1, 2).astype(np.float64)
                for j, cnt in enumerate(contours)
                if hier[j][3] == outer_idx and cv2.contourArea(cnt) >= self.config.min_hole_area_px
            ]

            resolved = part_type
            if resolved == "auto":
                perim = cv2.arcLength(contours[outer_idx], True)
                resolved = "flange_connector" if (4.0 * np.pi * max_area) / max(perim * perim, 1e-6) > 0.85 else "rect_stamping"

            if resolved == "flange_connector":
                features, overlay = self._measure_flange(gray_f, outer_cnt, hole_cnts, calib, tolerances)
            else:
                features, overlay = self._measure_rect(gray_f, outer_cnt, hole_cnts, calib, tolerances)

            overall = ToleranceEvaluator.aggregate_overall_status(features)
            return MeasurementRecord(mid, ts, camera_name, resolved, overall, (time.perf_counter() - t0) * 1000.0, features=features, overlay_data=overlay)
        except CalibrationError as exc:
            return MeasurementRecord(mid, ts, camera_name, part_type, MeasurementStatus.CALIBRATION_REQUIRED, (time.perf_counter() - t0) * 1000.0, error_message=str(exc))
        except Exception as exc:
            return MeasurementRecord(mid, ts, camera_name, part_type, MeasurementStatus.ERROR, (time.perf_counter() - t0) * 1000.0, error_message=str(exc))

    def _fit_hole_subpixel_world(self, gray_f: np.ndarray, cnt_uv: np.ndarray, calib: CalibrationData) -> Tuple[Circle2D, Circle2D, np.ndarray]:
        pts = cnt_uv[::max(1, len(cnt_uv) // 160)]
        normals = pts - np.mean(pts, axis=0)[None, :]
        refined_uv, _ = refine_edge_points_subpixel(gray_f, pts, normals, self.config.subpixel_window, min_gradient=self.config.min_edge_gradient)
        if len(refined_uv) < 8:
            raise RuntimeError("圆孔亚像素边缘点不足")
        c_px = fit_circle_ransac(refined_uv, self.config.ransac_iterations, 1.5)
        pts_mm = CameraCalibrator.pixels_to_world_batch(refined_uv, calib, already_undistorted=self.config.use_undistort)
        c_mm = fit_circle_ransac(pts_mm, self.config.ransac_iterations, self.config.ransac_threshold_mm)
        return c_mm, c_px, refined_uv

    def _measure_rect(self, gray_f: np.ndarray, outer_cnt: np.ndarray, hole_cnts: List[np.ndarray], calib: CalibrationData, tolerances: Optional[Dict[str, ToleranceSpecExt]]) -> Tuple[List[FeatureResult], Dict[str, Any]]:
        evaluator = ToleranceEvaluator(tolerances or DEFAULT_RECT_TOLERANCES)
        (rcx, rcy), (rw, rh), rangle = cv2.minAreaRect(outer_cnt.astype(np.float32))
        theta = np.deg2rad(rangle)
        c, s = np.cos(theta), np.sin(theta)
        u_loc = c * (outer_cnt[:, 0] - rcx) + s * (outer_cnt[:, 1] - rcy)
        v_loc = -s * (outer_cnt[:, 0] - rcx) + c * (outer_cnt[:, 1] - rcy)

        sides = [
            ("top", (v_loc < -0.35 * rh) & (np.abs(u_loc) < 0.36 * rw), np.array([s, -c])),
            ("bottom", (v_loc > 0.35 * rh) & (np.abs(u_loc) < 0.36 * rw), np.array([-s, c])),
            ("left", (u_loc < -0.35 * rw) & (np.abs(v_loc) < 0.36 * rh), np.array([-c, -s])),
            ("right", (u_loc > 0.35 * rw) & (np.abs(v_loc) < 0.36 * rh), np.array([c, s])),
        ]
        lines_mm, pts_mm_map, pts_px_map, all_uv = {}, {}, {}, []
        for name, mask, nvec in sides:
            pts = outer_cnt[mask]
            if len(pts) < 15:
                raise RuntimeError(f"矩形 {name} 边点数不足")
            pts_in = pts[::max(1, len(pts) // 160)]
            refined_uv, _ = refine_edge_points_subpixel(gray_f, pts_in, np.tile(nvec, (len(pts_in), 1)), self.config.subpixel_window, min_gradient=self.config.min_edge_gradient)
            if len(refined_uv) < 8:
                raise RuntimeError(f"矩形 {name} 边亚像素提取失败")
            all_uv.append(refined_uv)
            pts_px_map[name] = refined_uv
            pm = CameraCalibrator.pixels_to_world_batch(refined_uv, calib, already_undistorted=self.config.use_undistort)
            pts_mm_map[name] = pm
            lines_mm[name] = fit_line_ransac(pm, self.config.ransac_iterations, self.config.ransac_threshold_mm)

        d_tb = distance_between_parallel_lines(lines_mm["top"], lines_mm["bottom"], pts_mm_map["top"], pts_mm_map["bottom"])
        d_lr = distance_between_parallel_lines(lines_mm["left"], lines_mm["right"], pts_mm_map["left"], pts_mm_map["right"])
        if d_lr >= d_tb:
            length_mm, width_mm = d_lr, d_tb
            len_res = 0.5 * (lines_mm["left"].rms_residual + lines_mm["right"].rms_residual)
            wid_res = 0.5 * (lines_mm["top"].rms_residual + lines_mm["bottom"].rms_residual)
        else:
            length_mm, width_mm = d_tb, d_lr
            len_res = 0.5 * (lines_mm["top"].rms_residual + lines_mm["bottom"].rms_residual)
            wid_res = 0.5 * (lines_mm["left"].rms_residual + lines_mm["right"].rms_residual)

        features = [
            evaluator.evaluate_feature("length_mm", length_mm, fit_residual_mm=len_res),
            evaluator.evaluate_feature("width_mm", width_mm, fit_residual_mm=wid_res),
        ]

        holes_mm, holes_px = [], []
        for hcnt in hole_cnts:
            cm, cp, huv = self._fit_hole_subpixel_world(gray_f, hcnt, calib)
            holes_mm.append(cm)
            holes_px.append(cp)
            all_uv.append(huv)

        if len(holes_mm) >= 3:
            paired = sorted(zip(holes_mm, holes_px), key=lambda p: p[0].diameter)
            (h3_m, _), (h1_m, _), (h2_m, _) = paired[0], paired[1], paired[2]
            features.extend([
                evaluator.evaluate_feature("hole_1_diameter_mm", h1_m.diameter, fit_residual_mm=h1_m.rms_residual),
                evaluator.evaluate_feature("hole_2_diameter_mm", h2_m.diameter, fit_residual_mm=h2_m.rms_residual),
                evaluator.evaluate_feature("hole_3_diameter_mm", h3_m.diameter, fit_residual_mm=h3_m.rms_residual),
                evaluator.evaluate_feature("hole_1_2_distance_mm", circle_center_distance(h1_m, h2_m), fit_residual_mm=0.5 * (h1_m.rms_residual + h2_m.rms_residual)),
            ])
        else:
            for fn in ("hole_1_diameter_mm", "hole_2_diameter_mm", "hole_3_diameter_mm", "hole_1_2_distance_mm"):
                features.append(evaluator.evaluate_feature(fn, None, message=f"仅检测到 {len(holes_mm)} 个内孔"))

        overlay = {
            "outer_contour": outer_cnt,
            "circles_px": [(c.cx, c.cy, c.radius) for c in holes_px],
            "subpixel_points_px": np.vstack(all_uv) if all_uv else np.empty((0, 2)),
            "parallelism_mm": line_parallelism_mm(lines_mm["bottom"], pts_mm_map["top"]),
            "perpendicularity_mm": line_perpendicularity_mm(lines_mm["top"], pts_mm_map["left"]),
            "intersection_angle_deg": angle_between_lines_deg(lines_mm["top"], lines_mm["left"]),
        }
        return features, overlay

    def _measure_flange(self, gray_f: np.ndarray, outer_cnt: np.ndarray, hole_cnts: List[np.ndarray], calib: CalibrationData, tolerances: Optional[Dict[str, ToleranceSpecExt]]) -> Tuple[List[FeatureResult], Dict[str, Any]]:
        evaluator = ToleranceEvaluator(tolerances or DEFAULT_FLANGE_TOLERANCES)
        outer_m, outer_p, outer_uv = self._fit_hole_subpixel_world(gray_f, outer_cnt, calib)
        all_uv, circles_px = [outer_uv], [outer_p]
        holes_mm, holes_px = [], []
        for hcnt in hole_cnts:
            cm, cp, huv = self._fit_hole_subpixel_world(gray_f, hcnt, calib)
            holes_mm.append(cm)
            holes_px.append(cp)
            circles_px.append(cp)
            all_uv.append(huv)

        features = [evaluator.evaluate_feature("outer_diameter_mm", outer_m.diameter, fit_residual_mm=outer_m.rms_residual)]
        if len(holes_mm) >= 4:
            paired = sorted(zip(holes_mm, holes_px), key=lambda p: p[0].diameter)
            (m2_m, _), (m1_m, _), (m3_m, _), (in_m, _) = paired[0], paired[1], paired[2], paired[-1]
            features.extend([
                evaluator.evaluate_feature("inner_diameter_mm", in_m.diameter, fit_residual_mm=in_m.rms_residual),
                evaluator.evaluate_feature("concentricity_mm", concentricity_mm(outer_m, in_m), fit_residual_mm=0.5 * (outer_m.rms_residual + in_m.rms_residual)),
                evaluator.evaluate_feature("mount_1_diameter_mm", m1_m.diameter, fit_residual_mm=m1_m.rms_residual),
                evaluator.evaluate_feature("mount_2_diameter_mm", m2_m.diameter, fit_residual_mm=m2_m.rms_residual),
                evaluator.evaluate_feature("mount_3_diameter_mm", m3_m.diameter, fit_residual_mm=m3_m.rms_residual),
            ])
        else:
            for fn in ("inner_diameter_mm", "concentricity_mm", "mount_1_diameter_mm", "mount_2_diameter_mm", "mount_3_diameter_mm"):
                features.append(evaluator.evaluate_feature(fn, None, message=f"仅检测到 {len(holes_mm)} 个内孔"))

        overlay = {
            "outer_contour": outer_cnt,
            "circles_px": [(c.cx, c.cy, c.radius) for c in circles_px],
            "subpixel_points_px": np.vstack(all_uv),
        }
        return features, overlay
