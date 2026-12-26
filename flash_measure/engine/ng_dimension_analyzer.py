"""免模板尺寸与 NG 判定分析器：支持线段、长度、Mask 轮廓完整度分析及 Homography 物理坐标。"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator


@dataclass
class LineSegmentInfo:
    """边缘线段信息。"""

    p1: Tuple[int, int]
    p2: Tuple[int, int]
    length_px: float
    length_mm: float
    angle_deg: float


@dataclass
class NGAnalysisResult:
    """单项 NG 与尺寸分析结果。"""

    target_id: int
    mode_name: str
    value_text: str
    nominal_text: str
    diff_text: str
    is_ok: bool
    contour: Optional[np.ndarray] = None
    lines: List[LineSegmentInfo] = field(default_factory=list)
    coord_source: str = "pixel_scale"


class NGDimensionAnalyzer:
    """直接对当前视野工件执行线段、长度、Mask 轮廓分析与 OK/NG 判定（无需预先采模板）。"""

    def __init__(
        self,
        mm_per_pixel: float = 0.05,
        min_area_px: float = 1500.0,
        dark_on_light: bool = True,
        manual_thresh: Optional[int] = None,
        nominal_mm: float = 10.0,
        tolerance_mm: float = 0.5,
        min_solidity_pct: float = 92.0,
        calib_data: Optional[CalibrationData] = None,
        calibration_verified: bool = True,
        already_undistorted: bool = True,
    ):
        self.mm_per_pixel = mm_per_pixel
        self.min_area_px = min_area_px
        self.dark_on_light = dark_on_light
        self.manual_thresh = manual_thresh
        self.nominal_mm = nominal_mm
        self.tolerance_mm = tolerance_mm
        self.min_solidity_pct = min_solidity_pct
        self.calib_data = calib_data
        self.calibration_verified = calibration_verified
        self.already_undistorted = already_undistorted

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

    def _to_physical_points(self, pts_uv: np.ndarray, coord_source: str) -> np.ndarray:
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        if coord_source == "homography_world" and self.calib_data is not None:
            return CameraCalibrator.pixels_to_world_batch(
                pts, self.calib_data, already_undistorted=self.already_undistorted
            )
        if coord_source == "pixel_uncalibrated":
            return pts
        return pts * float(self.mm_per_pixel)

    def _extract_binary(self, bgr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        flag = cv2.THRESH_BINARY_INV if self.dark_on_light else cv2.THRESH_BINARY
        if self.manual_thresh is not None:
            _, binary = cv2.threshold(blurred, int(self.manual_thresh), 255, flag)
        else:
            _, binary = cv2.threshold(blurred, 0, 255, flag | cv2.THRESH_OTSU)
        k_size = max(3, (gray.shape[1] // 1000) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return gray, binary

    def _extract_lines(self, gray: np.ndarray, binary_roi: np.ndarray, coord_source: str) -> List[LineSegmentInfo]:
        edges = cv2.Canny(gray, 50, 150)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        edges = cv2.bitwise_and(edges, cv2.dilate(binary_roi, k))
        min_len = max(20.0, gray.shape[1] * 0.03)
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=40,
            minLineLength=min_len,
            maxLineGap=max(6.0, gray.shape[1] * 0.01),
        )
        items: List[LineSegmentInfo] = []
        if raw_lines is None or len(raw_lines) == 0:
            return items
        for line in np.asarray(raw_lines).reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in line]
            l_px = float(np.hypot(x2 - x1, y2 - y1))
            ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            pts_phys = self._to_physical_points(np.array([[x1, y1], [x2, y2]], dtype=np.float64), coord_source)
            l_phys = float(np.hypot(pts_phys[1, 0] - pts_phys[0, 0], pts_phys[1, 1] - pts_phys[0, 1]))
            items.append(
                LineSegmentInfo(
                    p1=(x1, y1),
                    p2=(x2, y2),
                    length_px=l_px,
                    length_mm=l_phys,
                    angle_deg=ang,
                )
            )
        items.sort(key=lambda s: s.length_px, reverse=True)
        return items[:12]

    def analyze(self, bgr_image: np.ndarray, mode: str) -> List[NGAnalysisResult]:
        """
        执行 NG 与尺寸分析:
        - "line": 线段长度分析 + 与标准值比对判定 OK/NG
        - "length": 工件长/宽尺寸分析 + 与标准值比对判定 OK/NG
        - "mask": Mask 轮廓面积、实体度（缺角/毛刺检测）+ OK/NG 判定
        """
        gray, binary = self._extract_binary(bgr_image)
        h_img, w_img = gray.shape[:2]
        coord_source = self._active_coord_source(w_img, h_img)
        uncalibrated = coord_source == "pixel_uncalibrated"
        results: List[NGAnalysisResult] = []

        if mode == "line":
            lines = self._extract_lines(gray, binary, coord_source)
            for idx, ln in enumerate(lines, start=1):
                if uncalibrated:
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="线段NG(需标定)",
                            value_text=f"{ln.length_px:.1f}px",
                            nominal_text="--",
                            diff_text="--",
                            is_ok=False,
                            lines=[ln],
                            coord_source=coord_source,
                        )
                    )
                else:
                    diff = ln.length_mm - self.nominal_mm
                    is_ok = abs(diff) <= self.tolerance_mm
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="线段NG",
                            value_text=f"{ln.length_mm:.3f}mm",
                            nominal_text=f"{self.nominal_mm:.2f}",
                            diff_text=f"{diff:+.3f}",
                            is_ok=is_ok,
                            lines=[ln],
                            coord_source=coord_source,
                        )
                    )
            return results

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid = [c for c in contours if cv2.contourArea(c) >= self.min_area_px]

        for idx, cnt in enumerate(valid, start=1):
            area = float(cv2.contourArea(cnt))
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            box_phys = self._to_physical_points(box, coord_source)
            edge1 = float(np.hypot(*(box_phys[1] - box_phys[0])))
            edge2 = float(np.hypot(*(box_phys[2] - box_phys[1])))
            short_val = min(edge1, edge2)
            long_val = max(edge1, edge2)

            if mode == "length":
                if uncalibrated:
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="长度NG(需标定)",
                            value_text=f"L={long_val:.1f} W={short_val:.1f}px",
                            nominal_text="--",
                            diff_text="--",
                            is_ok=False,
                            contour=cnt,
                            coord_source=coord_source,
                        )
                    )
                else:
                    diff = long_val - self.nominal_mm
                    is_ok = abs(diff) <= self.tolerance_mm
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="长度NG",
                            value_text=f"L={long_val:.2f} W={short_val:.2f}",
                            nominal_text=f"{self.nominal_mm:.2f}",
                            diff_text=f"{diff:+.3f}",
                            is_ok=is_ok,
                            contour=cnt,
                            coord_source=coord_source,
                        )
                    )
            elif mode == "mask":
                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity_pct = float((area / max(hull_area, 1e-5)) * 100.0)
                if uncalibrated:
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="Mask轮廓(需标定)",
                            value_text=f"完整度{solidity_pct:.1f}%",
                            nominal_text=f">={self.min_solidity_pct:.0f}%",
                            diff_text=f"S={area:.0f}px²",
                            is_ok=False,
                            contour=cnt,
                            coord_source=coord_source,
                        )
                    )
                else:
                    cnt_phys = self._to_physical_points(cnt.reshape(-1, 2), coord_source).astype(np.float32)
                    area_mm2 = float(cv2.contourArea(cnt_phys))
                    is_ok = solidity_pct >= self.min_solidity_pct
                    results.append(
                        NGAnalysisResult(
                            target_id=idx,
                            mode_name="Mask轮廓",
                            value_text=f"完整度{solidity_pct:.1f}%",
                            nominal_text=f">={self.min_solidity_pct:.0f}%",
                            diff_text=f"S={area_mm2:.2f}mm²",
                            is_ok=is_ok,
                            contour=cnt,
                            coord_source=coord_source,
                        )
                    )
        return results

    @staticmethod
    def draw_overlay(bgr_image: np.ndarray, results: List[NGAnalysisResult], mode: str) -> np.ndarray:
        """绘制线段、长度框或半透明 Mask 轮廓及 OK/NG 标注。"""
        vis = bgr_image.copy() if bgr_image.ndim == 3 else cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
        w_img = vis.shape[1]
        line_thick = max(2, w_img // 600)
        font_scale = max(0.65, w_img / 1700.0)
        font_thick = max(2, w_img // 950)

        if mode == "mask" and results:
            mask_layer = vis.copy()
            for r in results:
                if r.contour is not None:
                    fill = (0, 200, 0) if r.is_ok else (0, 0, 230)
                    cv2.drawContours(mask_layer, [r.contour], -1, fill, -1)
            vis = cv2.addWeighted(mask_layer, 0.30, vis, 0.70, 0)

        for r in results:
            color = (0, 220, 0) if r.is_ok else (0, 0, 255)
            status = "OK" if r.is_ok else "NG"
            if r.lines:
                for ln in r.lines:
                    cv2.line(vis, ln.p1, ln.p2, color, line_thick + 1, cv2.LINE_AA)
                    mx, my = (ln.p1[0] + ln.p2[0]) // 2, (ln.p1[1] + ln.p2[1]) // 2
                    txt = f"L{r.target_id}:{ln.length_mm:.2f}mm [{status}]"
                    cv2.putText(vis, txt, (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (0, 0, 0), font_thick + 2, cv2.LINE_AA)
                    cv2.putText(vis, txt, (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, color, font_thick, cv2.LINE_AA)
            elif r.contour is not None:
                cv2.drawContours(vis, [r.contour], -1, color, line_thick, cv2.LINE_AA)
                M = cv2.moments(r.contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    tag = f"#{r.target_id} [{status}] {r.value_text}"
                    cv2.putText(vis, tag, (cx - 70, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (0, 0, 0), font_thick + 2, cv2.LINE_AA)
                    cv2.putText(vis, tag, (cx - 70, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, color, font_thick, cv2.LINE_AA)
        return vis
