"""多模式模板匹配引擎：支持线段匹配、长度尺寸匹配、Mask 轮廓分析（Hu矩 + IoU）。"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class LineSegmentInfo:
    """单条边缘线段信息。"""

    p1: Tuple[int, int]
    p2: Tuple[int, int]
    length_px: float
    length_mm: float
    angle_deg: float


@dataclass
class TemplateProfile:
    """标准模板特征档案（支持线段、长度尺寸、Mask 轮廓三合一）。"""

    contour: np.ndarray
    mask_crop: np.ndarray
    center_px: Tuple[float, float]
    short_mm: float
    long_mm: float
    area_mm2: float
    lines: List[LineSegmentInfo] = field(default_factory=list)


@dataclass
class MatchItemResult:
    """单个候选目标的模板匹配结果。"""

    target_id: int
    mode: str
    score_pct: float
    detail_text: str
    is_match: bool
    contour: Optional[np.ndarray] = None
    matched_lines: List[LineSegmentInfo] = field(default_factory=list)
    mask_overlay: Optional[np.ndarray] = None


class TemplateMatcher:
    """支持线段、长度、Mask 轮廓分析的多模式模板匹配器。"""

    def __init__(self, mm_per_pixel: float = 0.05, min_area_px: float = 1500.0, dark_on_light: bool = True):
        self.mm_per_pixel = mm_per_pixel
        self.min_area_px = min_area_px
        self.dark_on_light = dark_on_light
        self.template: Optional[TemplateProfile] = None

    def _extract_binary(self, bgr_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        flag = cv2.THRESH_BINARY_INV if self.dark_on_light else cv2.THRESH_BINARY
        _, binary = cv2.threshold(blurred, 0, 255, flag | cv2.THRESH_OTSU)
        k_size = max(3, (gray.shape[1] // 1000) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return gray, binary

    def _extract_lines(self, gray: np.ndarray, binary_roi: Optional[np.ndarray] = None) -> List[LineSegmentInfo]:
        edges = cv2.Canny(gray, 50, 150)
        if binary_roi is not None:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            dilated = cv2.dilate(binary_roi, k)
            edges = cv2.bitwise_and(edges, dilated)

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
            items.append(
                LineSegmentInfo(
                    p1=(x1, y1),
                    p2=(x2, y2),
                    length_px=l_px,
                    length_mm=l_px * self.mm_per_pixel,
                    angle_deg=ang,
                )
            )
        items.sort(key=lambda s: s.length_px, reverse=True)
        return items[:30]

    @staticmethod
    def _normalized_mask(contour: np.ndarray, size: int = 128) -> np.ndarray:
        """将轮廓按旋转最小外接矩形对齐并归一化到固定尺寸二值 Mask，实现旋转/平移无关 IoU 比对。"""
        rect = cv2.minAreaRect(contour)
        (cx, cy), (w, h), angle = rect
        if w < h:
            w, h = h, w
            angle += 90.0
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        # 平移到中心
        scale = (size * 0.78) / max(w, h, 1.0)
        M[0, 0] *= scale
        M[0, 1] *= scale
        M[1, 0] *= scale
        M[1, 1] *= scale
        M[0, 2] = size / 2.0 - (M[0, 0] * cx + M[0, 1] * cy)
        M[1, 2] = size / 2.0 - (M[1, 0] * cx + M[1, 1] * cy)

        pts = contour.reshape(-1, 1, 2).astype(np.float32)
        warped = cv2.transform(pts, M).astype(np.int32)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.drawContours(mask, [warped], -1, 255, -1)
        return mask

    def capture_template(self, bgr_image: np.ndarray) -> TemplateProfile:
        """采集当前图像中的主工件作为标准模板。"""
        gray, binary = self._extract_binary(bgr_image)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid = [c for c in contours if cv2.contourArea(c) >= self.min_area_px]
        if not valid:
            raise ValueError("未检测到有效主工件，无法建立匹配模板")

        main_cnt = max(valid, key=cv2.contourArea)
        area = float(cv2.contourArea(main_cnt))
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(main_cnt)
        short_mm = float(min(rw, rh) * self.mm_per_pixel)
        long_mm = float(max(rw, rh) * self.mm_per_pixel)
        area_mm2 = float(area * (self.mm_per_pixel ** 2))

        tpl_mask = self._normalized_mask(main_cnt)
        roi_mask = np.zeros_like(binary)
        cv2.drawContours(roi_mask, [main_cnt], -1, 255, -1)
        lines = self._extract_lines(gray, roi_mask)

        self.template = TemplateProfile(
            contour=main_cnt,
            mask_crop=tpl_mask,
            center_px=(float(cx), float(cy)),
            short_mm=short_mm,
            long_mm=long_mm,
            area_mm2=area_mm2,
            lines=lines,
        )
        return self.template

    def match(self, bgr_image: np.ndarray, mode: str) -> List[MatchItemResult]:
        """
        按指定模式执行模板匹配:
        - "line": 线段匹配（提取并匹配与模板主线段长度相近的边缘线段）
        - "length": 长度尺寸匹配（比对候选工件的长/宽与模板标准长/宽的吻合度）
        - "mask": Mask 轮廓分析（Hu 矩形状距离 + 旋转对齐 Mask IoU 交并比）
        """
        if self.template is None:
            raise RuntimeError("请先采集标准模板")

        gray, binary = self._extract_binary(bgr_image)
        results: List[MatchItemResult] = []

        if mode == "line":
            lines = self._extract_lines(gray, binary)
            if not lines:
                return []
            ref_len = self.template.lines[0].length_mm if self.template.lines else self.template.long_mm
            matched: List[LineSegmentInfo] = []
            for idx, ln in enumerate(lines, start=1):
                err_ratio = abs(ln.length_mm - ref_len) / max(ref_len, 1e-5)
                score = max(0.0, (1.0 - err_ratio) * 100.0)
                is_ok = score >= 85.0
                if is_ok:
                    matched.append(ln)
                results.append(
                    MatchItemResult(
                        target_id=idx,
                        mode="线段匹配",
                        score_pct=score,
                        detail_text=f"L={ln.length_mm:.2f}mm (参考{ref_len:.2f}mm)",
                        is_match=is_ok,
                        matched_lines=[ln],
                    )
                )
            return results[:12]

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        valid = [c for c in contours if cv2.contourArea(c) >= self.min_area_px]

        for idx, cnt in enumerate(valid, start=1):
            area = float(cv2.contourArea(cnt))
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            short_mm = float(min(rw, rh) * self.mm_per_pixel)
            long_mm = float(max(rw, rh) * self.mm_per_pixel)

            if mode == "length":
                err_l = abs(long_mm - self.template.long_mm) / max(self.template.long_mm, 1e-5)
                err_w = abs(short_mm - self.template.short_mm) / max(self.template.short_mm, 1e-5)
                score = max(0.0, (1.0 - 0.5 * (err_l + err_w)) * 100.0)
                is_ok = score >= 92.0
                results.append(
                    MatchItemResult(
                        target_id=idx,
                        mode="长度匹配",
                        score_pct=score,
                        detail_text=f"L={long_mm:.2f} W={short_mm:.2f}mm",
                        is_match=is_ok,
                        contour=cnt,
                    )
                )
            elif mode == "mask":
                hu_dist = cv2.matchShapes(self.template.contour, cnt, cv2.CONTOURS_MATCH_I1, 0.0)
                cand_mask = self._normalized_mask(cnt)
                inter = np.logical_and(self.template.mask_crop > 0, cand_mask > 0)
                union = np.logical_or(self.template.mask_crop > 0, cand_mask > 0)
                iou = float(np.sum(inter) / max(np.sum(union), 1))
                # 综合 IoU (70%) 与 Hu 矩形状分 (30%)
                hu_score = max(0.0, 1.0 - min(hu_dist, 1.0))
                score = (0.7 * iou + 0.3 * hu_score) * 100.0
                is_ok = iou >= 0.85
                area_mm2 = area * (self.mm_per_pixel ** 2)
                results.append(
                    MatchItemResult(
                        target_id=idx,
                        mode="Mask轮廓",
                        score_pct=score,
                        detail_text=f"IoU={iou*100:.1f}% 面积={area_mm2:.1f}mm²",
                        is_match=is_ok,
                        contour=cnt,
                    )
                )

        return results

    @staticmethod
    def draw_overlay(bgr_image: np.ndarray, results: List[MatchItemResult], mode: str) -> np.ndarray:
        """将模板匹配结果（线段 / 长度框 / 半透明 Mask 轮廓）绘制到图像上。"""
        vis = bgr_image.copy() if bgr_image.ndim == 3 else cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
        w_img = vis.shape[1]
        line_thick = max(2, w_img // 600)
        font_scale = max(0.65, w_img / 1700.0)
        font_thick = max(2, w_img // 950)

        if mode == "mask" and results:
            mask_layer = vis.copy()
            for r in results:
                if r.contour is not None:
                    fill_color = (0, 200, 0) if r.is_match else (0, 0, 220)
                    cv2.drawContours(mask_layer, [r.contour], -1, fill_color, -1)
            vis = cv2.addWeighted(mask_layer, 0.30, vis, 0.70, 0)

        for r in results:
            color = (0, 220, 0) if r.is_match else (0, 60, 255)
            if r.matched_lines:
                for ln in r.matched_lines:
                    cv2.line(vis, ln.p1, ln.p2, (255, 255, 0) if r.is_match else (0, 100, 255), line_thick + 1, cv2.LINE_AA)
                    mx, my = (ln.p1[0] + ln.p2[0]) // 2, (ln.p1[1] + ln.p2[1]) // 2
                    txt = f"L{r.target_id}:{ln.length_mm:.2f}mm"
                    cv2.putText(vis, txt, (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (0, 0, 0), font_thick + 2, cv2.LINE_AA)
                    cv2.putText(vis, txt, (mx, my - 6), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (255, 255, 0), font_thick, cv2.LINE_AA)
            elif r.contour is not None:
                cv2.drawContours(vis, [r.contour], -1, color, line_thick, cv2.LINE_AA)
                M = cv2.moments(r.contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    tag = f"M#{r.target_id} {r.score_pct:.1f}%"
                    cv2.putText(vis, tag, (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick + 2, cv2.LINE_AA)
                    cv2.putText(vis, tag, (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thick, cv2.LINE_AA)
        return vis
