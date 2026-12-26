"""Vispec 风格白色 CAD 矢量轮廓预览画布（含物理坐标缓存、引出线避让防重叠、标尺与选中高亮）。"""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QToolTip, QWidget

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator
from flash_measure.engine import WorkpieceResult
from flash_measure.engine.dxf_importer import DXFEntity
from flash_measure.engine.dxf_programmer import (
    DeviationMapResult,
    DeviationSample,
    deviation_error_to_rgb,
    hit_test_dxf_entity,
)


class CADPreviewWidget(QWidget):
    """在白色绘图区实时绘制实测工件的矢量几何轮廓、拟合图元、防重叠尺寸标注、DXF 点选编程与轮廓偏差矢量色谱图。"""

    part_clicked = pyqtSignal(int)
    dxf_entity_clicked = pyqtSignal(int, float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results: List[WorkpieceResult] = []
        self.img_size: Tuple[int, int] = (1280, 720)
        self.calib_data: Optional[CalibrationData] = None
        self.mm_per_pixel: float = 0.05
        self.physical_mode: bool = True
        self.show_annotations: bool = True
        self.selected_part_id: Optional[int] = None
        self.selected_feature_key: str = ""
        self._dxf_entities: List[DXFEntity] = []
        self._cad_program_mode: bool = False
        self._hovered_dxf_idx: Optional[int] = None
        self._deviation_map: Optional[DeviationMapResult] = None
        self._show_deviation_map: bool = True
        self._whisker_scale: float = 50.0
        self._hovered_dev_sample: Optional[DeviationSample] = None
        self._last_map_params: Tuple[float, float, float] = (0.0, 0.0, 1.0)  # ox, oy, scale
        self._cached_scene: Optional[Dict[str, Any]] = None
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._dragging: bool = False
        self._press_pos = QPointF(0.0, 0.0)
        self._last_pos = QPointF(0.0, 0.0)
        self._part_hit_rects: List[Tuple[int, QRectF]] = []
        self._hovered_part_id: Optional[int] = None
        self.setMinimumHeight(180)
        self.setMouseTracking(True)
        self.setStyleSheet("background-color: #ffffff; border: 1px solid #c0c4cc;")

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.2 if delta > 0 else 1.0 / 1.2
        new_zoom = max(0.5, min(20.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        c = QPointF(event.pos())
        w, h = float(max(1, self.width())), float(max(1, self.height()))
        center = QPointF(w * 0.5, h * 0.5)
        rel = c - center - self._pan_offset
        ratio = new_zoom / self._zoom
        self._pan_offset = c - center - rel * ratio
        self._zoom = new_zoom
        if abs(self._zoom - 1.0) < 0.02 and self._pan_offset.manhattanLength() < 4.0:
            self._zoom = 1.0
            self._pan_offset = QPointF(0.0, 0.0)
        self.update()
        event.accept()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._press_pos = QPointF(event.pos())
            self._last_pos = QPointF(event.pos())
            event.accept()
            return
        if event.button() == Qt.RightButton:
            self.reset_view()
            event.accept()
            return
        super().mousePressEvent(event)

    def _screen_to_world(self, pt: QPointF) -> Tuple[float, float]:
        ox, oy, scale = self._last_map_params
        s = max(scale, 1e-9)
        return ((pt.x() - ox) / s, (pt.y() - oy) / s)

    def _hit_test_deviation_sample(self, pt: QPointF, max_px: float = 10.0) -> Optional[DeviationSample]:
        if not (self._show_deviation_map and self._deviation_map and self._deviation_map.samples):
            return None
        ox, oy, scale = self._last_map_params
        sx, sy = pt.x(), pt.y()
        best: Optional[DeviationSample] = None
        best_d2 = max_px * max_px
        w_scale = self._whisker_scale
        for smp in self._deviation_map.samples:
            nx, ny = smp.nominal_xy
            ux, uy = smp.normal_xy
            tip_wx = nx + ux * smp.signed_error_mm * w_scale
            tip_wy = ny + uy * smp.signed_error_mm * w_scale
            x0, y0 = ox + nx * scale, oy + ny * scale
            x1, y1 = ox + tip_wx * scale, oy + tip_wy * scale
            # Distance to whisker segment (x0, y0)-(x1, y1)
            vx, vy = x1 - x0, y1 - y0
            l2 = vx * vx + vy * vy
            if l2 < 1e-6:
                d2 = (sx - x0) ** 2 + (sy - y0) ** 2
            else:
                t = max(0.0, min(1.0, ((sx - x0) * vx + (sy - y0) * vy) / l2))
                qx, qy = x0 + t * vx, y0 + t * vy
                d2 = (sx - qx) ** 2 + (sy - qy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best = smp
        return best

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        cur = QPointF(event.pos())
        if self._dragging:
            delta = cur - self._last_pos
            if (cur - self._press_pos).manhattanLength() > 4.0:
                self.setCursor(Qt.ClosedHandCursor)
            self._pan_offset += delta
            self._last_pos = cur
            self.update()
            event.accept()
            return

        need_update = False
        if self._cad_program_mode and self._dxf_entities:
            wx, wy = self._screen_to_world(cur)
            tol_mm = max(0.25, 10.0 / max(self._last_map_params[2], 1e-6))
            hit_idx = hit_test_dxf_entity(self._dxf_entities, (wx, wy), tol_mm=tol_mm)
            if hit_idx != self._hovered_dxf_idx:
                self._hovered_dxf_idx = hit_idx
                need_update = True
            self.setCursor(Qt.PointingHandCursor if hit_idx is not None else Qt.CrossCursor)
        else:
            if self._hovered_dxf_idx is not None:
                self._hovered_dxf_idx = None
                need_update = True
            hov_pid: Optional[int] = None
            for pid, rect in reversed(self._part_hit_rects):
                if rect.adjusted(-6.0, -6.0, 6.0, 6.0).contains(cur):
                    hov_pid = pid
                    break
            if hov_pid != self._hovered_part_id:
                self._hovered_part_id = hov_pid
                need_update = True
            self.setCursor(Qt.PointingHandCursor if hov_pid is not None else Qt.ArrowCursor)

        dev_hit = self._hit_test_deviation_sample(cur, max_px=9.0)
        if dev_hit is not self._hovered_dev_sample:
            self._hovered_dev_sample = dev_hit
            need_update = True
        if dev_hit is not None:
            tip = (
                f"理论: ({dev_hit.nominal_xy[0]:.3f}, {dev_hit.nominal_xy[1]:.3f}) mm\n"
                f"实测: ({dev_hit.actual_xy[0]:.3f}, {dev_hit.actual_xy[1]:.3f}) mm\n"
                f"法向偏差: {dev_hit.signed_error_um:+.1f} µm ({dev_hit.status})"
            )
            QToolTip.showText(event.globalPos(), tip, self)
        elif not self._cad_program_mode:
            QToolTip.hideText()

        if need_update:
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            cur = QPointF(event.pos())
            if (cur - self._press_pos).manhattanLength() <= 5.0:
                if self._cad_program_mode and self._dxf_entities:
                    wx, wy = self._screen_to_world(cur)
                    tol_mm = max(0.25, 10.0 / max(self._last_map_params[2], 1e-6))
                    hit_idx = hit_test_dxf_entity(self._dxf_entities, (wx, wy), tol_mm=tol_mm)
                    if hit_idx is not None:
                        self._hovered_dxf_idx = hit_idx
                        self.dxf_entity_clicked.emit(hit_idx, wx, wy)
                        self.update()
                        event.accept()
                        return
                for pid, rect in reversed(self._part_hit_rects):
                    if rect.adjusted(-6.0, -6.0, 6.0, 6.0).contains(cur):
                        self.set_selected_part(pid)
                        self.part_clicked.emit(pid)
                        break
            self.setCursor(Qt.CrossCursor if self._cad_program_mode else Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def set_results(
        self,
        results: List[WorkpieceResult],
        img_size: tuple,
        calib_data: Optional[CalibrationData] = None,
        mm_per_pixel: Optional[float] = None,
        selected_part_id: Optional[int] = None,
        physical_mode: Optional[bool] = None,
    ) -> None:
        self.results = results
        self.img_size = img_size
        if calib_data is not None:
            self.calib_data = calib_data
        if mm_per_pixel is not None:
            self.mm_per_pixel = float(mm_per_pixel)
        if selected_part_id is not None:
            self.selected_part_id = selected_part_id
        if physical_mode is not None:
            self.physical_mode = physical_mode
        self._rebuild_cache()
        self.update()

    def set_selected_part(self, part_id: Optional[int], feature_key: str = "") -> None:
        self.selected_part_id = part_id
        self.selected_feature_key = str(feature_key or "")
        self.update()

    def set_dxf_overlay(self, entities: List[DXFEntity]) -> None:
        """Overlay imported DXF engineering drawing entities in physical mm space."""
        self._dxf_entities = list(entities)
        self._hovered_dxf_idx = None
        if not entities:
            self._deviation_map = None
            self._hovered_dev_sample = None
        self.update()

    def set_cad_program_mode(self, enabled: bool) -> None:
        """Toggle CAD click-to-program mode for DXF entities."""
        self._cad_program_mode = bool(enabled)
        if not self._cad_program_mode:
            self._hovered_dxf_idx = None
        self.setCursor(Qt.CrossCursor if self._cad_program_mode else Qt.ArrowCursor)
        self.update()

    def set_deviation_map(self, result: Optional[DeviationMapResult]) -> None:
        """Set contour-to-DXF deviation whisker/heatmap data."""
        self._deviation_map = result
        self._hovered_dev_sample = None
        self.update()

    def set_show_deviation_map(self, visible: bool) -> None:
        self._show_deviation_map = bool(visible)
        self.update()

    def set_whisker_scale(self, scale: float) -> None:
        self._whisker_scale = max(10.0, min(200.0, float(scale)))
        self.update()

    def _to_world(self, pts_uv: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        iw, ih = self.img_size
        if (
            self.physical_mode
            and self.calib_data is not None
            and self.calib_data.is_valid
            and self.calib_data.homography is not None
            and self.calib_data.matches_resolution(iw, ih)
        ):
            return CameraCalibrator.pixels_to_world_batch(pts, self.calib_data, already_undistorted=True)
        if self.physical_mode and self.mm_per_pixel > 0:
            return pts * self.mm_per_pixel
        return pts

    def _rebuild_cache(self) -> None:
        """Pre-transform contours/lines/circles to world coordinates once per result update."""
        iw, ih = max(1, self.img_size[0]), max(1, self.img_size[1])
        corners_w = self._to_world(np.array([[0.0, 0.0], [float(iw), 0.0], [float(iw), float(ih)], [0.0, float(ih)]]))
        min_x, max_x = float(np.min(corners_w[:, 0])), float(np.max(corners_w[:, 0]))
        min_y, max_y = float(np.min(corners_w[:, 1])), float(np.max(corners_w[:, 1]))
        is_phys = self.physical_mode and (
            (self.calib_data is not None and self.calib_data.is_valid and self.calib_data.matches_resolution(iw, ih))
            or self.mm_per_pixel > 0
        )

        items = []
        for r in self.results:
            center_w = self._to_world(np.array([r.center_px]))[0]
            lines_w = []
            for p1, p2 in r.fitted_lines:
                lines_w.append(self._to_world(np.array([p1, p2])))

            circle_w = None
            if r.fitted_outer_circle is not None:
                ocx, ocy, orad = r.fitted_outer_circle
                cw = self._to_world(np.array([[ocx, ocy], [ocx + orad, ocy]]))
                rad_w = float(np.hypot(cw[1, 0] - cw[0, 0], cw[1, 1] - cw[0, 1]))
                circle_w = (float(cw[0, 0]), float(cw[0, 1]), rad_w)

            # Build clean, burr-free CAD outer geometry (prefer fitted primitives over raw noisy pixels)
            outer_w = None
            expected_sides = 6 if r.shape_type in ("六角螺母", "六边形") else (4 if r.shape_type in ("矩形", "正方形") else 0)
            if expected_sides > 0 and len(r.fitted_lines) == expected_sides:
                cx_r, cy_r = float(r.center_px[0]), float(r.center_px[1])
                segs = list(r.fitted_lines)
                mids = [((s[0][0] + s[1][0]) * 0.5, (s[0][1] + s[1][1]) * 0.5) for s in segs]
                order = sorted(range(len(segs)), key=lambda k: float(np.arctan2(mids[k][1] - cy_r, mids[k][0] - cx_r)))
                segs = [segs[k] for k in order]
                max_r_px = 0.0
                if r.outer_contour is not None and len(r.outer_contour) > 0:
                    cpts = r.outer_contour.reshape(-1, 2).astype(np.float64)
                    max_r_px = float(np.max(np.hypot(cpts[:, 0] - cx_r, cpts[:, 1] - cy_r)))
                corners = []
                n_seg = len(segs)
                valid_corners = True
                for k in range(n_seg):
                    (x1, y1), (x2, y2) = segs[k]
                    (x3, y3), (x4, y4) = segs[(k + 1) % n_seg]
                    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                    if abs(den) < 1e-4:
                        valid_corners = False
                        break
                    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
                    ix, iy = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                    if max_r_px > 10.0 and float(np.hypot(ix - cx_r, iy - cy_r)) > max_r_px * 1.45:
                        valid_corners = False
                        break
                    corners.append([ix, iy])
                if valid_corners and len(corners) == n_seg:
                    outer_w = self._to_world(np.array(corners, dtype=np.float64))

            if outer_w is None and circle_w is None and r.outer_contour is not None:
                peri = float(cv2.arcLength(r.outer_contour, True))
                eps = max(2.5, (0.012 if expected_sides > 0 else 0.003) * peri)
                simp = cv2.approxPolyDP(r.outer_contour, eps, True)
                pts = simp.reshape(-1, 2) if len(simp) >= 3 else r.outer_contour.reshape(-1, 2)
                outer_w = self._to_world(pts[::max(1, len(pts) // 240)])

            hole_circles_w = []
            holes_w = []
            if r.inner_contours and len(r.hole_details) == len(r.inner_contours):
                for h, hc in zip(r.hole_details, r.inner_contours):
                    if h.get("fit_ok") and h.get("r_px", 0.0) > 0.0 and h.get("is_circular", True):
                        hcx, hcy, hr = float(h["cx_px"]), float(h["cy_px"]), float(h["r_px"])
                        hcw = self._to_world(np.array([[hcx, hcy], [hcx + hr, hcy]]))
                        hrad_w = float(np.hypot(hcw[1, 0] - hcw[0, 0], hcw[1, 1] - hcw[0, 1]))
                        hole_circles_w.append((float(hcw[0, 0]), float(hcw[0, 1]), hrad_w))
                    else:
                        hperi = float(cv2.arcLength(hc, True))
                        hsimp = cv2.approxPolyDP(hc, max(1.5, 0.0025 * hperi), True)
                        hpts = hsimp.reshape(-1, 2) if len(hsimp) >= 3 else hc.reshape(-1, 2)
                        holes_w.append(self._to_world(hpts[::max(1, len(hpts) // 200)]))
            else:
                valid_holes = [h for h in r.hole_details if h.get("fit_ok") and h.get("r_px", 0.0) > 0.0 and h.get("is_circular", True)]
                if valid_holes:
                    for h in valid_holes:
                        hcx, hcy, hr = float(h["cx_px"]), float(h["cy_px"]), float(h["r_px"])
                        hcw = self._to_world(np.array([[hcx, hcy], [hcx + hr, hcy]]))
                        hrad_w = float(np.hypot(hcw[1, 0] - hcw[0, 0], hcw[1, 1] - hcw[0, 1]))
                        hole_circles_w.append((float(hcw[0, 0]), float(hcw[0, 1]), hrad_w))
                else:
                    for hc in r.inner_contours:
                        hperi = float(cv2.arcLength(hc, True))
                        hsimp = cv2.approxPolyDP(hc, max(1.5, 0.0025 * hperi), True)
                        hpts = hsimp.reshape(-1, 2) if len(hsimp) >= 3 else hc.reshape(-1, 2)
                        holes_w.append(self._to_world(hpts[::max(1, len(hpts) // 200)]))

            arcs_w = []
            for arc in getattr(r, "fitted_arcs", None) or []:
                acx, acy, arad = float(arc["cx_px"]), float(arc["cy_px"]), float(arc["r_px"])
                for a0, a1 in arc.get("segments_rad", []):
                    n_s = max(16, int(round(abs(a1 - a0) * 28.0)))
                    ts = np.linspace(float(a0), float(a1), n_s)
                    apts = np.column_stack([acx + arad * np.cos(ts), acy + arad * np.sin(ts)])
                    arcs_w.append(self._to_world(apts))

            items.append({
                "result": r,
                "outer_w": outer_w,
                "holes_w": holes_w,
                "hole_circles_w": hole_circles_w,
                "lines_w": lines_w,
                "arcs_w": arcs_w,
                "circle_w": circle_w,
                "center_w": (float(center_w[0]), float(center_w[1])),
            })

        self._cached_scene = {
            "bounds": (min_x, max_x, min_y, max_y),
            "is_phys": is_phys,
            "unit_str": "mm" if is_phys else "px",
            "items": items,
        }

    @staticmethod
    def _place_non_overlapping_rect(
        anchor_rect: QRectF,
        box_w: float,
        box_h: float,
        canvas_w: float,
        canvas_h: float,
        occupied: List[QRectF],
    ) -> QRectF:
        """Choose an annotation rectangle outside the part bounding box minimizing collisions."""
        gap = 8.0
        cx, cy = anchor_rect.center().x(), anchor_rect.center().y()
        candidates: List[QRectF] = []
        # Concentric rings around the anchor box + nudged positions past occupied boxes
        for ring in range(5):
            g_x = gap + ring * (box_w * 0.55)
            g_y = gap + ring * (box_h * 0.85)
            candidates.extend([
                QRectF(anchor_rect.right() + g_x, anchor_rect.top() - ring * 6.0, box_w, box_h),
                QRectF(anchor_rect.left() - box_w - g_x, anchor_rect.top() - ring * 6.0, box_w, box_h),
                QRectF(anchor_rect.right() + gap, anchor_rect.bottom() + g_y - box_h, box_w, box_h),
                QRectF(anchor_rect.left() - box_w - gap, anchor_rect.bottom() + g_y - box_h, box_w, box_h),
                QRectF(cx - box_w * 0.5, anchor_rect.top() - box_h - g_y, box_w, box_h),
                QRectF(cx - box_w * 0.5, anchor_rect.bottom() + g_y, box_w, box_h),
                QRectF(anchor_rect.right() + g_x, cy - box_h * 0.5, box_w, box_h),
                QRectF(anchor_rect.left() - box_w - g_x, cy - box_h * 0.5, box_w, box_h),
            ])
        for occ in occupied:
            candidates.extend([
                QRectF(occ.left(), occ.top() - box_h - 4.0, box_w, box_h),
                QRectF(occ.left(), occ.bottom() + 4.0, box_w, box_h),
                QRectF(occ.right() + 4.0, occ.top(), box_w, box_h),
                QRectF(occ.left() - box_w - 4.0, occ.top(), box_w, box_h),
            ])

        best_rect = candidates[0]
        best_score = float("inf")
        bounds = QRectF(4.0, 4.0, max(10.0, canvas_w - 8.0), max(10.0, canvas_h - 8.0))

        for cand in candidates:
            # Clamp inside visible canvas
            x = max(4.0, min(max(4.0, canvas_w - box_w - 4.0), cand.x()))
            y = max(4.0, min(max(4.0, canvas_h - box_h - 4.0), cand.y()))
            r = QRectF(x, y, box_w, box_h)

            penalty = 0.0
            for occ in occupied:
                inter = r.intersected(occ)
                if not inter.isEmpty():
                    penalty += inter.width() * inter.height() * 10.0
            if not bounds.contains(cand):
                penalty += 200.0
            # Stronger distance preference so labels stay adjacent to their own part rather than flying across the canvas
            dist = abs(r.center().x() - cx) + abs(r.center().y() - cy)
            score = penalty + dist * 0.35
            if score < best_score:
                best_score = score
                best_rect = r
                if penalty == 0.0 and dist < (box_w + box_h):
                    break
        occupied.append(best_rect)
        return best_rect

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#ffffff"))

        grid_pen = QPen(QColor("#f0f2f5"), 1)
        painter.setPen(grid_pen)
        for gx in range(0, w, 32):
            painter.drawLine(gx, 0, gx, h)
        for gy in range(0, h, 32):
            painter.drawLine(0, gy, w, gy)

        if self._cached_scene is None:
            self._rebuild_cache()
        scene = self._cached_scene
        assert scene is not None

        min_x, max_x, min_y, max_y = scene["bounds"]
        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)
        pad = 22.0
        base_scale = min((w - 2 * pad) / span_x, (h - 2 * pad) / span_y)
        scale = base_scale * self._zoom
        ox = (w - span_x * scale) * 0.5 - min_x * scale + self._pan_offset.x()
        oy = (h - span_y * scale) * 0.5 - min_y * scale + self._pan_offset.y()
        self._last_map_params = (ox, oy, scale)

        def map_pt(wx: float, wy: float) -> QPointF:
            return QPointF(ox + wx * scale, oy + wy * scale)

        # Draw imported DXF reference overlay (if any) in purple dashed lines + hover highlight
        if self._dxf_entities:
            for idx, ent in enumerate(self._dxf_entities):
                is_hov = self._cad_program_mode and self._hovered_dxf_idx == idx
                if is_hov:
                    painter.setPen(QPen(QColor("#0284c7"), 3.2, Qt.SolidLine))
                else:
                    painter.setPen(QPen(QColor("#9c36b5"), 1.4, Qt.DashDotLine))
                if ent.kind == "line" and len(ent.points) == 2:
                    painter.drawLine(map_pt(*ent.points[0]), map_pt(*ent.points[1]))
                elif ent.kind == "circle" and ent.radius > 0:
                    painter.drawEllipse(map_pt(*ent.center), ent.radius * scale, ent.radius * scale)
                elif ent.kind in ("arc", "polyline") and len(ent.points) >= 2:
                    qpts = [map_pt(px, py) for px, py in ent.points]
                    if ent.closed:
                        painter.drawPolygon(QPolygonF(qpts))
                    else:
                        painter.drawPolyline(QPolygonF(qpts))

        is_phys = scene["is_phys"]
        unit_str = scene["unit_str"]

        # Reserve axis, scale-bar, AND all workpiece bounding boxes before placing labels
        occupied: List[QRectF] = [
            QRectF(0.0, h - 55.0, 95.0, 55.0),
            QRectF(max(0.0, w - 130.0), h - 45.0, 130.0, 45.0),
        ]
        self._part_hit_rects = []
        pending_labels = []
        for entry in scene["items"]:
            r: WorkpieceResult = entry["result"]
            is_sel = self.selected_part_id is not None and r.part_id == self.selected_part_id
            if r.status == "NG":
                base_color = QColor("#c92a2a")
            elif r.status in ("ERROR", "CALIBRATION_REQUIRED", "CALIBRATION_BOARD_DETECTED"):
                base_color = QColor("#e67700")
            else:
                base_color = QColor("#1864ab")

            part_bbox: Optional[QRectF] = None
            if entry["outer_w"] is not None and len(entry["outer_w"]) > 0:
                poly_pts = [map_pt(p[0], p[1]) for p in entry["outer_w"]]
                poly = QPolygonF(poly_pts)
                part_bbox = poly.boundingRect()
                occupied.append(part_bbox.adjusted(-4.0, -4.0, 4.0, 4.0))
                self._part_hit_rects.append((r.part_id, part_bbox))
                if is_sel:
                    painter.setPen(QPen(QColor("#f59f00"), 4.0))
                    painter.drawPolygon(poly)
                painter.setPen(QPen(base_color, 2.2 if is_sel else 1.8))
                painter.drawPolygon(poly)

            if entry["lines_w"]:
                painter.setPen(QPen(QColor("#2b8a3e"), 1.6))
                for lw in entry["lines_w"]:
                    painter.drawLine(map_pt(lw[0, 0], lw[0, 1]), map_pt(lw[1, 0], lw[1, 1]))

            if entry.get("arcs_w"):
                painter.setPen(QPen(QColor("#0ca678"), 1.8))
                for aw in entry["arcs_w"]:
                    painter.drawPolyline(QPolygonF([map_pt(p[0], p[1]) for p in aw]))

            if entry["circle_w"] is not None:
                cx_w, cy_w, rad_w = entry["circle_w"]
                r_canvas = rad_w * scale
                c_pt = map_pt(cx_w, cy_w)
                c_rect = QRectF(c_pt.x() - r_canvas, c_pt.y() - r_canvas, 2.0 * r_canvas, 2.0 * r_canvas)
                if part_bbox is None:
                    part_bbox = c_rect
                    occupied.append(part_bbox.adjusted(-4.0, -4.0, 4.0, 4.0))
                    self._part_hit_rects.append((r.part_id, part_bbox))
                if is_sel and entry["outer_w"] is None:
                    painter.setPen(QPen(QColor("#f59f00"), 4.0))
                    painter.drawEllipse(c_pt, r_canvas, r_canvas)
                painter.setPen(QPen(base_color, 2.2 if is_sel else 1.8))
                painter.drawEllipse(c_pt, r_canvas, r_canvas)

            painter.setPen(QPen(QColor("#0b7285"), 1.5))
            for hcx_w, hcy_w, hrad_w in entry.get("hole_circles_w", []):
                painter.drawEllipse(map_pt(hcx_w, hcy_w), hrad_w * scale, hrad_w * scale)
            for hw in entry["holes_w"]:
                painter.drawPolygon(QPolygonF([map_pt(p[0], p[1]) for p in hw]))

            cpt = map_pt(*entry["center_w"])
            painter.setPen(QPen(QColor("#d9480f"), 1.3))
            painter.drawLine(QPointF(cpt.x() - 5, cpt.y()), QPointF(cpt.x() + 5, cpt.y()))
            painter.drawLine(QPointF(cpt.x(), cpt.y() - 5), QPointF(cpt.x(), cpt.y() + 5))

            if part_bbox is None:
                part_bbox = QRectF(cpt.x() - 12, cpt.y() - 12, 24, 24)
            occupied.append(part_bbox)
            pending_labels.append((r, base_color, is_sel, cpt, part_bbox))

        # Second pass: draw collision-free annotation cards with leader lines.
        # Auto-collapse full dimension cards when >6 parts exist so crowded scenes stay crisp (expand on click/hover).
        crowded = len(pending_labels) > 6
        title_font = QFont("Microsoft YaHei", 8, QFont.Bold)
        ann_font = QFont("Consolas", 7)
        painter.setFont(title_font)
        tfm = painter.fontMetrics()
        painter.setFont(ann_font)
        afm = painter.fontMetrics()

        for r, base_color, is_sel, cpt, bbox in pending_labels:
            expand_card = (not crowded) or is_sel or (r.part_id == self._hovered_part_id)
            if not expand_card:
                badge_txt = f"#{r.part_id}"
                bw_c = max(22.0, float(tfm.horizontalAdvance(badge_txt)) + 8.0)
                bh_c = 15.0
                b_rect = QRectF(cpt.x() + 5.0, cpt.y() - bh_c - 3.0, bw_c, bh_c)
                painter.fillRect(b_rect, QColor(255, 255, 255, 224))
                painter.setPen(QPen(base_color, 0.9))
                painter.drawRect(b_rect)
                painter.setFont(title_font)
                painter.setPen(base_color)
                painter.drawText(b_rect, Qt.AlignCenter, badge_txt)
                continue

            title_txt = f"#{r.part_id} {r.shape_type} [{r.status}]"
            ann_lines: List[str] = []
            if self.show_annotations and r.items:
                for it in r.items[:3]:
                    val_txt = f"{it.actual_mm:.2f}" if it.actual_mm is not None else "--"
                    if it.nominal_mm is not None and it.nominal_mm > 0 and it.status in ("OK", "NG"):
                        ann_lines.append(f"{it.name}: {val_txt}/{it.nominal_mm:.2f}{it.unit}")
                    else:
                        ann_lines.append(f"{it.name}: {val_txt}{it.unit}")

            box_w = max(tfm.horizontalAdvance(title_txt), *(afm.horizontalAdvance(s) for s in ann_lines)) + 12 if ann_lines else tfm.horizontalAdvance(title_txt) + 12
            box_h = 18.0 + len(ann_lines) * 13.0
            label_rect = self._place_non_overlapping_rect(bbox, box_w, box_h, float(w), float(h), occupied)

            # Thin leader line from part center to label box edge
            leader_pen = QPen(base_color, 1.0, Qt.DotLine)
            painter.setPen(leader_pen)
            painter.drawLine(cpt, label_rect.center())

            # Translucent white pill background so lines behind text stay clean
            painter.fillRect(label_rect, QColor(255, 255, 255, 238))
            painter.setPen(QPen(QColor("#f59f00") if is_sel else QColor("#ced4da"), 1.3 if is_sel else 0.8))
            painter.drawRect(label_rect)

            painter.setFont(title_font)
            painter.setPen(base_color)
            painter.drawText(QPointF(label_rect.left() + 5, label_rect.top() + 13), title_txt)

            painter.setFont(ann_font)
            painter.setPen(QColor("#343a40"))
            for li, txt in enumerate(ann_lines):
                painter.drawText(QPointF(label_rect.left() + 5, label_rect.top() + 26 + li * 13), txt)

        # V3.0 阶段四：轮廓偏差矢量色谱图 (Deviation Whisker / Heatmap Plot)
        if self._show_deviation_map and self._deviation_map and self._deviation_map.samples:
            dm = self._deviation_map
            w_scale = self._whisker_scale
            for smp in dm.samples:
                rgb = deviation_error_to_rgb(smp.signed_error_mm, dm.tol_plus_mm, dm.tol_minus_mm)
                col = QColor(rgb[0], rgb[1], rgb[2])
                p0 = map_pt(*smp.nominal_xy)
                tip_wx = smp.nominal_xy[0] + smp.normal_xy[0] * smp.signed_error_mm * w_scale
                tip_wy = smp.nominal_xy[1] + smp.normal_xy[1] * smp.signed_error_mm * w_scale
                p1 = map_pt(tip_wx, tip_wy)
                is_hov_smp = self._hovered_dev_sample is smp
                painter.setPen(QPen(col, 2.8 if is_hov_smp else 1.5))
                painter.drawLine(p0, p1)
                painter.setBrush(col)
                r_dot = 3.5 if is_hov_smp else 1.8
                painter.drawEllipse(p1, r_dot, r_dot)
            painter.setBrush(Qt.NoBrush)

            # Top-right compact deviation legend
            leg_w, leg_h = 158.0, 44.0
            leg_rect = QRectF(max(6.0, w - leg_w - 8.0), 8.0, leg_w, leg_h)
            painter.fillRect(leg_rect, QColor(255, 255, 255, 230))
            painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
            painter.drawRect(leg_rect)
            painter.setFont(QFont("Consolas", 7, QFont.Bold))
            painter.setPen(QColor("#1e293b"))
            painter.drawText(
                QPointF(leg_rect.left() + 6, leg_rect.top() + 13),
                f"偏差色谱 {int(w_scale)}x | 轮廓度 {dm.profile_error_mm*1000:.1f}µm",
            )
            painter.setFont(QFont("Consolas", 7))
            painter.setPen(QColor("#dc2626"))
            painter.drawText(QPointF(leg_rect.left() + 6, leg_rect.top() + 26), f"+Max:{dm.max_pos_mm*1000:+.1f}µm")
            painter.setPen(QColor("#1d4ed8"))
            painter.drawText(QPointF(leg_rect.left() + 82, leg_rect.top() + 26), f"-Min:{dm.max_neg_mm*1000:+.1f}µm")
            painter.setPen(QColor("#15803d"))
            painter.drawText(
                QPointF(leg_rect.left() + 6, leg_rect.top() + 39),
                f"公差:[{dm.tol_minus_mm*1000:+.0f},{dm.tol_plus_mm*1000:+.0f}]µm RMS:{dm.rms_mm*1000:.1f}µm",
            )

        if self._cad_program_mode:
            badge_rect = QRectF(8.0, 8.0, 178.0, 22.0)
            painter.fillRect(badge_rect, QColor(2, 132, 199, 225))
            painter.setFont(QFont("Microsoft YaHei", 8, QFont.Bold))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(badge_rect, Qt.AlignCenter, "CAD 点选编程模式 · 点击DXF图元")

        # 左下角 Vispec 风格 XY 坐标轴
        ax_x, ax_y = 26, h - 22
        painter.setPen(QPen(QColor("#1c7ed6"), 1.8))
        painter.drawLine(ax_x, ax_y, ax_x + 28, ax_y)
        painter.drawLine(ax_x, ax_y, ax_x, ax_y - 28)
        painter.setFont(QFont("Arial", 8, QFont.Bold))
        painter.drawText(ax_x + 32, ax_y + 4, f"X({unit_str})")
        painter.drawText(ax_x - 4, ax_y - 32, "Y")

        # 右下角物理比例尺
        bar_world = 10.0 if is_phys else 200.0
        bar_px = bar_world * scale
        if bar_px > w * 0.35:
            bar_world = 5.0 if is_phys else 100.0
            bar_px = bar_world * scale
        if bar_px >= 20.0:
            bx2 = w - 16.0
            bx1 = bx2 - bar_px
            by = h - 18.0
            painter.setPen(QPen(QColor("#495057"), 1.8))
            painter.drawLine(QPointF(bx1, by), QPointF(bx2, by))
            painter.drawLine(QPointF(bx1, by - 4), QPointF(bx1, by + 4))
            painter.drawLine(QPointF(bx2, by - 4), QPointF(bx2, by + 4))
            painter.setFont(QFont("Consolas", 8))
            painter.drawText(QPointF(bx1, by - 6), f"{bar_world:g} {unit_str}")
