"""ZoomableImageWidget — 支持 20MP 流畅缩放平移、PCS 卡尺交互与矢量 CAD 尺寸划线的影像画布。"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.engine import (
    CaliperMeasurementResult,
    CaliperROI,
    FixturePose,
    WorkpieceResult,
)
from flash_measure.engine.caliper import pixels_to_world_mm
from flash_measure.ui.caliper_overlay import (
    apply_caliper_handle_drag,
    draw_calipers_overlay,
    hit_test_caliper_handle,
    move_caliper_to_image_px,
)


class AspectViewport(QWidget):
    """Exact aspect-ratio host widget so ZoomableImageWidget always matches camera resolution with zero black bars."""

    def __init__(self, child: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._child = child
        self._aspect_w = 5472
        self._aspect_h = 3648
        self._child.setParent(self)
        self.setStyleSheet("background: transparent;")

    def set_aspect_resolution(self, w: int, h: int) -> None:
        w = max(1, int(w))
        h = max(1, int(h))
        changed = (w != self._aspect_w or h != self._aspect_h)
        self._aspect_w = w
        self._aspect_h = h
        if changed or self._child.width() <= 0 or self._child.height() <= 0:
            self._relayout()
        else:
            # Verify child aspect matches current viewport geometry
            cur_r = float(self._child.width()) / float(max(1, self._child.height()))
            tgt_r = float(w) / float(h)
            if abs(cur_r - tgt_r) > 0.01:
                self._relayout()

    def _relayout(self) -> None:
        vw = max(1, self.width())
        vh = max(1, self.height())
        ratio = float(self._aspect_w) / float(self._aspect_h)
        if (float(vw) / float(vh)) > ratio:
            fit_h = vh
            fit_w = max(1, int(round(vh * ratio)))
        else:
            fit_w = vw
            fit_h = max(1, int(round(vw / ratio)))
        self._child.setGeometry((vw - fit_w) // 2, (vh - fit_h) // 2, fit_w, fit_h)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._relayout()


class ZoomableImageWidget(QWidget):
    """支持鼠标滚轮以光标为中心缩放、左键拖拽平移、双击/右键还原及特征高亮的影像画布。"""

    hover_moved = pyqtSignal(float, float)
    hover_left = pyqtSignal()
    zoom_changed = pyqtSignal(float)
    caliper_moved = pyqtSignal(str, float, float)
    caliper_handle_dragged = pyqtSignal(str, str, float, float)
    caliper_drag_finished = pyqtSignal(str)
    caliper_selected = pyqtSignal(str)

    def __init__(self, placeholder: str = "影像视窗", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap: Optional[QPixmap] = None
        self._zoom: float = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._dragging: bool = False
        self._last_pos = QPointF(0.0, 0.0)
        self._hl_part_id: Optional[int] = None
        self._hl_center_norm: Optional[Tuple[float, float]] = None
        self._hl_bbox_norm: Optional[Tuple[float, float, float, float]] = None
        self._hl_label: str = ""
        # V3.0 Phase 1: Interactive caliper overlay state
        self._calipers: List[CaliperROI] = []
        self._caliper_results: Dict[str, CaliperMeasurementResult] = {}
        self._caliper_fixture: FixturePose = FixturePose()
        self._caliper_calib: Optional[CalibrationData] = None
        self._caliper_scale: float = 0.05
        self._caliper_selected_id: Optional[str] = None
        self._caliper_undistorted: bool = False
        self._caliper_locked: bool = False
        self._caliper_full_size: Tuple[int, int] = (0, 0)
        self._dragging_caliper_id: Optional[str] = None
        self._dragging_caliper_handle: Optional[str] = None
        self._drag_caliper_offset_px: Tuple[float, float] = (0.0, 0.0)
        # CAD engineering dimension callouts overlay (synced with FlashAnalyzer results)
        self._cad_results: List[WorkpieceResult] = []
        self._show_cad_dims: bool = True
        self._cad_scale: float = 0.0
        self._cad_full_size: Tuple[int, int] = (0, 0)
        self.setMouseTracking(True)

    def set_cad_overlay(
        self,
        results: List[WorkpieceResult],
        enabled: bool = True,
        mm_per_pixel: float = 0.0,
        full_img_size: Tuple[int, int] = (0, 0),
    ) -> None:
        self._cad_results = list(results)
        self._show_cad_dims = bool(enabled)
        self._cad_scale = float(mm_per_pixel)
        self._cad_full_size = full_img_size
        self.update()

    def set_caliper_overlay(
        self,
        calipers: List[CaliperROI],
        results: Dict[str, CaliperMeasurementResult],
        fixture: FixturePose,
        calib_data: Optional[CalibrationData],
        mm_per_pixel: float,
        selected_id: Optional[str] = None,
        already_undistorted: bool = False,
        locked: bool = False,
        full_img_size: Tuple[int, int] = (0, 0),
    ) -> None:
        self._calipers = list(calipers)
        self._caliper_results = dict(results)
        self._caliper_fixture = fixture
        self._caliper_calib = calib_data
        self._caliper_scale = float(mm_per_pixel)
        self._caliper_selected_id = selected_id
        self._caliper_undistorted = bool(already_undistorted)
        self._caliper_locked = bool(locked)
        self._caliper_full_size = full_img_size
        self.update()

    def _full_img_to_screen(self, u: float, v: float) -> QPointF:
        scale, ox, oy = self._base_scale_and_origin()
        if self._pixmap is None or self._pixmap.isNull():
            return QPointF(0.0, 0.0)
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        fw = float(self._caliper_full_size[0]) if self._caliper_full_size[0] > 0 else pw
        fh = float(self._caliper_full_size[1]) if self._caliper_full_size[1] > 0 else ph
        return QPointF(ox + (u / max(fw, 1.0)) * pw * scale, oy + (v / max(fh, 1.0)) * ph * scale)

    def _screen_to_full_img(self, pt: QPointF) -> Optional[Tuple[float, float]]:
        if self._pixmap is None or self._pixmap.isNull():
            return None
        scale, ox, oy = self._base_scale_and_origin()
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        if scale <= 0 or pw <= 0 or ph <= 0:
            return None
        fw = float(self._caliper_full_size[0]) if self._caliper_full_size[0] > 0 else pw
        fh = float(self._caliper_full_size[1]) if self._caliper_full_size[1] > 0 else ph
        u = ((pt.x() - ox) / (pw * scale)) * fw
        v = ((pt.y() - oy) / (ph * scale)) * fh
        return u, v

    def set_highlight_overlay(
        self,
        part_id: Optional[int] = None,
        center_norm: Optional[Tuple[float, float]] = None,
        bbox_norm: Optional[Tuple[float, float, float, float]] = None,
        label: str = "",
    ) -> None:
        self._hl_part_id = part_id
        self._hl_center_norm = center_norm
        self._hl_bbox_norm = bbox_norm
        self._hl_label = label
        self.update()

    def visible_image_pixel_size(self, full_w: int, full_h: int) -> Tuple[int, int]:
        """Compute currently visible FOV pixel size (width, height) inside the canvas."""
        if full_w <= 0 or full_h <= 0:
            return 0, 0
        if self._zoom <= 1.001 or self.width() <= 0 or self.height() <= 0:
            return int(full_w), int(full_h)
        pw = float(self._pixmap.width()) if (self._pixmap is not None and not self._pixmap.isNull()) else float(full_w)
        ph = float(self._pixmap.height()) if (self._pixmap is not None and not self._pixmap.isNull()) else float(full_h)
        if pw <= 0 or ph <= 0:
            return int(full_w), int(full_h)
        ww, wh = float(self.width()), float(self.height())
        scale = min(ww / pw, wh / ph) * self._zoom
        if scale <= 1e-9:
            return int(full_w), int(full_h)
        # Map visible widget area back to full-resolution camera pixels
        vis_w_disp = min(pw, ww / scale)
        vis_h_disp = min(ph, wh / scale)
        vw = max(1, min(int(full_w), int(round(vis_w_disp * (full_w / pw)))))
        vh = max(1, min(int(full_h), int(round(vis_h_disp * (full_h / ph)))))
        return vw, vh

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802
        self._pixmap = pixmap
        self.update()

    def setText(self, text: str) -> None:  # noqa: N802
        self._placeholder = text
        self._pixmap = None
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._offset = QPointF(0.0, 0.0)
        self.setCursor(Qt.ArrowCursor)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def focus_on_norm(self, nx: float, ny: float, target_zoom: float = 2.6) -> None:
        """Center and zoom the canvas onto normalized image coordinates (nx, ny) in [0, 1]."""
        if self._pixmap is None or self._pixmap.isNull():
            return
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        ww, wh = float(self.width()), float(self.height())
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return
        self._zoom = max(1.0, min(10.0, float(target_zoom)))
        scale = min(ww / pw, wh / ph) * self._zoom
        dw, dh = pw * scale, ph * scale
        self._offset = QPointF((0.5 - nx) * dw, (0.5 - ny) * dh)
        self._clamp_offset()
        self.setCursor(Qt.OpenHandCursor if self._zoom > 1.0 else Qt.ArrowCursor)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _clamp_offset(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self._offset = QPointF(0.0, 0.0)
            return
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        ww, wh = float(self.width()), float(self.height())
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return
        scale = min(ww / pw, wh / ph) * self._zoom
        dw, dh = pw * scale, ph * scale
        max_dx = max(0.0, (dw - ww) * 0.5)
        max_dy = max(0.0, (dh - wh) * 0.5)
        self._offset = QPointF(
            max(-max_dx, min(max_dx, self._offset.x())),
            max(-max_dy, min(max_dy, self._offset.y())),
        )

    def _base_scale_and_origin(self) -> tuple:
        if self._pixmap is None or self._pixmap.isNull():
            return 1.0, 0.0, 0.0
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        ww, wh = float(self.width()), float(self.height())
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return 1.0, 0.0, 0.0
        base = min(ww / pw, wh / ph)
        scale = base * self._zoom
        dw, dh = pw * scale, ph * scale
        ox = (ww - dw) * 0.5 + self._offset.x()
        oy = (wh - dh) * 0.5 + self._offset.y()
        return scale, ox, oy

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        if self._pixmap is None or self._pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.2 if delta > 0 else 1.0 / 1.2
        new_zoom = max(1.0, min(30.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return

        cursor = QPointF(event.pos())
        old_scale, old_ox, old_oy = self._base_scale_and_origin()
        img_x = (cursor.x() - old_ox) / max(old_scale, 1e-9)
        img_y = (cursor.y() - old_oy) / max(old_scale, 1e-9)

        self._zoom = new_zoom
        if self._zoom <= 1.001:
            self._zoom = 1.0
            self._offset = QPointF(0.0, 0.0)
            self.setCursor(Qt.ArrowCursor)
        else:
            pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
            ww, wh = float(self.width()), float(self.height())
            new_scale = min(ww / pw, wh / ph) * self._zoom
            new_ox = cursor.x() - img_x * new_scale
            new_oy = cursor.y() - img_y * new_scale
            self._offset = QPointF(
                new_ox - (ww - pw * new_scale) * 0.5,
                new_oy - (wh - ph * new_scale) * 0.5,
            )
            self._clamp_offset()
            self.setCursor(Qt.OpenHandCursor)
        self.zoom_changed.emit(self._zoom)
        self.update()
        event.accept()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton and self._pixmap is not None and not self._pixmap.isNull():
            if not self._caliper_locked and self._calipers:
                hit_id, handle_name = hit_test_caliper_handle(
                    QPointF(event.pos()),
                    self._calipers,
                    self._caliper_fixture,
                    self._caliper_calib,
                    self._caliper_scale,
                    self._full_img_to_screen,
                    selected_caliper_id=self._caliper_selected_id,
                    already_undistorted=self._caliper_undistorted,
                    screen_to_img=self._screen_to_full_img,
                )
                if hit_id is not None and handle_name is not None:
                    self._dragging_caliper_id = hit_id
                    self._dragging_caliper_handle = handle_name
                    self._caliper_selected_id = hit_id
                    self._drag_caliper_offset_px = (0.0, 0.0)
                    if handle_name == "move":
                        roi = next((c for c in self._calipers if c.caliper_id == hit_id), None)
                        uv_click = self._screen_to_full_img(QPointF(event.pos()))
                        if roi is not None and uv_click is not None:
                            from flash_measure.engine.caliper import world_mm_to_pixels
                            w_ctr = self._caliper_fixture.local_to_world(np.array([roi.center_local_mm], dtype=np.float64))
                            distort_proj = bool(self._caliper_calib is not None and self._caliper_calib.is_valid and not self._caliper_undistorted)
                            ctr_px = world_mm_to_pixels(w_ctr, calib_data=self._caliper_calib, mm_per_pixel=self._caliper_scale, distort=distort_proj)[0]
                            self._drag_caliper_offset_px = (float(ctr_px[0] - uv_click[0]), float(ctr_px[1] - uv_click[1]))
                        self.setCursor(Qt.SizeAllCursor)
                    else:
                        self.setCursor(Qt.CrossCursor)
                    self.caliper_selected.emit(hit_id)
                    self.update()
                    event.accept()
                    return
            self._dragging = True
            self._last_pos = QPointF(event.pos())
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.RightButton:
            self.reset_view()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging_caliper_id is not None and self._dragging_caliper_handle is not None and not self._caliper_locked:
            uv = self._screen_to_full_img(QPointF(event.pos()))
            if uv is not None:
                if self._dragging_caliper_handle == "move":
                    du, dv = self._drag_caliper_offset_px
                    self.caliper_handle_dragged.emit(self._dragging_caliper_id, "move", uv[0] + du, uv[1] + dv)
                else:
                    self.caliper_handle_dragged.emit(self._dragging_caliper_id, self._dragging_caliper_handle, uv[0], uv[1])
            event.accept()
            return
        if self._dragging:
            cur = QPointF(event.pos())
            self._offset += cur - self._last_pos
            self._last_pos = cur
            self._clamp_offset()
            self.update()
            event.accept()
            return
        if self._pixmap is not None and not self._pixmap.isNull():
            if not self._caliper_locked and self._calipers:
                hover_id, hover_h = hit_test_caliper_handle(
                    QPointF(event.pos()),
                    self._calipers,
                    self._caliper_fixture,
                    self._caliper_calib,
                    self._caliper_scale,
                    self._full_img_to_screen,
                    selected_caliper_id=self._caliper_selected_id,
                    already_undistorted=self._caliper_undistorted,
                    screen_to_img=self._screen_to_full_img,
                )
                if hover_id is not None:
                    self.setCursor(Qt.SizeAllCursor if hover_h == "move" else Qt.CrossCursor)
                else:
                    self.setCursor(Qt.OpenHandCursor if self._zoom > 1.0 else Qt.ArrowCursor)
            scale, ox, oy = self._base_scale_and_origin()
            pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
            if scale > 0 and pw > 0 and ph > 0:
                nx = (event.pos().x() - ox) / (pw * scale)
                ny = (event.pos().y() - oy) / (ph * scale)
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    self.hover_moved.emit(nx, ny)
                else:
                    self.hover_left.emit()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self.hover_left.emit()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._clamp_offset()
        super().resizeEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton and self._dragging_caliper_id is not None:
            cid = self._dragging_caliper_id
            self._dragging_caliper_id = None
            self._dragging_caliper_handle = None
            self.setCursor(Qt.OpenHandCursor if self._zoom > 1.0 else Qt.ArrowCursor)
            self.caliper_drag_finished.emit(cid)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.OpenHandCursor if self._zoom > 1.0 else Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101318"))
        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#9aa2b1"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            return

        scale, ox, oy = self._base_scale_and_origin()
        painter.setRenderHint(QPainter.SmoothPixmapTransform, scale < 2.5)
        target = QRectF(ox, oy, self._pixmap.width() * scale, self._pixmap.height() * scale)
        source = QRectF(0, 0, self._pixmap.width(), self._pixmap.height())
        painter.drawPixmap(target, self._pixmap, source)

        if self._hl_part_id is not None and self._hl_center_norm is not None:
            from PyQt5.QtGui import QPen

            dw, dh = self._pixmap.width() * scale, self._pixmap.height() * scale
            cx_s = ox + self._hl_center_norm[0] * dw
            cy_s = oy + self._hl_center_norm[1] * dh
            painter.setPen(QPen(QColor("#ff922b"), 2.0))
            painter.drawLine(QPointF(cx_s - 12, cy_s), QPointF(cx_s + 12, cy_s))
            painter.drawLine(QPointF(cx_s, cy_s - 12), QPointF(cx_s, cy_s + 12))
            if self._hl_label:
                painter.setFont(QFont("Microsoft YaHei UI", 9, QFont.Bold))
                painter.drawText(QPointF(cx_s + 10, cy_s - 8), self._hl_label)

        if self._calipers:
            draw_calipers_overlay(
                painter,
                self._calipers,
                self._caliper_results,
                self._caliper_fixture,
                self._caliper_calib,
                self._caliper_scale,
                self._full_img_to_screen,
                selected_caliper_id=self._caliper_selected_id,
                already_undistorted=self._caliper_undistorted,
            )

        if self._show_cad_dims and self._cad_results:
            self._draw_cad_overlays(painter)

        if self._zoom > 1.01 or abs(self._offset.x()) > 1.0 or abs(self._offset.y()) > 1.0:
            badge = f"{self._zoom:.1f}x  |  左键拖拽移动 · 双击/右键还原"
            painter.setFont(QFont("Microsoft YaHei UI", 9))
            fm = painter.fontMetrics()
            tw, th = fm.horizontalAdvance(badge) + 16, fm.height() + 8
            bg_rect = QRectF(10, 10, tw, th)
            painter.fillRect(bg_rect, QColor(16, 19, 24, 190))
            painter.setPen(QColor("#38bdf8"))
            painter.drawText(bg_rect, Qt.AlignCenter, badge)

    def _cad_img_to_screen(self, u: float, v: float) -> QPointF:
        scale, ox, oy = self._base_scale_and_origin()
        if self._pixmap is None or self._pixmap.isNull():
            return QPointF(0.0, 0.0)
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        fw = float(self._cad_full_size[0]) if self._cad_full_size[0] > 0 else (
            float(self._caliper_full_size[0]) if self._caliper_full_size[0] > 0 else pw
        )
        fh = float(self._cad_full_size[1]) if self._cad_full_size[1] > 0 else (
            float(self._caliper_full_size[1]) if self._caliper_full_size[1] > 0 else ph
        )
        return QPointF(ox + (u / max(fw, 1.0)) * pw * scale, oy + (v / max(fh, 1.0)) * ph * scale)

    @staticmethod
    def _cad_place_free_rect(
        desired_center: QPointF,
        w: float,
        h: float,
        occupied: List[QRectF],
    ) -> QRectF:
        offsets = [(0.0, 0.0), (0.0, -18.0), (0.0, 18.0), (28.0, 0.0), (-28.0, 0.0), (0.0, -36.0), (0.0, 36.0)]
        best = QRectF(desired_center.x() - w * 0.5, desired_center.y() - h * 0.5, w, h)
        for dx, dy in offsets:
            cand = QRectF(desired_center.x() + dx - w * 0.5, desired_center.y() + dy - h * 0.5, w, h)
            if not any(cand.adjusted(-2, -2, 2, 2).intersects(occ) for occ in occupied):
                best = cand
                break
        occupied.append(best)
        return best

    @staticmethod
    def _cad_arrow_head(painter: QPainter, p1: QPointF, p2: QPointF, color: QColor) -> None:
        from PyQt5.QtGui import QPen

        dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
        ang = float(np.arctan2(dy, dx))
        size = 8.0
        a1 = ang + float(np.deg2rad(150.0))
        a2 = ang - float(np.deg2rad(150.0))
        q1 = QPointF(p2.x() + size * float(np.cos(a1)), p2.y() + size * float(np.sin(a1)))
        q2 = QPointF(p2.x() + size * float(np.cos(a2)), p2.y() + size * float(np.sin(a2)))
        painter.setPen(QPen(color, 1.8))
        painter.drawLine(p2, q1)
        painter.drawLine(p2, q2)

    def _cad_draw_pill(
        self,
        painter: QPainter,
        center: QPointF,
        text: str,
        color: QColor,
        occupied: List[QRectF],
    ) -> None:
        from PyQt5.QtGui import QPen

        painter.setFont(QFont("Consolas", 9, QFont.Bold))
        fm = painter.fontMetrics()
        tw = max(46.0, float(fm.horizontalAdvance(text)) + 10.0)
        th = max(16.0, float(fm.height()) + 4.0)
        rect = self._cad_place_free_rect(center, tw, th, occupied)
        painter.fillRect(rect, QColor(255, 255, 255, 228))
        painter.setPen(QPen(color, 0.95))
        painter.drawRect(rect)
        painter.setPen(color)
        painter.drawText(rect, Qt.AlignCenter, text)

    @staticmethod
    def _cad_line_intersect(
        seg1: Tuple[Tuple[float, float], Tuple[float, float]],
        seg2: Tuple[Tuple[float, float], Tuple[float, float]],
    ) -> Optional[Tuple[float, float]]:
        (x1, y1), (x2, y2) = seg1
        (x3, y3), (x4, y4) = seg2
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-6:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    @staticmethod
    def _cad_item_value(result: WorkpieceResult, names: Tuple[str, ...]) -> Optional[float]:
        for it in result.items:
            if it.actual_mm is not None and it.name in names:
                return float(it.actual_mm)
        return None

    def _cad_draw_linear(
        self,
        painter: QPainter,
        p1_img: Tuple[float, float],
        p2_img: Tuple[float, float],
        offset_dir: Tuple[float, float],
        label: str,
        color: QColor,
        occupied: List[QRectF],
        ext_px_scr: float = 28.0,
    ) -> None:
        from PyQt5.QtGui import QPen

        p1 = self._cad_img_to_screen(p1_img[0], p1_img[1])
        p2 = self._cad_img_to_screen(p2_img[0], p2_img[1])
        ux, uy = offset_dir
        d1 = QPointF(p1.x() + ux * ext_px_scr, p1.y() + uy * ext_px_scr)
        d2 = QPointF(p2.x() + ux * ext_px_scr, p2.y() + uy * ext_px_scr)
        painter.setPen(QPen(color, 1.1))
        painter.drawLine(p1, QPointF(d1.x() + ux * 5.0, d1.y() + uy * 5.0))
        painter.drawLine(p2, QPointF(d2.x() + ux * 5.0, d2.y() + uy * 5.0))
        painter.setPen(QPen(color, 1.35))
        painter.drawLine(d1, d2)
        self._cad_arrow_head(painter, d1, d2, color)
        self._cad_arrow_head(painter, d2, d1, color)
        mid = QPointF(0.5 * (d1.x() + d2.x()), 0.5 * (d1.y() + d2.y()))
        self._cad_draw_pill(painter, mid, label, color, occupied)

    def _cad_draw_diameter(
        self,
        painter: QPainter,
        cx_img: float,
        cy_img: float,
        r_img: float,
        dir_xy: Tuple[float, float],
        label: str,
        color: QColor,
        occupied: List[QRectF],
    ) -> None:
        from PyQt5.QtGui import QPen

        ctr = self._cad_img_to_screen(cx_img, cy_img)
        rim = self._cad_img_to_screen(cx_img + r_img, cy_img)
        r_scr = max(6.0, abs(rim.x() - ctr.x()))
        ux, uy = dir_xy
        un = max(1e-6, float(np.hypot(ux, uy)))
        ux, uy = ux / un, uy / un
        rim_out = QPointF(ctr.x() + ux * r_scr, ctr.y() + uy * r_scr)
        rim_opp = QPointF(ctr.x() - ux * r_scr, ctr.y() - uy * r_scr)
        ext_len = max(32.0, 52.0 - r_scr * 0.14)
        elbow = QPointF(rim_out.x() + ux * ext_len, rim_out.y() + uy * ext_len)
        h_sign = 1.0 if ux >= 0 else -1.0
        tail = QPointF(elbow.x() + h_sign * 46.0, elbow.y())
        painter.setPen(QPen(color, 1.35))
        painter.drawLine(rim_opp, elbow)
        painter.drawLine(elbow, tail)
        self._cad_arrow_head(painter, ctr, rim_out, color)
        self._cad_arrow_head(painter, ctr, rim_opp, color)
        txt_pt = QPointF(0.5 * (elbow.x() + tail.x()), elbow.y() - 10.0)
        self._cad_draw_pill(painter, txt_pt, label, color, occupied)

    def _cad_draw_arc_diameter(
        self,
        painter: QPainter,
        cx_img: float,
        cy_img: float,
        r_img: float,
        dir_xy: Tuple[float, float],
        label: str,
        color: QColor,
        occupied: List[QRectF],
    ) -> None:
        """单侧圆弧直径引线标注（箭头精准落在实有金属圆弧段上，绝不跨过缺口指向空气）。"""
        from PyQt5.QtGui import QPen

        ctr = self._cad_img_to_screen(cx_img, cy_img)
        rim = self._cad_img_to_screen(cx_img + r_img, cy_img)
        r_scr = max(6.0, abs(rim.x() - ctr.x()))
        ux, uy = dir_xy
        un = max(1e-6, float(np.hypot(ux, uy)))
        ux, uy = ux / un, uy / un
        rim_out = QPointF(ctr.x() + ux * r_scr, ctr.y() + uy * r_scr)
        ext_len = max(28.0, 48.0 - r_scr * 0.12)
        elbow = QPointF(rim_out.x() + ux * ext_len, rim_out.y() + uy * ext_len)
        h_sign = 1.0 if ux >= 0 else -1.0
        tail = QPointF(elbow.x() + h_sign * 50.0, elbow.y())
        painter.setPen(QPen(color, 1.35))
        painter.drawLine(ctr, elbow)
        painter.drawLine(elbow, tail)
        self._cad_arrow_head(painter, ctr, rim_out, color)
        txt_pt = QPointF(0.5 * (elbow.x() + tail.x()), elbow.y() - 10.0)
        self._cad_draw_pill(painter, txt_pt, label, color, occupied)

    def _cad_draw_angle(
        self,
        painter: QPainter,
        vertex_img: Tuple[float, float],
        vec1: np.ndarray,
        vec2: np.ndarray,
        color: QColor,
        occupied: List[QRectF],
    ) -> None:
        from PyQt5.QtGui import QPen

        n1 = float(np.hypot(vec1[0], vec1[1]))
        n2 = float(np.hypot(vec2[0], vec2[1]))
        if n1 < 5.0 or n2 < 5.0:
            return
        u1, u2 = vec1 / n1, vec2 / n2
        dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
        ang_deg = float(np.rad2deg(np.arccos(dot)))
        if ang_deg < 12.0 or ang_deg > 170.0:
            return
        a1 = float(np.rad2deg(np.arctan2(-u1[1], u1[0])) % 360.0)
        a2 = float(np.rad2deg(np.arctan2(-u2[1], u2[0])) % 360.0)
        diff = (a2 - a1) % 360.0
        if diff > 180.0:
            a1, diff = a2, 360.0 - diff
        v = self._cad_img_to_screen(vertex_img[0], vertex_img[1])
        r_arc = 34.0
        rect = QRectF(v.x() - r_arc, v.y() - r_arc, 2.0 * r_arc, 2.0 * r_arc)
        painter.setPen(QPen(color, 1.35))
        painter.drawArc(rect, int(round(a1 * 16.0)), int(round(diff * 16.0)))
        a_mid = float(np.deg2rad(a1 + diff * 0.5))
        lbl_pt = QPointF(v.x() + (r_arc + 18.0) * float(np.cos(a_mid)), v.y() - (r_arc + 18.0) * float(np.sin(a_mid)))
        self._cad_draw_pill(painter, lbl_pt, f"{ang_deg:.4f}°", color, occupied)

    def _draw_cad_overlays(self, painter: QPainter) -> None:
        from PyQt5.QtGui import QPen

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        occupied: List[QRectF] = []

        for r in self._cad_results:
            col = QColor("#EF4444") if r.status == "NG" else QColor("#2563EB")
            cx_r, cy_r = float(r.center_px[0]), float(r.center_px[1])
            is_uncal = (r.coord_source == "pixel_uncalibrated")
            eff_scale = 1.0 if is_uncal else self._cad_scale

            # 1. Outer circle diameter callout (Circle / Ring / Flange)
            if r.fitted_outer_circle is not None:
                ocx, ocy, orad = r.fitted_outer_circle
                d_out = self._cad_item_value(r, ("外圆直径",))
                if d_out is None and eff_scale > 0.0:
                    d_out = 2.0 * orad * eff_scale
                if d_out is not None:
                    self._cad_draw_diameter(painter, ocx, ocy, orad, (0.707, -0.707), f"D {d_out:.4f}", col, occupied)

            # 2. Inner holes diameter & center-to-center distance
            valid_holes = [h for h in r.hole_details if h.get("fit_ok") and h.get("r_px", 0.0) > 0.0]
            if not valid_holes and r.fitted_inner_circle is not None:
                icx, icy, irad = r.fitted_inner_circle
                valid_holes = [{"cx_px": icx, "cy_px": icy, "r_px": irad}]
            for h_idx, h in enumerate(valid_holes[:4]):
                hd_val = self._cad_item_value(r, ("内孔直径", "内圆直径")) if h_idx == 0 else None
                if hd_val is None and h.get("diameter") is not None:
                    hd_val = float(h["diameter"])
                if hd_val is None and eff_scale > 0.0:
                    hd_val = 2.0 * float(h["r_px"]) * eff_scale
                if hd_val is not None:
                    ang = float(np.deg2rad(-35.0 + h_idx * 75.0))
                    self._cad_draw_diameter(
                        painter,
                        float(h["cx_px"]),
                        float(h["cy_px"]),
                        float(h["r_px"]),
                        (float(np.cos(ang)), float(np.sin(ang))),
                        f"D {hd_val:.4f}",
                        col,
                        occupied,
                    )
            if len(valid_holes) >= 2:
                h0, h1 = valid_holes[0], valid_holes[1]
                p0 = (float(h0["cx_px"]), float(h0["cy_px"]))
                p1 = (float(h1["cx_px"]), float(h1["cy_px"]))
                dvx, dvy = p1[0] - p0[0], p1[1] - p0[1]
                dn = max(1e-6, float(np.hypot(dvx, dvy)))
                c_val = self._cad_item_value(r, ("两孔中心距",))
                if c_val is None and eff_scale > 0.0:
                    c_val = dn * eff_scale
                if c_val is not None:
                    self._cad_draw_linear(painter, p0, p1, (-dvy / dn, dvx / dn), f"C {c_val:.4f}", col, occupied, ext_px_scr=42.0)

            # 3. Hex nut / polygon fitted lines callouts (uses subpixel-fitted straight lines directly from FlashAnalyzer)
            segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = list(r.fitted_lines) if r.fitted_lines else []

            if len(segs) == 6:
                # Sort 6 sides CCW around center
                mids = [((s[0][0] + s[1][0]) * 0.5, (s[0][1] + s[1][1]) * 0.5) for s in segs]
                order = sorted(range(6), key=lambda k: float(np.arctan2(mids[k][1] - cy_r, mids[k][0] - cx_r)))
                segs = [segs[k] for k in order]
                # Compute exact adjacent-edge corner intersections
                corners: List[Optional[Tuple[float, float]]] = [
                    self._cad_line_intersect(segs[k], segs[(k + 1) % 6]) for k in range(6)
                ]
                edge_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
                edge_normals: List[Tuple[float, float]] = []
                for k in range(6):
                    c_prev = corners[(k - 1) % 6]
                    c_curr = corners[k]
                    ep = (c_prev, c_curr) if (c_prev is not None and c_curr is not None) else segs[k]
                    edge_segs.append(ep)
                    dvx, dvy = ep[1][0] - ep[0][0], ep[1][1] - ep[0][1]
                    dn = max(1e-6, float(np.hypot(dvx, dvy)))
                    nx, ny = -dvy / dn, dvx / dn
                    mx, my = 0.5 * (ep[0][0] + ep[1][0]), 0.5 * (ep[0][1] + ep[1][1])
                    if nx * (mx - cx_r) + ny * (my - cy_r) < 0:
                        nx, ny = -nx, -ny
                    edge_normals.append((nx, ny))

                # 3a. Parallel width S (placed cleanly at bottom/outside)
                s_mm = self._cad_item_value(r, ("对边宽 (S)",))
                s_cands = []
                for k in range(3):
                    e1, e2 = edge_segs[k], edge_segs[k + 3]
                    m1 = (0.5 * (e1[0][0] + e1[1][0]), 0.5 * (e1[0][1] + e1[1][1]))
                    m2 = (0.5 * (e2[0][0] + e2[1][0]), 0.5 * (e2[0][1] + e2[1][1]))
                    dvx, dvy = e1[1][0] - e1[0][0], e1[1][1] - e1[0][1]
                    dn = max(1e-6, float(np.hypot(dvx, dvy)))
                    dir_t = (dvx / dn, dvy / dn)
                    if dir_t[1] < 0 and abs(dir_t[0]) < 0.7:
                        dir_t = (-dir_t[0], -dir_t[1])
                    s_cands.append((dir_t[1], m1, m2, dir_t, dn))
                if s_cands:
                    s_cands.sort(key=lambda x: x[0], reverse=True)
                    _, m1, m2, dir_t, side_len_px = s_cands[0]
                    if s_mm is None and eff_scale > 0.0:
                        s_mm = float(np.hypot(m2[0] - m1[0], m2[1] - m1[1])) * eff_scale
                    if s_mm is not None:
                        p_s1 = self._cad_img_to_screen(m1[0], m1[1])
                        p_s2 = self._cad_img_to_screen(m1[0] + dir_t[0] * side_len_px * 1.18, m1[1] + dir_t[1] * side_len_px * 1.18)
                        ext_scr = max(36.0, float(np.hypot(p_s2.x() - p_s1.x(), p_s2.y() - p_s1.y())))
                        self._cad_draw_linear(painter, m1, m2, dir_t, f"S {s_mm:.4f}", col, occupied, ext_px_scr=ext_scr)

                # 3b. Single-edge length on LEFT-most edge anchored at exact corner intersections
                left_k = min(range(6), key=lambda k: edge_normals[k][0])
                c1, c2 = edge_segs[left_k]
                if eff_scale > 0.0:
                    side_val = float(np.hypot(c2[0] - c1[0], c2[1] - c1[1])) * eff_scale
                    self._cad_draw_linear(painter, c1, c2, edge_normals[left_k], f"{side_val:.4f}", col, occupied, ext_px_scr=28.0)

                # 3c. Diagonal distance e (across corners) with leader outside opposite vertex
                e_mm = self._cad_item_value(r, ("对角长 (e)",))
                e_cands = []
                for k in range(3):
                    va, vb = corners[k], corners[k + 3]
                    if va is None or vb is None:
                        continue
                    dvx, dvy = vb[0] - va[0], vb[1] - va[1]
                    d_px = float(np.hypot(dvx, dvy))
                    if d_px < 10.0:
                        continue
                    # Pick pair whose upper-right endpoint spreads cleanly away from left edge
                    ux, uy = dvx / d_px, dvy / d_px
                    if uy > 0:
                        va, vb = vb, va
                        ux, uy = -ux, -uy
                    e_cands.append((vb[0] - va[0], va, vb, ux, uy, d_px))
                if e_cands:
                    e_cands.sort(key=lambda x: x[0], reverse=True)
                    _, va, vb, ux, uy, d_px = e_cands[0]
                    if e_mm is None and eff_scale > 0.0:
                        e_mm = d_px * eff_scale
                    if e_mm is not None:
                        pa_s = self._cad_img_to_screen(va[0], va[1])
                        pb_s = self._cad_img_to_screen(vb[0], vb[1])
                        # Dashed line across corners + double arrowheads at vertices + outward leader pill
                        pen_dash = QPen(col, 1.25, Qt.DashLine)
                        painter.setPen(pen_dash)
                        painter.drawLine(pa_s, pb_s)
                        self._cad_arrow_head(painter, pa_s, pb_s, col)
                        self._cad_arrow_head(painter, pb_s, pa_s, col)
                        elbow = QPointF(pb_s.x() + ux * 28.0, pb_s.y() + uy * 28.0)
                        h_sign = 1.0 if ux >= 0 else -1.0
                        tail = QPointF(elbow.x() + h_sign * 48.0, elbow.y())
                        painter.setPen(QPen(col, 1.2))
                        painter.drawLine(pb_s, elbow)
                        painter.drawLine(elbow, tail)
                        self._cad_draw_pill(painter, QPointF(0.5 * (elbow.x() + tail.x()), elbow.y() - 10.0), f"e {e_mm:.4f}", col, occupied)

                # 3d. Corner angle arc on TOP-most vertex (prefer away from the left-most edge)
                left_mid = (0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1]))
                angle_cands = []
                for k in range(6):
                    cv = corners[k]
                    if cv is not None:
                        dist_left = float(np.hypot(cv[0] - left_mid[0], cv[1] - left_mid[1]))
                        angle_cands.append((cv[1], -dist_left, k))
                if angle_cands:
                    min_y = min(c[0] for c in angle_cands)
                    top_cands = [c for c in angle_cands if c[0] <= min_y + 18.0]
                    top_cands.sort(key=lambda c: c[1])
                    best_k = top_cands[0][2]
                    cv = corners[best_k]
                    p1_far = edge_segs[best_k][0]
                    p2_far = edge_segs[(best_k + 1) % 6][1]
                    v1 = np.array([p1_far[0] - cv[0], p1_far[1] - cv[1]], dtype=np.float64)
                    v2 = np.array([p2_far[0] - cv[0], p2_far[1] - cv[1]], dtype=np.float64)
                    self._cad_draw_angle(painter, cv, v1, v2, col, occupied)
            elif r.fitted_outer_circle is None and r.outer_contour is not None and len(r.outer_contour) >= 5:
                # 3e. Decomposed circular arcs (e.g. C-clip retaining ring / notched disc) + overall envelope
                arcs_list = getattr(r, "fitted_arcs", None) or []
                for a_idx, arc in enumerate(arcs_list):
                    d_arc = arc.get("diameter")
                    if d_arc is None:
                        continue
                    mid_r = float(arc.get("mid_rad", -0.785))
                    span_r = float(arc.get("seg_span_rad", 1.5))
                    fan_off = (-1.0 if a_idx == 0 else 1.0) * min(0.42, 0.20 * span_r) if len(arcs_list) >= 2 else 0.0
                    ang_c = mid_r + fan_off
                    lbl_prefix = "外弧D" if arc.get("kind") == "outer_arc" and len(arcs_list) >= 2 else (
                        "内弧D" if arc.get("kind") == "inner_arc" else "D"
                    )
                    self._cad_draw_arc_diameter(
                        painter,
                        float(arc["cx_px"]),
                        float(arc["cy_px"]),
                        float(arc["r_px"]),
                        (float(np.cos(ang_c)), float(np.sin(ang_c))),
                        f"{lbl_prefix} {float(d_arc):.4f}",
                        col,
                        occupied,
                    )
                    gap_pair = arc.get("gap_pair_px") if a_idx == 0 else None
                    g_val = self._cad_item_value(r, ("开口间隙",)) if gap_pair is not None else None
                    if gap_pair is not None and g_val is not None:
                        gp1, gp2 = gap_pair
                        gdx, gdy = gp2[0] - gp1[0], gp2[1] - gp1[1]
                        gdn = max(1e-6, float(np.hypot(gdx, gdy)))
                        gnx, gny = -gdy / gdn, gdx / gdn
                        gmx, gmy = 0.5 * (gp1[0] + gp2[0]), 0.5 * (gp1[1] + gp2[1])
                        if gnx * (gmx - cx_r) + gny * (gmy - cy_r) < 0:
                            gnx, gny = -gnx, -gny
                        self._cad_draw_linear(
                            painter, gp1, gp2, (gnx, gny), f"G {g_val:.4f}", col, occupied, ext_px_scr=32.0
                        )

                if len(arcs_list) < 2:
                    # Subtle dashed minAreaRect + W / H overall dimension callouts for non-C-ring irregular parts
                    rect = cv2.minAreaRect(r.outer_contour)
                    box = cv2.boxPoints(rect)
                    box_scr = [self._cad_img_to_screen(float(p[0]), float(p[1])) for p in box]
                    painter.setPen(QPen(QColor(56, 189, 248, 175), 1.0, Qt.DashLine))
                    for k in range(4):
                        painter.drawLine(box_scr[k], box_scr[(k + 1) % 4])

                    e0_len = float(np.hypot(box[1][0] - box[0][0], box[1][1] - box[0][1]))
                    e1_len = float(np.hypot(box[2][0] - box[1][0], box[2][1] - box[1][1]))
                    w_mm = self._cad_item_value(r, ("外廓短边", "外廓宽"))
                    h_mm = self._cad_item_value(r, ("外廓长边", "外廓长"))
                    if e0_len <= e1_len:
                        short_pair, long_pair = (0, 1), (1, 2)
                        short_px, long_px = e0_len, e1_len
                    else:
                        short_pair, long_pair = (1, 2), (0, 1)
                        short_px, long_px = e1_len, e0_len
                    if w_mm is None and eff_scale > 0.0:
                        w_mm = short_px * eff_scale
                    if h_mm is None and eff_scale > 0.0:
                        h_mm = long_px * eff_scale

                    for (i0, i1), val_mm, prefix in ((short_pair, w_mm, "W"), (long_pair, h_mm, "H")):
                        if val_mm is None:
                            continue
                        pa = (float(box[i0][0]), float(box[i0][1]))
                        pb = (float(box[i1][0]), float(box[i1][1]))
                        dvx, dvy = pb[0] - pa[0], pb[1] - pa[1]
                        dn = max(1e-6, float(np.hypot(dvx, dvy)))
                        nx, ny = -dvy / dn, dvx / dn
                        mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
                        if nx * (mx - cx_r) + ny * (my - cy_r) < 0:
                            nx, ny = -nx, -ny
                        self._cad_draw_linear(painter, pa, pb, (nx, ny), f"{prefix} {val_mm:.4f}", col, occupied, ext_px_scr=26.0)

            # 4. Workpiece center cross (label removed to keep inner hole clean)
            cp = self._cad_img_to_screen(cx_r, cy_r)
            painter.setPen(QPen(QColor("#F97316"), 1.5))
            painter.drawLine(QPointF(cp.x() - 6.0, cp.y()), QPointF(cp.x() + 6.0, cp.y()))
            painter.drawLine(QPointF(cp.x(), cp.y() - 6.0), QPointF(cp.x(), cp.y() + 6.0))

        painter.restore()


