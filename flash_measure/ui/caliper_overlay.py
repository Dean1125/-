"""V3.0 阶段一：主画布交互式测量卡尺（Line / Arc / Circle）绘制叠加层、手柄缩放/旋转与拖拽控制器。"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF

from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.engine.caliper import (
    CaliperMeasurementResult,
    CaliperROI,
    CaliperType,
    FixturePose,
    pixels_to_world_mm,
    world_mm_to_pixels,
)


def _draw_arrow(painter: QPainter, p0: QPointF, p1: QPointF, color: QColor) -> None:
    dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
    dist = float(np.hypot(dx, dy))
    if dist < 4.0:
        return
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    head_len = min(10.0, dist * 0.35)
    head_w = head_len * 0.45
    tip = p1
    left = QPointF(tip.x() - ux * head_len + px * head_w, tip.y() - uy * head_len + py * head_w)
    right = QPointF(tip.x() - ux * head_len - px * head_w, tip.y() - uy * head_len - py * head_w)
    painter.setPen(QPen(color, 1.8))
    painter.drawLine(p0, tip)
    painter.drawLine(tip, left)
    painter.drawLine(tip, right)


def _sample_arc_points_local(cx: float, cy: float, radius: float, a0_deg: float, a1_deg: float, steps: int = 48) -> np.ndarray:
    a0, a1 = float(a0_deg), float(a1_deg)
    if a1 <= a0:
        a1 += 360.0
    angs = np.deg2rad(np.linspace(a0, a1, steps))
    return np.column_stack([cx + radius * np.cos(angs), cy + radius * np.sin(angs)])


def get_caliper_handles_local_mm(roi: CaliperROI) -> Dict[str, Tuple[float, float]]:
    """计算卡尺各交互手柄在工件局部坐标系（mm）中的位置。"""
    cx, cy = float(roi.center_local_mm[0]), float(roi.center_local_mm[1])
    ctype = str(roi.caliper_type).lower()
    handles: Dict[str, Tuple[float, float]] = {"move": (cx, cy)}
    if ctype == CaliperType.LINE.value:
        rad = np.deg2rad(roi.angle_local_deg)
        sx, sy = float(np.cos(rad)), float(np.sin(rad))
        tx, ty = -sy, sx
        hl, hw = max(0.2, roi.length_mm * 0.5), max(0.2, roi.search_width_mm * 0.5)
        rot_ext = hw + max(0.8, hw * 0.45)
        handles["resize_len"] = (cx + hl * tx, cy + hl * ty)
        handles["resize_width"] = (cx + hw * sx, cy + hw * sy)
        handles["rotate"] = (cx + rot_ext * sx, cy + rot_ext * sy)
    else:
        r_in = max(0.05, min(roi.inner_radius_mm, roi.outer_radius_mm))
        r_out = max(r_in + 0.1, max(roi.inner_radius_mm, roi.outer_radius_mm))
        if ctype == CaliperType.CIRCLE.value:
            handles["resize_r_in"] = (cx + r_in, cy)
            handles["resize_r_out"] = (cx + r_out, cy)
        else:
            a0 = float(roi.start_angle_local_deg)
            a1 = float(roi.end_angle_local_deg)
            if a1 <= a0:
                a1 += 360.0
            mid_rad = np.deg2rad(0.5 * (a0 + a1))
            r_mid = 0.5 * (r_in + r_out)
            a0_rad, a1_rad = np.deg2rad(a0), np.deg2rad(a1)
            handles["resize_r_in"] = (cx + r_in * float(np.cos(mid_rad)), cy + r_in * float(np.sin(mid_rad)))
            handles["resize_r_out"] = (cx + r_out * float(np.cos(mid_rad)), cy + r_out * float(np.sin(mid_rad)))
            handles["angle_start"] = (cx + r_mid * float(np.cos(a0_rad)), cy + r_mid * float(np.sin(a0_rad)))
            handles["angle_end"] = (cx + r_mid * float(np.cos(a1_rad)), cy + r_mid * float(np.sin(a1_rad)))
    return handles


def draw_calipers_overlay(
    painter: QPainter,
    calipers: List[CaliperROI],
    results: Dict[str, CaliperMeasurementResult],
    fixture: FixturePose,
    calib_data: Optional[CalibrationData],
    mm_per_pixel: float,
    img_to_screen: Callable[[float, float], QPointF],
    selected_caliper_id: Optional[str] = None,
    already_undistorted: bool = False,
) -> None:
    """在主画布 QPainter 上绘制所有交互式卡尺搜索框、扫描方向箭头、缩放/旋转手柄、亚像素边缘点与拟合结果。"""
    if not calipers:
        return

    distort_proj = bool(calib_data is not None and calib_data.is_valid and not already_undistorted)

    def to_scr_pts(pts_local_mm: np.ndarray) -> List[QPointF]:
        w_mm = fixture.local_to_world(pts_local_mm)
        px = world_mm_to_pixels(w_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)
        return [img_to_screen(float(u), float(v)) for u, v in px]

    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, True)

    for roi in calipers:
        is_sel = roi.caliper_id == selected_caliper_id
        roi_col = QColor("#f59e0b" if is_sel else "#38bdf8")
        ray_col = QColor(56, 189, 248, 90) if not is_sel else QColor(245, 158, 11, 130)
        res = results.get(roi.caliper_id)

        cx_l, cy_l = roi.center_local_mm
        ctype = str(roi.caliper_type).lower()

        # 1. Draw sampling rays (subset if very dense)
        if res is not None and res.ray_segments_px:
            painter.setPen(QPen(ray_col, 1.0, Qt.DotLine))
            step = max(1, len(res.ray_segments_px) // 24)
            for p0_px, p1_px in res.ray_segments_px[::step]:
                painter.drawLine(img_to_screen(p0_px[0], p0_px[1]), img_to_screen(p1_px[0], p1_px[1]))

        # 2. Draw search ROI boundary & scan direction arrow
        painter.setPen(QPen(roi_col, 2.0 if is_sel else 1.5))
        painter.setBrush(Qt.NoBrush)
        if ctype == CaliperType.LINE.value:
            rad = np.deg2rad(roi.angle_local_deg)
            sx, sy = float(np.cos(rad)), float(np.sin(rad))
            tx, ty = -sy, sx
            hl, hw = roi.length_mm * 0.5, roi.search_width_mm * 0.5
            corners_local = np.array(
                [
                    [cx_l - hl * tx - hw * sx, cy_l - hl * ty - hw * sy],
                    [cx_l + hl * tx - hw * sx, cy_l + hl * ty - hw * sy],
                    [cx_l + hl * tx + hw * sx, cy_l + hl * ty + hw * sy],
                    [cx_l - hl * tx + hw * sx, cy_l - hl * ty + hw * sy],
                ],
                dtype=np.float64,
            )
            painter.drawPolygon(QPolygonF(to_scr_pts(corners_local)))
            arr_pts = to_scr_pts(
                np.array([[cx_l - hw * sx, cy_l - hw * sy], [cx_l + hw * sx, cy_l + hw * sy]], dtype=np.float64)
            )
            _draw_arrow(painter, arr_pts[0], arr_pts[1], roi_col)
        else:
            r_in = max(0.05, min(roi.inner_radius_mm, roi.outer_radius_mm))
            r_out = max(r_in + 0.1, max(roi.inner_radius_mm, roi.outer_radius_mm))
            a0 = 0.0 if ctype == CaliperType.CIRCLE.value else roi.start_angle_local_deg
            a1 = 360.0 if ctype == CaliperType.CIRCLE.value else roi.end_angle_local_deg
            in_pts = to_scr_pts(_sample_arc_points_local(cx_l, cy_l, r_in, a0, a1, steps=48))
            out_pts = to_scr_pts(_sample_arc_points_local(cx_l, cy_l, r_out, a0, a1, steps=48))
            for i in range(1, len(in_pts)):
                painter.drawLine(in_pts[i - 1], in_pts[i])
                painter.drawLine(out_pts[i - 1], out_pts[i])
            if ctype == CaliperType.ARC.value:
                painter.drawLine(in_pts[0], out_pts[0])
                painter.drawLine(in_pts[-1], out_pts[-1])
            mid_ang = np.deg2rad(0.5 * (a0 + (a1 if a1 > a0 else a1 + 360.0)))
            r_s, r_e = (r_out, r_in) if roi.scan_inward else (r_in, r_out)
            arr_pts = to_scr_pts(
                np.array(
                    [
                        [cx_l + r_s * np.cos(mid_ang), cy_l + r_s * np.sin(mid_ang)],
                        [cx_l + r_e * np.cos(mid_ang), cy_l + r_e * np.sin(mid_ang)],
                    ],
                    dtype=np.float64,
                )
            )
            _draw_arrow(painter, arr_pts[0], arr_pts[1], roi_col)

        # Center handle & interactive resize/rotate handles for selected caliper
        handles_local = get_caliper_handles_local_mm(roi)
        h_keys = list(handles_local.keys())
        h_scr_list = to_scr_pts(np.array([handles_local[k] for k in h_keys], dtype=np.float64))
        h_scr = dict(zip(h_keys, h_scr_list))
        ctr_scr = h_scr["move"]
        painter.setBrush(roi_col)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(ctr_scr, 4.5 if is_sel else 3.0, 4.5 if is_sel else 3.0)

        if is_sel:
            # Draw line connecting width edge to rotate handle for line caliper
            if "rotate" in h_scr and "resize_width" in h_scr:
                painter.setPen(QPen(QColor("#38bdf8"), 1.2, Qt.DashLine))
                painter.drawLine(h_scr["resize_width"], h_scr["rotate"])
            for hname, pt in h_scr.items():
                if hname == "move":
                    continue
                if hname in ("rotate", "angle_start", "angle_end"):
                    painter.setBrush(QColor("#38bdf8"))
                    painter.setPen(QPen(QColor("#0f172a"), 1.2))
                    painter.drawEllipse(pt, 5.0, 5.0)
                else:
                    painter.setBrush(QColor("#facc15"))
                    painter.setPen(QPen(QColor("#0f172a"), 1.2))
                    painter.drawRect(QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))

        # 3. Draw subpixel edge points & fitted geometry
        if res is not None and res.edge_points_px.shape[0] > 0:
            for idx, (ex, ey) in enumerate(res.edge_points_px):
                is_inlier = bool(res.inlier_mask[idx]) if idx < len(res.inlier_mask) else True
                painter.setBrush(QColor("#22c55e" if is_inlier else "#ef4444"))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(img_to_screen(float(ex), float(ey)), 2.5, 2.5)

            if res.success and res.line is not None:
                p_mm = res.line.point
                d_mm = res.line.direction
                proj = (res.edge_points_mm - p_mm[None, :]) @ d_mm
                p_start = p_mm + float(np.min(proj)) * d_mm
                p_end = p_mm + float(np.max(proj)) * d_mm
                end_px = world_mm_to_pixels(
                    np.vstack([p_start, p_end]), calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj
                )
                painter.setPen(QPen(QColor("#22c55e"), 2.0))
                painter.drawLine(
                    img_to_screen(float(end_px[0, 0]), float(end_px[0, 1])),
                    img_to_screen(float(end_px[1, 0]), float(end_px[1, 1])),
                )
            elif res.success and res.circle is not None:
                c_a0 = 0.0 if ctype == CaliperType.CIRCLE.value else fixture.local_angle_to_world(roi.start_angle_local_deg)
                c_a1 = 360.0 if ctype == CaliperType.CIRCLE.value else fixture.local_angle_to_world(roi.end_angle_local_deg)
                fit_mm = _sample_arc_points_local(res.circle.cx, res.circle.cy, res.circle.radius, c_a0, c_a1, steps=64)
                fit_px = world_mm_to_pixels(fit_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)
                fit_scr = [img_to_screen(float(u), float(v)) for u, v in fit_px]
                painter.setPen(QPen(QColor("#22c55e"), 2.0))
                for i in range(1, len(fit_scr)):
                    painter.drawLine(fit_scr[i - 1], fit_scr[i])

        # 4. Label
        painter.setFont(QFont("Microsoft YaHei UI", 8, QFont.Bold))
        painter.setPen(roi_col)
        val_txt = ""
        if res is not None and res.success and res.measured_value_mm is not None:
            tag = "Ø" if ctype in (CaliperType.ARC.value, CaliperType.CIRCLE.value) else "L"
            val_txt = f" {tag}={res.measured_value_mm:.3f}mm"
        painter.drawText(QPointF(ctr_scr.x() + 7, ctr_scr.y() - 6), f"{roi.name}{val_txt}")

    painter.restore()


def hit_test_caliper_handle(
    screen_pt: QPointF,
    calipers: List[CaliperROI],
    fixture: FixturePose,
    calib_data: Optional[CalibrationData],
    mm_per_pixel: float,
    img_to_screen: Callable[[float, float], QPointF],
    selected_caliper_id: Optional[str] = None,
    threshold_px: float = 16.0,
    already_undistorted: bool = False,
    screen_to_img: Optional[Callable[[QPointF], Optional[Tuple[float, float]]]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    命中测试：返回 (caliper_id, handle_name)。
    handle_name 可为: 'rotate', 'resize_len', 'resize_width', 'resize_r_in', 'resize_r_out',
                     'angle_start', 'angle_end', 'move'。
    """
    if not calipers:
        return None, None
    distort_proj = bool(calib_data is not None and calib_data.is_valid and not already_undistorted)

    # 1) 优先检测当前选中卡尺的缩放/旋转手柄
    if selected_caliper_id is not None:
        sel_roi = next((c for c in calipers if c.caliper_id == selected_caliper_id), None)
        if sel_roi is not None:
            handles = get_caliper_handles_local_mm(sel_roi)
            best_h, best_d = None, float(threshold_px)
            for hname, h_local in handles.items():
                if hname == "move":
                    continue
                w_mm = fixture.local_to_world(np.array([h_local], dtype=np.float64))
                px = world_mm_to_pixels(w_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)[0]
                scr = img_to_screen(float(px[0]), float(px[1]))
                d = float(np.hypot(screen_pt.x() - scr.x(), screen_pt.y() - scr.y()))
                if d < best_d:
                    best_d = d
                    best_h = hname
            if best_h is not None:
                return sel_roi.caliper_id, best_h

    # 2) 其次命中中心手柄
    best_id: Optional[str] = None
    best_d = max(20.0, float(threshold_px))
    for roi in reversed(calipers):
        w_mm = fixture.local_to_world(np.array([roi.center_local_mm], dtype=np.float64))
        px = world_mm_to_pixels(w_mm, calib_data=calib_data, mm_per_pixel=mm_per_pixel, distort=distort_proj)[0]
        scr = img_to_screen(float(px[0]), float(px[1]))
        d = float(np.hypot(screen_pt.x() - scr.x(), screen_pt.y() - scr.y()))
        if d < best_d:
            best_d = d
            best_id = roi.caliper_id
    if best_id is not None:
        return best_id, "move"

    # 3) 命中卡尺搜索框本体区域 -> 平移
    if screen_to_img is None:
        return None, None
    uv = screen_to_img(screen_pt)
    if uv is None:
        return None, None
    w_pt = pixels_to_world_mm(
        np.array([[uv[0], uv[1]]], dtype=np.float64),
        calib_data=calib_data,
        mm_per_pixel=mm_per_pixel,
        already_undistorted=already_undistorted,
    )
    l_pt = fixture.world_to_local(w_pt)[0]
    lx, ly = float(l_pt[0]), float(l_pt[1])

    for roi in reversed(calipers):
        cx, cy = float(roi.center_local_mm[0]), float(roi.center_local_mm[1])
        dx, dy = lx - cx, ly - cy
        ctype = str(roi.caliper_type).lower()
        if ctype == CaliperType.LINE.value:
            rad = np.deg2rad(roi.angle_local_deg)
            sx, sy = float(np.cos(rad)), float(np.sin(rad))
            tx, ty = -sy, sx
            proj_s = abs(dx * sx + dy * sy)
            proj_t = abs(dx * tx + dy * ty)
            pad = max(0.35, min(roi.search_width_mm, roi.length_mm) * 0.15)
            if proj_s <= roi.search_width_mm * 0.5 + pad and proj_t <= roi.length_mm * 0.5 + pad:
                return roi.caliper_id, "move"
        else:
            r = float(np.hypot(dx, dy))
            r_in = max(0.0, min(roi.inner_radius_mm, roi.outer_radius_mm))
            r_out = max(roi.inner_radius_mm, roi.outer_radius_mm)
            pad_r = max(0.35, (r_out - r_in) * 0.15)
            if (r_in - pad_r) <= r <= (r_out + pad_r):
                if ctype == CaliperType.CIRCLE.value:
                    return roi.caliper_id, "move"
                ang = float(np.rad2deg(np.arctan2(dy, dx))) % 360.0
                a0 = float(roi.start_angle_local_deg) % 360.0
                a1 = float(roi.end_angle_local_deg) % 360.0
                span = (a1 - a0) % 360.0
                if span <= 1e-6:
                    span = 360.0
                rel = (ang - a0) % 360.0
                if rel <= span + 8.0 or rel >= 352.0:
                    return roi.caliper_id, "move"
    return None, None


def hit_test_caliper(
    screen_pt: QPointF,
    calipers: List[CaliperROI],
    fixture: FixturePose,
    calib_data: Optional[CalibrationData],
    mm_per_pixel: float,
    img_to_screen: Callable[[float, float], QPointF],
    threshold_px: float = 22.0,
    already_undistorted: bool = False,
    screen_to_img: Optional[Callable[[QPointF], Optional[Tuple[float, float]]]] = None,
) -> Optional[str]:
    """兼容旧接口：返回命中的 caliper_id。"""
    cid, _h = hit_test_caliper_handle(
        screen_pt,
        calipers,
        fixture,
        calib_data,
        mm_per_pixel,
        img_to_screen,
        threshold_px=threshold_px,
        already_undistorted=already_undistorted,
        screen_to_img=screen_to_img,
    )
    return cid


def apply_caliper_handle_drag(
    roi: CaliperROI,
    handle_name: str,
    img_u: float,
    img_v: float,
    fixture: FixturePose,
    calib_data: Optional[CalibrationData],
    mm_per_pixel: float,
    already_undistorted: bool = False,
) -> None:
    """根据拖拽手柄类型更新卡尺在局部坐标系（mm）下的平移、缩放尺寸或旋转角度。"""
    w_mm = pixels_to_world_mm(
        np.array([[float(img_u), float(img_v)]], dtype=np.float64),
        calib_data=calib_data,
        mm_per_pixel=mm_per_pixel,
        already_undistorted=already_undistorted,
    )
    lx, ly = float(fixture.world_to_local(w_mm)[0, 0]), float(fixture.world_to_local(w_mm)[0, 1])

    if handle_name == "move":
        roi.center_local_mm = (lx, ly)
        return

    cx, cy = float(roi.center_local_mm[0]), float(roi.center_local_mm[1])
    dx, dy = lx - cx, ly - cy
    ctype = str(roi.caliper_type).lower()

    if ctype == CaliperType.LINE.value:
        rad = np.deg2rad(roi.angle_local_deg)
        sx, sy = float(np.cos(rad)), float(np.sin(rad))
        tx, ty = -sy, sx
        if handle_name == "resize_len":
            roi.length_mm = max(0.5, min(200.0, abs(dx * tx + dy * ty) * 2.0))
        elif handle_name == "resize_width":
            roi.search_width_mm = max(0.3, min(100.0, abs(dx * sx + dy * sy) * 2.0))
        elif handle_name == "rotate":
            roi.angle_local_deg = float(np.rad2deg(np.arctan2(dy, dx)) % 360.0)
    else:
        r = float(np.hypot(dx, dy))
        if handle_name == "resize_r_in":
            roi.inner_radius_mm = max(0.1, min(roi.outer_radius_mm - 0.2, r))
        elif handle_name == "resize_r_out":
            roi.outer_radius_mm = max(roi.inner_radius_mm + 0.2, min(200.0, r))
        elif handle_name == "angle_start":
            roi.start_angle_local_deg = float(np.rad2deg(np.arctan2(dy, dx)) % 360.0)
        elif handle_name == "angle_end":
            roi.end_angle_local_deg = float(np.rad2deg(np.arctan2(dy, dx)) % 360.0)


def move_caliper_to_image_px(
    roi: CaliperROI,
    img_u: float,
    img_v: float,
    fixture: FixturePose,
    calib_data: Optional[CalibrationData],
    mm_per_pixel: float,
    already_undistorted: bool = False,
) -> None:
    """将拖拽后的图像像素坐标转换为工件局部基准坐标 (mm) 并更新 roi.center_local_mm。"""
    apply_caliper_handle_drag(
        roi, "move", img_u, img_v, fixture, calib_data, mm_per_pixel, already_undistorted=already_undistorted
    )
