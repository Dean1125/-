"""V3.0 专项自动化测试（阶段一：交互式测量卡尺、极性筛选、37°旋转跟随、配方序列化与权限锁）。"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # configures Qt plugin path
from flash_measure.engine.caliper import (
    CaliperROI,
    CaliperType,
    EdgePolarity,
    EdgeSelection,
    FixturePose,
    measure_caliper,
)
from flash_measure.engine.task_manager import load_task_recipe, save_task_recipe
from flash_measure.ui.main_window import FlashMeasureWindow

_QAPP = None


def _ensure_app() -> QApplication:
    global _QAPP
    qa = QApplication.instance()
    if qa is None:
        qa = QApplication(sys.argv)
    _QAPP = qa
    return qa


def _render_stepped_glare_scene(
    width: int = 1200,
    height: int = 900,
    mm_per_px: float = 0.02,
    center_mm: tuple = (12.0, 9.0),
    angle_deg: float = 0.0,
) -> np.ndarray:
    """
    渲染含局部反光带与阶梯灰度的精密合成工件图像（使用解析抗锯齿保证亚像素真实几何位置）：
      - 亮背景 (230)
      - 矩形暗体 (40)，局部坐标 x in [-5.0, +5.0] mm, y in [-3.5, +3.5] mm
      - 右侧内部有一条反光亮带 (195)，x in [+2.0, +3.0] mm（测试极性与 FIRST/LAST/STRONGEST）
      - 中心圆孔 (235)，圆心 local=(-1.5, 0.0) mm，真实直径 D = 4.000 mm (R = 2.000 mm)
    """
    # Compute pixel grid in world mm -> local mm
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    wx = xx * mm_per_px
    wy = yy * mm_per_px
    pose = FixturePose(origin_mm=center_mm, angle_deg=angle_deg)
    rad = np.deg2rad(-angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    dx = wx - center_mm[0]
    dy = wy - center_mm[1]
    lx = dx * c - dy * s
    ly = dx * s + dy * c

    # Smooth analytic step transition (width ~ 1 px = mm_per_px)
    eps = mm_per_px * 0.75

    def smooth_step(dist: np.ndarray) -> np.ndarray:
        return np.clip(0.5 + 0.5 * dist / eps, 0.0, 1.0)

    # Outer rectangle signed distance (negative inside)
    sd_rect = np.maximum(np.abs(lx) - 5.0, np.abs(ly) - 3.5)
    bg_alpha = smooth_step(sd_rect)  # 0 inside rect, 1 outside
    img = 40.0 * (1.0 - bg_alpha) + 230.0 * bg_alpha

    # Glare band inside rect: x in [2.0, 3.0], y in [-3.0, 3.0]
    sd_glare = np.maximum(np.abs(lx - 2.5) - 0.5, np.abs(ly) - 3.0)
    glare_alpha = 1.0 - smooth_step(sd_glare)  # 1 inside glare band
    img = img * (1.0 - glare_alpha) + 195.0 * glare_alpha

    # Inner bright hole at local (-1.5, 0.0), radius = 2.000 mm (diameter = 4.000 mm)
    r_hole = np.hypot(lx - (-1.5), ly - 0.0)
    hole_alpha = 1.0 - smooth_step(r_hole - 2.0)  # 1 inside hole
    img = img * (1.0 - hole_alpha) + 235.0 * hole_alpha

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def test_v3_stage1_caliper_polarity_selection_and_glare_immunity():
    """在含局部反光带与阶梯灰度的图像上验证 DARK_TO_LIGHT / LIGHT_TO_DARK 及 FIRST / LAST 筛选精度 (<= 0.005 mm)。"""
    mm_per_px = 0.02
    pose = FixturePose(origin_mm=(12.0, 9.0), angle_deg=0.0)
    img = _render_stepped_glare_scene(mm_per_px=mm_per_px, center_mm=pose.origin_mm, angle_deg=0.0)

    # Scan along +X across the glare band [2.0, 3.0] and outer right edge [5.0]:
    # From x=1.2 to x=5.8:
    #   x=2.0: DARK(40) -> LIGHT(195)   [DARK_TO_LIGHT, FIRST]
    #   x=3.0: LIGHT(195) -> DARK(40)   [LIGHT_TO_DARK]
    #   x=5.0: DARK(40) -> LIGHT(230)   [DARK_TO_LIGHT, LAST]
    base_kwargs = dict(
        caliper_type=CaliperType.LINE.value,
        center_local_mm=(3.5, 0.0),
        length_mm=4.0,
        search_width_mm=4.6,
        angle_local_deg=0.0,
        num_rays=35,
        filter_type="gaussian",
        filter_width=3,
        grad_threshold=15.0,
        ransac_threshold_mm=0.03,
    )

    # 1. DARK_TO_LIGHT + FIRST -> locks onto glare entry at x = 12.0 + 2.0 = 14.000 mm
    roi_d2l_first = CaliperROI(
        caliper_id="L_D2L_First",
        name="L_D2L_First",
        polarity=EdgePolarity.DARK_TO_LIGHT.value,
        selection=EdgeSelection.FIRST.value,
        **base_kwargs,
    )
    res1 = measure_caliper(img, roi_d2l_first, fixture=pose, mm_per_pixel=mm_per_px)
    assert res1.success and res1.line is not None
    assert abs(float(res1.line.point[0]) - 14.000) <= 0.005

    # 2. LIGHT_TO_DARK + STRONGEST -> locks onto glare exit at x = 12.0 + 3.0 = 15.000 mm
    roi_l2d = CaliperROI(
        caliper_id="L_L2D",
        name="L_L2D",
        polarity=EdgePolarity.LIGHT_TO_DARK.value,
        selection=EdgeSelection.STRONGEST.value,
        **base_kwargs,
    )
    res2 = measure_caliper(img, roi_l2d, fixture=pose, mm_per_pixel=mm_per_px)
    assert res2.success and res2.line is not None
    assert abs(float(res2.line.point[0]) - 15.000) <= 0.005

    # 3. DARK_TO_LIGHT + LAST -> skips glare band and locks onto true outer edge at x = 12.0 + 5.0 = 17.000 mm
    roi_d2l_last = CaliperROI(
        caliper_id="L_D2L_Last",
        name="L_D2L_Last",
        polarity=EdgePolarity.DARK_TO_LIGHT.value,
        selection=EdgeSelection.LAST.value,
        **base_kwargs,
    )
    res3 = measure_caliper(img, roi_d2l_last, fixture=pose, mm_per_pixel=mm_per_px)
    assert res3.success and res3.line is not None
    assert abs(float(res3.line.point[0]) - 17.000) <= 0.005


def test_v3_stage1_caliper_37deg_rotation_and_translation_fixture_tracking():
    """验证工件平移并旋转 37° 后，直线/圆弧/整圆卡尺随局部基准系同步跟随且误差 <= 0.005 mm。"""
    mm_per_px = 0.02
    pose_rot = FixturePose(origin_mm=(13.7, 9.4), angle_deg=37.0)
    img_rot = _render_stepped_glare_scene(
        mm_per_px=mm_per_px, center_mm=pose_rot.origin_mm, angle_deg=pose_rot.angle_deg
    )

    # 1. Line caliper on left outer edge (local x = -5.0 mm, scanning outward along -X = 180° local)
    roi_line = CaliperROI(
        caliper_id="Line_Left",
        name="左边线",
        caliper_type=CaliperType.LINE.value,
        center_local_mm=(-5.0, 0.0),
        length_mm=5.0,
        search_width_mm=1.6,
        angle_local_deg=180.0,
        num_rays=40,
        polarity=EdgePolarity.DARK_TO_LIGHT.value,
        selection=EdgeSelection.STRONGEST.value,
        grad_threshold=15.0,
        ransac_threshold_mm=0.03,
    )
    res_line = measure_caliper(img_rot, roi_line, fixture=pose_rot, mm_per_pixel=mm_per_px)
    assert res_line.success and res_line.line is not None
    # Transform fitted line point back to local coordinates: must be at local x = -5.000 mm
    local_pt = pose_rot.world_to_local(res_line.line.point.reshape(1, 2))[0]
    assert abs(float(local_pt[0]) - (-5.000)) <= 0.005

    # 2. Circle caliper on inner hole (local center (-1.5, 0.0), true diameter = 4.000 mm)
    roi_circle = CaliperROI(
        caliper_id="Circle_Hole",
        name="中心孔",
        caliper_type=CaliperType.CIRCLE.value,
        center_local_mm=(-1.5, 0.0),
        inner_radius_mm=1.2,
        outer_radius_mm=2.8,
        scan_inward=False,
        num_rays=48,
        polarity=EdgePolarity.LIGHT_TO_DARK.value,
        selection=EdgeSelection.STRONGEST.value,
        grad_threshold=15.0,
        ransac_threshold_mm=0.03,
    )
    res_circle = measure_caliper(img_rot, roi_circle, fixture=pose_rot, mm_per_pixel=mm_per_px)
    assert res_circle.success and res_circle.circle is not None
    assert abs(res_circle.circle.diameter - 4.000) <= 0.005
    local_ctr = pose_rot.world_to_local(np.array([[res_circle.circle.cx, res_circle.circle.cy]]))[0]
    assert abs(float(local_ctr[0]) - (-1.500)) <= 0.005
    assert abs(float(local_ctr[1]) - 0.000) <= 0.005

    # 3. Arc caliper on 140° sector of the same hole
    roi_arc = CaliperROI(
        caliper_id="Arc_Hole",
        name="孔圆弧",
        caliper_type=CaliperType.ARC.value,
        center_local_mm=(-1.5, 0.0),
        inner_radius_mm=1.2,
        outer_radius_mm=2.8,
        start_angle_local_deg=20.0,
        end_angle_local_deg=160.0,
        scan_inward=False,
        num_rays=30,
        polarity=EdgePolarity.LIGHT_TO_DARK.value,
        selection=EdgeSelection.STRONGEST.value,
        grad_threshold=15.0,
        ransac_threshold_mm=0.03,
    )
    res_arc = measure_caliper(img_rot, roi_arc, fixture=pose_rot, mm_per_pixel=mm_per_px)
    assert res_arc.success and res_arc.circle is not None
    assert abs(res_arc.circle.diameter - 4.000) <= 0.005


def test_v3_stage1_recipe_serialization_ui_overlay_and_operator_lock(monkeypatch, tmp_path):
    """验证卡尺完整序列化进 Recipe、主画布绘制叠加渲染及操作员锁定模式下禁止拖拽与修改。"""
    # 1. Recipe round-trip serialization
    c1 = CaliperROI(
        caliper_id="Line_1",
        name="上边缘",
        caliper_type=CaliperType.LINE.value,
        center_local_mm=(1.25, -3.5),
        length_mm=7.5,
        search_width_mm=2.0,
        angle_local_deg=90.0,
        num_rays=45,
        polarity=EdgePolarity.DARK_TO_LIGHT.value,
        selection=EdgeSelection.FIRST.value,
        grad_threshold=18.5,
    )
    recipe_path = tmp_path / "v3_caliper_recipe.json"
    save_task_recipe(
        recipe_path,
        task_name="v3_caliper_recipe",
        mm_per_pixel=0.02,
        min_area_px=1200.0,
        tolerances={},
        calipers=[c1.to_dict()],
    )
    loaded = load_task_recipe(recipe_path)
    assert len(loaded["calipers"]) == 1
    restored = CaliperROI.from_dict(loaded["calipers"][0])
    assert restored.caliper_id == "Line_1"
    assert restored.center_local_mm == (1.25, -3.5)
    assert restored.polarity == EdgePolarity.DARK_TO_LIGHT.value
    assert restored.selection == EdgeSelection.FIRST.value
    assert restored.num_rays == 45
    assert restored.grad_threshold == 18.5

    # 2. UI overlay rendering + operator lock protection
    _ensure_app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "v3_ui.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "v3_prefs.json")

    win = FlashMeasureWindow()
    try:
        win.resize(1400, 860)
        win._load_mock_scene()
        roi_line = win.add_caliper(CaliperType.LINE.value)
        roi_arc = win.add_caliper(CaliperType.ARC.value)
        roi_circle = win.add_caliper(CaliperType.CIRCLE.value)
        assert roi_line is not None and roi_arc is not None and roi_circle is not None
        assert len(win._calipers) == 3

        # Render canvas with all 3 calipers overlaid
        pix = win.image_label.grab()
        assert not pix.isNull() and pix.width() > 0

        # Verify dragging the Arc caliper by clicking inside its sector body (not just center dot) moves it smoothly
        from PyQt5.QtCore import QEvent, QPoint, Qt
        from PyQt5.QtGui import QMouseEvent
        from flash_measure.engine.caliper import world_mm_to_pixels

        # Move roi_arc to a distinct position and verify dragging by clicking inside its sector body (not center dot)
        roi_arc.center_local_mm = (8.0, 6.0)
        win._refresh_caliper_overlay()
        pose = win._current_fixture_pose()
        sc = float(win.spin_scale.value())
        # Pick a point inside Arc_2's sector body (mid radius = 3.5 mm, mid angle = 60 deg local)
        ang_rad = np.deg2rad(60.0)
        body_local = np.array([[roi_arc.center_local_mm[0] + 3.5 * np.cos(ang_rad), roi_arc.center_local_mm[1] + 3.5 * np.sin(ang_rad)]])
        body_px = world_mm_to_pixels(pose.local_to_world(body_local), mm_per_pixel=sc)[0]
        p_press = win.image_label._full_img_to_screen(float(body_px[0]), float(body_px[1])).toPoint()
        p_move = QPoint(p_press.x() + 25, p_press.y() + 15)
        old_arc_ctr = roi_arc.center_local_mm
        win.image_label.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, p_press, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        assert win.image_label._dragging_caliper_id == roi_arc.caliper_id
        win.image_label.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, p_move, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        win.image_label.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, p_move, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        assert roi_arc.center_local_mm != old_arc_ctr

        # Lock operator mode -> adding/dragging/clearing must be blocked
        orig_center = roi_line.center_local_mm
        win.set_operator_mode(True)
        assert not win.btn_add_line_cal.isEnabled()
        assert not win.combo_cal_polarity.isEnabled()
        assert win.image_label._caliper_locked is True
        assert win.add_caliper(CaliperType.LINE.value) is None
        win._on_caliper_dragged(roi_line.caliper_id, 10.0, 10.0)
        assert roi_line.center_local_mm == orig_center
        win.clear_calipers()
        assert len(win._calipers) == 3
    finally:
        win.close()


def test_v3_stage1_caliper_resize_rotate_handles_and_multi_caliper_drag_speed(monkeypatch, tmp_path):
    """验证卡尺画布缩放/旋转手柄、左侧参数微调同步及多卡尺单目标节流拖拽性能。"""
    import time

    _ensure_app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "v3_perf.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "v3_perf_prefs.json")

    win = FlashMeasureWindow()
    try:
        win.resize(1400, 860)
        win._load_mock_scene()
        # Add 10 calipers (simulating dense inspection recipe)
        rois = [win.add_caliper(CaliperType.LINE.value if i % 2 == 0 else CaliperType.ARC.value) for i in range(10)]
        assert len(rois) == 10
        target_line = rois[0]
        target_arc = rois[1]
        assert target_line is not None and target_arc is not None

        # 1. Test left panel angle/size spinbox edits on line caliper
        win._on_caliper_selected(target_line.caliper_id)
        win.spin_cal_angle.setValue(45.0)
        win.spin_cal_dim1.setValue(9.5)
        win.spin_cal_dim2.setValue(3.2)
        assert abs(target_line.angle_local_deg - 45.0) < 1e-3
        assert abs(target_line.length_mm - 9.5) < 1e-3
        assert abs(target_line.search_width_mm - 3.2) < 1e-3

        # 2. Test handle drag on rotate & resize_r_out
        win._on_caliper_handle_dragged(target_line.caliper_id, "rotate", 900.0, 600.0)
        win._on_caliper_drag_finished(target_line.caliper_id)
        assert abs(win.spin_cal_angle.value() - target_line.angle_local_deg) < 0.2

        old_r_out = target_arc.outer_radius_mm
        win._on_caliper_handle_dragged(target_arc.caliper_id, "resize_r_out", 950.0, 650.0)
        win._on_caliper_drag_finished(target_arc.caliper_id)
        assert target_arc.outer_radius_mm != old_r_out

        # 3. Drag performance: 30 consecutive drag moves with 10 calipers active must stay silky fast
        t0 = time.perf_counter()
        for step in range(30):
            win._on_caliper_handle_dragged(target_line.caliper_id, "move", 600.0 + step * 2.0, 500.0 + step)
        win._on_caliper_drag_finished(target_line.caliper_id)
        dt = time.perf_counter() - t0
        assert dt < 1.0, f"Multi-caliper drag too slow: {dt:.3f}s"
    finally:
        win.close()


def test_v3_stage2_virtual_constructions_and_topology_dependencies(monkeypatch, tmp_path):
    """验证阶段二 6 类虚拟几何构造、平行<1°报错保护、MIC/MCC 精确值、拓扑依赖链及配方序列化。"""
    from flash_measure.engine.geometry import Circle2D, Line2D
    from flash_measure.engine.virtual_geometry import (
        GeometryElement,
        VirtualConstructType,
        VirtualFeatureSpec,
        compute_maximum_inscribed_circle,
        compute_minimum_enclosing_circle,
        construct_circle_circle_centerline,
        construct_circle_tangent_points,
        construct_line_bisector,
        construct_line_line_intersection,
        construct_point_to_line_projection,
        resolve_virtual_features,
    )

    def _mk_line(eid: str, px: float, py: float, dx: float, dy: float) -> GeometryElement:
        d = np.array([dx, dy], dtype=np.float64)
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]], dtype=np.float64)
        return GeometryElement(eid, eid, "line", point_mm=(px, py), line=Line2D(np.array([px, py]), d, n, 10, 10, 0.0), valid=True)

    def _mk_circle(eid: str, cx: float, cy: float, r: float) -> GeometryElement:
        return GeometryElement(eid, eid, "circle", point_mm=(cx, cy), circle=Circle2D(cx, cy, r, 30, 30, 0.0), valid=True)

    # 1. Line-Line Intersection + near-parallel (< 1 deg) ERROR guard
    l1 = _mk_line("L1", 0.0, 2.0, 1.0, 0.0)
    l2 = _mk_line("L2", 5.0, 0.0, 0.0, 1.0)
    ok, inter, ang, _ = construct_line_line_intersection(l1.line, l2.line, min_angle_deg=1.0)
    assert ok and abs(inter[0] - 5.0) < 1e-6 and abs(inter[1] - 2.0) < 1e-6 and abs(ang - 90.0) < 1e-6

    l_near_parallel = _mk_line("L3", 0.0, 4.0, np.cos(np.deg2rad(0.4)), np.sin(np.deg2rad(0.4)))
    ok_par, pt_par, _, err_par = construct_line_line_intersection(l1.line, l_near_parallel.line, min_angle_deg=1.0)
    assert not ok_par and pt_par is None and "平行" in err_par

    # 2. Point-to-Line Projection
    foot, pdist = construct_point_to_line_projection((3.0, 7.0), l1.line)
    assert abs(foot[0] - 3.0) < 1e-6 and abs(foot[1] - 2.0) < 1e-6 and abs(pdist - 5.0) < 1e-6

    # 3. Circle-Circle Centerline
    c1 = _mk_circle("C1", 1.0, 2.0, 3.0)
    c2 = _mk_circle("C2", 4.0, 6.0, 2.0)
    ok_cc, line_cc, cc_dist, cc_ang, _ = construct_circle_circle_centerline(c1.circle, c2.circle)
    assert ok_cc and line_cc is not None and abs(cc_dist - 5.0) < 1e-6
    assert abs(cc_ang - np.rad2deg(np.arctan2(4.0, 3.0))) < 1e-4

    # 4. Circle-Line Tangent (both parallel to line and through external point)
    ok_t0, pt_t0, _, _ = construct_circle_tangent_points(c1.circle, ref_line=l1.line, solution_index=0)
    ok_t1, pt_t1, _, _ = construct_circle_tangent_points(c1.circle, ref_line=l1.line, solution_index=1)
    assert ok_t0 and ok_t1 and abs(pt_t0[1] - 2.0) < 1e-6 or abs(abs(pt_t0[1] - 2.0) - 3.0) < 1e-6
    assert abs(abs(pt_t1[1] - pt_t0[1]) - 6.0) < 1e-6

    c_origin = _mk_circle("C0", 0.0, 0.0, 3.0)
    ok_pt, pt_tan, _, _ = construct_circle_tangent_points(c_origin.circle, through_point_mm=(5.0, 0.0), solution_index=0)
    assert ok_pt and pt_tan is not None and abs(np.hypot(pt_tan[0], pt_tan[1]) - 3.0) < 1e-6
    ok_in, _, _, _ = construct_circle_tangent_points(c_origin.circle, through_point_mm=(1.0, 0.0), solution_index=0)
    assert not ok_in  # point inside circle -> ERROR

    # 5. Parallel Line Bisector (symmetry line)
    l_top = _mk_line("L_top", 0.0, 6.0, 1.0, 0.0)
    bis, bis_ang = construct_line_bisector(l1.line, l_top.line)
    assert abs(bis_ang) < 1e-6 and abs(bis.point[1] - 4.0) < 1e-6

    # 6. MIC & MCC on known ellipse contour (semi-axes a=5.000 mm, b=4.000 mm -> MIC_R=4.000, MCC_R=5.000)
    th = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    ell_pts = np.column_stack([2.0 + 5.0 * np.cos(th), 3.0 + 4.0 * np.sin(th)])
    mic = compute_maximum_inscribed_circle(ell_pts)
    mcc = compute_minimum_enclosing_circle(ell_pts)
    assert abs(mic.diameter - 8.000) < 0.02
    assert abs(mcc.diameter - 10.000) < 0.01
    el_pts = GeometryElement("Part_1", "椭圆轮廓", "points", point_mm=(2.0, 3.0), points_mm=ell_pts, valid=True)

    # 7. Topological dependency chain: Virt_2 depends on Virt_1 (bisector) and L2
    specs = [
        VirtualFeatureSpec("Virt_2", "中线与L2交点", VirtualConstructType.LINE_LINE_INTERSECTION.value, ["Virt_1", "L2"]),
        VirtualFeatureSpec("Virt_1", "对称中线", VirtualConstructType.LINE_BISECTOR.value, ["L1", "L_top"]),
        VirtualFeatureSpec("Virt_3", "最大内切圆", VirtualConstructType.MIC_CIRCLE.value, ["Part_1"]),
        VirtualFeatureSpec("Virt_Err", "平行报错", VirtualConstructType.LINE_LINE_INTERSECTION.value, ["L1", "L3"]),
    ]
    base = {"L1": l1, "L_top": l_top, "L2": l2, "L3": l_near_parallel, "Part_1": el_pts}
    results, _ = resolve_virtual_features(specs, base)
    rmap = {r.feature_id: r for r in results}
    assert rmap["Virt_1"].status == "MEASURED"
    assert rmap["Virt_2"].status == "MEASURED"
    assert abs(rmap["Virt_2"].element.point_mm[0] - 5.0) < 1e-5
    assert abs(rmap["Virt_2"].element.point_mm[1] - 4.0) < 1e-5
    assert rmap["Virt_3"].status == "MEASURED" and abs(rmap["Virt_3"].primary_value_mm - 8.0) < 0.02
    assert rmap["Virt_Err"].status == "ERROR"

    # 8. Recipe serialization round-trip for virtual_features
    rec_path = tmp_path / "v3_virtual_recipe.json"
    save_task_recipe(
        rec_path,
        task_name="v3_virtual_recipe",
        mm_per_pixel=0.02,
        min_area_px=1500.0,
        tolerances={},
        virtual_features=[s.to_dict() for s in specs],
    )
    loaded = load_task_recipe(rec_path)
    assert len(loaded["virtual_features"]) == 4
    assert VirtualFeatureSpec.from_dict(loaded["virtual_features"][0]).parent_ids == ["Virt_1", "L2"]

    # 9. UI table integration check
    _ensure_app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "v3_s2_ui.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "v3_s2_prefs.json")
    win = FlashMeasureWindow()
    try:
        win._load_mock_scene()
        vspec = win.add_virtual_feature(VirtualConstructType.MIC_CIRCLE.value, ["Part_1"], name="主件内切圆")
        assert vspec is not None
        win._update_measure_panels(win._last_results, [], [], True, False, None, 10.0)
        assert any(win.table.item(r, 0).text() == vspec.feature_id for r in range(win.table.rowCount()))
    finally:
        win.close()


def test_v3_stage3_gdt_circularity_true_position_and_datum_metrics(monkeypatch, tmp_path):
    """
    验证阶段三全部 GD&T 指标精确度（含任务书强制验收指标）：
      - 椭圆半轴 5.010 / 5.000 mm -> 圆度 = 0.010 mm (误差 < 1e-4 mm)
      - 位置偏移 (0.03, 0.04) mm -> 位置度 = 0.100 mm (误差 < 1e-4 mm)
      - 直线度、线轮廓度、平行度、垂直度、倾斜度、对称度、缺基准 ERROR、配方序列化与 UI 基准 A/B 下拉框。
    """
    from flash_measure.engine.gdt_evaluator import (
        DatumConfig,
        GDTFeatureSpec,
        GDTMetricType,
        compute_circularity,
        compute_profile_of_line,
        compute_straightness,
        compute_true_position,
        evaluate_gdt_specs,
    )
    from flash_measure.engine.geometry import Line2D
    from flash_measure.engine.virtual_geometry import GeometryElement

    # 1. Exact circularity check: semi-axes a = 5.010 mm, b = 5.000 mm -> R_max - R_min = 0.010000 mm
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    ell_pts = np.column_stack([12.0 + 5.010 * np.cos(th), 8.0 + 5.000 * np.sin(th)])
    circ_err = compute_circularity(ell_pts)
    assert abs(circ_err - 0.010) < 1e-4, f"Expected circularity 0.010 mm, got {circ_err}"

    # 2. Exact true position check: dX = 0.03 mm, dY = 0.04 mm -> TP = 2 * sqrt(0.03^2 + 0.04^2) = 0.100 mm
    tp_err = compute_true_position((10.03, 20.04), (10.00, 20.00))
    assert abs(tp_err - 0.100) < 1e-4, f"Expected TP 0.100 mm, got {tp_err}"

    # 3. Straightness & Profile of a line
    xs = np.linspace(0.0, 10.0, 21)
    ys = np.where((np.arange(21) % 2) == 0, 0.015, -0.015)
    line_pts = np.column_stack([xs, ys])
    assert abs(compute_straightness(line_pts) - 0.030) < 1e-4
    ref_line_pts = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    assert abs(compute_profile_of_line(line_pts, ref_line_pts) - 0.030) < 1e-4

    # 4. Datum-bound Parallelism, Perpendicularity, Angularity, Symmetry, True Position
    def _mk_line_el(eid: str, px: float, py: float, dx: float, dy: float, pts: np.ndarray) -> GeometryElement:
        d = np.array([dx, dy], dtype=np.float64)
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]], dtype=np.float64)
        return GeometryElement(eid, eid, "line", point_mm=(px, py), line=Line2D(np.array([px, py]), d, n, len(pts), len(pts), 0.0), points_mm=pts, valid=True)

    datum_a = _mk_line_el("DatumA", 0.0, 0.0, 1.0, 0.0, np.array([[0.0, 0.0], [20.0, 0.0]]))
    datum_b = _mk_line_el("DatumB", 0.0, 0.0, 0.0, 1.0, np.array([[0.0, 0.0], [0.0, 20.0]]))
    par_pts = np.array([[0.0, 5.000], [10.0, 5.025]])
    l_par = _mk_line_el("L_par", 5.0, 5.0125, 1.0, 0.0, par_pts)
    perp_pts = np.array([[8.000, 0.0], [8.020, 10.0]])
    l_perp = _mk_line_el("L_perp", 8.01, 5.0, 0.0, 1.0, perp_pts)
    ang45_pts = np.array([[0.0, 0.0], [10.0, 10.0]])
    l_ang45 = _mk_line_el("L_ang45", 5.0, 5.0, 1.0, 1.0, ang45_pts)

    el_circle_ell = GeometryElement("C_ell", "C_ell", "circle", point_mm=(12.0, 8.0), points_mm=ell_pts, valid=True)
    el_hole_tp = GeometryElement("Hole_1", "Hole_1", "circle", point_mm=(5.03, 4.04), valid=True)
    el_sym1 = GeometryElement("Slot_1", "Slot_1", "point", point_mm=(5.0, 2.02), valid=True)
    el_sym2 = GeometryElement("Slot_2", "Slot_2", "point", point_mm=(5.0, -2.00), valid=True)
    el_ref = GeometryElement("Ref_Line", "Ref_Line", "points", points_mm=ref_line_pts, valid=True)
    el_line_meas = GeometryElement("Line_Meas", "Line_Meas", "points", points_mm=line_pts, valid=True)

    elements = {
        "DatumA": datum_a,
        "DatumB": datum_b,
        "L_par": l_par,
        "L_perp": l_perp,
        "L_ang45": l_ang45,
        "C_ell": el_circle_ell,
        "Hole_1": el_hole_tp,
        "Slot_1": el_sym1,
        "Slot_2": el_sym2,
        "Ref_Line": el_ref,
        "Line_Meas": el_line_meas,
    }
    dcfg = DatumConfig(datum_a_id="DatumA", datum_b_id="DatumB")
    gdt_specs = [
        GDTFeatureSpec("G1", "圆度", GDTMetricType.CIRCULARITY.value, "C_ell", tolerance_mm=0.020),
        GDTFeatureSpec("G2", "位置度", GDTMetricType.TRUE_POSITION.value, "Hole_1", tolerance_mm=0.080, nominal_x_mm=5.0, nominal_y_mm=4.0),
        GDTFeatureSpec("G3", "平行度", GDTMetricType.PARALLELISM.value, "L_par", tolerance_mm=0.030),
        GDTFeatureSpec("G4", "垂直度", GDTMetricType.PERPENDICULARITY.value, "L_perp", tolerance_mm=0.030),
        GDTFeatureSpec("G5", "倾斜度", GDTMetricType.ANGULARITY.value, "L_ang45", tolerance_mm=0.010, nominal_angle_deg=45.0),
        GDTFeatureSpec("G6", "对称度", GDTMetricType.SYMMETRY.value, "Slot_1", secondary_target_id="Slot_2", tolerance_mm=0.030),
        GDTFeatureSpec("G7", "线轮廓度", GDTMetricType.PROFILE_OF_LINE.value, "Line_Meas", secondary_target_id="Ref_Line", tolerance_mm=0.050),
    ]
    g_res = {r.gdt_id: r for r in evaluate_gdt_specs(gdt_specs, elements, dcfg)}
    assert g_res["G1"].status == "OK" and abs(g_res["G1"].measured_mm - 0.010) < 1e-4
    assert g_res["G2"].status == "NG" and abs(g_res["G2"].measured_mm - 0.100) < 1e-4
    assert g_res["G3"].status == "OK" and abs(g_res["G3"].measured_mm - 0.025) < 1e-4
    assert g_res["G4"].status == "OK" and abs(g_res["G4"].measured_mm - 0.020) < 1e-4
    assert g_res["G5"].status == "OK" and abs(g_res["G5"].measured_mm) < 1e-6
    assert g_res["G6"].status == "OK" and abs(g_res["G6"].measured_mm - 0.020) < 1e-4
    assert g_res["G7"].status == "OK" and abs(g_res["G7"].measured_mm - 0.030) < 1e-4

    # Missing datum -> ERROR (never fake OK)
    no_datum_res = evaluate_gdt_specs([gdt_specs[2]], elements, DatumConfig())
    assert no_datum_res[0].status == "ERROR"

    # 5. Recipe serialization + UI Datum A/B integration
    rec_path = tmp_path / "v3_gdt_recipe.json"
    save_task_recipe(
        rec_path,
        task_name="v3_gdt_recipe",
        mm_per_pixel=0.02,
        min_area_px=1500.0,
        tolerances={},
        datum_config=dcfg.to_dict(),
        gdt_specs=[s.to_dict() for s in gdt_specs],
    )
    loaded = load_task_recipe(rec_path)
    assert loaded["datum_config"]["datum_a_id"] == "DatumA"
    assert len(loaded["gdt_specs"]) == 7

    _ensure_app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "v3_s3_ui.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "v3_s3_prefs.json")
    win = FlashMeasureWindow()
    try:
        win._load_mock_scene()
        win.add_caliper(CaliperType.CIRCLE.value)
        win._refresh_gdt_element_choices()
        assert win.combo_datum_a.count() >= 2
        gs = win.add_gdt_spec(GDTMetricType.CIRCULARITY.value, "Circle_1", tolerance_mm=0.200)
        assert gs is not None
        win._update_measure_panels(win._last_results, [], [], True, False, None, 10.0)
        assert any(win.table.item(r, 0).text() == gs.gdt_id for r in range(win.table.rowCount()))
    finally:
        win.close()


def test_v3_stage4_dxf_click_programming_and_deviation_heatmap(tmp_path: Path, monkeypatch):
    """V3.0 阶段四：验证标准 DXF 导入、实体点选自动生成卡尺与公差、对齐后法向偏差计算及无阻塞色谱渲染。"""
    import time
    from flash_measure.engine.dxf_importer import parse_dxf_file
    from flash_measure.engine.dxf_programmer import (
        auto_align_dxf_to_contour,
        compute_contour_deviation_map,
        create_caliper_from_dxf_entity,
        deviation_error_to_rgb,
        hit_test_dxf_entity,
    )

    # 1. Construct a standard ASCII DXF containing CIRCLE (R=5.000mm), LINE (L=10.000mm), and ARC (R=3.000mm)
    dxf_text = "\n".join(
        [
            "0", "SECTION",
            "2", "ENTITIES",
            "0", "CIRCLE",
            "10", "10.0", "20", "10.0", "40", "5.0",
            "0", "LINE",
            "10", "0.0", "20", "0.0", "11", "10.0", "21", "0.0",
            "0", "ARC",
            "10", "10.0", "20", "10.0", "40", "3.0", "50", "0.0", "51", "90.0",
            "0", "ENDSEC",
            "0", "EOF",
        ]
    )
    dxf_path = tmp_path / "std_part.dxf"
    dxf_path.write_text(dxf_text, encoding="utf-8")

    entities = parse_dxf_file(dxf_path)
    assert len(entities) == 3
    assert [e.kind for e in entities] == ["circle", "line", "polyline"]
    assert entities[2].radius == 3.0

    # 2. Hit-testing DXF primitives in physical mm
    assert hit_test_dxf_entity(entities, (15.05, 10.0), tol_mm=0.3) == 0  # circle rim
    assert hit_test_dxf_entity(entities, (5.0, 0.05), tol_mm=0.3) == 1    # line midpoint
    assert hit_test_dxf_entity(entities, (10.0 + 3.0 * np.cos(np.pi / 4), 10.0 + 3.0 * np.sin(np.pi / 4)), tol_mm=0.3) == 2

    # 3. Auto-generate matched Circle / Line / Arc calipers from DXF entities
    fixture = FixturePose(origin_mm=(10.0, 10.0), angle_deg=0.0)
    prop_c = create_caliper_from_dxf_entity(entities[0], 0, fixture, "Circle_1", search_band_mm=0.5)
    assert prop_c.caliper.caliper_type == CaliperType.CIRCLE.value
    assert abs(prop_c.nominal_mm - 10.0) < 1e-6
    assert abs(prop_c.caliper.inner_radius_mm - 4.5) < 1e-6 and abs(prop_c.caliper.outer_radius_mm - 5.5) < 1e-6

    prop_l = create_caliper_from_dxf_entity(entities[1], 1, fixture, "Line_1", search_band_mm=0.5)
    assert prop_l.caliper.caliper_type == CaliperType.LINE.value
    assert abs(prop_l.nominal_mm - 10.0) < 1e-6
    assert abs(prop_l.caliper.search_width_mm - 1.0) < 1e-6

    prop_a = create_caliper_from_dxf_entity(entities[2], 2, fixture, "Arc_1", search_band_mm=0.5)
    assert prop_a.caliper.caliper_type == CaliperType.ARC.value
    assert abs(prop_a.nominal_mm - 6.0) < 1e-6

    # 4. Deviation map: symmetric 2nd-harmonic bulge (+0.080mm) & dent (-0.060mm) with zero centroid shift
    circle_only = [entities[0]]  # center=(10, 10), R=5.000
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    # Shift measured part to (25, 18) to also verify auto_align_dxf_to_contour
    c2 = np.cos(2.0 * th)
    radial_err = np.where(c2 >= 0.0, 0.080 * c2, 0.060 * c2)
    meas_pts = np.column_stack([25.0 + (5.0 + radial_err) * np.cos(th), 18.0 + (5.0 + radial_err) * np.sin(th)])
    aligned, _ = auto_align_dxf_to_contour(circle_only, meas_pts)
    dm = compute_contour_deviation_map(meas_pts, aligned, tol_plus_mm=0.050, tol_minus_mm=-0.050, max_samples=360)
    assert len(dm.samples) == 360
    assert dm.compute_ms < 50.0
    assert abs(dm.max_pos_mm - 0.080) < 0.005
    assert abs(dm.max_neg_mm - (-0.060)) < 0.005
    assert any(s.status == "NG_PLUS" for s in dm.samples)
    assert any(s.status == "NG_MINUS" for s in dm.samples)

    # 5. Color map verification (pure red > USL, deep blue < LSL, green at 0)
    assert deviation_error_to_rgb(0.080, 0.050, -0.050) == (220, 38, 38)
    assert deviation_error_to_rgb(-0.080, 0.050, -0.050) == (29, 78, 216)
    assert deviation_error_to_rgb(0.0, 0.050, -0.050) == (34, 197, 94)

    # 6. Full UI integration + non-blocking render timing
    app = _ensure_app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "v3_s4_ui.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "v3_s4_prefs.json")
    win = FlashMeasureWindow()
    try:
        win._load_mock_scene()
        loaded_cnt = win.load_dxf_file(dxf_path, auto_align=True)
        assert loaded_cnt == 3
        assert win._dxf_deviation_map is not None and len(win._dxf_deviation_map.samples) > 0

        # Toggle CAD programming mode & whisker magnification slider
        win.chk_cad_program.setChecked(True)
        assert win.cad_preview._cad_program_mode is True
        win.slider_whisker.setValue(120)
        assert win.cad_preview._whisker_scale == 120.0
        assert win.lbl_whisker_scale.text() == "120x"

        # Program a DXF circle entity -> caliper + nominal tolerance appended
        proposal = win.program_dxf_entity(0, confirm_dialog=False)
        assert proposal is not None
        assert len(win._calipers) == 1
        assert proposal.feature_key in win._tolerances
        assert abs(win._tolerances[proposal.feature_key].nominal - 10.0) < 1e-6

        # Verify CAD paintEvent with whiskers renders fast without blocking main thread
        t0 = time.perf_counter()
        win.cad_preview.resize(420, 360)
        _ = win.cad_preview.grab()
        app.processEvents()
        paint_ms = (time.perf_counter() - t0) * 1000.0
        assert paint_ms < 250.0
    finally:
        win.close()
