"""深色工业风 UI、完整工具栏/状态栏与可配置停靠面板回归测试。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # configures Qt plugin path
from PyQt5.QtWidgets import QApplication, QDockWidget

from flash_measure.engine.flash_analyzer import MeasureItemResult, WorkpieceResult
from flash_measure.ui.main_window import FlashMeasureWindow, VISPEC_STYLESHEET


_QAPP = None


def _app() -> QApplication:
    global _QAPP
    qapp = QApplication.instance()
    if qapp is None:
        qapp = QApplication(sys.argv)
    _QAPP = qapp
    return qapp


def _make_window(monkeypatch, tmp_path):
    _app()
    monkeypatch.setattr(FlashMeasureWindow, "_auto_connect_hik_camera", lambda self: False)
    monkeypatch.setattr(FlashMeasureWindow, "_auto_load_default_yolo", lambda self: None)
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "ui_dark_test.db")
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs_dark.json")
    win = FlashMeasureWindow()
    return win


def test_dark_theme_docks_toolbars_and_layout_reset(monkeypatch, tmp_path):
    """验证深色工业主题、三层工具栏、三个可配置停靠面板开关以及一键恢复默认布局。"""
    win = _make_window(monkeypatch, tmp_path)
    try:
        assert "#181d24" in VISPEC_STYLESHEET
        assert isinstance(win.dock_tools, QDockWidget)
        assert isinstance(win.dock_results, QDockWidget)
        assert isinstance(win.dock_bottom, QDockWidget)

        # Toolbars and View menu actions exist
        assert win.tb_brand is not None
        assert win.tb_camera is not None
        assert win.tb_imaging is not None
        view_texts = [a.text() for a in win.menu_view.actions() if a.text()]
        assert "恢复默认布局" in view_texts

        # Hide docks & toolbars, then reset_ui_layout() restores all
        win.dock_tools.hide()
        win.dock_bottom.hide()
        win.tb_imaging.hide()
        assert win.dock_tools.isHidden()
        assert win.dock_bottom.isHidden()

        win.reset_ui_layout()
        assert not win.dock_tools.isHidden()
        assert not win.dock_results.isHidden()
        assert not win.dock_bottom.isHidden()
        assert not win.tb_imaging.isHidden()

        # Verify dark UI renders cleanly without paint errors
        win.resize(1440, 860)
        pix = win.grab()
        assert not pix.isNull()
        assert pix.width() > 0 and pix.height() > 0
    finally:
        win.close()


def test_top_navigation_switches_panels_and_tabs(monkeypatch, tmp_path):
    """验证顶部导航栏 (测量/配方/标定/统计/系统设置) 能精确切换停靠面板与标签页。"""
    win = _make_window(monkeypatch, tmp_path)
    try:
        win._switch_nav_section("recipe")
        assert win.nav_buttons["recipe"].isChecked()
        assert win.right_top_tabs.currentIndex() == 3

        win._switch_nav_section("calib")
        assert win.nav_buttons["calib"].isChecked()
        assert win.left_tabs.currentIndex() == 1

        win._switch_nav_section("stats")
        assert win.nav_buttons["stats"].isChecked()
        assert win.bottom_tabs.currentIndex() == 1

        win._switch_nav_section("settings")
        assert win.nav_buttons["settings"].isChecked()
        assert win.left_tabs.currentIndex() == 2

        win._switch_nav_section("measure")
        assert win.nav_buttons["measure"].isChecked()
        assert win.left_tabs.currentIndex() == 0
        assert win.right_top_tabs.currentIndex() == 0
    finally:
        win.close()


def test_verdict_card_camera_badge_and_status_bar_sync(monkeypatch, tmp_path):
    """验证醒目 OK/NG 判定卡片、顶部相机状态胶囊与状态栏多段指标实时同步。"""
    win = _make_window(monkeypatch, tmp_path)
    try:
        # Offline / simulation camera badge by default
        assert "OFFLINE" in win.lbl_cam_badge.text()

        # Disconnected camera badge
        win._on_camera_disconnected("link down")
        assert "DISCONNECTED" in win.lbl_cam_badge.text()

        # OK verdict card + hero dimension readout
        wp_ok = WorkpieceResult(
            part_id=1,
            shape_type="圆环",
            center_px=(100.0, 100.0),
            angle_deg=0.0,
            items=[
                MeasureItemResult(
                    name="外圆直径",
                    actual_mm=12.500,
                    nominal_mm=12.500,
                    tol_plus=0.02,
                    tol_minus=-0.02,
                    diff_mm=0.0,
                    lsl=12.48,
                    usl=12.52,
                    is_ok=True,
                    status="OK",
                    unit="mm",
                    role="required",
                    element_type="圆",
                    fit_method="RANSAC最小二乘",
                )
            ],
            status="OK",
            is_ok=True,
        )
        win._update_measure_panels([wp_ok], [], [], True, False, None, 18.5, is_live=False)
        assert win.lbl_big_verdict.text() == "OK"
        assert "12.500" in win.lbl_hero_dims.text()
        assert "OK 1 / NG 0" in win.lbl_status_yield.text()
        assert "18.5 ms" in win.lbl_status_perf.text()

        # NG verdict card
        wp_ng = WorkpieceResult(
            part_id=2,
            shape_type="圆环",
            center_px=(100.0, 100.0),
            angle_deg=0.0,
            items=[
                MeasureItemResult(
                    name="外圆直径",
                    actual_mm=12.900,
                    nominal_mm=12.500,
                    tol_plus=0.02,
                    tol_minus=-0.02,
                    diff_mm=0.400,
                    lsl=12.48,
                    usl=12.52,
                    is_ok=False,
                    status="NG",
                    unit="mm",
                    role="required",
                )
            ],
            status="NG",
            is_ok=False,
        )
        win._update_measure_panels([wp_ng], [], [], True, False, None, 21.0, is_live=False)
        assert win.lbl_big_verdict.text() == "NG"
        assert "NG 1" in win.lbl_status_yield.text()

        # Zoom signal updates zoom badge & visible FOV pixel size
        win.resize(1440, 860)
        win._load_mock_scene()
        win.image_label.focus_on_norm(0.5, 0.5, target_zoom=2.5)
        assert win.lbl_zoom_badge.text() == "缩放 250%"
        assert "当前视野:" in win.lbl_cursor_coord.text()
        assert "mm)" in win.lbl_cursor_coord.text()
        assert "整幅 1600 × 1200 px" in win.lbl_cursor_coord.text()
        win.image_label.reset_view()
        assert win.lbl_cursor_coord.text().startswith("视野画布: 1600 × 1200 px")
    finally:
        win.close()


def test_theme_toggle_and_font_size_persistence(monkeypatch, tmp_path):
    """验证白色/深色背景切换、全局字号调节以及重启自动恢复偏好。"""
    win = _make_window(monkeypatch, tmp_path)
    try:
        assert win._ui_theme == "dark"
        assert win._ui_font_size == 12

        # Switch to light/white theme and 15px font size
        win.toggle_ui_theme()
        assert win._ui_theme == "light"
        assert "#f1f4f9" in win.styleSheet()
        assert win.spc_widget.canvas._theme == "light"
        assert "深色背景" in win.btn_theme_toggle.text()
        assert "#0369a1" in win.lbl_cursor_coord.styleSheet()
        assert "#334155" in win.lbl_status_perf.styleSheet()

        win.spin_font_size.setValue(15)
        assert win._ui_font_size == 15
        assert "font-size: 15px;" in win.styleSheet()
        pix = win.grab()
        assert not pix.isNull()
    finally:
        win.close()

    # Re-open window with same prefs file and verify restoration
    win2 = _make_window(monkeypatch, tmp_path)
    try:
        assert win2._ui_theme == "light"
        assert win2._ui_font_size == 15
        assert win2.spin_font_size.value() == 15
        assert win2.spc_widget.canvas._theme == "light"
    finally:
        win2.close()


def test_cad_click_updates_zoom_crop_to_selected_part(monkeypatch, tmp_path):
    """验证点击 CAD 中第 2 个工件时，右侧放大图像同步切换为该工件的局部放大图。"""
    win = _make_window(monkeypatch, tmp_path)
    try:
        win._load_mock_scene()
        assert len(win._last_results) >= 2
        p1, p2 = win._last_results[0], win._last_results[1]

        win._on_cad_part_clicked(p1.part_id)
        pix1 = win.zoom_label._pixmap.toImage() if win.zoom_label._pixmap else None
        assert pix1 is not None

        win._on_cad_part_clicked(p2.part_id)
        assert win._selected_part_id == p2.part_id
        pix2 = win.zoom_label._pixmap.toImage() if win.zoom_label._pixmap else None
        assert pix2 is not None
        assert (pix1.width(), pix1.height()) != (pix2.width(), pix2.height()) or pix1 != pix2
    finally:
        win.close()
