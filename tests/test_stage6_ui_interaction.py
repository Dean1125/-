"""Stage 6 tests: hover coordinates, table<->canvas/CAD highlight linkage, operator lock, and repeatability panel."""

import sys
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QAbstractItemView, QApplication

import app  # configures Qt plugin path
from flash_measure.ui.main_window import FlashMeasureWindow, compute_repeatability_stats


def test_stage6_hover_pixel_gray_physical_coordinates(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    img = np.full((100, 200), 123, dtype=np.uint8)
    win._current_frame = img
    win._calibration_verified = True
    win.spin_scale.setValue(0.05)

    win._on_canvas_hover(0.5, 0.5)  # (u=100, v=50) -> (5.000, 2.500) mm; cursor px hidden, FOV size + mm shown
    txt = win.lbl_cursor_coord.text()
    assert "视野画布: 200 × 100 px (10.00 × 5.00 mm)" in txt
    assert "像素:" not in txt
    assert "灰度: 123" in txt
    assert "物理: (5.000, 2.500) mm" in txt

    win._calibration_verified = False
    win._on_canvas_hover(0.25, 0.5)
    assert "物理: -- (未标定)" in win.lbl_cursor_coord.text()

    win._on_canvas_hover_left()
    assert win.lbl_cursor_coord.text() == "视野画布: 200 × 100 px"
    win.close()


def test_stage6_table_click_highlights_canvas_and_cad(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    win._load_mock_scene()
    assert win.table.rowCount() > 0
    win._on_result_row_clicked(0, 0)
    expected_pid = int(win.table.item(0, 0).text()[1:])
    assert win.cad_preview.selected_part_id == expected_pid
    assert win.image_label._hl_part_id == expected_pid
    assert win.image_label._hl_center_norm is not None

    # Verify CAD zoom/pan & clicking a CAD contour selects & highlights both CAD and image canvas
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtGui import QMouseEvent, QWheelEvent

    win.cad_preview.resize(400, 300)
    win.cad_preview.grab()
    assert len(win.cad_preview._part_hit_rects) > 0
    pid_hit, rect_hit = win.cad_preview._part_hit_rects[-1]
    center_pt = rect_hit.center().toPoint()
    press = QMouseEvent(QMouseEvent.MouseButtonPress, center_pt, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    release = QMouseEvent(QMouseEvent.MouseButtonRelease, center_pt, Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
    win.cad_preview.mousePressEvent(press)
    win.cad_preview.mouseReleaseEvent(release)
    assert win.cad_preview.selected_part_id == pid_hit
    assert win.image_label._hl_part_id == pid_hit

    wheel = QWheelEvent(center_pt, center_pt, QPoint(0, 0), QPoint(0, 120), 120, Qt.Vertical, Qt.NoButton, Qt.NoModifier)
    win.cad_preview.wheelEvent(wheel)
    assert win.cad_preview._zoom > 1.0
    win.cad_preview.reset_view()
    assert win.cad_preview._zoom == 1.0
    win.close()


def test_stage6_operator_engineer_lock_toggle(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    assert win._operator_locked is False
    assert win.spin_scale.isEnabled() is True

    win.set_operator_mode(True)
    assert win._operator_locked is True
    assert "操作员模式" in win.btn_eng_lock.text()
    assert win.spin_scale.isEnabled() is False
    assert win.spin_area.isEnabled() is False
    assert win.chk_tolerance.isEnabled() is False
    assert win.btn_calib_chess.isEnabled() is False
    assert win.tol_table.editTriggers() == QAbstractItemView.NoEditTriggers

    win.set_operator_mode(False)
    assert win._operator_locked is False
    assert win.spin_scale.isEnabled() is True
    assert win.tol_table.editTriggers() != QAbstractItemView.NoEditTriggers
    win.close()


def test_stage6_repeatability_stats_and_panel(monkeypatch, tmp_path: Path):
    stats = compute_repeatability_stats([
        {"外圆直径": 12.000, "内圆直径": 6.000},
        {"外圆直径": 12.002, "内圆直径": 6.000},
        {"外圆直径": 12.004, "内圆直径": 6.003},
    ])
    assert abs(stats["外圆直径"]["mean"] - 12.002) < 1e-9
    assert abs(stats["外圆直径"]["range"] - 0.004) < 1e-9
    assert abs(stats["内圆直径"]["range"] - 0.003) < 1e-9

    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    win.spin_repeat_n.setValue(3)
    # Prevent starting real continuous timer in unit test; drive _record_repeatability_sample directly
    monkeypatch.setattr(win, "_toggle_continuous_trigger", lambda checked: None)
    win._start_repeatability_test()
    assert win._repeat_active is True

    win._load_mock_scene()
    for _ in range(3):
        win._record_repeatability_sample(win._last_results)

    assert win._repeat_active is False
    assert "重复性完成 (3/3 次)" in win.lbl_repeat_report.text()
    assert "均值=" in win.lbl_repeat_report.text()
    assert "极差=" in win.lbl_repeat_report.text()
    assert "Std=" in win.lbl_repeat_report.text()
    win.close()
