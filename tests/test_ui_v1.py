"""UI & worker thread safety tests for Vispec Workstation v1.0."""

import sys
import numpy as np
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure.camera import generate_flash_test_image
from flash_measure.ui.main_window import FlashMeasureWindow
from flash_measure.workers.vispec_worker import CameraGrabThread, ProcessingSnapshot


class _DummyCam:
    def grab_frame(self, timeout_ms=300):
        return generate_flash_test_image(640, 480)

    def software_trigger(self, timeout_ms=2000):
        from flash_measure.camera import CameraFrame
        return CameraFrame(generate_flash_test_image(640, 480), 640, 480, "BGR8", 0.0, 1)


def test_vispec_mainwindow_startup_cad_table_and_exit(monkeypatch, tmp_path):
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "user_prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "history.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    # Disconnect live camera if auto-opened so test deterministically exercises mock scene & offline trigger
    if win._grab_thread is not None:
        win._toggle_hik_camera()
    win.chk_tolerance.setChecked(False)
    win._load_mock_scene()

    assert win.table.rowCount() > 0
    assert win.task_table.rowCount() == 4
    # Verify MEASURED displays as 已测(未判) in column 6, never OK
    assert win.table.item(0, 6).text() == "已测(未判)"

    # Verify editing tolerance table updates LSL/USL and enables OK/NG evaluation
    win.tol_table.item(0, 1).setText("14.100")
    win.tol_table.item(0, 2).setText("0.150")
    win.tol_table.item(0, 3).setText("-0.150")
    assert win.tol_table.item(0, 4).text() == "13.950"
    assert win.tol_table.item(0, 5).text() == "14.250"
    win.chk_tolerance.setChecked(True)
    win._run_flash_measure(is_live=False)
    statuses = {win.table.item(r, 6).text() for r in range(win.table.rowCount())}
    assert "OK" in statuses and "NG" in statuses

    # Verify trigger single measure increments history
    prev_hist = len(win._inspection_history)
    win._trigger_single_measure()
    assert len(win._inspection_history) == prev_hist + 1

    win.close()


def test_camera_grab_thread_queue_full_warning():
    cam = _DummyCam()
    thread = CameraGrabThread(cam, per_part_mode=True, max_trigger_queue=2)
    snap = ProcessingSnapshot()
    warnings = []
    thread.queue_full_warning.connect(warnings.append)

    assert thread.enqueue_trigger(1, snap)
    assert thread.enqueue_trigger(2, snap)
    assert not thread.enqueue_trigger(3, snap)
    assert len(warnings) == 1


def test_ui_cumulative_stats_and_status_display(monkeypatch, tmp_path):
    from flash_measure.engine.flash_analyzer import MeasureItemResult, WorkpieceResult
    from flash_measure.workers.vispec_worker import bgr_to_qimage

    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "user_prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "history.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    dummy_img = np.full((120, 160, 3), 240, dtype=np.uint8)
    dummy_qimg = bgr_to_qimage(dummy_img, max_w=160)

    def _make_pkg(tid: int, status: str, is_ok: bool):
        item = MeasureItemResult(
            name="外廓长边",
            actual_mm=14.0,
            nominal_mm=14.0 if status in ("OK", "NG") else None,
            diff_mm=0.0 if status in ("OK", "NG") else None,
            tol_plus=0.1 if status in ("OK", "NG") else None,
            tol_minus=-0.1 if status in ("OK", "NG") else None,
            is_ok=is_ok,
            status=status,
            unit="mm",
            lsl=13.9 if status in ("OK", "NG") else None,
            usl=14.1 if status in ("OK", "NG") else None,
        )
        wp = WorkpieceResult(
            part_id=1,
            shape_type="矩形",
            center_px=(80.0, 60.0),
            angle_deg=0.0,
            is_ok=is_ok,
            items=[item],
            status=status,
        )
        return {
            "type": "measure",
            "task_id": tid,
            "raw": dummy_img,
            "qimg": dummy_qimg,
            "results": [wp],
            "yolo_dets": [],
            "ng_results": [],
            "use_measure": True,
            "use_yolo": False,
            "ng_mode": None,
            "elapsed_ms": 5.0,
        }

    # MEASURED must not increment _cum_ok or _cum_ng
    win._on_triggered_result(_make_pkg(1, "MEASURED", False))
    assert win._cum_ok == 0 and win._cum_ng == 0 and win._cum_measured == 1
    assert win.table.item(0, 6).text() == "已测(未判)"

    # UNCONFIGURED must not increment _cum_ok or _cum_ng
    win._on_triggered_result(_make_pkg(2, "UNCONFIGURED", False))
    assert win._cum_ok == 0 and win._cum_ng == 0 and win._cum_measured == 2
    assert win.table.item(0, 6).text() == "未配公差"

    # OK and NG increment their respective counters
    win._on_triggered_result(_make_pkg(3, "OK", True))
    assert win._cum_ok == 1 and win._cum_ng == 0 and win._cum_measured == 2
    assert win.table.item(0, 6).text() == "OK"

    win._on_triggered_result(_make_pkg(4, "NG", False))
    assert win._cum_ok == 1 and win._cum_ng == 1 and win._cum_measured == 2
    assert win.table.item(0, 6).text() == "NG"

    # ERROR, CALIBRATION_REQUIRED, and trigger_error increment _cum_err
    win._on_triggered_result(_make_pkg(5, "ERROR", False))
    win._on_triggered_result(_make_pkg(6, "CALIBRATION_REQUIRED", False))
    win._on_triggered_result({"type": "trigger_error", "task_id": 7, "error": "timeout"})
    assert win._cum_ok == 1 and win._cum_ng == 1 and win._cum_measured == 2 and win._cum_err == 3

    # Verify summary label matches mixed state counts
    win._on_triggered_result(_make_pkg(8, "MEASURED", False))
    assert "累计OK:1 NG:1 未判:3 ERR:3" in win.lbl_summary.text()

    # Empty results list MUST NOT increment _cum_ok (Python all([]) == True guard)
    prev_ok, prev_ng, prev_meas, prev_err = win._cum_ok, win._cum_ng, win._cum_measured, win._cum_err
    win._on_triggered_result({
        "type": "measure", "task_id": 9, "raw": dummy_img, "qimg": dummy_qimg,
        "results": [], "yolo_dets": [], "ng_results": [],
        "use_measure": True, "use_yolo": False, "ng_mode": None, "elapsed_ms": 1.0,
    })
    assert win._cum_ok == prev_ok
    assert win._cum_ng == prev_ng
    assert win._cum_measured == prev_meas
    assert win._cum_err == prev_err + 1

    # Mixed OK + UNCONFIGURED in same frame MUST NOT increment _cum_ok
    pkg_ok = _make_pkg(10, "OK", True)
    pkg_unconf = _make_pkg(10, "UNCONFIGURED", False)
    pkg_mixed = dict(pkg_ok, results=[pkg_ok["results"][0], pkg_unconf["results"][0]])
    prev_ok, prev_meas = win._cum_ok, win._cum_measured
    win._on_triggered_result(pkg_mixed)
    assert win._cum_ok == prev_ok
    assert win._cum_measured == prev_meas + 1

    # Recipe switching must completely replace tolerances & roles without inheriting previous product
    from PyQt5.QtWidgets import QFileDialog
    from flash_measure.engine import DEFAULT_FEATURE_ROLES, ToleranceSpec, save_task_recipe
    r1 = tmp_path / "prod1.json"
    r2 = tmp_path / "prod2.json"
    save_task_recipe(r1, "P1", 0.02, 1500.0, {"outer_diameter": ToleranceSpec(30.0, 0.1, -0.1)}, dict(DEFAULT_FEATURE_ROLES, wall_thickness="required"))
    save_task_recipe(r2, "P2", 0.02, 1500.0, {"width": ToleranceSpec(12.0, 0.05, -0.05)}, dict(DEFAULT_FEATURE_ROLES, wall_thickness="auxiliary"))

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(r1), "JSON (*.json)")))
    win._calibration_verified = True
    win._load_recipe()
    assert "outer_diameter" in win._tolerances and "width" not in win._tolerances
    assert win._feature_roles["wall_thickness"] == "required"
    assert win._calibration_verified is True

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(r2), "JSON (*.json)")))
    win._calibration_verified = False
    win._load_recipe()
    assert "outer_diameter" not in win._tolerances and "width" in win._tolerances
    assert win._feature_roles["wall_thickness"] == "auxiliary"
    assert win._calibration_verified is False

    win.close()
