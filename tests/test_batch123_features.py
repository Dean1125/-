"""Tests for Batch 1-3 features: element manager, bidirectional CAD/image focus, image/version traceability, SPC/CPK, DXF."""

import sys
import threading
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure import ALGORITHM_VERSION
from flash_measure.camera import generate_flash_test_image
from flash_measure.engine.dxf_importer import parse_dxf_file
from flash_measure.engine.spc import compute_spc_metrics
from flash_measure.storage import InspectionHistoryStore
from flash_measure.ui.main_window import FlashMeasureWindow
from flash_measure.workers.vispec_worker import FormalMeasureWorker, ProcessingSnapshot, TaskMetadata


def test_batch1_element_manager_and_bidirectional_linkage(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(FlashMeasureWindow, "_data_root_dir", lambda self: tmp_path)
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    win._load_mock_scene()
    assert win.table.columnCount() == 9
    assert win.table.rowCount() > 0
    # Col 6 stays status; Col 7 = 类型, Col 8 = 拟合方式
    assert win.table.item(0, 6).text() == "已测(未判)"
    assert win.table.item(0, 7).text() != ""
    assert win.table.item(0, 8).text() != ""

    # Click result row -> image_label auto-zooms/focuses onto target
    win.image_label.resize(600, 400)
    win.image_label.reset_view()
    assert win.image_label._zoom == 1.0
    win._on_result_row_clicked(0, 0)
    assert win.image_label._zoom > 1.0

    # Click CAD workpiece -> selects matching row in table & updates property panel
    last_pid = win._last_results[-1].part_id
    win._on_cad_part_clicked(last_pid)
    assert win.cad_preview.selected_part_id == last_pid
    assert f"#{last_pid}" in win.lbl_prop_detail.text()
    win.close()


def test_batch1_full_traceability_image_archive_and_replay(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "trace.db"
    arch_dir = tmp_path / "history_images"
    store = InspectionHistoryStore(db_path)
    worker = FormalMeasureWorker(max_queue_size=16, history_store=store, archive_dir=arch_dir)
    worker.start()

    img = generate_flash_test_image(640, 480)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    meta = TaskMetadata(
        source_mode="real_camera",
        camera_model="MV-CE200-10GM",
        camera_serial="00G94152801",
        calib_source="calibration.json",
        calib_version="1.0.0",
        recipe_name="M4_Nut",
        recipe_version="2.1",
        algorithm_version=ALGORITHM_VERSION,
    )
    ev = threading.Event()
    assert worker.enqueue_task(88, img, snap, record_history=True, done_event=ev, metadata=meta)
    assert ev.wait(timeout=10.0)
    assert worker.stop(timeout_ms=5000) is True

    detail = store.load_task_detail(88)
    assert detail is not None
    assert detail["algorithm_version"] == ALGORITHM_VERSION
    assert detail["recipe_version"] == "2.1"
    assert detail["recipe_name"] == "M4_Nut"
    assert detail["image_path"] != ""
    assert Path(detail["image_path"]).exists()
    assert len(detail["items"]) > 0
    store.close()


def test_batch2_spc_metrics_and_trend_widget(monkeypatch, tmp_path: Path):
    m = compute_spc_metrics([10.00, 10.01, 9.99, 10.00, 10.02, 9.98], lsl=9.90, usl=10.10)
    assert m is not None
    assert m.count == 6
    assert abs(m.mean - 10.0) < 1e-9
    assert m.cp is not None and m.cp > 1.5
    assert m.cpk is not None and m.cpk > 1.5
    assert m.out_of_control_indices == []

    monkeypatch.setattr(FlashMeasureWindow, "_data_root_dir", lambda self: tmp_path)
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    for v in (12.00, 12.01, 11.99, 12.00):
        win.spc_widget.add_sample("外圆直径", v, lsl=11.95, usl=12.05)
    win.spc_widget.resize(360, 200)
    win.spc_widget.grab()
    assert "N=4" in win.spc_widget.lbl_stats.text()
    assert "Cpk=" in win.spc_widget.lbl_stats.text()
    win.close()


def test_batch3_dxf_parser_and_cad_overlay(monkeypatch, tmp_path: Path):
    dxf_path = tmp_path / "part.dxf"
    dxf_path.write_text(
        "\n".join([
            "0", "SECTION", "2", "ENTITIES",
            "0", "LINE", "10", "0.0", "20", "0.0", "11", "40.0", "21", "0.0",
            "0", "CIRCLE", "10", "20.0", "20", "15.0", "40", "5.0",
            "0", "ARC", "10", "10.0", "20", "10.0", "40", "3.0", "50", "0.0", "51", "90.0",
            "0", "LWPOLYLINE", "70", "1", "10", "0", "20", "0", "10", "40", "20", "0", "10", "40", "20", "30",
            "0", "ENDSEC", "0", "EOF",
        ]),
        encoding="utf-8",
    )
    entities = parse_dxf_file(dxf_path)
    assert len(entities) == 4
    assert [e.kind for e in entities] == ["line", "circle", "polyline", "polyline"]
    assert entities[1].radius == 5.0
    assert entities[3].closed is True

    monkeypatch.setattr(FlashMeasureWindow, "_data_root_dir", lambda self: tmp_path)
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()
    win.cad_preview.set_dxf_overlay(entities)
    win.cad_preview.resize(400, 300)
    win.cad_preview.grab()
    assert len(win.cad_preview._dxf_entities) == 4
    win._clear_dxf()
    assert len(win.cad_preview._dxf_entities) == 0
    win.close()
