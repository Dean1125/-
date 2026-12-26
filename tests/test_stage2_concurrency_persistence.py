"""Stage 2 tests: thread decoupling, worker state machine, immutability, SQLite persistence, and async CSV export."""

import csv
import dataclasses
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.camera import CameraFrame, generate_flash_test_image
from flash_measure.engine.flash_analyzer import MeasureItemResult, ToleranceSpec, WorkpieceResult
from flash_measure.storage import InspectionHistoryStore
from flash_measure.ui.main_window import FlashMeasureWindow
from flash_measure.workers.export_worker import GenericCsvExportWorker
from flash_measure.workers.vispec_worker import (
    CameraGrabThread,
    FormalMeasureWorker,
    FrameProcessor,
    ProcessingSnapshot,
    WorkerState,
)


class _SlowTriggerCam:
    """Mock camera with configurable trigger delay for state-machine drain/cancel tests."""

    def __init__(self, delay_s: float = 0.03):
        self.delay_s = delay_s
        self._frame = generate_flash_test_image(640, 480)
        self._fid = 0

    def grab_frame(self, timeout_ms=300):
        time.sleep(0.01)
        return self._frame.copy()

    def software_trigger(self, timeout_ms=2000):
        time.sleep(self.delay_s)
        self._fid += 1
        return CameraFrame(self._frame.copy(), 640, 480, "BGR8", time.time(), self._fid)


def test_conc04_immutability_tolerance_and_calibration():
    spec = ToleranceSpec(nominal=14.0, tol_plus=0.1, tol_minus=-0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.nominal = 15.0  # type: ignore[misc]

    K_orig = np.eye(3, dtype=np.float64)
    D_orig = np.zeros(5, dtype=np.float64)
    H_orig = np.eye(3, dtype=np.float64)
    calib = CalibrationData(
        camera_matrix=K_orig,
        dist_coeffs=D_orig,
        homography=H_orig,
        image_width=640,
        image_height=480,
        chessboard_rows=6,
        chessboard_cols=9,
        square_size_mm=2.0,
        mean_reprojection_error_px=0.1,
        rms_reprojection_error_px=0.12,
    )
    with pytest.raises(ValueError):
        calib.camera_matrix[0, 0] = 999.0
    with pytest.raises(ValueError):
        calib.dist_coeffs[0] = 1.0
    with pytest.raises(ValueError):
        calib.homography[0, 0] = 2.0
    # Caller's original arrays remain writable
    K_orig[0, 0] = 1.0


def test_conc02_grab_thread_graceful_drain_vs_emergency_cancel():
    qapp = QApplication.instance() or QApplication(sys.argv)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)

    # 1. Graceful stop (emergency=False): all 4 accepted tasks MUST finish before exit
    cam_drain = _SlowTriggerCam(delay_s=0.02)
    t_drain = CameraGrabThread(cam_drain, per_part_mode=True, max_trigger_queue=16)
    drain_results = []
    t_drain.triggered_result_ready.connect(drain_results.append)
    t_drain.start()
    for tid in range(1, 5):
        assert t_drain.enqueue_trigger(tid, snap, source_mode="real_camera")
    assert t_drain.stop(timeout_ms=8000, emergency=False) is True
    qapp.processEvents()
    assert t_drain.state == WorkerState.STOPPED
    # Reject new tasks once stopped
    assert t_drain.enqueue_trigger(99, snap) is False
    got_ids = sorted(p["task_id"] for p in drain_results)
    assert got_ids == [1, 2, 3, 4]
    assert all(p["type"] == "measure" for p in drain_results)

    # 2. Emergency stop (emergency=True): every accepted task is either completed or explicitly CANCELLED
    cam_cancel = _SlowTriggerCam(delay_s=0.08)
    t_cancel = CameraGrabThread(cam_cancel, per_part_mode=True, max_trigger_queue=16)
    cancel_results = []
    t_cancel.triggered_result_ready.connect(cancel_results.append)
    t_cancel.start()
    for tid in range(10, 17):
        assert t_cancel.enqueue_trigger(tid, snap, source_mode="real_camera")
    time.sleep(0.03)
    assert t_cancel.stop(timeout_ms=8000, emergency=True) is True
    qapp.processEvents()
    assert t_cancel.state == WorkerState.STOPPED
    accounted_ids = sorted(p["task_id"] for p in cancel_results)
    assert accounted_ids == list(range(10, 17))
    assert any(p["type"] == "trigger_cancelled" for p in cancel_results)


def test_conc01_concurrent_grab_and_formal_worker_stress_100x():
    """Stress test: live CameraGrabThread + FormalMeasureWorker running 100 concurrent ops with zero shared FrameProcessor."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    cam = _SlowTriggerCam(delay_s=0.005)
    img = generate_flash_test_image(640, 480)

    grab = CameraGrabThread(cam, per_part_mode=False)
    formal = FormalMeasureWorker(max_queue_size=128)
    assert grab.processor is not formal.processor

    formal_results = []
    formal.result_ready.connect(formal_results.append)
    grab.start()
    formal.start()

    done_events = []
    for i in range(1, 101):
        snap = ProcessingSnapshot(
            realtime_measure=True,
            mm_per_pixel=0.05,
            calibration_verified=True,
            manual_thresh=100 + (i % 40),
        )
        grab.update_snapshot(snap)
        ev = threading.Event()
        done_events.append(ev)
        assert formal.enqueue_task(i, img, snap, source_mode="offline_file", record_history=True, done_event=ev)

    assert formal.stop(timeout_ms=15000, emergency=False) is True
    assert grab.stop(timeout_ms=5000, emergency=False) is True
    qapp.processEvents()

    assert all(ev.is_set() for ev in done_events)
    assert len(formal_results) == 100
    assert sorted(p["task_id"] for p in formal_results) == list(range(1, 101))
    assert all(p["type"] == "measure" for p in formal_results)


def test_data01_sqlite_persistence_and_restart_recovery(tmp_path: Path):
    db_file = tmp_path / "inspection_history.db"
    store = InspectionHistoryStore(db_file)

    wp_ok = WorkpieceResult(
        part_id=1,
        shape_type="圆环",
        center_px=(100.0, 100.0),
        angle_deg=0.0,
        is_ok=True,
        status="OK",
        items=[
            MeasureItemResult(
                name="外圆直径", actual_mm=12.01, nominal_mm=12.00, diff_mm=0.01,
                tol_plus=0.05, tol_minus=-0.05, is_ok=True, status="OK",
                unit="mm", lsl=11.95, usl=12.05, fit_residual=0.0012,
                coord_source="homography_world", feature_key="outer_diameter", role="required",
            ),
            MeasureItemResult(
                name="外廓周长", actual_mm=37.73, nominal_mm=None, diff_mm=None,
                tol_plus=None, tol_minus=None, is_ok=False, status="UNCONFIGURED",
                unit="mm", lsl=None, usl=None, fit_residual=None,
                coord_source="homography_world", feature_key="perimeter", role="auxiliary",
            ),
        ],
    )
    store.record_task(
        task_id=1, overall_status="OK", results=[wp_ok], elapsed_ms=42.5,
        source_mode="real_camera", camera_model="MV-CE200-10GM", camera_serial="00G94152801",
        calib_source="calibration.json", calib_version="1.0.0",
    )
    store.record_task(
        task_id=2, overall_status="ERROR", results=[], elapsed_ms=0.0,
        source_mode="real_camera", camera_model="MV-CE200-10GM", camera_serial="00G94152801",
        error_message="trigger timeout",
    )
    store.record_task(
        task_id=3, overall_status="CANCELLED", results=[], elapsed_ms=0.0,
        source_mode="real_camera", error_message="任务因紧急停止被取消",
    )
    store.close()

    # Simulate restart by opening a fresh store instance
    reopened = InspectionHistoryStore(db_file)
    assert reopened.get_max_task_id() == 3
    assert reopened.count_tasks() == 3
    recent = reopened.load_recent_tasks(limit=10)
    assert [r["task_id"] for r in recent] == [1, 2, 3]
    assert [r["overall_status"] for r in recent] == ["OK", "ERROR", "CANCELLED"]
    assert recent[0]["camera_serial"] == "00G94152801"

    headers, rows = reopened.fetch_export_rows()
    assert "相机序列号" in headers and "LSL(mm)" in headers and "USL(mm)" in headers
    assert len(rows) == 4  # 2 items from task 1 + 1 ERROR row + 1 CANCELLED row
    # Auxiliary UNCONFIGURED item must have empty nominal/lsl/usl/diff (never "0.0000" or "None")
    aux_row = rows[1]
    for col_name in ("标准值(mm)", "LSL(mm)", "USL(mm)", "偏差(mm)"):
        assert aux_row[headers.index(col_name)] == ""
    reopened.close()


def test_data02_async_atomic_csv_export(tmp_path: Path):
    qapp = QApplication.instance() or QApplication(sys.argv)
    out_csv = tmp_path / "async_report.csv"
    done_payload = []
    worker = GenericCsvExportWorker(
        headers=["任务", "实测值", "标准值", "状态"],
        rows=[[1, "12.0100", None, "UNCONFIGURED"], [2, "11.9900", "12.0000", "OK"]],
        output_path=str(out_csv),
    )
    worker.export_finished.connect(done_payload.append)
    worker.start()
    assert worker.wait(5000) is True
    qapp.processEvents()

    assert len(done_payload) == 1
    assert done_payload[0]["row_count"] == 2
    assert out_csv.exists()
    assert not Path(f"{out_csv}.tmp").exists()
    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        parsed = list(csv.reader(f))
    assert parsed[1] == ["1", "12.0100", "", "UNCONFIGURED"]
    assert parsed[2] == ["2", "11.9900", "12.0000", "OK"]


def test_ui_stage2_demo_isolation_and_safe_close(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "user_prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "history.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    # Offline mock trigger must NOT pollute real production _cum_* counters
    prev_real = (win._cum_ok, win._cum_ng, win._cum_measured, win._cum_err)
    win._trigger_single_measure()
    assert (win._cum_ok, win._cum_ng, win._cum_measured, win._cum_err) == prev_real
    assert (win._demo_ok + win._demo_ng + win._demo_measured + win._demo_err) == 1
    assert win._history_store.count_tasks(source_mode="simulation_demo") == 1

    # Verify closeEvent does NOT force-close SDK handle if grab thread fails to exit
    sdk_closed = []

    class _FakeHik:
        def close(self):
            sdk_closed.append(True)

    win._hik_cam = _FakeHik()  # type: ignore[assignment]
    monkeypatch.setattr(win, "_stop_grab_thread", lambda emergency=False: False)
    win.close()
    assert sdk_closed == []


# ======================================================================
# Stage 2 Round 2: 12 mandatory boundary & concurrency-race tests
# ======================================================================


def test_grab_thread_concurrent_enqueue_and_stop_atomicity(tmp_path: Path):
    """1. CameraGrabThread concurrent enqueue/stop barrier race: zero missing, zero duplicate task_ids."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    for round_idx in range(10):
        db = InspectionHistoryStore(tmp_path / f"grab_race_{round_idx}.db")
        cam = _SlowTriggerCam(delay_s=0.002)
        worker = CameraGrabThread(cam, per_part_mode=True, max_trigger_queue=64, history_store=db)
        results = []
        worker.triggered_result_ready.connect(results.append)
        worker.start()

        barrier = threading.Barrier(2)
        accepted_ids = []
        acc_lock = threading.Lock()

        def _producer():
            barrier.wait()
            for k in range(1, 21):
                if worker.enqueue_trigger(k, snap, source_mode="real_camera"):
                    with acc_lock:
                        accepted_ids.append(k)

        def _stopper():
            barrier.wait()
            time.sleep(0.001 * (round_idx % 3))
            worker.stop(timeout_ms=8000, emergency=(round_idx % 2 == 1))

        t1 = threading.Thread(target=_producer)
        t2 = threading.Thread(target=_stopper)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert worker.state == WorkerState.STOPPED
        assert worker.pending_trigger_count() == 0
        qapp.processEvents()

        emitted_ids = [r["task_id"] for r in results]
        assert len(emitted_ids) == len(set(emitted_ids)), "Duplicate task_id emitted"
        assert sorted(emitted_ids) == sorted(accepted_ids)
        assert db.count_tasks() == len(accepted_ids)
        db.close()


def test_formal_worker_concurrent_enqueue_and_stop_atomicity(tmp_path: Path):
    """2. FormalMeasureWorker concurrent enqueue/stop barrier race: zero missing, zero duplicate task_ids."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    img = generate_flash_test_image(320, 240)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    for round_idx in range(10):
        db = InspectionHistoryStore(tmp_path / f"formal_race_{round_idx}.db")
        worker = FormalMeasureWorker(max_queue_size=64, history_store=db)
        results = []
        worker.result_ready.connect(results.append)
        worker.start()

        barrier = threading.Barrier(2)
        accepted_ids = []
        acc_lock = threading.Lock()

        def _producer():
            barrier.wait()
            for k in range(1, 21):
                if worker.enqueue_task(k, img, snap, source_mode="offline_file", record_history=True):
                    with acc_lock:
                        accepted_ids.append(k)

        def _stopper():
            barrier.wait()
            time.sleep(0.001 * (round_idx % 3))
            worker.stop(timeout_ms=8000, emergency=(round_idx % 2 == 1))

        t1 = threading.Thread(target=_producer)
        t2 = threading.Thread(target=_stopper)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert worker.state == WorkerState.STOPPED
        assert worker.pending_count() == 0
        qapp.processEvents()

        emitted_ids = [r["task_id"] for r in results]
        assert len(emitted_ids) == len(set(emitted_ids))
        assert sorted(emitted_ids) == sorted(accepted_ids)
        assert db.count_tasks() == len(accepted_ids)
        db.close()


def test_formal_worker_emergency_cancel_persists_all_cancelled(tmp_path: Path):
    """3. FormalMeasureWorker emergency stop accounts for every accepted task and persists CANCELLED."""
    qapp = QApplication.instance() or QApplication(sys.argv)
    db = InspectionHistoryStore(tmp_path / "formal_cancel.db")
    worker = FormalMeasureWorker(max_queue_size=32, history_store=db)
    orig_process = worker.processor.process

    def _slow_process(*args, **kwargs):
        time.sleep(0.06)
        return orig_process(*args, **kwargs)

    worker.processor.process = _slow_process  # type: ignore[method-assign]
    emitted = []
    worker.result_ready.connect(emitted.append)
    worker.start()

    img = generate_flash_test_image(320, 240)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    for tid in range(1, 9):
        assert worker.enqueue_task(tid, img, snap, source_mode="offline_file", record_history=True)
    time.sleep(0.02)
    assert worker.stop(timeout_ms=8000, emergency=True) is True
    qapp.processEvents()

    assert sorted(p["task_id"] for p in emitted) == list(range(1, 9))
    assert any(p["type"] == "trigger_cancelled" for p in emitted)
    recent = db.load_recent_tasks(limit=20)
    assert sorted(r["task_id"] for r in recent) == list(range(1, 9))
    assert any(r["overall_status"] == "CANCELLED" for r in recent)
    db.close()


def test_sqlite_transaction_rollback_on_item_insert_failure(tmp_path: Path):
    """4. Simulated failure during inspection_items insert rolls back inspection_tasks cleanly."""
    db_file = tmp_path / "rollback_test.db"
    store = InspectionHistoryStore(db_file)
    wp = WorkpieceResult(
        part_id=1, shape_type="圆形", center_px=(50.0, 50.0), angle_deg=0.0, is_ok=True, status="OK",
        items=[MeasureItemResult("外圆直径", 10.0, 10.0, 0.0, 0.1, -0.1, True, "OK", "mm", 9.9, 10.1)],
    )
    orig_insert = store._insert_items_locked

    def _boom(cur, rows):
        raise RuntimeError("simulated disk/constraint failure")

    store._insert_items_locked = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated"):
        store.record_task(task_id=1, overall_status="OK", results=[wp])

    # Must NOT leave orphan row in inspection_tasks
    assert store.count_tasks() == 0

    # Subsequent valid transaction must succeed without poisoned state
    store._insert_items_locked = orig_insert  # type: ignore[method-assign]
    store.record_task(task_id=2, overall_status="OK", results=[wp])
    assert store.count_tasks() == 1
    store.close()

    reopened = InspectionHistoryStore(db_file)
    assert reopened.count_tasks() == 1
    assert reopened.load_recent_tasks(10)[0]["task_id"] == 2
    reopened.close()


def test_sqlite_closed_store_guard_raises_runtime_error(tmp_path: Path):
    """5. Calling methods on a closed InspectionHistoryStore raises explicit RuntimeError."""
    store = InspectionHistoryStore(tmp_path / "closed_guard.db")
    store.close()
    assert store.is_closed is True
    with pytest.raises(RuntimeError, match="已关闭"):
        store.record_task(task_id=1, overall_status="OK")
    with pytest.raises(RuntimeError, match="已关闭"):
        store.count_tasks()
    with pytest.raises(RuntimeError, match="已关闭"):
        store.get_max_task_id()
    with pytest.raises(RuntimeError, match="已关闭"):
        store.load_recent_tasks()


def test_close_event_formal_worker_timeout_keeps_db_open(monkeypatch, tmp_path: Path):
    """6. If FormalMeasureWorker.stop() times out in closeEvent, SQLite must stay open and thread ref retained."""
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    real_stop = win._formal_worker.stop
    monkeypatch.setattr(win._formal_worker, "stop", lambda timeout_ms=4000, emergency=False: False)
    win.close()
    assert win._history_store.is_closed is False
    assert win._formal_worker in win._orphaned_threads

    # Clean up real worker & store for test hygiene
    assert real_stop(timeout_ms=4000, emergency=False) is True
    win._history_store.close()


def test_close_event_export_worker_timeout_keeps_db_open(monkeypatch, tmp_path: Path):
    """7. If an active ExportWorker times out in closeEvent, SQLite stays open and worker ref is retained."""
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    class _FakeHangingExport:
        def isRunning(self):
            return True

        def wait(self, ms):
            return False

    fake_exp = _FakeHangingExport()
    win._export_workers.append(fake_exp)  # type: ignore[arg-type]
    win.close()
    assert win._history_store.is_closed is False
    assert fake_exp in win._orphaned_threads
    win._history_store.close()


def test_close_event_persists_queued_results_without_event_loop(monkeypatch, tmp_path: Path):
    """8. Accepted formal tasks are durably persisted on closeEvent even without pumping QueuedConnection events."""
    db_path = tmp_path / "close_persist.db"
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: db_path)
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    img = generate_flash_test_image(320, 240)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    for tid in (101, 102, 103):
        assert win._formal_worker.enqueue_task(tid, img, snap, source_mode="real_camera", record_history=True)

    # Close immediately WITHOUT calling qapp.processEvents()
    win.close()
    assert win._history_store.is_closed is True

    reopened = InspectionHistoryStore(db_path)
    saved_ids = sorted(r["task_id"] for r in reopened.load_recent_tasks(limit=20))
    assert saved_ids == [101, 102, 103]
    reopened.close()


def test_task_metadata_frozen_across_camera_and_calib_switch(monkeypatch, tmp_path: Path):
    """9. Task A retains camera A / calib v1.0 / recipe R1 even if window switches to B before task A finishes."""
    from flash_measure.workers.vispec_worker import TaskMetadata

    db_path = tmp_path / "meta_freeze.db"
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: db_path)
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    gate = threading.Event()
    orig_proc = win._formal_worker.processor.process

    def _gated_process(*args, **kwargs):
        gate.wait(timeout=5.0)
        return orig_proc(*args, **kwargs)

    win._formal_worker.processor.process = _gated_process  # type: ignore[method-assign]

    # Submit Task A under Camera A + Calib v1.0 + Recipe R1
    meta_a = TaskMetadata(
        source_mode="real_camera",
        camera_model="CAM-A",
        camera_serial="SN-AAA",
        calib_source="calibration.json",
        calib_version="1.0.0",
        recipe_name="Recipe_A",
    )
    img = generate_flash_test_image(320, 240)
    snap = ProcessingSnapshot(realtime_measure=True, mm_per_pixel=0.05, calibration_verified=True)
    done_ev = threading.Event()
    assert win._formal_worker.enqueue_task(501, img, snap, record_history=True, done_event=done_ev, metadata=meta_a)

    # Mutate window state to Camera B / Recipe B BEFORE Task A completes
    win._scale_source = "uncalibrated"
    win._current_recipe_name = "Recipe_B"
    gate.set()
    assert done_ev.wait(timeout=10.0)
    win.close()

    reopened = InspectionHistoryStore(db_path)
    rec = reopened.load_recent_tasks(limit=5)[0]
    assert rec["task_id"] == 501
    assert rec["camera_model"] == "CAM-A"
    assert rec["camera_serial"] == "SN-AAA"
    assert rec["calib_source"] == "calibration.json"
    assert rec["calib_version"] == "1.0.0"
    assert rec["recipe_name"] == "Recipe_A"
    reopened.close()


def test_large_history_async_batched_csv_export_and_failure_safety(monkeypatch, tmp_path: Path):
    """10. Large history streams via HistoryCsvExportWorker off UI thread; failure does not corrupt existing CSV."""
    from flash_measure.workers.export_worker import HistoryCsvExportWorker

    db_path = tmp_path / "large_hist.db"
    store = InspectionHistoryStore(db_path)
    wp = WorkpieceResult(
        part_id=1, shape_type="圆环", center_px=(50.0, 50.0), angle_deg=0.0, is_ok=False, status="UNCONFIGURED",
        items=[MeasureItemResult("外圆直径", 12.0, None, None, None, None, False, "UNCONFIGURED", "mm", None, None)],
    )
    for i in range(1, 601):
        store.record_task(task_id=i, overall_status="UNCONFIGURED", results=[wp], elapsed_ms=10.0)
    store.close()

    qapp = QApplication.instance() or QApplication(sys.argv)
    out_csv = tmp_path / "large_out.csv"
    done_info = []
    worker = HistoryCsvExportWorker(str(db_path), str(out_csv), batch_size=100)
    worker.export_finished.connect(done_info.append)
    worker.start()
    assert worker.wait(10000) is True
    qapp.processEvents()

    assert len(done_info) == 1
    assert done_info[0]["row_count"] == 600
    assert not Path(f"{out_csv}.tmp").exists()
    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 601  # header + 600 rows
    # nominal_mm / lsl_mm / usl_mm / diff_mm columns must be empty strings for UNCONFIGURED
    hdr = rows[0]
    for col_name in ("标准值(mm)", "LSL(mm)", "USL(mm)", "偏差(mm)"):
        assert rows[1][hdr.index(col_name)] == ""

    # Failure safety: existing valid CSV must remain intact if a subsequent export fails mid-stream
    sentinel = "ORIGINAL_VALID_CSV\n"
    out_csv.write_text(sentinel, encoding="utf-8")

    def _failing_batches(*args, **kwargs):
        yield [["1", "2026-01-01"]]
        raise IOError("simulated mid-export I/O error")

    monkeypatch.setattr(InspectionHistoryStore, "iter_export_batches", classmethod(lambda cls, *a, **k: _failing_batches()))
    fail_msgs = []
    bad_worker = HistoryCsvExportWorker(str(db_path), str(out_csv))
    bad_worker.export_failed.connect(fail_msgs.append)
    bad_worker.start()
    assert bad_worker.wait(5000) is True
    qapp.processEvents()

    assert len(fail_msgs) == 1
    assert out_csv.read_text(encoding="utf-8") == sentinel
    assert not Path(f"{out_csv}.tmp").exists()


def test_ui_queue_full_rejects_and_warns(monkeypatch, tmp_path: Path):
    """11. When FormalMeasureWorker rejects a task (queue full/stopped), UI explicitly warns in status bar."""
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    win._current_frame = generate_flash_test_image(320, 240)
    monkeypatch.setattr(win._formal_worker, "enqueue_task", lambda *a, **k: False)
    win._run_flash_measure(is_live=False)
    assert "未被接受" in win.statusBar().currentMessage()

    win._trigger_single_measure()
    assert "未被接受" in win.statusBar().currentMessage()
    win.close()


def test_processing_snapshot_nested_dicts_and_calib_matrix_immutable():
    """12. ProcessingSnapshot nested dicts and CalibrationData matrix attributes cannot be mutated or replaced."""
    src_tols = {"outer_diameter": ToleranceSpec(12.0, 0.1, -0.1)}
    src_roles = {"outer_diameter": "required", "perimeter": "auxiliary"}
    snap = ProcessingSnapshot(tolerances=src_tols, feature_roles=src_roles)

    # Mutating original source dicts must NOT alter the snapshot
    src_tols["outer_diameter"] = ToleranceSpec(99.0, 1.0, -1.0)
    src_roles["perimeter"] = "required"
    assert snap.tolerances["outer_diameter"].nominal == 12.0
    assert snap.feature_roles["perimeter"] == "auxiliary"

    # Direct mutation of snapshot mappings must raise TypeError
    with pytest.raises(TypeError):
        snap.tolerances["width"] = ToleranceSpec(5.0, 0.1, -0.1)  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.feature_roles["outer_diameter"] = "auxiliary"  # type: ignore[index]

    # Replacing CalibrationData matrix attributes must raise AttributeError
    calib = CalibrationData(
        camera_matrix=np.eye(3), dist_coeffs=np.zeros(5), homography=np.eye(3),
        image_width=640, image_height=480, chessboard_rows=6, chessboard_cols=9,
        square_size_mm=2.0, mean_reprojection_error_px=0.1, rms_reprojection_error_px=0.1,
    )
    with pytest.raises(AttributeError):
        calib.camera_matrix = np.eye(3) * 2.0
    with pytest.raises(AttributeError):
        calib.dist_coeffs = np.ones(5)
    with pytest.raises(AttributeError):
        calib.homography = np.eye(3) * 3.0
