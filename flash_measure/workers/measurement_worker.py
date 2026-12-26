"""Background QThread worker for non-blocking image metrology with bounded queue."""

import queue
import threading
from typing import Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.camera.camera_base import CameraFrame
from flash_measure.engine.metrology_engine import MetrologyConfig, MetrologyEngine
from flash_measure.engine.tolerance import ToleranceSpecExt
from flash_measure.logger import get_logger

logger = get_logger("measurement_worker")


class MeasurementWorker(QThread):
    result_ready = pyqtSignal(object, object)
    error_occurred = pyqtSignal(str)

    def __init__(self, max_queue_size: int = 3) -> None:
        super().__init__()
        self._queue: "queue.Queue[CameraFrame]" = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._engine = MetrologyEngine()
        self._calib: Optional[CalibrationData] = None
        self._part_type: str = "rect_stamping"
        self._camera_name: str = "VirtualMockCamera"
        self._tolerances: Optional[Dict[str, ToleranceSpecExt]] = None

    def update_context(
        self,
        calib: Optional[CalibrationData] = None,
        part_type: Optional[str] = None,
        camera_name: Optional[str] = None,
        tolerances: Optional[Dict[str, ToleranceSpecExt]] = None,
        config: Optional[MetrologyConfig] = None,
    ) -> None:
        with self._lock:
            if calib is not None:
                self._calib = calib
            if part_type is not None:
                self._part_type = part_type
            if camera_name is not None:
                self._camera_name = camera_name
            if tolerances is not None:
                self._tolerances = tolerances
            if config is not None:
                self._engine.config = config

    def submit_frame(self, frame: CameraFrame) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop_event.set()
        self.wait(3000)

    def run(self) -> None:
        self._stop_event.clear()
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            with self._lock:
                calib, part_type, cam_name, tols = self._calib, self._part_type, self._camera_name, self._tolerances
            try:
                record = self._engine.measure(frame, calib, part_type=part_type, camera_name=cam_name, tolerances=tols)
                self.result_ready.emit(frame, record)
            except Exception as exc:
                logger.exception("MeasurementWorker error: %s", exc)
                self.error_occurred.emit(f"测量线程异常: {exc}")
