"""Background QThread worker for continuous camera acquisition."""

import threading
import time
from typing import Optional

from PyQt5.QtCore import QThread, pyqtSignal

from flash_measure.camera.camera_base import BaseCamera
from flash_measure.logger import get_logger

logger = get_logger("camera_worker")


class CameraWorker(QThread):
    frame_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    running_changed = pyqtSignal(bool)

    def __init__(self, camera: Optional[BaseCamera] = None, interval_ms: int = 500) -> None:
        super().__init__()
        self._camera = camera
        self._interval_ms = max(50, int(interval_ms))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def set_camera(self, camera: Optional[BaseCamera]) -> None:
        with self._lock:
            self._camera = camera

    def set_interval_ms(self, interval_ms: int) -> None:
        with self._lock:
            self._interval_ms = max(50, int(interval_ms))

    def stop(self) -> None:
        self._stop_event.set()
        self.wait(3000)

    def run(self) -> None:
        self._stop_event.clear()
        self.running_changed.emit(True)
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                with self._lock:
                    cam, interval_s = self._camera, self._interval_ms / 1000.0
                if cam is None or not cam.is_opened():
                    self.error_occurred.emit("相机未打开或已断开")
                    break
                try:
                    frame = cam.software_trigger()
                    if frame is not None:
                        self.frame_ready.emit(frame)
                except Exception as exc:
                    logger.exception("CameraWorker error: %s", exc)
                    self.error_occurred.emit(f"相机采集异常: {exc}")
                    break
                rem = interval_s - (time.perf_counter() - t0)
                if rem > 0:
                    self._stop_event.wait(timeout=rem)
        finally:
            self.running_changed.emit(False)
