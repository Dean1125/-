"""无头检测业务控制器：统一任务编号、元数据冻结、FormalMeasureWorker 调度、SQLite 持久化与统计隔离。"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

import numpy as np

from flash_measure.engine.flash_analyzer import WorkpieceResult
from flash_measure.storage.history_store import InspectionHistoryStore, compute_overall_status
from flash_measure.workers.vispec_worker import FormalMeasureWorker, ProcessingSnapshot, TaskMetadata


@dataclass
class InspectionCounters:
    """Production vs simulation-demo counters."""

    cum_ok: int = 0
    cum_ng: int = 0
    cum_measured: int = 0
    cum_err: int = 0
    demo_ok: int = 0
    demo_ng: int = 0
    demo_measured: int = 0
    demo_err: int = 0

    def record(self, overall_status: str, is_demo: bool) -> None:
        if is_demo:
            if overall_status == "ERROR" or overall_status == "CANCELLED":
                self.demo_err += 1
            elif overall_status == "NG":
                self.demo_ng += 1
            elif overall_status == "OK":
                self.demo_ok += 1
            else:
                self.demo_measured += 1
        else:
            if overall_status == "ERROR" or overall_status == "CANCELLED":
                self.cum_err += 1
            elif overall_status == "NG":
                self.cum_ng += 1
            elif overall_status == "OK":
                self.cum_ok += 1
            else:
                self.cum_measured += 1


class InspectionController:
    """Headless business orchestrator for formal measurement, history persistence, and statistics."""

    def __init__(
        self,
        db_path: str | Path,
        max_queue_size: int = 64,
        max_memory_history: int = 500,
        archive_dir: Optional[str | Path] = None,
    ) -> None:
        self.store = InspectionHistoryStore(db_path)
        self.worker = FormalMeasureWorker(
            max_queue_size=max_queue_size,
            history_store=self.store,
            archive_dir=Path(archive_dir) if archive_dir is not None else None,
        )
        self.counters = InspectionCounters()
        self.max_memory_history = int(max_memory_history)
        self.task_counter = self.store.get_max_task_id()
        self.history: List[Dict[str, Any]] = self.store.load_recent_tasks(limit=self.max_memory_history)

    def start(self) -> None:
        if not self.worker.isRunning():
            self.worker.start()

    def next_task_id(self) -> int:
        self.task_counter += 1
        return self.task_counter

    def submit_formal_task(
        self,
        frame: np.ndarray,
        snap: ProcessingSnapshot,
        *,
        source_mode: str = "offline_file",
        record_history: bool = True,
        metadata: Optional[TaskMetadata] = None,
        done_event: Optional[threading.Event] = None,
    ) -> Optional[int]:
        tid = self.next_task_id()
        meta = metadata if metadata is not None else TaskMetadata(source_mode=source_mode)
        ok = self.worker.enqueue_task(
            tid,
            frame,
            snap,
            source_mode=source_mode,
            record_history=record_history,
            done_event=done_event,
            metadata=meta,
        )
        return tid if ok else None

    def apply_result_package(self, pkg: Dict[str, Any]) -> str:
        """Update counters & bounded memory history from a worker result package."""
        meta = pkg.get("metadata")
        source_mode = meta.source_mode if isinstance(meta, TaskMetadata) else str(pkg.get("source_mode", "real_camera"))
        is_demo = source_mode == "simulation_demo"
        pkg_type = pkg.get("type")
        if pkg_type == "trigger_cancelled":
            overall_status = "CANCELLED"
        elif pkg_type == "trigger_error":
            overall_status = "ERROR"
        else:
            results: List[WorkpieceResult] = pkg.get("results") or []
            overall_status = str(pkg.get("overall_status") or compute_overall_status(results))

        self.counters.record(overall_status, is_demo=is_demo)
        self.history.append(
            {
                "task_id": int(pkg.get("task_id") or 0),
                "timestamp": str(pkg.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]),
                "source_mode": source_mode,
                "overall_status": overall_status,
                "elapsed_ms": float(pkg.get("elapsed_ms") or 0.0),
                "part_count": len(pkg.get("results") or []),
            }
        )
        if len(self.history) > self.max_memory_history:
            del self.history[: len(self.history) - self.max_memory_history]
        return overall_status

    def shutdown(self, timeout_ms: int = 4000, emergency: bool = False) -> bool:
        ok = self.worker.stop(timeout_ms=timeout_ms, emergency=emergency)
        if ok:
            self.store.close()
        return ok
