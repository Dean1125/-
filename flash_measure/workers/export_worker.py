"""Background QThread worker for UTF-8-SIG CSV report export."""

import csv
import os
from typing import Any, Dict, List, Optional

from PyQt5.QtCore import QThread, pyqtSignal
import numpy as np

from flash_measure.engine.tolerance import MeasurementRecord, MeasurementStatus


def export_records_to_csv(
    records: List[MeasurementRecord],
    output_path: str,
    filter_status: Optional[str] = None,
    filter_part_type: Optional[str] = None,
) -> Dict[str, Any]:
    filtered = [
        r for r in records
        if (not filter_status or filter_status == "ALL" or r.overall_status.value == filter_status)
        and (not filter_part_type or filter_part_type == "ALL" or r.part_type == filter_part_type)
    ]
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    headers = [
        "测量编号", "采集时间", "相机名称", "零件类型", "整件判定", "测量耗时(ms)",
        "特征名称", "物理值(mm)", "标准值(mm)", "LSL(mm)", "USL(mm)", "实际偏差(mm)", "特征判定", "拟合残差(mm)", "备注",
    ]
    row_count = 0
    feature_values: Dict[str, List[float]] = {}
    tmp_path = f"{output_path}.tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for rec in filtered:
            if not rec.features:
                writer.writerow([rec.measurement_id, rec.timestamp, rec.camera_name, rec.part_type, rec.overall_status.value, f"{rec.elapsed_ms:.2f}", "-", "", "", "", "", "", rec.overall_status.value, "", rec.error_message])
                row_count += 1
                continue
            for feat in rec.features:
                if feat.physical_value_mm is not None:
                    feature_values.setdefault(feat.feature_name, []).append(feat.physical_value_mm)
                writer.writerow([
                    rec.measurement_id, rec.timestamp, rec.camera_name, rec.part_type, rec.overall_status.value, f"{rec.elapsed_ms:.2f}",
                    feat.feature_name,
                    f"{feat.physical_value_mm:.4f}" if feat.physical_value_mm is not None else "",
                    f"{feat.nominal_mm:.4f}" if feat.nominal_mm is not None else "",
                    f"{feat.lsl_mm:.4f}" if feat.lsl_mm is not None else "",
                    f"{feat.usl_mm:.4f}" if feat.usl_mm is not None else "",
                    f"{feat.actual_deviation_mm:+.4f}" if feat.actual_deviation_mm is not None else "",
                    feat.status.value, f"{feat.fit_residual_mm:.5f}" if feat.fit_residual_mm is not None else "",
                    feat.message or rec.error_message,
                ])
                row_count += 1
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, output_path)

    total = len(filtered)
    ok_cnt = sum(1 for r in filtered if r.overall_status == MeasurementStatus.OK)
    ng_cnt = sum(1 for r in filtered if r.overall_status == MeasurementStatus.NG)
    return {
        "output_path": output_path,
        "total_records": total,
        "ok_count": ok_cnt,
        "ng_count": ng_cnt,
        "error_count": total - ok_cnt - ng_cnt,
        "yield_percent": (ok_cnt / total * 100.0) if total > 0 else 0.0,
        "row_count": row_count,
    }


class ExportWorker(QThread):
    export_finished = pyqtSignal(dict)
    export_failed = pyqtSignal(str)

    def __init__(self, records: List[MeasurementRecord], output_path: str, filter_status: Optional[str] = None) -> None:
        super().__init__()
        self._records = list(records)
        self._output_path = output_path
        self._filter_status = filter_status

    def run(self) -> None:
        try:
            self.export_finished.emit(export_records_to_csv(self._records, self._output_path, self._filter_status))
        except Exception as exc:
            self.export_failed.emit(f"CSV 导出失败: {exc}")


def export_rows_to_csv(headers: List[str], rows: List[List[Any]], output_path: str) -> Dict[str, Any]:
    """Atomically write tabular rows to UTF-8-SIG CSV via temp file + os.replace (None -> '')."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = f"{output_path}.tmp"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in rows:
                writer.writerow(["" if v is None else v for v in r])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return {"output_path": output_path, "row_count": len(rows)}


class GenericCsvExportWorker(QThread):
    """Background QThread worker for non-blocking atomic CSV export from main window / SQLite."""

    export_finished = pyqtSignal(dict)
    export_failed = pyqtSignal(str)

    def __init__(self, headers: List[str], rows: List[List[Any]], output_path: str) -> None:
        super().__init__()
        self._headers = list(headers)
        self._rows = [list(r) for r in rows]
        self._output_path = output_path

    def run(self) -> None:
        try:
            self.export_finished.emit(export_rows_to_csv(self._headers, self._rows, self._output_path))
        except Exception as exc:
            self.export_failed.emit(f"CSV 导出失败: {exc}")


def export_history_db_to_csv(
    db_path: str,
    output_path: str,
    source_mode: Optional[str] = None,
    batch_size: int = 500,
) -> Dict[str, Any]:
    """Stream SQLite history in batches and atomically write UTF-8-SIG CSV without touching UI memory."""
    from flash_measure.storage.history_store import HISTORY_CSV_HEADERS, InspectionHistoryStore

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = f"{output_path}.tmp"
    row_count = 0
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(HISTORY_CSV_HEADERS)
            for batch in InspectionHistoryStore.iter_export_batches(
                db_path, batch_size=batch_size, source_mode=source_mode
            ):
                for r in batch:
                    writer.writerow(["" if v is None else v for v in r])
                    row_count += 1
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return {"output_path": output_path, "row_count": row_count}


class HistoryCsvExportWorker(QThread):
    """Background QThread worker: performs SQLite batched query, row formatting, and atomic CSV write off the UI thread."""

    export_finished = pyqtSignal(dict)
    export_failed = pyqtSignal(str)

    def __init__(
        self,
        db_path: str,
        output_path: str,
        source_mode: Optional[str] = None,
        batch_size: int = 500,
    ) -> None:
        super().__init__()
        self._db_path = str(db_path)
        self._output_path = str(output_path)
        self._source_mode = source_mode
        self._batch_size = int(batch_size)

    def run(self) -> None:
        try:
            self.export_finished.emit(
                export_history_db_to_csv(
                    self._db_path,
                    self._output_path,
                    source_mode=self._source_mode,
                    batch_size=self._batch_size,
                )
            )
        except Exception as exc:
            self.export_failed.emit(f"历史 CSV 导出失败: {exc}")
