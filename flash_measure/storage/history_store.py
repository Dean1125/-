"""SQLite WAL 持久化测量记录存储（显式事务回滚、关闭保护、支持重启恢复与后台流式导出）。"""

from datetime import datetime
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from flash_measure.engine.flash_analyzer import WorkpieceResult
from flash_measure.logger import get_logger

logger = get_logger("history_store")

HISTORY_CSV_HEADERS: List[str] = [
    "触发编号",
    "时间",
    "来源模式",
    "相机型号",
    "相机序列号",
    "标定来源",
    "标定版本",
    "配方名称",
    "配方版本",
    "算法版本",
    "归档图像",
    "整件判定",
    "耗时(ms)",
    "工件编号",
    "形状",
    "特征角色",
    "测量项",
    "实测值",
    "单位",
    "标准值(mm)",
    "LSL(mm)",
    "USL(mm)",
    "偏差(mm)",
    "拟合残差",
    "特征判定",
    "坐标来源",
    "备注",
]


def compute_overall_status(results: List[WorkpieceResult]) -> str:
    """Deterministic frame-level overall status aggregation shared by workers and UI."""
    if not results:
        return "ERROR"
    if any(r.status in ("ERROR", "CALIBRATION_REQUIRED", "IMAGE_ERROR") for r in results):
        return "ERROR"
    if any(r.status == "NG" for r in results):
        return "NG"
    if any(r.status == "UNCONFIGURED" for r in results):
        return "UNCONFIGURED"
    if any(r.status == "MEASURED" for r in results):
        return "MEASURED"
    if all(r.status == "OK" for r in results):
        return "OK"
    return "MEASURED"


class InspectionHistoryStore:
    """Thread-safe SQLite WAL store with explicit transaction rollback and closed-state guard."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        # isolation_level=None enables explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK transaction control
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed or self._conn is None

    def _ensure_open_locked(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise RuntimeError("InspectionHistoryStore 已关闭，禁止继续执行数据库操作")
        return self._conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._ensure_open_locked()
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("BEGIN IMMEDIATE;")
            try:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspection_tasks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id INTEGER NOT NULL,
                        timestamp TEXT NOT NULL,
                        source_mode TEXT NOT NULL,
                        camera_model TEXT NOT NULL DEFAULT '',
                        camera_serial TEXT NOT NULL DEFAULT '',
                        calib_source TEXT NOT NULL DEFAULT '',
                        calib_version TEXT NOT NULL DEFAULT '',
                        recipe_name TEXT NOT NULL DEFAULT '',
                        recipe_version TEXT NOT NULL DEFAULT '',
                        algorithm_version TEXT NOT NULL DEFAULT '',
                        image_path TEXT NOT NULL DEFAULT '',
                        overall_status TEXT NOT NULL,
                        elapsed_ms REAL NOT NULL DEFAULT 0.0,
                        part_count INTEGER NOT NULL DEFAULT 0,
                        error_message TEXT NOT NULL DEFAULT ''
                    );
                    """
                )
                # Backward-compatible schema migration for existing DBs
                cols = {r["name"] for r in cur.execute("PRAGMA table_info(inspection_tasks);").fetchall()}
                for new_col in ("recipe_name", "recipe_version", "algorithm_version", "image_path"):
                    if new_col not in cols:
                        cur.execute(f"ALTER TABLE inspection_tasks ADD COLUMN {new_col} TEXT NOT NULL DEFAULT '';")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspection_items (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_row_id INTEGER NOT NULL,
                        task_id INTEGER NOT NULL,
                        part_id INTEGER NOT NULL,
                        shape_type TEXT NOT NULL,
                        feature_key TEXT NOT NULL DEFAULT '',
                        feature_name TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'required',
                        actual_val REAL,
                        unit TEXT NOT NULL DEFAULT 'mm',
                        nominal_mm REAL,
                        lsl_mm REAL,
                        usl_mm REAL,
                        diff_mm REAL,
                        fit_residual REAL,
                        status TEXT NOT NULL,
                        coord_source TEXT NOT NULL DEFAULT '',
                        FOREIGN KEY(task_row_id) REFERENCES inspection_tasks(id) ON DELETE CASCADE
                    );
                    """
                )
                cur.execute("CREATE INDEX IF NOT EXISTS idx_tasks_task_id ON inspection_tasks(task_id);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_items_task_row ON inspection_items(task_row_id);")
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception as rb_exc:
                    logger.error("Schema init rollback failed: %s", rb_exc)
                raise

    def _insert_items_locked(self, cur: sqlite3.Cursor, item_rows: List[Tuple[Any, ...]]) -> None:
        if item_rows:
            cur.executemany(
                """
                INSERT INTO inspection_items (
                    task_row_id, task_id, part_id, shape_type, feature_key, feature_name,
                    role, actual_val, unit, nominal_mm, lsl_mm, usl_mm, diff_mm,
                    fit_residual, status, coord_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                item_rows,
            )

    def record_task(
        self,
        *,
        task_id: int,
        overall_status: str,
        results: Optional[List[WorkpieceResult]] = None,
        elapsed_ms: float = 0.0,
        source_mode: str = "real_camera",
        camera_model: str = "",
        camera_serial: str = "",
        calib_source: str = "",
        calib_version: str = "",
        recipe_name: str = "",
        recipe_version: str = "",
        algorithm_version: str = "",
        image_path: str = "",
        error_message: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Atomically persist one formal task + items inside an explicit transaction with rollback."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        wps = results or []
        with self._lock:
            conn = self._ensure_open_locked()
            cur = conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                cur.execute(
                    """
                    INSERT INTO inspection_tasks (
                        task_id, timestamp, source_mode, camera_model, camera_serial,
                        calib_source, calib_version, recipe_name, recipe_version,
                        algorithm_version, image_path, overall_status,
                        elapsed_ms, part_count, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(task_id),
                        ts,
                        str(source_mode),
                        str(camera_model),
                        str(camera_serial),
                        str(calib_source),
                        str(calib_version),
                        str(recipe_name),
                        str(recipe_version),
                        str(algorithm_version),
                        str(image_path),
                        str(overall_status),
                        float(elapsed_ms),
                        len(wps),
                        str(error_message or ""),
                    ),
                )
                task_row_id = int(cur.lastrowid)
                item_rows: List[Tuple[Any, ...]] = []
                for wp in wps:
                    for it in wp.items:
                        has_tol = it.status in ("OK", "NG")
                        item_rows.append(
                            (
                                task_row_id,
                                int(task_id),
                                int(wp.part_id),
                                str(wp.shape_type),
                                str(it.feature_key),
                                str(it.name),
                                str(it.role),
                                float(it.actual_mm) if it.actual_mm is not None else None,
                                str(it.unit),
                                float(it.nominal_mm) if (has_tol and it.nominal_mm is not None) else None,
                                float(it.lsl) if (has_tol and it.lsl is not None) else None,
                                float(it.usl) if (has_tol and it.usl is not None) else None,
                                float(it.diff_mm) if (has_tol and it.diff_mm is not None) else None,
                                float(it.fit_residual) if it.fit_residual is not None else None,
                                str(it.status),
                                str(it.coord_source),
                            )
                        )
                self._insert_items_locked(cur, item_rows)
                conn.commit()
                return task_row_id
            except Exception as exc:
                logger.error("record_task #%s failed, rolling back transaction: %s", task_id, exc)
                try:
                    conn.rollback()
                except Exception as rb_exc:
                    logger.critical("record_task #%s rollback ALSO failed: %s", task_id, rb_exc)
                raise

    def get_max_task_id(self) -> int:
        with self._lock:
            conn = self._ensure_open_locked()
            row = conn.execute("SELECT COALESCE(MAX(task_id), 0) AS mx FROM inspection_tasks").fetchone()
            return int(row["mx"]) if row else 0

    def count_tasks(self, source_mode: Optional[str] = None) -> int:
        with self._lock:
            conn = self._ensure_open_locked()
            if source_mode:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM inspection_tasks WHERE source_mode = ?",
                    (source_mode,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM inspection_tasks").fetchone()
            return int(row["cnt"]) if row else 0

    def load_recent_tasks(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Recover recent task summaries (chronological order) after restart."""
        with self._lock:
            conn = self._ensure_open_locked()
            rows = conn.execute(
                """
                SELECT * FROM inspection_tasks
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def load_task_detail(self, task_id: int) -> Optional[Dict[str, Any]]:
        """Load full task metadata + archived image_path + all measured items for history replay."""
        with self._lock:
            conn = self._ensure_open_locked()
            t = conn.execute(
                "SELECT * FROM inspection_tasks WHERE task_id = ? ORDER BY id DESC LIMIT 1",
                (int(task_id),),
            ).fetchone()
            if t is None:
                return None
            items = conn.execute(
                "SELECT * FROM inspection_items WHERE task_row_id = ? ORDER BY id ASC",
                (t["id"],),
            ).fetchall()
            out = dict(t)
            out["items"] = [dict(it) for it in items]
            return out

    @staticmethod
    def _format_task_rows(task: sqlite3.Row, items: List[sqlite3.Row]) -> List[List[Any]]:
        keys = set(task.keys())
        recipe_name = task["recipe_name"] if "recipe_name" in keys else ""
        recipe_ver = task["recipe_version"] if "recipe_version" in keys else ""
        algo_ver = task["algorithm_version"] if "algorithm_version" in keys else ""
        img_path = task["image_path"] if "image_path" in keys else ""
        if not items:
            return [
                [
                    task["task_id"],
                    task["timestamp"],
                    task["source_mode"],
                    task["camera_model"],
                    task["camera_serial"],
                    task["calib_source"],
                    task["calib_version"],
                    recipe_name,
                    recipe_ver,
                    algo_ver,
                    img_path,
                    task["overall_status"],
                    f"{task['elapsed_ms']:.1f}",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    task["overall_status"],
                    "",
                    task["error_message"],
                ]
            ]
        out: List[List[Any]] = []
        for it in items:
            out.append(
                [
                    task["task_id"],
                    task["timestamp"],
                    task["source_mode"],
                    task["camera_model"],
                    task["camera_serial"],
                    task["calib_source"],
                    task["calib_version"],
                    recipe_name,
                    recipe_ver,
                    algo_ver,
                    img_path,
                    task["overall_status"],
                    f"{task['elapsed_ms']:.1f}",
                    it["part_id"],
                    it["shape_type"],
                    it["role"],
                    it["feature_name"],
                    f"{it['actual_val']:.4f}" if it["actual_val"] is not None else "",
                    it["unit"],
                    f"{it['nominal_mm']:.4f}" if it["nominal_mm"] is not None else "",
                    f"{it['lsl_mm']:.4f}" if it["lsl_mm"] is not None else "",
                    f"{it['usl_mm']:.4f}" if it["usl_mm"] is not None else "",
                    f"{it['diff_mm']:+.4f}" if it["diff_mm"] is not None else "",
                    f"{it['fit_residual']:.5f}" if it["fit_residual"] is not None else "",
                    it["status"],
                    it["coord_source"],
                    task["error_message"],
                ]
            )
        return out

    @classmethod
    def iter_export_batches(
        cls,
        db_path: str | Path,
        batch_size: int = 500,
        source_mode: Optional[str] = None,
    ) -> Iterator[List[List[Any]]]:
        """Stream formatted CSV rows in batches using a dedicated read-only WAL connection."""
        p = Path(db_path).resolve()
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            last_id = 0
            while True:
                if source_mode:
                    tasks = conn.execute(
                        "SELECT * FROM inspection_tasks WHERE id > ? AND source_mode = ? ORDER BY id ASC LIMIT ?",
                        (last_id, source_mode, int(batch_size)),
                    ).fetchall()
                else:
                    tasks = conn.execute(
                        "SELECT * FROM inspection_tasks WHERE id > ? ORDER BY id ASC LIMIT ?",
                        (last_id, int(batch_size)),
                    ).fetchall()
                if not tasks:
                    break
                last_id = int(tasks[-1]["id"])
                row_ids = [int(t["id"]) for t in tasks]
                placeholders = ",".join("?" for _ in row_ids)
                all_items = conn.execute(
                    f"SELECT * FROM inspection_items WHERE task_row_id IN ({placeholders}) ORDER BY id ASC",
                    row_ids,
                ).fetchall()
                items_by_task: Dict[int, List[sqlite3.Row]] = {}
                for it in all_items:
                    items_by_task.setdefault(int(it["task_row_id"]), []).append(it)
                batch_rows: List[List[Any]] = []
                for t in tasks:
                    batch_rows.extend(cls._format_task_rows(t, items_by_task.get(int(t["id"]), [])))
                if batch_rows:
                    yield batch_rows
        finally:
            conn.close()

    def fetch_export_rows(self, source_mode: Optional[str] = None) -> Tuple[List[str], List[List[Any]]]:
        """Convenience helper returning (headers, all_rows) for tests and small exports."""
        with self._lock:
            self._ensure_open_locked()
        rows_out: List[List[Any]] = []
        for batch in self.iter_export_batches(self.db_path, batch_size=500, source_mode=source_mode):
            rows_out.extend(batch)
        return list(HISTORY_CSV_HEADERS), rows_out

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception as exc:
                    logger.error("Error closing SQLite connection: %s", exc)
                self._conn = None
