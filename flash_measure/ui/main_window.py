"""一键闪测精密影像测量仪 — Vispec Workstation v1.0 PyQt5 上位机主窗口。"""

import csv
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

import yaml
from flash_measure import ALGORITHM_VERSION, VISPEC_VERSION
from flash_measure.calibration.homography_calib import (
    CalibrationData,
    CalibrationError,
    CameraCalibrator,
)
from flash_measure.config_loader import resolve_data_dir, resolve_effective_config
from flash_measure.controllers import CalibrationController, InspectionController
from flash_measure.camera import HikMVSCamera, VirtualMockCamera, generate_flash_test_image
from flash_measure.engine import (
    CaliperMeasurementResult,
    CaliperROI,
    CaliperType,
    DEFAULT_FEATURE_ROLES,
    DXFProgramProposal,
    DatumConfig,
    DeviationMapResult,
    EdgePolarity,
    EdgeSelection,
    FixturePose,
    FlashAnalyzer,
    GDTFeatureSpec,
    GDTMetricType,
    GDTResult,
    GeometryElement,
    NGAnalysisResult,
    NGDimensionAnalyzer,
    ToleranceSpec,
    VirtualConstructType,
    VirtualFeatureResult,
    VirtualFeatureSpec,
    WorkpieceResult,
    YOLODetection,
    YOLODefectInspector,
    auto_align_dxf_to_contour,
    compute_contour_deviation_map,
    create_caliper_from_dxf_entity,
    evaluate_gdt_specs,
    load_task_recipe,
    measure_caliper,
    resolve_virtual_features,
    save_task_recipe,
)
from flash_measure.engine.caliper import pixels_to_world_mm
from flash_measure.engine.dxf_importer import parse_dxf_file
from flash_measure.logger import get_logger
from flash_measure.storage import InspectionHistoryStore
from flash_measure.storage.history_store import compute_overall_status
from flash_measure.ui.cad_preview import CADPreviewWidget
from flash_measure.ui.caliper_overlay import (
    apply_caliper_handle_drag,
    draw_calipers_overlay,
    hit_test_caliper_handle,
    move_caliper_to_image_px,
)
from flash_measure.ui.spc_widget import SPCTrendWidget
from flash_measure.workers.export_worker import GenericCsvExportWorker, HistoryCsvExportWorker
from flash_measure.workers.vispec_worker import (
    CameraGrabThread,
    FormalMeasureWorker,
    FrameProcessor,
    ProcessingSnapshot,
    TaskMetadata,
    bgr_to_qimage,
)

logger = get_logger("main_window")


def build_vispec_stylesheet(theme: str = "dark", font_size_px: int = 12) -> str:
    """Build dynamic QSS stylesheet for dark/light background and global font size."""
    fs = max(10, min(18, int(font_size_px)))
    nav_fs = fs + 1
    is_light = str(theme).lower() == "light"
    if is_light:
        c = {
            "bg": "#f1f4f9",
            "surface": "#ffffff",
            "surface_alt": "#f8fafc",
            "card": "#ffffff",
            "bar": "#e8edf5",
            "brand": "#ffffff",
            "border": "#cbd5e1",
            "border_soft": "#e2e8f0",
            "text": "#0f172a",
            "text_sec": "#475569",
            "text_muted": "#64748b",
            "accent": "#2563eb",
            "accent_hover": "#3b82f6",
            "btn_bg": "#f8fafc",
            "btn_hover": "#e0ecff",
            "btn_pressed": "#dbeafe",
            "btn_dis_bg": "#f1f5f9",
            "btn_dis_text": "#94a3b8",
            "nav_hover": "#eff6ff",
            "group_title": "#1d4ed8",
            "tab_bg": "#e8edf5",
            "tab_sel_bg": "#ffffff",
            "input_bg": "#ffffff",
            "table_bg": "#ffffff",
            "table_alt": "#f8fafc",
            "table_grid": "#e2e8f0",
            "table_sel": "#dbeafe",
            "table_sel_txt": "#0f172a",
            "header_bg": "#f1f5f9",
            "scroll_bg": "#f1f5f9",
            "scroll_handle": "#cbd5e1",
            "scroll_hover": "#94a3b8",
        }
    else:
        c = {
            "bg": "#181d24",
            "surface": "#202731",
            "surface_alt": "#1b212a",
            "card": "#202731",
            "bar": "#141920",
            "brand": "#1b222c",
            "border": "#323d4d",
            "border_soft": "#2d3748",
            "text": "#e5e7eb",
            "text_sec": "#cbd5e1",
            "text_muted": "#94a3b8",
            "accent": "#38bdf8",
            "accent_hover": "#60a5fa",
            "btn_bg": "#29323f",
            "btn_hover": "#334155",
            "btn_pressed": "#1e293b",
            "btn_dis_bg": "#1f252e",
            "btn_dis_text": "#64748b",
            "nav_hover": "#242d3a",
            "group_title": "#93c5fd",
            "tab_bg": "#202731",
            "tab_sel_bg": "#1b212a",
            "input_bg": "#151a21",
            "table_bg": "#151a21",
            "table_alt": "#1a2029",
            "table_grid": "#283240",
            "table_sel": "#1e3a5f",
            "table_sel_txt": "#ffffff",
            "header_bg": "#202731",
            "scroll_bg": "#151a21",
            "scroll_handle": "#334155",
            "scroll_hover": "#475569",
        }

    return f"""
QMainWindow, QWidget {{
    background-color: {c["bg"]};
    color: {c["text"]};
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: {fs}px;
}}
QMainWindow::separator {{
    background-color: {c["border_soft"]};
    width: 4px;
    height: 4px;
}}
QMainWindow::separator:hover {{
    background-color: {c["accent"]};
}}
QMenuBar {{
    background-color: {c["bar"]};
    color: {c["text_sec"]};
    border-bottom: 1px solid {c["border_soft"]};
    padding: 2px 6px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 4px 10px;
    border-radius: 3px;
}}
QMenuBar::item:selected {{
    background-color: {c["btn_hover"]};
    color: {c["text"]};
}}
QMenu {{
    background-color: {c["surface"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 22px 5px 12px;
    border-radius: 3px;
}}
QMenu::item:selected {{
    background-color: #2563eb;
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {c["border"]};
    margin: 4px 6px;
}}
QToolBar {{
    background-color: {c["surface"]};
    border-bottom: 1px solid {c["border_soft"]};
    spacing: 4px;
    padding: 2px 6px;
}}
QToolBar#brandBar {{
    background-color: {c["brand"]};
    border-bottom: 1px solid {c["border_soft"]};
    padding: 3px 10px;
    spacing: 6px;
}}
QToolBar::separator {{
    background-color: {c["border"]};
    width: 1px;
    margin: 4px 5px;
}}
QDockWidget {{
    color: {c["text"]};
    background-color: {c["bg"]};
    font-weight: bold;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}}
QDockWidget > QWidget {{
    background-color: {c["bg"]};
    color: {c["text"]};
}}
QDockWidget::title {{
    background-color: {c["surface"]};
    border: 1px solid {c["border_soft"]};
    border-bottom: 1px solid {c["border"]};
    padding: 4px 8px;
    text-align: left;
    color: {c["text_sec"]};
    font-size: {fs}px;
    font-weight: bold;
}}
QFrame#panelCard {{
    background-color: {c["card"]};
    border: 1px solid {c["border_soft"]};
    border-radius: 6px;
}}
QFrame#workspaceFrame {{
    background-color: {c["surface_alt"]};
    border: 1px solid {c["border_soft"]};
    border-radius: 6px;
}}
QGroupBox {{
    background-color: {c["surface"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: {c["group_title"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}}
QTabWidget::pane {{
    border: 1px solid {c["border_soft"]};
    background-color: {c["surface_alt"]};
    border-radius: 4px;
}}
QTabBar::tab {{
    background-color: {c["tab_bg"]};
    color: {c["text_muted"]};
    border: 1px solid {c["border_soft"]};
    border-bottom: none;
    padding: 4px 6px;
    margin-right: 1px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}}
QTabBar::tab:hover {{
    background-color: {c["btn_hover"]};
    color: {c["text"]};
}}
QTabBar::tab:selected {{
    background-color: {c["tab_sel_bg"]};
    color: {c["accent"]};
    font-weight: bold;
    border-bottom: 2px solid {c["accent"]};
}}
QPushButton {{
    background-color: {c["btn_bg"]};
    border: 1px solid {c["border"]};
    border-radius: 4px;
    padding: 5px 10px;
    color: {c["text"]};
}}
QPushButton:hover {{
    background-color: {c["btn_hover"]};
    border-color: {c["accent"]};
    color: {c["text"]};
}}
QPushButton:pressed {{
    background-color: {c["btn_pressed"]};
}}
QPushButton:checked {{
    background-color: #1d4ed8;
    border-color: #60a5fa;
    font-weight: bold;
    color: #ffffff;
}}
QPushButton:disabled {{
    background-color: {c["btn_dis_bg"]};
    border-color: {c["border_soft"]};
    color: {c["btn_dis_text"]};
}}
QPushButton#navBtn {{
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 5px 12px;
    color: {c["text_muted"]};
    font-size: {nav_fs}px;
}}
QPushButton#navBtn:hover {{
    color: {c["text"]};
    background-color: {c["nav_hover"]};
}}
QPushButton#navBtn:checked {{
    color: {c["accent"]};
    font-weight: bold;
    border-bottom: 2px solid {c["accent"]};
    background-color: {c["nav_hover"]};
}}
QPushButton#toolBtn {{
    background-color: {c["btn_bg"]};
    border: 1px solid {c["border"]};
    border-radius: 4px;
    padding: 4px 4px;
    color: {c["text"]};
    text-align: center;
}}
QPushButton#toolBtn:hover {{
    background-color: {c["btn_hover"]};
    border-color: {c["accent"]};
}}
QPushButton#flashBtn {{
    background-color: #15803d;
    border: 1px solid #22c55e;
    color: #ffffff;
    font-weight: bold;
    padding: 5px 14px;
}}
QPushButton#flashBtn:hover {{
    background-color: #16a34a;
}}
QPushButton#primaryBtn {{
    background-color: #2563eb;
    border: 1px solid #3b82f6;
    color: #ffffff;
    font-weight: bold;
}}
QPushButton#primaryBtn:hover {{
    background-color: #3b82f6;
}}
QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {c["input_bg"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #2563eb;
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {c["accent"]};
}}
QComboBox QAbstractItemView {{
    background-color: {c["surface"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}}
QCheckBox {{
    color: {c["text_sec"]};
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {c["border"]};
    background-color: {c["input_bg"]};
}}
QCheckBox::indicator:checked {{
    background-color: #2563eb;
    border-color: #60a5fa;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {c["border"]};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {c["accent"]};
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}
QTableWidget {{
    background-color: {c["table_bg"]};
    alternate-background-color: {c["table_alt"]};
    color: {c["text"]};
    gridline-color: {c["table_grid"]};
    border: 1px solid {c["border_soft"]};
    selection-background-color: {c["table_sel"]};
    selection-color: {c["table_sel_txt"]};
    font-size: {fs}px;
}}
QHeaderView::section {{
    background-color: {c["header_bg"]};
    color: {c["text_sec"]};
    padding: 4px 6px;
    border: 1px solid {c["border_soft"]};
    font-weight: bold;
    font-size: {fs}px;
}}
QSplitter::handle {{
    background-color: {c["border_soft"]};
}}
QSplitter::handle:hover {{
    background-color: {c["accent"]};
}}
QStatusBar {{
    background-color: {c["bar"]};
    color: {c["text_sec"]};
    border-top: 1px solid {c["border_soft"]};
    padding: 2px 6px;
}}
QStatusBar::item {{
    border: none;
}}
QStatusBar QLabel {{
    background-color: transparent;
}}
QScrollBar:vertical, QScrollBar:horizontal {{
    background: {c["scroll_bg"]};
    width: 10px;
    height: 10px;
}}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {c["scroll_handle"]};
    border-radius: 4px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:hover {{
    background: {c["scroll_hover"]};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0px;
    height: 0px;
}}
"""


VISPEC_STYLESHEET = build_vispec_stylesheet("dark", 12)


from flash_measure.ui.image_canvas import AspectViewport, ZoomableImageWidget  # noqa: E402,F401


def compute_repeatability_stats(samples: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean, range (max-min), and sample/pop std for repeated N-part runs."""
    if not samples:
        return {}
    keys = list(samples[0].keys())
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(s[k]) for s in samples if k in s and np.isfinite(s[k])]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "count": float(len(arr)),
            "mean": float(np.mean(arr)),
            "range": float(np.max(arr) - np.min(arr)),
            "std": float(np.std(arr)),
        }
    return out


class FlashMeasureWindow(QMainWindow):
    """Vispec Workstation v1.0 工业精密闪测上位机（支持海康实机 + 虚拟仿真 + 线程安全逐件检测）。"""

    CALIB_GUIDES = [
        "第 1/12 张：请将棋盘格【水平正放】在视野中央",
        "第 2/12 张：请将棋盘格【向左上移动】一点",
        "第 3/12 张：请将棋盘格【向右上移动】一点",
        "第 4/12 张：请将棋盘格【向左下移动】一点",
        "第 5/12 张：请将棋盘格【向右下移动】一点",
        "第 6/12 张：请将棋盘格【顺时针旋转 15°~30°】",
        "第 7/12 张：请将棋盘格【逆时针旋转 15°~30°】",
        "第 8/12 张：请将棋盘格【向左微微倾斜 10°~15°】",
        "第 9/12 张：请将棋盘格【向右微微倾斜 10°~15°】",
        "第 10/12 张：请将棋盘格【向前微微俯仰 10°~15°】",
        "第 11/12 张：请将棋盘格【向后微微俯仰 10°~15°】",
        "第 12/12 张：请将棋盘格【换一个新角度/高度】",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"精密影像闪测系统 - Slsspec Workstation v{VISPEC_VERSION}")
        self.setStyleSheet(VISPEC_STYLESHEET)

        self._ui_theme: str = "dark"
        self._ui_font_size: int = 12
        self._selected_part_id: Optional[int] = None
        # V3.0 Phase 1: Fixture-bound interactive calipers
        self._calipers: List[CaliperROI] = []
        self._caliper_results: Dict[str, CaliperMeasurementResult] = {}
        self._selected_caliper_id: Optional[str] = None
        self._last_caliper_drag_eval_ts: float = 0.0
        self._cached_gray_frame_id: int = 0
        self._cached_gray_frame: Optional[np.ndarray] = None
        # V3.0 Phase 2: Virtual geometry constructions
        self._virtual_features: List[VirtualFeatureSpec] = []
        self._virtual_results: List[VirtualFeatureResult] = []
        self._geometry_elements: Dict[str, GeometryElement] = {}
        # V3.0 Phase 3: GD&T & Datum A/B evaluation
        self._datum_config: DatumConfig = DatumConfig()
        self._gdt_specs: List[GDTFeatureSpec] = []
        self._gdt_results: List[GDTResult] = []
        # V3.0 Phase 4: DXF click-to-program & contour deviation map
        self._dxf_entities_raw: List[Any] = []
        self._dxf_entities_aligned: List[Any] = []
        self._dxf_deviation_map: Optional[DeviationMapResult] = None

        self._hik_cam: Optional[HikMVSCamera] = None
        self._dual_hik_cams: Dict[str, HikMVSCamera] = {}
        self._mock_cam = VirtualMockCamera({"width": 2048, "height": 1536, "random_seed": 2026})
        self._grab_thread: Optional[CameraGrabThread] = None
        self._bg_ref_cache: Optional[np.ndarray] = None
        self._closing = False
        self._camera_disconnected = False
        self._operator_locked = False
        self._repeat_active = False
        self._repeat_target_n = 10
        self._repeat_samples: List[Dict[str, float]] = []
        self._orphaned_threads: List[QThread] = []
        self._current_recipe_name = ""
        self._current_recipe_version = "1.0"
        self._max_memory_history = 500
        self._inspection_ctrl = InspectionController(
            self._history_db_path(),
            max_queue_size=64,
            max_memory_history=self._max_memory_history,
            archive_dir=self._data_root_dir() / "data" / "history_images",
        )
        self._history_store = self._inspection_ctrl.store
        self._formal_worker = self._inspection_ctrl.worker
        self._formal_worker.result_ready.connect(self._on_formal_measure_result, Qt.QueuedConnection)
        self._formal_worker.queue_full_warning.connect(self._on_queue_full_warning, Qt.QueuedConnection)
        self._inspection_ctrl.start()
        self._calib_ctrl = CalibrationController()
        self._calibrator = self._calib_ctrl.calibrator
        self._export_workers: List[QThread] = []

        self._fps_cnt = 0
        self._fps_ts = time.perf_counter()
        self._current_fps = 0.0
        self._last_table_ts = 0.0
        self._current_frame: Optional[np.ndarray] = None
        self._cached_pixmap: Optional[QPixmap] = None
        self._last_results: List[WorkpieceResult] = []
        self._last_yolo: List[YOLODetection] = []
        self._yolo_inspector: Optional[YOLODefectInspector] = None
        self._tolerances: Dict[str, ToleranceSpec] = self._load_default_tolerances()
        self._feature_roles: Dict[str, str] = dict(DEFAULT_FEATURE_ROLES)

        self._task_counter = self._history_store.get_max_task_id()
        self._cum_ok = 0
        self._cum_ng = 0
        self._cum_measured = 0
        self._cum_err = 0
        self._demo_ok = 0
        self._demo_ng = 0
        self._demo_measured = 0
        self._demo_err = 0
        self._inspection_history: List[Dict[str, Any]] = self._history_store.load_recent_tasks(
            limit=self._max_memory_history
        )

        self._freeze_canvas = False
        self._calib_active = False
        self._auto_exp_steps = 0
        self._auto_exp_skip = 0
        self._calib_samples: List[np.ndarray] = []
        self._calib_raw_frames: List[np.ndarray] = []
        self._calib_grid = (0, 0)
        self._calib_sq_mm = 2.0
        self._calib_img_size = (0, 0)
        self._calib_data: Optional[CalibrationData] = None
        self._calibration_verified = False
        self._scale_source = "uncalibrated"
        self._scale_resolution: Tuple[int, int] = (0, 0)
        self._scale_camera_serial = ""
        # Dual-magnification telecentric lens (shared working distance, 2 cameras on 1 lens)
        self._discovered_devices: List[Any] = []
        self._active_mag_role: str = "low"  # "low" | "high"
        self._dual_camera_serials: Dict[str, str] = {"low": "", "high": ""}
        self._dual_camera_exposures_us: Dict[str, float] = {}
        self._dual_camera_scales: Dict[str, Dict[str, Any]] = {}
        self._switch_mag_thread: Optional[QThread] = None

        self._continuous_trigger_timer = QTimer(self)
        self._continuous_trigger_timer.timeout.connect(self._on_continuous_trigger_tick)

        self._smooth_resize_timer = QTimer(self)
        self._smooth_resize_timer.setSingleShot(True)
        self._smooth_resize_timer.timeout.connect(lambda: self._apply_scaled_pixmap(smooth=True))

        self._build_menubar_and_toolbar()
        self._build_ui()
        self._fit_window_to_screen()
        self._default_layout_state: bytes = bytes(self.saveState())
        self._bind_safe_wheels()
        self._load_user_prefs()
        self.apply_ui_appearance(self._ui_theme, self._ui_font_size, save=False)
        self._try_load_calibration_file()
        self._try_load_bg_reference()
        self._push_snapshot()
        self._auto_connect_thread: Optional[QThread] = None
        if getattr(self.__class__, "_auto_connect_hik_camera", None) is _DEFAULT_AUTO_CONNECT_FN:
            self._update_camera_badge()
            self.statusBar().showMessage("正在后台自动连接海康相机...")
            QTimer.singleShot(0, self._start_async_auto_connect_hik_camera)
        else:
            if not self._auto_connect_hik_camera():
                self._load_mock_scene()
            self._update_camera_badge()
        if getattr(self.__class__, "_auto_load_default_yolo", None) is _DEFAULT_AUTO_YOLO_FN:
            QTimer.singleShot(50, self._auto_load_default_yolo)
        else:
            self._auto_load_default_yolo()

    # ------------------------------------------------------------------
    # 不可变配置快照构建（线程安全边界）
    # ------------------------------------------------------------------
    def _build_snapshot(self) -> ProcessingSnapshot:
        thresh_val = int(self.slider_thresh.value()) if self.chk_manual_thresh.isChecked() else None
        return ProcessingSnapshot(
            realtime_measure=self.chk_realtime.isChecked(),
            use_undistort=self.chk_undistort.isChecked() and self.chk_undistort.isEnabled(),
            show_crosshair=self.chk_crosshair.isChecked(),
            show_dimensions=False,
            dark_on_light=self.chk_dark.isChecked(),
            manual_thresh=thresh_val,
            mm_per_pixel=float(self.spin_scale.value()),
            min_area_px=float(self.spin_area.value()),
            check_tolerance=self.chk_tolerance.isChecked(),
            tolerances=dict(self._tolerances),
            feature_roles=dict(self._feature_roles),
            calib_data=self._calib_data,
            calibration_verified=self._calibration_verified,
            mode_idx=self.combo_mode.currentIndex(),
            yolo_conf=float(self.spin_conf.value()),
            yolo_imgsz=int(self.combo_imgsz.currentText()),
            ng_mode=self.combo_ng_mode.currentData(),
            ng_nominal_mm=float(self.spin_ng_nominal.value()),
            ng_tolerance_mm=float(self.spin_ng_tol.value()),
            calib_active=self._calib_active,
            calib_grid=self._calib_grid,
            realtime_calib=self.chk_realtime_calib.isChecked(),
            calib_sq_mm=self._calib_sq_mm,
            freeze_canvas=self._freeze_canvas,
            use_bg_clean=self.chk_bg_clean.isChecked() and self.chk_bg_clean.isEnabled(),
            center_crop_ratio=(
                float(self.spin_center_crop.value()) / 100.0
                if hasattr(self, "chk_center_crop") and self.chk_center_crop.isChecked()
                else 1.0
            ),
            outer_offset_um=float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0,
            inner_offset_um=float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0,
        )

    def _push_snapshot(self) -> ProcessingSnapshot:
        snap = self._build_snapshot()
        if self._grab_thread is not None:
            self._grab_thread.update_snapshot(snap)
        return snap

    # ------------------------------------------------------------------
    # 顶部菜单栏、品牌导航条 & 完整工具栏
    # ------------------------------------------------------------------
    def _build_menubar_and_toolbar(self) -> None:
        mbar = self.menuBar()

        m_file = mbar.addMenu("文件")
        m_file.addAction("打开本地图像", self._open_image)
        m_sim = m_file.addMenu("载入演示仿真图 (离线测试)")
        for sim_title, sim_key in (
            ("多工件混合", "legacy_batch"),
            ("矩形多孔件", "rect_stamping"),
            ("阶梯法兰盘", "flange_connector"),
            ("超差 NG 件", "ng_part"),
        ):
            m_sim.addAction(
                sim_title,
                lambda _chk=False, k=sim_key: (
                    self.combo_mock_scene.setCurrentIndex(max(0, self.combo_mock_scene.findData(k))),
                    self._load_mock_scene(),
                ),
            )
        m_file.addSeparator()
        m_file.addAction("导入 DXF 工程图纸", self._import_dxf)
        m_file.addAction("清除 DXF 叠加图纸", self._clear_dxf)
        m_file.addSeparator()
        m_file.addAction("退出", self.close)

        m_task = mbar.addMenu("任务")
        m_task.addAction("一键闪测 (当前画面)", lambda: self._run_flash_measure(is_live=False))
        m_task.addAction("软触发单次测量", self._trigger_single_measure)
        m_task.addAction("保存任务配方 (.json)", self._save_recipe)
        m_task.addAction("调取任务配方 (.json)", self._load_recipe)

        m_calib = mbar.addMenu("标定")
        m_calib.addAction("棋盘格快速像素当量估算", self._calibrate_by_chessboard)
        m_calib.addAction("开始多角度内参+Homography标定 (12张)", self._start_multi_angle_calib)
        m_calib.addAction("加载标定档案 (calibration.json)", self._browse_load_calibration)
        m_calib.addAction("自动调节背光最佳曝光", self._start_auto_exposure)

        self.menu_view = mbar.addMenu("视图")

        m_out = mbar.addMenu("数据输出")
        m_out.addAction("导出当前 CSV 检测报告", self._export_csv)
        m_out.addAction("导出逐件历史记录 CSV", self._export_history_csv)

        # ---- 第 1 层：深色品牌标题 + 顶部导航 + 相机状态胶囊 ----
        self.tb_brand = QToolBar("导航栏")
        self.tb_brand.setObjectName("brandBar")
        self.tb_brand.setMovable(False)
        self.addToolBar(self.tb_brand)

        brand_box = QWidget()
        brand_box.setStyleSheet("background: transparent;")
        brand_lay = QHBoxLayout(brand_box)
        brand_lay.setContentsMargins(2, 0, 2, 0)
        brand_lay.setSpacing(10)

        self.lbl_brand_logo = QLabel("⛶  SLSSPEC")
        self.lbl_brand_logo.setStyleSheet("color: #ffffff; font-size: 15px; font-weight: bold; letter-spacing: 1px; background: transparent;")
        self.lbl_brand_sub = QLabel("Precision Measurement")
        self.lbl_brand_sub.setStyleSheet("color: #94a3b8; font-size: 12px; background: transparent; padding-right: 14px;")
        brand_lay.addWidget(self.lbl_brand_logo)
        brand_lay.addWidget(self.lbl_brand_sub)

        self.nav_buttons: Dict[str, QPushButton] = {}
        for key, title in (
            ("measure", "测量"),
            ("recipe", "配方"),
            ("calib", "标定"),
            ("stats", "统计"),
            ("settings", "系统设置"),
        ):
            btn = QPushButton(title)
            btn.setObjectName("navBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk=False, k=key: self._switch_nav_section(k))
            self.nav_buttons[key] = btn
            brand_lay.addWidget(btn)
        self.nav_buttons["measure"].setChecked(True)

        brand_lay.addStretch(1)

        self.spin_font_size = QSpinBox()
        self.spin_font_size.setRange(10, 18)
        self.spin_font_size.setValue(self._ui_font_size)
        self.spin_font_size.setPrefix("字号 ")
        self.spin_font_size.setSuffix("px")
        self.spin_font_size.setToolTip("调节界面全局字体大小 (10~18 px)")
        self.spin_font_size.valueChanged.connect(self.set_ui_font_size)
        brand_lay.addWidget(self.spin_font_size)

        self.btn_theme_toggle = QPushButton("☀️ 白色背景")
        self.btn_theme_toggle.setToolTip("切换深色工业背景 / 白色明亮背景")
        self.btn_theme_toggle.clicked.connect(self.toggle_ui_theme)
        brand_lay.addWidget(self.btn_theme_toggle)

        self.lbl_cam_badge = QLabel("● OFFLINE / SIM")
        self.lbl_cam_badge.setStyleSheet(
            "background-color: #3b2b14; color: #fbbf24; border: 1px solid #78501c; "
            "border-radius: 11px; padding: 3px 12px; font-weight: bold; font-size: 11px;"
        )
        brand_lay.addWidget(self.lbl_cam_badge)
        brand_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.tb_brand.addWidget(brand_box)

        # ---- 第 2 层：采集与测量主工具栏 ----
        self.addToolBarBreak()
        self.tb_camera = QToolBar("采集与测量工具栏")
        self.tb_camera.setObjectName("cameraToolBar")
        self.tb_camera.setMovable(False)
        self.addToolBar(self.tb_camera)

        self.combo_devices = QComboBox()
        self.combo_devices.setMaximumWidth(210)

        self.btn_enum = QPushButton("扫描相机")
        self.btn_enum.clicked.connect(self._enum_hik_cameras)
        self.btn_connect = QPushButton("连接取流")
        self.btn_connect.setObjectName("primaryBtn")
        self.btn_connect.clicked.connect(self._toggle_hik_camera)

        self.btn_mag_low = QPushButton("低倍")
        self.btn_mag_low.setCheckable(True)
        self.btn_mag_low.setChecked(True)
        self.btn_mag_low.setToolTip("切换至低倍（大视野）相机，共工作距无需重新调焦")
        self.btn_mag_low.clicked.connect(lambda: self._switch_mag_role("low"))

        self.btn_mag_high = QPushButton("高倍")
        self.btn_mag_high.setCheckable(True)
        self.btn_mag_high.setToolTip("切换至高倍（精细）相机，共工作距无需重新调焦")
        self.btn_mag_high.clicked.connect(lambda: self._switch_mag_role("high"))

        self.btn_mag_swap = QPushButton("⇄")
        self.btn_mag_swap.setFixedWidth(28)
        self.btn_mag_swap.setToolTip("一键互换低倍 / 高倍对应的相机序列号（自动记忆）")
        self.btn_mag_swap.clicked.connect(self._swap_dual_mag_roles)

        self.btn_flash = QPushButton("⚡ 一键闪测")
        self.btn_flash.setObjectName("flashBtn")
        self.btn_flash.clicked.connect(lambda: self._run_flash_measure(is_live=False))

        self.btn_soft_trig = QPushButton("🎯 软触发单次")
        self.btn_soft_trig.clicked.connect(self._trigger_single_measure)

        self.btn_cont_trig = QPushButton("🔁 逐件连续")
        self.btn_cont_trig.setCheckable(True)
        self.btn_cont_trig.clicked.connect(self._toggle_continuous_trigger)

        self.chk_realtime = QCheckBox("实时预览检测")
        self.chk_realtime.setChecked(False)
        self.chk_realtime.stateChanged.connect(self._on_realtime_toggled)

        self.combo_work_mode = QComboBox()
        self.combo_work_mode.addItem("工作: 工件测量", "measure")
        self.combo_work_mode.addItem("工作: 棋盘格标定", "calib")
        self.combo_work_mode.setMaximumWidth(130)
        self.combo_work_mode.currentIndexChanged.connect(self._on_work_mode_changed)
        self.combo_work_mode.hide()

        self.tb_camera.addWidget(QLabel("相机:"))
        self.tb_camera.addWidget(self.combo_devices)
        self.tb_camera.addWidget(self.btn_enum)
        self.tb_camera.addWidget(self.btn_connect)
        self.tb_camera.addWidget(self.btn_mag_low)
        self.tb_camera.addWidget(self.btn_mag_high)
        self.tb_camera.addWidget(self.btn_mag_swap)
        self.tb_camera.addSeparator()
        self.tb_camera.addWidget(self.btn_flash)
        self.tb_camera.addWidget(self.btn_soft_trig)
        self.tb_camera.addWidget(self.btn_cont_trig)
        self.tb_camera.addWidget(self.chk_realtime)

        # ---- 第 3 层：精简曝光、逐件触发与工程师模式锁工具栏 ----
        self.addToolBarBreak()
        self.tb_imaging = QToolBar("曝光与模式工具栏")
        self.tb_imaging.setObjectName("imagingToolBar")
        self.tb_imaging.setMovable(False)
        self.addToolBar(self.tb_imaging)

        self.spin_exposure = QDoubleSpinBox()
        self.spin_exposure.setRange(0.05, 200.0)
        self.spin_exposure.setDecimals(2)
        self.spin_exposure.setSingleStep(0.5)
        self.spin_exposure.setValue(15.0)
        self.spin_exposure.setSuffix(" ms")
        self.spin_exposure.valueChanged.connect(self._on_exposure_changed)

        self.btn_auto_exp = QPushButton("✨ 自动曝光")
        self.btn_auto_exp.clicked.connect(self._start_auto_exposure)

        self.btn_calib_chess = QPushButton("🏁 单帧全视野 2D 网格畸变标定")
        self.btn_calib_chess.setToolTip("利用单张棋盘格（支持高倍局部裁切网格）构建全画幅 2D 畸变残差补偿表")
        self.btn_calib_chess.clicked.connect(self._calibrate_by_chessboard)

        self.btn_open_img = QPushButton("打开图像")
        self.btn_open_img.clicked.connect(self._open_image)

        self.combo_mock_scene = QComboBox()
        self.combo_mock_scene.addItem("仿真: 多工件混合", "legacy_batch")
        self.combo_mock_scene.addItem("仿真: 矩形多孔件", "rect_stamping")
        self.combo_mock_scene.addItem("仿真: 阶梯法兰盘", "flange_connector")
        self.combo_mock_scene.addItem("仿真: 超差 NG 件", "ng_part")
        self.combo_mock_scene.hide()
        self.btn_mock = QPushButton("生成仿真图")
        self.btn_mock.clicked.connect(self._load_mock_scene)
        self.btn_mock.hide()

        self.combo_trig_interval = QComboBox()
        self.combo_trig_interval.addItem("300 ms", 300)
        self.combo_trig_interval.addItem("500 ms", 500)
        self.combo_trig_interval.addItem("1000 ms", 1000)
        self.combo_trig_interval.setCurrentIndex(1)

        self.tb_imaging.addWidget(QLabel("曝光:"))
        self.tb_imaging.addWidget(self.spin_exposure)
        self.tb_imaging.addWidget(self.btn_auto_exp)
        self.tb_imaging.addSeparator()
        self.tb_imaging.addWidget(QLabel("逐件间隔:"))
        self.tb_imaging.addWidget(self.combo_trig_interval)
        self.tb_imaging.addSeparator()
        self.btn_eng_lock = QPushButton("🔓 工程师模式")
        self.btn_eng_lock.setCheckable(True)
        self.btn_eng_lock.setToolTip("切换操作员锁定模式，防止现场误改标定当量、光学阈值与公差")
        self.btn_eng_lock.toggled.connect(self.set_operator_mode)
        self.tb_imaging.addWidget(self.btn_eng_lock)

    # ------------------------------------------------------------------
    # 深色工业风工作区 + 可配置停靠面板 (QDockWidget) + 完整状态栏
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.setDockNestingEnabled(True)

        # ==================== 中央：图像测量工作区 (影像 + CAD 并排) ====================
        central = QFrame()
        central.setObjectName("workspaceFrame")
        self.setCentralWidget(central)
        c_lay = QVBoxLayout(central)
        c_lay.setContentsMargins(8, 6, 8, 6)
        c_lay.setSpacing(6)

        ws_hdr = QHBoxLayout()
        self.lbl_ws_title = QLabel("图像测量工作区")
        self.lbl_ws_title.setStyleSheet("color: #f1f5f9; font-size: 13px; font-weight: bold; background: transparent;")
        self.lbl_res_badge = QLabel("5472 × 3648")
        self.lbl_res_badge.setStyleSheet(
            "color: #94a3b8; font-family: Consolas, 'Microsoft YaHei'; font-size: 12px; background: transparent;"
        )
        ws_hdr.addWidget(self.lbl_ws_title)
        ws_hdr.addStretch(1)
        ws_hdr.addWidget(self.lbl_res_badge)
        c_lay.addLayout(ws_hdr)

        self.workspace_splitter = QSplitter(Qt.Horizontal)
        self.workspace_splitter.setHandleWidth(5)

        self.image_label = ZoomableImageWidget("影像视窗")
        self.image_label.setMinimumSize(160, 100)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setStyleSheet("background-color: transparent; border: 1px solid #323d4d; border-radius: 4px;")
        self.image_label.hover_moved.connect(self._on_canvas_hover)
        self.image_label.hover_left.connect(self._on_canvas_hover_left)
        self.image_label.zoom_changed.connect(self._on_canvas_zoom_changed)
        self.image_label.caliper_moved.connect(self._on_caliper_dragged)
        self.image_label.caliper_handle_dragged.connect(self._on_caliper_handle_dragged)
        self.image_label.caliper_drag_finished.connect(self._on_caliper_drag_finished)
        self.image_label.caliper_selected.connect(self._on_caliper_selected)
        self.image_viewport = AspectViewport(self.image_label)
        self.image_viewport.setMinimumSize(260, 180)
        self.workspace_splitter.addWidget(self.image_viewport)

        self.cad_wrap = QFrame()
        self.cad_wrap.setStyleSheet("background-color: #202731; border: 1px solid #323d4d; border-radius: 4px;")
        cad_lay = QVBoxLayout(self.cad_wrap)
        cad_lay.setContentsMargins(4, 4, 4, 4)
        cad_lay.setSpacing(3)
        cad_hdr_row = QHBoxLayout()
        cad_hdr_row.setContentsMargins(0, 0, 0, 0)
        cad_hdr_row.setSpacing(6)
        self.lbl_cad_hdr = QLabel("CAD / 矢量轮廓叠加 (物理坐标)")
        self.lbl_cad_hdr.setStyleSheet("color: #93c5fd; font-size: 11px; font-weight: bold; border: none; padding-left: 2px;")
        cad_hdr_row.addWidget(self.lbl_cad_hdr)
        cad_hdr_row.addStretch(1)
        self.btn_align_dxf = QPushButton("对齐DXF")
        self.btn_align_dxf.setToolTip("将导入的 DXF 理论图纸自动对齐到当前工件物理质心并刷新偏差色谱")
        self.btn_align_dxf.setStyleSheet("padding: 1px 6px; font-size: 11px;")
        self.btn_align_dxf.clicked.connect(self.align_dxf_to_current_part)
        cad_hdr_row.addWidget(self.btn_align_dxf)
        cad_lay.addLayout(cad_hdr_row)

        # V3.0 阶段四：CAD 点选编程与偏差矢量色谱图控制条
        cad_ctrl_row = QHBoxLayout()
        cad_ctrl_row.setContentsMargins(2, 0, 2, 0)
        cad_ctrl_row.setSpacing(6)
        self.chk_cad_program = QCheckBox("点选编程")
        self.chk_cad_program.setToolTip("开启后鼠标悬停高亮 DXF 图元，点击自动生成匹配卡尺与理论公差")
        self.chk_cad_program.setStyleSheet("font-size: 11px; border: none;")
        self.chk_cad_program.stateChanged.connect(self._on_cad_program_mode_toggled)
        self.chk_dev_map = QCheckBox("色谱")
        self.chk_dev_map.setChecked(True)
        self.chk_dev_map.setToolTip("显示实测轮廓与对齐后 DXF 理论轮廓的法向误差矢量针")
        self.chk_dev_map.setStyleSheet("font-size: 11px; border: none;")
        self.chk_dev_map.stateChanged.connect(lambda st: self.cad_preview.set_show_deviation_map(bool(st)))
        self.slider_whisker = QSlider(Qt.Horizontal)
        self.slider_whisker.setRange(10, 200)
        self.slider_whisker.setValue(50)
        self.slider_whisker.setFixedWidth(54)
        self.slider_whisker.setToolTip("轮廓误差矢量放大倍率 (10x ~ 200x)")
        self.slider_whisker.valueChanged.connect(self._on_whisker_scale_changed)
        self.lbl_whisker_scale = QLabel("50x")
        self.lbl_whisker_scale.setStyleSheet("color: #94a3b8; font-size: 11px; font-family: Consolas; border: none;")
        cad_ctrl_row.addWidget(self.chk_cad_program)
        cad_ctrl_row.addWidget(self.chk_dev_map)
        cad_ctrl_row.addWidget(self.slider_whisker)
        cad_ctrl_row.addWidget(self.lbl_whisker_scale)
        cad_ctrl_row.addStretch(1)
        cad_lay.addLayout(cad_ctrl_row)

        self.cad_preview = CADPreviewWidget()
        self.cad_preview.part_clicked.connect(self._on_cad_part_clicked)
        self.cad_preview.dxf_entity_clicked.connect(self._on_dxf_entity_clicked)
        cad_lay.addWidget(self.cad_preview, stretch=1)
        self.workspace_splitter.addWidget(self.cad_wrap)

        self.workspace_splitter.setStretchFactor(0, 3)
        self.workspace_splitter.setStretchFactor(1, 2)
        self.workspace_splitter.setSizes([580, 320])
        self.workspace_splitter.splitterMoved.connect(lambda: (self._apply_scaled_pixmap(smooth=False), self._update_fov_pixel_labels()))
        c_lay.addWidget(self.workspace_splitter, stretch=1)

        ws_ftr = QHBoxLayout()
        self.lbl_zoom_badge = QLabel("缩放 100%")
        self.lbl_zoom_badge.setStyleSheet(
            "color: #cbd5e1; font-family: Consolas, 'Microsoft YaHei'; font-size: 11px; background: transparent;"
        )
        self.lbl_ws_coord = QLabel("视野画布: --")
        self.lbl_ws_coord.setStyleSheet(
            "color: #94a3b8; font-family: Consolas, 'Microsoft YaHei'; font-size: 11px; background: transparent;"
        )
        ws_ftr.addWidget(self.lbl_zoom_badge)
        ws_ftr.addStretch(1)
        self.lbl_ws_coord.hide()
        c_lay.addLayout(ws_ftr)

        # ==================== 左侧可配置面板：测量工具与参数 ====================
        self.dock_tools = QDockWidget("测量工具与参数", self)
        self.dock_tools.setObjectName("dock_tools")
        self.dock_tools.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.tools_container = QWidget()
        tools_container = self.tools_container
        tools_lay = QVBoxLayout(tools_container)
        tools_lay.setContentsMargins(4, 4, 4, 4)
        tools_lay.setSpacing(4)

        toolbox_grp = QGroupBox("常用文件与配方操作")
        tb_grid = QGridLayout(toolbox_grp)
        tb_grid.setContentsMargins(6, 8, 6, 6)
        tb_grid.setSpacing(5)

        b_csv = QPushButton("导出CSV")
        b_csv.clicked.connect(self._export_csv)
        b_save = QPushButton("存配方")
        b_save.clicked.connect(self._save_recipe)
        b_load = QPushButton("取配方")
        b_load.clicked.connect(self._load_recipe)
        b_dxf = QPushButton("导入DXF")
        b_dxf.clicked.connect(self._import_dxf)
        b_dxf_clr = QPushButton("清除DXF")
        b_dxf_clr.clicked.connect(self._clear_dxf)

        for idx, btn in enumerate([self.btn_open_img, b_csv, b_save, b_load, b_dxf, b_dxf_clr]):
            btn.setObjectName("toolBtn")
            tb_grid.addWidget(btn, idx // 2, idx % 2)
        tools_lay.addWidget(toolbox_grp)

        self.left_tabs = QTabWidget()

        # Tab 0: 光学与标定控制
        opt_tab = QWidget()
        opt_lay = QVBoxLayout(opt_tab)
        opt_lay.setContentsMargins(6, 6, 6, 6)
        opt_lay.setSpacing(5)

        row_sc = QHBoxLayout()
        row_sc.setSpacing(4)
        row_sc.addWidget(QLabel("当量(mm/px):"))
        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.0001, 2.0)
        self.spin_scale.setDecimals(5)
        self.spin_scale.setSingleStep(0.001)
        self.spin_scale.setValue(0.05000)
        self.spin_scale.setMinimumWidth(86)
        self.spin_scale.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_scale.valueChanged.connect(self._on_manual_scale_changed)
        row_sc.addWidget(self.spin_scale)
        opt_lay.addLayout(row_sc)

        row_sq = QHBoxLayout()
        row_sq.setSpacing(4)
        row_sq.addWidget(QLabel("棋盘格(mm):"))
        self.spin_calib_sq = QDoubleSpinBox()
        self.spin_calib_sq.setRange(0.05, 100.0)
        self.spin_calib_sq.setDecimals(3)
        self.spin_calib_sq.setSingleStep(0.5)
        self.spin_calib_sq.setValue(self._calib_sq_mm)
        self.spin_calib_sq.setSuffix(" mm")
        self.spin_calib_sq.setMinimumWidth(86)
        self.spin_calib_sq.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_calib_sq.setToolTip("标定板单个黑色/白色方格的实际物理边长 (mm)")
        self.spin_calib_sq.valueChanged.connect(self._on_calib_sq_changed)
        row_sq.addWidget(self.spin_calib_sq)
        opt_lay.addLayout(row_sq)

        self.chk_dark = QCheckBox("背光模式 (暗件/亮背景)")
        self.chk_dark.setChecked(True)
        self.chk_dark.stateChanged.connect(self._sync_params)
        opt_lay.addWidget(self.chk_dark)

        row_chk = QHBoxLayout()
        self.chk_crosshair = QCheckBox("十字准线")
        self.chk_crosshair.setChecked(True)
        self.chk_crosshair.stateChanged.connect(lambda: (self._push_snapshot(), self._run_flash_measure(is_live=False)))
        self.chk_canvas_dims = QCheckBox("画布标注")
        self.chk_canvas_dims.setChecked(True)
        self.chk_canvas_dims.stateChanged.connect(self._on_toggle_cad_dims)
        row_chk.addWidget(self.chk_crosshair)
        row_chk.addWidget(self.chk_canvas_dims)
        opt_lay.addLayout(row_chk)

        self.chk_realtime_calib = QCheckBox("实时棋盘格(2mm)")
        self.chk_realtime_calib.stateChanged.connect(self._on_realtime_calib_toggled)
        self.chk_undistort = QCheckBox("镜头去畸变")
        self.chk_undistort.setEnabled(False)
        self.chk_undistort.stateChanged.connect(self._sync_params)
        opt_lay.addWidget(self.chk_undistort)

        row_th = QHBoxLayout()
        row_th.setSpacing(4)
        self.chk_manual_thresh = QCheckBox("去阴影阈值")
        self.chk_manual_thresh.stateChanged.connect(self._sync_params)
        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(15, 235)
        self.slider_thresh.setValue(120)
        self.slider_thresh.setMinimumWidth(48)
        self.slider_thresh.valueChanged.connect(self._on_thresh_slider_changed)
        self.lbl_thresh = QLabel("120")
        self.lbl_thresh.setFixedWidth(26)
        row_th.addWidget(self.chk_manual_thresh)
        row_th.addWidget(self.slider_thresh, 1)
        row_th.addWidget(self.lbl_thresh)
        opt_lay.addLayout(row_th)

        row_bg = QHBoxLayout()
        self.chk_bg_clean = QCheckBox("去划痕背景")
        self.chk_bg_clean.setEnabled(False)
        self.chk_bg_clean.stateChanged.connect(lambda: (self._push_snapshot(), self._run_flash_measure(is_live=False)))
        self.btn_capture_bg = QPushButton("采集空载背景")
        self.btn_capture_bg.clicked.connect(self._capture_bg_reference)
        row_bg.addWidget(self.chk_bg_clean)
        row_bg.addWidget(self.btn_capture_bg)
        opt_lay.addLayout(row_bg)

        row_roi = QHBoxLayout()
        self.chk_center_crop = QCheckBox("去黑角ROI")
        self.chk_center_crop.setToolTip("裁剪传感器中心有效矩形区，去除 2/3\" 镜头在 1\" 靶面上的四个黑角")
        self.chk_center_crop.stateChanged.connect(self._on_center_crop_changed)
        self.spin_center_crop = QSpinBox()
        self.spin_center_crop.setRange(50, 98)
        self.spin_center_crop.setSingleStep(2)
        self.spin_center_crop.setValue(72)
        self.spin_center_crop.setSuffix(" %")
        self.spin_center_crop.setToolTip("中心保留比例（2/3\" 镜头配 1\" 相机推荐 70%~76%）")
        self.spin_center_crop.valueChanged.connect(self._on_center_crop_changed)
        row_roi.addWidget(self.chk_center_crop)
        row_roi.addWidget(self.spin_center_crop)
        opt_lay.addLayout(row_roi)
        opt_lay.addStretch(1)
        self.left_tabs.addTab(opt_tab, "光学")

        # Tab 1: 标定引导
        guide_tab = QWidget()
        guide_lay = QVBoxLayout(guide_tab)
        guide_lay.setContentsMargins(8, 8, 8, 8)
        guide_lay.setSpacing(6)

        self.btn_multi_calib = QPushButton("📐 多角度标定 (12张)")
        self.btn_multi_calib.setObjectName("primaryBtn")
        self.btn_multi_calib.clicked.connect(self._start_multi_angle_calib)
        guide_lay.addWidget(self.btn_multi_calib)

        self.lbl_calib_guide = QLabel("未完成物理标定：请执行棋盘格或 12 角度内参+Homography标定。")
        self.lbl_calib_guide.setWordWrap(True)
        self.lbl_calib_guide.setStyleSheet("color: #fbbf24; font-size: 11px;")
        guide_lay.addWidget(self.lbl_calib_guide)

        row_mcalib = QHBoxLayout()
        self.btn_capture_angle = QPushButton("📸 采集角度")
        self.btn_capture_angle.setObjectName("flashBtn")
        self.btn_capture_angle.clicked.connect(self._capture_calib_angle)
        self.btn_capture_angle.hide()
        self.btn_cancel_calib = QPushButton("取消")
        self.btn_cancel_calib.clicked.connect(self._cancel_multi_angle_calib)
        self.btn_cancel_calib.hide()
        row_mcalib.addWidget(self.btn_capture_angle)
        row_mcalib.addWidget(self.btn_cancel_calib)
        guide_lay.addLayout(row_mcalib)

        self.btn_2d_lut_calib = self.btn_calib_chess
        guide_lay.addWidget(self.btn_calib_chess)
        guide_lay.addWidget(self.chk_realtime_calib)

        off_grid = QGridLayout()
        off_grid.setContentsMargins(0, 4, 0, 0)
        off_grid.setSpacing(4)
        off_grid.addWidget(QLabel("外径/外宽偏置:"), 0, 0)
        self.spin_outer_offset_um = QDoubleSpinBox()
        self.spin_outer_offset_um.setRange(-250.0, 250.0)
        self.spin_outer_offset_um.setDecimals(1)
        self.spin_outer_offset_um.setSingleStep(0.5)
        self.spin_outer_offset_um.setValue(0.0)
        self.spin_outer_offset_um.setSuffix(" µm")
        self.spin_outer_offset_um.setToolTip("光学外边缘偏置补偿（标准件真值 - 光学裸测值，正值加大外径/外宽）")
        self.spin_outer_offset_um.valueChanged.connect(self._on_edge_offset_changed)
        off_grid.addWidget(self.spin_outer_offset_um, 0, 1)

        off_grid.addWidget(QLabel("内孔直径偏置:"), 1, 0)
        self.spin_inner_offset_um = QDoubleSpinBox()
        self.spin_inner_offset_um.setRange(-250.0, 250.0)
        self.spin_inner_offset_um.setDecimals(1)
        self.spin_inner_offset_um.setSingleStep(0.5)
        self.spin_inner_offset_um.setValue(0.0)
        self.spin_inner_offset_um.setSuffix(" µm")
        self.spin_inner_offset_um.setToolTip("光学内孔边缘偏置补偿（塞规/环规真值 - 光学裸测值，正值加大内孔直径）")
        self.spin_inner_offset_um.valueChanged.connect(self._on_edge_offset_changed)
        off_grid.addWidget(self.spin_inner_offset_um, 1, 1)
        guide_lay.addLayout(off_grid)

        self.btn_gauge_offset_calib = QPushButton("🎯 标准件一键反算偏置")
        self.btn_gauge_offset_calib.setToolTip("放入千分尺/环规已知真值的标准件，自动反算并保存当前倍率通道的内外径光学偏置")
        self.btn_gauge_offset_calib.clicked.connect(self._calibrate_edge_offset_by_gauge)
        guide_lay.addWidget(self.btn_gauge_offset_calib)

        guide_lay.addStretch(1)
        self.left_tabs.addTab(guide_tab, "标定")

        # Tab 2: AI 与 NG 配置
        ai_tab = QWidget()
        ai_lay = QGridLayout(ai_tab)
        ai_lay.setContentsMargins(6, 6, 6, 6)
        ai_lay.setSpacing(5)

        ai_lay.addWidget(QLabel("AI模型版本:"), 0, 0)
        self.combo_yolo_model = QComboBox()
        self.combo_yolo_model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_yolo_model.setMinimumContentsLength(8)
        self._refresh_yolo_model_list()
        self.combo_yolo_model.currentIndexChanged.connect(self._on_yolo_model_changed)
        ai_lay.addWidget(self.combo_yolo_model, 0, 1)

        ai_lay.addWidget(QLabel("检测模式:"), 1, 0)
        self.combo_mode = QComboBox()
        self.combo_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_mode.setMinimumContentsLength(8)
        self.combo_mode.addItems(["仅亚像素尺寸闪测", "仅 AI 缺陷/目标检测", "融合: 尺寸闪测 + AI"])
        self.combo_mode.currentIndexChanged.connect(self._on_detect_mode_changed)
        ai_lay.addWidget(self.combo_mode, 1, 1)

        ai_lay.addWidget(QLabel("置信度/尺寸:"), 2, 0)
        row_yc = QHBoxLayout()
        row_yc.setSpacing(4)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.35)
        self.spin_conf.setMinimumWidth(54)
        self.spin_conf.valueChanged.connect(self._push_snapshot)
        self.combo_imgsz = QComboBox()
        self.combo_imgsz.addItems(["640", "1280"])
        self.combo_imgsz.setMinimumWidth(54)
        self.combo_imgsz.currentIndexChanged.connect(self._push_snapshot)
        row_yc.addWidget(self.spin_conf)
        row_yc.addWidget(self.combo_imgsz)
        ai_lay.addLayout(row_yc, 2, 1)

        row_yw = QHBoxLayout()
        row_yw.setSpacing(4)
        self.lbl_yolo_status = QLabel("模型: 未加载")
        self.lbl_yolo_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.btn_load_yolo = QPushButton("选权重(.pt)")
        self.btn_load_yolo.clicked.connect(self._choose_yolo_weights)
        row_yw.addWidget(self.lbl_yolo_status, 1)
        row_yw.addWidget(self.btn_load_yolo)
        ai_lay.addLayout(row_yw, 3, 0, 1, 2)

        ai_lay.addWidget(QLabel("NG专项分析:"), 4, 0)
        self.combo_ng_mode = QComboBox()
        self.combo_ng_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ng_mode.setMinimumContentsLength(8)
        self.combo_ng_mode.addItem("关闭专项分析", None)
        self.combo_ng_mode.addItem("线段尺寸 + NG判定", "line")
        self.combo_ng_mode.addItem("长度尺寸 + NG判定", "length")
        self.combo_ng_mode.addItem("Mask 轮廓分析 + NG判定", "mask")
        self.combo_ng_mode.currentIndexChanged.connect(lambda: (self._push_snapshot(), self._run_flash_measure(is_live=False)))
        ai_lay.addWidget(self.combo_ng_mode, 4, 1)

        ai_lay.addWidget(QLabel("NG标准 / ±:"), 5, 0)
        row_ng = QHBoxLayout()
        row_ng.setSpacing(4)
        self.spin_ng_nominal = QDoubleSpinBox()
        self.spin_ng_nominal.setRange(0.1, 500.0)
        self.spin_ng_nominal.setValue(14.0)
        self.spin_ng_nominal.setMinimumWidth(54)
        self.spin_ng_nominal.valueChanged.connect(self._sync_params)
        self.spin_ng_tol = QDoubleSpinBox()
        self.spin_ng_tol.setRange(0.01, 50.0)
        self.spin_ng_tol.setValue(0.50)
        self.spin_ng_tol.setMinimumWidth(54)
        self.spin_ng_tol.valueChanged.connect(self._sync_params)
        row_ng.addWidget(self.spin_ng_nominal)
        row_ng.addWidget(self.spin_ng_tol)
        ai_lay.addLayout(row_ng, 5, 1)
        ai_lay.setRowStretch(6, 1)
        self.left_tabs.addTab(ai_tab, "AI/NG")

        # Tab 3: V3.0 交互式卡尺工具
        cal_tab = QWidget()
        cal_lay = QGridLayout(cal_tab)
        cal_lay.setContentsMargins(6, 6, 6, 6)
        cal_lay.setSpacing(5)

        self.btn_add_line_cal = QPushButton("+ 直线卡尺")
        self.btn_add_line_cal.clicked.connect(lambda: self.add_caliper(CaliperType.LINE.value))
        self.btn_add_arc_cal = QPushButton("+ 圆弧卡尺")
        self.btn_add_arc_cal.clicked.connect(lambda: self.add_caliper(CaliperType.ARC.value))
        self.btn_add_circle_cal = QPushButton("+ 整圆卡尺")
        self.btn_add_circle_cal.clicked.connect(lambda: self.add_caliper(CaliperType.CIRCLE.value))
        self.btn_clear_calipers = QPushButton("清除卡尺")
        self.btn_clear_calipers.clicked.connect(self.clear_calipers)
        cal_lay.addWidget(self.btn_add_line_cal, 0, 0)
        cal_lay.addWidget(self.btn_add_arc_cal, 0, 1)
        cal_lay.addWidget(self.btn_add_circle_cal, 1, 0)
        cal_lay.addWidget(self.btn_clear_calipers, 1, 1)

        cal_lay.addWidget(QLabel("极性过滤:"), 2, 0)
        self.combo_cal_polarity = QComboBox()
        self.combo_cal_polarity.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_cal_polarity.setMinimumContentsLength(8)
        self.combo_cal_polarity.addItem("任意边缘 (ALL)", EdgePolarity.ALL_EDGES.value)
        self.combo_cal_polarity.addItem("暗→亮 (D→L)", EdgePolarity.DARK_TO_LIGHT.value)
        self.combo_cal_polarity.addItem("亮→暗 (L→D)", EdgePolarity.LIGHT_TO_DARK.value)
        self.combo_cal_polarity.currentIndexChanged.connect(self._on_caliper_param_changed)
        cal_lay.addWidget(self.combo_cal_polarity, 2, 1)

        cal_lay.addWidget(QLabel("边缘筛选:"), 3, 0)
        self.combo_cal_selection = QComboBox()
        self.combo_cal_selection.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_cal_selection.setMinimumContentsLength(8)
        self.combo_cal_selection.addItem("最强梯度 (STRONGEST)", EdgeSelection.STRONGEST.value)
        self.combo_cal_selection.addItem("首边缘 (FIRST)", EdgeSelection.FIRST.value)
        self.combo_cal_selection.addItem("末边缘 (LAST)", EdgeSelection.LAST.value)
        self.combo_cal_selection.currentIndexChanged.connect(self._on_caliper_param_changed)
        cal_lay.addWidget(self.combo_cal_selection, 3, 1)

        cal_lay.addWidget(QLabel("采样线/阈值:"), 4, 0)
        row_cp = QHBoxLayout()
        row_cp.setSpacing(4)
        self.spin_cal_rays = QSpinBox()
        self.spin_cal_rays.setRange(10, 100)
        self.spin_cal_rays.setValue(30)
        self.spin_cal_rays.setMinimumWidth(50)
        self.spin_cal_rays.valueChanged.connect(self._on_caliper_param_changed)
        self.spin_cal_thresh = QDoubleSpinBox()
        self.spin_cal_thresh.setRange(1.0, 120.0)
        self.spin_cal_thresh.setValue(12.0)
        self.spin_cal_thresh.setMinimumWidth(54)
        self.spin_cal_thresh.valueChanged.connect(self._on_caliper_param_changed)
        row_cp.addWidget(self.spin_cal_rays)
        row_cp.addWidget(self.spin_cal_thresh)
        cal_lay.addLayout(row_cp, 4, 1)

        self.chk_cal_inward = QCheckBox("径向由外向内扫描")
        self.chk_cal_inward.stateChanged.connect(self._on_caliper_param_changed)
        cal_lay.addWidget(self.chk_cal_inward, 5, 0, 1, 2)

        cal_lay.addWidget(QLabel("旋转角度(°):"), 6, 0)
        self.spin_cal_angle = QDoubleSpinBox()
        self.spin_cal_angle.setRange(0.0, 360.0)
        self.spin_cal_angle.setDecimals(1)
        self.spin_cal_angle.setSingleStep(5.0)
        self.spin_cal_angle.setWrapping(True)
        self.spin_cal_angle.setSuffix("°")
        self.spin_cal_angle.setMinimumWidth(68)
        self.spin_cal_angle.valueChanged.connect(self._on_caliper_geom_changed)
        cal_lay.addWidget(self.spin_cal_angle, 6, 1)

        cal_lay.addWidget(QLabel("长/内径(mm):"), 7, 0)
        row_cd = QHBoxLayout()
        row_cd.setSpacing(4)
        self.spin_cal_dim1 = QDoubleSpinBox()
        self.spin_cal_dim1.setRange(0.1, 200.0)
        self.spin_cal_dim1.setDecimals(2)
        self.spin_cal_dim1.setSingleStep(0.5)
        self.spin_cal_dim1.setValue(6.0)
        self.spin_cal_dim1.setMinimumWidth(54)
        self.spin_cal_dim1.setToolTip("直线卡尺: 测量长度(mm) | 圆弧/整圆卡尺: 内半径(mm)")
        self.spin_cal_dim1.valueChanged.connect(self._on_caliper_geom_changed)
        self.spin_cal_dim2 = QDoubleSpinBox()
        self.spin_cal_dim2.setRange(0.2, 200.0)
        self.spin_cal_dim2.setDecimals(2)
        self.spin_cal_dim2.setSingleStep(0.5)
        self.spin_cal_dim2.setValue(2.5)
        self.spin_cal_dim2.setMinimumWidth(54)
        self.spin_cal_dim2.setToolTip("直线卡尺: 搜索带宽(mm) | 圆弧/整圆卡尺: 外半径(mm)")
        self.spin_cal_dim2.valueChanged.connect(self._on_caliper_geom_changed)
        row_cd.addWidget(self.spin_cal_dim1)
        row_cd.addWidget(self.spin_cal_dim2)
        cal_lay.addLayout(row_cd, 7, 1)

        cal_lay.addWidget(QLabel("扇形张角(°):"), 8, 0)
        self.spin_cal_arc_span = QDoubleSpinBox()
        self.spin_cal_arc_span.setRange(15.0, 360.0)
        self.spin_cal_arc_span.setDecimals(1)
        self.spin_cal_arc_span.setSingleStep(10.0)
        self.spin_cal_arc_span.setValue(120.0)
        self.spin_cal_arc_span.setSuffix("°")
        self.spin_cal_arc_span.valueChanged.connect(self._on_caliper_geom_changed)
        cal_lay.addWidget(self.spin_cal_arc_span, 8, 1)

        cal_lay.setRowStretch(9, 1)
        self.left_tabs.addTab(cal_tab, "卡尺")

        # Tab 4: V3.0 虚拟几何构造
        virt_tab = QWidget()
        virt_lay = QGridLayout(virt_tab)
        virt_lay.setContentsMargins(6, 6, 6, 6)
        virt_lay.setSpacing(5)

        virt_lay.addWidget(QLabel("构造类型:"), 0, 0)
        self.combo_virt_type = QComboBox()
        self.combo_virt_type.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_virt_type.setMinimumContentsLength(8)
        self.combo_virt_type.addItem("两直线交点", VirtualConstructType.LINE_LINE_INTERSECTION.value)
        self.combo_virt_type.addItem("点到直线垂足/垂距", VirtualConstructType.POINT_TO_LINE_PROJECTION.value)
        self.combo_virt_type.addItem("两圆中心连线", VirtualConstructType.CIRCLE_CIRCLE_CENTERLINE.value)
        self.combo_virt_type.addItem("圆与直线/点切点", VirtualConstructType.CIRCLE_LINE_TANGENT.value)
        self.combo_virt_type.addItem("平行/相交线中心线", VirtualConstructType.LINE_BISECTOR.value)
        self.combo_virt_type.addItem("最大内切圆 (MIC)", VirtualConstructType.MIC_CIRCLE.value)
        self.combo_virt_type.addItem("最小外接圆 (MCC)", VirtualConstructType.MCC_CIRCLE.value)
        virt_lay.addWidget(self.combo_virt_type, 0, 1)

        virt_lay.addWidget(QLabel("父元素 1:"), 1, 0)
        self.combo_virt_p1 = QComboBox()
        virt_lay.addWidget(self.combo_virt_p1, 1, 1)

        virt_lay.addWidget(QLabel("父元素 2:"), 2, 0)
        self.combo_virt_p2 = QComboBox()
        virt_lay.addWidget(self.combo_virt_p2, 2, 1)

        virt_lay.addWidget(QLabel("解分支 (切点):"), 3, 0)
        self.combo_virt_sol = QComboBox()
        self.combo_virt_sol.addItem("近侧 / 解 0", 0)
        self.combo_virt_sol.addItem("远侧 / 解 1", 1)
        virt_lay.addWidget(self.combo_virt_sol, 3, 1)

        self.btn_add_virtual = QPushButton("+ 构造虚拟元素")
        self.btn_add_virtual.setObjectName("primaryBtn")
        self.btn_add_virtual.clicked.connect(self._on_add_virtual_clicked)
        self.btn_clear_virtual = QPushButton("清除虚拟元素")
        self.btn_clear_virtual.clicked.connect(self.clear_virtual_features)
        virt_lay.addWidget(self.btn_add_virtual, 4, 0)
        virt_lay.addWidget(self.btn_clear_virtual, 4, 1)
        virt_lay.setRowStretch(5, 1)
        self.left_tabs.addTab(virt_tab, "构造")

        tools_lay.addWidget(self.left_tabs, stretch=1)
        self.tools_scroll = QScrollArea()
        self.tools_scroll.setWidgetResizable(True)
        self.tools_scroll.setFrameShape(QFrame.NoFrame)
        self.tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tools_scroll.setWidget(tools_container)
        self.dock_tools.setWidget(self.tools_scroll)
        self.dock_tools.setMinimumWidth(250)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_tools)

        # ==================== 右侧可配置面板：测量结果与判定 ====================
        self.dock_results = QDockWidget("测量结果与判定", self)
        self.dock_results.setObjectName("dock_results")
        self.dock_results.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        res_panel = QWidget()
        rp_lay = QVBoxLayout(res_panel)
        rp_lay.setContentsMargins(6, 6, 6, 6)
        rp_lay.setSpacing(6)

        # 醒目判定卡片 + 主尺寸大字读数
        self.verdict_card = QFrame()
        self.verdict_card.setObjectName("verdictCard")
        self.verdict_card.setStyleSheet(
            "QFrame#verdictCard { background-color: #202731; border: 1px solid #323d4d; border-radius: 6px; }"
        )
        vc_lay = QVBoxLayout(self.verdict_card)
        vc_lay.setContentsMargins(12, 8, 12, 8)
        vc_lay.setSpacing(2)

        vc_top = QHBoxLayout()
        self.lbl_big_verdict = QLabel("待检测")
        self.lbl_big_verdict.setStyleSheet(
            "color: #94a3b8; font-size: 24px; font-weight: bold; background: transparent;"
        )
        self.lbl_verdict_sub = QLabel("当前工件判定")
        self.lbl_verdict_sub.setStyleSheet("color: #94a3b8; font-size: 11px; background: transparent;")
        self.lbl_verdict_sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_verdict_sub.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        vc_top.addWidget(self.lbl_big_verdict)
        vc_top.addWidget(self.lbl_verdict_sub, 1)
        vc_lay.addLayout(vc_top)

        self.lbl_hero_dims = QLabel("等待触发或一键闪测...")
        self.lbl_hero_dims.setWordWrap(True)
        self.lbl_hero_dims.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_hero_dims.setStyleSheet(
            "color: #e2e8f0; font-family: Consolas, 'Microsoft YaHei'; font-size: 13px; "
            "font-weight: bold; background: transparent; padding-top: 2px;"
        )
        vc_lay.addWidget(self.lbl_hero_dims)
        rp_lay.addWidget(self.verdict_card)

        self.right_top_tabs = QTabWidget()

        # Tab 0: 测量元素表 (保持 9 列结构与 col 6 = "判定")
        res_tab = QWidget()
        res_lay = QVBoxLayout(res_tab)
        res_lay.setContentsMargins(4, 4, 4, 4)
        self.table = QTableWidget(0, 9)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(["#", "测量项", "实测", "标准", "上下限", "偏差", "判定", "类型", "拟合方式"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        for col, width in enumerate((30, 142, 78, 56, 86, 56, 70, 62, 82)):
            self.table.setColumnWidth(col, width)
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(self._on_result_row_clicked)
        res_lay.addWidget(self.table)
        self.right_top_tabs.addTab(res_tab, "测量元素")

        # Tab 1: 工件任务列表
        task_tab = QWidget()
        task_lay = QVBoxLayout(task_tab)
        task_lay.setContentsMargins(4, 4, 4, 4)
        self.task_table = QTableWidget(0, 3)
        self.task_table.setAlternatingRowColors(True)
        self.task_table.setHorizontalHeaderLabels(["标号", "基元/形状", "主尺寸/状态"])
        self.task_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.task_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.task_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.task_table.verticalHeader().setVisible(False)
        self.task_table.cellClicked.connect(self._on_task_row_clicked)
        task_lay.addWidget(self.task_table)
        self.right_top_tabs.addTab(task_tab, "工件")

        # Tab 2: 主工件放大视图
        self.zoom_label = ZoomableImageWidget("主工件放大视图")
        self.zoom_label.setStyleSheet("background-color: #101318; color: #94a3b8;")
        self.right_top_tabs.addTab(self.zoom_label, "放大")

        # Tab 3: 配方与公差配置 (包裹于无边框滚动区，避免撑宽/撑高右侧栏)
        set_tab = QWidget()
        set_lay = QVBoxLayout(set_tab)
        set_lay.setContentsMargins(6, 6, 6, 6)
        set_lay.setSpacing(5)
        top_set = QHBoxLayout()
        top_set.addWidget(QLabel("最小面积(px):"))
        self.spin_area = QSpinBox()
        self.spin_area.setRange(100, 100000)
        self.spin_area.setValue(1500)
        self.spin_area.valueChanged.connect(self._sync_params)
        top_set.addWidget(self.spin_area)
        self.chk_tolerance = QCheckBox("启用公差判定(OK/NG)")
        self.chk_tolerance.setChecked(False)
        self.chk_tolerance.stateChanged.connect(lambda: (self._sync_params(), self._run_flash_measure(is_live=False) if not self.chk_realtime.isChecked() else None))
        top_set.addWidget(self.chk_tolerance)
        set_lay.addLayout(top_set)

        self.chk_cad_phys = QCheckBox("CAD 绘图区启用物理坐标 (mm)")
        self.chk_cad_phys.setChecked(True)
        self.chk_cad_phys.stateChanged.connect(lambda: self._update_cad_view())
        set_lay.addWidget(self.chk_cad_phys)

        tol_hdr = QHBoxLayout()
        tol_hdr.addWidget(QLabel("尺寸公差配置 (mm):"))
        self.btn_set_nominal_from_meas = QPushButton("从当前实测设为标准")
        self.btn_set_nominal_from_meas.clicked.connect(self._set_nominals_from_last_results)
        tol_hdr.addStretch()
        tol_hdr.addWidget(self.btn_set_nominal_from_meas)
        set_lay.addLayout(tol_hdr)

        self.tol_table = QTableWidget(0, 7)
        self.tol_table.setAlternatingRowColors(True)
        self.tol_table.setHorizontalHeaderLabels(["要素", "标准值", "上偏差(+)", "下偏差(-)", "LSL", "USL", "角色"])
        th = self.tol_table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, 7):
            th.setSectionResizeMode(col, QHeaderView.Stretch)
        self.tol_table.verticalHeader().setVisible(False)
        self.tol_table.setMinimumHeight(130)
        self.tol_table.itemChanged.connect(self._on_tol_table_edited)
        set_lay.addWidget(self.tol_table)
        self._refresh_tolerance_table()

        # V3.0 阶段三：基准系 Datum A/B 与 GD&T 公差配置 (紧凑 2 列布局，避免撑宽右侧面板)
        gdt_grp = QGroupBox("GD&T 形状与基准公差 (mm)")
        gdt_lay = QGridLayout(gdt_grp)
        gdt_lay.setContentsMargins(6, 8, 6, 6)
        gdt_lay.setSpacing(4)

        gdt_lay.addWidget(QLabel("基准 A / B:"), 0, 0)
        row_datum = QHBoxLayout()
        self.combo_datum_a = QComboBox()
        self.combo_datum_a.currentIndexChanged.connect(self._on_datum_changed)
        self.combo_datum_b = QComboBox()
        self.combo_datum_b.currentIndexChanged.connect(self._on_datum_changed)
        row_datum.addWidget(self.combo_datum_a)
        row_datum.addWidget(self.combo_datum_b)
        gdt_lay.addLayout(row_datum, 0, 1)

        gdt_lay.addWidget(QLabel("GD&T 指标:"), 1, 0)
        self.combo_gdt_metric = QComboBox()
        self.combo_gdt_metric.addItem("直线度 (无基准)", GDTMetricType.STRAIGHTNESS.value)
        self.combo_gdt_metric.addItem("圆度 (无基准)", GDTMetricType.CIRCULARITY.value)
        self.combo_gdt_metric.addItem("线轮廓度 (偏差带)", GDTMetricType.PROFILE_OF_LINE.value)
        self.combo_gdt_metric.addItem("平行度 (相对A)", GDTMetricType.PARALLELISM.value)
        self.combo_gdt_metric.addItem("垂直度 (A垂向带宽)", GDTMetricType.PERPENDICULARITY.value)
        self.combo_gdt_metric.addItem("倾斜度 (相对A角度)", GDTMetricType.ANGULARITY.value)
        self.combo_gdt_metric.addItem("对称度 (相对A)", GDTMetricType.SYMMETRY.value)
        self.combo_gdt_metric.addItem("位置度 (基准系TP)", GDTMetricType.TRUE_POSITION.value)
        gdt_lay.addWidget(self.combo_gdt_metric, 1, 1)

        gdt_lay.addWidget(QLabel("被测要素:"), 2, 0)
        self.combo_gdt_target = QComboBox()
        gdt_lay.addWidget(self.combo_gdt_target, 2, 1)

        gdt_lay.addWidget(QLabel("公差上限(mm):"), 3, 0)
        self.spin_gdt_tol = QDoubleSpinBox()
        self.spin_gdt_tol.setRange(0.001, 50.0)
        self.spin_gdt_tol.setDecimals(3)
        self.spin_gdt_tol.setValue(0.050)
        gdt_lay.addWidget(self.spin_gdt_tol, 3, 1)

        gdt_lay.addWidget(QLabel("理论X/Y/角:"), 4, 0)
        row_gdt_nom = QHBoxLayout()
        row_gdt_nom.setSpacing(3)
        self.spin_gdt_x0 = QDoubleSpinBox()
        self.spin_gdt_x0.setRange(-500.0, 500.0)
        self.spin_gdt_x0.setDecimals(3)
        self.spin_gdt_x0.setMinimumWidth(52)
        self.spin_gdt_x0.setToolTip("位置度理论 X0 (mm)")
        self.spin_gdt_y0 = QDoubleSpinBox()
        self.spin_gdt_y0.setRange(-500.0, 500.0)
        self.spin_gdt_y0.setDecimals(3)
        self.spin_gdt_y0.setMinimumWidth(52)
        self.spin_gdt_y0.setToolTip("位置度理论 Y0 (mm)")
        self.spin_gdt_ang = QDoubleSpinBox()
        self.spin_gdt_ang.setRange(0.0, 180.0)
        self.spin_gdt_ang.setDecimals(1)
        self.spin_gdt_ang.setValue(45.0)
        self.spin_gdt_ang.setMinimumWidth(48)
        self.spin_gdt_ang.setToolTip("倾斜度理论角 (deg)")
        row_gdt_nom.addWidget(self.spin_gdt_x0)
        row_gdt_nom.addWidget(self.spin_gdt_y0)
        row_gdt_nom.addWidget(self.spin_gdt_ang)
        gdt_lay.addLayout(row_gdt_nom, 4, 1)

        row_gdt_btn = QHBoxLayout()
        self.btn_add_gdt = QPushButton("+ 添加 GD&T")
        self.btn_add_gdt.setObjectName("primaryBtn")
        self.btn_add_gdt.clicked.connect(self._on_add_gdt_clicked)
        self.btn_clear_gdt = QPushButton("清除 GD&T")
        self.btn_clear_gdt.clicked.connect(self.clear_gdt_specs)
        row_gdt_btn.addWidget(self.btn_add_gdt)
        row_gdt_btn.addWidget(self.btn_clear_gdt)
        gdt_lay.addLayout(row_gdt_btn, 5, 0, 1, 2)
        set_lay.addWidget(gdt_grp)

        set_scroll = QScrollArea()
        set_scroll.setWidgetResizable(True)
        set_scroll.setFrameShape(QFrame.NoFrame)
        set_scroll.setWidget(set_tab)
        self.right_top_tabs.addTab(set_scroll, "配方公差")

        # Tab 4: 对象属性与终端读数
        prop_tab = QWidget()
        prop_lay = QVBoxLayout(prop_tab)
        prop_lay.setContentsMargins(6, 6, 6, 6)
        prop_lay.setSpacing(6)
        self.lbl_summary = QLabel("工件: 0 | OK: 0 | NG: 0 | 耗时: -- ms")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet("font-weight: bold; color: #38bdf8;")
        prop_lay.addWidget(self.lbl_summary)

        self.lbl_prop_detail = QLabel("暂无对象属性")
        self.lbl_prop_detail.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_prop_detail.setWordWrap(True)
        self.lbl_prop_detail.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        prop_lay.addWidget(self.lbl_prop_detail)

        self.lbl_live_dims = QLabel("等待检测...")
        self.lbl_live_dims.setMinimumHeight(110)
        self.lbl_live_dims.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_live_dims.setStyleSheet(
            "background-color: #0d1117; color: #4ade80; font-family: Consolas, 'Microsoft YaHei'; "
            "font-size: 12px; font-weight: bold; border: 1px solid #2d3748; border-radius: 4px; padding: 6px;"
        )
        prop_lay.addWidget(self.lbl_live_dims, stretch=1)
        self.right_top_tabs.addTab(prop_tab, "属性")

        rp_lay.addWidget(self.right_top_tabs, stretch=1)
        self.dock_results.setWidget(res_panel)
        self.dock_results.setMinimumWidth(290)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock_results)

        # ==================== 底部可配置面板：检测记录与统计分析 ====================
        self.dock_bottom = QDockWidget("检测记录与统计分析", self)
        self.dock_bottom.setObjectName("dock_bottom")
        self.dock_bottom.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        self.bottom_tabs = QTabWidget()

        hist_tab = QWidget()
        hist_lay = QVBoxLayout(hist_tab)
        hist_lay.setContentsMargins(4, 4, 4, 4)
        hist_top = QHBoxLayout()
        hist_top.addWidget(QLabel("双击行回看归档图像与追溯信息:"))
        b_hist_ref = QPushButton("刷新")
        b_hist_ref.clicked.connect(self._refresh_history_table)
        hist_top.addStretch()
        hist_top.addWidget(b_hist_ref)
        hist_lay.addLayout(hist_top)
        self.history_table = QTableWidget(0, 6)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setHorizontalHeaderLabels(["任务#", "时间", "判定", "配方", "算法", "归档图像"])
        hh = self.history_table.horizontalHeader()
        for col in range(6):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents if col in (0, 2, 4) else QHeaderView.Stretch)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.cellDoubleClicked.connect(self._on_history_row_double_clicked)
        hist_lay.addWidget(self.history_table)
        self.bottom_tabs.addTab(hist_tab, "历史追溯")

        self.spc_widget = SPCTrendWidget()
        spc_scroll = QScrollArea()
        spc_scroll.setWidgetResizable(True)
        spc_scroll.setFrameShape(QFrame.NoFrame)
        spc_scroll.setWidget(self.spc_widget)
        self.bottom_tabs.addTab(spc_scroll, "SPC统计")

        rep_tab = QWidget()
        rep_lay = QVBoxLayout(rep_tab)
        rep_lay.setContentsMargins(6, 6, 6, 6)
        rep_ctrl = QHBoxLayout()
        rep_ctrl.addWidget(QLabel("次数 N:"))
        self.spin_repeat_n = QSpinBox()
        self.spin_repeat_n.setRange(2, 200)
        self.spin_repeat_n.setValue(10)
        rep_ctrl.addWidget(self.spin_repeat_n)
        self.btn_repeat_run = QPushButton("▶ 重复性测试")
        self.btn_repeat_run.clicked.connect(self._start_repeatability_test)
        self.btn_repeat_stop = QPushButton("⏹ 停止")
        self.btn_repeat_stop.setEnabled(False)
        self.btn_repeat_stop.clicked.connect(lambda: self._stop_repeatability_test(cancelled=True))
        rep_ctrl.addWidget(self.btn_repeat_run)
        rep_ctrl.addWidget(self.btn_repeat_stop)
        rep_ctrl.addStretch(1)
        rep_lay.addLayout(rep_ctrl)
        self.lbl_repeat_report = QLabel("点击【▶ 重复性测试】连续触发 N 次，自动统计均值 / 极差 / 标准差")
        self.lbl_repeat_report.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_repeat_report.setWordWrap(True)
        self.lbl_repeat_report.setStyleSheet("font-family: Consolas, 'Microsoft YaHei'; font-size: 11px; color: #cbd5e1;")
        rep_lay.addWidget(self.lbl_repeat_report)
        self.bottom_tabs.addTab(rep_tab, "重复性统计")

        self.dock_bottom.setWidget(self.bottom_tabs)
        self.dock_bottom.setMinimumHeight(100)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_bottom)

        # 视图菜单：可配置面板与工具栏开关 + 布局复位
        self.menu_view.addAction(self.dock_tools.toggleViewAction())
        self.menu_view.addAction(self.dock_results.toggleViewAction())
        self.menu_view.addAction(self.dock_bottom.toggleViewAction())
        self.menu_view.addSeparator()
        self.menu_view.addAction(self.tb_camera.toggleViewAction())
        self.menu_view.addAction(self.tb_imaging.toggleViewAction())
        self.menu_view.addSeparator()
        self.menu_view.addAction("切换深色 / 白色背景", self.toggle_ui_theme)
        self.menu_view.addAction("增大字号 (+1 px)", lambda: self.set_ui_font_size(self._ui_font_size + 1))
        self.menu_view.addAction("减小字号 (-1 px)", lambda: self.set_ui_font_size(self._ui_font_size - 1))
        self.menu_view.addSeparator()
        self.act_reset_layout = self.menu_view.addAction("恢复默认布局")
        self.act_reset_layout.triggered.connect(lambda _chk=False: self.reset_ui_layout())

        # 设置初始停靠比例（左侧栏根据当前字号与控件内容自动适配，避免裁切）
        left_w = self._fit_left_dock_to_content()
        self.resizeDocks([self.dock_tools, self.dock_results], [left_w, 340], Qt.Horizontal)
        self.resizeDocks([self.dock_bottom], [135], Qt.Vertical)

        # ==================== 完整状态栏 ====================
        self.lbl_status_calib = QLabel("标定: 未标定")
        self.lbl_status_calib.setStyleSheet("color: #fbbf24; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;")
        self.lbl_status_perf = QLabel("帧率: -- fps | 耗时: -- ms")
        self.lbl_status_perf.setStyleSheet("color: #94a3b8; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;")
        self.lbl_status_yield = QLabel("OK 0 / NG 0 | 共 0 项")
        self.lbl_status_yield.setStyleSheet("color: #4ade80; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;")
        self.lbl_cursor_coord = QLabel("视野画布: --")
        self.lbl_cursor_coord.setStyleSheet("color: #38bdf8; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;")

        self.statusBar().addPermanentWidget(self.lbl_status_calib)
        self.statusBar().addPermanentWidget(self.lbl_status_perf)
        self.statusBar().addPermanentWidget(self.lbl_status_yield)
        self.statusBar().addPermanentWidget(self.lbl_cursor_coord)
        self.statusBar().showMessage(f"就绪 | Slsspec Workstation v{VISPEC_VERSION}")

    def _switch_nav_section(self, section: str) -> None:
        """顶部导航切换对应功能面板与标签页。"""
        for key, btn in self.nav_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == section)
            btn.blockSignals(False)
        if section == "measure":
            self.dock_tools.show()
            self.dock_results.show()
            self.left_tabs.setCurrentIndex(0)
            self.right_top_tabs.setCurrentIndex(0)
        elif section == "recipe":
            self.dock_results.show()
            self.right_top_tabs.setCurrentIndex(3)
        elif section == "calib":
            self.dock_tools.show()
            self.left_tabs.setCurrentIndex(1)
        elif section == "stats":
            self.dock_bottom.show()
            self.bottom_tabs.setCurrentIndex(1)
        elif section == "settings":
            self.dock_tools.show()
            self.left_tabs.setCurrentIndex(2)

    def _fit_left_dock_to_content(self) -> int:
        """根据当前全局字号与左侧面板最小完整显示宽度自适应调整左侧停靠栏宽度，避免文字与控件被裁切。"""
        if not hasattr(self, "tools_container") or not hasattr(self, "dock_tools"):
            return 280
        self.tools_container.updateGeometry()
        if self.tools_container.layout() is not None:
            self.tools_container.layout().activate()
        min_content_w = self.tools_container.minimumSizeHint().width()
        tab_w = self.left_tabs.tabBar().sizeHint().width() + 20 if hasattr(self, "left_tabs") else 0
        # 预留滚动条与停靠框边距，保证所有标签页与控件完整显示且随字号自适应
        ideal_w = max(260, min(440, max(min_content_w, tab_w) + 18))
        self.dock_tools.setMinimumWidth(ideal_w)
        self.resizeDocks([self.dock_tools], [ideal_w], Qt.Horizontal)
        return ideal_w

    def _fit_window_to_screen(self) -> None:
        """按屏幕可用工作区（不含 Windows 任务栏）自适应窗口尺寸与居中位置。"""
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            # 预留标题栏与窗口边框余量，确保底部永不超出任务栏
            w = min(max(960, avail.width() - 24), 1400)
            h = min(max(600, avail.height() - 40), 820)
            self.resize(w, h)
            x = avail.x() + max(0, (avail.width() - w) // 2)
            y = avail.y() + max(0, (avail.height() - h) // 2)
            self.move(x, y)
        else:
            self.resize(1280, 740)

    def _apply_default_dock_proportions(self) -> None:
        """强制应用默认停靠栏尺寸与工作区分割比例（供启动与布局复位后的延迟布局周期使用）。"""
        if self.layout() is not None:
            self.layout().activate()
        left_w = self._fit_left_dock_to_content()
        right_w = max(340, self.dock_results.minimumSizeHint().width())
        self.resizeDocks([self.dock_tools], [left_w], Qt.Horizontal)
        self.resizeDocks([self.dock_results], [right_w], Qt.Horizontal)
        self.resizeDocks([self.dock_bottom], [135], Qt.Vertical)
        ws_w = max(400, self.workspace_splitter.width())
        self.workspace_splitter.setSizes([int(ws_w * 0.64), int(ws_w * 0.36)])
        self._apply_scaled_pixmap(smooth=True)

    def reset_ui_layout(self) -> None:
        """恢复所有可配置停靠面板、工具栏、默认字号(12px)、分割比例与工作区默认布局。"""
        if self._ui_font_size != 12:
            self.apply_ui_appearance(font_size_px=12, save=True)
        for dock, area in (
            (self.dock_tools, Qt.LeftDockWidgetArea),
            (self.dock_results, Qt.RightDockWidgetArea),
            (self.dock_bottom, Qt.BottomDockWidgetArea),
        ):
            if dock.isFloating() or self.dockWidgetArea(dock) != area:
                dock.setFloating(False)
                self.removeDockWidget(dock)
                self.addDockWidget(area, dock)
            dock.show()
        self.tb_brand.show()
        self.tb_camera.show()
        self.tb_imaging.show()
        if not self.isMaximized() and not self.isFullScreen():
            self._fit_window_to_screen()
        self._switch_nav_section("measure")
        self.bottom_tabs.setCurrentIndex(0)
        self.image_label.reset_view()
        self.cad_preview.reset_view()
        self._apply_default_dock_proportions()
        # 在 Qt5 完成 deferred LayoutRequest 后再强制同步一次停靠栏与分割比例，保证 100% 复位到位
        QTimer.singleShot(30, self._apply_default_dock_proportions)
        self.statusBar().showMessage("已恢复默认工作台布局")

    def _format_fov_pixel_text(self) -> str:
        if self._current_frame is None:
            return "视野画布: --"
        fh, fw = self._current_frame.shape[:2]
        vw, vh = self.image_label.visible_image_pixel_size(fw, fh)
        mm_suffix = ""
        if (
            self._calibration_verified
            and self._calib_data is not None
            and self._calib_data.is_valid
            and self._calib_data.homography is not None
            and self._calib_data.matches_resolution(fw, fh)
        ):
            cx, cy = fw * 0.5, fh * 0.5
            pts = CameraCalibrator.pixels_to_world_batch(
                np.array([[cx - vw * 0.5, cy], [cx + vw * 0.5, cy], [cx, cy - vh * 0.5], [cx, cy + vh * 0.5]]),
                self._calib_data,
                already_undistorted=bool(self.chk_undistort.isChecked()),
            )
            w_mm = float(np.hypot(*(pts[1] - pts[0])))
            h_mm = float(np.hypot(*(pts[3] - pts[2])))
            mm_suffix = f" ({w_mm:.2f} × {h_mm:.2f} mm)"
        else:
            sc = float(self.spin_scale.value())
            if sc > 0.0:
                w_mm, h_mm = vw * sc, vh * sc
                if self._calibration_verified:
                    mm_suffix = f" ({w_mm:.2f} × {h_mm:.2f} mm)"
                else:
                    mm_suffix = f" (参考 {w_mm:.2f} × {h_mm:.2f} mm, 未标定)"
        if vw == fw and vh == fh:
            return f"视野画布: {fw} × {fh} px{mm_suffix}"
        return f"当前视野: {vw} × {vh} px{mm_suffix} | 整幅 {fw} × {fh} px"

    def _update_fov_pixel_labels(self) -> None:
        txt = self._format_fov_pixel_text()
        if hasattr(self, "lbl_cursor_coord"):
            self.lbl_cursor_coord.setText(txt)
        if hasattr(self, "lbl_ws_coord"):
            self.lbl_ws_coord.setText(txt)

    def _on_canvas_zoom_changed(self, zoom: float) -> None:
        if hasattr(self, "lbl_zoom_badge"):
            self.lbl_zoom_badge.setText(f"缩放 {int(round(zoom * 100))}%")
        self._update_fov_pixel_labels()

    def _update_camera_badge(self) -> None:
        """同步顶部相机连接状态胶囊。"""
        if not hasattr(self, "lbl_cam_badge"):
            return
        if self._camera_disconnected:
            self.lbl_cam_badge.setText("● CAMERA DISCONNECTED")
            self.lbl_cam_badge.setStyleSheet(
                "background-color: #3a1a1d; color: #f87171; border: 1px solid #8c2d35; "
                "border-radius: 11px; padding: 3px 12px; font-weight: bold; font-size: 11px;"
            )
        elif self._hik_cam is not None and self._hik_cam.is_opened():
            ident = self._hik_cam.get_device_identity()
            model = ident.get("model") or "CAMERA"
            serial = str(ident.get("serial") or "")
            role_tag = self._role_label_for_serial(serial)
            prefix = f"{role_tag} " if role_tag else ""
            self.lbl_cam_badge.setText(f"● {prefix}{model} CONNECTED")
            self.lbl_cam_badge.setStyleSheet(
                "background-color: #143326; color: #4ade80; border: 1px solid #1f6f4a; "
                "border-radius: 11px; padding: 3px 12px; font-weight: bold; font-size: 11px;"
            )
        else:
            self.lbl_cam_badge.setText("● OFFLINE / SIM")
            self.lbl_cam_badge.setStyleSheet(
                "background-color: #3b2b14; color: #fbbf24; border: 1px solid #78501c; "
                "border-radius: 11px; padding: 3px 12px; font-weight: bold; font-size: 11px;"
            )

    def set_ui_font_size(self, size_px: int) -> None:
        """动态调节界面全局字体大小 (10~18 px) 并持久化。"""
        self.apply_ui_appearance(font_size_px=int(size_px), save=True)

    def toggle_ui_theme(self) -> None:
        """在深色工业背景与白色明亮背景之间一键切换。"""
        next_theme = "light" if self._ui_theme == "dark" else "dark"
        self.apply_ui_appearance(theme=next_theme, save=True)

    def apply_ui_appearance(
        self,
        theme: Optional[str] = None,
        font_size_px: Optional[int] = None,
        save: bool = True,
    ) -> None:
        """统一应用背景主题（dark / light）与全局字体大小（10~18 px）。"""
        if theme is not None:
            self._ui_theme = "light" if str(theme).lower() == "light" else "dark"
        if font_size_px is not None:
            self._ui_font_size = max(10, min(18, int(font_size_px)))

        fs = self._ui_font_size
        is_light = self._ui_theme == "light"

        self.setStyleSheet(build_vispec_stylesheet(self._ui_theme, fs))
        f = self.font()
        f.setPixelSize(fs)
        self.setFont(f)
        for container in (
            self,
            getattr(self, "dock_tools", None),
            getattr(self, "dock_results", None),
            getattr(self, "dock_bottom", None),
            self.statusBar(),
        ):
            if container is None:
                continue
            container.style().unpolish(container)
            container.style().polish(container)
            for child in container.findChildren(QWidget):
                child.style().unpolish(child)
                child.style().polish(child)
            container.update()

        if hasattr(self, "spin_font_size"):
            self.spin_font_size.blockSignals(True)
            self.spin_font_size.setValue(fs)
            self.spin_font_size.blockSignals(False)
        if hasattr(self, "btn_theme_toggle"):
            self.btn_theme_toggle.setText("🌙 深色背景" if is_light else "☀️ 白色背景")

        if hasattr(self, "lbl_brand_logo"):
            self.lbl_brand_logo.setStyleSheet(
                f"color: {'#0f172a' if is_light else '#ffffff'}; font-size: {fs + 3}px; font-weight: bold; letter-spacing: 1px; background: transparent;"
            )
            self.lbl_brand_sub.setStyleSheet(
                f"color: {'#64748b' if is_light else '#94a3b8'}; font-size: {fs}px; background: transparent; padding-right: 14px;"
            )
        if hasattr(self, "lbl_ws_title"):
            self.lbl_ws_title.setStyleSheet(
                f"color: {'#0f172a' if is_light else '#f1f5f9'}; font-size: {fs + 1}px; font-weight: bold; background: transparent;"
            )
            self.lbl_res_badge.setStyleSheet(
                f"color: {'#475569' if is_light else '#94a3b8'}; font-family: Consolas, 'Microsoft YaHei'; font-size: {fs}px; background: transparent;"
            )
        if hasattr(self, "cad_wrap"):
            self.cad_wrap.setStyleSheet(
                f"background-color: {'#ffffff' if is_light else '#202731'}; border: 1px solid {'#cbd5e1' if is_light else '#323d4d'}; border-radius: 4px;"
            )
            self.lbl_cad_hdr.setStyleSheet(
                f"color: {'#1d4ed8' if is_light else '#93c5fd'}; font-size: {max(10, fs - 1)}px; font-weight: bold; border: none; padding-left: 2px;"
            )
        if hasattr(self, "lbl_zoom_badge"):
            self.lbl_zoom_badge.setStyleSheet(
                f"color: {'#334155' if is_light else '#cbd5e1'}; font-family: Consolas, 'Microsoft YaHei'; font-size: {max(10, fs - 1)}px; background: transparent;"
            )
            self.lbl_ws_coord.setStyleSheet(
                f"color: {'#475569' if is_light else '#94a3b8'}; font-family: Consolas, 'Microsoft YaHei'; font-size: {max(10, fs - 1)}px; background: transparent;"
            )
        if hasattr(self, "lbl_summary"):
            self.lbl_summary.setStyleSheet(f"font-weight: bold; color: {'#1d4ed8' if is_light else '#38bdf8'}; font-size: {fs}px;")
            self.lbl_prop_detail.setStyleSheet(f"color: {'#334155' if is_light else '#cbd5e1'}; font-size: {fs}px;")
            self.lbl_live_dims.setStyleSheet(
                f"background-color: {'#f8fafc' if is_light else '#0d1117'}; "
                f"color: {'#15803d' if is_light else '#4ade80'}; "
                f"font-family: Consolas, 'Microsoft YaHei'; font-size: {fs}px; font-weight: bold; "
                f"border: 1px solid {'#cbd5e1' if is_light else '#2d3748'}; border-radius: 4px; padding: 6px;"
            )
        if hasattr(self, "lbl_repeat_report"):
            self.lbl_repeat_report.setStyleSheet(
                f"font-family: Consolas, 'Microsoft YaHei'; font-size: {max(10, fs - 1)}px; color: {'#334155' if is_light else '#cbd5e1'};"
            )
        if hasattr(self, "lbl_yolo_status"):
            self.lbl_yolo_status.setStyleSheet(f"color: {'#64748b' if is_light else '#94a3b8'}; font-size: {max(10, fs - 1)}px;")
        if hasattr(self, "spc_widget"):
            self.spc_widget.set_theme(self._ui_theme)
        if hasattr(self, "lbl_hero_dims"):
            self.lbl_hero_dims.setStyleSheet(
                f"color: {'#0f172a' if is_light else '#e2e8f0'}; font-family: Consolas, 'Microsoft YaHei'; "
                f"font-size: {fs + 1}px; font-weight: bold; background: transparent; padding-top: 2px;"
            )
            self.lbl_verdict_sub.setStyleSheet(
                f"color: {'#475569' if is_light else '#94a3b8'}; font-size: {max(10, fs - 1)}px; background: transparent;"
            )
        if hasattr(self, "lbl_status_perf"):
            self.lbl_status_perf.setStyleSheet(
                f"color: {'#334155' if is_light else '#94a3b8'}; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;"
            )
        if hasattr(self, "lbl_cursor_coord"):
            self.lbl_cursor_coord.setStyleSheet(
                f"color: {'#0369a1' if is_light else '#38bdf8'}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;"
            )
        if hasattr(self, "lbl_status_yield"):
            y_txt = self.lbl_status_yield.text()
            has_ng = "NG 0" not in y_txt and "NG " in y_txt
            has_ok = "OK 0" not in y_txt and "OK " in y_txt
            y_col = (
                ("#dc2626" if is_light else "#f87171")
                if has_ng
                else (("#15803d" if is_light else "#4ade80") if has_ok else ("#334155" if is_light else "#94a3b8"))
            )
            self.lbl_status_yield.setStyleSheet(
                f"color: {y_col}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;"
            )

        self._fit_left_dock_to_content()
        self._update_calib_status_label()
        self._update_camera_badge()
        if getattr(self, "_last_results", None) is not None:
            self._update_verdict_card(self._last_results, [])
        if save:
            self._save_user_prefs()

    def _update_verdict_card(self, results: List[WorkpieceResult], ng_results: List[NGAnalysisResult]) -> None:
        """同步右侧醒目 OK/NG 判定卡片与主尺寸大字读数。"""
        if not hasattr(self, "lbl_big_verdict"):
            return
        extra_ng = sum(1 for m in ng_results if not m.is_ok)
        if not results and not ng_results:
            overall = "IDLE"
        elif extra_ng > 0:
            overall = "NG"
        else:
            overall = compute_overall_status(results)

        is_light = self._ui_theme == "light"
        if is_light:
            style_map = {
                "OK": ("OK", "#dcfce7", "#86efac", "#15803d"),
                "NG": ("NG", "#fee2e2", "#fca5a5", "#dc2626"),
                "MEASURED": ("已测(未判)", "#dbeafe", "#93c5fd", "#1d4ed8"),
                "UNCONFIGURED": ("未配公差", "#fef3c7", "#fcd34d", "#b45309"),
                "CALIBRATION_REQUIRED": ("需标定", "#fef3c7", "#fcd34d", "#b45309"),
                "ERROR": ("ERROR", "#fee2e2", "#fca5a5", "#dc2626"),
                "IDLE": ("待检测", "#f8fafc", "#cbd5e1", "#64748b"),
            }
            default_tuple = (overall, "#f8fafc", "#cbd5e1", "#334155")
        else:
            style_map = {
                "OK": ("OK", "#143326", "#1f6f4a", "#4ade80"),
                "NG": ("NG", "#3a1a1d", "#8c2d35", "#f87171"),
                "MEASURED": ("已测(未判)", "#152a3d", "#2563eb", "#38bdf8"),
                "UNCONFIGURED": ("未配公差", "#3b2b14", "#92400e", "#fbbf24"),
                "CALIBRATION_REQUIRED": ("需标定", "#3b2b14", "#92400e", "#fbbf24"),
                "ERROR": ("ERROR", "#3a1a1d", "#8c2d35", "#f87171"),
                "IDLE": ("待检测", "#202731", "#323d4d", "#94a3b8"),
            }
            default_tuple = (overall, "#202731", "#323d4d", "#cbd5e1")
        disp, bg, bd, fg = style_map.get(overall, default_tuple)
        self.verdict_card.setStyleSheet(
            f"QFrame#verdictCard {{ background-color: {bg}; border: 1px solid {bd}; border-radius: 6px; }}"
        )
        self.lbl_big_verdict.setText(disp)
        self.lbl_big_verdict.setStyleSheet(
            f"color: {fg}; font-size: {self._ui_font_size + 12}px; font-weight: bold; background: transparent;"
        )

        total_items = sum(len(r.items) for r in results) + len(ng_results)
        if results:
            complete = [r for r in results if not r.touches_border]
            mp = complete[0] if complete else results[0]
            self.lbl_verdict_sub.setText(f"当前工件 #{mp.part_id} · {mp.shape_type} (共 {len(results)} 件)")
            hero_lines: List[str] = []
            for it in mp.items[:2]:
                val_s = f"{it.actual_mm:.3f} {it.unit}" if it.actual_mm is not None else "--"
                tol_s = (
                    f"  [{it.lsl:.2f}, {it.usl:.2f}]"
                    if (it.status in ("OK", "NG") and it.lsl is not None and it.usl is not None)
                    else ""
                )
                hero_lines.append(f"{it.name}: {val_s}{tol_s}")
            hero_lines.append(f"检测项目: {total_items}")
            self.lbl_hero_dims.setText("\n".join(hero_lines))
        else:
            self.lbl_verdict_sub.setText("当前工件判定")
            self.lbl_hero_dims.setText(f"检测项目: {total_items}")

    def _bind_safe_wheels(self) -> None:
        def _bind(widget):
            widget.setFocusPolicy(Qt.StrongFocus)
            orig_wheel = widget.wheelEvent

            def _safe_wheel(event):
                if widget.hasFocus():
                    orig_wheel(event)
                else:
                    event.ignore()

            widget.wheelEvent = _safe_wheel

        for w in (
            self.spin_scale, self.spin_calib_sq, self.spin_center_crop,
            self.spin_outer_offset_um, self.spin_inner_offset_um,
            self.spin_area, self.spin_conf, self.spin_ng_nominal,
            self.spin_ng_tol, self.spin_exposure, self.slider_thresh,
            self.combo_devices, self.combo_mode,
            self.combo_yolo_model, self.combo_imgsz, self.combo_ng_mode,
            self.combo_mock_scene, self.combo_trig_interval, self.combo_work_mode,
        ):
            _bind(w)

    # ------------------------------------------------------------------
    # 配置 & 标定文件管理
    # ------------------------------------------------------------------
    def _root_dir(self) -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent
        return Path(__file__).resolve().parent.parent.parent

    def _load_default_tolerances(self) -> Dict[str, ToleranceSpec]:
        defaults = {
            "outer_diameter": ToleranceSpec(nominal=20.00, tol_plus=0.05, tol_minus=-0.05),
            "inner_diameter": ToleranceSpec(nominal=8.00, tol_plus=0.05, tol_minus=-0.05),
            "width": ToleranceSpec(nominal=20.00, tol_plus=0.05, tol_minus=-0.05),
            "height": ToleranceSpec(nominal=20.00, tol_plus=0.05, tol_minus=-0.05),
            "wall_thickness": ToleranceSpec(nominal=6.00, tol_plus=0.05, tol_minus=-0.05),
            "concentricity": ToleranceSpec(nominal=0.00, tol_plus=0.10, tol_minus=0.00),
            "hole_distance": ToleranceSpec(nominal=15.00, tol_plus=0.05, tol_minus=-0.05),
        }
        cfg_path = self._root_dir() / "config" / "machine_config.yaml"
        if not cfg_path.exists():
            cfg_path = Path(getattr(sys, "_MEIPASS", self._root_dir())) / "config" / "machine_config.yaml"
        if cfg_path.exists():
            try:
                raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                tols = (raw.get("default_task") or {}).get("tolerances") or {}
                for k, v in tols.items():
                    defaults[k] = ToleranceSpec(
                        nominal=float(v["nominal"]),
                        tol_plus=float(v["tol_plus"]),
                        tol_minus=float(v["tol_minus"]),
                    )
            except Exception as exc:
                logger.warning("读取 machine_config.yaml 默认公差失败: %s", exc)
        return defaults

    def _tol_display_names(self) -> Dict[str, str]:
        return {
            "outer_diameter": "外圆直径",
            "inner_diameter": "内圆/内孔直径",
            "width": "短边/对边宽(S)",
            "height": "长边/对角长(e)",
            "wall_thickness": "平均壁厚",
            "concentricity": "同心度",
            "hole_distance": "两孔中心距",
            "perimeter": "外廓周长",
            "area": "截面面积",
        }

    def _refresh_tolerance_table(self) -> None:
        if not hasattr(self, "tol_table"):
            return
        names = self._tol_display_names()
        all_keys = list(dict.fromkeys([*self._tolerances.keys(), *DEFAULT_FEATURE_ROLES.keys(), *self._feature_roles.keys()]))
        self.tol_table.blockSignals(True)
        self.tol_table.setRowCount(0)
        for key in all_keys:
            row = self.tol_table.rowCount()
            self.tol_table.insertRow(row)
            spec = self._tolerances.get(key)
            role = self._feature_roles.get(key, "required")
            missing_req = role == "required" and (spec is None or not spec.is_valid())
            label = names.get(key, key) + (" (!)" if missing_req else "")
            it_name = QTableWidgetItem(label)
            it_name.setData(Qt.UserRole, key)
            it_name.setFlags(it_name.flags() ^ Qt.ItemIsEditable)
            if missing_req:
                it_name.setForeground(QColor("#d9480f"))
                it_name.setToolTip("必要特征缺少有效公差配置")
            self.tol_table.setItem(row, 0, it_name)
            vals = [spec.nominal, spec.tol_plus, spec.tol_minus, spec.lsl, spec.usl] if spec is not None else [None] * 5
            for col, val in enumerate(vals, start=1):
                txt = f"{val:.3f}" if val is not None else "--"
                c = QTableWidgetItem(txt)
                c.setTextAlignment(Qt.AlignCenter)
                if col >= 4:
                    c.setFlags(c.flags() ^ Qt.ItemIsEditable)
                    c.setForeground(QColor("#495057"))
                self.tol_table.setItem(row, col, c)
            combo_role = QComboBox()
            combo_role.addItem("必要特征", "required")
            combo_role.addItem("辅助特征", "auxiliary")
            combo_role.setCurrentIndex(1 if role == "auxiliary" else 0)
            combo_role.currentIndexChanged.connect(lambda _idx, k=key, cb=combo_role: self._on_feature_role_changed(k, cb))
            self.tol_table.setCellWidget(row, 6, combo_role)
        self.tol_table.blockSignals(False)

    def _on_feature_role_changed(self, key: str, combo: QComboBox) -> None:
        role = combo.currentData() or "required"
        self._feature_roles[key] = "auxiliary" if role == "auxiliary" else "required"
        self._refresh_tolerance_table()
        self._sync_params()
        if not self.chk_realtime.isChecked():
            self._run_flash_measure(is_live=False)

    def _on_tol_table_edited(self, item: QTableWidgetItem) -> None:
        row, col = item.row(), item.column()
        if col not in (1, 2, 3):
            return
        key_item = self.tol_table.item(row, 0)
        if key_item is None:
            return
        key = key_item.data(Qt.UserRole)
        if not key:
            return
        try:
            t1 = self.tol_table.item(row, 1).text().strip()
            t2 = self.tol_table.item(row, 2).text().strip()
            t3 = self.tol_table.item(row, 3).text().strip()
            if "--" in (t1, t2, t3) or not (t1 and t2 and t3):
                return
            nom = float(t1)
            tp = float(t2)
            tm = float(t3)
            if tm > tp:
                tm, tp = tp, tm
            spec = ToleranceSpec(nominal=nom, tol_plus=tp, tol_minus=tm)
            if not spec.is_valid():
                self._refresh_tolerance_table()
                return
            self._tolerances[key] = spec
            self.tol_table.blockSignals(True)
            self.tol_table.item(row, 4).setText(f"{spec.lsl:.3f}")
            self.tol_table.item(row, 5).setText(f"{spec.usl:.3f}")
            self.tol_table.blockSignals(False)
            self._sync_params()
            if not self.chk_realtime.isChecked():
                self._run_flash_measure(is_live=False)
        except Exception as exc:
            logger.debug("更新公差表项失败，回退为全量刷新: %s", exc)
            self._refresh_tolerance_table()

    def _set_nominals_from_last_results(self) -> None:
        if not self._last_results:
            QMessageBox.information(self, "提示", "暂无当前测量结果可设为标准值")
            return
        name_to_key = {
            "外圆直径": "outer_diameter",
            "内圆直径": "inner_diameter",
            "内孔直径": "inner_diameter",
            "外廓短边": "width",
            "对边宽 (S)": "width",
            "外廓长边": "height",
            "对角长 (e)": "height",
            "平均壁厚": "wall_thickness",
            "同心度": "concentricity",
            "两孔中心距": "hole_distance",
        }
        part = self._last_results[0]
        updated = 0
        for it in part.items:
            key = name_to_key.get(it.name)
            if key and key in self._tolerances and it.status != "ERROR" and it.actual_mm is not None:
                old = self._tolerances[key]
                self._tolerances[key] = ToleranceSpec(nominal=round(it.actual_mm, 3), tol_plus=old.tol_plus, tol_minus=old.tol_minus)
                updated += 1
        if updated > 0:
            self._refresh_tolerance_table()
            self._sync_params()
            if not self.chk_realtime.isChecked():
                self._run_flash_measure(is_live=False)
            self.statusBar().showMessage(f"已将当前 #{part.part_id} 实测值设为 {updated} 项标准尺寸")

    def _data_root_dir(self) -> Path:
        return resolve_data_dir(self._root_dir())

    def _prefs_path(self) -> Path:
        return self._data_root_dir() / "config" / "user_prefs.json"

    def _active_serial_for_files(self) -> str:
        if self._hik_cam is not None and self._hik_cam.is_opened():
            sn = str(self._hik_cam.get_device_identity().get("serial") or "").strip()
            if sn:
                return sn
        sn_role = str(self._dual_camera_serials.get(self._active_mag_role) or "").strip()
        return sn_role

    def _calib_file_path(self) -> Path:
        base = self._data_root_dir() / "data"
        sn = self._active_serial_for_files()
        if sn:
            per_cam = base / f"calibration_{sn}.json"
            if per_cam.exists() or self._dual_camera_serials.get("high"):
                return per_cam
        return base / "calibration.json"

    def _history_db_path(self) -> Path:
        return self._data_root_dir() / "data" / "inspection_history.db"

    def _bg_ref_path(self) -> Path:
        base = self._data_root_dir() / "data"
        sn = self._active_serial_for_files()
        if sn:
            per_cam = base / f"bg_reference_{sn}.png"
            if per_cam.exists() or self._dual_camera_serials.get("high"):
                return per_cam
        return base / "bg_reference.png"

    def _sync_worker_resources(self) -> None:
        self._formal_worker.set_bg_reference(self._bg_ref_cache)
        self._formal_worker.set_yolo_inspector(self._yolo_inspector)
        if self._grab_thread is not None:
            self._grab_thread.processor.set_bg_reference(self._bg_ref_cache)
            self._grab_thread.processor.set_yolo_inspector(self._yolo_inspector)

    def _try_load_bg_reference(self) -> None:
        p = self._bg_ref_path()
        if not p.exists():
            return
        try:
            bg = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if bg is not None and bg.size > 0:
                valid, reason = FrameProcessor.validate_bg_reference(
                    bg, dark_on_light=self.chk_dark.isChecked()
                )
                if not valid:
                    logger.warning("忽略无效的空载背景图 (%s): %s", p, reason)
                    self._bg_ref_cache = None
                    self._sync_worker_resources()
                    self.chk_bg_clean.blockSignals(True)
                    self.chk_bg_clean.setChecked(False)
                    self.chk_bg_clean.setEnabled(False)
                    self.chk_bg_clean.blockSignals(False)
                    return
                self._bg_ref_cache = bg
                self._sync_worker_resources()
                self.chk_bg_clean.blockSignals(True)
                self.chk_bg_clean.setEnabled(True)
                self.chk_bg_clean.setChecked(True)
                self.chk_bg_clean.blockSignals(False)
        except Exception as exc:
            logger.warning("读取空载背景图失败: %s", exc)

    def _capture_bg_reference(self) -> None:
        if self._current_frame is None:
            QMessageBox.information(self, "提示", "当前无图像，请先连接相机或打开图像（确保载物台上无零件）")
            return
        gray = cv2.cvtColor(self._current_frame, cv2.COLOR_BGR2GRAY) if self._current_frame.ndim == 3 else self._current_frame
        valid, reason = FrameProcessor.validate_bg_reference(
            gray, dark_on_light=self.chk_dark.isChecked()
        )
        if not valid:
            reply = QMessageBox.question(
                self,
                "确认采集空载背景",
                f"{reason}\n\n"
                "提示：若使用 2/3\" 镜头配 1\" 相机未勾选【去黑角ROI】，镜头四角黑边也会触发此提示。\n"
                "确认载物台已无零件，仍然采集当前帧作为空载背景吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
        self._bg_ref_cache = gray.copy()
        self._sync_worker_resources()
        p = self._bg_ref_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", gray)
        if ok:
            buf.tofile(str(p))
        self.chk_bg_clean.blockSignals(True)
        self.chk_bg_clean.setEnabled(True)
        self.chk_bg_clean.setChecked(True)
        self.chk_bg_clean.blockSignals(False)
        self._push_snapshot()
        self._run_flash_measure(is_live=False)
        self.statusBar().showMessage(f"已采集空载背景 ({gray.shape[1]}×{gray.shape[0]})，已开启去划痕背景抑制")

    def _load_user_prefs(self) -> None:
        p = self._prefs_path()
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if "mm_per_pixel" in data:
                self.spin_scale.blockSignals(True)
                self.spin_scale.setValue(float(data["mm_per_pixel"]))
                self.spin_scale.blockSignals(False)
                self._calibration_verified = bool(data.get("calibration_verified", False))
                self._scale_source = str(data.get("scale_source", "cached_prefs" if self._calibration_verified else "uncalibrated"))
                self._scale_resolution = (int(data.get("scale_width", 0)), int(data.get("scale_height", 0)))
                self._scale_camera_serial = str(data.get("scale_camera_serial", ""))
            if "tolerances" in data and isinstance(data["tolerances"], dict):
                for k, v in data["tolerances"].items():
                    self._tolerances[k] = ToleranceSpec(
                        nominal=float(v["nominal"]),
                        tol_plus=float(v["tol_plus"]),
                        tol_minus=float(v["tol_minus"]),
                    )
            if "feature_roles" in data and isinstance(data["feature_roles"], dict):
                for k, r in data["feature_roles"].items():
                    self._feature_roles[str(k)] = "auxiliary" if str(r) == "auxiliary" else "required"
            if "tolerances" in data or "feature_roles" in data:
                self._refresh_tolerance_table()
            if "check_tolerance" in data:
                self.chk_tolerance.blockSignals(True)
                self.chk_tolerance.setChecked(bool(data["check_tolerance"]))
                self.chk_tolerance.blockSignals(False)
            if "realtime_measure" in data and hasattr(self, "chk_realtime"):
                self.chk_realtime.blockSignals(True)
                self.chk_realtime.setChecked(bool(data["realtime_measure"]))
                self.chk_realtime.blockSignals(False)
            if "min_area_px" in data:
                self.spin_area.setValue(int(data["min_area_px"]))
            if "dark_on_light" in data:
                self.chk_dark.setChecked(bool(data["dark_on_light"]))
            if "exposure_us" in data:
                self.spin_exposure.setValue(float(data["exposure_us"]) / 1000.0)
            if "manual_thresh_val" in data:
                self.slider_thresh.blockSignals(True)
                self.slider_thresh.setValue(int(data["manual_thresh_val"]))
                self.lbl_thresh.setText(str(int(data["manual_thresh_val"])))
                self.slider_thresh.blockSignals(False)
            if "use_manual_thresh" in data:
                self.chk_manual_thresh.setChecked(bool(data["use_manual_thresh"]))
            if "center_crop_pct" in data and hasattr(self, "spin_center_crop"):
                self.spin_center_crop.blockSignals(True)
                self.spin_center_crop.setValue(max(50, min(98, int(data["center_crop_pct"]))))
                self.spin_center_crop.blockSignals(False)
            if "use_center_crop" in data and hasattr(self, "chk_center_crop"):
                self.chk_center_crop.blockSignals(True)
                self.chk_center_crop.setChecked(bool(data["use_center_crop"]))
                self.chk_center_crop.blockSignals(False)
            if "outer_offset_um" in data and hasattr(self, "spin_outer_offset_um"):
                self.spin_outer_offset_um.blockSignals(True)
                self.spin_outer_offset_um.setValue(float(data["outer_offset_um"]))
                self.spin_outer_offset_um.blockSignals(False)
            if "inner_offset_um" in data and hasattr(self, "spin_inner_offset_um"):
                self.spin_inner_offset_um.blockSignals(True)
                self.spin_inner_offset_um.setValue(float(data["inner_offset_um"]))
                self.spin_inner_offset_um.blockSignals(False)
            if "ui_theme" in data:
                self._ui_theme = "light" if str(data["ui_theme"]).lower() == "light" else "dark"
            if "ui_font_size" in data:
                self._ui_font_size = max(10, min(18, int(data["ui_font_size"])))
            if isinstance(data.get("dual_camera_serials"), dict):
                self._dual_camera_serials["low"] = str(data["dual_camera_serials"].get("low", ""))
                self._dual_camera_serials["high"] = str(data["dual_camera_serials"].get("high", ""))
            if data.get("active_mag_role") in ("low", "high"):
                self._active_mag_role = str(data["active_mag_role"])
            if isinstance(data.get("dual_camera_exposures_us"), dict):
                self._dual_camera_exposures_us = {
                    str(k): float(v) for k, v in data["dual_camera_exposures_us"].items()
                }
            if isinstance(data.get("dual_camera_scales"), dict):
                self._dual_camera_scales = dict(data["dual_camera_scales"])
            self._reconcile_dual_camera_roles_by_scale(sync_active_ui=True)
            self._sync_mag_buttons()
        except Exception as exc:
            logger.warning("读取 user_prefs.json 失败: %s", exc)

    def _save_user_prefs(self) -> None:
        p = self._prefs_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, Any] = {}
        if p.exists():
            try:
                existing = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug("读取现有 user_prefs.json 失败，使用空配置: %s", exc)
                existing = {}

        # Never let temporary mock-scene scales overwrite real camera calibration preferences
        if self._scale_source == "mock_sim" and existing:
            mm_px = float(existing.get("mm_per_pixel", self.spin_scale.value()))
            calib_ok = bool(existing.get("calibration_verified", False))
            scale_src = str(existing.get("scale_source", "uncalibrated"))
            scale_w = int(existing.get("scale_width", 0))
            scale_h = int(existing.get("scale_height", 0))
            scale_sn = str(existing.get("scale_camera_serial", ""))
        else:
            mm_px = float(self.spin_scale.value())
            calib_ok = bool(self._calibration_verified)
            scale_src = self._scale_source
            scale_w = int(self._scale_resolution[0])
            scale_h = int(self._scale_resolution[1])
            scale_sn = self._scale_camera_serial

        data = {
            "mm_per_pixel": mm_px,
            "calibration_verified": calib_ok,
            "scale_source": scale_src,
            "scale_width": scale_w,
            "scale_height": scale_h,
            "scale_camera_serial": scale_sn,
            "check_tolerance": bool(self.chk_tolerance.isChecked()),
            "realtime_measure": bool(self.chk_realtime.isChecked()) if hasattr(self, "chk_realtime") else False,
            "tolerances": {
                k: {"nominal": v.nominal, "tol_plus": v.tol_plus, "tol_minus": v.tol_minus}
                for k, v in self._tolerances.items()
            },
            "feature_roles": dict(self._feature_roles),
            "min_area_px": int(self.spin_area.value()),
            "dark_on_light": bool(self.chk_dark.isChecked()),
            "use_undistort": bool(self.chk_undistort.isChecked()),
            "exposure_us": float(self.spin_exposure.value()) * 1000.0,
            "use_manual_thresh": bool(self.chk_manual_thresh.isChecked()),
            "manual_thresh_val": int(self.slider_thresh.value()),
            "use_center_crop": bool(self.chk_center_crop.isChecked()) if hasattr(self, "chk_center_crop") else False,
            "center_crop_pct": int(self.spin_center_crop.value()) if hasattr(self, "spin_center_crop") else 72,
            "outer_offset_um": float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0,
            "inner_offset_um": float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0,
            "ui_theme": self._ui_theme,
            "ui_font_size": int(self._ui_font_size),
            "active_mag_role": self._active_mag_role,
            "dual_camera_serials": dict(self._dual_camera_serials),
            "dual_camera_exposures_us": dict(self._dual_camera_exposures_us),
            "dual_camera_scales": dict(self._dual_camera_scales),
        }
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _try_load_calibration_file(self, path: Optional[Path] = None) -> None:
        cpath = path or self._calib_file_path()
        if not cpath.exists():
            self._update_calib_status_label()
            return
        try:
            exp_w, exp_h = (self._hik_cam.get_resolution() if self._hik_cam and self._hik_cam.is_opened() else (None, None))
            ident = self._hik_cam.get_device_identity() if self._hik_cam and self._hik_cam.is_opened() else {}
            calib = CameraCalibrator.load_calibration(
                str(cpath),
                expected_width=exp_w,
                expected_height=exp_h,
                expected_model=ident.get("model", ""),
                expected_serial=ident.get("serial", ""),
            )
            self._apply_loaded_calibration(calib)
        except Exception as exc:
            logger.warning("加载标定文件校验未通过 (%s): %s", cpath, exc)
            self._calib_data = None
            self.chk_undistort.setEnabled(False)
            self.chk_undistort.setChecked(False)
            err_col = "#dc2626" if self._ui_theme == "light" else "#f87171"
            self.lbl_calib_guide.setText(f"标定参数不匹配/未验证: {exc}")
            self.lbl_calib_guide.setStyleSheet(f"color: {err_col}; font-size: {max(10, self._ui_font_size - 1)}px;")
            if hasattr(self, "lbl_status_calib"):
                self.lbl_status_calib.setText("标定: 不匹配")
                self.lbl_status_calib.setStyleSheet(f"color: {err_col}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;")

    def _apply_loaded_calibration(self, calib: CalibrationData) -> None:
        self._calib_data = calib
        self._calibration_verified = True
        self._scale_source = "calibration.json"
        self._scale_resolution = (calib.image_width, calib.image_height)
        self._scale_camera_serial = calib.camera_serial
        if calib.mm_per_pixel and calib.mm_per_pixel > 0:
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(calib.mm_per_pixel)
            self.spin_scale.blockSignals(False)
        if hasattr(self, "spin_outer_offset_um") and getattr(calib, "outer_offset_um", 0.0) != 0.0:
            self.spin_outer_offset_um.blockSignals(True)
            self.spin_outer_offset_um.setValue(float(calib.outer_offset_um))
            self.spin_outer_offset_um.blockSignals(False)
        if hasattr(self, "spin_inner_offset_um") and getattr(calib, "inner_offset_um", 0.0) != 0.0:
            self.spin_inner_offset_um.blockSignals(True)
            self.spin_inner_offset_um.setValue(float(calib.inner_offset_um))
            self.spin_inner_offset_um.blockSignals(False)
        has_lens_dist = not np.allclose(calib.dist_coeffs, 0.0)
        self.chk_undistort.blockSignals(True)
        self.chk_undistort.setEnabled(has_lens_dist)
        self.chk_undistort.setChecked(has_lens_dist)
        self.chk_undistort.blockSignals(False)
        self._update_calib_status_label()
        self._push_snapshot()

    def _update_calib_status_label(self) -> None:
        is_light = self._ui_theme == "light"
        fs_sub = max(10, self._ui_font_size - 1)
        off_out = float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0
        off_in = float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0
        off_note = f" | 偏置(外{off_out:+.1f}/内{off_in:+.1f}µm)" if (abs(off_out) > 0.05 or abs(off_in) > 0.05) else ""
        if self._calib_data is not None and self._calib_data.is_valid:
            c = self._calib_data
            col = "#15803d" if is_light else "#4ade80"
            has_lut = c.lut_dx_mm is not None and c.lut_dy_mm is not None
            lut_tag = f"2D网格LUT(残差{c.lut_residual_rms_um:.2f}µm)" if has_lut else f"平面={c.homography_reprojection_error_mm:.4f}mm"
            self.lbl_calib_guide.setText(
                f"已激活标定 ({c.image_width}×{c.image_height}) | {lut_tag}{off_note}"
            )
            self.lbl_calib_guide.setStyleSheet(f"color: {col}; font-size: {fs_sub}px; font-weight: bold;")
            if hasattr(self, "lbl_status_calib"):
                mode_tag = "2D-LUT" if has_lut else "calibration.json"
                self.lbl_status_calib.setText(f"标定: {mode_tag} ({(c.mm_per_pixel or self.spin_scale.value()):.5f} mm/px){off_note}")
                self.lbl_status_calib.setStyleSheet(f"color: {col}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;")
        elif self._calibration_verified:
            res_str = f"{self._scale_resolution[0]}×{self._scale_resolution[1]}" if self._scale_resolution != (0, 0) else "未绑定分辨率"
            src_map = {
                "chessboard_quick": "棋盘格快速估算",
                "manual_input": "手动设定当量",
                "cached_prefs": "缓存估算当量(无calibration.json)",
                "mock_sim": "仿真模型当量",
            }
            src_txt = src_map.get(self._scale_source, self._scale_source)
            col = "#1d4ed8" if is_light else "#38bdf8"
            self.lbl_calib_guide.setText(
                f"来源: {src_txt} ({res_str}) | 当量: {self.spin_scale.value():.5f} mm/px"
            )
            self.lbl_calib_guide.setStyleSheet(f"color: {col}; font-size: {fs_sub}px;")
            if hasattr(self, "lbl_status_calib"):
                self.lbl_status_calib.setText(f"标定: {src_txt} ({self.spin_scale.value():.5f})")
                self.lbl_status_calib.setStyleSheet(f"color: {col}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;")
        else:
            col = "#b45309" if is_light else "#fbbf24"
            self.lbl_calib_guide.setText("未完成物理标定：当前仅显示像素参考，请执行棋盘格或12角度标定。")
            self.lbl_calib_guide.setStyleSheet(f"color: {col}; font-size: {fs_sub}px;")
            if hasattr(self, "lbl_status_calib"):
                self.lbl_status_calib.setText("标定: 未标定")
                self.lbl_status_calib.setStyleSheet(f"color: {col}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;")

    def _browse_load_calibration(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "加载标定文件", str(self._root_dir() / "data"), "JSON (*.json)")
        if fp:
            self._try_load_calibration_file(Path(fp))

    def _on_calib_sq_changed(self, val: float) -> None:
        self._calib_sq_mm = float(val)
        if hasattr(self, "chk_realtime_calib"):
            self.chk_realtime_calib.setText(f"实时棋盘格({self._calib_sq_mm:g}mm)")
        self._push_snapshot()
        if self.chk_realtime_calib.isChecked() and self._grab_thread is None:
            self._run_realtime_chessboard_calib()

    def _on_manual_scale_changed(self) -> None:
        self._calibration_verified = True
        self._scale_source = "manual_input"
        if self._hik_cam is not None and self._hik_cam.is_opened():
            self._scale_resolution = self._hik_cam.get_resolution()
            self._scale_camera_serial = self._hik_cam.get_device_identity().get("serial", "")
        elif self._current_frame is not None:
            h, w = self._current_frame.shape[:2]
            self._scale_resolution = (w, h)
        self._sync_params()

    def _on_thresh_slider_changed(self, val: int) -> None:
        self.lbl_thresh.setText(str(val))
        if not self.chk_manual_thresh.isChecked():
            self.chk_manual_thresh.blockSignals(True)
            self.chk_manual_thresh.setChecked(True)
            self.chk_manual_thresh.blockSignals(False)
        self._sync_params()
        if not self.chk_realtime.isChecked() or self._grab_thread is None:
            self._run_flash_measure(is_live=False)

    def _sync_params(self) -> None:
        self._update_calib_status_label()
        self._push_snapshot()
        self._save_user_prefs()

    # ------------------------------------------------------------------
    # 相机连接与线程安全控制
    # ------------------------------------------------------------------
    def _on_exposure_changed(self) -> None:
        exp_us = float(self.spin_exposure.value()) * 1000.0
        if self._hik_cam is not None and self._hik_cam.is_opened():
            self._hik_cam.set_exposure(exp_us)
        if self._grab_thread is not None:
            self._grab_thread.clear_recent_frames()
        self._save_user_prefs()

    def _start_auto_exposure(self) -> None:
        if self._hik_cam is None or self._grab_thread is None:
            QMessageBox.information(self, "提示", "请先连接海康相机实时取流后再执行自动曝光。")
            return
        self._auto_exp_steps = 10
        self._auto_exp_skip = 1
        self._auto_exp_last_ts = 0.0
        self.btn_auto_exp.setEnabled(False)
        self.btn_auto_exp.setText("⏳ 调光中...")
        self.statusBar().showMessage("正在自动调节背光最佳曝光（目标纯亮区中位数 195）...")

    def _finish_auto_exposure(self, msg: str) -> None:
        self._auto_exp_steps = 0
        self.btn_auto_exp.setEnabled(True)
        self.btn_auto_exp.setText("✨ 自动曝光")
        self._save_user_prefs()
        self.statusBar().showMessage(msg)

    def _step_auto_exposure(self, frame: np.ndarray) -> None:
        if self._auto_exp_steps <= 0:
            return
        now = time.perf_counter()
        if self._auto_exp_skip > 0:
            self._auto_exp_skip -= 1
            return
        # Wait at least 220ms after changing ExposureTime so MVS SDK delivers a truly updated frame
        if getattr(self, "_auto_exp_last_ts", 0.0) > 0.0 and (now - self._auto_exp_last_ts) < 0.22:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
        otsu_t, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bright_pixels = small[small >= max(60, int(otsu_t))]
        bright_med = float(np.median(bright_pixels)) if bright_pixels.size >= 100 else float(np.percentile(small, 85))
        cur_exp = float(self.spin_exposure.value()) * 1000.0

        if 185.0 <= bright_med <= 205.0:
            self._finish_auto_exposure(f"自动曝光完成！背光亮区中位数={bright_med:.0f}, 最佳曝光={cur_exp / 1000.0:.2f} ms")
            return

        if bright_med >= 248.0:
            ratio = 0.45
        else:
            ratio = float(0.30 + 0.70 * np.clip(195.0 / max(bright_med, 5.0), 0.4, 1.8))
        max_exp = 60000.0
        new_exp = float(np.clip(cur_exp * ratio, 50.0, max_exp))
        self.spin_exposure.blockSignals(True)
        self.spin_exposure.setValue(new_exp / 1000.0)
        self.spin_exposure.blockSignals(False)
        if self._hik_cam is not None and self._hik_cam.is_opened():
            self._hik_cam.set_exposure(new_exp)
        if self._grab_thread is not None:
            self._grab_thread.clear_recent_frames()

        if new_exp >= max_exp and bright_med < 175.0:
            self._finish_auto_exposure(
                f"自动曝光已调至上限 {max_exp / 1000.0:.1f} ms（亮区中位数={bright_med:.0f}），建议调亮背光或开大镜头光圈"
            )
            return

        self._auto_exp_steps -= 1
        self._auto_exp_skip = 2
        self._auto_exp_last_ts = now
        self.statusBar().showMessage(
            f"自动曝光调整中... 亮区中位数={bright_med:.0f} → 曝光={new_exp / 1000.0:.2f} ms (剩余 {self._auto_exp_steps} 步)"
        )
        if self._auto_exp_steps <= 0:
            self._finish_auto_exposure(f"自动曝光结束：亮区中位数={bright_med:.0f}, 曝光={new_exp / 1000.0:.2f} ms")

    def _start_grab_thread(self, per_part_mode: bool = False) -> None:
        self._stop_grab_thread()
        if self._hik_cam is None:
            return
        self._fps_cnt = 0
        self._fps_ts = time.perf_counter()
        # Dedicated FrameProcessor instance for CameraGrabThread (never shared with FormalMeasureWorker/UI)
        grab_processor = FrameProcessor(yolo_inspector=self._yolo_inspector)
        if self._bg_ref_cache is not None:
            grab_processor.set_bg_reference(self._bg_ref_cache)
        snap = self._build_snapshot()
        self._grab_thread = CameraGrabThread(
            self._hik_cam,
            snapshot_getter=lambda: snap,
            processor=grab_processor,
            per_part_mode=per_part_mode,
            history_store=self._history_store,
            archive_dir=self._data_root_dir() / "data" / "history_images",
        )
        self._grab_thread.result_ready.connect(self._on_worker_result, Qt.QueuedConnection)
        self._grab_thread.triggered_result_ready.connect(self._on_triggered_result, Qt.QueuedConnection)
        self._grab_thread.queue_full_warning.connect(self._on_queue_full_warning, Qt.QueuedConnection)
        self._grab_thread.error_occurred.connect(self._on_worker_error, Qt.QueuedConnection)
        self._grab_thread.camera_disconnected.connect(self._on_camera_disconnected, Qt.QueuedConnection)
        self._grab_thread.start()

    def _stop_grab_thread(self, emergency: bool = False) -> bool:
        if self._continuous_trigger_timer.isActive():
            self._continuous_trigger_timer.stop()
            self.btn_cont_trig.blockSignals(True)
            self.btn_cont_trig.setChecked(False)
            self.btn_cont_trig.blockSignals(False)
        if self._grab_thread is not None:
            ok = self._grab_thread.stop(timeout_ms=4000, emergency=emergency)
            if ok:
                self._grab_thread = None
            else:
                logger.critical("CameraGrabThread stop failed; retaining thread reference to avoid QThread destruction while running")
            return ok
        return True

    def _on_worker_error(self, msg: str) -> None:
        logger.error("Worker error: %s", msg)
        self.statusBar().showMessage(f"异常: {msg}")

    def _on_camera_disconnected(self, reason: str) -> None:
        """响应相机断线回调或连续超时检测，同步 UI 状态并提供一键重连入口。"""
        logger.error("UI notified of camera disconnect: %s", reason)
        self._camera_disconnected = True
        if self._continuous_trigger_timer.isActive():
            self._continuous_trigger_timer.stop()
            self.btn_cont_trig.blockSignals(True)
            self.btn_cont_trig.setChecked(False)
            self.btn_cont_trig.setText("🔁 逐件连续")
            self.btn_cont_trig.blockSignals(False)
        self.btn_connect.setText("重连相机")
        self._update_camera_badge()
        self.statusBar().showMessage(f"警告: {reason} — 请检查网线/供电后点击【重连相机】一键恢复")

    def _reconnect_hik_camera(self) -> bool:
        """一键重连海康相机并恢复取流与标定校验。"""
        if not self._stop_grab_thread():
            QMessageBox.warning(self, "提示", "旧采集线程尚未退出，请稍后再试")
            return False
        if self._hik_cam is None:
            self._hik_cam = HikMVSCamera()
        try:
            self._hik_cam.reconnect(max_attempts=3, retry_delay_s=0.4)
            self._camera_disconnected = False
            self._validate_calib_against_active_camera()
            self._start_grab_thread(per_part_mode=self._hik_cam.is_trigger_mode())
            self.btn_connect.setText("断开相机")
            self._update_camera_badge()
            ident = self._hik_cam.get_device_identity()
            self.statusBar().showMessage(
                f"已重连恢复 {ident.get('model', 'Hikrobot')} ({ident.get('ip', '')}) 实时取流中..."
            )
            return True
        except Exception as exc:
            logger.error("一键重连失败: %s", exc)
            self.statusBar().showMessage(f"相机重连失败: {exc}")
            QMessageBox.warning(self, "相机重连失败", str(exc))
            return False

    def _on_queue_full_warning(self, msg: str) -> None:
        self.statusBar().showMessage(msg)
        QMessageBox.warning(self, "逐件队列告警", msg)

    def _validate_calib_against_active_camera(self) -> None:
        if self._hik_cam is None or not self._hik_cam.is_opened():
            return
        w, h = self._hik_cam.get_resolution()
        ident = self._hik_cam.get_device_identity()
        cur_serial = ident.get("serial", "")
        cur_model = ident.get("model", "")

        chk = self._calib_ctrl.validate_against_camera(
            self._calib_data,
            width=w,
            height=h,
            model=cur_model,
            serial=cur_serial,
            cached_verified=self._calibration_verified,
            cached_resolution=self._scale_resolution,
            cached_serial=self._scale_camera_serial,
        )
        if self._calib_data is not None:
            if not chk.is_valid:
                self.chk_undistort.blockSignals(True)
                self.chk_undistort.setChecked(False)
                self.chk_undistort.setEnabled(False)
                self.chk_undistort.blockSignals(False)
                self._calibration_verified = False
                self._scale_source = chk.scale_source
                self.lbl_calib_guide.setText(chk.message)
                self.lbl_calib_guide.setStyleSheet("color: #f87171; font-size: 11px;")
                if hasattr(self, "lbl_status_calib"):
                    self.lbl_status_calib.setText("标定: 不匹配")
                    self.lbl_status_calib.setStyleSheet("color: #f87171; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;")
            else:
                self.chk_undistort.setEnabled(chk.allow_undistort)
                self._calibration_verified = True
                self._scale_source = chk.scale_source
                self._update_calib_status_label()
            self._push_snapshot()
            return

        if self._calibration_verified:
            if not chk.is_valid:
                self._calibration_verified = False
                self._scale_source = chk.scale_source
                self.lbl_calib_guide.setText(chk.message)
                self.lbl_calib_guide.setStyleSheet("color: #f87171; font-size: 11px;")
                if hasattr(self, "lbl_status_calib"):
                    self.lbl_status_calib.setText("标定: 不匹配")
                    self.lbl_status_calib.setStyleSheet("color: #f87171; font-family: Consolas, 'Microsoft YaHei'; padding: 0 8px;")
            else:
                if self._scale_resolution == (0, 0):
                    self._scale_resolution = (w, h)
                    self._scale_camera_serial = cur_serial
                self._update_calib_status_label()
            self._push_snapshot()

    def _close_all_hik_cams(self) -> None:
        """安全关闭当前主相机与所有双倍率常驻热备相机句柄，避免退出或断开后占用 MVS 句柄。"""
        seen: Dict[int, HikMVSCamera] = {}
        if self._hik_cam is not None:
            seen[id(self._hik_cam)] = self._hik_cam
        for c in self._dual_hik_cams.values():
            if c is not None:
                seen[id(c)] = c
        for c in seen.values():
            try:
                c.close()
            except Exception as exc:
                logger.debug("关闭海康相机句柄时忽略异常: %s", exc)
        self._dual_hik_cams.clear()
        self._hik_cam = None

    def _start_async_auto_connect_hik_camera(self) -> None:
        if self._closing or self._auto_connect_thread is not None:
            return
        active_role = self._active_mag_role
        other_role = "high" if active_role == "low" else "low"
        preferred_sn = str(self._dual_camera_serials.get(active_role) or "").strip()
        other_sn = str(self._dual_camera_serials.get(other_role) or "").strip()
        exp_from_role = self._dual_camera_exposures_us.get(active_role)
        exposure_us = float(exp_from_role) if exp_from_role is not None else float(self.spin_exposure.value()) * 1000.0
        exp_other_val = self._dual_camera_exposures_us.get(other_role)
        exposure_other_us = float(exp_other_val) if exp_other_val is not None else exposure_us

        class _AutoConnectHikWorker(QThread):
            finished_connect = pyqtSignal(object, object, object, str)

            def __init__(self, exp_us: float, exp_oth_us: float, pref_sn: str, oth_sn: str, parent=None) -> None:
                super().__init__(parent)
                self._exp_us = exp_us
                self._exp_oth_us = exp_oth_us
                self._pref_sn = pref_sn
                self._oth_sn = oth_sn

            def run(self) -> None:
                cam: Optional[HikMVSCamera] = None
                cams_by_sn: Dict[str, HikMVSCamera] = {}
                try:
                    cam = HikMVSCamera()
                    devs, raw_dev_list = cam.enum_devices_raw()
                    if not devs:
                        self.finished_connect.emit(cam, cams_by_sn, [], "")
                        return
                    unique_sns = list(dict.fromkeys(
                        str(getattr(d, "serial", "") or "").strip() for d in devs if str(getattr(d, "serial", "") or "").strip()
                    ))
                    active_sn = self._pref_sn if (self._pref_sn and self._pref_sn in unique_sns) else (unique_sns[0] if unique_sns else "")
                    # 重要：在零取流流量状态下先完成主/副两路相机的 OpenDevice + GetOptimalPacketSize 握手，
                    # 避免主相机 100MB/s 满负荷喷流占满路由器时副相机探测包大小丢包卡死 MVS 驱动！
                    cam.open(
                        device_index=0,
                        exposure_us=self._exp_us,
                        stream_mode="full",
                        trigger_mode=False,
                        target_serial=active_sn,
                        start_grab=False,
                        dev_list=raw_dev_list,
                    )
                    opened_active_sn = str(cam.get_device_identity().get("serial") or active_sn).strip()
                    if opened_active_sn:
                        cams_by_sn[opened_active_sn] = cam

                    # 方案 A：复用同一次枚举结果热备打开另一路相机句柄（start_grab=False，0 带宽占用）
                    if len(unique_sns) >= 2:
                        standby_sn = (
                            self._oth_sn
                            if (self._oth_sn and self._oth_sn in unique_sns and self._oth_sn != opened_active_sn)
                            else next((s for s in unique_sns if s != opened_active_sn), "")
                        )
                        if standby_sn:
                            cam_standby = HikMVSCamera()
                            try:
                                cam_standby.open(
                                    device_index=0,
                                    exposure_us=self._exp_oth_us,
                                    stream_mode="full",
                                    trigger_mode=False,
                                    target_serial=standby_sn,
                                    start_grab=False,
                                    dev_list=raw_dev_list,
                                )
                                cams_by_sn[standby_sn] = cam_standby
                            except Exception as standby_exc:
                                logger.warning("双倍率热备相机 %s 预打开失败（不影响当前主相机）: %s", standby_sn, standby_exc)
                                try:
                                    cam_standby.close()
                                except Exception:
                                    pass

                    # 双句柄握手全部就绪后，仅启动当前激活主相机取流
                    cam.start_grabbing()
                    self.finished_connect.emit(cam, cams_by_sn, devs, "")
                except Exception as exc:
                    self.finished_connect.emit(cam, cams_by_sn, [], str(exc))

        worker = _AutoConnectHikWorker(exposure_us, exposure_other_us, preferred_sn, other_sn, self)
        worker.finished_connect.connect(self._on_auto_connect_finished, Qt.QueuedConnection)
        worker.finished.connect(self._on_auto_connect_thread_done)
        self._auto_connect_thread = worker
        worker.start()

    def _on_auto_connect_thread_done(self) -> None:
        sender = self.sender()
        if sender is self._auto_connect_thread:
            self._auto_connect_thread = None

    def _role_label_for_serial(self, serial: str) -> str:
        sn = str(serial or "").strip()
        if not sn:
            return ""
        if sn == self._dual_camera_serials.get("low"):
            return "[低倍]"
        if sn == self._dual_camera_serials.get("high"):
            return "[高倍]"
        return ""

    def _sync_mag_buttons(self) -> None:
        if hasattr(self, "btn_mag_low") and hasattr(self, "btn_mag_high"):
            self.btn_mag_low.blockSignals(True)
            self.btn_mag_high.blockSignals(True)
            self.btn_mag_low.setChecked(self._active_mag_role == "low")
            self.btn_mag_high.setChecked(self._active_mag_role == "high")
            self.btn_mag_low.blockSignals(False)
            self.btn_mag_high.blockSignals(False)

    def _read_calibrated_scale_for_serial(self, serial: str) -> Optional[float]:
        """读取指定相机序列号的已验证物理当量 (mm/px)，优先取 calibration_<SN>.json。"""
        sn = str(serial or "").strip()
        if not sn:
            return None
        cpath = self._data_root_dir() / "data" / f"calibration_{sn}.json"
        if cpath.exists():
            try:
                raw = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("is_valid", True):
                    mpp = float(raw.get("mm_per_pixel") or 0.0)
                    if mpp <= 0.0:
                        H = raw.get("H")
                        if isinstance(H, list) and len(H) >= 2 and len(H[0]) >= 2 and len(H[1]) >= 2:
                            sx = math.hypot(float(H[0][0]), float(H[1][0]))
                            sy = math.hypot(float(H[0][1]), float(H[1][1]))
                            mpp = 0.5 * (sx + sy)
                    if mpp > 0.0:
                        return mpp
            except Exception as exc:
                logger.debug("读取相机 %s 标定文件当量失败: %s", sn, exc)
        for sc in self._dual_camera_scales.values():
            if isinstance(sc, dict) and str(sc.get("scale_camera_serial") or "").strip() == sn:
                if bool(sc.get("calibration_verified", False)):
                    mpp = float(sc.get("mm_per_pixel") or 0.0)
                    if mpp > 0.0:
                        return mpp
        return None

    def _reconcile_dual_camera_roles_by_scale(self, sync_active_ui: bool = False) -> bool:
        """物理防呆校验：低倍大视野 mm/px 必然大于高倍小视野 mm/px，若检测到反置则自动纠正。"""
        low_sn = str(self._dual_camera_serials.get("low") or "").strip()
        high_sn = str(self._dual_camera_serials.get("high") or "").strip()
        if not low_sn or not high_sn or low_sn == high_sn:
            return False
        low_mpp = self._read_calibrated_scale_for_serial(low_sn)
        high_mpp = self._read_calibrated_scale_for_serial(high_sn)
        if low_mpp is None or high_mpp is None:
            return False
        if low_mpp * 1.3 >= high_mpp:
            return False

        # 检测到绑定反置：互换序列号、各自曝光与各自当量配置
        new_low_sn, new_high_sn = high_sn, low_sn
        self._dual_camera_serials["low"] = new_low_sn
        self._dual_camera_serials["high"] = new_high_sn

        old_exp_low = self._dual_camera_exposures_us.get("low")
        old_exp_high = self._dual_camera_exposures_us.get("high")
        if old_exp_low is not None or old_exp_high is not None:
            new_exp: Dict[str, float] = {}
            if old_exp_high is not None:
                new_exp["low"] = float(old_exp_high)
            if old_exp_low is not None:
                new_exp["high"] = float(old_exp_low)
            self._dual_camera_exposures_us = new_exp

        old_sc_low = self._dual_camera_scales.get("low")
        old_sc_high = self._dual_camera_scales.get("high")
        new_scales: Dict[str, Dict[str, Any]] = {}
        for sc in (old_sc_low, old_sc_high):
            if isinstance(sc, dict):
                sc_sn = str(sc.get("scale_camera_serial") or "").strip()
                if sc_sn == new_low_sn:
                    new_scales["low"] = sc
                elif sc_sn == new_high_sn:
                    new_scales["high"] = sc
        if not new_scales:
            if isinstance(old_sc_high, dict):
                new_scales["low"] = old_sc_high
            if isinstance(old_sc_low, dict):
                new_scales["high"] = old_sc_low
        self._dual_camera_scales = new_scales

        logger.warning(
            "检测到高低倍角色与标定当量相反，已按物理当量自动纠正：低倍=%s (%.5f mm/px) / 高倍=%s (%.5f mm/px)",
            new_low_sn,
            high_mpp,
            new_high_sn,
            low_mpp,
        )

        # 若当前已有在线取流相机，确保激活按钮与当前物理相机一致；若尚未打开相机，保持默认目标通道
        cur_open_sn = (
            str(self._hik_cam.get_device_identity().get("serial") or "").strip()
            if (self._hik_cam is not None and self._hik_cam.is_opened())
            else ""
        )
        if cur_open_sn == new_low_sn:
            self._active_mag_role = "low"
        elif cur_open_sn == new_high_sn:
            self._active_mag_role = "high"

        if sync_active_ui:
            sc = self._dual_camera_scales.get(self._active_mag_role)
            if isinstance(sc, dict) and "mm_per_pixel" in sc:
                self.spin_scale.blockSignals(True)
                self.spin_scale.setValue(float(sc["mm_per_pixel"]))
                self.spin_scale.blockSignals(False)
                self._calibration_verified = bool(sc.get("calibration_verified", False))
                self._scale_source = str(sc.get("scale_source", "uncalibrated"))
                self._scale_resolution = (int(sc.get("scale_width", 0)), int(sc.get("scale_height", 0)))
                self._scale_camera_serial = str(sc.get("scale_camera_serial", ""))
            self._sync_mag_buttons()
            if self._discovered_devices:
                self._populate_device_combo(self._discovered_devices, select_serial=cur_open_sn or self._active_serial_for_files())
            self._update_camera_badge()
        return True

    def _assign_dual_camera_roles(self, devs: List[Any]) -> None:
        self._discovered_devices = list(devs)
        raw_serials = [str(getattr(d, "serial", "") or "").strip() for d in devs]
        serials = list(dict.fromkeys(s for s in raw_serials if s))
        if len(serials) >= 2:
            low_sn = str(self._dual_camera_serials.get("low") or "").strip()
            high_sn = str(self._dual_camera_serials.get("high") or "").strip()
            if low_sn not in serials or high_sn not in serials or low_sn == high_sn:
                # Preserve any still-present assignment, fill missing slot with the other camera
                if low_sn in serials:
                    high_sn = next((s for s in serials if s != low_sn), "")
                elif high_sn in serials:
                    low_sn = next((s for s in serials if s != high_sn), "")
                else:
                    low_sn, high_sn = serials[0], serials[1]
                self._dual_camera_serials["low"] = low_sn
                self._dual_camera_serials["high"] = high_sn
            self._reconcile_dual_camera_roles_by_scale(sync_active_ui=False)
        elif len(serials) == 1:
            if not self._dual_camera_serials.get("low") and self._dual_camera_serials.get("high") != serials[0]:
                self._dual_camera_serials["low"] = serials[0]

    def _populate_device_combo(self, devs: List[Any], select_serial: str = "") -> None:
        self.combo_devices.blockSignals(True)
        self.combo_devices.clear()
        if not devs:
            self.combo_devices.addItem("未检测到在线海康相机")
            self.combo_devices.blockSignals(False)
            return
        sel_idx = 0
        for i, d in enumerate(devs):
            sn = str(getattr(d, "serial", "") or "")
            tag = self._role_label_for_serial(sn)
            tag_str = f"{tag} " if tag else ""
            self.combo_devices.addItem(f"[{d.index}] {tag_str}{d.model} ({d.ip})", d.index)
            if select_serial and sn == select_serial:
                sel_idx = i
        self.combo_devices.setCurrentIndex(sel_idx)
        self.combo_devices.blockSignals(False)

    def _save_active_channel_state(self) -> None:
        role = self._active_mag_role
        self._dual_camera_exposures_us[role] = float(self.spin_exposure.value()) * 1000.0
        if self._scale_source != "mock_sim":
            self._dual_camera_scales[role] = {
                "mm_per_pixel": float(self.spin_scale.value()),
                "calibration_verified": bool(self._calibration_verified),
                "scale_source": self._scale_source,
                "scale_width": int(self._scale_resolution[0]),
                "scale_height": int(self._scale_resolution[1]),
                "scale_camera_serial": self._scale_camera_serial,
                "outer_offset_um": float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0,
                "inner_offset_um": float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0,
            }

    def _restore_active_channel_state(self) -> None:
        role = self._active_mag_role
        self._calib_data = None
        if role in self._dual_camera_exposures_us:
            self.spin_exposure.blockSignals(True)
            self.spin_exposure.setValue(float(self._dual_camera_exposures_us[role]) / 1000.0)
            self.spin_exposure.blockSignals(False)
        sc = self._dual_camera_scales.get(role)
        if isinstance(sc, dict) and "mm_per_pixel" in sc:
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(float(sc["mm_per_pixel"]))
            self.spin_scale.blockSignals(False)
            self._calibration_verified = bool(sc.get("calibration_verified", False))
            self._scale_source = str(sc.get("scale_source", "uncalibrated"))
            self._scale_resolution = (int(sc.get("scale_width", 0)), int(sc.get("scale_height", 0)))
            self._scale_camera_serial = str(sc.get("scale_camera_serial", ""))
            if hasattr(self, "spin_outer_offset_um"):
                self.spin_outer_offset_um.blockSignals(True)
                self.spin_outer_offset_um.setValue(float(sc.get("outer_offset_um", 0.0)))
                self.spin_outer_offset_um.blockSignals(False)
            if hasattr(self, "spin_inner_offset_um"):
                self.spin_inner_offset_um.blockSignals(True)
                self.spin_inner_offset_um.setValue(float(sc.get("inner_offset_um", 0.0)))
                self.spin_inner_offset_um.blockSignals(False)
        else:
            self._calibration_verified = False
            self._scale_source = "uncalibrated"
            self._scale_resolution = (0, 0)
            self._scale_camera_serial = ""
            if hasattr(self, "spin_outer_offset_um"):
                self.spin_outer_offset_um.blockSignals(True)
                self.spin_outer_offset_um.setValue(0.0)
                self.spin_outer_offset_um.blockSignals(False)
            if hasattr(self, "spin_inner_offset_um"):
                self.spin_inner_offset_um.blockSignals(True)
                self.spin_inner_offset_um.setValue(0.0)
                self.spin_inner_offset_um.blockSignals(False)
        self._try_load_calibration_file()
        self._try_load_bg_reference()
        self._validate_calib_against_active_camera()

    def _find_device_by_serial(self, serial: str) -> Optional[Any]:
        sn = str(serial or "").strip()
        if not sn:
            return None
        for d in self._discovered_devices:
            if str(getattr(d, "serial", "") or "").strip() == sn:
                return d
        return None

    def _set_mag_switch_controls_enabled(self, enabled: bool) -> None:
        locked = bool(getattr(self, "_operator_locked", False))
        for attr in ("btn_mag_low", "btn_mag_high", "btn_mag_swap", "btn_connect", "btn_enum"):
            w = getattr(self, attr, None)
            if w is not None:
                if attr == "btn_mag_swap" and locked:
                    w.setEnabled(False)
                else:
                    w.setEnabled(enabled)

    def _switch_mag_role(self, role: str) -> None:
        if role not in ("low", "high") or self._closing:
            return
        if self._switch_mag_thread is not None and self._switch_mag_thread.isRunning():
            self._sync_mag_buttons()
            self.statusBar().showMessage("正在切换倍率通道，请稍候...")
            return
        role_cn = "低倍 (大视野)" if role == "low" else "高倍 (精细)"
        target_sn = str(self._dual_camera_serials.get(role) or "").strip()
        cur_open_sn = (
            str(self._hik_cam.get_device_identity().get("serial") or "").strip()
            if (self._hik_cam is not None and self._hik_cam.is_opened())
            else ""
        )
        if target_sn and cur_open_sn == target_sn and self._grab_thread is not None:
            self._active_mag_role = role
            self._sync_mag_buttons()
            self.statusBar().showMessage(f"当前已处于 {role_cn} 通道 (SN:{cur_open_sn})")
            return

        self._save_active_channel_state()
        self._active_mag_role = role
        self._sync_mag_buttons()

        if not target_sn and not self._discovered_devices:
            self._restore_active_channel_state()
            self._save_user_prefs()
            self._update_camera_badge()
            self.statusBar().showMessage(f"已切换至 {role_cn} 配置（当前未检测到对应相机，请点击「扫描相机」）")
            return

        # Detach grab thread reference on main thread; switch stream in background using resident dual handles
        old_grab = self._grab_thread
        self._grab_thread = None
        old_cam = self._hik_cam
        if old_cam is not None and old_cam.is_opened() and cur_open_sn and cur_open_sn not in self._dual_hik_cams:
            self._dual_hik_cams[cur_open_sn] = old_cam
        resident_target = self._dual_hik_cams.get(target_sn) if target_sn else None
        exp_from_role = self._dual_camera_exposures_us.get(role)
        exp_us = float(exp_from_role) if exp_from_role is not None else float(self.spin_exposure.value()) * 1000.0

        self._set_mag_switch_controls_enabled(False)
        mode_hint = "热切" if (resident_target is not None and resident_target.is_opened()) else "连接"
        self.statusBar().showMessage(f"正在{mode_hint}至 {role_cn} (SN:{target_sn or '--'})...")

        class _SwitchMagWorker(QThread):
            finished_switch = pyqtSignal(str, object, bool, float, str)

            def __init__(self, parent=None) -> None:
                super().__init__(parent)

            def run(self) -> None:
                t0 = time.perf_counter()
                try:
                    if old_grab is not None:
                        if not old_grab.stop(timeout_ms=2500, emergency=True):
                            self.finished_switch.emit(role, None, False, 0.0, "当前采集线程未能及时退出，请稍后重试")
                            return
                    # 方案 A：旧相机仅停流（StopGrabbing），保留控制句柄常驻热备，不销毁句柄
                    if old_cam is not None and old_cam.is_opened() and old_cam is not resident_target:
                        old_cam.stop_grabbing()

                    if not target_sn:
                        self.finished_switch.emit(role, None, False, 0.0, "未配置该倍率通道的相机序列号，请先点击「扫描相机」")
                        return

                    # 优先走常驻热备句柄：直接恢复曝光 + StartGrabbing（省去 EnumDevices/Open/GetOptimalPacketSize）
                    if resident_target is not None and resident_target.is_opened() and resident_target.is_connected():
                        if resident_target.is_trigger_mode():
                            resident_target.set_trigger_mode(False)
                        resident_target.set_exposure(exp_us)
                        resident_target.start_grabbing()
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        self.finished_switch.emit(role, resident_target, True, elapsed_ms, "")
                        return

                    # 兜底冷开（如第二路相机后续才插上或之前已断开），打开后自动缓存供后续热切
                    new_cam = resident_target if resident_target is not None else HikMVSCamera()
                    new_cam.open(
                        device_index=0,
                        exposure_us=exp_us,
                        stream_mode="full",
                        trigger_mode=False,
                        target_serial=target_sn,
                        start_grab=True,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.finished_switch.emit(role, new_cam, False, elapsed_ms, "")
                except Exception as exc:
                    self.finished_switch.emit(role, None, False, 0.0, str(exc))

        worker = _SwitchMagWorker(self)
        worker.finished_switch.connect(self._on_switch_mag_finished, Qt.QueuedConnection)
        worker.finished.connect(self._on_switch_mag_thread_done)
        self._switch_mag_thread = worker
        worker.start()

    def _on_switch_mag_thread_done(self) -> None:
        sender = self.sender()
        if sender is self._switch_mag_thread:
            self._switch_mag_thread = None

    def _on_switch_mag_finished(
        self, role: str, target_cam: Any, hot_switched: bool, elapsed_ms: float, err: str
    ) -> None:
        self._set_mag_switch_controls_enabled(True)
        if self._closing:
            if target_cam is not None and target_cam not in self._dual_hik_cams.values() and target_cam is not self._hik_cam:
                try:
                    target_cam.close()
                except Exception:
                    pass
            return
        role_cn = "低倍 (大视野)" if role == "low" else "高倍 (精细)"
        if err or target_cam is None:
            self._update_camera_badge()
            self.btn_connect.setText("连接取流")
            self.statusBar().showMessage(f"切换{role_cn}失败: {err}")
            QMessageBox.warning(self, f"切换{role_cn}失败", err or "未能打开目标相机")
            return

        target_sn = str(self._dual_camera_serials.get(role) or "").strip()
        self._hik_cam = target_cam
        if target_sn:
            self._dual_hik_cams[target_sn] = target_cam
        self._camera_disconnected = False
        # Restore target channel state AFTER the new camera is active
        self._restore_active_channel_state()
        self._populate_device_combo(self._discovered_devices, select_serial=target_sn)
        self._start_grab_thread(per_part_mode=False)
        self.btn_connect.setText("断开相机")
        self._save_user_prefs()
        self._update_camera_badge()
        ident = target_cam.get_device_identity()
        model = ident.get("model", "CAMERA")
        ip = ident.get("ip", "")
        tag = "双句柄热切" if hot_switched else "连接"
        self.statusBar().showMessage(
            f"已{tag}至 {role_cn}：{model} (SN:{target_sn}, {ip})，耗时 {elapsed_ms:.0f} ms，共工作距无需调焦"
        )

    def _swap_dual_mag_roles(self) -> None:
        low_sn = str(self._dual_camera_serials.get("low") or "")
        high_sn = str(self._dual_camera_serials.get("high") or "")
        low_mpp = self._read_calibrated_scale_for_serial(low_sn)
        high_mpp = self._read_calibrated_scale_for_serial(high_sn)
        if low_mpp is not None and high_mpp is not None and low_mpp > high_mpp * 1.3:
            reply = QMessageBox.warning(
                self,
                "高低倍绑定已校验正确",
                f"当前高低倍绑定已与标定当量一致：\n"
                f"• 低倍 (大视野): SN={low_sn} ({low_mpp:.5f} mm/px)\n"
                f"• 高倍 (精细): SN={high_sn} ({high_mpp:.5f} mm/px)\n\n"
                f"强行互换会导致视野与按钮相反（重启时系统也会按标定当量自动纠正）。\n"
                f"仅在物理拆装互换了高低倍相机后才需重新标定，确定仍要互换吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
        else:
            reply = QMessageBox.question(
                self,
                "确认互换高低倍角色",
                f"确定要互换低倍 / 高倍对应的相机序列号吗？\n"
                f"当前：低倍={low_sn or '--'} / 高倍={high_sn or '--'}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
        self._dual_camera_serials["low"], self._dual_camera_serials["high"] = high_sn, low_sn
        self._dual_camera_exposures_us = {
            "low": self._dual_camera_exposures_us.get("high", float(self.spin_exposure.value()) * 1000.0),
            "high": self._dual_camera_exposures_us.get("low", float(self.spin_exposure.value()) * 1000.0),
        }
        self._dual_camera_scales = {
            k: v for k, v in (
                ("low", self._dual_camera_scales.get("high")),
                ("high", self._dual_camera_scales.get("low")),
            ) if isinstance(v, dict)
        }
        # Flip active role label so the currently streaming hardware stays active immediately
        self._active_mag_role = "high" if self._active_mag_role == "low" else "low"
        self._sync_mag_buttons()
        cur_sn = self._active_serial_for_files()
        self._populate_device_combo(self._discovered_devices, select_serial=cur_sn)
        self._save_user_prefs()
        self._update_camera_badge()
        self.statusBar().showMessage(
            f"已互换高低倍角色：低倍={self._dual_camera_serials['low'] or '--'} / 高倍={self._dual_camera_serials['high'] or '--'}"
        )

    def _on_auto_connect_finished(self, cam: Any, cams_by_sn: Any, devs: Any, err: str) -> None:
        if self._closing or self._grab_thread is not None:
            to_close = []
            if cam is not None and cam is not self._hik_cam:
                to_close.append(cam)
            if isinstance(cams_by_sn, dict):
                for c in cams_by_sn.values():
                    if c is not None and c is not self._hik_cam and c not in to_close:
                        to_close.append(c)
            for c in to_close:
                try:
                    c.close()
                except Exception as exc:
                    logger.debug("关闭临时相机连接时忽略异常: %s", exc)
            return

        if err:
            logger.info("[AutoCam] 后台自动连接跳过: %s", err)
            if self._hik_cam is None and cam is not None:
                self._hik_cam = cam
            if self._current_frame is None:
                self._load_mock_scene()
            self._update_camera_badge()
            self.statusBar().showMessage("未连接海康相机，已进入演示/离线模式")
            return

        if isinstance(cams_by_sn, dict):
            self._dual_hik_cams.update(cams_by_sn)
        if self._hik_cam is None and cam is not None:
            self._hik_cam = cam

        if not devs:
            self._populate_device_combo([])
            if self._current_frame is None:
                self._load_mock_scene()
            self._update_camera_badge()
            self.statusBar().showMessage("未检测到在线海康相机，已加载仿真场景")
            return

        self._assign_dual_camera_roles(devs)
        opened_sn = str(self._hik_cam.get_device_identity().get("serial") or "") if self._hik_cam.is_opened() else ""
        if opened_sn:
            self._dual_hik_cams[opened_sn] = self._hik_cam
        if opened_sn == self._dual_camera_serials.get("high") and opened_sn:
            self._active_mag_role = "high"
        elif opened_sn == self._dual_camera_serials.get("low") and opened_sn:
            self._active_mag_role = "low"
        self._sync_mag_buttons()
        self._restore_active_channel_state()
        self._populate_device_combo(devs, select_serial=opened_sn)
        self._save_user_prefs()
        self._start_grab_thread(per_part_mode=False)
        self.btn_connect.setText("断开相机")
        self._update_camera_badge()
        role_cn = "高倍" if self._active_mag_role == "high" else "低倍"
        if len(devs) >= 2:
            hot_cnt = sum(1 for c in self._dual_hik_cams.values() if c is not None and c.is_opened())
            hot_note = "（双句柄热备就绪，瞬切可用）" if hot_cnt >= 2 else ""
            self.statusBar().showMessage(
                f"已识别双倍率远心镜头{hot_note}：低倍={self._dual_camera_serials['low']} / 高倍={self._dual_camera_serials['high']}，当前取流 [{role_cn}] (SN:{opened_sn})"
            )
        else:
            self.statusBar().showMessage(f"已自动连接 {devs[0].model} ({devs[0].ip}) 实时取流中...")

    def _auto_connect_hik_camera(self) -> bool:
        try:
            if self._hik_cam is None:
                self._hik_cam = HikMVSCamera()
            devs = self._hik_cam.enum_devices()
            self.combo_devices.clear()
            if not devs:
                self.combo_devices.addItem("未检测到在线海康相机")
                return False
            for d in devs:
                self.combo_devices.addItem(f"[{d.index}] {d.model} ({d.ip})", d.index)
            self._hik_cam.open(device_index=0, exposure_us=float(self.spin_exposure.value()) * 1000.0, stream_mode="full", trigger_mode=False)
            self._validate_calib_against_active_camera()
            self._start_grab_thread(per_part_mode=False)
            self.btn_connect.setText("断开相机")
            self._update_camera_badge()
            self.statusBar().showMessage(f"已自动连接 {devs[0].model} ({devs[0].ip}) 实时取流中...")
            return True
        except Exception as exc:
            logger.info("[AutoCam] 自动连接跳过: %s", exc)
            return False

    def _enum_hik_cameras(self) -> None:
        try:
            if self._hik_cam is None:
                self._hik_cam = HikMVSCamera()
            devs = self._hik_cam.enum_devices()
            self._assign_dual_camera_roles(devs)
            cur_sn = self._active_serial_for_files()
            self._populate_device_combo(devs, select_serial=cur_sn)
            self._save_user_prefs()
            if len(devs) >= 2:
                self.statusBar().showMessage(
                    f"扫描到 {len(devs)} 台海康相机（双倍率组）：低倍={self._dual_camera_serials['low']} / 高倍={self._dual_camera_serials['high']}"
                )
            else:
                self.statusBar().showMessage(f"扫描到 {len(devs)} 台海康相机")
        except Exception as exc:
            QMessageBox.warning(self, "MVS 扫描失败", str(exc))

    def _toggle_hik_camera(self) -> None:
        if self._camera_disconnected:
            self._reconnect_hik_camera()
            return
        if self._grab_thread is not None:
            if not self._stop_grab_thread():
                QMessageBox.warning(self, "提示", "线程正在退出，请稍后再试")
                return
            self._close_all_hik_cams()
            self._camera_disconnected = False
            self.btn_connect.setText("连接取流")
            self._update_camera_badge()
            self.statusBar().showMessage("已断开海康相机（双倍率句柄已全部释放）")
            return

        if self.combo_devices.count() == 0:
            self._enum_hik_cameras()
        dev_idx = self.combo_devices.currentData()
        if dev_idx is None:
            return
        try:
            if self._hik_cam is None:
                self._hik_cam = HikMVSCamera()
            self._hik_cam.open(device_index=int(dev_idx), exposure_us=float(self.spin_exposure.value()) * 1000.0, stream_mode="full", trigger_mode=False)
            opened_sn = str(self._hik_cam.get_device_identity().get("serial") or "").strip()
            if opened_sn:
                self._dual_hik_cams[opened_sn] = self._hik_cam
            self._validate_calib_against_active_camera()
            self._start_grab_thread(per_part_mode=False)
            self.btn_connect.setText("断开相机")
            self._update_camera_badge()
            self.statusBar().showMessage("海康相机后台异步取流中...")
        except Exception as exc:
            QMessageBox.critical(self, "连接相机失败", str(exc))

    # ------------------------------------------------------------------
    # 模式 C & D：真实软触发单次测量 & 逐件连续检测
    # ------------------------------------------------------------------
    def _build_task_metadata(self, source_mode: str) -> TaskMetadata:
        """Freeze camera, calibration, and recipe traceability metadata at task submission time."""
        cam_model, cam_serial = self._active_camera_identity()
        if source_mode == "simulation_demo":
            cam_model, cam_serial = "VirtualMockCamera", ""
        calib_ver = self._calib_data.version if self._calib_data is not None else ""
        return TaskMetadata(
            source_mode=source_mode,
            camera_model=cam_model,
            camera_serial=cam_serial,
            calib_source=self._scale_source,
            calib_version=calib_ver,
            recipe_name=self._current_recipe_name,
            recipe_version=self._current_recipe_version,
            algorithm_version=ALGORITHM_VERSION,
        )

    def _trigger_single_measure(self) -> None:
        if self._closing:
            self.statusBar().showMessage("系统正在退出，拒绝接收新触发任务")
            return
        self._task_counter += 1
        tid = self._task_counter
        snap = self._push_snapshot()

        if self._hik_cam is not None and self._hik_cam.is_opened():
            try:
                if self._grab_thread is not None and not self._grab_thread._per_part_mode:
                    if not self._stop_grab_thread():
                        self.statusBar().showMessage(f"任务 #{tid} 未被接受：采集线程未能切换至逐件模式")
                        return
                    self._hik_cam.set_trigger_mode(True)
                    self._start_grab_thread(per_part_mode=True)
                elif self._grab_thread is None:
                    self._hik_cam.set_trigger_mode(True)
                    self._start_grab_thread(per_part_mode=True)
                meta = self._build_task_metadata("real_camera")
                t_frames = 1 if self._continuous_trigger_timer.isActive() else 3
                accepted = self._grab_thread.enqueue_trigger(
                    tid, snap, source_mode="real_camera", metadata=meta, temporal_frames=t_frames
                )
                if not accepted:
                    self.statusBar().showMessage(f"任务 #{tid} 未被接受（队列满或采集线程已停止）")
            except Exception as exc:
                QMessageBox.critical(self, "软触发失败", str(exc))
        else:
            # 虚拟相机离线软触发路径：交由独立 FormalMeasureWorker 异步执行，且显式标记为仿真演示模式
            if not self._mock_cam.is_opened():
                self._mock_cam.open()
            frame_obj = self._mock_cam.software_trigger()
            bgr = frame_obj.to_bgr_uint8()
            self._current_frame = bgr
            self._sync_worker_resources()
            meta = self._build_task_metadata("simulation_demo")
            done_ev = threading.Event() if QThread.currentThread().loopLevel() == 0 else None
            accepted = self._formal_worker.enqueue_task(
                tid,
                bgr,
                snap,
                source_mode="simulation_demo",
                record_history=True,
                done_event=done_ev,
                metadata=meta,
            )
            if not accepted:
                self.statusBar().showMessage(f"任务 #{tid} 未被接受（正式测量队列满或工作线程已停止）")
                return
            if done_ev is not None:
                done_ev.wait(timeout=10.0)
                app = QApplication.instance()
                if app is not None:
                    app.processEvents()

    def _toggle_continuous_trigger(self, checked: bool) -> None:
        if checked:
            self.chk_realtime.setChecked(False)
            if self._hik_cam is not None and self._hik_cam.is_opened():
                self._stop_grab_thread()
                self._hik_cam.set_trigger_mode(True)
                self._start_grab_thread(per_part_mode=True)
            interval = int(self.combo_trig_interval.currentData() or 500)
            self._continuous_trigger_timer.start(interval)
            self.btn_cont_trig.setText("⏹ 停止逐件")
            self.statusBar().showMessage(f"逐件连续检测运行中 (触发间隔 {interval} ms)...")
        else:
            self._continuous_trigger_timer.stop()
            self.btn_cont_trig.setText("🔁 逐件连续")
            if self._hik_cam is not None and self._hik_cam.is_opened():
                self._stop_grab_thread()
                self._hik_cam.set_trigger_mode(False)
                self._start_grab_thread(per_part_mode=False)
            self.statusBar().showMessage("逐件连续检测已停止，恢复预览")

    def _on_continuous_trigger_tick(self) -> None:
        self._trigger_single_measure()

    def _append_memory_history(self, summary: Dict[str, Any]) -> None:
        self._inspection_history.append(summary)
        if len(self._inspection_history) > self._max_memory_history:
            del self._inspection_history[: len(self._inspection_history) - self._max_memory_history]

    def _active_camera_identity(self) -> Tuple[str, str]:
        if self._hik_cam is not None and self._hik_cam.is_opened():
            ident = self._hik_cam.get_device_identity()
            return ident.get("model", ""), ident.get("serial", "")
        return "VirtualMockCamera", ""

    def _on_formal_measure_result(self, pkg: Dict[str, Any]) -> None:
        if pkg.get("record_history", True):
            self._on_triggered_result(pkg)
            return
        if pkg.get("type") in ("trigger_error", "trigger_cancelled"):
            self.statusBar().showMessage(f"测量任务 #{pkg.get('task_id')} 未完成: {pkg.get('error', '')}")
            return
        self._cached_pixmap = QPixmap.fromImage(pkg["qimg"])
        self._apply_scaled_pixmap(smooth=True)
        self._update_measure_panels(
            pkg["results"], pkg["yolo_dets"], pkg["ng_results"],
            pkg["use_measure"], pkg["use_yolo"], pkg["ng_mode"],
            pkg["elapsed_ms"], is_live=False, task_id=pkg.get("task_id"),
            warning=str(pkg.get("warning") or ""),
        )

    def _on_triggered_result(self, pkg: Dict[str, Any]) -> None:
        meta = pkg.get("metadata")
        if not isinstance(meta, TaskMetadata):
            # Fallback only for synthetic unit-test dicts passed directly without worker submission
            meta = TaskMetadata(source_mode=str(pkg.get("source_mode", "real_camera")))
        source_mode = meta.source_mode
        is_demo = source_mode == "simulation_demo"
        ts_str = str(pkg.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
        task_id = int(pkg.get("task_id") or 0)
        already_persisted = bool(pkg.get("persisted", False))

        pkg_type = pkg.get("type")
        if pkg_type in ("trigger_error", "trigger_cancelled"):
            status_code = "CANCELLED" if pkg_type == "trigger_cancelled" else "ERROR"
            err_txt = str(pkg.get("error", ""))
            if is_demo:
                self._demo_err += 1
            else:
                self._cum_err += 1
            if not already_persisted and not self._history_store.is_closed:
                self._history_store.record_task(
                    task_id=task_id,
                    overall_status=status_code,
                    results=[],
                    elapsed_ms=0.0,
                    source_mode=meta.source_mode,
                    camera_model=meta.camera_model,
                    camera_serial=meta.camera_serial,
                    calib_source=meta.calib_source,
                    calib_version=meta.calib_version,
                    recipe_name=meta.recipe_name,
                    error_message=err_txt,
                    timestamp=ts_str,
                )
            self._append_memory_history(
                {
                    "task_id": task_id,
                    "timestamp": ts_str,
                    "source_mode": source_mode,
                    "overall_status": status_code,
                    "elapsed_ms": 0.0,
                    "part_count": 0,
                    "error_message": err_txt,
                }
            )
            if not self._closing:
                prefix = "[仿真演示] " if is_demo else ""
                self.statusBar().showMessage(f"{prefix}触发任务 #{task_id} [{status_code}]: {err_txt}")
            return

        results: List[WorkpieceResult] = pkg["results"]
        overall_status = str(pkg.get("overall_status") or compute_overall_status(results))

        if is_demo:
            if overall_status == "ERROR":
                self._demo_err += 1
            elif overall_status == "NG":
                self._demo_ng += 1
            elif overall_status == "OK":
                self._demo_ok += 1
            else:
                self._demo_measured += 1
        else:
            if overall_status == "ERROR":
                self._cum_err += 1
            elif overall_status == "NG":
                self._cum_ng += 1
            elif overall_status == "OK":
                self._cum_ok += 1
            else:
                self._cum_measured += 1

        if not already_persisted and not self._history_store.is_closed:
            self._history_store.record_task(
                task_id=task_id,
                overall_status=overall_status,
                results=results,
                elapsed_ms=float(pkg["elapsed_ms"]),
                source_mode=meta.source_mode,
                camera_model=meta.camera_model,
                camera_serial=meta.camera_serial,
                calib_source=meta.calib_source,
                calib_version=meta.calib_version,
                recipe_name=meta.recipe_name,
                error_message="; ".join(r.error_message for r in results if r.error_message),
                timestamp=ts_str,
            )
        self._append_memory_history(
            {
                "task_id": task_id,
                "timestamp": ts_str,
                "source_mode": source_mode,
                "overall_status": overall_status,
                "elapsed_ms": float(pkg["elapsed_ms"]),
                "part_count": len(results),
            }
        )
        if self._closing:
            return
        self._current_frame = pkg["raw"]
        self._cached_pixmap = QPixmap.fromImage(pkg["qimg"])
        self._apply_scaled_pixmap(smooth=True)
        self._update_measure_panels(
            results, pkg["yolo_dets"], pkg["ng_results"],
            pkg["use_measure"], pkg["use_yolo"], pkg["ng_mode"],
            pkg["elapsed_ms"], is_live=False, task_id=task_id,
        )
        if self._repeat_active:
            self._record_repeatability_sample(results)
        if results:
            complete = [r for r in results if not r.touches_border]
            spc_wp = complete[0] if complete else results[0]
            for it in spc_wp.items:
                if it.actual_mm is not None and it.role == "required":
                    self.spc_widget.add_sample(it.name, it.actual_mm, lsl=it.lsl, usl=it.usl)
        if hasattr(self, "history_table"):
            self._refresh_history_table()
        if is_demo:
            self.statusBar().showMessage(
                f"[仿真演示模式] 任务 #{task_id} 完成 ({overall_status})，不计入实机产线累计统计"
            )

    # ------------------------------------------------------------------
    # 阶段六：悬停坐标、操作员锁、N 次重复性统计
    # ------------------------------------------------------------------
    def _on_canvas_hover(self, nx: float, ny: float) -> None:
        if self._current_frame is None:
            self._update_fov_pixel_labels()
            return
        fh, fw = self._current_frame.shape[:2]
        u = max(0, min(fw - 1, int(nx * fw)))
        v = max(0, min(fh - 1, int(ny * fh)))
        pix = self._current_frame[v, u]
        gray_val = int(round(float(np.mean(pix)))) if self._current_frame.ndim == 3 else int(pix)
        fov_txt = self._format_fov_pixel_text()
        if self._calibration_verified:
            if (
                self._calib_data is not None
                and self._calib_data.is_valid
                and self._calib_data.homography is not None
                and self._calib_data.matches_resolution(fw, fh)
            ):
                pt_w = CameraCalibrator.pixels_to_world_batch(
                    np.array([[float(u), float(v)]]),
                    self._calib_data,
                    already_undistorted=bool(self.chk_undistort.isChecked()),
                )[0]
                x_mm, y_mm = float(pt_w[0]), float(pt_w[1])
            else:
                sc = float(self.spin_scale.value())
                x_mm, y_mm = u * sc, v * sc
            self.lbl_cursor_coord.setText(f"{fov_txt} | 灰度: {gray_val} | 物理: ({x_mm:.3f}, {y_mm:.3f}) mm")
            if hasattr(self, "lbl_ws_coord"):
                self.lbl_ws_coord.setText(f"{fov_txt} | 物理 X: {x_mm:.2f}  Y: {y_mm:.2f} mm")
        else:
            self.lbl_cursor_coord.setText(f"{fov_txt} | 灰度: {gray_val} | 物理: -- (未标定)")
            if hasattr(self, "lbl_ws_coord"):
                self.lbl_ws_coord.setText(f"{fov_txt} | 灰度 {gray_val}")

    def _on_canvas_hover_left(self) -> None:
        self._update_fov_pixel_labels()

    def set_operator_mode(self, locked: bool) -> None:
        """切换操作员/工程师模式：锁定标定当量、标定按钮、公差表与最小面积防止现场误改。"""
        self._operator_locked = bool(locked)
        editable = not self._operator_locked
        self.btn_eng_lock.blockSignals(True)
        self.btn_eng_lock.setChecked(self._operator_locked)
        self.btn_eng_lock.setText("🔒 操作员模式(已锁定)" if self._operator_locked else "🔓 工程师模式")
        self.btn_eng_lock.blockSignals(False)

        for w in (
            self.spin_scale,
            self.spin_calib_sq,
            self.chk_dark,
            self.chk_manual_thresh,
            self.slider_thresh,
            self.btn_capture_bg,
            self.chk_center_crop,
            self.spin_center_crop,
            self.spin_outer_offset_um,
            self.spin_inner_offset_um,
            self.btn_gauge_offset_calib,
            self.btn_mag_swap,
            self.spin_area,
            self.chk_tolerance,
            self.btn_set_nominal_from_meas,
            self.btn_calib_chess,
            self.btn_multi_calib,
            self.chk_realtime_calib,
            self.btn_add_line_cal,
            self.btn_add_arc_cal,
            self.btn_add_circle_cal,
            self.btn_clear_calipers,
            self.combo_cal_polarity,
            self.combo_cal_selection,
            self.spin_cal_rays,
            self.spin_cal_thresh,
            self.chk_cal_inward,
            self.spin_cal_angle,
            self.spin_cal_dim1,
            self.spin_cal_dim2,
            self.spin_cal_arc_span,
            self.combo_virt_type,
            self.combo_virt_p1,
            self.combo_virt_p2,
            self.combo_virt_sol,
            self.btn_add_virtual,
            self.btn_clear_virtual,
            self.combo_datum_a,
            self.combo_datum_b,
            self.combo_gdt_metric,
            self.combo_gdt_target,
            self.spin_gdt_tol,
            self.spin_gdt_x0,
            self.spin_gdt_y0,
            self.spin_gdt_ang,
            self.btn_add_gdt,
            self.btn_clear_gdt,
        ):
            w.setEnabled(editable)
        self._refresh_caliper_overlay()
        self.tol_table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
            if editable
            else QAbstractItemView.NoEditTriggers
        )
        for row in range(self.tol_table.rowCount()):
            cw = self.tol_table.cellWidget(row, 6)
            if cw is not None:
                cw.setEnabled(editable)
        self.statusBar().showMessage(
            "已切换为【操作员模式】：标定与公差参数已锁定" if self._operator_locked else "已切换为【工程师模式】：允许编辑标定与公差"
        )

    def _start_repeatability_test(self) -> None:
        self._repeat_target_n = int(self.spin_repeat_n.value())
        self._repeat_samples = []
        self._repeat_active = True
        self.btn_repeat_run.setEnabled(False)
        self.btn_repeat_stop.setEnabled(True)
        self.lbl_repeat_report.setText(f"重复性测试进行中: 0 / {self._repeat_target_n} ...")
        if not self._continuous_trigger_timer.isActive():
            self._toggle_continuous_trigger(True)

    def _stop_repeatability_test(self, cancelled: bool = False) -> None:
        self._repeat_active = False
        self.btn_repeat_run.setEnabled(True)
        self.btn_repeat_stop.setEnabled(False)
        if self._continuous_trigger_timer.isActive():
            self._toggle_continuous_trigger(False)
        stats = compute_repeatability_stats(self._repeat_samples)
        if not stats:
            self.lbl_repeat_report.setText("重复性测试已停止：暂无有效样本")
            return
        lines = [
            f"重复性完成 ({len(self._repeat_samples)}/{self._repeat_target_n} 次"
            + (" · 已手动停止):" if cancelled else "):")
        ]
        for name, st in stats.items():
            lines.append(
                f"{name}: 均值={st['mean']:.4f} | 极差={st['range']:.4f} | Std={st['std']:.5f}"
            )
        self.lbl_repeat_report.setText("\n".join(lines))

    def _record_repeatability_sample(self, results: List[WorkpieceResult]) -> None:
        if results:
            complete = [r for r in results if not r.touches_border]
            main_part = complete[0] if complete else results[0]
            sample = {
                it.name: float(it.actual_mm)
                for it in main_part.items
                if it.actual_mm is not None
            }
            if sample:
                self._repeat_samples.append(sample)
        done_n = len(self._repeat_samples)
        if done_n >= self._repeat_target_n:
            self._stop_repeatability_test(cancelled=False)
        else:
            self.lbl_repeat_report.setText(f"重复性测试进行中: {done_n} / {self._repeat_target_n} ...")

    # ------------------------------------------------------------------
    # 画布渲染 & 预览结果处理
    # ------------------------------------------------------------------
    def _fit_image_pane_to_resolution(self, img_w: int, img_h: int, force: bool = False) -> None:
        if img_w <= 0 or img_h <= 0:
            return
        if hasattr(self, "image_viewport"):
            self.image_viewport.set_aspect_resolution(img_w, img_h)
        if not hasattr(self, "workspace_splitter"):
            return
        res = (int(img_w), int(img_h))
        if not force and getattr(self, "_last_canvas_res", None) == res:
            return
        self._last_canvas_res = res
        total_w = self.workspace_splitter.width() - self.workspace_splitter.handleWidth()
        h_pane = self.workspace_splitter.height()
        if h_pane < 120 or total_w < 540:
            return
        target_w = int(round(h_pane * (float(img_w) / float(img_h))))
        # Never squish CAD preview below 260px
        target_w = max(260, min(total_w - 260, target_w))
        cur_sizes = self.workspace_splitter.sizes()
        if not cur_sizes or abs(cur_sizes[0] - target_w) > 4:
            self.workspace_splitter.setSizes([target_w, max(260, total_w - target_w)])

    def _render_canvas(self, bgr: np.ndarray) -> None:
        if bgr is not None:
            h, w = bgr.shape[:2]
            if hasattr(self, "lbl_res_badge"):
                self.lbl_res_badge.setText(f"{w} × {h}")
            self._fit_image_pane_to_resolution(w, h)
        vis = FrameProcessor._draw_crosshair(bgr, self.chk_crosshair.isChecked())
        self._cached_pixmap = QPixmap.fromImage(bgr_to_qimage(vis))
        self._apply_scaled_pixmap(smooth=True)
        self._update_fov_pixel_labels()

    def _apply_scaled_pixmap(self, smooth: bool = False) -> None:
        if self._cached_pixmap is None:
            return
        if self.image_label.width() <= 10 or self.image_label.height() <= 10:
            return
        self.image_label.setPixmap(self._cached_pixmap)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._cached_pixmap is not None:
            self._fit_image_pane_to_resolution(
                self._cached_pixmap.width(), self._cached_pixmap.height(), force=True
            )
            self._apply_scaled_pixmap(smooth=False)
            self._smooth_resize_timer.start(80)
        self._update_fov_pixel_labels()

    def _sync_cad_canvas_overlay(self) -> None:
        if not hasattr(self, "image_label"):
            return
        full_sz = (
            (int(self._current_frame.shape[1]), int(self._current_frame.shape[0]))
            if self._current_frame is not None
            else (0, 0)
        )
        scale_mm_px = float(self.spin_scale.value()) if hasattr(self, "spin_scale") else 0.0
        self.image_label.set_cad_overlay(
            self._last_results,
            enabled=self.chk_canvas_dims.isChecked() if hasattr(self, "chk_canvas_dims") else True,
            mm_per_pixel=scale_mm_px,
            full_img_size=full_sz,
        )

    def _on_center_crop_changed(self) -> None:
        self._push_snapshot()
        self._save_user_prefs()
        if self._current_frame is not None:
            self._run_flash_measure(is_live=False)

    def _on_toggle_cad_dims(self) -> None:
        self._sync_cad_canvas_overlay()
        self._push_snapshot()

    def _clear_cad_overlay(self) -> None:
        self._last_results = []
        if hasattr(self, "image_label"):
            self.image_label.set_cad_overlay([], enabled=False)
        if hasattr(self, "cad_preview") and self._current_frame is not None:
            h, w = self._current_frame.shape[:2]
            self.cad_preview.set_results([], (w, h), mm_per_pixel=0.0, physical_mode=False)

    def _on_work_mode_changed(self) -> None:
        mode = self.combo_work_mode.currentData()
        if mode == "calib":
            self.chk_realtime.blockSignals(True)
            self.chk_realtime.setChecked(False)
            self.chk_realtime.blockSignals(False)
            self._clear_cad_overlay()
            self.chk_realtime_calib.setChecked(True)
            self.statusBar().showMessage("已切换至【棋盘格标定模式】（工件测量已暂停）")
        else:
            self.chk_realtime_calib.setChecked(False)
            if self._calib_active:
                self._cancel_multi_angle_calib()
            self.statusBar().showMessage("已切换至【工件测量模式】")
        self._push_snapshot()

    def _on_realtime_toggled(self) -> None:
        if self.chk_realtime.isChecked():
            self._freeze_canvas = False
            self.combo_work_mode.blockSignals(True)
            self.combo_work_mode.setCurrentIndex(0)
            self.combo_work_mode.blockSignals(False)
            self.chk_realtime_calib.setChecked(False)
            if self._continuous_trigger_timer.isActive():
                self.btn_cont_trig.setChecked(False)
                self._toggle_continuous_trigger(False)
            self._push_snapshot()
            self._run_flash_measure(is_live=False)
        else:
            self._push_snapshot()

    def _on_realtime_calib_toggled(self) -> None:
        if self.chk_realtime_calib.isChecked():
            self._freeze_canvas = False
            self.chk_realtime.setChecked(False)
            self._clear_cad_overlay()
            self.combo_work_mode.blockSignals(True)
            self.combo_work_mode.setCurrentIndex(1)
            self.combo_work_mode.blockSignals(False)
            self._push_snapshot()
            self._run_realtime_chessboard_calib()
        else:
            self.combo_work_mode.blockSignals(True)
            self.combo_work_mode.setCurrentIndex(0)
            self.combo_work_mode.blockSignals(False)
            self._sync_params()

    def _on_worker_result(self, _unused=None) -> None:
        if self._grab_thread is None:
            return
        pkg = self._grab_thread.pop_latest_pkg()
        if pkg is None:
            return

        frame = pkg["raw"]
        self._current_frame = frame
        if self._auto_exp_steps > 0:
            self._step_auto_exposure(frame)
        self._fps_cnt += 1
        now = time.perf_counter()
        if now - self._fps_ts >= 1.0:
            self._current_fps = self._fps_cnt / (now - self._fps_ts)
            self._fps_cnt = 0
            self._fps_ts = now
            h, w = frame.shape[:2]
            if hasattr(self, "lbl_res_badge"):
                self.lbl_res_badge.setText(f"{w} × {h}")
            if hasattr(self, "lbl_status_perf"):
                self.lbl_status_perf.setText(f"帧率: {self._current_fps:.1f} fps")
            if not self._calib_active and not self.chk_realtime_calib.isChecked():
                sub = frame[::16, ::16]
                g_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
                bg_med = float(np.percentile(g_sub, 88))
                if self.chk_dark.isChecked():
                    if bg_med < 78.0:
                        bg_hint = f"⚠️ 背光灰度: {bg_med:.0f} (未开底光或过暗)"
                    elif bg_med >= 240.0:
                        bg_hint = f"⚠️ 背光灰度: {bg_med:.0f} (过曝死白，建议点自动曝光)"
                    elif 185.0 <= bg_med <= 210.0:
                        bg_hint = f"背光灰度: {bg_med:.0f} (最佳)"
                    else:
                        bg_hint = f"背光灰度: {bg_med:.0f}"
                else:
                    bg_hint = f"亮区灰度: {bg_med:.0f}"
                self.statusBar().showMessage(f"实时取流中 | {bg_hint}")

        ptype = pkg["type"]
        if ptype == "frozen":
            return

        self._cached_pixmap = QPixmap.fromImage(pkg["qimg"])
        self._apply_scaled_pixmap(smooth=False)

        if ptype == "calib_preview":
            if pkg["found"]:
                g = pkg["grid"]
                self.statusBar().showMessage(f"已检测到完整棋盘格 ({g[0]}x{g[1]})，可以点击「采集角度」")
            else:
                self.statusBar().showMessage("未检测到完整棋盘格网格，请调整位置使完整方格矩阵落入视野内")
        elif ptype == "rt_calib":
            self._clear_cad_overlay()
            if pkg["ok"]:
                scale, desc = pkg["scale"], pkg["desc"]
                self.spin_scale.blockSignals(True)
                self.spin_scale.setValue(scale)
                self.spin_scale.blockSignals(False)
                self._calibration_verified = True
                self._scale_source = "chessboard_quick"
                if self._hik_cam is not None and self._hik_cam.is_opened():
                    self._scale_resolution = self._hik_cam.get_resolution()
                    self._scale_camera_serial = self._hik_cam.get_device_identity().get("serial", "")
                self._push_snapshot()
                self.lbl_live_dims.setText(f"实时棋盘格估算\n{desc}\n像素当量: {scale:.5f} mm/px")
                self.statusBar().showMessage(f"实时标定中 [{desc}] -> {scale:.5f} mm/px")
            else:
                self.lbl_live_dims.setText("实时棋盘格估算\n未检测到足够完整黑格...")
        elif ptype == "measure":
            self._update_measure_panels(
                pkg["results"], pkg["yolo_dets"], pkg["ng_results"],
                pkg["use_measure"], pkg["use_yolo"], pkg["ng_mode"],
                pkg["elapsed_ms"], is_live=True,
                warning=str(pkg.get("warning") or ""),
            )

    # ------------------------------------------------------------------
    # 标定流程
    # ------------------------------------------------------------------
    def _run_realtime_chessboard_calib(self) -> None:
        if self._current_frame is None:
            return
        from flash_measure.calibration.telecentric_calib import calibrate_pixel_scale_by_chessboard

        try:
            scale, desc, vis = calibrate_pixel_scale_by_chessboard(
                self._current_frame, square_size_mm=self._calib_sq_mm, fast_live=True
            )
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(scale)
            self.spin_scale.blockSignals(False)
            self._calibration_verified = True
            self._push_snapshot()
            self._render_canvas(vis)
            self.lbl_live_dims.setText(f"实时棋盘格估算\n{desc}\n像素当量: {scale:.5f} mm/px")
            self.statusBar().showMessage(f"实时标定中 [{desc}] -> {scale:.5f} mm/px")
        except Exception as exc:
            logger.debug("实时棋盘格估算失败: %s", exc)
            self._render_canvas(self._current_frame)
            self.lbl_live_dims.setText("实时棋盘格估算\n未检测到足够完整黑格...")

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择检测图片", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        if not path:
            return
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        except Exception as exc:
            logger.warning("读取图片失败 (%s): %s", path, exc)
            img = None
        if img is None:
            QMessageBox.warning(self, "打开失败", f"无法读取图片文件：\n{path}")
            return
        self._current_frame = img
        self._run_flash_measure(is_live=False)

    def _load_mock_scene(self) -> None:
        scene_key = self.combo_mock_scene.currentData() if hasattr(self, "combo_mock_scene") else "legacy_batch"
        if scene_key == "legacy_batch" or scene_key is None:
            self._current_frame = generate_flash_test_image()
            self._calibration_verified = True
            self._scale_source = "mock_sim"
            self._scale_resolution = (1600, 1200)
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(0.05)
            self.spin_scale.blockSignals(False)
        else:
            if not self._mock_cam.is_opened():
                self._mock_cam.open()
            is_ng = scene_key == "ng_part"
            ptype = "rect_stamping" if scene_key in ("rect_stamping", "ng_part") else scene_key
            if ptype == "flange_connector":
                frame, _ = self._mock_cam.render_part_deterministic("flange_connector", is_ng=False, angle_deg=35.0, offset_x_mm=2.0, offset_y_mm=-1.5)
            else:
                frame, _ = self._mock_cam.render_part_deterministic("rect_stamping", is_ng=is_ng, angle_deg=22.0, offset_x_mm=1.5, offset_y_mm=1.0)
            self._current_frame = frame.to_bgr_uint8()
            approx_scale = self._mock_cam.fov_width_mm / float(self._mock_cam.width)
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(approx_scale)
            self.spin_scale.blockSignals(False)
            self._calibration_verified = True
            self._scale_source = "mock_sim"
            self._scale_resolution = (self._mock_cam.width, self._mock_cam.height)
        self._update_calib_status_label()
        self._push_snapshot()
        self._run_flash_measure(is_live=False)

    def _on_edge_offset_changed(self) -> None:
        out_um = float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0
        in_um = float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0
        if self._calib_data is not None:
            self._calib_data.outer_offset_um = out_um
            self._calib_data.inner_offset_um = in_um
            try:
                CameraCalibrator.save_calibration(self._calib_data, str(self._calib_file_path()))
            except Exception as exc:
                logger.debug("保存偏置至标定文件跳过: %s", exc)
        self._save_active_channel_state()
        self._update_calib_status_label()
        self._push_snapshot()
        self._save_user_prefs()
        if (not self.chk_realtime.isChecked() or self._grab_thread is None) and self._current_frame is not None and not self._calib_active:
            self._run_flash_measure(is_live=False)

    def _calibrate_edge_offset_by_gauge(self) -> None:
        """放入千分尺/环规已知真值的标准件，自动测量光学裸值并一键反算内外径光学边缘偏置 (µm)。"""
        if self._current_frame is None:
            QMessageBox.information(self, "提示", "请先在载物台上放入标准环规/量块并采集图像。")
            return
        if not self._calibration_verified and self._calib_data is None:
            QMessageBox.warning(self, "提示", "请先完成棋盘格标定确认物理当量，再用标准件微调边缘偏置。")
            return

        # Measure raw optical dimensions with zero edge offset
        crop_r = (
            float(self.spin_center_crop.value()) / 100.0
            if hasattr(self, "chk_center_crop") and self.chk_center_crop.isChecked()
            else 1.0
        )
        proc = FrameProcessor._apply_center_crop(self._current_frame, crop_r)
        did_undist = False
        if (
            self.chk_undistort.isChecked()
            and self.chk_undistort.isEnabled()
            and self._calib_data is not None
            and not np.allclose(self._calib_data.dist_coeffs, 0.0)
        ):
            proc = self._calibrator.undistort_image(proc, self._calib_data)
            did_undist = True
        az = FlashAnalyzer(
            mm_per_pixel=float(self.spin_scale.value()),
            min_area_px=float(self.spin_area.value()),
            dark_on_light=self.chk_dark.isChecked(),
            manual_thresh=int(self.slider_thresh.value()) if self.chk_manual_thresh.isChecked() else None,
            calib_data=self._calib_data,
            calibration_verified=True,
            already_undistorted=did_undist,
            outer_offset_um=0.0,
            inner_offset_um=0.0,
        )
        parts = [p for p in az.analyze(proc) if p.status != "CALIBRATION_BOARD_DETECTED"]
        if not parts:
            QMessageBox.warning(self, "未检出标准件", "当前画面未检测到有效标准件轮廓，请检查背光与零件位置。")
            return

        part = parts[0]
        outer_names = ("外圆直径", "对边宽 (S)", "外弧直径", "外廓短边")
        inner_names = ("内圆直径", "内孔直径", "内弧直径")
        raw_outer = next((it for it in part.items if it.name in outer_names and it.actual_mm is not None), None)
        raw_inner = next((it for it in part.items if it.name in inner_names and it.actual_mm is not None), None)
        if raw_outer is None and raw_inner is None:
            QMessageBox.warning(self, "未提取到内外径特征", "未能从标准件提取到有效外径/外宽或内孔特征。")
            return

        changed_msgs: List[str] = []
        if raw_outer is not None and raw_outer.actual_mm is not None:
            true_out, ok_o = QInputDialog.getDouble(
                self,
                "标准件外径/外宽校准",
                f"检测到 [{part.shape_type}] {raw_outer.name} 光学裸测值 = {raw_outer.actual_mm:.4f} mm\n"
                f"请输入千分尺/证书标准真值 (mm):",
                float(raw_outer.actual_mm),
                0.05,
                500.0,
                4,
            )
            if ok_o:
                off_o_um = float(np.clip((true_out - float(raw_outer.actual_mm)) * 1000.0, -250.0, 250.0))
                self.spin_outer_offset_um.blockSignals(True)
                self.spin_outer_offset_um.setValue(off_o_um)
                self.spin_outer_offset_um.blockSignals(False)
                changed_msgs.append(f"外边缘偏置: {off_o_um:+.1f} µm ({raw_outer.actual_mm:.4f} -> {true_out:.4f} mm)")

        if raw_inner is not None and raw_inner.actual_mm is not None:
            true_in, ok_i = QInputDialog.getDouble(
                self,
                "标准件内孔直径校准",
                f"检测到 [{part.shape_type}] {raw_inner.name} 光学裸测值 = {raw_inner.actual_mm:.4f} mm\n"
                f"请输入塞规/环规证书标准真值 (mm，无内孔真值可点取消跳过):",
                float(raw_inner.actual_mm),
                0.05,
                500.0,
                4,
            )
            if ok_i:
                off_i_um = float(np.clip((true_in - float(raw_inner.actual_mm)) * 1000.0, -250.0, 250.0))
                self.spin_inner_offset_um.blockSignals(True)
                self.spin_inner_offset_um.setValue(off_i_um)
                self.spin_inner_offset_um.blockSignals(False)
                changed_msgs.append(f"内孔偏置: {off_i_um:+.1f} µm ({raw_inner.actual_mm:.4f} -> {true_in:.4f} mm)")

        if changed_msgs:
            self._on_edge_offset_changed()
            self._run_flash_measure(is_live=False)
            self.statusBar().showMessage("标准件边缘偏置校准已生效: " + " | ".join(changed_msgs))

    def _calibrate_by_chessboard(self) -> None:
        if self._current_frame is None:
            QMessageBox.information(self, "提示", "请先采集或打开一张棋盘格标定板图像。")
            return
        sq_mm, ok = QInputDialog.getDouble(
            self, "棋盘格当量 + 全视野 2D 畸变网格标定", "请输入棋盘格单个方格的物理边长 (mm):", self._calib_sq_mm, 0.05, 100.0, 3
        )
        if not ok:
            return
        from flash_measure.calibration.telecentric_calib import calibrate_2d_lut_by_chessboard

        try:
            crop_r = (
                float(self.spin_center_crop.value()) / 100.0
                if hasattr(self, "chk_center_crop") and self.chk_center_crop.isChecked()
                else 1.0
            )
            work_frame = FrameProcessor._apply_center_crop(self._current_frame, crop_r)
            ident = self._hik_cam.get_device_identity() if self._hik_cam and self._hik_cam.is_opened() else {}
            out_um = float(self.spin_outer_offset_um.value()) if hasattr(self, "spin_outer_offset_um") else 0.0
            in_um = float(self.spin_inner_offset_um.value()) if hasattr(self, "spin_inner_offset_um") else 0.0

            scale, desc, vis, calib_lut = calibrate_2d_lut_by_chessboard(
                work_frame,
                square_size_mm=sq_mm,
                camera_source="HikMVSCamera" if ident else "LocalImages",
                camera_model=ident.get("model", ""),
                camera_serial=ident.get("serial", ""),
                outer_offset_um=out_um,
                inner_offset_um=in_um,
            )
            self.spin_scale.blockSignals(True)
            self.spin_scale.setValue(scale)
            self.spin_scale.blockSignals(False)
            self._calib_sq_mm = sq_mm
            if hasattr(self, "spin_calib_sq"):
                self.spin_calib_sq.blockSignals(True)
                self.spin_calib_sq.setValue(sq_mm)
                self.spin_calib_sq.blockSignals(False)
                self.chk_realtime_calib.setText(f"实时棋盘格({sq_mm:g}mm)")

            if calib_lut is not None:
                CameraCalibrator.save_calibration(calib_lut, str(self._calib_file_path()))
                self._apply_loaded_calibration(calib_lut)
            else:
                self._calib_data = None
                self._calibration_verified = True
                self._scale_source = "chessboard_quick"
                h, w = work_frame.shape[:2]
                self._scale_resolution = (w, h)
                if ident:
                    self._scale_camera_serial = ident.get("serial", "")

            if not self.chk_realtime_calib.isChecked():
                self._freeze_canvas = True
                self.chk_realtime.setChecked(False)
            self._clear_cad_overlay()
            self._save_active_channel_state()
            self._reconcile_dual_camera_roles_by_scale(sync_active_ui=True)
            self._save_user_prefs()
            self._push_snapshot()
            self._update_calib_status_label()
            self._render_canvas(vis)
            self.lbl_live_dims.setText(f"全视野棋盘格标定完成\n{desc}\n当量: {scale:.5f} mm/px")
            self.statusBar().showMessage(f"标定完成 [{desc}] -> {scale:.5f} mm/px（已保存至当前倍率通道）")
        except Exception as exc:
            QMessageBox.warning(self, "棋盘格标定失败", str(exc))

    def _start_multi_angle_calib(self) -> None:
        sq_mm, ok = QInputDialog.getDouble(
            self, "多角度内参 + Homography 标定", "请输入棋盘格单个方格的物理边长 (mm):", self._calib_sq_mm, 0.05, 100.0, 3
        )
        if not ok:
            return
        self._calib_active = True
        self._calib_samples = []
        self._calib_raw_frames = []
        self._calib_grid = (0, 0)
        self._calib_sq_mm = sq_mm
        if hasattr(self, "spin_calib_sq"):
            self.spin_calib_sq.blockSignals(True)
            self.spin_calib_sq.setValue(sq_mm)
            self.spin_calib_sq.blockSignals(False)
            self.chk_realtime_calib.setText(f"实时棋盘格({sq_mm:g}mm)")
        self.lbl_calib_guide.setText(self.CALIB_GUIDES[0])
        self.lbl_calib_guide.setStyleSheet("color: #b45309; font-weight: bold; font-size: 11px;")
        self.btn_capture_angle.setText("📸 采集 (0/12)")
        self.btn_capture_angle.show()
        self.btn_cancel_calib.show()
        self.btn_multi_calib.setEnabled(False)
        self._push_snapshot()
        if self._current_frame is not None:
            self._preview_calib_corners(self._current_frame)

    def _cancel_multi_angle_calib(self) -> None:
        self._calib_active = False
        self._calib_samples = []
        self._calib_raw_frames = []
        self._update_calib_status_label()
        self.btn_capture_angle.hide()
        self.btn_cancel_calib.hide()
        self.btn_multi_calib.setEnabled(True)
        self._push_snapshot()

    def _preview_calib_corners(self, frame: np.ndarray) -> None:
        from flash_measure.calibration.telecentric_calib import detect_chessboard_corners_fast

        pref = self._calib_grid if self._calib_grid != (0, 0) else None
        found, grid, corners = detect_chessboard_corners_fast(frame, preferred_grid=pref)
        vis = frame.copy()
        if found and corners is not None:
            cv2.drawChessboardCorners(vis, grid, corners, True)
            self.statusBar().showMessage(f"已检测到完整棋盘格 ({grid[0]}x{grid[1]})，可以点击「采集角度」")
        else:
            self.statusBar().showMessage("未检测到完整棋盘格网格，请调整位置使完整方格矩阵落入视野内")
        self._render_canvas(vis)

    def _capture_calib_angle(self) -> None:
        if self._current_frame is None:
            return
        from flash_measure.calibration.telecentric_calib import detect_chessboard_corners_fast

        pref = self._calib_grid if self._calib_grid != (0, 0) else None
        found, grid, corners = detect_chessboard_corners_fast(self._current_frame, preferred_grid=pref)
        if not found or corners is None:
            QMessageBox.warning(self, "未检测到完整网格", "当前画面未检测到完整棋盘格角点网格。")
            return

        if self._calib_grid == (0, 0):
            self._calib_grid = grid
            h, w = self._current_frame.shape[:2]
            self._calib_img_size = (w, h)
        elif grid != self._calib_grid:
            QMessageBox.warning(self, "网格尺寸不一致", f"本次识别到 {grid}，与第1张 {self._calib_grid} 不一致。")
            return

        self._calib_samples.append(corners)
        self._calib_raw_frames.append(self._current_frame.copy())
        cnt = len(self._calib_samples)
        if cnt < len(self.CALIB_GUIDES):
            self.btn_capture_angle.setText(f"📸 采集 ({cnt}/12)")
            self.lbl_calib_guide.setText(self.CALIB_GUIDES[cnt])
            self._preview_calib_corners(self._current_frame)
            return

        try:
            cols, rows = self._calib_grid
            ident = self._hik_cam.get_device_identity() if self._hik_cam and self._hik_cam.is_opened() else {}
            calib = self._calibrator.full_calibrate(
                images=self._calib_raw_frames,
                rows=rows,
                cols=cols,
                square_size_mm=self._calib_sq_mm,
                plane_image=self._calib_raw_frames[0],
                camera_source="HikMVSCamera" if ident else "LocalImages",
                camera_model=ident.get("model", ""),
                camera_serial=ident.get("serial", ""),
            )
            CameraCalibrator.save_calibration(calib, str(self._calib_file_path()))
            self._apply_loaded_calibration(calib)
            self._save_active_channel_state()
            self._reconcile_dual_camera_roles_by_scale(sync_active_ui=True)
            self._save_user_prefs()
            self._cancel_multi_angle_calib()
            QMessageBox.information(
                self,
                "多角度 + Homography 标定成功",
                f"已完成 {calib.valid_image_count} 张标定！\n"
                f"平均重投影误差: {calib.mean_reprojection_error_px:.4f} px\n"
                f"RMS 重投影误差: {calib.rms_reprojection_error_px:.4f} px\n"
                f"平面 Homography 误差: {calib.homography_reprojection_error_mm:.5f} mm",
            )
        except Exception as exc:
            QMessageBox.critical(self, "标定求解失败", str(exc))

    # ------------------------------------------------------------------
    # YOLO 模型管理
    # ------------------------------------------------------------------
    def _weights_dir(self) -> Path:
        return self._root_dir() / "weights"

    def _refresh_yolo_model_list(self) -> None:
        self.combo_yolo_model.blockSignals(True)
        self.combo_yolo_model.clear()
        wdir = self._weights_dir()
        if wdir.exists():
            for p in sorted(wdir.glob("*.pt"), key=lambda x: x.name):
                label = "YOLO26s (yolo26s.pt)" if p.name == "yolo26s.pt" else (
                    "YOLOv8s (yolov8s.pt)" if p.name == "yolov8s.pt" else p.name
                )
                self.combo_yolo_model.addItem(label, str(p))
        if self.combo_yolo_model.count() == 0:
            self.combo_yolo_model.addItem("未发现 weights/*.pt", None)
        self.combo_yolo_model.blockSignals(False)

    def _ensure_yolo_loaded(self, force_reload: bool = False) -> bool:
        pt_path = self.combo_yolo_model.currentData()
        if not pt_path:
            return False
        if (
            not force_reload
            and self._yolo_inspector is not None
            and getattr(self._yolo_inspector, "weights_path", "") == str(Path(pt_path))
        ):
            return True
        try:
            self.lbl_yolo_status.setText(f"正在加载 {Path(pt_path).name}...")
            app = QApplication.instance()
            if app is not None:
                app.processEvents()
            self._yolo_inspector = YOLODefectInspector(pt_path)
            self._sync_worker_resources()
            self.lbl_yolo_status.setText(f"模型: {Path(pt_path).name} (已就绪)")
            self.lbl_yolo_status.setStyleSheet("color: #1a7f37; font-size: 11px;")
            return True
        except Exception as exc:
            self.lbl_yolo_status.setText(f"加载失败: {exc}")
            return False

    def _on_detect_mode_changed(self) -> None:
        if self.combo_mode.currentIndex() in (1, 2):
            self._ensure_yolo_loaded(force_reload=False)
        self._push_snapshot()
        self._run_flash_measure(is_live=False)

    def _on_yolo_model_changed(self) -> None:
        pt_path = self.combo_yolo_model.currentData()
        if not pt_path:
            return
        if self.combo_mode.currentIndex() in (1, 2) or self._yolo_inspector is not None:
            if self._ensure_yolo_loaded(force_reload=True) and self.combo_mode.currentIndex() in (1, 2):
                self._run_flash_measure(is_live=False)
        else:
            self.lbl_yolo_status.setText(f"模型: {Path(pt_path).name} (按需加载)")
            self.lbl_yolo_status.setStyleSheet("color: #94a3b8; font-size: 11px;")

    def _auto_load_default_yolo(self) -> None:
        self._refresh_yolo_model_list()
        pt_path = self.combo_yolo_model.currentData()
        if not pt_path:
            return
        if self.combo_mode.currentIndex() in (1, 2):
            self._ensure_yolo_loaded(force_reload=False)
        else:
            self.lbl_yolo_status.setText(f"模型: {Path(pt_path).name} (按需加载)")
            self.lbl_yolo_status.setStyleSheet("color: #94a3b8; font-size: 11px;")

    def _choose_yolo_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO 权重文件", str(self._weights_dir()), "PyTorch Weights (*.pt)")
        if not path:
            return
        try:
            self._yolo_inspector = YOLODefectInspector(path)
            self._sync_worker_resources()
            name = Path(path).name
            self.combo_yolo_model.blockSignals(True)
            idx = self.combo_yolo_model.findData(path)
            if idx < 0:
                self.combo_yolo_model.addItem(f"自定义 ({name})", path)
                idx = self.combo_yolo_model.count() - 1
            self.combo_yolo_model.setCurrentIndex(idx)
            self.combo_yolo_model.blockSignals(False)
            self.lbl_yolo_status.setText(f"模型: {name} (已就绪)")
            self._run_flash_measure(is_live=False)
        except Exception as exc:
            QMessageBox.critical(self, "YOLO 加载失败", str(exc))

    # ------------------------------------------------------------------
    # 单次一键闪测 & UI 更新
    # ------------------------------------------------------------------
    def _run_flash_measure(self, is_live: bool = False) -> None:
        if self._current_frame is None or self._closing:
            return
        self._freeze_canvas = False
        self._sync_worker_resources()
        snap = self._push_snapshot()
        self._task_counter += 1
        tid = self._task_counter
        is_real_cam = self._hik_cam is not None and self._hik_cam.is_opened()
        src_mode = "real_camera" if is_real_cam else "offline_file"
        meta = self._build_task_metadata(src_mode)

        measure_frame: Optional[np.ndarray] = None
        if (
            not is_live
            and is_real_cam
            and self._grab_thread is not None
            and not getattr(self._grab_thread, "_per_part_mode", False)
        ):
            measure_frame, _fused_n = self._grab_thread.get_synthesized_recent_frame(max_frames=4)
        if measure_frame is None:
            measure_frame = self._current_frame.copy()

        done_ev = threading.Event() if QThread.currentThread().loopLevel() == 0 else None
        accepted = self._formal_worker.enqueue_task(
            tid,
            measure_frame,
            snap,
            source_mode=src_mode,
            record_history=False,
            done_event=done_ev,
            metadata=meta,
        )
        if not accepted:
            self.statusBar().showMessage(f"一键闪测任务 #{tid} 未被接受（队列满或工作线程已停止）")
            return
        if done_ev is not None:
            done_ev.wait(timeout=10.0)
            app = QApplication.instance()
            if app is not None:
                app.processEvents()

    def _update_cad_view(self) -> None:
        if self._current_frame is None:
            return
        h, w = self._current_frame.shape[:2]
        self.cad_preview.set_results(
            self._last_results,
            (w, h),
            calib_data=self._calib_data,
            mm_per_pixel=float(self.spin_scale.value()) if self._calibration_verified else 0.0,
            physical_mode=self.chk_cad_phys.isChecked(),
        )
        if self._dxf_entities_aligned:
            self._update_dxf_deviation_map()

    def _update_zoom_crop_for_part(self, part: Optional[WorkpieceResult]) -> None:
        if part is None or part.outer_contour is None or self._current_frame is None:
            return
        bx, by, bw, bh = cv2.boundingRect(part.outer_contour)
        pad = max(20, int(max(bw, bh) * 0.15))
        fh, fw = self._current_frame.shape[:2]
        crop = self._current_frame[
            max(0, by - pad) : min(fh, by + bh + pad),
            max(0, bx - pad) : min(fw, bx + bw + pad),
        ]
        if crop.size > 0:
            self.zoom_label.setPixmap(QPixmap.fromImage(bgr_to_qimage(crop, max_w=0)))

    def _highlight_part(self, part_id: int, feature_name: str = "") -> None:
        self._selected_part_id = part_id
        self.cad_preview.set_selected_part(part_id, feature_key=feature_name)
        if self._current_frame is None:
            return
        fh, fw = self._current_frame.shape[:2]
        if fw <= 0 or fh <= 0:
            return
        target = next((r for r in self._last_results if r.part_id == part_id), None)
        if target is None:
            self.image_label.set_highlight_overlay(None)
            return
        bbox_norm = None
        if target.outer_contour is not None:
            bx, by, bw, bh = cv2.boundingRect(target.outer_contour)
            bbox_norm = (bx / float(fw), by / float(fh), bw / float(fw), bh / float(fh))
        center_norm = (target.center_px[0] / float(fw), target.center_px[1] / float(fh))
        lbl = f"#{part_id} {feature_name}".strip()
        self.image_label.set_highlight_overlay(part_id, center_norm=center_norm, bbox_norm=bbox_norm, label=lbl)
        self._update_zoom_crop_for_part(target)

    def _on_cad_part_clicked(self, part_id: int) -> None:
        """CAD 点击工件 -> 高亮 CAD、更新属性面板并选中右侧测量列表对应行。"""
        self._highlight_part(part_id)
        target = next((r for r in self._last_results if r.part_id == part_id), None)
        if target is not None:
            phys_txt = (
                f"({target.physical_center_mm[0]:.2f}, {target.physical_center_mm[1]:.2f}) mm"
                if target.physical_center_mm and self._calibration_verified
                else "--"
            )
            self.lbl_prop_detail.setText(
                f"选中对象: #{target.part_id} ({target.shape_type}) [{target.status}]\n"
                f"坐标来源: {target.coord_source}\n"
                f"中心像素: ({target.center_px[0]:.1f}, {target.center_px[1]:.1f})\n"
                f"中心物理: {phys_txt}\n"
                f"旋转角度: {target.angle_deg:.2f}° | 内孔: {len(target.inner_contours)}"
                + (f"\n告警: {target.error_message}" if target.error_message else "")
            )
        prefix = f"#{part_id}"
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if it and it.text() == prefix:
                self.table.selectRow(row)
                self.table.scrollToItem(it)
                break
        for row in range(self.task_table.rowCount()):
            it = self.task_table.item(row, 0)
            if it and it.text() == prefix:
                self.task_table.selectRow(row)
                break

    def _on_task_row_clicked(self, row: int, _col: int) -> None:
        item = self.task_table.item(row, 0)
        if item and item.text().startswith("#"):
            try:
                pid = int(item.text()[1:])
                self._highlight_part(pid)
                target = next((r for r in self._last_results if r.part_id == pid), None)
                if target is not None and self._current_frame is not None:
                    fh, fw = self._current_frame.shape[:2]
                    if fw > 0 and fh > 0:
                        self.image_label.focus_on_norm(target.center_px[0] / fw, target.center_px[1] / fh, target_zoom=2.2)
            except ValueError:
                pass

    def _on_result_row_clicked(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        feat_item = self.table.item(row, 1)
        if item and item.text().startswith("#"):
            try:
                pid = int(item.text()[1:])
                fname = feat_item.text() if feat_item else ""
                self._highlight_part(pid, fname)
                target = next((r for r in self._last_results if r.part_id == pid), None)
                if target is not None and self._current_frame is not None:
                    fh, fw = self._current_frame.shape[:2]
                    if fw > 0 and fh > 0:
                        fx, fy = target.center_px
                        if ("内圆" in fname or "内孔" in fname or "孔" in fname) and target.hole_details:
                            fx = float(target.hole_details[0].get("cx_px", fx))
                            fy = float(target.hole_details[0].get("cy_px", fy))
                        self.image_label.focus_on_norm(fx / fw, fy / fh, target_zoom=2.6)
            except ValueError:
                pass

    def _import_dxf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入 DXF 工程图纸", str(self._root_dir()), "DXF (*.dxf)")
        if not path:
            return
        try:
            cnt = self.load_dxf_file(path, auto_align=True)
            if cnt == 0:
                QMessageBox.information(self, "提示", "DXF 文件中未解析到 LINE/CIRCLE/ARC/LWPOLYLINE 图元")
                return
            self.statusBar().showMessage(f"已导入并对齐 DXF 图纸 ({cnt} 个图元): {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "DXF 导入失败", str(exc))

    def load_dxf_file(self, path: str | Path, auto_align: bool = True) -> int:
        """Load DXF entities, optionally auto-align to active workpiece, and update deviation map."""
        entities = parse_dxf_file(path)
        self._dxf_entities_raw = list(entities)
        if not entities:
            self._dxf_entities_aligned = []
            self._dxf_deviation_map = None
            self.cad_preview.set_dxf_overlay([])
            return 0
        if auto_align and self._last_results:
            self.align_dxf_to_current_part()
        else:
            self._dxf_entities_aligned = list(entities)
            self.cad_preview.set_dxf_overlay(self._dxf_entities_aligned)
            self._update_dxf_deviation_map()
        return len(entities)

    def _current_contour_mm(self) -> np.ndarray:
        """Extract selected (or primary) workpiece outer contour in physical mm coordinates."""
        if not self._last_results:
            return np.zeros((0, 2), dtype=np.float64)
        part = None
        if self._selected_part_id is not None:
            part = next((r for r in self._last_results if r.part_id == self._selected_part_id), None)
        if part is None:
            part = self._last_results[0]
        if part.outer_contour is None or len(part.outer_contour) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        pts_px = part.outer_contour.reshape(-1, 2).astype(np.float64)
        scale_mm = float(self.spin_scale.value()) if self.spin_scale.value() > 0 else 0.05
        return pixels_to_world_mm(
            pts_px,
            self._calib_data if self._calibration_verified else None,
            mm_per_pixel=scale_mm,
            already_undistorted=self.chk_undistort.isChecked() and self.chk_undistort.isEnabled(),
        )

    def align_dxf_to_current_part(self) -> bool:
        """Align raw DXF drawing centroid onto the active workpiece contour in physical mm."""
        if not self._dxf_entities_raw:
            return False
        contour_mm = self._current_contour_mm()
        if len(contour_mm) > 0:
            aligned, _offset = auto_align_dxf_to_contour(self._dxf_entities_raw, contour_mm)
            self._dxf_entities_aligned = aligned
        else:
            self._dxf_entities_aligned = list(self._dxf_entities_raw)
        self.cad_preview.set_dxf_overlay(self._dxf_entities_aligned)
        self._update_dxf_deviation_map()
        return True

    def _update_dxf_deviation_map(self) -> Optional[DeviationMapResult]:
        if not self._dxf_entities_aligned:
            self._dxf_deviation_map = None
            self.cad_preview.set_deviation_map(None)
            return None
        contour_mm = self._current_contour_mm()
        if len(contour_mm) == 0:
            self._dxf_deviation_map = None
            self.cad_preview.set_deviation_map(None)
            return None
        tol_abs = float(self.spin_gdt_tol.value()) if hasattr(self, "spin_gdt_tol") else 0.05
        dm = compute_contour_deviation_map(
            contour_mm,
            self._dxf_entities_aligned,
            tol_plus_mm=tol_abs,
            tol_minus_mm=-tol_abs,
            max_samples=360,
        )
        self._dxf_deviation_map = dm
        self.cad_preview.set_deviation_map(dm)
        return dm

    def _on_cad_program_mode_toggled(self, state: int) -> None:
        enabled = bool(state)
        self.cad_preview.set_cad_program_mode(enabled)
        if enabled:
            self.statusBar().showMessage("CAD 点选编程模式已开启：悬停高亮 DXF 图元，点击自动生成匹配卡尺与公差")

    def _on_whisker_scale_changed(self, value: int) -> None:
        self.lbl_whisker_scale.setText(f"{int(value)}x")
        self.cad_preview.set_whisker_scale(float(value))

    def program_dxf_entity(
        self,
        entity_index: int,
        click_wx: Optional[float] = None,
        click_wy: Optional[float] = None,
        search_band_mm: float = 0.5,
        confirm_dialog: bool = False,
    ) -> Optional[DXFProgramProposal]:
        """Auto-generate a matched caliper + nominal tolerance from an aligned DXF entity."""
        if self._operator_locked:
            self.statusBar().showMessage("操作员锁定模式下禁止 CAD 点选编程修改卡尺与公差")
            return None
        if entity_index < 0 or entity_index >= len(self._dxf_entities_aligned):
            return None
        ent = self._dxf_entities_aligned[entity_index]
        fixture = self._current_fixture_pose()
        is_arc = (ent.kind == "arc" or (ent.kind == "polyline" and not ent.closed)) and ent.radius > 0
        prefix = "Circle" if ent.kind == "circle" else ("Arc" if is_arc else "Line")
        cal_id = f"{prefix}_{len(self._calipers) + 1}"
        proposal = create_caliper_from_dxf_entity(
            ent,
            entity_index=entity_index,
            fixture=fixture,
            caliper_id=cal_id,
            search_band_mm=search_band_mm,
            click_world_mm=(click_wx, click_wy) if click_wx is not None and click_wy is not None else None,
        )
        if confirm_dialog:
            reply = QMessageBox.question(
                self,
                "CAD 点选自动编程",
                f"{proposal.summary_text}\n\n是否追加至当前测量卡尺并写入理论标准值 ({proposal.nominal_mm:.3f} mm)？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply != QMessageBox.Yes:
                return None

        self._calipers.append(proposal.caliper)
        self._selected_caliper_id = proposal.caliper.caliper_id
        tol_abs = float(self.spin_gdt_tol.value()) if hasattr(self, "spin_gdt_tol") else 0.05
        self._tolerances[proposal.feature_key] = ToleranceSpec(
            nominal=proposal.nominal_mm,
            tol_plus=tol_abs,
            tol_minus=-tol_abs,
        )
        self._feature_roles[proposal.feature_key] = "required"
        self._refresh_tolerance_table()
        self._sync_caliper_panel_from_selected()
        self._evaluate_calipers(update_table=True)
        self.statusBar().showMessage(f"CAD 点选编程已追加: {proposal.summary_text}")
        return proposal

    def _on_dxf_entity_clicked(self, entity_index: int, wx: float, wy: float) -> None:
        self.program_dxf_entity(entity_index, click_wx=wx, click_wy=wy, confirm_dialog=True)

    def _clear_dxf(self) -> None:
        self._dxf_entities_raw = []
        self._dxf_entities_aligned = []
        self._dxf_deviation_map = None
        self.cad_preview.set_dxf_overlay([])
        self.cad_preview.set_deviation_map(None)
        self.statusBar().showMessage("已清除 DXF 叠加图纸与偏差色谱")

    def _refresh_history_table(self) -> None:
        if self._history_store.is_closed or not hasattr(self, "history_table"):
            return
        rows = self._history_store.load_recent_tasks(limit=80)
        self.history_table.setUpdatesEnabled(False)
        self.history_table.setRowCount(0)
        for rec in reversed(rows):
            r = self.history_table.rowCount()
            self.history_table.insertRow(r)
            img_name = Path(rec.get("image_path") or "").name or "--"
            vals = [
                f"#{rec.get('task_id')}",
                str(rec.get("timestamp", ""))[11:],
                str(rec.get("overall_status", "")),
                str(rec.get("recipe_name") or "--"),
                str(rec.get("algorithm_version") or ALGORITHM_VERSION),
                img_name,
            ]
            for c, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignCenter)
                self.history_table.setItem(r, c, it)
        self.history_table.setUpdatesEnabled(True)

    def _on_history_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.history_table.item(row, 0)
        if not item or not item.text().startswith("#"):
            return
        try:
            tid = int(item.text()[1:])
        except ValueError:
            return
        detail = self._history_store.load_task_detail(tid)
        if not detail:
            return
        img_path = detail.get("image_path") or ""
        if img_path and Path(img_path).exists():
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self._current_frame = img
                self._render_canvas(img)
        self.lbl_prop_detail.setText(
            f"历史任务回看: #{tid} [{detail.get('overall_status')}]\n"
            f"时间: {detail.get('timestamp')}\n"
            f"相机: {detail.get('camera_model')} ({detail.get('camera_serial')})\n"
            f"标定: {detail.get('calib_source')} v{detail.get('calib_version')}\n"
            f"配方: {detail.get('recipe_name') or '--'} | 算法: v{detail.get('algorithm_version') or ALGORITHM_VERSION}\n"
            f"图像: {img_path or '未归档'}"
        )
        self.statusBar().showMessage(f"已回看历史任务 #{tid}")

    def _update_measure_panels(
        self,
        results: List[WorkpieceResult],
        yolo_dets: List[YOLODetection],
        ng_results: List[NGAnalysisResult],
        use_measure: bool,
        use_yolo: bool,
        ng_mode,
        elapsed_ms: float,
        is_live: bool = False,
        task_id: Optional[int] = None,
        warning: str = "",
    ) -> None:
        self._last_results = results
        self._last_yolo = yolo_dets

        sidebar_lines: List[str] = []
        if task_id is not None:
            sidebar_lines.append(f"[触发编号 #{task_id}]")
        if not self._calibration_verified:
            sidebar_lines.append("⚠️ 未完成物理标定 (仅像素参考)")

        main_part: Optional[WorkpieceResult] = None
        if use_measure:
            if results:
                complete = [r for r in results if not r.touches_border]
                main_part = complete[0] if complete else results[0]
                sidebar_lines.append(f"#{main_part.part_id} [{main_part.shape_type}] (共 {len(results)} 个) [{main_part.status}]")
                for it in main_part.items:
                    unit = "" if "mm²" in it.name else f" {it.unit}"
                    val_str = f"{it.actual_mm:.3f}{unit}" if it.actual_mm is not None else "--"
                    sidebar_lines.append(f"{it.name}: {val_str}")
            elif warning:
                sidebar_lines.append(f"⚠️ {warning}")
            else:
                sidebar_lines.append("未检测到有效工件")
        if ng_mode is not None:
            ok_n = sum(1 for m in ng_results if m.is_ok)
            sidebar_lines.append(f"专项NG(OK:{ok_n} / NG:{len(ng_results) - ok_n})")
        if use_yolo and self._yolo_inspector is not None:
            sidebar_lines.append(f"AI检出: {len(yolo_dets)} 个")
        self.lbl_live_dims.setText("\n".join(sidebar_lines))

        self._update_cad_view()
        self._update_verdict_card(results, ng_results)
        if not results and warning:
            if hasattr(self, "lbl_hero_dims"):
                self.lbl_hero_dims.setText(f"⚠️ {warning}")
            if not is_live:
                self.statusBar().showMessage(f"⚠️ {warning}")
        self._sync_cad_canvas_overlay()

        if self._current_frame is not None and hasattr(self, "lbl_res_badge"):
            fh_r, fw_r = self._current_frame.shape[:2]
            self.lbl_res_badge.setText(f"{fw_r} × {fh_r}")
        self._update_fov_pixel_labels()

        total = len(results)
        ok_cnt = sum(1 for r in results if r.status == "OK")
        ng_cnt = sum(1 for r in results if r.status == "NG")
        err_cnt = sum(1 for r in results if r.status in ("ERROR", "CALIBRATION_REQUIRED"))
        meas_cnt = sum(1 for r in results if r.status == "MEASURED")
        unconf_cnt = sum(1 for r in results if r.status == "UNCONFIGURED")
        extra_ng = sum(1 for m in ng_results if not m.is_ok)
        self.lbl_summary.setText(
            f"当前: {total}件 (OK:{ok_cnt} NG:{ng_cnt + extra_ng} 已测:{meas_cnt} 未配:{unconf_cnt} 异常:{err_cnt}) | "
            f"累计OK:{self._cum_ok} NG:{self._cum_ng} 未判:{self._cum_measured} ERR:{self._cum_err} | 耗时:{elapsed_ms:.1f}ms"
        )
        total_items = sum(len(r.items) for r in results) + len(ng_results)
        if hasattr(self, "lbl_status_perf"):
            fps_s = f"{self._current_fps:.1f}" if self._current_fps > 0 else "--"
            self.lbl_status_perf.setText(f"帧率: {fps_s} fps | 耗时: {elapsed_ms:.1f} ms")
        if hasattr(self, "lbl_status_yield"):
            disp_ok = self._cum_ok if (self._cum_ok + self._cum_ng) > 0 else ok_cnt
            disp_ng = self._cum_ng if (self._cum_ok + self._cum_ng) > 0 else (ng_cnt + extra_ng)
            self.lbl_status_yield.setText(f"OK {disp_ok} / NG {disp_ng} | 共 {total_items} 项")
            is_light = self._ui_theme == "light"
            y_color = (
                ("#dc2626" if is_light else "#f87171")
                if disp_ng > 0
                else (("#15803d" if is_light else "#4ade80") if disp_ok > 0 else ("#334155" if is_light else "#94a3b8"))
            )
            self.lbl_status_yield.setStyleSheet(
                f"color: {y_color}; font-family: Consolas, 'Microsoft YaHei'; font-weight: bold; padding: 0 8px;"
            )
        if main_part is not None:
            phys_txt = (
                f"({main_part.physical_center_mm[0]:.2f}, {main_part.physical_center_mm[1]:.2f}) mm"
                if main_part.physical_center_mm and self._calibration_verified
                else "--"
            )
            self.lbl_prop_detail.setText(
                f"主对象: #{main_part.part_id} ({main_part.shape_type}) [{main_part.status}]\n"
                f"坐标来源: {main_part.coord_source}\n"
                f"中心像素: ({main_part.center_px[0]:.1f}, {main_part.center_px[1]:.1f})\n"
                f"中心物理: {phys_txt}\n"
                f"旋转角度: {main_part.angle_deg:.2f}° | 内孔: {len(main_part.inner_contours)}"
                + (f"\n告警: {main_part.error_message}" if main_part.error_message else "")
            )
        else:
            self.lbl_prop_detail.setText("暂无有效测量对象")

        now_ts = time.perf_counter()
        if is_live and (now_ts - self._last_table_ts < 0.30):
            return
        self._last_table_ts = now_ts

        zoom_target = None
        if self._selected_part_id is not None:
            zoom_target = next((r for r in results if r.part_id == self._selected_part_id), None)
        if zoom_target is None:
            zoom_target = main_part
        self._update_zoom_crop_for_part(zoom_target)

        self.task_table.setUpdatesEnabled(False)
        self.task_table.setRowCount(0)
        for r in results[:50]:
            row = self.task_table.rowCount()
            self.task_table.insertRow(row)
            summary_val = r.items[0].actual_mm if (r.items and r.items[0].actual_mm is not None) else None
            vals = [f"#{r.part_id}", r.shape_type, f"{r.items[0].name}={summary_val:.2f} [{r.status}]" if (r.items and summary_val is not None) else r.status]
            for col, txt in enumerate(vals):
                it_cell = QTableWidgetItem(txt)
                it_cell.setTextAlignment(Qt.AlignCenter)
                self.task_table.setItem(row, col, it_cell)
        self.task_table.setUpdatesEnabled(True)

        status_display = {
            "OK": "OK",
            "NG": "NG",
            "MEASURED": "已测(未判)",
            "UNCONFIGURED": "未配公差",
            "ERROR": "ERROR",
            "CALIBRATION_REQUIRED": "需标定",
            "CALIBRATION_BOARD_DETECTED": "标定板",
        }
        is_light = self._ui_theme == "light"
        ng_bg = QColor("#fee2e2" if is_light else "#3b1d22")
        ng_fg = QColor("#dc2626" if is_light else "#f87171")
        warn_bg = QColor("#fef3c7" if is_light else "#3b2b14")
        warn_fg = QColor("#b45309" if is_light else "#fbbf24")
        ok_fg = QColor("#15803d" if is_light else "#4ade80")
        meas_fg = QColor("#1d4ed8" if is_light else "#38bdf8")

        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        for r in results:
            if r.status == "CALIBRATION_BOARD_DETECTED":
                row = self.table.rowCount()
                self.table.insertRow(row)
                vals = [f"#{r.part_id}", "标定板(棋盘格)", "--", "--", "--", "--", "请切至标定模式"]
                for col, text in enumerate(vals):
                    cell = QTableWidgetItem(text)
                    cell.setTextAlignment(Qt.AlignCenter)
                    cell.setBackground(warn_bg)
                    cell.setForeground(warn_fg)
                    self.table.setItem(row, col, cell)
                continue
            for it in r.items:
                row = self.table.rowCount()
                self.table.insertRow(row)
                has_tol = it.status in ("OK", "NG")
                limits_txt = f"[{it.lsl:.2f}, {it.usl:.2f}]" if (has_tol and it.lsl is not None and it.usl is not None) else "--"
                disp_name = f"{it.name} (辅助)" if it.role == "auxiliary" else it.name
                actual_txt = f"{it.actual_mm:.3f} {it.unit}" if it.actual_mm is not None else "--"
                nom_txt = f"{it.nominal_mm:.3f}" if (has_tol and it.nominal_mm is not None) else "--"
                diff_txt = f"{it.diff_mm:+.3f}" if (has_tol and it.diff_mm is not None) else "--"
                vals = [
                    f"#{r.part_id}",
                    disp_name,
                    actual_txt,
                    nom_txt,
                    limits_txt,
                    diff_txt,
                    status_display.get(it.status, it.status),
                    it.element_type or "几何",
                    it.fit_method or "亚像素拟合",
                ]
                for col, text in enumerate(vals):
                    cell = QTableWidgetItem(text)
                    cell.setTextAlignment(Qt.AlignCenter)
                    if it.status == "NG":
                        cell.setBackground(ng_bg)
                        cell.setForeground(ng_fg)
                    elif it.status in ("ERROR", "CALIBRATION_REQUIRED", "UNCONFIGURED"):
                        cell.setBackground(warn_bg)
                        cell.setForeground(warn_fg)
                    elif it.status == "OK" and col == 6:
                        cell.setForeground(ok_fg)
                    elif it.status == "MEASURED" and col == 6:
                        cell.setForeground(meas_fg)
                    self.table.setItem(row, col, cell)

        for m in ng_results:
            row = self.table.rowCount()
            self.table.insertRow(row)
            vals = [f"NG#{m.target_id}", m.mode_name, m.value_text, m.nominal_text, "--", m.diff_text, "OK" if m.is_ok else "NG", "NG检测", "轮廓/边缘"]
            for col, text in enumerate(vals):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                if not m.is_ok:
                    cell.setBackground(ng_bg)
                    cell.setForeground(ng_fg)
                elif col == 6:
                    cell.setForeground(ok_fg)
                self.table.setItem(row, col, cell)

        for idx, d in enumerate(yolo_dets, start=1):
            row = self.table.rowCount()
            self.table.insertRow(row)
            vals = [f"AI#{idx}", d.label, f"{d.confidence:.2f}", "--", "--", "--", "检出", "AI目标", "YOLOv8"]
            for col, text in enumerate(vals):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                if col == 6:
                    cell.setForeground(QColor("#fb923c"))
                self.table.setItem(row, col, cell)

        if self._calipers:
            self._evaluate_calipers(update_table=False)
            for roi in self._calipers:
                cres = self._caliper_results.get(roi.caliper_id)
                if cres is None:
                    continue
                row = self.table.rowCount()
                self.table.insertRow(row)
                val_s = f"{cres.measured_value_mm:.4f} mm" if (cres.success and cres.measured_value_mm is not None) else "--"
                stat_s = "已测(未判)" if cres.success else "ERROR"
                ctype_s = {"line": "直线卡尺", "arc": "圆弧卡尺", "circle": "整圆卡尺"}.get(roi.caliper_type, "卡尺")
                vals = [
                    roi.caliper_id,
                    roi.name,
                    val_s,
                    "--",
                    f"RMS={cres.rms_residual_mm:.4f}",
                    "--",
                    stat_s,
                    ctype_s,
                    f"RANSAC({cres.valid_ray_count}/{cres.total_ray_count})",
                ]
                for col, text in enumerate(vals):
                    cell = QTableWidgetItem(text)
                    cell.setTextAlignment(Qt.AlignCenter)
                    if not cres.success:
                        cell.setBackground(warn_bg)
                        cell.setForeground(warn_fg)
                    elif col == 6:
                        cell.setForeground(meas_fg)
                    self.table.setItem(row, col, cell)

        if self._virtual_features:
            self._evaluate_virtual_features()
            for vres in self._virtual_results:
                row = self.table.rowCount()
                self.table.insertRow(row)
                val_s = vres.summary_text or (f"{vres.primary_value_mm:.4f} mm" if vres.primary_value_mm is not None else "--")
                stat_s = "已测(未判)" if vres.status == "MEASURED" else "ERROR"
                kind_s = {
                    "point": "虚拟点",
                    "line": "虚拟线",
                    "circle": "虚拟圆",
                }.get(vres.element.kind if vres.element is not None else "", "虚拟元素")
                vals = [
                    vres.feature_id,
                    vres.name,
                    val_s,
                    "--",
                    "--",
                    "--",
                    stat_s,
                    kind_s,
                    "拓扑构造",
                ]
                for col, text in enumerate(vals):
                    cell = QTableWidgetItem(text)
                    cell.setTextAlignment(Qt.AlignCenter)
                    if vres.status == "ERROR":
                        cell.setBackground(warn_bg)
                        cell.setForeground(warn_fg)
                    elif col == 6:
                        cell.setForeground(meas_fg)
                    self.table.setItem(row, col, cell)

        if self._gdt_specs:
            self._evaluate_gdt_specs()
            for gres in self._gdt_results:
                row = self.table.rowCount()
                self.table.insertRow(row)
                val_s = f"{gres.measured_mm:.4f} mm" if gres.measured_mm is not None else "--"
                tol_s = f"[0, {gres.tolerance_mm:.3f}]"
                vals = [
                    gres.gdt_id,
                    gres.name,
                    val_s,
                    "0.000",
                    tol_s,
                    f"{gres.measured_mm:+.4f}" if gres.measured_mm is not None else "--",
                    gres.status,
                    "GD&T",
                    gres.definition_note or gres.metric_type,
                ]
                for col, text in enumerate(vals):
                    cell = QTableWidgetItem(text)
                    cell.setTextAlignment(Qt.AlignCenter)
                    if gres.status == "NG":
                        cell.setBackground(ng_bg)
                        cell.setForeground(ng_fg)
                    elif gres.status == "ERROR":
                        cell.setBackground(warn_bg)
                        cell.setForeground(warn_fg)
                    elif gres.status == "OK" and col == 6:
                        cell.setForeground(ok_fg)
                    self.table.setItem(row, col, cell)
        self.table.setUpdatesEnabled(True)

    # ------------------------------------------------------------------
    # V3.0 阶段一：交互式卡尺与工件局部坐标系跟随
    # ------------------------------------------------------------------
    def _current_fixture_pose(self) -> FixturePose:
        if self._last_results:
            complete = [r for r in self._last_results if not r.touches_border]
            mp = complete[0] if complete else self._last_results[0]
            if mp.physical_center_mm is not None:
                return FixturePose(origin_mm=(float(mp.physical_center_mm[0]), float(mp.physical_center_mm[1])), angle_deg=float(mp.angle_deg))
            sc = float(self.spin_scale.value())
            if self._current_frame is not None:
                pt_mm = pixels_to_world_mm(
                    np.array([[mp.center_px[0], mp.center_px[1]]], dtype=np.float64),
                    calib_data=self._calib_data if self._calibration_verified else None,
                    mm_per_pixel=sc,
                    already_undistorted=bool(self.chk_undistort.isChecked()),
                )[0]
                return FixturePose(origin_mm=(float(pt_mm[0]), float(pt_mm[1])), angle_deg=float(mp.angle_deg))
        if self._current_frame is not None:
            fh, fw = self._current_frame.shape[:2]
            pt_mm = pixels_to_world_mm(
                np.array([[fw * 0.5, fh * 0.5]], dtype=np.float64),
                calib_data=self._calib_data if self._calibration_verified else None,
                mm_per_pixel=float(self.spin_scale.value()),
                already_undistorted=bool(self.chk_undistort.isChecked()),
            )[0]
            return FixturePose(origin_mm=(float(pt_mm[0]), float(pt_mm[1])), angle_deg=0.0)
        return FixturePose()

    def _refresh_caliper_overlay(self) -> None:
        if not hasattr(self, "image_label"):
            return
        full_sz = (int(self._current_frame.shape[1]), int(self._current_frame.shape[0])) if self._current_frame is not None else (0, 0)
        self.image_label.set_caliper_overlay(
            self._calipers,
            self._caliper_results,
            self._current_fixture_pose(),
            self._calib_data if self._calibration_verified else None,
            float(self.spin_scale.value()),
            selected_id=self._selected_caliper_id,
            already_undistorted=bool(self.chk_undistort.isChecked()),
            locked=self._operator_locked,
            full_img_size=full_sz,
        )

    def _get_cached_gray_frame(self) -> Optional[np.ndarray]:
        """缓存当前帧的单通道 uint8 灰度视图，避免多卡尺拖拽时重复对 20MP 图像做 BGR->GRAY 转换。"""
        if self._current_frame is None:
            return None
        fid = id(self._current_frame)
        if self._cached_gray_frame is not None and self._cached_gray_frame_id == fid:
            return self._cached_gray_frame
        img = self._current_frame
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if gray.dtype != np.uint8:
            denom = 65535.0 if gray.dtype == np.uint16 else 255.0
            gray = np.clip((gray.astype(np.float32) / denom) * 255.0, 0, 255).astype(np.uint8)
        self._cached_gray_frame_id = fid
        self._cached_gray_frame = gray
        return gray

    def _sync_caliper_panel_from_selected(self) -> None:
        if not self._selected_caliper_id or not hasattr(self, "spin_cal_angle"):
            return
        roi = next((c for c in self._calipers if c.caliper_id == self._selected_caliper_id), None)
        if roi is None:
            return
        widgets = (
            self.combo_cal_polarity,
            self.combo_cal_selection,
            self.spin_cal_rays,
            self.spin_cal_thresh,
            self.chk_cal_inward,
            self.spin_cal_angle,
            self.spin_cal_dim1,
            self.spin_cal_dim2,
            self.spin_cal_arc_span,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            idx_p = self.combo_cal_polarity.findData(roi.polarity)
            if idx_p >= 0:
                self.combo_cal_polarity.setCurrentIndex(idx_p)
            idx_s = self.combo_cal_selection.findData(roi.selection)
            if idx_s >= 0:
                self.combo_cal_selection.setCurrentIndex(idx_s)
            self.spin_cal_rays.setValue(int(roi.num_rays))
            self.spin_cal_thresh.setValue(float(roi.grad_threshold))
            self.chk_cal_inward.setChecked(bool(roi.scan_inward))
            if roi.caliper_type == CaliperType.LINE.value:
                self.spin_cal_angle.setValue(float(roi.angle_local_deg) % 360.0)
                self.spin_cal_dim1.setValue(float(roi.length_mm))
                self.spin_cal_dim2.setValue(float(roi.search_width_mm))
                self.spin_cal_arc_span.setEnabled(False)
            else:
                self.spin_cal_dim1.setValue(float(roi.inner_radius_mm))
                self.spin_cal_dim2.setValue(float(roi.outer_radius_mm))
                if roi.caliper_type == CaliperType.ARC.value:
                    span = (float(roi.end_angle_local_deg) - float(roi.start_angle_local_deg)) % 360.0
                    if span < 1.0:
                        span = 360.0
                    self.spin_cal_angle.setValue(float(roi.start_angle_local_deg) % 360.0)
                    self.spin_cal_arc_span.setValue(span)
                    self.spin_cal_arc_span.setEnabled(not self._operator_locked)
                else:
                    self.spin_cal_angle.setValue(0.0)
                    self.spin_cal_arc_span.setValue(360.0)
                    self.spin_cal_arc_span.setEnabled(False)
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _on_caliper_selected(self, caliper_id: str) -> None:
        self._selected_caliper_id = caliper_id
        self._sync_caliper_panel_from_selected()

    def _on_caliper_geom_changed(self) -> None:
        if self._operator_locked or not self._selected_caliper_id:
            return
        roi = next((c for c in self._calipers if c.caliper_id == self._selected_caliper_id), None)
        if roi is None:
            return
        d1 = float(self.spin_cal_dim1.value())
        d2 = float(self.spin_cal_dim2.value())
        ang = float(self.spin_cal_angle.value()) % 360.0
        if roi.caliper_type == CaliperType.LINE.value:
            roi.angle_local_deg = ang
            roi.length_mm = max(0.5, d1)
            roi.search_width_mm = max(0.3, d2)
        else:
            r_in = max(0.1, min(d1, d2 - 0.2)) if d2 > 0.3 else max(0.1, d1)
            r_out = max(r_in + 0.2, d2)
            roi.inner_radius_mm = r_in
            roi.outer_radius_mm = r_out
            if roi.caliper_type == CaliperType.ARC.value:
                span = max(15.0, min(360.0, float(self.spin_cal_arc_span.value())))
                roi.start_angle_local_deg = ang
                roi.end_angle_local_deg = (ang + span) % 360.0 if span < 360.0 else ang + 360.0
        self._evaluate_single_caliper(roi.caliper_id)

    def add_caliper(self, caliper_type: str = CaliperType.LINE.value) -> Optional[CaliperROI]:
        if self._operator_locked:
            return None
        idx = len(self._calipers) + 1
        ctype = str(caliper_type).lower()
        prefix = {"line": "Line", "arc": "Arc", "circle": "Circle"}.get(ctype, "Cal")
        cid = f"{prefix}_{idx}"
        roi = CaliperROI(
            caliper_id=cid,
            name=cid,
            caliper_type=ctype,
            center_local_mm=(0.0, 0.0),
            length_mm=6.0,
            search_width_mm=2.5,
            angle_local_deg=0.0,
            inner_radius_mm=2.0,
            outer_radius_mm=5.0,
            start_angle_local_deg=0.0,
            end_angle_local_deg=120.0 if ctype == CaliperType.ARC.value else 360.0,
            scan_inward=bool(self.chk_cal_inward.isChecked()) if hasattr(self, "chk_cal_inward") else False,
            num_rays=int(self.spin_cal_rays.value()) if hasattr(self, "spin_cal_rays") else 30,
            polarity=str(self.combo_cal_polarity.currentData() or EdgePolarity.ALL_EDGES.value) if hasattr(self, "combo_cal_polarity") else EdgePolarity.ALL_EDGES.value,
            selection=str(self.combo_cal_selection.currentData() or EdgeSelection.STRONGEST.value) if hasattr(self, "combo_cal_selection") else EdgeSelection.STRONGEST.value,
            grad_threshold=float(self.spin_cal_thresh.value()) if hasattr(self, "spin_cal_thresh") else 12.0,
        )
        self._calipers.append(roi)
        self._selected_caliper_id = cid
        self._sync_caliper_panel_from_selected()
        self._evaluate_single_caliper(cid)
        self.statusBar().showMessage(f"已添加卡尺 {cid}（拖拽主体移动、拖拽黄色方点缩放、拖拽蓝色圆点旋转）")
        return roi

    def clear_calipers(self) -> None:
        if self._operator_locked:
            return
        self._calipers.clear()
        self._caliper_results.clear()
        self._selected_caliper_id = None
        self._refresh_caliper_overlay()
        self.statusBar().showMessage("已清除全部交互式卡尺")

    def _on_caliper_param_changed(self) -> None:
        if self._operator_locked or not self._selected_caliper_id:
            return
        roi = next((c for c in self._calipers if c.caliper_id == self._selected_caliper_id), None)
        if roi is None:
            return
        roi.polarity = str(self.combo_cal_polarity.currentData() or EdgePolarity.ALL_EDGES.value)
        roi.selection = str(self.combo_cal_selection.currentData() or EdgeSelection.STRONGEST.value)
        roi.num_rays = int(self.spin_cal_rays.value())
        roi.grad_threshold = float(self.spin_cal_thresh.value())
        roi.scan_inward = bool(self.chk_cal_inward.isChecked())
        self._evaluate_single_caliper(roi.caliper_id)

    def _on_caliper_dragged(self, caliper_id: str, img_u: float, img_v: float) -> None:
        self._on_caliper_handle_dragged(caliper_id, "move", img_u, img_v)

    def _on_caliper_handle_dragged(self, caliper_id: str, handle_name: str, img_u: float, img_v: float) -> None:
        if self._operator_locked:
            return
        roi = next((c for c in self._calipers if c.caliper_id == caliper_id), None)
        if roi is None:
            return
        self._selected_caliper_id = caliper_id
        apply_caliper_handle_drag(
            roi,
            handle_name,
            img_u,
            img_v,
            self._current_fixture_pose(),
            self._calib_data if self._calibration_verified else None,
            float(self.spin_scale.value()),
            already_undistorted=bool(self.chk_undistort.isChecked()),
        )
        # Immediate visual refresh (0.2 ms), throttle single-caliper RANSAC evaluation to ~16 Hz
        now = time.perf_counter()
        if (now - self._last_caliper_drag_eval_ts) >= 0.06:
            self._last_caliper_drag_eval_ts = now
            self._evaluate_single_caliper(caliper_id)
        else:
            self._refresh_caliper_overlay()

    def _on_caliper_drag_finished(self, caliper_id: str) -> None:
        if self._operator_locked:
            return
        self._evaluate_single_caliper(caliper_id)
        self._sync_caliper_panel_from_selected()

    def _evaluate_single_caliper(self, caliper_id: str) -> Optional[CaliperMeasurementResult]:
        """仅重算单个变动卡尺（复用缓存灰度图，避免多卡尺拖拽卡顿）。"""
        roi = next((c for c in self._calipers if c.caliper_id == caliper_id), None)
        if roi is None:
            return None
        gray = self._get_cached_gray_frame()
        if gray is not None:
            pose = self._current_fixture_pose()
            calib = self._calib_data if self._calibration_verified else None
            sc = float(self.spin_scale.value())
            undist = bool(self.chk_undistort.isChecked())
            res = measure_caliper(
                gray,
                roi,
                fixture=pose,
                calib_data=calib,
                mm_per_pixel=sc,
                already_undistorted=undist,
            )
            self._caliper_results[roi.caliper_id] = res
        self._refresh_caliper_overlay()
        self._refresh_virtual_parent_choices()
        return self._caliper_results.get(caliper_id)

    def _evaluate_calipers(self, update_table: bool = True) -> Dict[str, CaliperMeasurementResult]:
        self._caliper_results.clear()
        gray = self._get_cached_gray_frame()
        if gray is not None and self._calipers:
            pose = self._current_fixture_pose()
            calib = self._calib_data if self._calibration_verified else None
            sc = float(self.spin_scale.value())
            undist = bool(self.chk_undistort.isChecked())
            for roi in self._calipers:
                self._caliper_results[roi.caliper_id] = measure_caliper(
                    gray,
                    roi,
                    fixture=pose,
                    calib_data=calib,
                    mm_per_pixel=sc,
                    already_undistorted=undist,
                )
        self._refresh_caliper_overlay()
        self._refresh_virtual_parent_choices()
        self._evaluate_virtual_features()
        return dict(self._caliper_results)

    # ------------------------------------------------------------------
    # V3.0 阶段二：虚拟几何元素构造
    # ------------------------------------------------------------------
    def _refresh_virtual_parent_choices(self) -> None:
        if not hasattr(self, "combo_virt_p1"):
            return
        ids = [c.caliper_id for c in self._calipers] + [v.feature_id for v in self._virtual_features]
        for cb in (self.combo_virt_p1, self.combo_virt_p2):
            cur = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            for eid in ids:
                cb.addItem(eid, eid)
            idx = cb.findData(cur)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            elif cb is self.combo_virt_p2 and cb.count() > 1:
                cb.setCurrentIndex(1)
            cb.blockSignals(False)

    def _on_add_virtual_clicked(self) -> None:
        ctype = str(self.combo_virt_type.currentData() or VirtualConstructType.LINE_LINE_INTERSECTION.value)
        p1 = self.combo_virt_p1.currentData()
        p2 = self.combo_virt_p2.currentData()
        pids = [str(p1)] if ctype in (VirtualConstructType.MIC_CIRCLE.value, VirtualConstructType.MCC_CIRCLE.value) and p1 else [str(x) for x in (p1, p2) if x]
        sol = int(self.combo_virt_sol.currentData() or 0)
        self.add_virtual_feature(ctype, pids, params={"solution_index": sol})

    def add_virtual_feature(
        self,
        construct_type: str,
        parent_ids: List[str],
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Optional[VirtualFeatureSpec]:
        if self._operator_locked:
            return None
        idx = len(self._virtual_features) + 1
        fid = f"Virt_{idx}"
        spec = VirtualFeatureSpec(
            feature_id=fid,
            name=name or f"{fid}_{construct_type}",
            construct_type=construct_type,
            parent_ids=list(parent_ids),
            params=dict(params or {}),
        )
        self._virtual_features.append(spec)
        self._refresh_virtual_parent_choices()
        self._evaluate_virtual_features()
        self.statusBar().showMessage(f"已构造虚拟元素 {fid} <- {parent_ids}")
        return spec

    def clear_virtual_features(self) -> None:
        if self._operator_locked:
            return
        self._virtual_features.clear()
        self._virtual_results.clear()
        self._refresh_virtual_parent_choices()
        self.statusBar().showMessage("已清除全部虚拟几何元素")

    def _evaluate_virtual_features(self) -> List[VirtualFeatureResult]:
        base: Dict[str, GeometryElement] = {
            cid: GeometryElement.from_caliper_result(res)
            for cid, res in self._caliper_results.items()
        }
        # Also expose detected workpiece contours in physical mm if available
        if self._last_results:
            calib = self._calib_data if self._calibration_verified else None
            sc = float(self.spin_scale.value())
            undist = bool(self.chk_undistort.isChecked())
            for wp in self._last_results:
                if wp.outer_contour is not None and len(wp.outer_contour) >= 3:
                    pts_uv = wp.outer_contour.reshape(-1, 2).astype(np.float64)
                    pts_mm = pixels_to_world_mm(pts_uv, calib_data=calib, mm_per_pixel=sc, already_undistorted=undist)
                    ctr_mm = wp.physical_center_mm if wp.physical_center_mm else (float(np.mean(pts_mm[:, 0])), float(np.mean(pts_mm[:, 1])))
                    base[f"Part_{wp.part_id}"] = GeometryElement(
                        element_id=f"Part_{wp.part_id}",
                        name=f"工件#{wp.part_id}",
                        kind="points",
                        point_mm=ctr_mm,
                        points_mm=pts_mm,
                        valid=True,
                    )
        self._virtual_results, self._geometry_elements = resolve_virtual_features(self._virtual_features, base)
        self._refresh_gdt_element_choices()
        self._evaluate_gdt_specs()
        return list(self._virtual_results)

    # ------------------------------------------------------------------
    # V3.0 阶段三：基准系 Datum A/B 与 GD&T 公差评价
    # ------------------------------------------------------------------
    def _refresh_gdt_element_choices(self) -> None:
        if not hasattr(self, "combo_datum_a"):
            return
        ids = [c.caliper_id for c in self._calipers] + [v.feature_id for v in self._virtual_features]
        for eid in list(self._geometry_elements.keys()):
            if eid not in ids:
                ids.append(eid)
        for cb, include_none in ((self.combo_datum_a, True), (self.combo_datum_b, True), (self.combo_gdt_target, False)):
            cur = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            if include_none:
                cb.addItem("(无)", "")
            for eid in ids:
                cb.addItem(eid, eid)
            idx = cb.findData(cur)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            cb.blockSignals(False)

    def _on_datum_changed(self) -> None:
        if self._operator_locked:
            return
        self._datum_config = DatumConfig(
            datum_a_id=str(self.combo_datum_a.currentData() or ""),
            datum_b_id=str(self.combo_datum_b.currentData() or ""),
        )
        self._evaluate_gdt_specs()

    def _on_add_gdt_clicked(self) -> None:
        mtype = str(self.combo_gdt_metric.currentData() or GDTMetricType.CIRCULARITY.value)
        tid = str(self.combo_gdt_target.currentData() or "")
        if not tid:
            return
        self.add_gdt_spec(
            metric_type=mtype,
            target_id=tid,
            tolerance_mm=float(self.spin_gdt_tol.value()),
            nominal_angle_deg=float(self.spin_gdt_ang.value()),
            nominal_x_mm=float(self.spin_gdt_x0.value()),
            nominal_y_mm=float(self.spin_gdt_y0.value()),
        )

    def add_gdt_spec(
        self,
        metric_type: str,
        target_id: str,
        tolerance_mm: float = 0.05,
        name: Optional[str] = None,
        secondary_target_id: str = "",
        nominal_angle_deg: float = 45.0,
        nominal_x_mm: float = 0.0,
        nominal_y_mm: float = 0.0,
        use_datum: bool = True,
    ) -> Optional[GDTFeatureSpec]:
        if self._operator_locked:
            return None
        idx = len(self._gdt_specs) + 1
        gid = f"GDT_{idx}"
        spec = GDTFeatureSpec(
            gdt_id=gid,
            name=name or f"{gid}_{metric_type}",
            metric_type=metric_type,
            target_id=target_id,
            secondary_target_id=secondary_target_id,
            tolerance_mm=float(tolerance_mm),
            nominal_angle_deg=float(nominal_angle_deg),
            nominal_x_mm=float(nominal_x_mm),
            nominal_y_mm=float(nominal_y_mm),
            use_datum=bool(use_datum),
        )
        self._gdt_specs.append(spec)
        self._evaluate_gdt_specs()
        self.statusBar().showMessage(f"已添加 GD&T 评价项 {gid}: {metric_type} ({target_id})")
        return spec

    def clear_gdt_specs(self) -> None:
        if self._operator_locked:
            return
        self._gdt_specs.clear()
        self._gdt_results.clear()
        self.statusBar().showMessage("已清除全部 GD&T 评价项")

    def _evaluate_gdt_specs(self) -> List[GDTResult]:
        self._gdt_results = evaluate_gdt_specs(self._gdt_specs, self._geometry_elements, self._datum_config)
        return list(self._gdt_results)

    # ------------------------------------------------------------------
    # 配方 & CSV 导出
    # ------------------------------------------------------------------
    def _save_recipe(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "保存任务配方", "tasks/default_task.json", "JSON (*.json)")
        if not path:
            return
        save_task_recipe(
            Path(path),
            task_name=Path(path).stem,
            mm_per_pixel=float(self.spin_scale.value()),
            min_area_px=float(self.spin_area.value()),
            tolerances=self._tolerances,
            feature_roles=self._feature_roles,
            calipers=[c.to_dict() for c in self._calipers],
            virtual_features=[v.to_dict() for v in self._virtual_features],
            datum_config=self._datum_config.to_dict(),
            gdt_specs=[g.to_dict() for g in self._gdt_specs],
        )
        self.statusBar().showMessage(f"配方已保存: {path}")

    def _load_recipe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "调取任务配方", "tasks", "JSON (*.json)")
        if not path:
            return
        data = load_task_recipe(Path(path))
        self.spin_scale.blockSignals(True)
        self.spin_scale.setValue(data["mm_per_pixel"])
        self.spin_scale.blockSignals(False)
        self.spin_area.setValue(int(data["min_area_px"]))
        # Fully replace tolerances, feature_roles, calipers, virtual_features, and GD&T across recipes
        self._tolerances = dict(data.get("tolerances") or {})
        self._feature_roles = dict(data.get("feature_roles") or DEFAULT_FEATURE_ROLES)
        self._calipers = [CaliperROI.from_dict(c) for c in (data.get("calipers") or [])]
        self._virtual_features = [VirtualFeatureSpec.from_dict(v) for v in (data.get("virtual_features") or [])]
        self._datum_config = DatumConfig.from_dict(data.get("datum_config") or {})
        self._gdt_specs = [GDTFeatureSpec.from_dict(g) for g in (data.get("gdt_specs") or [])]
        self._selected_caliper_id = self._calipers[0].caliper_id if self._calipers else None
        self._current_recipe_name = str(data.get("task_name", ""))
        self._refresh_tolerance_table()
        self._evaluate_calipers()
        self._sync_params()
        self.statusBar().showMessage(f"已调取任务配方: {data['task_name']}")

    def _attach_export_worker(self, worker: QThread, output_path: str, label: str) -> None:
        def _on_done(info: Dict[str, Any]) -> None:
            if not self._closing:
                self.statusBar().showMessage(
                    f"{label} 已导出 ({info.get('row_count', 0)} 行): {info.get('output_path', output_path)}"
                )
            if worker in self._export_workers:
                self._export_workers.remove(worker)

        def _on_fail(msg: str) -> None:
            logger.error("Async CSV export failed: %s", msg)
            if not self._closing:
                self.statusBar().showMessage(msg)
            if worker in self._export_workers:
                self._export_workers.remove(worker)

        worker.export_finished.connect(_on_done, Qt.QueuedConnection)
        worker.export_failed.connect(_on_fail, Qt.QueuedConnection)
        self._export_workers.append(worker)
        worker.start()

    def _start_async_csv_export(self, headers: List[str], rows: List[List[Any]], output_path: str, label: str) -> None:
        worker = GenericCsvExportWorker(headers, rows, output_path)
        self._attach_export_worker(worker, output_path, label)

    def _export_csv(self) -> None:
        if not self._last_results:
            QMessageBox.information(self, "提示", "请先执行一次一键闪测。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出检测报告", "data/reports/flash_report.csv", "CSV (*.csv)")
        if not path:
            return
        headers = ["工件编号", "形状", "测量项", "实测值", "单位", "标准值", "偏差", "判定", "坐标来源"]
        rows: List[List[Any]] = []
        for r in self._last_results:
            for it in r.items:
                has_tol = it.status in ("OK", "NG")
                rows.append([
                    r.part_id,
                    r.shape_type,
                    it.name,
                    f"{it.actual_mm:.4f}" if it.actual_mm is not None else "",
                    it.unit,
                    f"{it.nominal_mm:.4f}" if (has_tol and it.nominal_mm is not None) else "",
                    f"{it.diff_mm:+.4f}" if (has_tol and it.diff_mm is not None) else "",
                    it.status,
                    it.coord_source,
                ])
        self._start_async_csv_export(headers, rows, path, "CSV 报告")

    def _export_history_csv(self) -> None:
        if self._history_store.is_closed or (self._history_store.count_tasks() == 0 and not self._inspection_history):
            QMessageBox.information(self, "提示", "暂无连续逐件检测历史记录")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出逐件历史记录", "data/reports/triggered_history.csv", "CSV (*.csv)")
        if not path:
            return
        # Full SQLite batched query + formatting + atomic CSV write all run off the UI thread
        worker = HistoryCsvExportWorker(str(self._history_db_path()), path)
        self._attach_export_worker(worker, path, "逐件历史 CSV")
        self.statusBar().showMessage("正在后台导出逐件历史 CSV...")

    def closeEvent(self, event) -> None:
        # Phase 1: Freeze new task entry and stop all QTimers
        self._closing = True
        if self._continuous_trigger_timer.isActive():
            self._continuous_trigger_timer.stop()
        if self._smooth_resize_timer.isActive():
            self._smooth_resize_timer.stop()

        # Phase 2: Gracefully drain camera grab thread, formal measurement worker, and export workers.
        # Workers persist every accepted formal task to SQLite BEFORE emitting signals, so draining guarantees
        # zero lost records even when closeEvent blocks the Qt event loop.
        auto_ok = True
        if self._auto_connect_thread is not None and self._auto_connect_thread.isRunning():
            auto_ok = self._auto_connect_thread.wait(4000)
            if not auto_ok:
                logger.critical("AutoConnectHikWorker did not stop cleanly before closeEvent; retaining reference")
                self._orphaned_threads.append(self._auto_connect_thread)

        if self._switch_mag_thread is not None and self._switch_mag_thread.isRunning():
            if not self._switch_mag_thread.wait(4000):
                auto_ok = False
                logger.critical("SwitchMagWorker did not stop cleanly before closeEvent; retaining reference")
                self._orphaned_threads.append(self._switch_mag_thread)

        grab_ok = self._stop_grab_thread(emergency=False)
        if not grab_ok and self._grab_thread is not None:
            self._orphaned_threads.append(self._grab_thread)

        formal_ok = self._formal_worker.stop(timeout_ms=4000, emergency=False)
        if not formal_ok:
            logger.critical("FormalMeasureWorker did not stop cleanly before closeEvent; retaining reference and keeping DB open")
            self._orphaned_threads.append(self._formal_worker)

        exports_ok = True
        for w in list(self._export_workers):
            if w.isRunning():
                if not w.wait(3000):
                    exports_ok = False
                    logger.critical("ExportWorker did not stop cleanly before closeEvent; retaining reference")
                    self._orphaned_threads.append(w)

        # Phase 3: Release native SDK and SQLite ONLY when dependent workers have cleanly exited
        if not grab_ok or not auto_ok:
            logger.critical("Camera thread did not stop cleanly before closeEvent; skipping forced SDK close to prevent native crash")
        else:
            self._close_all_hik_cams()

        if self._mock_cam.is_opened():
            self._mock_cam.close()

        if grab_ok and formal_ok and exports_ok:
            self._history_store.close()
        else:
            logger.critical(
                "Skipping InspectionHistoryStore.close() because background workers are still active "
                "(grab_ok=%s, formal_ok=%s, exports_ok=%s)",
                grab_ok, formal_ok, exports_ok,
            )
        super().closeEvent(event)


_DEFAULT_AUTO_CONNECT_FN = FlashMeasureWindow._auto_connect_hik_camera
_DEFAULT_AUTO_YOLO_FN = FlashMeasureWindow._auto_load_default_yolo
