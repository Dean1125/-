"""主窗口专用线程安全后台采集/测量工作线程（基于不可变参数快照，区分预览队列与逐件触发队列）。"""

import collections
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from flash_measure import ALGORITHM_VERSION

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator
from flash_measure.camera.camera_base import CameraTimeoutError
from flash_measure.engine.flash_analyzer import FlashAnalyzer, ToleranceSpec, WorkpieceResult
from flash_measure.engine.ng_dimension_analyzer import NGAnalysisResult, NGDimensionAnalyzer
from flash_measure.engine.yolo_inspector import YOLODetection, YOLODefectInspector
from flash_measure.logger import get_logger
from flash_measure.storage.history_store import InspectionHistoryStore, compute_overall_status

logger = get_logger("vispec_worker")


class WorkerState(str, Enum):
    """Lifecycle state machine for camera/measurement workers."""

    RUNNING = "RUNNING"
    DRAINING = "DRAINING"
    CANCELLING = "CANCELLING"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class TaskMetadata:
    """任务提交时冻结的不可变追溯元数据（不随后续相机/标定/配方切换而漂移）。"""

    source_mode: str = "real_camera"
    camera_model: str = ""
    camera_serial: str = ""
    calib_source: str = "uncalibrated"
    calib_version: str = ""
    recipe_name: str = ""
    recipe_version: str = ""
    algorithm_version: str = ALGORITHM_VERSION


def _ensure_uint8(arr: np.ndarray) -> np.ndarray:
    """Safely convert float32 temporal-averaged or non-uint8 arrays to uint8 for display/archiving."""
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def synthesize_temporal_frames(
    frames: List[np.ndarray],
    motion_p995_thresh: float = 28.0,
    mean_drift_thresh: float = 8.0,
) -> Tuple[np.ndarray, int]:
    """
    正式测量多帧时域合成（3~5 帧 float32 均值降噪 + 亚像素防运动残影门控）：
    - 以最新帧 frames[-1] 为静止基准，对降采样图做 3x3 邻域均值抑制单点散粒底噪后校验 99.5% 分位结构差与亮度漂移；
    - 一旦检测到工件刚放稳前的运动帧或曝光切换帧立即截断，绝不产生运动模糊伪边；
    - 静止帧以单缓冲 float32 原地累加求均值，同时压低随机散粒底噪 (1/sqrt(N)) 并保留亚灰阶小数精度。
    返回 (synthesized_frame, fused_count)。
    """
    valid = [f for f in frames if f is not None and f.size > 0]
    if not valid:
        raise ValueError("synthesize_temporal_frames requires at least 1 non-empty frame")
    ref = valid[-1]
    if len(valid) == 1:
        return ref, 1

    ref_sub = cv2.blur(ref[::8, ::8].astype(np.float32, copy=False), (3, 3))
    ref_mean = float(np.mean(ref_sub[::2, ::2]))
    accepted: List[np.ndarray] = [ref]
    for prev in reversed(valid[:-1]):
        if prev.shape != ref.shape:
            break
        prev_sub = cv2.blur(prev[::8, ::8].astype(np.float32, copy=False), (3, 3))
        if abs(float(np.mean(prev_sub[::2, ::2])) - ref_mean) > mean_drift_thresh:
            break
        p995 = float(np.percentile(np.abs(prev_sub - ref_sub), 99.5))
        if p995 > motion_p995_thresh:
            break
        accepted.append(prev)

    n_acc = len(accepted)
    if n_acc == 1:
        return ref, 1

    acc = accepted[0].astype(np.float32, copy=True)
    for f in accepted[1:]:
        acc += f
    acc *= 1.0 / float(n_acc)
    return acc, n_acc


def _archive_task_image(archive_dir: Optional[Path], task_id: int, frame: Optional[np.ndarray]) -> str:
    """Best-effort image archiving for full measurement traceability (never fails the task)."""
    if archive_dir is None or frame is None or frame.size == 0:
        return ""
    try:
        day_dir = Path(archive_dir) / datetime.now().strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        out_path = day_dir / f"task_{int(task_id):06d}.jpg"
        ok, buf = cv2.imencode(".jpg", _ensure_uint8(frame), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            buf.tofile(str(out_path))
            return str(out_path)
    except Exception as exc:
        logger.warning("Archive image for task #%s failed: %s", task_id, exc)
    return ""


def bgr_to_qimage(img: np.ndarray, max_w: int = 1280):
    """在后台线程中完成降采样与 Gray/BGR->RGB 转换，返回独立内存的 QImage。"""
    from PyQt5.QtGui import QImage

    img = _ensure_uint8(img)
    h, w = img.shape[:2]
    if max_w > 0 and w > max_w:
        scale = max_w / float(w)
        img = cv2.resize(img, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


@dataclass(frozen=True)
class ProcessingSnapshot:
    """不可变处理参数快照：主线程创建，工作线程只读，杜绝跨线程访问 PyQt 控件。"""

    realtime_measure: bool = True
    use_undistort: bool = False
    show_crosshair: bool = True
    show_dimensions: bool = False
    dark_on_light: bool = True
    manual_thresh: Optional[int] = None
    mm_per_pixel: float = 0.05
    min_area_px: float = 1500.0
    check_tolerance: bool = False
    tolerances: Mapping[str, ToleranceSpec] = field(default_factory=dict)
    feature_roles: Mapping[str, str] = field(default_factory=dict)
    calib_data: Optional[CalibrationData] = None
    calibration_verified: bool = False
    mode_idx: int = 0
    yolo_conf: float = 0.35
    yolo_imgsz: int = 640
    ng_mode: Optional[str] = None
    ng_nominal_mm: float = 14.0
    ng_tolerance_mm: float = 0.50
    calib_active: bool = False
    calib_grid: Tuple[int, int] = (0, 0)
    realtime_calib: bool = False
    calib_sq_mm: float = 2.0
    freeze_canvas: bool = False
    use_bg_clean: bool = False
    center_crop_ratio: float = 1.0
    outer_offset_um: float = 0.0
    inner_offset_um: float = 0.0

    def __post_init__(self) -> None:
        # Deeply freeze nested dicts so external mutation cannot leak into worker snapshots
        object.__setattr__(self, "tolerances", MappingProxyType(dict(self.tolerances or {})))
        object.__setattr__(self, "feature_roles", MappingProxyType(dict(self.feature_roles or {})))


class FrameProcessor:
    """线程隔离的视觉处理执行器，仅依赖 ProcessingSnapshot，不接触任何 UI 控件。"""

    def __init__(self, yolo_inspector: Optional[YOLODefectInspector] = None) -> None:
        self.analyzer = FlashAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0)
        self.ng_analyzer = NGDimensionAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0)
        self.calibrator = CameraCalibrator()
        self.yolo_inspector = yolo_inspector
        self._yolo_lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._undist_key: Optional[Tuple[Any, ...]] = None
        self._map1: Optional[np.ndarray] = None
        self._map2: Optional[np.ndarray] = None
        self._bg_ref: Optional[np.ndarray] = None

    @staticmethod
    def validate_bg_reference(bg_gray: Optional[np.ndarray], dark_on_light: bool = True) -> Tuple[bool, str]:
        """校验空载背景图是否干净（防止载物台上有工件时误采集导致后续出现零件残影）。"""
        if bg_gray is None or bg_gray.size == 0:
            return False, "背景图像为空"
        g = cv2.cvtColor(bg_gray, cv2.COLOR_BGR2GRAY) if bg_gray.ndim == 3 else bg_gray
        if not dark_on_light:
            return True, "ok"
        bg_level = float(np.percentile(g[::8, ::8], 90))
        if bg_level < 60.0:
            return False, f"背景亮度过低({bg_level:.0f})，请打开背光源并确认曝光正常后再采集空载背景"
        h, w = g.shape[:2]
        scale = min(1.0, 640.0 / float(max(1, w)))
        if scale < 1.0:
            small = cv2.resize(g, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            small = g
        # 1. Reject pitch-black silhouettes (real dark workpieces on backlight)
        pitch_black_thresh = min(35.0, max(18.0, bg_level * 0.22))
        black_mask = (small < pitch_black_thresh).astype(np.uint8) * 255
        black_ratio = float(np.mean(black_mask > 0))
        cnts_b, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tot_px = float(max(1, small.shape[0] * small.shape[1]))
        max_black_blob = max((float(cv2.contourArea(c)) for c in cnts_b), default=0.0) / tot_px

        # 2. Reject sharp local dark drops (workpieces even if slightly grey due to flare),
        #    while ALLOWING smooth illumination vignetting so flat-field bg_clean can fix it!
        smooth_bg = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigmaX=28.0)
        local_drop = smooth_bg - small.astype(np.float32)
        sharp_thresh = max(35.0, bg_level * 0.26)
        sharp_mask = (local_drop > sharp_thresh).astype(np.uint8) * 255
        sharp_ratio = float(np.mean(sharp_mask > 0))
        cnts_s, _ = cv2.findContours(sharp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_sharp_blob = max((float(cv2.contourArea(c)) for c in cnts_s), default=0.0) / tot_px

        if max_black_blob >= 0.004 or black_ratio >= 0.02 or max_sharp_blob >= 0.006 or sharp_ratio >= 0.04:
            pct = max(black_ratio, max_black_blob, sharp_ratio, max_sharp_blob) * 100.0
            return False, f"检测到载物台上存在零件或明显暗块（占比 {pct:.1f}%），请清空载物台后再采集空载背景"
        return True, "ok"

    def set_bg_reference(self, bg_gray: Optional[np.ndarray]) -> None:
        with self._process_lock:
            if bg_gray is None:
                self._bg_ref = None
                return
            g = cv2.cvtColor(bg_gray, cv2.COLOR_BGR2GRAY) if bg_gray.ndim == 3 else bg_gray
            self._bg_ref = np.ascontiguousarray(g, dtype=np.uint8)

    def _apply_bg_clean(self, proc_frame: np.ndarray, snap: ProcessingSnapshot) -> np.ndarray:
        bg_ref = self._bg_ref
        if not snap.use_bg_clean or not snap.dark_on_light or bg_ref is None:
            return proc_frame
        if bg_ref.shape[:2] != proc_frame.shape[:2]:
            return proc_frame
        is_float = proc_frame.dtype in (np.float32, np.float64)
        if proc_frame.ndim == 3:
            gray_raw = cv2.cvtColor(proc_frame.astype(np.float32, copy=False) if is_float else proc_frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_raw = proc_frame
        gray = _ensure_uint8(gray_raw)
        ref_level = float(np.percentile(bg_ref[::16, ::16], 90))
        cur_level = float(np.percentile(gray[::16, ::16], 90))
        if ref_level < 20.0 or cur_level < 20.0:
            return proc_frame
        # Illumination-normalized comparison via 256-entry LUT (bit-exact to float32 scaling, avoids ~80MB 20MP alloc)
        gain = cur_level / ref_level
        if abs(gain - 1.0) > 0.05:
            lut = np.clip(np.arange(256, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
            bg_scaled = cv2.LUT(bg_ref, lut)
        else:
            bg_scaled = bg_ref
        bg_clean_val = int(round(cur_level))
        tol = max(24, int(round(cur_level * 0.16)))
        # Allow flattening darker vignetted corners that match the empty background (diff <= tol),
        # while still preserving pitch-black cores where real dark workpieces sit.
        fg_floor = max(18, int(round(cur_level * 0.18)))
        # In dark_on_light mode, real workpieces are darker than bg_scaled (bg_scaled - gray > tol).
        # Using saturated subtract instead of absdiff avoids leaving bright/dark ghosts when current pixels are brighter than bg_scaled.
        diff = cv2.subtract(bg_scaled, gray)
        mask_bg = (diff <= tol) & (gray >= fg_floor)
        if proc_frame.ndim == 2:
            out = gray_raw.copy() if is_float else gray.copy()
            out[mask_bg] = float(bg_clean_val) if is_float else bg_clean_val
            return out
        out = proc_frame.copy()
        fill_v = float(bg_clean_val) if is_float else bg_clean_val
        out[mask_bg] = (fill_v, fill_v, fill_v)
        return out

    def set_yolo_inspector(self, inspector: Optional[YOLODefectInspector]) -> None:
        with self._yolo_lock:
            self.yolo_inspector = inspector

    def _apply_undistort(self, bgr: np.ndarray, snap: ProcessingSnapshot) -> Tuple[np.ndarray, bool]:
        if not snap.use_undistort or snap.calib_data is None or not snap.calib_data.is_valid:
            return bgr, False
        if np.allclose(snap.calib_data.dist_coeffs, 0.0):
            return bgr, True
        h, w = bgr.shape[:2]
        if not snap.calib_data.matches_resolution(w, h):
            return bgr, False
        K = snap.calib_data.camera_matrix
        D = snap.calib_data.dist_coeffs
        key = (w, h, tuple(K.ravel()), tuple(D.ravel()))
        if self._undist_key != key or self._map1 is None or self._map2 is None:
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                K, D, None, K, (w, h), cv2.CV_16SC2
            )
            self._undist_key = key
        return cv2.remap(bgr, self._map1, self._map2, cv2.INTER_LINEAR), True

    @staticmethod
    def _apply_center_crop(frame: np.ndarray, ratio: float) -> np.ndarray:
        """Zero-copy center rectangle ROI crop to eliminate black corners on mismatched lens/sensor circles."""
        r = float(ratio)
        if r >= 0.999 or r < 0.4 or frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        cw = max(64, (int(round(w * r)) // 2) * 2)
        ch = max(64, (int(round(h * r)) // 2) * 2)
        if cw >= w and ch >= h:
            return frame
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        return frame[y0 : y0 + ch, x0 : x0 + cw]

    @staticmethod
    def _draw_crosshair(bgr: np.ndarray, show: bool) -> np.ndarray:
        if not show:
            return bgr
        vis = bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2
        thick = max(1, w // 1800)
        cv2.line(vis, (0, cy), (w, cy), (220, 220, 180), thick)
        cv2.line(vis, (cx, 0), (cx, h), (220, 220, 180), thick)
        return vis

    @staticmethod
    def _build_display_vis(
        proc_frame: np.ndarray,
        results: List[WorkpieceResult],
        ng_results: List[NGAnalysisResult],
        yolo_dets: List[YOLODetection],
        use_measure: bool,
        use_yolo: bool,
        ng_mode: Optional[str],
        snap: ProcessingSnapshot,
        max_disp_w: int = 1600,
    ) -> np.ndarray:
        """在显示分辨率(<=1600px)上绘制彩色叠加，避免 20MP 60MB 全图拷贝。"""
        h, w = proc_frame.shape[:2]
        scale = min(1.0, max_disp_w / float(max(1, w)))
        if scale < 1.0:
            small = cv2.resize(proc_frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            small = proc_frame
        small = _ensure_uint8(small)
        vis = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR) if small.ndim == 2 else small.copy()

        sh, sw = vis.shape[:2]
        thick = max(2, sw // 600)
        if use_measure and results:
            for r in results:
                if r.status == "OK":
                    color = (0, 210, 0)
                elif r.status == "NG":
                    color = (0, 0, 255)
                elif r.status in ("ERROR", "CALIBRATION_REQUIRED", "CALIBRATION_BOARD_DETECTED"):
                    color = (0, 165, 255)
                else:
                    color = (0, 210, 0) if not r.touches_border else (0, 165, 255)

                if r.outer_contour is not None:
                    scaled_cnt = np.round(r.outer_contour.astype(np.float64) * scale).astype(np.int32)
                    cv2.drawContours(vis, [scaled_cnt], -1, color, thick, cv2.LINE_AA)
                if r.fitted_outer_circle is not None:
                    ocx, ocy, orad = r.fitted_outer_circle
                    cv2.circle(
                        vis,
                        (int(round(ocx * scale)), int(round(ocy * scale))),
                        max(1, int(round(orad * scale))),
                        (0, 255, 255) if r.outer_contour is not None else color,
                        max(1, thick // 2) if r.outer_contour is not None else thick,
                        cv2.LINE_AA,
                    )

                for p1, p2 in r.fitted_lines:
                    cv2.line(
                        vis,
                        (int(round(p1[0] * scale)), int(round(p1[1] * scale))),
                        (int(round(p2[0] * scale)), int(round(p2[1] * scale))),
                        (0, 255, 140), thick, cv2.LINE_AA,
                    )

                for arc in getattr(r, "fitted_arcs", None) or []:
                    acx, acy, arad = float(arc["cx_px"]), float(arc["cy_px"]), float(arc["r_px"])
                    arc_col = (0, 230, 255) if arc.get("kind") == "outer_arc" else (255, 220, 60)
                    for a0, a1 in arc.get("segments_rad", []):
                        ts = np.linspace(float(a0), float(a1), max(20, int(round(abs(a1 - a0) * 24.0))))
                        apts = np.round(
                            np.column_stack([(acx + arad * np.cos(ts)) * scale, (acy + arad * np.sin(ts)) * scale])
                        ).astype(np.int32)
                        cv2.polylines(vis, [apts], False, arc_col, max(1, thick), cv2.LINE_AA)

                if r.inner_contours and len(r.hole_details) == len(r.inner_contours):
                    for hinfo, hc in zip(r.hole_details, r.inner_contours):
                        if hinfo.get("fit_ok") and hinfo.get("is_circular", True):
                            cv2.circle(
                                vis,
                                (int(round(hinfo["cx_px"] * scale)), int(round(hinfo["cy_px"] * scale))),
                                max(1, int(round(hinfo["r_px"] * scale))),
                                (255, 200, 0), thick, cv2.LINE_AA,
                            )
                        else:
                            cv2.drawContours(
                                vis,
                                [np.round(hc.astype(np.float64) * scale).astype(np.int32)],
                                -1, (255, 200, 0), thick, cv2.LINE_AA,
                            )
                else:
                    for hinfo in r.hole_details:
                        if hinfo.get("fit_ok"):
                            cv2.circle(
                                vis,
                                (int(round(hinfo["cx_px"] * scale)), int(round(hinfo["cy_px"] * scale))),
                                max(1, int(round(hinfo["r_px"] * scale))),
                                (255, 200, 0), thick, cv2.LINE_AA,
                            )
                    if not r.hole_details:
                        for hc in r.inner_contours:
                            cv2.drawContours(vis, [np.round(hc.astype(np.float64) * scale).astype(np.int32)], -1, (255, 200, 0), thick, cv2.LINE_AA)

                cx, cy = int(round(r.center_px[0] * scale)), int(round(r.center_px[1] * scale))
                cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, max(12, sw // 70), thick)

        if ng_mode is not None and ng_results:
            if scale == 1.0:
                vis = NGDimensionAnalyzer.draw_overlay(vis, ng_results, mode=ng_mode)
            else:
                for m in ng_results:
                    if m.contour is not None:
                        sc = np.round(m.contour.astype(np.float64) * scale).astype(np.int32)
                        cv2.drawContours(vis, [sc], -1, (0, 210, 0) if m.is_ok else (0, 0, 255), thick, cv2.LINE_AA)

        if use_yolo and yolo_dets:
            for d in yolo_dets:
                x1, y1, x2, y2 = [int(round(v * scale)) for v in d.bbox_xyxy]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), thick)
                cv2.putText(vis, f"{d.label} {d.confidence:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2, cv2.LINE_AA)

        return FrameProcessor._draw_crosshair(vis, snap.show_crosshair)

    def process(self, frame: np.ndarray, snap: ProcessingSnapshot, task_id: Optional[int] = None, force_measure: bool = False) -> Dict[str, Any]:
        with self._process_lock:
            return self._process_unlocked(frame, snap, task_id=task_id, force_measure=force_measure)

    def _process_unlocked(self, frame: np.ndarray, snap: ProcessingSnapshot, task_id: Optional[int] = None, force_measure: bool = False) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if snap.calib_active and not force_measure:
            from flash_measure.calibration.telecentric_calib import detect_chessboard_corners_fast

            pref = snap.calib_grid if snap.calib_grid != (0, 0) else None
            found, grid, corners = detect_chessboard_corners_fast(frame, preferred_grid=pref)
            vis = self._build_display_vis(frame, [], [], [], False, False, None, snap)
            if found and corners is not None:
                h, w = frame.shape[:2]
                sc = min(1.0, 1600.0 / float(max(1, w)))
                cv2.drawChessboardCorners(vis, grid, (corners * sc).astype(np.float32), True)
            return {"type": "calib_preview", "raw": frame, "qimg": bgr_to_qimage(vis, max_w=1600), "found": found, "grid": grid}

        if snap.realtime_calib and not force_measure:
            from flash_measure.calibration.telecentric_calib import calibrate_pixel_scale_by_chessboard

            try:
                scale, desc, vis = calibrate_pixel_scale_by_chessboard(
                    frame, square_size_mm=snap.calib_sq_mm, fast_live=True
                )
                return {"type": "rt_calib", "raw": frame, "qimg": bgr_to_qimage(vis, max_w=1600), "ok": True, "scale": scale, "desc": desc}
            except Exception:
                vis = self._build_display_vis(frame, [], [], [], False, False, None, snap)
                return {"type": "rt_calib", "raw": frame, "qimg": bgr_to_qimage(vis, max_w=1600), "ok": False}

        if snap.freeze_canvas and not force_measure:
            return {"type": "frozen", "raw": frame}

        frame = self._apply_center_crop(frame, snap.center_crop_ratio)

        t_u0 = time.perf_counter()
        proc_frame, did_undistort = self._apply_undistort(frame, snap)
        undistort_ms = (time.perf_counter() - t_u0) * 1000.0

        t_b0 = time.perf_counter()
        proc_frame = self._apply_bg_clean(proc_frame, snap)
        bg_clean_ms = (time.perf_counter() - t_b0) * 1000.0

        if not snap.realtime_measure and not force_measure:
            t_ov0 = time.perf_counter()
            vis = self._build_display_vis(proc_frame, [], [], [], False, False, None, snap)
            overlay_ms = (time.perf_counter() - t_ov0) * 1000.0
            t_q0 = time.perf_counter()
            qimg = bgr_to_qimage(vis, max_w=1600)
            qimage_ms = (time.perf_counter() - t_q0) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "type": "raw_preview",
                "raw": frame,
                "qimg": qimg,
                "stage_timings_ms": {
                    "undistort_ms": undistort_ms,
                    "bg_clean_ms": bg_clean_ms,
                    "overlay_ms": overlay_ms,
                    "qimage_ms": qimage_ms,
                    "total_ms": total_ms,
                },
            }

        self.analyzer.mm_per_pixel = snap.mm_per_pixel
        self.analyzer.min_area_px = snap.min_area_px
        self.analyzer.dark_on_light = snap.dark_on_light
        self.analyzer.check_tolerance = snap.check_tolerance
        self.analyzer.manual_thresh = snap.manual_thresh
        self.analyzer.calib_data = snap.calib_data
        self.analyzer.calibration_verified = snap.calibration_verified
        self.analyzer.already_undistorted = did_undistort
        self.analyzer.outer_offset_um = snap.outer_offset_um
        self.analyzer.inner_offset_um = snap.inner_offset_um
        if snap.tolerances is not None:
            self.analyzer.tolerances = dict(snap.tolerances)
        if snap.feature_roles:
            self.analyzer.feature_roles = dict(snap.feature_roles)

        self.ng_analyzer.mm_per_pixel = snap.mm_per_pixel
        self.ng_analyzer.min_area_px = snap.min_area_px
        self.ng_analyzer.dark_on_light = snap.dark_on_light
        self.ng_analyzer.manual_thresh = snap.manual_thresh
        self.ng_analyzer.nominal_mm = snap.ng_nominal_mm
        self.ng_analyzer.tolerance_mm = snap.ng_tolerance_mm
        self.ng_analyzer.calib_data = snap.calib_data
        self.ng_analyzer.calibration_verified = snap.calibration_verified
        self.ng_analyzer.already_undistorted = did_undistort

        use_measure = snap.mode_idx in (0, 2)
        use_yolo = snap.mode_idx in (1, 2)
        ng_mode = snap.ng_mode

        results: List[WorkpieceResult] = []
        yolo_dets: List[YOLODetection] = []
        ng_results: List[NGAnalysisResult] = []

        t_m0 = time.perf_counter()
        if use_measure:
            results = self.analyzer.analyze(proc_frame)
        measure_ms = (time.perf_counter() - t_m0) * 1000.0

        # Skip heavy YOLO/NG when a calibration chessboard was accidentally placed under measurement mode
        board_detected = any(r.status == "CALIBRATION_BOARD_DETECTED" for r in results)
        yolo_ms = 0.0
        ng_ms = 0.0
        if not board_detected:
            if use_yolo:
                with self._yolo_lock:
                    yi = self.yolo_inspector
                if yi is not None:
                    t_y0 = time.perf_counter()
                    proc_u8 = _ensure_uint8(proc_frame)
                    bgr_in = cv2.cvtColor(proc_u8, cv2.COLOR_GRAY2BGR) if proc_u8.ndim == 2 else proc_u8
                    yolo_dets = yi.predict(bgr_in, conf=snap.yolo_conf, imgsz=snap.yolo_imgsz)
                    yolo_ms = (time.perf_counter() - t_y0) * 1000.0
            if ng_mode is not None:
                t_n0 = time.perf_counter()
                ng_results = self.ng_analyzer.analyze(_ensure_uint8(proc_frame), mode=ng_mode)
                ng_ms = (time.perf_counter() - t_n0) * 1000.0

        t_ov0 = time.perf_counter()
        vis = self._build_display_vis(proc_frame, results, ng_results, yolo_dets, use_measure, use_yolo, ng_mode, snap)
        overlay_ms = (time.perf_counter() - t_ov0) * 1000.0
        t_q0 = time.perf_counter()
        qimg = bgr_to_qimage(vis, max_w=1600)
        qimage_ms = (time.perf_counter() - t_q0) * 1000.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "measure",
            "task_id": task_id,
            "raw": _ensure_uint8(frame),
            "qimg": qimg,
            "results": results,
            "warning": getattr(self.analyzer, "last_warning", "") if use_measure else "",
            "yolo_dets": yolo_dets,
            "ng_results": ng_results,
            "use_measure": use_measure,
            "use_yolo": use_yolo,
            "ng_mode": ng_mode,
            "elapsed_ms": elapsed_ms,
            "stage_timings_ms": {
                "undistort_ms": undistort_ms,
                "bg_clean_ms": bg_clean_ms,
                "measure_ms": measure_ms,
                "yolo_ms": yolo_ms,
                "ng_ms": ng_ms,
                "overlay_ms": overlay_ms,
                "qimage_ms": qimage_ms,
                "total_ms": elapsed_ms,
            },
        }


class CameraGrabThread(QThread):
    """
    后台取流+视觉处理线程：
    1) 连续预览模式：采用最新帧策略保证界面响应流畅；
    2) 逐件触发检测模式：有界 FIFO 队列保证每次触发必有独立结果，队列满时明确报警不丢任务。
    """

    result_ready = pyqtSignal(object)
    triggered_result_ready = pyqtSignal(object)
    queue_full_warning = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    camera_disconnected = pyqtSignal(str)

    def __init__(
        self,
        cam: Any,
        snapshot_getter: Optional[Callable[[], ProcessingSnapshot]] = None,
        processor: Optional[FrameProcessor] = None,
        per_part_mode: bool = False,
        max_trigger_queue: int = 32,
        history_store: Optional[InspectionHistoryStore] = None,
        max_consecutive_timeouts: int = 10,
        archive_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.cam = cam
        self._snapshot = snapshot_getter() if snapshot_getter else ProcessingSnapshot()
        self._snap_lock = threading.Lock()
        self.processor = processor if processor is not None else FrameProcessor()
        self._per_part_mode = per_part_mode
        self._history_store = history_store
        self._archive_dir = Path(archive_dir) if archive_dir is not None else None
        self._max_consecutive_timeouts = max(1, int(max_consecutive_timeouts))
        self._disconnect_notified = False
        self._running = True
        self._state = WorkerState.RUNNING
        self._state_lock = threading.Lock()
        self._pkg_lock = threading.Lock()
        self._latest_pkg = None
        self._notified = False
        self._recent_lock = threading.Lock()
        self._recent_frames: "collections.deque[np.ndarray]" = collections.deque(maxlen=4)
        self._trigger_queue: "queue.Queue[Tuple[int, Optional[np.ndarray], ProcessingSnapshot, TaskMetadata, int]]" = queue.Queue(
            maxsize=max_trigger_queue
        )

    def clear_recent_frames(self) -> None:
        """清空预览滚动帧缓存（曝光调整或通道切换时调用，防止新旧亮度帧混叠）。"""
        with self._recent_lock:
            self._recent_frames.clear()

    def _record_recent_frame(self, frame: np.ndarray) -> None:
        if frame is None or frame.size == 0:
            return
        with self._recent_lock:
            if self._recent_frames and self._recent_frames[-1].shape != frame.shape:
                self._recent_frames.clear()
            self._recent_frames.append(frame)

    def get_synthesized_recent_frame(self, max_frames: int = 4) -> Tuple[Optional[np.ndarray], int]:
        """从最近滚动预览缓存中提取静止帧做 float32 时域均值合成（0 ms 等待开销）。"""
        with self._recent_lock:
            buf = list(self._recent_frames)
        if not buf:
            return None, 0
        k = max(1, int(max_frames))
        return synthesize_temporal_frames(buf[-k:])

    def _notify_disconnect_once(self, reason: str) -> None:
        with self._state_lock:
            if self._disconnect_notified:
                return
            self._disconnect_notified = True
        logger.error("Camera disconnect detected: %s", reason)
        self.camera_disconnected.emit(reason)

    @property
    def state(self) -> WorkerState:
        with self._state_lock:
            return self._state

    def pending_trigger_count(self) -> int:
        return self._trigger_queue.qsize()

    def update_snapshot(self, snap: ProcessingSnapshot) -> None:
        with self._snap_lock:
            self._snapshot = snap

    def get_snapshot(self) -> ProcessingSnapshot:
        with self._snap_lock:
            return self._snapshot

    def set_per_part_mode(self, enabled: bool) -> None:
        self._per_part_mode = bool(enabled)

    def enqueue_trigger(
        self,
        task_id: int,
        snap: ProcessingSnapshot,
        pregrabbed_frame: Optional[np.ndarray] = None,
        source_mode: str = "real_camera",
        metadata: Optional[TaskMetadata] = None,
        temporal_frames: int = 1,
    ) -> bool:
        """原子状态检查+非阻塞入队：防止与 stop() 竞争导致线程退出后遗留未执行任务。"""
        meta = metadata if metadata is not None else TaskMetadata(source_mode=source_mode)
        t_cnt = max(1, min(5, int(temporal_frames)))
        warn_msg: Optional[str] = None
        with self._state_lock:
            if self._state != WorkerState.RUNNING:
                warn_msg = f"采集线程处于 {self._state.value} 状态，拒绝接受新任务 #{task_id}"
            else:
                try:
                    self._trigger_queue.put_nowait((task_id, pregrabbed_frame, snap, meta, t_cnt))
                    return True
                except queue.Full:
                    warn_msg = f"逐件检测队列已满 (>{self._trigger_queue.maxsize})，任务 #{task_id} 未能入队，请放慢触发频率"
        if warn_msg:
            logger.warning(warn_msg)
            self.queue_full_warning.emit(warn_msg)
        return False

    def _persist_pkg(self, pkg: Dict[str, Any], meta: TaskMetadata) -> None:
        """在工作线程完成测量/失败/取消后立即持久化，避免退出时因 QueuedConnection 未调度而丢数。"""
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        pkg["timestamp"] = ts_str
        pkg["metadata"] = meta
        pkg["source_mode"] = meta.source_mode
        pkg_type = pkg.get("type")
        if pkg_type == "trigger_cancelled":
            overall = "CANCELLED"
            results: List[WorkpieceResult] = []
            elapsed = 0.0
            err_msg = str(pkg.get("error", ""))
        elif pkg_type == "trigger_error":
            overall = "ERROR"
            results = []
            elapsed = 0.0
            err_msg = str(pkg.get("error", ""))
        else:
            results = pkg.get("results") or []
            overall = compute_overall_status(results)
            elapsed = float(pkg.get("elapsed_ms", 0.0))
            err_msg = "; ".join(r.error_message for r in results if r.error_message)
        pkg["overall_status"] = overall
        img_path = _archive_task_image(self._archive_dir, int(pkg.get("task_id") or 0), pkg.get("raw"))
        pkg["image_path"] = img_path
        if self._history_store is not None and not self._history_store.is_closed:
            try:
                self._history_store.record_task(
                    task_id=int(pkg.get("task_id") or 0),
                    overall_status=overall,
                    results=results,
                    elapsed_ms=elapsed,
                    source_mode=meta.source_mode,
                    camera_model=meta.camera_model,
                    camera_serial=meta.camera_serial,
                    calib_source=meta.calib_source,
                    calib_version=meta.calib_version,
                    recipe_name=meta.recipe_name,
                    recipe_version=meta.recipe_version,
                    algorithm_version=meta.algorithm_version,
                    image_path=img_path,
                    error_message=err_msg,
                    timestamp=ts_str,
                )
                pkg["persisted"] = True
            except Exception as exc:
                logger.error("Worker persist task #%s failed: %s", pkg.get("task_id"), exc)
                pkg["persisted"] = False

    def _cancel_pending_triggers(self) -> int:
        cancelled = 0
        while True:
            try:
                item = self._trigger_queue.get_nowait()
                task_id, _pre_frame, _snap, meta = item[0], item[1], item[2], item[3]
            except queue.Empty:
                break
            cancelled += 1
            logger.warning("Triggered task #%d cancelled due to emergency stop", task_id)
            pkg = {
                "type": "trigger_cancelled",
                "task_id": task_id,
                "error": "任务因紧急停止被取消",
            }
            self._persist_pkg(pkg, meta)
            self.triggered_result_ready.emit(pkg)
            self._trigger_queue.task_done()
        return cancelled

    def run(self) -> None:
        logger.info("CameraGrabThread started (per_part_mode=%s)", self._per_part_mode)
        if hasattr(self.cam, "set_disconnect_callback"):
            try:
                self.cam.set_disconnect_callback(self._notify_disconnect_once)
            except Exception:
                pass
        consecutive_timeouts = 0
        try:
            while True:
                cur_state = self.state
                if self._per_part_mode:
                    if cur_state == WorkerState.CANCELLING:
                        self._cancel_pending_triggers()
                        break
                    if cur_state == WorkerState.STOPPED:
                        break
                    try:
                        item = self._trigger_queue.get(timeout=0.05)
                        task_id, pre_frame, snap, meta = item[0], item[1], item[2], item[3]
                        t_frames = int(item[4]) if len(item) > 4 else 1
                    except queue.Empty:
                        with self._state_lock:
                            if self._state == WorkerState.DRAINING and self._trigger_queue.empty():
                                break
                        continue
                    try:
                        if self.state == WorkerState.CANCELLING:
                            pkg = {
                                "type": "trigger_cancelled",
                                "task_id": task_id,
                                "error": "任务因紧急停止被取消",
                            }
                            self._persist_pkg(pkg, meta)
                            self.triggered_result_ready.emit(pkg)
                            self._trigger_queue.task_done()
                            self._cancel_pending_triggers()
                            break
                        frame = pre_frame
                        grab_ms = 0.0
                        fused_n = 1
                        if frame is None:
                            t_g0 = time.perf_counter()
                            captured: List[np.ndarray] = []
                            for k in range(max(1, t_frames)):
                                if k > 0 and self.state != WorkerState.RUNNING:
                                    break
                                try:
                                    cframe = self.cam.software_trigger(timeout_ms=2000 if k == 0 else 800)
                                    f_k = cframe.image if cframe.pixel_format == "Mono8" else cframe.to_bgr_uint8()
                                    captured.append(f_k)
                                except Exception:
                                    if k == 0:
                                        raise
                                    break
                            frame, fused_n = synthesize_temporal_frames(captured)
                            grab_ms = (time.perf_counter() - t_g0) * 1000.0
                        pkg = self.processor.process(frame, snap, task_id=task_id, force_measure=True)
                        if isinstance(pkg.get("stage_timings_ms"), dict):
                            pkg["stage_timings_ms"]["grab_ms"] = grab_ms
                            pkg["stage_timings_ms"]["temporal_frames_fused"] = fused_n
                        self._persist_pkg(pkg, meta)
                        self.triggered_result_ready.emit(pkg)
                    except Exception as exc:
                        logger.exception("Triggered task #%d failed: %s", task_id, exc)
                        err_pkg = {
                            "type": "trigger_error",
                            "task_id": task_id,
                            "error": str(exc),
                        }
                        self._persist_pkg(err_pkg, meta)
                        self.triggered_result_ready.emit(err_pkg)
                        if hasattr(self.cam, "is_connected") and not self.cam.is_connected():
                            self._notify_disconnect_once(f"触发任务 #{task_id} 期间相机断线: {exc}")
                    finally:
                        try:
                            self._trigger_queue.task_done()
                        except ValueError:
                            pass
                else:
                    if cur_state != WorkerState.RUNNING:
                        break
                    try:
                        t_g0 = time.perf_counter()
                        if hasattr(self.cam, "get_frame"):
                            cframe = self.cam.get_frame(timeout_ms=300)
                            frame = cframe.image if cframe.pixel_format == "Mono8" else cframe.to_bgr_uint8()
                        else:
                            frame = self.cam.grab_frame(timeout_ms=300)
                        grab_ms = (time.perf_counter() - t_g0) * 1000.0
                        if frame is None:
                            consecutive_timeouts += 1
                            if (
                                (hasattr(self.cam, "is_connected") and not self.cam.is_connected())
                                or consecutive_timeouts >= self._max_consecutive_timeouts
                            ):
                                self._notify_disconnect_once(f"连续取流超时 ({consecutive_timeouts} 次)，相机可能已断线")
                                break
                            continue
                        consecutive_timeouts = 0
                    except Exception as exc:
                        if isinstance(exc, CameraTimeoutError) or "超时" in str(exc) or "timeout" in str(exc).lower():
                            consecutive_timeouts += 1
                            if (
                                (hasattr(self.cam, "is_connected") and not self.cam.is_connected())
                                or consecutive_timeouts >= self._max_consecutive_timeouts
                            ):
                                self._notify_disconnect_once(f"连续取流超时 ({consecutive_timeouts} 次): {exc}")
                                break
                            continue
                        if self.state == WorkerState.RUNNING:
                            logger.error("grab_frame failed: %s", exc)
                            if (hasattr(self.cam, "is_connected") and not self.cam.is_connected()) or "断线" in str(exc) or "断开" in str(exc):
                                self._notify_disconnect_once(str(exc))
                            else:
                                self.error_occurred.emit(f"相机取流异常: {exc}")
                        break
                    if frame is not None and self.state == WorkerState.RUNNING:
                        self._record_recent_frame(frame)
                        snap = self.get_snapshot()
                        pkg = self.processor.process(frame, snap)
                        if isinstance(pkg.get("stage_timings_ms"), dict):
                            pkg["stage_timings_ms"]["grab_ms"] = grab_ms
                        should_emit = False
                        with self._pkg_lock:
                            self._latest_pkg = pkg
                            if not self._notified:
                                self._notified = True
                                should_emit = True
                        if should_emit:
                            self.result_ready.emit(None)
        finally:
            if hasattr(self.cam, "set_disconnect_callback"):
                try:
                    self.cam.set_disconnect_callback(None)
                except Exception:
                    pass
            with self._state_lock:
                self._state = WorkerState.STOPPED
                self._running = False
            logger.info("CameraGrabThread exited (state=STOPPED)")

    def pop_latest_pkg(self):
        with self._pkg_lock:
            pkg = self._latest_pkg
            self._latest_pkg = None
            self._notified = False
            return pkg

    def stop(self, timeout_ms: int = 4000, emergency: bool = False) -> bool:
        """
        安全停止线程（状态机 RUNNING -> DRAINING / CANCELLING -> STOPPED）：
        - 与 enqueue_trigger 共用 _state_lock，切换状态后不会再接受任何新任务；
        - emergency=False（正常停止）：排空所有已入队任务并完成持久化后退出；
        - emergency=True（紧急停止）：取消队列中未执行任务并持久化 CANCELLED 记录。
        """
        with self._state_lock:
            if self._state != WorkerState.STOPPED:
                self._state = WorkerState.CANCELLING if emergency else WorkerState.DRAINING
            self._running = False
        if not self.isRunning():
            if emergency:
                self._cancel_pending_triggers()
            with self._state_lock:
                self._state = WorkerState.STOPPED
            return True
        exited = self.wait(timeout_ms)
        if not exited:
            logger.error("CameraGrabThread stop timeout after %d ms (emergency=%s)", timeout_ms, emergency)
            self.error_occurred.emit(f"后台采集线程在 {timeout_ms} ms 内未能正常退出")
        return exited


class FormalMeasureWorker(QThread):
    """
    独立正式测量任务工作线程（与 CameraGrabThread 完全隔离的 FrameProcessor 实例）：
    - 与 stop() 共用 _state_lock 保证入队/停止原子性；
    - 冻结 TaskMetadata 并在工作线程完成即持久化（当 record_history=True），杜绝退出丢数。
    """

    result_ready = pyqtSignal(object)
    queue_full_warning = pyqtSignal(str)

    def __init__(
        self,
        max_queue_size: int = 64,
        history_store: Optional[InspectionHistoryStore] = None,
        archive_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.processor = FrameProcessor()
        self._history_store = history_store
        self._archive_dir = Path(archive_dir) if archive_dir is not None else None
        self._state = WorkerState.RUNNING
        self._state_lock = threading.Lock()
        self._task_queue: "queue.Queue[Tuple[int, np.ndarray, ProcessingSnapshot, TaskMetadata, bool, Optional[threading.Event]]]" = (
            queue.Queue(maxsize=max_queue_size)
        )

    @property
    def state(self) -> WorkerState:
        with self._state_lock:
            return self._state

    def pending_count(self) -> int:
        return self._task_queue.qsize()

    def set_bg_reference(self, bg_gray: Optional[np.ndarray]) -> None:
        self.processor.set_bg_reference(bg_gray)

    def set_yolo_inspector(self, inspector: Optional[YOLODefectInspector]) -> None:
        self.processor.set_yolo_inspector(inspector)

    def enqueue_task(
        self,
        task_id: int,
        frame: np.ndarray,
        snap: ProcessingSnapshot,
        source_mode: str = "offline_file",
        record_history: bool = True,
        done_event: Optional[threading.Event] = None,
        metadata: Optional[TaskMetadata] = None,
    ) -> bool:
        """原子状态检查+非阻塞入队，防止与 stop() 竞态导致任务遗留。"""
        meta = metadata if metadata is not None else TaskMetadata(source_mode=source_mode)
        warn_msg: Optional[str] = None
        with self._state_lock:
            if self._state != WorkerState.RUNNING:
                warn_msg = f"正式测量线程处于 {self._state.value} 状态，拒绝接受任务 #{task_id}"
            else:
                try:
                    self._task_queue.put_nowait((task_id, frame, snap, meta, record_history, done_event))
                    return True
                except queue.Full:
                    warn_msg = f"正式测量队列已满 (>{self._task_queue.maxsize})，任务 #{task_id} 未能入队"
        if done_event is not None:
            done_event.set()
        if warn_msg:
            logger.warning(warn_msg)
            self.queue_full_warning.emit(warn_msg)
        return False

    def _persist_pkg(self, pkg: Dict[str, Any], meta: TaskMetadata, record_history: bool) -> None:
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        pkg["timestamp"] = ts_str
        pkg["metadata"] = meta
        pkg["source_mode"] = meta.source_mode
        pkg["record_history"] = record_history
        pkg_type = pkg.get("type")
        if pkg_type == "trigger_cancelled":
            overall = "CANCELLED"
            results: List[WorkpieceResult] = []
            elapsed = 0.0
            err_msg = str(pkg.get("error", ""))
        elif pkg_type == "trigger_error":
            overall = "ERROR"
            results = []
            elapsed = 0.0
            err_msg = str(pkg.get("error", ""))
        else:
            results = pkg.get("results") or []
            overall = compute_overall_status(results)
            elapsed = float(pkg.get("elapsed_ms", 0.0))
            err_msg = "; ".join(r.error_message for r in results if r.error_message)
        pkg["overall_status"] = overall
        img_path = (
            _archive_task_image(self._archive_dir, int(pkg.get("task_id") or 0), pkg.get("raw"))
            if record_history
            else ""
        )
        pkg["image_path"] = img_path
        if record_history and self._history_store is not None and not self._history_store.is_closed:
            try:
                self._history_store.record_task(
                    task_id=int(pkg.get("task_id") or 0),
                    overall_status=overall,
                    results=results,
                    elapsed_ms=elapsed,
                    source_mode=meta.source_mode,
                    camera_model=meta.camera_model,
                    camera_serial=meta.camera_serial,
                    calib_source=meta.calib_source,
                    calib_version=meta.calib_version,
                    recipe_name=meta.recipe_name,
                    recipe_version=meta.recipe_version,
                    algorithm_version=meta.algorithm_version,
                    image_path=img_path,
                    error_message=err_msg,
                    timestamp=ts_str,
                )
                pkg["persisted"] = True
            except Exception as exc:
                logger.error("FormalMeasureWorker persist task #%s failed: %s", pkg.get("task_id"), exc)
                pkg["persisted"] = False

    def _cancel_pending(self) -> int:
        cancelled = 0
        while True:
            try:
                task_id, _frame, _snap, meta, record_history, done_ev = self._task_queue.get_nowait()
            except queue.Empty:
                break
            cancelled += 1
            pkg = {
                "type": "trigger_cancelled",
                "task_id": task_id,
                "error": "任务因紧急停止被取消",
            }
            self._persist_pkg(pkg, meta, record_history)
            self.result_ready.emit(pkg)
            if done_ev is not None:
                done_ev.set()
            self._task_queue.task_done()
        return cancelled

    def run(self) -> None:
        logger.info("FormalMeasureWorker started")
        try:
            while True:
                cur_state = self.state
                if cur_state == WorkerState.CANCELLING:
                    self._cancel_pending()
                    break
                if cur_state == WorkerState.STOPPED:
                    break
                try:
                    task_id, frame, snap, meta, record_history, done_ev = self._task_queue.get(timeout=0.05)
                except queue.Empty:
                    with self._state_lock:
                        if self._state == WorkerState.DRAINING and self._task_queue.empty():
                            break
                    continue
                try:
                    if self.state == WorkerState.CANCELLING:
                        pkg = {
                            "type": "trigger_cancelled",
                            "task_id": task_id,
                            "error": "任务因紧急停止被取消",
                        }
                        self._persist_pkg(pkg, meta, record_history)
                        self.result_ready.emit(pkg)
                        if done_ev is not None:
                            done_ev.set()
                        self._task_queue.task_done()
                        self._cancel_pending()
                        break
                    pkg = self.processor.process(frame, snap, task_id=task_id, force_measure=True)
                    self._persist_pkg(pkg, meta, record_history)
                    self.result_ready.emit(pkg)
                except Exception as exc:
                    logger.exception("FormalMeasureWorker task #%d failed: %s", task_id, exc)
                    err_pkg = {
                        "type": "trigger_error",
                        "task_id": task_id,
                        "error": str(exc),
                    }
                    self._persist_pkg(err_pkg, meta, record_history)
                    self.result_ready.emit(err_pkg)
                finally:
                    if done_ev is not None:
                        done_ev.set()
                    try:
                        self._task_queue.task_done()
                    except ValueError:
                        pass
        finally:
            with self._state_lock:
                self._state = WorkerState.STOPPED
            logger.info("FormalMeasureWorker exited (state=STOPPED)")

    def stop(self, timeout_ms: int = 4000, emergency: bool = False) -> bool:
        with self._state_lock:
            if self._state != WorkerState.STOPPED:
                self._state = WorkerState.CANCELLING if emergency else WorkerState.DRAINING
        if not self.isRunning():
            if emergency:
                self._cancel_pending()
            with self._state_lock:
                self._state = WorkerState.STOPPED
            return True
        exited = self.wait(timeout_ms)
        if not exited:
            logger.error("FormalMeasureWorker stop timeout after %d ms (emergency=%s)", timeout_ms, emergency)
        return exited
