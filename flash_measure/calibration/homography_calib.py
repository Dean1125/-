"""针孔内参、畸变矫正与测量平面 Homography 标定模块（支持相机身份与分辨率严格校验）。"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import json
import os

import cv2
import numpy as np


class CalibrationError(RuntimeError):
    """Raised when calibration fails or calibration data is invalid/mismatched."""


@dataclass
class CalibrationData:
    """完整标定档案：区分快速像素当量、针孔内参畸变与平面 Homography。"""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    homography: Optional[np.ndarray]
    image_width: int
    image_height: int
    chessboard_rows: int
    chessboard_cols: int
    square_size_mm: float
    mean_reprojection_error_px: float
    rms_reprojection_error_px: float
    homography_reprojection_error_mm: float = 0.0
    per_image_errors_px: List[float] = field(default_factory=list)
    valid_image_count: int = 0
    calibration_date: str = ""
    version: str = "1.0.0"
    camera_source: str = "VirtualMockCamera"
    camera_model: str = ""
    camera_serial: str = ""
    lens_model: str = "pinhole_homography"  # pinhole_homography | telecentric_scale | telecentric_2d_lut
    mm_per_pixel: Optional[float] = None
    lut_dx_mm: Optional[np.ndarray] = None
    lut_dy_mm: Optional[np.ndarray] = None
    lut_residual_rms_um: float = 0.0
    outer_offset_um: float = 0.0
    inner_offset_um: float = 0.0
    is_valid: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        """Lock calibration matrices as read-only copies and forbid replacing matrix attributes."""
        for attr in ("camera_matrix", "dist_coeffs", "homography", "lut_dx_mm", "lut_dy_mm"):
            arr = getattr(self, attr, None)
            if isinstance(arr, np.ndarray):
                ro = np.array(arr, dtype=np.float64, copy=True)
                ro.flags.writeable = False
                object.__setattr__(self, attr, ro)
        object.__setattr__(self, "_matrices_locked", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_matrices_locked", False) and name in (
            "camera_matrix", "dist_coeffs", "homography", "lut_dx_mm", "lut_dy_mm"
        ):
            raise AttributeError(f"CalibrationData.{name} 为只读标定矩阵，禁止在初始化后替换")
        object.__setattr__(self, name, value)

    def matches_resolution(self, width: int, height: int) -> bool:
        return self.image_width == int(width) and self.image_height == int(height)

    def matches_camera(self, model: str = "", serial: str = "") -> bool:
        if serial and (not self.camera_serial or self.camera_serial != serial):
            return False
        if self.camera_model and model and self.camera_model != model:
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "K": self.camera_matrix.tolist() if self.camera_matrix is not None else None,
            "D": self.dist_coeffs.reshape(-1).tolist() if self.dist_coeffs is not None else None,
            "H": self.homography.tolist() if self.homography is not None else None,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "chessboard_rows": int(self.chessboard_rows),
            "chessboard_cols": int(self.chessboard_cols),
            "square_size_mm": float(self.square_size_mm),
            "mean_reprojection_error_px": float(self.mean_reprojection_error_px),
            "rms_reprojection_error_px": float(self.rms_reprojection_error_px),
            "homography_reprojection_error_mm": float(self.homography_reprojection_error_mm),
            "per_image_errors_px": [float(e) for e in self.per_image_errors_px],
            "valid_image_count": int(self.valid_image_count),
            "calibration_date": self.calibration_date,
            "version": self.version,
            "camera_source": self.camera_source,
            "camera_model": self.camera_model,
            "camera_serial": self.camera_serial,
            "lens_model": self.lens_model,
            "mm_per_pixel": float(self.mm_per_pixel) if self.mm_per_pixel is not None else None,
            "lut_dx_mm": self.lut_dx_mm.tolist() if self.lut_dx_mm is not None else None,
            "lut_dy_mm": self.lut_dy_mm.tolist() if self.lut_dy_mm is not None else None,
            "lut_residual_rms_um": float(self.lut_residual_rms_um),
            "outer_offset_um": float(self.outer_offset_um),
            "inner_offset_um": float(self.inner_offset_um),
            "is_valid": bool(self.is_valid),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationData":
        required_keys = [
            "K", "D", "H", "image_width", "image_height",
            "chessboard_rows", "chessboard_cols", "square_size_mm",
        ]
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise ValueError(f"Calibration file missing required keys: {missing}")

        K = np.array(data["K"], dtype=np.float64)
        D = np.array(data["D"], dtype=np.float64).reshape(1, -1)
        H_raw = data.get("H")
        H = np.array(H_raw, dtype=np.float64) if H_raw is not None else None
        if K.shape != (3, 3):
            raise ValueError(f"Invalid K shape: {K.shape}")
        if H is not None and H.shape != (3, 3):
            raise ValueError(f"Invalid H shape: {H.shape}")
        lut_x_raw = data.get("lut_dx_mm")
        lut_y_raw = data.get("lut_dy_mm")
        lut_dx = np.array(lut_x_raw, dtype=np.float64) if lut_x_raw is not None else None
        lut_dy = np.array(lut_y_raw, dtype=np.float64) if lut_y_raw is not None else None
        if (lut_dx is not None) != (lut_dy is not None):
            lut_dx, lut_dy = None, None
        elif lut_dx is not None and (lut_dx.ndim != 2 or lut_dx.shape != lut_dy.shape):
            raise ValueError(f"Invalid 2D LUT shapes: {lut_dx.shape} vs {lut_dy.shape}")

        return cls(
            camera_matrix=K,
            dist_coeffs=D,
            homography=H,
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            chessboard_rows=int(data["chessboard_rows"]),
            chessboard_cols=int(data["chessboard_cols"]),
            square_size_mm=float(data["square_size_mm"]),
            mean_reprojection_error_px=float(data.get("mean_reprojection_error_px", 0.0)),
            rms_reprojection_error_px=float(data.get("rms_reprojection_error_px", 0.0)),
            homography_reprojection_error_mm=float(data.get("homography_reprojection_error_mm", 0.0)),
            per_image_errors_px=[float(e) for e in data.get("per_image_errors_px", [])],
            valid_image_count=int(data.get("valid_image_count", 0)),
            calibration_date=str(data.get("calibration_date", "")),
            version=str(data.get("version", "1.0.0")),
            camera_source=str(data.get("camera_source", "unknown")),
            camera_model=str(data.get("camera_model", "")),
            camera_serial=str(data.get("camera_serial", "")),
            lens_model=str(data.get("lens_model", "pinhole_homography")),
            mm_per_pixel=float(data["mm_per_pixel"]) if data.get("mm_per_pixel") is not None else None,
            lut_dx_mm=lut_dx,
            lut_dy_mm=lut_dy,
            lut_residual_rms_um=float(data.get("lut_residual_rms_um", 0.0)),
            outer_offset_um=float(data.get("outer_offset_um", 0.0)),
            inner_offset_um=float(data.get("inner_offset_um", 0.0)),
            is_valid=bool(data.get("is_valid", True)),
            notes=str(data.get("notes", "")),
        )

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str) -> "CalibrationData":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class CornerDetectionResult:
    success: bool
    corners: Optional[np.ndarray]
    vis_image: Optional[np.ndarray]
    image_width: int
    image_height: int
    reason: str = ""


def apply_white_border_mask(gray: np.ndarray, border_px: Optional[int] = None) -> np.ndarray:
    """
    在图像四周覆盖纯白像素边框，人为消除镜头视场边缘裁切出的残缺半截方格，
    帮助棋盘格检测算法稳定锁定中间完整子网格。
    """
    h, w = gray.shape[:2]
    if border_px is None:
        # 5472x3648 -> ~109 px (80~120 px range); scales proportionally for smaller images
        b = max(8, min(120, int(round(min(w, h) * 0.03))))
    else:
        b = max(0, int(border_px))
    if b <= 0 or 2 * b >= min(w, h):
        return gray.copy()
    masked = gray.copy()
    masked[:b, :] = 255
    masked[h - b :, :] = 255
    masked[:, :b] = 255
    masked[:, w - b :] = 255
    return masked


def clean_clipped_border_squares(gray: np.ndarray) -> np.ndarray:
    """
    将触碰图像四周边界的残缺/被裁切黑色方格连通域涂白成 255，
    避免满屏无留白棋盘格边缘的半截方格干扰角点拓扑检测。
    """
    h, w = gray.shape[:2]
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # 轻微腐蚀断开黑格在角点处的对角接触，再使用 4-连通避免串通内部方格
    k = max(3, min(7, int(round(min(h, w) / 250)) | 1))
    th_sep = cv2.erode(th, np.ones((k, k), np.uint8), iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th_sep, connectivity=4)
    kill_mask = np.zeros_like(gray)
    margin = 3
    for idx in range(1, num):
        x, y, bw, bh, _area = stats[idx]
        if x <= margin or y <= margin or (x + bw) >= (w - margin) or (y + bh) >= (h - margin):
            kill_mask[labels == idx] = 255
    if not np.any(kill_mask):
        return gray.copy()
    dk = k + 2
    kill_mask = cv2.dilate(kill_mask, np.ones((dk, dk), np.uint8), iterations=1)
    out = gray.copy()
    out[kill_mask > 0] = 255
    return out


def detect_chessboard_robust(
    gray: np.ndarray,
    pattern_size: Tuple[int, int],
    fast_mode: bool = False,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    防裁切棋盘格角点检测：
      1. 优先使用 cv2.findChessboardCornersSB()（抗无留白边框与局部子网格干扰）；
      2. 若直接检测失败，则在图像四周覆盖纯白边框掩膜消除边缘半截方格后重试；
      3. 回退传统 findChessboardCorners + 亚像素 cornerSubPix 精修。
    返回 (found, corners_in_full_res)。
    """
    h, w = gray.shape[:2]
    max_dim = 1600.0 if not fast_mode else 1400.0
    scale = min(1.0, max_dim / float(max(w, h)))
    work_full = (
        cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    inv_scale = 1.0 / scale
    sb_flags = 0 if fast_mode else (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK

    def _try_on(img_in: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        f, c = cv2.findChessboardCornersSB(img_in, pattern_size, flags=sb_flags)
        if f and c is not None:
            return True, c
        f, c = cv2.findChessboardCorners(img_in, pattern_size, flags=cb_flags)
        if f and c is not None:
            return True, c
        return False, None

    found, corners_work = _try_on(work_full)
    if not found:
        # 1) 先清理触碰图像四边的残缺半截黑格（对旋转/满屏局部视野棋盘格非常有效）
        work_clean = clean_clipped_border_squares(work_full)
        found, corners_work = _try_on(work_clean)
    if not found:
        # 2) 铺满视野无留白边框时，尝试渐进纯白边框掩膜制造干净外边界
        for ratio in (0.03, 0.08, 0.14):
            b_px = max(8, int(round(min(work_full.shape[:2]) * ratio)))
            work_masked = apply_white_border_mask(work_full, border_px=b_px)
            found, corners_work = _try_on(work_masked)
            if found:
                break

    if not found or corners_work is None:
        return False, None

    corners = (corners_work * np.float32(inv_scale)).astype(np.float32)
    win = max(5, min(15, int(round(min(w, h) / 250))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return True, corners


class CameraCalibrator:
    """Chessboard detection, intrinsic calibration (with pose quality check), undistortion, and homography."""

    def __init__(self) -> None:
        self._undistort_map_cache: Optional[Tuple[Tuple[Any, ...], np.ndarray, np.ndarray]] = None

    @staticmethod
    def build_object_points(rows: int, cols: int, square_size_mm: float) -> np.ndarray:
        objp = np.zeros((rows * cols, 3), dtype=np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * np.float32(square_size_mm)
        return objp

    def detect_chessboard_corners(
        self, image: np.ndarray, rows: int, cols: int, draw_visualization: bool = True,
        bit_depth: Optional[int] = None,
    ) -> CornerDetectionResult:
        if image is None or image.size == 0:
            return CornerDetectionResult(False, None, None, 0, 0, "输入图像为空")
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            vis = image.copy() if draw_visualization else None
        else:
            gray = image
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if draw_visualization else None
        if gray.dtype != np.uint8:
            if bit_depth is not None:
                denom = float((1 << int(bit_depth)) - 1)
            elif gray.dtype == np.uint16:
                denom = 65535.0
            else:
                denom = 255.0
            gray = np.clip((gray.astype(np.float32) / denom) * 255.0, 0, 255).astype(np.uint8)

        h, w = gray.shape[:2]
        pattern_size = (int(cols), int(rows))
        found, corners = detect_chessboard_robust(gray, pattern_size, fast_mode=False)

        if not found or corners is None:
            return CornerDetectionResult(False, None, vis, w, h, f"未能检测到 {cols}x{rows} 棋盘格内角点")

        if draw_visualization and vis is not None:
            cv2.drawChessboardCorners(vis, pattern_size, corners, True)
        return CornerDetectionResult(True, corners, vis, w, h, "角点检测成功")

    @staticmethod
    def _validate_pose_diversity(corner_list: List[np.ndarray], img_w: int, img_h: int) -> None:
        """Ensure calibration samples are not near-identical static copies."""
        if len(corner_list) < 3:
            return
        centers = np.array([np.mean(c.reshape(-1, 2), axis=0) for c in corner_list])
        spread_x = float(np.std(centers[:, 0])) / max(1, img_w)
        spread_y = float(np.std(centers[:, 1])) / max(1, img_h)
        # Also check aspect/orientation variation via bounding-box diagonal/ratio
        ratios = []
        for c in corner_list:
            pts = c.reshape(-1, 2)
            bw = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            bh = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            ratios.append(bw / max(bh, 1.0))
        ratio_std = float(np.std(ratios))
        if spread_x < 0.005 and spread_y < 0.005 and ratio_std < 0.005:
            raise CalibrationError("标定样本姿态变化过小（疑似重复拍摄同一静止位置），请按引导移动/倾斜标定板")

    def calibrate_intrinsics(
        self, images: List[np.ndarray], rows: int, cols: int, square_size_mm: float
    ) -> Dict[str, Any]:
        if len(images) < 3:
            raise CalibrationError("内参标定至少需要 3 张有效棋盘格图像（建议 12~15 张）")

        objp = self.build_object_points(rows, cols, square_size_mm)
        obj_points, img_points = [], []
        img_size: Optional[Tuple[int, int]] = None

        for img in images:
            res = self.detect_chessboard_corners(img, rows, cols, draw_visualization=False)
            if not res.success or res.corners is None:
                continue
            cur_size = (res.image_width, res.image_height)
            if img_size is None:
                img_size = cur_size
            elif cur_size != img_size:
                raise CalibrationError(f"标定图像分辨率不一致: {cur_size} != {img_size}")
            obj_points.append(objp)
            img_points.append(res.corners)

        if len(obj_points) < 3 or img_size is None:
            raise CalibrationError(f"有效棋盘格图像不足（仅 {len(obj_points)} 张）")

        self._validate_pose_diversity(img_points, img_size[0], img_size[1])

        rms_err, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)

        total_err, total_pts = 0.0, 0
        per_image_errors: List[float] = []
        for obj_p, img_p, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
            proj, _ = cv2.projectPoints(obj_p, rvec, tvec, K, D)
            diffs = np.linalg.norm(img_p.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
            per_image_errors.append(float(np.mean(diffs)))
            total_err += float(np.sum(diffs))
            total_pts += len(diffs)

        return {
            "K": K, "D": D, "rvecs": rvecs, "tvecs": tvecs,
            "image_width": img_size[0], "image_height": img_size[1],
            "mean_reprojection_error_px": float(total_err / max(1, total_pts)),
            "rms_reprojection_error_px": float(rms_err),
            "per_image_errors_px": per_image_errors,
            "valid_image_count": len(obj_points),
        }

    def calibrate_plane_homography(
        self, plane_image: np.ndarray, K: np.ndarray, D: np.ndarray,
        rows: int, cols: int, square_size_mm: float,
    ) -> Tuple[np.ndarray, float]:
        det = self.detect_chessboard_corners(plane_image, rows, cols, draw_visualization=False)
        if not det.success or det.corners is None:
            raise CalibrationError(f"测量平面标定角点检测失败: {det.reason}")
        undist_pts = cv2.undistortPoints(det.corners, K, D, P=K).reshape(-1, 2)
        world_pts = self.build_object_points(rows, cols, square_size_mm)[:, :2]
        H, _ = cv2.findHomography(undist_pts, world_pts, method=cv2.RANSAC, ransacReprojThreshold=1.0)
        if H is None:
            raise CalibrationError("findHomography 计算失败")
        mapped = cv2.perspectiveTransform(undist_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
        err_mm = float(np.mean(np.linalg.norm(mapped - world_pts, axis=1)))
        return H, err_mm

    @staticmethod
    def fit_residual_lut_2d(
        pts_uv: np.ndarray,
        residual_xy_mm: np.ndarray,
        img_w: int,
        img_h: int,
        grid_cols: int = 33,
        grid_rows: int = 23,
        reg_lambda: float = 0.015,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        使用局部紧支撑高斯 RBF 拟合全视野二维残差畸变场 (lut_dx_mm, lut_dy_mm)：
        - 在棋盘格覆盖区域内将镜头高阶径向/偏心/远心梯形残差插值至亚微米精度；
        - 在无标定方格的暗角外围平滑衰减至 0，彻底杜绝多项式或无界样条边缘外推发散。
        返回 (lut_dx_mm, lut_dy_mm, post_lut_rms_um)。
        """
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
        res = np.asarray(residual_xy_mm, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 12 or img_w <= 1 or img_h <= 1:
            z = np.zeros((grid_rows, grid_cols), dtype=np.float64)
            return z, z.copy(), 0.0

        norm_s = float(max(img_w, img_h))
        cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
        xy_n = np.column_stack([(pts[:, 0] - cx) / norm_s, (pts[:, 1] - cy) / norm_s])

        diff_mat = xy_n[:, None, :] - xy_n[None, :, :]
        d2_mat = diff_mat[:, :, 0] ** 2 + diff_mat[:, :, 1] ** 2
        d_mat = np.sqrt(d2_mat)
        np.fill_diagonal(d_mat, np.inf)
        med_nn = float(np.median(np.min(d_mat, axis=1)))
        sigma = float(np.clip(2.0 * med_nn, 0.10, 0.32))
        inv_2s2 = 0.5 / (sigma * sigma)

        phi_mat = np.exp(-d2_mat * inv_2s2) + np.eye(len(pts), dtype=np.float64) * float(reg_lambda)
        weights = np.linalg.solve(phi_mat, res)  # (N, 2)

        # Evaluate post-LUT residual RMS in micrometers on calibration nodes
        pred_nodes = np.exp(-d2_mat * inv_2s2) @ weights
        post_err_mm = np.hypot(res[:, 0] - pred_nodes[:, 0], res[:, 1] - pred_nodes[:, 1])
        post_rms_um = float(np.sqrt(np.mean(post_err_mm ** 2)) * 1000.0)

        gx = (np.linspace(0.0, float(img_w - 1), grid_cols) - cx) / norm_s
        gy = (np.linspace(0.0, float(img_h - 1), grid_rows) - cy) / norm_s
        ggx, ggy = np.meshgrid(gx, gy)
        grid_n = np.column_stack([ggx.ravel(), ggy.ravel()])  # (G, 2)

        g_diff = grid_n[:, None, :] - xy_n[None, :, :]
        g_d2 = g_diff[:, :, 0] ** 2 + g_diff[:, :, 1] ** 2
        g_pred = np.exp(-g_d2 * inv_2s2) @ weights
        lut_dx = g_pred[:, 0].reshape(grid_rows, grid_cols)
        lut_dy = g_pred[:, 1].reshape(grid_rows, grid_cols)
        return lut_dx, lut_dy, post_rms_um

    @staticmethod
    def _eval_lut_2d(
        pts_2d: np.ndarray,
        lut_dx: np.ndarray,
        lut_dy: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized bilinear lookup on 2D physical distortion residual grid."""
        gh, gw = lut_dx.shape
        sx = (gw - 1.0) / max(1.0, float(img_w - 1))
        sy = (gh - 1.0) / max(1.0, float(img_h - 1))
        gx = np.clip(pts_2d[:, 0] * sx, 0.0, gw - 1.0001)
        gy = np.clip(pts_2d[:, 1] * sy, 0.0, gh - 1.0001)
        x0 = np.floor(gx).astype(np.int32)
        y0 = np.floor(gy).astype(np.int32)
        x1 = np.minimum(x0 + 1, gw - 1)
        y1 = np.minimum(y0 + 1, gh - 1)
        fx = gx - x0
        fy = gy - y0
        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy
        dx = w00 * lut_dx[y0, x0] + w10 * lut_dx[y0, x1] + w01 * lut_dx[y1, x0] + w11 * lut_dx[y1, x1]
        dy = w00 * lut_dy[y0, x0] + w10 * lut_dy[y0, x1] + w01 * lut_dy[y1, x0] + w11 * lut_dy[y1, x1]
        return dx, dy

    def full_calibrate(
        self, images: List[np.ndarray], rows: int, cols: int, square_size_mm: float,
        plane_image: Optional[np.ndarray] = None, camera_source: str = "VirtualMockCamera",
        camera_model: str = "", camera_serial: str = "",
    ) -> CalibrationData:
        intr = self.calibrate_intrinsics(images, rows, cols, square_size_mm)
        ref_plane = plane_image if plane_image is not None else images[0]
        H, h_err_mm = self.calibrate_plane_homography(ref_plane, intr["K"], intr["D"], rows, cols, square_size_mm)
        # Build dense 2D residual LUT on the reference plane image to cancel higher-order field residuals
        lut_dx: Optional[np.ndarray] = None
        lut_dy: Optional[np.ndarray] = None
        lut_rms_um = 0.0
        det_plane = self.detect_chessboard_corners(ref_plane, rows, cols, draw_visualization=False)
        if det_plane.success and det_plane.corners is not None and len(det_plane.corners) >= 12:
            undist_pts = cv2.undistortPoints(det_plane.corners, intr["K"], intr["D"], P=intr["K"]).reshape(-1, 2)
            world_pts = self.build_object_points(rows, cols, square_size_mm)[:, :2].astype(np.float64)
            mapped = cv2.perspectiveTransform(undist_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
            lut_dx, lut_dy, lut_rms_um = self.fit_residual_lut_2d(
                undist_pts, world_pts - mapped, intr["image_width"], intr["image_height"]
            )
            h_err_mm = lut_rms_um / 1000.0

        # Approximate center mm/px from H Jacobian for quick UI display only
        p0 = np.array(self.pixel_to_world_raw(intr["image_width"] / 2.0, intr["image_height"] / 2.0, intr["K"], intr["D"], H))
        p1 = np.array(self.pixel_to_world_raw(intr["image_width"] / 2.0 + 100.0, intr["image_height"] / 2.0, intr["K"], intr["D"], H))
        approx_scale = float(np.linalg.norm(p1 - p0) / 100.0)
        return CalibrationData(
            camera_matrix=intr["K"], dist_coeffs=intr["D"], homography=H,
            image_width=intr["image_width"], image_height=intr["image_height"],
            chessboard_rows=rows, chessboard_cols=cols, square_size_mm=square_size_mm,
            mean_reprojection_error_px=intr["mean_reprojection_error_px"],
            rms_reprojection_error_px=intr["rms_reprojection_error_px"],
            homography_reprojection_error_mm=h_err_mm,
            per_image_errors_px=intr["per_image_errors_px"],
            valid_image_count=intr["valid_image_count"],
            calibration_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            version="1.1.0", camera_source=camera_source,
            camera_model=camera_model, camera_serial=camera_serial,
            lens_model="pinhole_homography", mm_per_pixel=approx_scale,
            lut_dx_mm=lut_dx, lut_dy_mm=lut_dy, lut_residual_rms_um=lut_rms_um,
            is_valid=True,
        )

    @staticmethod
    def pixel_to_world_raw(u: float, v: float, K: np.ndarray, D: np.ndarray, H: np.ndarray) -> Tuple[float, float]:
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        pt = cv2.undistortPoints(pt, K, D, P=K)
        world = cv2.perspectiveTransform(pt, H)
        return float(world[0, 0, 0]), float(world[0, 0, 1])

    def undistort_image(self, image: np.ndarray, calib: CalibrationData) -> np.ndarray:
        if not calib.matches_resolution(image.shape[1], image.shape[0]):
            raise CalibrationError(
                f"图像分辨率 ({image.shape[1]}x{image.shape[0]}) 与标定分辨率 "
                f"({calib.image_width}x{calib.image_height}) 不匹配"
            )
        key = (calib.image_width, calib.image_height, tuple(calib.camera_matrix.ravel()), tuple(calib.dist_coeffs.ravel()))
        if self._undistort_map_cache is None or self._undistort_map_cache[0] != key:
            map1, map2 = cv2.initUndistortRectifyMap(
                calib.camera_matrix, calib.dist_coeffs, np.eye(3), calib.camera_matrix,
                (calib.image_width, calib.image_height), cv2.CV_32FC1,
            )
            self._undistort_map_cache = (key, map1, map2)
        _, map1, map2 = self._undistort_map_cache
        return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def pixel_to_world(u: float, v: float, calib: CalibrationData, already_undistorted: bool = False) -> Tuple[float, float]:
        out = CameraCalibrator.pixels_to_world_batch(
            np.array([[float(u), float(v)]], dtype=np.float64), calib, already_undistorted=already_undistorted
        )
        return float(out[0, 0]), float(out[0, 1])

    @staticmethod
    def pixels_to_world_batch(pts_uv: np.ndarray, calib: CalibrationData, already_undistorted: bool = False) -> np.ndarray:
        if calib is None or not calib.is_valid or calib.homography is None:
            raise CalibrationError("标定参数无效或缺少平面单应性矩阵 H")
        pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        if not already_undistorted and not np.allclose(calib.dist_coeffs, 0.0):
            pts = cv2.undistortPoints(pts, calib.camera_matrix, calib.dist_coeffs, P=calib.camera_matrix)
        world = cv2.perspectiveTransform(pts, calib.homography).reshape(-1, 2)
        if calib.lut_dx_mm is not None and calib.lut_dy_mm is not None:
            dx, dy = CameraCalibrator._eval_lut_2d(
                pts.reshape(-1, 2), calib.lut_dx_mm, calib.lut_dy_mm, calib.image_width, calib.image_height
            )
            world[:, 0] += dx
            world[:, 1] += dy
        return world

    @staticmethod
    def world_to_pixel(x_mm: float, y_mm: float, calib: CalibrationData, distort: bool = False) -> Tuple[float, float]:
        if calib is None or not calib.is_valid or calib.homography is None:
            raise CalibrationError("标定参数无效或缺少平面单应性矩阵 H")
        H_inv = np.linalg.inv(calib.homography)
        wx, wy = float(x_mm), float(y_mm)
        undist_uv = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_inv).reshape(-1, 2)
        if calib.lut_dx_mm is not None and calib.lut_dy_mm is not None:
            for _ in range(2):
                dx, dy = CameraCalibrator._eval_lut_2d(
                    undist_uv, calib.lut_dx_mm, calib.lut_dy_mm, calib.image_width, calib.image_height
                )
                undist_uv = cv2.perspectiveTransform(
                    np.array([[[wx - float(dx[0]), wy - float(dy[0])]]], dtype=np.float64), H_inv
                ).reshape(-1, 2)
        if not distort or np.allclose(calib.dist_coeffs, 0.0):
            return float(undist_uv[0, 0]), float(undist_uv[0, 1])
        norm = np.linalg.inv(calib.camera_matrix) @ np.array([undist_uv[0, 0], undist_uv[0, 1], 1.0])
        proj, _ = cv2.projectPoints(
            np.array([[norm[0], norm[1], 1.0]], dtype=np.float64),
            np.zeros((3, 1)), np.zeros((3, 1)), calib.camera_matrix, calib.dist_coeffs,
        )
        return float(proj[0, 0, 0]), float(proj[0, 0, 1])

    @staticmethod
    def save_calibration(calib: CalibrationData, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        calib.save_json(path)

    @staticmethod
    def load_calibration(
        path: str,
        expected_width: Optional[int] = None,
        expected_height: Optional[int] = None,
        expected_model: str = "",
        expected_serial: str = "",
    ) -> CalibrationData:
        if not os.path.exists(path):
            raise CalibrationError(f"标定文件不存在: {path}")
        calib = CalibrationData.load_json(path)
        if not calib.is_valid or calib.homography is None:
            raise CalibrationError("标定文件无效或缺少平面单应性矩阵 H")
        if expected_width is not None and expected_height is not None:
            if not calib.matches_resolution(expected_width, expected_height):
                raise CalibrationError(
                    f"标定分辨率 ({calib.image_width}x{calib.image_height}) "
                    f"与当前相机分辨率 ({expected_width}x{expected_height}) 不匹配"
                )
        if not calib.matches_camera(expected_model, expected_serial):
            raise CalibrationError(
                f"标定相机 ({calib.camera_model}/{calib.camera_serial}) "
                f"与当前相机 ({expected_model}/{expected_serial}) 不匹配"
            )
        return calib
