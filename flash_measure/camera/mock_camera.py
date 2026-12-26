"""离线仿真背光场景生成器及物理针孔模型虚拟工业相机。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import queue
import threading
import time

import cv2
import numpy as np

from .camera_base import (
    BaseCamera,
    CameraConnectionError,
    CameraError,
    CameraFrame,
    CameraTimeoutError,
)


def generate_flash_test_image(width: int = 1600, height: int = 1200) -> np.ndarray:
    """
    生成模拟闪测仪背光视野图像（兼容原有批量多件测试接口）：
    - 3 个标准精密垫片/法兰件
    - 1 个尺寸超差的不良品
    """
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    parts = [
        (360, 320, 140, 56, 12.0, False),
        (1080, 340, 140, 56, 47.0, False),
        (420, 880, 140, 56, -28.0, False),
        (1140, 860, 154, 56, 73.0, True),
    ]
    for cx, cy, r_out, r_in, angle_deg, is_ng in parts:
        cv2.circle(img, (cx, cy), r_out, (18, 18, 18), -1, lineType=cv2.LINE_AA)
        rad = np.deg2rad(angle_deg)
        for sign in (-1, 1):
            ex = int(cx + sign * (r_out + 12) * np.cos(rad))
            ey = int(cy + sign * (r_out + 12) * np.sin(rad))
            cv2.circle(img, (ex, ey), 22, (18, 18, 18), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r_in, (245, 245, 245), -1, lineType=cv2.LINE_AA)
        if is_ng:
            cv2.circle(img, (cx + r_out - 6, cy), 14, (245, 245, 245), -1, lineType=cv2.LINE_AA)
    return img


class BaseImagingModel(ABC):
    """Extensible optical imaging model interface (pinhole, telecentric, etc.)."""

    @abstractmethod
    def get_camera_matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix K."""

    @abstractmethod
    def get_distortion_coeffs(self) -> np.ndarray:
        """Return distortion vector [k1, k2, p1, p2, k3]."""

    @abstractmethod
    def ray_plane_intersection(
        self, rvec: np.ndarray, tvec: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map every pixel (u, v) to plane coordinates (X, Y) in mm."""


class PinholeImagingModel(BaseImagingModel):
    """Physical pinhole camera model with radial/tangential lens distortion."""

    def __init__(
        self,
        width: int = 4096,
        height: int = 3072,
        fov_width_mm: float = 100.0,
        fov_height_mm: float = 75.0,
        working_distance_mm: float = 250.0,
        k1: float = -0.08,
        k2: float = 0.02,
        p1: float = 0.0005,
        p2: float = -0.0005,
        k3: float = 0.0,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fov_width_mm = float(fov_width_mm)
        self.fov_height_mm = float(fov_height_mm)
        self.working_distance_mm = float(working_distance_mm)

        fx = (self.width * self.working_distance_mm) / self.fov_width_mm
        fy = (self.height * self.working_distance_mm) / self.fov_height_mm
        self.cx = float(cx) if cx is not None else self.width / 2.0
        self.cy = float(cy) if cy is not None else self.height / 2.0

        self.K = np.array(
            [[fx, 0.0, self.cx], [0.0, fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.D = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
        self._cached_key: Optional[Tuple[Any, ...]] = None
        self._xn_map: Optional[np.ndarray] = None
        self._yn_map: Optional[np.ndarray] = None

    def get_camera_matrix(self) -> np.ndarray:
        return self.K.copy()

    def get_distortion_coeffs(self) -> np.ndarray:
        return self.D.copy()

    def _ensure_ray_maps(self) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute exact normalized undistorted ray directions (xn, yn) via Brown-Conrady."""
        key = (self.width, self.height, tuple(self.K.ravel()), tuple(self.D.ravel()))
        if self._cached_key == key and self._xn_map is not None and self._yn_map is not None:
            return self._xn_map, self._yn_map

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        k1, k2, p1, p2, k3 = [np.float32(v) for v in self.D[:5]]

        us = np.arange(self.width, dtype=np.float32)
        vs = np.arange(self.height, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        xd = (uu - np.float32(cx)) / np.float32(fx)
        yd = (vv - np.float32(cy)) / np.float32(fy)

        x = xd.copy()
        y = yd.copy()
        for _ in range(8):
            r2 = x * x + y * y
            icdist = np.float32(1.0) / (
                np.float32(1.0) + ((k3 * r2 + k2) * r2 + k1) * r2
            )
            dx = np.float32(2.0) * p1 * x * y + p2 * (r2 + np.float32(2.0) * x * x)
            dy = p1 * (r2 + np.float32(2.0) * y * y) + np.float32(2.0) * p2 * x * y
            x = (xd - dx) * icdist
            y = (yd - dy) * icdist

        self._xn_map = x
        self._yn_map = y
        self._cached_key = key
        return self._xn_map, self._yn_map

    def ray_plane_intersection(
        self, rvec: np.ndarray, tvec: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        xn, yn = self._ensure_ray_maps()
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        Rt = R.T
        b = Rt @ t

        ax = np.float32(Rt[0, 0]) * xn + np.float32(Rt[0, 1]) * yn + np.float32(Rt[0, 2])
        ay = np.float32(Rt[1, 0]) * xn + np.float32(Rt[1, 1]) * yn + np.float32(Rt[1, 2])
        az = np.float32(Rt[2, 0]) * xn + np.float32(Rt[2, 1]) * yn + np.float32(Rt[2, 2])
        az = np.where(np.abs(az) < 1e-6, np.float32(1e-6), az)
        lam = np.float32(b[2]) / az
        return lam * ax - np.float32(b[0]), lam * ay - np.float32(b[1])


class TelecentricImagingModel(BaseImagingModel):
    """Telecentric orthographic imaging model."""

    def __init__(
        self,
        width: int = 4096,
        height: int = 3072,
        fov_width_mm: float = 100.0,
        fov_height_mm: float = 75.0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.mm_per_px_x = fov_width_mm / float(width)
        self.mm_per_px_y = fov_height_mm / float(height)
        self.K = np.array(
            [
                [1.0 / self.mm_per_px_x, 0.0, width / 2.0],
                [0.0, 1.0 / self.mm_per_px_y, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.D = np.zeros(5, dtype=np.float64)

    def get_camera_matrix(self) -> np.ndarray:
        return self.K.copy()

    def get_distortion_coeffs(self) -> np.ndarray:
        return self.D.copy()

    def ray_plane_intersection(
        self, rvec: np.ndarray, tvec: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        us = np.arange(self.width, dtype=np.float32) - np.float32(self.width / 2.0)
        vs = np.arange(self.height, dtype=np.float32) - np.float32(self.height / 2.0)
        uu, vv = np.meshgrid(us, vs)
        return (
            uu * np.float32(self.mm_per_px_x) - np.float32(tvec[0]),
            vv * np.float32(self.mm_per_px_y) - np.float32(tvec[1]),
        )


@dataclass
class PartGroundTruth:
    """Independent ground-truth dimensions of a simulated part (for testing ONLY)."""

    part_type: str
    is_ng: bool
    center_x_mm: float
    center_y_mm: float
    angle_deg: float
    dimensions_mm: Dict[str, float] = field(default_factory=dict)
    holes_mm: List[Dict[str, float]] = field(default_factory=list)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class VirtualMockCamera(BaseCamera):
    """Virtual industrial camera with physical imaging, chessboard, and precision parts."""

    OUTPUT_MODES = ("chessboard", "good_part", "ng_part", "local_folder")
    PART_TYPES = ("rect_stamping", "flange_connector")

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        self.device_id = str(cfg.get("device_id", "MOCK-VMQ-001"))
        self.width = int(cfg.get("width", 4096))
        self.height = int(cfg.get("height", 3072))
        self.fov_width_mm = float(cfg.get("fov_width_mm", 100.0))
        self.fov_height_mm = float(cfg.get("fov_height_mm", 75.0))
        self.working_distance_mm = float(cfg.get("working_distance_mm", 250.0))

        self.k1 = float(cfg.get("distortion_k1", -0.08))
        self.k2 = float(cfg.get("distortion_k2", 0.02))
        self.p1 = float(cfg.get("distortion_p1", 0.0005))
        self.p2 = float(cfg.get("distortion_p2", -0.0005))
        self.k3 = float(cfg.get("distortion_k3", 0.0))

        self.noise_std = float(cfg.get("noise_std", 2.0))
        self.blur_sigma = float(cfg.get("blur_sigma", 0.8))
        self.exposure_us = float(cfg.get("exposure_us", 10000.0))
        self.gain_db = float(cfg.get("gain_db", 0.0))
        self.pixel_format = str(cfg.get("pixel_format", "Mono8"))

        self.chessboard_rows = int(cfg.get("chessboard_rows", 9))
        self.chessboard_cols = int(cfg.get("chessboard_cols", 12))
        self.square_size_mm = float(cfg.get("square_size_mm", 5.0))

        self.output_mode = str(cfg.get("output_mode", "good_part"))
        self.part_type = str(cfg.get("part_type", "rect_stamping"))
        self.local_image_dir = str(cfg.get("local_image_dir", "data/mock_samples"))

        seed = cfg.get("random_seed", None)
        self._rng = np.random.default_rng(seed)

        self._imaging = self._build_imaging_model()
        self._opened = False
        self._grabbing = False
        self._frame_id = 0
        self._chessboard_pose_idx = 0
        self._local_image_idx = 0
        self._last_ground_truth: Optional[PartGroundTruth] = None
        self._frame_queue: "queue.Queue[CameraFrame]" = queue.Queue(maxsize=4)
        self._grab_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def _build_imaging_model(self) -> PinholeImagingModel:
        return PinholeImagingModel(
            width=self.width,
            height=self.height,
            fov_width_mm=self.fov_width_mm,
            fov_height_mm=self.fov_height_mm,
            working_distance_mm=self.working_distance_mm,
            k1=self.k1,
            k2=self.k2,
            p1=self.p1,
            p2=self.p2,
            k3=self.k3,
        )

    def update_parameters(self, **kwargs: Any) -> None:
        rebuild = False
        for key, val in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, val)
                if key in (
                    "width", "height", "fov_width_mm", "fov_height_mm",
                    "working_distance_mm", "k1", "k2", "p1", "p2", "k3",
                ):
                    rebuild = True
        if "random_seed" in kwargs:
            self._rng = np.random.default_rng(kwargs["random_seed"])
        if rebuild:
            self._imaging = self._build_imaging_model()

    def get_true_calibration_reference(self) -> Dict[str, Any]:
        return {
            "K": self._imaging.get_camera_matrix(),
            "D": self._imaging.get_distortion_coeffs(),
            "width": self.width,
            "height": self.height,
            "working_distance_mm": self.working_distance_mm,
        }

    def get_last_ground_truth(self) -> Optional[PartGroundTruth]:
        return self._last_ground_truth

    def enumerate_devices(self) -> List[Dict[str, Any]]:
        return [
            {
                "device_id": self.device_id,
                "model": "VMQ-VirtualCam-12MP",
                "serial_number": "VMQ-SIM-2026001",
                "transport": "Virtual",
                "available": True,
            }
        ]

    def open(self, device_id: Optional[str] = None) -> bool:
        if device_id is not None and device_id != self.device_id:
            raise CameraConnectionError(f"Unknown virtual device: {device_id}")
        self._opened = True
        return True

    def close(self) -> None:
        self.stop_grabbing()
        self._opened = False

    def start_grabbing(self) -> None:
        if not self._opened:
            raise CameraConnectionError("Camera is not opened")
        if self._grabbing:
            return
        self._stop_event.clear()
        self._grabbing = True
        self._grab_thread = threading.Thread(
            target=self._grab_loop, name="MockGrabThread", daemon=True
        )
        self._grab_thread.start()

    def stop_grabbing(self) -> None:
        self._stop_event.set()
        self._grabbing = False
        if self._grab_thread is not None and self._grab_thread.is_alive():
            self._grab_thread.join(timeout=2.0)
        self._grab_thread = None
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            frame = self._generate_next_frame()
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put(frame)
            time.sleep(0.1)

    def software_trigger(self) -> CameraFrame:
        if not self._opened:
            raise CameraConnectionError("Camera must be opened before software_trigger")
        return self._generate_next_frame()

    def get_frame(self, timeout_ms: int = 1000) -> CameraFrame:
        if not self._opened:
            raise CameraConnectionError("Camera is not opened")
        if not self._grabbing:
            return self.software_trigger()
        try:
            return self._frame_queue.get(timeout=timeout_ms / 1000.0)
        except queue.Empty as exc:
            raise CameraTimeoutError("Timeout waiting for virtual camera frame") from exc

    def set_exposure(self, value: float) -> None:
        if value <= 0:
            raise ValueError("Exposure must be positive")
        self.exposure_us = float(value)

    def set_gain(self, value: float) -> None:
        self.gain_db = float(value)

    def is_opened(self) -> bool:
        return self._opened

    def is_grabbing(self) -> bool:
        return self._grabbing

    def get_resolution(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def _generate_next_frame(self) -> CameraFrame:
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id

        mode = self.output_mode
        if mode == "chessboard":
            gray_f = self._render_chessboard_pose(self._chessboard_pose_idx)
            self._chessboard_pose_idx += 1
            self._last_ground_truth = None
        elif mode == "good_part":
            gray_f = self._render_part(is_ng=False)
        elif mode == "ng_part":
            gray_f = self._render_part(is_ng=True)
        elif mode == "local_folder":
            return self._read_local_folder_frame(fid)
        else:
            raise CameraError(f"Unsupported output_mode: {mode}")

        img_out = self._apply_sensor_effects_and_format(gray_f)
        return CameraFrame(
            image=img_out,
            width=img_out.shape[1],
            height=img_out.shape[0],
            pixel_format=self.pixel_format,
            timestamp=time.time(),
            frame_id=fid,
        )

    def _apply_sensor_effects_and_format(self, gray_f: np.ndarray) -> np.ndarray:
        if self.blur_sigma > 0.1:
            ksize = max(3, int(round(self.blur_sigma * 4)) | 1)
            gray_f = cv2.GaussianBlur(gray_f, (ksize, ksize), self.blur_sigma)

        exp_factor = np.clip(self.exposure_us / 10000.0, 0.2, 3.0)
        gain_factor = 10.0 ** (self.gain_db / 20.0)
        gray_f = gray_f * np.float32(exp_factor * gain_factor)

        if self.noise_std > 0:
            noise = self._rng.normal(0.0, self.noise_std, size=gray_f.shape).astype(np.float32)
            gray_f = gray_f + noise

        if self.pixel_format in ("Mono12", "Mono12Packed"):
            return np.clip((gray_f / 255.0) * 4095.0, 0, 4095).astype(np.uint16)

        gray_u8 = np.clip(gray_f, 0, 255).astype(np.uint8)
        if self.pixel_format in ("BGR8", "RGB8"):
            return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
        return gray_u8

    def _build_chessboard_poses(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        cols, rows, sq = self.chessboard_cols, self.chessboard_rows, self.square_size_mm
        cx_b, cy_b = (cols - 1) * sq / 2.0, (rows - 1) * sq / 2.0
        specs = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (18.0, -10.0, 8.0, -10.0, -6.0, -10.0),
            (-18.0, 12.0, -12.0, 10.0, 6.0, -5.0),
            (15.0, 15.0, 22.0, -12.0, 7.0, 10.0),
            (-16.0, -14.0, -20.0, 12.0, -7.0, 5.0),
            (24.0, 0.0, 5.0, 0.0, -8.0, 12.0),
            (-24.0, 0.0, -5.0, 0.0, 8.0, 12.0),
            (0.0, 24.0, 10.0, -12.0, 0.0, 15.0),
            (0.0, -24.0, -10.0, 12.0, 0.0, 15.0),
            (12.0, -18.0, 35.0, -8.0, -5.0, -12.0),
            (-12.0, 18.0, -35.0, 8.0, 5.0, -12.0),
            (20.0, 14.0, 45.0, 6.0, -6.0, 18.0),
            (-20.0, -14.0, -45.0, -6.0, 6.0, 18.0),
            (8.0, 8.0, 90.0, 0.0, 0.0, 20.0),
            (16.0, -16.0, 15.0, 11.0, -6.0, 8.0),
            (-16.0, 16.0, -15.0, -11.0, 6.0, 8.0),
            (22.0, -8.0, -28.0, -9.0, -7.0, 0.0),
            (-22.0, 8.0, 28.0, 9.0, 7.0, 0.0),
        ]
        poses: List[Tuple[np.ndarray, np.ndarray]] = []
        for rx, ry, rz, dx, dy, dz in specs:
            Rx = cv2.Rodrigues(np.array([np.deg2rad(rx), 0.0, 0.0]))[0]
            Ry = cv2.Rodrigues(np.array([0.0, np.deg2rad(ry), 0.0]))[0]
            Rz = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(rz)]))[0]
            R = Rz @ Ry @ Rx
            rvec, _ = cv2.Rodrigues(R)
            tvec = np.array([dx, dy, self.working_distance_mm + dz], dtype=np.float64) - R @ np.array([cx_b, cy_b, 0.0])
            if self._chessboard_in_bounds(rvec, tvec):
                poses.append((rvec, tvec))
        return poses

    def _chessboard_in_bounds(self, rvec: np.ndarray, tvec: np.ndarray) -> bool:
        sq = self.square_size_mm
        pts_3d = np.array(
            [
                [-sq, -sq, 0.0],
                [self.chessboard_cols * sq, -sq, 0.0],
                [self.chessboard_cols * sq, self.chessboard_rows * sq, 0.0],
                [-sq, self.chessboard_rows * sq, 0.0],
            ],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, self._imaging.K, self._imaging.D)
        proj = proj.reshape(-1, 2)
        margin = 30.0
        return bool(
            np.all(proj[:, 0] > margin)
            and np.all(proj[:, 0] < self.width - margin)
            and np.all(proj[:, 1] > margin)
            and np.all(proj[:, 1] < self.height - margin)
        )

    def _render_chessboard_pose(self, pose_idx: int) -> np.ndarray:
        poses = self._build_chessboard_poses()
        if not poses:
            raise CameraError("No valid chessboard pose fits within camera FOV")
        rvec, tvec = poses[pose_idx % len(poses)]
        return self.render_chessboard_from_pose(rvec, tvec)

    def render_chessboard_from_pose(self, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        X, Y = self._imaging.ray_plane_intersection(rvec, tvec)
        sq = np.float32(self.square_size_mm)
        cols, rows = self.chessboard_cols, self.chessboard_rows
        u_sq, v_sq = X / sq, Y / sq
        px_per_sq = sq / np.float32(self.fov_width_mm / float(self.width))
        dx_px = np.abs(u_sq - np.round(u_sq)) * px_per_sq
        dy_px = np.abs(v_sq - np.round(v_sq)) * px_per_sq
        is_black = ((np.floor(u_sq).astype(np.int32) + np.floor(v_sq).astype(np.int32)) & 1) == 0
        blend = _smoothstep(0.0, 0.9, np.minimum(dx_px, dy_px))
        checker = np.where(is_black, 130.0 - 105.0 * blend, 130.0 + 105.0 * blend)
        in_squares = (X >= -sq) & (X <= cols * sq) & (Y >= -sq) & (Y <= rows * sq)
        in_paper = (X >= -2.0 * sq) & (X <= (cols + 1.0) * sq) & (Y >= -2.0 * sq) & (Y <= (rows + 1.0) * sq)
        img = np.full(X.shape, 70.0, dtype=np.float32)
        img = np.where(in_paper, 235.0, img)
        return np.where(in_squares, checker, img)

    def generate_calibration_sequence(self, count: int = 15) -> List[CameraFrame]:
        frames: List[CameraFrame] = []
        saved_mode, saved_idx = self.output_mode, self._chessboard_pose_idx
        try:
            self.output_mode = "chessboard"
            self._chessboard_pose_idx = 0
            for _ in range(count):
                frames.append(self._generate_next_frame())
        finally:
            self.output_mode = saved_mode
            self._chessboard_pose_idx = saved_idx
        return frames

    def _render_part(
        self,
        is_ng: bool = False,
        angle_deg: Optional[float] = None,
        offset_x_mm: Optional[float] = None,
        offset_y_mm: Optional[float] = None,
        ng_defect_type: Optional[str] = None,
    ) -> np.ndarray:
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.array([0.0, 0.0, self.working_distance_mm], dtype=np.float64)
        X, Y = self._imaging.ray_plane_intersection(rvec, tvec)

        if angle_deg is None:
            angle_deg = float(self._rng.uniform(0.0, 360.0))
        if offset_x_mm is None:
            offset_x_mm = float(self._rng.uniform(-10.0, 10.0))
        if offset_y_mm is None:
            offset_y_mm = float(self._rng.uniform(-7.0, 7.0))

        theta = np.deg2rad(angle_deg)
        c, s = np.float32(np.cos(theta)), np.float32(np.sin(theta))
        dx, dy = X - np.float32(offset_x_mm), Y - np.float32(offset_y_mm)
        xp = c * dx + s * dy
        yp = -s * dx + c * dy
        mm_per_px = np.float32(self.fov_width_mm / float(self.width))

        if self.part_type == "flange_connector":
            return self._render_flange_part(xp, yp, mm_per_px, is_ng, offset_x_mm, offset_y_mm, angle_deg, ng_defect_type)
        return self._render_rect_stamping_part(xp, yp, mm_per_px, is_ng, offset_x_mm, offset_y_mm, angle_deg, ng_defect_type)

    def render_part_deterministic(
        self,
        part_type: str,
        is_ng: bool,
        angle_deg: float,
        offset_x_mm: float,
        offset_y_mm: float,
        ng_defect_type: Optional[str] = None,
    ) -> Tuple[CameraFrame, PartGroundTruth]:
        saved_type = self.part_type
        try:
            self.part_type = part_type
            gray_f = self._render_part(
                is_ng=is_ng,
                angle_deg=angle_deg,
                offset_x_mm=offset_x_mm,
                offset_y_mm=offset_y_mm,
                ng_defect_type=ng_defect_type,
            )
            img_out = self._apply_sensor_effects_and_format(gray_f)
            with self._lock:
                self._frame_id += 1
                fid = self._frame_id
            frame = CameraFrame(
                image=img_out,
                width=img_out.shape[1],
                height=img_out.shape[0],
                pixel_format=self.pixel_format,
                timestamp=time.time(),
                frame_id=fid,
            )
            assert self._last_ground_truth is not None
            return frame, self._last_ground_truth
        finally:
            self.part_type = saved_type

    def _render_rect_stamping_part(
        self, xp: np.ndarray, yp: np.ndarray, mm_per_px: np.float32,
        is_ng: bool, cx_mm: float, cy_mm: float, angle_deg: float, ng_defect_type: Optional[str],
    ) -> np.ndarray:
        length_mm, width_mm = 60.00, 40.00
        holes = [
            {"name": "hole_1", "x": -15.0, "y": -8.0, "diameter": 8.00},
            {"name": "hole_2", "x": 15.0, "y": -6.0, "diameter": 10.00},
            {"name": "hole_3", "x": 0.0, "y": 10.0, "diameter": 6.00},
        ]
        if is_ng:
            defect = ng_defect_type or str(self._rng.choice(["length_over", "length_under", "hole1_small", "hole2_large", "hole1_shift"]))
            if defect == "length_over":
                length_mm += 0.35
            elif defect == "length_under":
                length_mm -= 0.25
            elif defect == "hole1_small":
                holes[0]["diameter"] -= 0.30
            elif defect == "hole2_large":
                holes[1]["diameter"] += 0.30
            elif defect == "hole1_shift":
                holes[0]["x"] += 0.45

        dx_box = np.abs(xp) - np.float32(length_mm / 2.0)
        dy_box = np.abs(yp) - np.float32(width_mm / 2.0)
        sdf_rect = (np.sqrt(np.maximum(dx_box, 0.0) ** 2 + np.maximum(dy_box, 0.0) ** 2) + np.minimum(np.maximum(dx_box, dy_box), 0.0)) / mm_per_px
        part_mask = 1.0 - _smoothstep(-0.75, 0.75, sdf_rect)

        for h in holes:
            d_hole = (np.sqrt((xp - np.float32(h["x"])) ** 2 + (yp - np.float32(h["y"])) ** 2) - np.float32(h["diameter"] / 2.0)) / mm_per_px
            part_mask = np.minimum(part_mask, _smoothstep(-0.75, 0.75, d_hole))

        img = np.float32(230.0) - part_mask * np.float32(195.0)
        c_dist = float(np.hypot(holes[0]["x"] - holes[1]["x"], holes[0]["y"] - holes[1]["y"]))
        self._last_ground_truth = PartGroundTruth(
            part_type="rect_stamping", is_ng=is_ng, center_x_mm=cx_mm, center_y_mm=cy_mm, angle_deg=angle_deg,
            dimensions_mm={
                "length_mm": length_mm, "width_mm": width_mm,
                "hole_1_diameter_mm": holes[0]["diameter"],
                "hole_2_diameter_mm": holes[1]["diameter"],
                "hole_3_diameter_mm": holes[2]["diameter"],
                "hole_1_2_distance_mm": c_dist,
            },
            holes_mm=holes,
        )
        return img

    def _render_flange_part(
        self, xp: np.ndarray, yp: np.ndarray, mm_per_px: np.float32,
        is_ng: bool, cx_mm: float, cy_mm: float, angle_deg: float, ng_defect_type: Optional[str],
    ) -> np.ndarray:
        outer_d, inner_d, inner_dx, inner_dy = 56.00, 24.00, 0.0, 0.0
        mount_holes = [
            {"name": "mount_1", "x": 19.0, "y": 0.0, "diameter": 6.00},
            {"name": "mount_2", "x": -9.5, "y": 16.454, "diameter": 5.00},
            {"name": "mount_3", "x": -11.0, "y": -15.492, "diameter": 7.00},
        ]
        if is_ng:
            defect = ng_defect_type or str(self._rng.choice(["outer_over", "inner_small", "concentricity_ng", "mount1_large"]))
            if defect == "outer_over":
                outer_d += 0.35
            elif defect == "inner_small":
                inner_d -= 0.28
            elif defect == "concentricity_ng":
                inner_dx, inner_dy = 0.35, 0.15
            elif defect == "mount1_large":
                mount_holes[0]["diameter"] += 0.30

        sdf_outer = (np.sqrt(xp**2 + yp**2) - np.float32(outer_d / 2.0)) / mm_per_px
        part_mask = 1.0 - _smoothstep(-0.75, 0.75, sdf_outer)
        sdf_inner = (np.sqrt((xp - np.float32(inner_dx))**2 + (yp - np.float32(inner_dy))**2) - np.float32(inner_d / 2.0)) / mm_per_px
        part_mask = np.minimum(part_mask, _smoothstep(-0.75, 0.75, sdf_inner))
        for h in mount_holes:
            d_hole = (np.sqrt((xp - np.float32(h["x"]))**2 + (yp - np.float32(h["y"]))**2) - np.float32(h["diameter"] / 2.0)) / mm_per_px
            part_mask = np.minimum(part_mask, _smoothstep(-0.75, 0.75, d_hole))

        img = np.float32(230.0) - part_mask * np.float32(195.0)
        offset = float(np.hypot(inner_dx, inner_dy))
        self._last_ground_truth = PartGroundTruth(
            part_type="flange_connector", is_ng=is_ng, center_x_mm=cx_mm, center_y_mm=cy_mm, angle_deg=angle_deg,
            dimensions_mm={
                "outer_diameter_mm": outer_d, "inner_diameter_mm": inner_d,
                "center_offset_mm": offset, "concentricity_mm": 2.0 * offset,
                "mount_1_diameter_mm": mount_holes[0]["diameter"],
                "mount_2_diameter_mm": mount_holes[1]["diameter"],
                "mount_3_diameter_mm": mount_holes[2]["diameter"],
            },
            holes_mm=mount_holes,
        )
        return img

    def _read_local_folder_frame(self, frame_id: int) -> CameraFrame:
        folder = Path(self.local_image_dir)
        if not folder.exists():
            raise CameraError(f"Local image directory does not exist: {folder}")
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)
        if not files:
            raise CameraError(f"No image files found in {folder}")
        path = files[self._local_image_idx % len(files)]
        self._local_image_idx += 1
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise CameraError(f"Failed to read local image: {path}")
        if img.ndim == 2:
            fmt = "Mono12" if img.dtype == np.uint16 else "Mono8"
        elif img.ndim == 3 and img.shape[2] == 3:
            fmt = "BGR8"
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            fmt = "BGR8"
        return CameraFrame(image=img, width=img.shape[1], height=img.shape[0], pixel_format=fmt, timestamp=time.time(), frame_id=frame_id)
