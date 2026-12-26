"""无头标定业务控制器：承载相机匹配校验、12 角度内参+Homography 标定及存档管理。"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from flash_measure.calibration.homography_calib import CalibrationData, CameraCalibrator


@dataclass(frozen=True)
class CalibrationCheckResult:
    """Result of validating active calibration against current camera identity & resolution."""

    is_valid: bool
    scale_source: str
    message: str
    allow_undistort: bool = False


class CalibrationController:
    """Headless controller for calibration lifecycle & camera-identity validation."""

    def __init__(self, calibrator: Optional[CameraCalibrator] = None) -> None:
        self.calibrator = calibrator or CameraCalibrator()

    @staticmethod
    def validate_against_camera(
        calib_data: Optional[CalibrationData],
        *,
        width: int,
        height: int,
        model: str = "",
        serial: str = "",
        cached_verified: bool = False,
        cached_resolution: Tuple[int, int] = (0, 0),
        cached_serial: str = "",
    ) -> CalibrationCheckResult:
        """Pure business check matching active calibration.json or quick scale against camera."""
        if calib_data is not None:
            if not calib_data.is_valid:
                return CalibrationCheckResult(
                    is_valid=False,
                    scale_source="uncalibrated",
                    message=f"警告: 当前标定档案无效，请重新标定",
                    allow_undistort=False,
                )
            if not calib_data.matches_resolution(width, height) or not calib_data.matches_camera(model, serial):
                return CalibrationCheckResult(
                    is_valid=False,
                    scale_source="uncalibrated",
                    message=f"警告: 当前画面 ({width}×{height}) 与 calibration.json 不匹配，请重新标定",
                    allow_undistort=False,
                )
            return CalibrationCheckResult(
                is_valid=True,
                scale_source="calibration.json",
                message="标定有效 (calibration.json)",
                allow_undistort=True,
            )

        if cached_verified:
            res_mismatch = cached_resolution != (0, 0) and cached_resolution != (width, height)
            serial_mismatch = bool(cached_serial and serial and cached_serial != serial)
            if res_mismatch or serial_mismatch:
                return CalibrationCheckResult(
                    is_valid=False,
                    scale_source="uncalibrated",
                    message=f"警告: 当前 ({width}×{height}) 与缓存当量 ({cached_resolution[0]}×{cached_resolution[1]}) 不一致，请重新标定！",
                    allow_undistort=False,
                )
            return CalibrationCheckResult(
                is_valid=True,
                scale_source="chessboard_quick",
                message="快速当量有效",
                allow_undistort=False,
            )

        return CalibrationCheckResult(
            is_valid=False,
            scale_source="uncalibrated",
            message="未完成物理标定",
            allow_undistort=False,
        )

    def run_full_calibration(
        self,
        samples: List[np.ndarray],
        *,
        rows: int,
        cols: int,
        square_size_mm: float,
        plane_image: Optional[np.ndarray] = None,
        camera_source: str = "HikMVSCamera",
        camera_model: str = "",
        camera_serial: str = "",
        save_path: Optional[Path] = None,
    ) -> CalibrationData:
        """Execute 12+ pose intrinsic + planar homography calibration headlessly."""
        calib = self.calibrator.full_calibrate(
            samples,
            rows=rows,
            cols=cols,
            square_size_mm=square_size_mm,
            plane_image=plane_image if plane_image is not None else samples[0],
            camera_source=camera_source,
            camera_model=camera_model,
            camera_serial=camera_serial,
        )
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            self.calibrator.save_calibration(calib, str(save_path))
        return calib
