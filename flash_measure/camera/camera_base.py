"""Unified camera abstraction and CameraFrame data model for E:\检测仪."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Base exception for camera driver errors."""


class CameraNotAvailableError(CameraError):
    """Raised when a camera driver or SDK is not available."""


class CameraConnectionError(CameraError):
    """Raised when opening or communicating with a camera fails."""


class CameraTimeoutError(CameraError):
    """Raised when frame acquisition times out."""


@dataclass
class CameraFrame:
    """Unified frame returned by virtual and hardware camera drivers."""

    image: np.ndarray
    width: int
    height: int
    pixel_format: str
    timestamp: float
    frame_id: int

    def to_gray_uint8(self) -> np.ndarray:
        """Convert frame to 8-bit grayscale strictly by declared pixel_format (never infer bit depth from frame max)."""
        img = self.image
        if img is None:
            raise ValueError("CameraFrame.image is None")
        fmt = self.pixel_format
        if fmt == "Mono8":
            return img.astype(np.uint8, copy=False) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if fmt in ("Mono10", "Mono10Packed") and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 1023.0) * 255.0, 0, 255).astype(np.uint8)
        if fmt in ("Mono12", "Mono12Packed") and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 4095.0) * 255.0, 0, 255).astype(np.uint8)
        if fmt == "Mono16" and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 65535.0) * 255.0, 0, 255).astype(np.uint8)
        if img.dtype == np.uint16:
            raise ValueError(
                f"无法为未知高位深像素格式 '{fmt}' 推断有效位深，请显式指定 Mono10/Mono10Packed/Mono12/Mono12Packed/Mono16"
            )
        if fmt == "RGB8" and img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.astype(np.uint8, copy=False)

    def to_gray_float32(self) -> np.ndarray:
        """Convert frame to float32 grayscale in [0.0, 255.0]."""
        img = self.image
        if img is None:
            raise ValueError("CameraFrame.image is None")
        if self.pixel_format in ("Mono10", "Mono10Packed") and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 1023.0) * 255.0, 0.0, 255.0)
        if self.pixel_format in ("Mono12", "Mono12Packed") and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 4095.0) * 255.0, 0.0, 255.0)
        if self.pixel_format == "Mono16" and img.dtype == np.uint16:
            return np.clip((img.astype(np.float32) / 65535.0) * 255.0, 0.0, 255.0)
        return self.to_gray_uint8().astype(np.float32)

    def to_bgr_uint8(self) -> np.ndarray:
        """Convert frame to 8-bit BGR image."""
        img = self.image
        if img is None:
            raise ValueError("CameraFrame.image is None")
        if self.pixel_format == "BGR8" and img.ndim == 3:
            return img.astype(np.uint8, copy=False)
        if self.pixel_format == "RGB8" and img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(self.to_gray_uint8(), cv2.COLOR_GRAY2BGR)


class BaseCamera(ABC):
    """Unified abstract base class for virtual and physical industrial cameras."""

    @abstractmethod
    def enumerate_devices(self) -> List[Dict[str, Any]]:
        """Return a list of discovered camera device descriptors."""

    @abstractmethod
    def open(self, device_id: Optional[str] = None) -> bool:
        """Open connection to the specified device."""

    @abstractmethod
    def close(self) -> None:
        """Close the camera connection and release resources."""

    @abstractmethod
    def start_grabbing(self) -> None:
        """Start image acquisition / streaming."""

    @abstractmethod
    def stop_grabbing(self) -> None:
        """Stop image acquisition / streaming."""

    @abstractmethod
    def software_trigger(self) -> Optional[CameraFrame]:
        """Trigger a single frame capture via software command."""

    @abstractmethod
    def get_frame(self, timeout_ms: int = 1000) -> CameraFrame:
        """Retrieve the next available CameraFrame within timeout_ms."""

    @abstractmethod
    def set_exposure(self, value: float) -> None:
        """Set exposure time in microseconds."""

    @abstractmethod
    def set_gain(self, value: float) -> None:
        """Set analog/digital gain in dB."""

    @abstractmethod
    def is_opened(self) -> bool:
        """Return True if the camera is currently opened."""

    @abstractmethod
    def is_grabbing(self) -> bool:
        """Return True if the camera is currently acquiring frames."""

    @abstractmethod
    def get_resolution(self) -> Tuple[int, int]:
        """Return (width, height) in pixels."""
