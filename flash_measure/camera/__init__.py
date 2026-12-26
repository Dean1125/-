"""相机驱动导出（支持海康 MVS 实机、统一虚拟仿真相机与兼容静态图生成）。"""

from typing import Any, Dict, Optional

from .camera_base import BaseCamera, CameraFrame
from .hik_mvs_camera import HikDeviceInfo, HikMVSCamera
from .mock_camera import VirtualMockCamera, generate_flash_test_image


def create_camera(
    backend: str = "mock", config: Optional[Dict[str, Any]] = None
) -> Any:
    """Factory function to create virtual or Hikrobot MVS camera."""
    key = backend.strip().lower()
    if key == "mock":
        return VirtualMockCamera(config)
    if key in ("hik_mvs", "hikrobot", "hik"):
        sdk_dir = (config or {}).get("mvs_sdk_dir")
        return HikMVSCamera(sdk_dir=sdk_dir) if sdk_dir else HikMVSCamera()
    raise ValueError(f"Unsupported camera backend: {backend}")


__all__ = [
    "BaseCamera",
    "CameraFrame",
    "HikMVSCamera",
    "HikDeviceInfo",
    "VirtualMockCamera",
    "generate_flash_test_image",
    "create_camera",
]
