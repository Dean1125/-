"""海康机器人 MVS Python SDK (MvImport) 工业级封装，适配 MV-CE200-10GM 等 GigE/USB 相机。"""

import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from flash_measure.logger import get_logger
from .camera_base import (
    BaseCamera,
    CameraConnectionError,
    CameraError,
    CameraFrame,
    CameraNotAvailableError,
    CameraTimeoutError,
)

logger = get_logger("hik_mvs_camera")

# Global native DLL initialization lock: prevents concurrent Win32 PE loader / OpenMP / Winsock race
# (access violation 0xC0000005) between MvCameraControl.dll (OpenDevice/GetOptimalPacketSize) and PyTorch/CUDA DLL loading.
NATIVE_DLL_INIT_LOCK = threading.RLock()

DEFAULT_MVS_SDK_DIR = r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"
_FALLBACK_MVS_DIRS = [
    r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport",
    r"C:\Program Files\MVS\Development\Samples\Python\MvImport",
    r"/opt/MVS/Samples/64/Python/MvImport",
]


@dataclass
class HikDeviceInfo:
    """海康相机设备摘要信息。"""

    index: int
    model: str
    serial: str
    ip: str
    tlayer_type: int


def _decode_c_str(buf: Any) -> str:
    raw = memoryview(buf).tobytes()
    idx = raw.find(b"\x00")
    if idx != -1:
        raw = raw[:idx]
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _load_configured_sdk_dir() -> Optional[str]:
    cfg_path = Path(__file__).resolve().parent.parent.parent / "config" / "machine_config.yaml"
    if cfg_path.exists():
        try:
            import yaml  # optional dependency

            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            val = (data.get("camera") or {}).get("mvs_sdk_dir")
            if val:
                return str(val)
        except Exception:
            pass
    return None


def decode_packed_mono12(raw_bytes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Decode GigE Vision Mono12Packed (2 pixels in 3 bytes) to uint16."""
    expected_bytes = (width * height * 3 + 1) // 2
    if raw_bytes.size < expected_bytes:
        raise CameraError(f"Mono12Packed 字节长度不足: {raw_bytes.size} < {expected_bytes}")
    b = raw_bytes[:expected_bytes].astype(np.uint16)
    b0 = b[0::3]
    b1 = b[1::3]
    b2 = b[2::3]
    p0 = (b0 << 4) | (b1 & 0x0F)
    p1 = (b2 << 4) | ((b1 >> 4) & 0x0F)
    out = np.empty(width * height, dtype=np.uint16)
    n_pairs = min(len(p0), (width * height + 1) // 2)
    out[0 : 2 * n_pairs : 2] = p0[:n_pairs]
    n_odd = min(len(p1), (width * height) // 2)
    out[1 : 1 + 2 * n_odd : 2] = p1[:n_odd]
    return out.reshape((height, width))


def decode_packed_mono10(raw_bytes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Decode GigE Vision Mono10Packed (2 pixels in 3 bytes) to uint16."""
    expected_bytes = (width * height * 3 + 1) // 2
    if raw_bytes.size < expected_bytes:
        raise CameraError(f"Mono10Packed 字节长度不足: {raw_bytes.size} < {expected_bytes}")
    b = raw_bytes[:expected_bytes].astype(np.uint16)
    b0 = b[0::3]
    b1 = b[1::3]
    b2 = b[2::3]
    p0 = (b0 << 2) | (b1 & 0x03)
    p1 = (b2 << 2) | ((b1 >> 4) & 0x03)
    out = np.empty(width * height, dtype=np.uint16)
    n_pairs = min(len(p0), (width * height + 1) // 2)
    out[0 : 2 * n_pairs : 2] = p0[:n_pairs]
    n_odd = min(len(p1), (width * height) // 2)
    out[1 : 1 + 2 * n_odd : 2] = p1[:n_odd]
    return out.reshape((height, width))


class HikMVSCamera(BaseCamera):
    """海康 MVS 工业相机驱动（支持连续预览、软件触发、画幅验证与安全像素解码）。"""

    def __init__(self, sdk_dir: Optional[str] = None):
        self.sdk_dir = sdk_dir or os.getenv("MVS_SDK_DIR") or _load_configured_sdk_dir() or ""
        self._mv: Any = None
        self._pt: Any = None
        self._cam: Any = None
        self._is_open = False
        self._is_grabbing = False
        self._trigger_mode = False
        self._disconnected = False
        self._disconnect_reason = ""
        self._on_disconnect_cb: Optional[Callable[[str], None]] = None
        self._exception_cb_ref: Any = None
        self._last_open_params: Dict[str, Any] = {}
        self._payload_size = 0
        self._data_buf: Any = None
        self._width = 0
        self._height = 0
        self._stream_mode = "full"
        self._device_info: Optional[HikDeviceInfo] = None
        self._frame_id = 0
        self._io_lock = threading.RLock()
        self._load_sdk()

    @staticmethod
    def resolve_sdk_candidates(explicit_dir: Optional[str] = None) -> List[Path]:
        candidates: List[Path] = []
        if explicit_dir:
            candidates.append(Path(explicit_dir))
        env_sdk = os.getenv("MVS_SDK_DIR")
        if env_sdk:
            candidates.append(Path(env_sdk))
        cfg_dir = _load_configured_sdk_dir()
        if cfg_dir:
            candidates.append(Path(cfg_dir))
        env_root = os.getenv("MVCAM_COMMON_RUNENV")
        if env_root:
            candidates.append(Path(env_root) / "Samples" / "Python" / "MvImport")
        for p in _FALLBACK_MVS_DIRS:
            candidates.append(Path(p))
        # Deduplicate preserving order
        seen = set()
        unique: List[Path] = []
        for c in candidates:
            s = str(c)
            if s not in seen:
                seen.add(s)
                unique.append(c)
        return unique

    @staticmethod
    def _register_mvs_runtime_dlls(sdk_path: Path) -> None:
        """Register MVS Runtime DLL directories and preload MvCameraControl.dll (required in PyInstaller frozen mode)."""
        if sys.platform != "win32":
            return
        is_64 = sys.maxsize > 2**32
        arch_sub = "Win64_x64" if is_64 else "Win32_i86"
        candidates: List[Path] = []

        # 1. Common Files MVS Runtime (standard Hikrobot MVS installer location)
        for base_cf in (
            os.getenv("CommonProgramFiles(x86)"),
            os.getenv("CommonProgramFiles"),
            r"C:\Program Files (x86)\Common Files",
            r"C:\Program Files\Common Files",
        ):
            if base_cf:
                candidates.append(Path(base_cf) / "MVS" / "Runtime" / arch_sub)

        # 2. Relative to MVCAM_COMMON_RUNENV or sdk_path
        env_run = os.getenv("MVCAM_COMMON_RUNENV")
        if env_run:
            p = Path(env_run)
            candidates.extend([p / "Runtime" / arch_sub, p.parent / "Runtime" / arch_sub])
        for parent in sdk_path.parents:
            candidates.append(parent / "Runtime" / arch_sub)

        # 3. Any MVS directory already in PATH
        for entry in os.getenv("PATH", "").split(os.pathsep):
            if entry and "MVS" in entry.upper():
                candidates.append(Path(entry))

        seen = set()
        for d in candidates:
            try:
                ds = str(d)
                if ds in seen or not d.is_dir():
                    continue
                seen.add(ds)
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(ds)
                cur_path = os.environ.get("PATH", "")
                if ds.lower() not in cur_path.lower():
                    os.environ["PATH"] = ds + os.pathsep + cur_path
                dll_file = d / "MvCameraControl.dll"
                if dll_file.is_file():
                    try:
                        ctypes.WinDLL(str(dll_file))
                    except OSError as exc:
                        logger.debug("Preload %s skipped: %s", dll_file, exc)
            except Exception as exc:
                logger.debug("Register MVS DLL dir %s skipped: %s", d, exc)

    def _load_sdk(self) -> None:
        sdk_path = next((p for p in self.resolve_sdk_candidates(self.sdk_dir) if p.exists()), None)
        if sdk_path is None:
            raise FileNotFoundError(
                f"未找到海康 MVS Python SDK (MvImport)。已搜索配置路径 {self.sdk_dir}、"
                "环境变量 MVCAM_COMMON_RUNENV 及常见安装目录。"
            )
        self.sdk_dir = str(sdk_path)
        self._register_mvs_runtime_dlls(sdk_path)
        if str(sdk_path) not in sys.path:
            sys.path.insert(0, str(sdk_path))
        try:
            import MvCameraControl_class as mv  # type: ignore
            import PixelType_header as pt  # type: ignore
        except (ImportError, OSError) as exc:
            raise CameraNotAvailableError(f"导入海康 MVS SDK 失败: {exc}") from exc

        self._mv = mv
        self._pt = pt

    @staticmethod
    def is_sdk_available(explicit_dir: Optional[str] = None) -> Tuple[bool, str]:
        sdk_path = next((p for p in HikMVSCamera.resolve_sdk_candidates(explicit_dir) if p.exists()), None)
        if sdk_path is None:
            return False, "未检测到海康 MVS Python SDK (MvImport)"
        return True, f"MVS SDK 就绪: {sdk_path}"

    # ------------------------------------------------------------------
    # 设备枚举与节点读写封装
    # ------------------------------------------------------------------
    def _parse_device_list(self, dev_list: Any) -> List[HikDeviceInfo]:
        mv = self._mv
        devices: List[HikDeviceInfo] = []
        for i in range(dev_list.nDeviceNum):
            info = ctypes.cast(
                dev_list.pDeviceInfo[i], ctypes.POINTER(mv.MV_CC_DEVICE_INFO)
            ).contents
            if info.nTLayerType == mv.MV_GIGE_DEVICE:
                gige = info.SpecialInfo.stGigEInfo
                model = _decode_c_str(gige.chModelName)
                serial = _decode_c_str(gige.chSerialNumber)
                ip_val = gige.nCurrentIp
                ip = f"{(ip_val >> 24) & 0xFF}.{(ip_val >> 16) & 0xFF}.{(ip_val >> 8) & 0xFF}.{ip_val & 0xFF}"
            elif info.nTLayerType == mv.MV_USB_DEVICE:
                usb = info.SpecialInfo.stUsb3VInfo
                model = _decode_c_str(usb.chModelName)
                serial = _decode_c_str(usb.chSerialNumber)
                ip = "USB3"
            else:
                model, serial, ip = "Unknown", "", ""
            devices.append(
                HikDeviceInfo(
                    index=i, model=model, serial=serial, ip=ip, tlayer_type=int(info.nTLayerType)
                )
            )
        return devices

    def enum_devices_raw(self) -> Tuple[List[HikDeviceInfo], Any]:
        """单次 MV_CC_EnumDevices，同时返回解析后的设备列表与原始 dev_list（可供双相机复用避免重复广播枚举）。"""
        with NATIVE_DLL_INIT_LOCK:
            mv = self._mv
            dev_list = mv.MV_CC_DEVICE_INFO_LIST()
            tlayer = mv.MV_GIGE_DEVICE | mv.MV_USB_DEVICE
            ret = mv.MvCamera.MV_CC_EnumDevices(tlayer, dev_list)
            if ret != 0:
                raise CameraConnectionError(f"枚举海康相机失败, err=0x{ret:x}")
            return self._parse_device_list(dev_list), dev_list

    def enum_devices(self) -> List[HikDeviceInfo]:
        devices, _ = self.enum_devices_raw()
        return devices

    def enumerate_devices(self) -> List[Dict[str, Any]]:
        return [
            {
                "device_id": str(d.index),
                "index": d.index,
                "model": d.model,
                "serial_number": d.serial,
                "ip": d.ip,
                "transport": "GigE" if d.ip != "USB3" else "USB3",
                "available": True,
            }
            for d in self.enum_devices()
        ]

    def _get_int(self, cam: Any, key: str) -> Tuple[int, int, int, int]:
        """Return (cur, min, max, inc) or raise CameraError."""
        mv = self._mv
        st = mv.MVCC_INTVALUE()
        ctypes.memset(ctypes.byref(st), 0, ctypes.sizeof(mv.MVCC_INTVALUE))
        ret = cam.MV_CC_GetIntValue(key, st)
        if ret != 0:
            raise CameraError(f"读取整数节点 {key} 失败, err=0x{ret:x}")
        return int(st.nCurValue), int(st.nMin), int(st.nMax), max(1, int(st.nInc))

    def _set_int_aligned(self, cam: Any, key: str, target_val: int) -> int:
        cur, vmin, vmax, inc = self._get_int(cam, key)
        val = max(vmin, min(vmax, int(target_val)))
        val = vmin + ((val - vmin) // inc) * inc
        ret = cam.MV_CC_SetIntValue(key, val)
        if ret != 0:
            raise CameraError(f"设置整数节点 {key}={val} 失败, err=0x{ret:x}")
        actual, _, _, _ = self._get_int(cam, key)
        return actual

    def _set_binning(self, cam: Any, factor: int) -> bool:
        """Set BinningHorizontal/Vertical handling either Enum or Int node types."""
        ok = True
        for key in ("BinningHorizontal", "BinningVertical"):
            ret = cam.MV_CC_SetEnumValue(key, int(factor))
            if ret == 0:
                continue
            ret_int = cam.MV_CC_SetIntValue(key, int(factor))
            if ret_int != 0:
                ok = False
                logger.warning("相机不支持 %s=%d (enum=0x%x, int=0x%x)", key, factor, ret, ret_int)
        return ok

    def _allocate_payload_buffer(self, cam: Any) -> None:
        cur_payload, _, _, _ = self._get_int(cam, "PayloadSize")
        if cur_payload <= 0:
            raise CameraError(f"无效 PayloadSize: {cur_payload}")
        self._payload_size = cur_payload
        self._data_buf = (ctypes.c_ubyte * self._payload_size)()

    def _apply_stream_mode(self, cam: Any, stream_mode: str) -> str:
        """Apply full / bin2 / roi_1080p / roi_720p and read back real resolution."""
        # Reset Offset to 0 first
        self._set_int_aligned(cam, "OffsetX", 0)
        self._set_int_aligned(cam, "OffsetY", 0)

        try:
            if stream_mode == "bin2":
                if not self._set_binning(cam, 2):
                    raise CameraError("当前相机不支持 2x2 Binning")
                _, _, max_w, _ = self._get_int(cam, "Width")
                _, _, max_h, _ = self._get_int(cam, "Height")
                w = self._set_int_aligned(cam, "Width", max_w)
                h = self._set_int_aligned(cam, "Height", max_h)
            elif stream_mode in ("roi_1080p", "roi_720p"):
                self._set_binning(cam, 1)
                tw, th = (1920, 1080) if stream_mode == "roi_1080p" else (1280, 720)
                _, _, max_w, _ = self._get_int(cam, "Width")
                _, _, max_h, _ = self._get_int(cam, "Height")
                if tw > max_w or th > max_h:
                    raise CameraError(f"ROI {tw}x{th} 超出相机最大分辨率 {max_w}x{max_h}")
                w = self._set_int_aligned(cam, "Width", tw)
                h = self._set_int_aligned(cam, "Height", th)
                self._set_int_aligned(cam, "OffsetX", max(0, (max_w - w) // 2))
                self._set_int_aligned(cam, "OffsetY", max(0, (max_h - h) // 2))
            else:
                stream_mode = "full"
                self._set_binning(cam, 1)
                _, _, max_w, _ = self._get_int(cam, "Width")
                _, _, max_h, _ = self._get_int(cam, "Height")
                w = self._set_int_aligned(cam, "Width", max_w)
                h = self._set_int_aligned(cam, "Height", max_h)
        except Exception as exc:
            logger.warning("画幅模式 %s 设置失败 (%s)，回退至全画幅 full", stream_mode, exc)
            self._set_int_aligned(cam, "OffsetX", 0)
            self._set_int_aligned(cam, "OffsetY", 0)
            self._set_binning(cam, 1)
            _, _, max_w, _ = self._get_int(cam, "Width")
            _, _, max_h, _ = self._get_int(cam, "Height")
            w = self._set_int_aligned(cam, "Width", max_w)
            h = self._set_int_aligned(cam, "Height", max_h)
            stream_mode = "full"

        # Read back real resolution
        self._width, _, _, _ = self._get_int(cam, "Width")
        self._height, _, _, _ = self._get_int(cam, "Height")
        self._allocate_payload_buffer(cam)
        self._stream_mode = stream_mode
        logger.info("Stream mode '%s' active: %dx%d, payload=%d", stream_mode, self._width, self._height, self._payload_size)
        return stream_mode

    # ------------------------------------------------------------------
    # 打开、触发模式、取流、关闭
    # ------------------------------------------------------------------
    def open(
        self,
        device_index: Union[int, str, None] = 0,
        exposure_us: float = 15000.0,
        stream_mode: str = "full",
        trigger_mode: bool = False,
        target_serial: str = "",
        start_grab: bool = True,
        dev_list: Any = None,
    ) -> bool:
        """连接指定海康相机并初始化预览/热备状态（支持按序列号精确打开、复用枚举列表、以及无流热备 start_grab=False）。"""
        with NATIVE_DLL_INIT_LOCK, self._io_lock:
            if self._is_open:
                self.close()

            want_sn = str(target_serial or "").strip()
            if not want_sn and isinstance(device_index, str) and not device_index.strip().isdigit():
                want_sn = device_index.strip()
            idx = 0 if (device_index is None or want_sn) else int(device_index)

            mv = self._mv
            if dev_list is None:
                parsed_devs, dev_list = self.enum_devices_raw()
            else:
                parsed_devs = self._parse_device_list(dev_list)
            if dev_list.nDeviceNum <= 0:
                raise CameraConnectionError("未检测到在线海康相机")

            if want_sn:
                matched = next((d.index for d in parsed_devs if d.serial.strip() == want_sn), -1)
                if matched < 0:
                    avail = ", ".join(f"{d.serial}({d.ip})" for d in parsed_devs)
                    raise CameraConnectionError(f"未找到序列号为 {want_sn} 的海康相机 (当前在线: {avail})")
                idx = matched
            elif idx < 0 or idx >= dev_list.nDeviceNum:
                raise CameraConnectionError(f"无法找到序号为 {idx} 的海康相机 (在线数量={dev_list.nDeviceNum})")

            self._device_info = parsed_devs[idx]

            st_dev = ctypes.cast(
                dev_list.pDeviceInfo[idx], ctypes.POINTER(mv.MV_CC_DEVICE_INFO)
            ).contents

            cam = mv.MvCamera()
            ret = cam.MV_CC_CreateHandle(st_dev)
            if ret != 0:
                raise CameraConnectionError(f"创建相机句柄失败, err=0x{ret:x}")

            device_opened = False
            try:
                ret = cam.MV_CC_OpenDevice(mv.MV_ACCESS_Exclusive, 0)
                if ret != 0:
                    code_u = ret & 0xFFFFFFFF
                    if code_u == 0x80000214:
                        raise CameraConnectionError(
                            f"打开相机失败（UDP网络通讯异常，请检查相机 {self._device_info.ip} 是否与本机同网段）, err=0x{code_u:08x}"
                        )
                    raise CameraConnectionError(f"打开相机失败（请确认 MVS 客户端未独占占用）, err=0x{code_u:08x}")
                device_opened = True

                if st_dev.nTLayerType == mv.MV_GIGE_DEVICE:
                    pkt_size = cam.MV_CC_GetOptimalPacketSize()
                    if int(pkt_size) > 0:
                        ret_pkt = cam.MV_CC_SetIntValue("GevSCPSPacketSize", int(pkt_size))
                        if ret_pkt != 0:
                            logger.warning("设置 GigE 包大小失败, ret=0x%x", ret_pkt)

                self._apply_stream_mode(cam, stream_mode)

                # Configure exposure
                cam.MV_CC_SetEnumValue("ExposureAuto", 0)
                ret_exp = cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
                if ret_exp != 0:
                    logger.warning("设置初始曝光失败, ret=0x%x", ret_exp)

                # Register MVS disconnect exception callback (keep ctypes ref alive until close)
                self._register_exception_callback(cam)

                # Configure trigger mode (continuous preview vs software trigger)
                self._cam = cam
                self._is_open = True
                self._disconnected = False
                self._disconnect_reason = ""
                self._last_open_params = {
                    "device_index": idx,
                    "serial": self._device_info.serial if self._device_info else "",
                    "exposure_us": float(exposure_us),
                    "stream_mode": stream_mode,
                    "trigger_mode": bool(trigger_mode),
                }
                self.set_trigger_mode(trigger_mode)

                if start_grab:
                    ret = cam.MV_CC_StartGrabbing()
                    if ret != 0:
                        raise CameraConnectionError(f"启动取流失败, err=0x{ret:x}")
                    self._is_grabbing = True
                    if trigger_mode:
                        self.clear_image_buffer()
                else:
                    self._is_grabbing = False

                logger.info(
                    "Opened HikMVSCamera #%d (%s, SN=%s) %dx%d trigger=%s grabbing=%s",
                    idx,
                    self._device_info.model if self._device_info else "Unknown",
                    self._device_info.serial if self._device_info else "-",
                    self._width,
                    self._height,
                    trigger_mode,
                    self._is_grabbing,
                )
                return True
            except Exception:
                self._cam = None
                self._is_open = False
                self._is_grabbing = False
                if device_opened:
                    try:
                        cam.MV_CC_CloseDevice()
                    except Exception:
                        pass
                try:
                    cam.MV_CC_DestroyHandle()
                except Exception:
                    pass
                raise

    def start_grabbing(self) -> None:
        with self._io_lock:
            if not self._is_open or self._cam is None:
                raise CameraConnectionError("相机未打开")
            if self._is_grabbing:
                return
            ret = self._cam.MV_CC_StartGrabbing()
            if ret != 0:
                raise CameraConnectionError(f"MV_CC_StartGrabbing 失败, err=0x{ret:x}")
            self._is_grabbing = True

    def stop_grabbing(self) -> None:
        with self._io_lock:
            if self._cam is not None and self._is_grabbing:
                ret = self._cam.MV_CC_StopGrabbing()
                if ret != 0:
                    logger.warning("MV_CC_StopGrabbing 返回非零: 0x%x", ret)
            self._is_grabbing = False

    def set_disconnect_callback(self, callback: Optional[Callable[[str], None]]) -> None:
        """注册相机断线通知回调（由 MVS 异常回调线程或连接检查触发）。"""
        self._on_disconnect_cb = callback

    def _register_exception_callback(self, cam: Any) -> None:
        mv = self._mv
        if not hasattr(cam, "MV_CC_RegisterExceptionCallBack"):
            return
        try:
            cb_factory = getattr(mv, "fun_ctype", ctypes.CFUNCTYPE)
            cb_type = cb_factory(None, ctypes.c_uint, ctypes.c_void_p)
            disconnect_code = int(getattr(mv, "MV_EXCEPTION_DEV_DISCONNECT", 0x8001))

            def _on_mvs_exception(n_msg_type: int, _p_user: Any) -> None:
                if int(n_msg_type) == disconnect_code:
                    reason = (
                        f"海康相机异常断线 (SN={self._device_info.serial if self._device_info else '-'}, "
                        f"code=0x{int(n_msg_type):x})"
                    )
                    self._disconnected = True
                    self._disconnect_reason = reason
                    logger.error(reason)
                    cb = self._on_disconnect_cb
                    if cb is not None:
                        try:
                            cb(reason)
                        except Exception as cb_exc:
                            logger.error("Disconnect callback error: %s", cb_exc)

            c_cb = cb_type(_on_mvs_exception)
            ret = cam.MV_CC_RegisterExceptionCallBack(c_cb, None)
            if ret == 0:
                self._exception_cb_ref = c_cb
                logger.info("MVS disconnect exception callback registered")
            else:
                logger.warning("MV_CC_RegisterExceptionCallBack 返回非零: 0x%x", ret)
        except Exception as exc:
            logger.warning("注册 MVS 断线回调跳过: %s", exc)

    def is_connected(self) -> bool:
        """检查相机物理与 SDK 会话是否保持连接。"""
        with self._io_lock:
            if not self._is_open or self._cam is None or self._disconnected:
                return False
            if hasattr(self._cam, "MV_CC_IsDeviceConnected"):
                try:
                    connected = bool(self._cam.MV_CC_IsDeviceConnected())
                    if not connected:
                        self._disconnected = True
                        self._disconnect_reason = "SDK 检测到相机连接已断开"
                    return connected
                except Exception:
                    return not self._disconnected
            return True

    def clear_image_buffer(self, max_drain: int = 16) -> int:
        """排空驱动内部残留图像缓存，确保切换软触发后首帧为新触发图像。"""
        with self._io_lock:
            if not self._is_open or self._cam is None:
                return 0
            cleared = 0
            if hasattr(self._cam, "MV_CC_ClearImageBuffer"):
                try:
                    ret = self._cam.MV_CC_ClearImageBuffer()
                    if ret == 0:
                        logger.debug("MV_CC_ClearImageBuffer succeeded")
                except Exception as exc:
                    logger.debug("MV_CC_ClearImageBuffer warning: %s", exc)
            if self._is_grabbing and self._data_buf is not None and self._payload_size > 0:
                mv = self._mv
                st_frame = mv.MV_FRAME_OUT_INFO_EX()
                for _ in range(int(max_drain)):
                    ctypes.memset(ctypes.byref(st_frame), 0, ctypes.sizeof(mv.MV_FRAME_OUT_INFO_EX))
                    ret = self._cam.MV_CC_GetOneFrameTimeout(
                        self._data_buf, self._payload_size, st_frame, 10
                    )
                    if ret != 0:
                        break
                    cleared += 1
            if cleared > 0:
                logger.info("Drained %d stale frame(s) from MVS buffer", cleared)
            return cleared

    def reconnect(self, max_attempts: int = 3, retry_delay_s: float = 0.5) -> bool:
        """一键重连恢复：按上次序列号（回退序号）重枚举并恢复曝光、画幅与触发模式。"""
        with self._io_lock:
            params = dict(self._last_open_params)
            target_serial = str(params.get("serial") or "")
            fallback_idx = int(params.get("device_index", 0))
            exposure_us = float(params.get("exposure_us", 15000.0))
            stream_mode = str(params.get("stream_mode", "full"))
            trigger_mode = bool(params.get("trigger_mode", False))

            self.close()
            last_err: Optional[Exception] = None
            for attempt in range(1, max(1, int(max_attempts)) + 1):
                try:
                    devs = self.enum_devices()
                    if not devs:
                        raise CameraConnectionError("重连扫描未发现任何在线海康相机")
                    chosen_idx = None
                    if target_serial:
                        for d in devs:
                            if d.serial == target_serial:
                                chosen_idx = d.index
                                break
                    if chosen_idx is None:
                        chosen_idx = fallback_idx if fallback_idx < len(devs) else devs[0].index
                    self.open(
                        device_index=chosen_idx,
                        exposure_us=exposure_us,
                        stream_mode=stream_mode,
                        trigger_mode=trigger_mode,
                    )
                    logger.info("HikMVSCamera reconnected on attempt %d (index=%d)", attempt, chosen_idx)
                    return True
                except Exception as exc:
                    last_err = exc
                    logger.warning("Reconnect attempt %d/%d failed: %s", attempt, max_attempts, exc)
                    if attempt < max_attempts:
                        time.sleep(retry_delay_s)
            raise CameraConnectionError(f"相机重连失败 ({max_attempts} 次尝试): {last_err}")

    def set_trigger_mode(self, enabled: bool) -> None:
        """Switch between Continuous Preview (False) and Software Trigger (True)."""
        with self._io_lock:
            if not self._is_open or self._cam is None:
                raise CameraConnectionError("相机未打开，无法设置触发模式")
            mv = self._mv
            if enabled:
                ret = self._cam.MV_CC_SetEnumValue("TriggerMode", mv.MV_TRIGGER_MODE_ON)
                if ret != 0:
                    raise CameraError(f"启用 TriggerMode=ON 失败, err=0x{ret:x}")
                ret = self._cam.MV_CC_SetEnumValue("TriggerSource", mv.MV_TRIGGER_SOURCE_SOFTWARE)
                if ret != 0:
                    raise CameraError(f"设置 TriggerSource=Software 失败, err=0x{ret:x}")
                self._trigger_mode = True
                if self._last_open_params:
                    self._last_open_params["trigger_mode"] = True
                self.clear_image_buffer()
            else:
                ret = self._cam.MV_CC_SetEnumValue("TriggerMode", mv.MV_TRIGGER_MODE_OFF)
                if ret != 0:
                    raise CameraError(f"关闭 TriggerMode=OFF 失败, err=0x{ret:x}")
                self._trigger_mode = False
                if self._last_open_params:
                    self._last_open_params["trigger_mode"] = False
            logger.info("HikMVSCamera TriggerMode -> %s", "SOFTWARE" if enabled else "CONTINUOUS")

    def is_trigger_mode(self) -> bool:
        return self._trigger_mode

    def _decode_pixel_buffer(self, st_frame: Any, raw: np.ndarray) -> Tuple[np.ndarray, str]:
        """Strictly decode MVS pixel buffer with integrity validation; never coerce unknown formats."""
        w, h = int(st_frame.nWidth), int(st_frame.nHeight)
        frame_len = int(st_frame.nFrameLen)
        ptype = int(st_frame.enPixelType)
        pt = self._pt

        if w <= 0 or h <= 0 or frame_len <= 0 or raw.size < frame_len:
            raise CameraError(f"帧数据不完整: w={w}, h={h}, nFrameLen={frame_len}, buf={raw.size}")

        if ptype == pt.PixelType_Gvsp_Mono8:
            if frame_len < w * h:
                raise CameraError(f"Mono8 帧长不足: {frame_len} < {w*h}")
            return raw[: w * h].reshape((h, w)).copy(), "Mono8"

        if ptype == pt.PixelType_Gvsp_BGR8_Packed:
            if frame_len < w * h * 3:
                raise CameraError(f"BGR8 帧长不足: {frame_len} < {w*h*3}")
            return raw[: w * h * 3].reshape((h, w, 3)).copy(), "BGR8"

        if ptype == pt.PixelType_Gvsp_RGB8_Packed:
            if frame_len < w * h * 3:
                raise CameraError(f"RGB8 帧长不足: {frame_len} < {w*h*3}")
            rgb = raw[: w * h * 3].reshape((h, w, 3))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "BGR8"

        if ptype == pt.PixelType_Gvsp_Mono10:
            if frame_len < w * h * 2:
                raise CameraError(f"Mono10 帧长不足: {frame_len} < {w*h*2}")
            u16 = np.frombuffer(raw[: w * h * 2].tobytes(), dtype="<u2").reshape((h, w))
            return u16.copy(), "Mono10"

        if ptype in (pt.PixelType_Gvsp_Mono12, pt.PixelType_Gvsp_Mono16):
            if frame_len < w * h * 2:
                raise CameraError(f"Mono12/16 帧长不足: {frame_len} < {w*h*2}")
            u16 = np.frombuffer(raw[: w * h * 2].tobytes(), dtype="<u2").reshape((h, w))
            fmt = "Mono12" if ptype == pt.PixelType_Gvsp_Mono12 else "Mono16"
            return u16.copy(), fmt

        if ptype == pt.PixelType_Gvsp_Mono10_Packed:
            return decode_packed_mono10(raw[:frame_len], w, h), "Mono10Packed"

        if ptype == pt.PixelType_Gvsp_Mono12_Packed:
            return decode_packed_mono12(raw[:frame_len], w, h), "Mono12Packed"

        bayer_map = {
            pt.PixelType_Gvsp_BayerGR8: (cv2.COLOR_BayerGR2BGR, "BayerGR8"),
            pt.PixelType_Gvsp_BayerRG8: (cv2.COLOR_BayerRG2BGR, "BayerRG8"),
            pt.PixelType_Gvsp_BayerGB8: (cv2.COLOR_BayerGB2BGR, "BayerGB8"),
            pt.PixelType_Gvsp_BayerBG8: (cv2.COLOR_BayerBG2BGR, "BayerBG8"),
        }
        if ptype in bayer_map:
            if frame_len < w * h:
                raise CameraError(f"Bayer8 帧长不足: {frame_len} < {w*h}")
            code, _ = bayer_map[ptype]
            bayer = raw[: w * h].reshape((h, w))
            return cv2.cvtColor(bayer, code), "BGR8"

        # Attempt official SDK conversion to BGR8_Packed for 10/12-bit Bayer or YUV formats
        mv = self._mv
        if hasattr(mv, "MV_CC_PIXEL_CONVERT_PARAM_EX") and hasattr(self._cam, "MV_CC_ConvertPixelTypeEx"):
            src_arr = np.ascontiguousarray(raw[:frame_len], dtype=np.uint8)
            out_size = w * h * 3
            dst_buf = (ctypes.c_ubyte * out_size)()
            st_conv = mv.MV_CC_PIXEL_CONVERT_PARAM_EX()
            ctypes.memset(ctypes.byref(st_conv), 0, ctypes.sizeof(st_conv))
            st_conv.nWidth = w
            st_conv.nHeight = h
            st_conv.pSrcData = src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
            st_conv.nSrcDataLen = frame_len
            st_conv.enSrcPixelType = ptype
            st_conv.enDstPixelType = pt.PixelType_Gvsp_BGR8_Packed
            st_conv.pDstBuffer = dst_buf
            st_conv.nDstBufferSize = out_size
            ret_cvt = self._cam.MV_CC_ConvertPixelTypeEx(st_conv)
            if ret_cvt == 0:
                bgr = np.ctypeslib.as_array(dst_buf, shape=(out_size,)).reshape((h, w, 3)).copy()
                return bgr, "BGR8"

        raise CameraError(f"不支持的海康相机像素格式: 0x{ptype:08x} ({w}x{h}, len={frame_len})")

    def get_frame(self, timeout_ms: int = 1000) -> CameraFrame:
        with self._io_lock:
            if not self._is_grabbing or self._cam is None or self._data_buf is None:
                raise CameraConnectionError("相机未处于取流状态")
            if self._disconnected:
                raise CameraConnectionError(self._disconnect_reason or "海康相机已断开连接")
            mv = self._mv
            st_frame = mv.MV_FRAME_OUT_INFO_EX()
            ctypes.memset(ctypes.byref(st_frame), 0, ctypes.sizeof(mv.MV_FRAME_OUT_INFO_EX))
            ret = self._cam.MV_CC_GetOneFrameTimeout(
                self._data_buf, self._payload_size, st_frame, int(timeout_ms)
            )
            if ret != 0:
                if self._disconnected:
                    raise CameraConnectionError(self._disconnect_reason or f"海康相机断线 (err=0x{ret:x})")
                raise CameraTimeoutError(f"获取海康图像超时或失败, err=0x{ret:x}")

            frame_len = int(st_frame.nFrameLen)
            if frame_len <= 0 or frame_len > self._payload_size:
                raise CameraError(
                    f"帧长度越界: nFrameLen={frame_len} 超出已分配缓冲区 PayloadSize={self._payload_size}"
                )

            raw = np.ctypeslib.as_array(self._data_buf, shape=(frame_len,))
            img, fmt = self._decode_pixel_buffer(st_frame, raw)
            self._frame_id += 1
            return CameraFrame(
                image=img,
                width=int(st_frame.nWidth),
                height=int(st_frame.nHeight),
                pixel_format=fmt,
                timestamp=time.time(),
                frame_id=self._frame_id,
            )

    def software_trigger(self, timeout_ms: int = 2000) -> CameraFrame:
        """Execute hardware software trigger command and retrieve the triggered CameraFrame."""
        with self._io_lock:
            if not self._is_open or self._cam is None:
                raise CameraConnectionError("相机未打开")
            if self._disconnected:
                raise CameraConnectionError(self._disconnect_reason or "海康相机已断开连接")
            switched_mode = False
            if not self._trigger_mode:
                self.set_trigger_mode(True)
                switched_mode = True
            if not self._is_grabbing:
                self.start_grabbing()
                self.clear_image_buffer()
            elif switched_mode:
                self.clear_image_buffer()
            ret = self._cam.MV_CC_SetCommandValue("TriggerSoftware")
            if ret != 0:
                if not self.is_connected():
                    raise CameraConnectionError(self._disconnect_reason or f"软触发时相机断线, err=0x{ret:x}")
                raise CameraError(f"软触发命令 TriggerSoftware 失败, err=0x{ret:x}")
            return self.get_frame(timeout_ms=timeout_ms)

    def grab_frame(self, timeout_ms: int = 1500) -> Optional[np.ndarray]:
        """兼容接口：采集一帧图像并转为 OpenCV BGR numpy 数组。"""
        try:
            frame = self.get_frame(timeout_ms=timeout_ms)
            return frame.to_bgr_uint8()
        except CameraTimeoutError:
            return None
        except Exception as exc:
            logger.error("grab_frame 异常: %s", exc)
            return None

    def set_exposure(self, exposure_us: float) -> bool:
        with self._io_lock:
            if not self._is_open or self._cam is None:
                return False
            self._cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            ret = self._cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
            return ret == 0

    def get_exposure(self) -> Optional[float]:
        with self._io_lock:
            if not self._is_open or self._cam is None:
                return None
            mv = self._mv
            st = mv.MVCC_FLOATVALUE()
            ctypes.memset(ctypes.byref(st), 0, ctypes.sizeof(mv.MVCC_FLOATVALUE))
            if self._cam.MV_CC_GetFloatValue("ExposureTime", st) == 0:
                return float(st.fCurValue)
            return None

    def set_gain(self, value: float) -> None:
        with self._io_lock:
            if self._is_open and self._cam is not None:
                self._cam.MV_CC_SetEnumValue("GainAuto", 0)
                ret = self._cam.MV_CC_SetFloatValue("Gain", float(value))
                if ret != 0:
                    raise CameraError(f"设置 Gain={value} 失败, err=0x{ret:x}")

    def is_opened(self) -> bool:
        return self._is_open

    def is_grabbing(self) -> bool:
        return self._is_grabbing

    def get_resolution(self) -> Tuple[int, int]:
        return (self._width, self._height)

    def get_device_identity(self) -> Dict[str, Any]:
        return {
            "model": self._device_info.model if self._device_info else "Hikrobot",
            "serial": self._device_info.serial if self._device_info else "",
            "ip": self._device_info.ip if self._device_info else "",
            "width": self._width,
            "height": self._height,
            "stream_mode": self._stream_mode,
        }

    def close(self) -> None:
        """幂等关闭海康相机并安全释放所有句柄和缓存。"""
        with NATIVE_DLL_INIT_LOCK, self._io_lock:
            cam = self._cam
            if cam is None:
                self._is_open = False
                self._is_grabbing = False
                self._data_buf = None
                return
            try:
                if self._is_grabbing:
                    try:
                        cam.MV_CC_StopGrabbing()
                    except Exception:
                        pass
                    self._is_grabbing = False
                if self._is_open:
                    try:
                        cam.MV_CC_CloseDevice()
                    except Exception:
                        pass
                    self._is_open = False
                try:
                    cam.MV_CC_DestroyHandle()
                except Exception:
                    pass
            finally:
                self._cam = None
                self._data_buf = None
                self._exception_cb_ref = None
                self._trigger_mode = False
                self._disconnected = False
                logger.info("HikMVSCamera closed")
