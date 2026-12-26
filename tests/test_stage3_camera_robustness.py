"""Stage 3 tests: HikMVSCamera buffer bounds, trigger buffer flush, disconnect/reconnect, and clean SDK discovery."""

import ctypes
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure.camera.camera_base import CameraConnectionError, CameraError, CameraTimeoutError
from flash_measure.camera.hik_mvs_camera import HikDeviceInfo, HikMVSCamera
from flash_measure.ui.main_window import FlashMeasureWindow
from flash_measure.workers.vispec_worker import CameraGrabThread


def _make_stub_hik() -> HikMVSCamera:
    """Create a HikMVSCamera instance without invoking real SDK loading."""
    cam = HikMVSCamera.__new__(HikMVSCamera)
    cam.sdk_dir = ""
    cam._mv = SimpleNamespace(
        MV_FRAME_OUT_INFO_EX=lambda: SimpleNamespace(nWidth=0, nHeight=0, nFrameLen=0, enPixelType=0),
        MV_TRIGGER_MODE_ON=1,
        MV_TRIGGER_MODE_OFF=0,
        MV_TRIGGER_SOURCE_SOFTWARE=7,
        MV_EXCEPTION_DEV_DISCONNECT=0x8001,
    )
    cam._pt = SimpleNamespace(
        PixelType_Gvsp_Mono8=0x01080001,
        PixelType_Gvsp_BGR8_Packed=0x02180015,
        PixelType_Gvsp_RGB8_Packed=0x02180014,
        PixelType_Gvsp_Mono10=0x01100003,
        PixelType_Gvsp_Mono12=0x01100005,
        PixelType_Gvsp_Mono16=0x01100007,
        PixelType_Gvsp_Mono10_Packed=0x010C0004,
        PixelType_Gvsp_Mono12_Packed=0x010C0006,
        PixelType_Gvsp_BayerGR8=0x01080008,
        PixelType_Gvsp_BayerRG8=0x01080009,
        PixelType_Gvsp_BayerGB8=0x0108000A,
        PixelType_Gvsp_BayerBG8=0x0108000B,
    )
    cam._cam = None
    cam._is_open = True
    cam._is_grabbing = True
    cam._trigger_mode = False
    cam._disconnected = False
    cam._disconnect_reason = ""
    cam._on_disconnect_cb = None
    cam._exception_cb_ref = None
    cam._last_open_params = {}
    cam._payload_size = 16
    cam._data_buf = (ctypes.c_ubyte * 16)()
    cam._width = 4
    cam._height = 4
    cam._stream_mode = "full"
    cam._device_info = HikDeviceInfo(0, "MV-CE200-10GM", "SN123", "169.254.0.1", 1)
    cam._frame_id = 0
    cam._io_lock = threading.RLock()
    return cam


def test_cam02_payload_bounds_check_prevents_overread():
    """nFrameLen exceeding allocated _payload_size MUST raise CameraError before creating ctypes array."""
    cam = _make_stub_hik()

    class _FakeFrameInfo(ctypes.Structure):
        _fields_ = [
            ("nWidth", ctypes.c_uint),
            ("nHeight", ctypes.c_uint),
            ("nFrameLen", ctypes.c_uint),
            ("enPixelType", ctypes.c_uint),
        ]

    class _OverlenSDK:
        def MV_CC_GetOneFrameTimeout(self, buf, payload, st_frame, timeout_ms):
            st_frame.nWidth = 8
            st_frame.nHeight = 8
            st_frame.nFrameLen = 64  # > payload_size (16)
            st_frame.enPixelType = cam._pt.PixelType_Gvsp_Mono8
            return 0

    cam._mv.MV_FRAME_OUT_INFO_EX = _FakeFrameInfo
    cam._cam = _OverlenSDK()
    with pytest.raises(CameraError, match="帧长度越界"):
        cam.get_frame(timeout_ms=100)


def test_cam02_convert_pixel_type_uses_raw_arg_not_data_buf():
    """MV_CC_ConvertPixelTypeEx must convert from passed raw buffer, not stale self._data_buf."""
    cam = _make_stub_hik()
    cam._data_buf = None  # prove _data_buf is NOT accessed

    class _ConvParam(ctypes.Structure):
        _fields_ = [
            ("nWidth", ctypes.c_uint),
            ("nHeight", ctypes.c_uint),
            ("pSrcData", ctypes.POINTER(ctypes.c_ubyte)),
            ("nSrcDataLen", ctypes.c_uint),
            ("enSrcPixelType", ctypes.c_uint),
            ("enDstPixelType", ctypes.c_uint),
            ("pDstBuffer", ctypes.POINTER(ctypes.c_ubyte)),
            ("nDstBufferSize", ctypes.c_uint),
        ]

    seen_first_byte = []

    class _ConvSDK:
        def MV_CC_ConvertPixelTypeEx(self, st_conv):
            seen_first_byte.append(st_conv.pSrcData[0])
            for i in range(st_conv.nDstBufferSize):
                st_conv.pDstBuffer[i] = 77
            return 0

    cam._mv.MV_CC_PIXEL_CONVERT_PARAM_EX = _ConvParam
    cam._cam = _ConvSDK()
    raw = np.array([123, 45, 67, 89], dtype=np.uint8)
    st = SimpleNamespace(nWidth=2, nHeight=2, nFrameLen=4, enPixelType=0x01100099)
    bgr, fmt = cam._decode_pixel_buffer(st, raw)
    assert fmt == "BGR8"
    assert bgr.shape == (2, 2, 3)
    assert seen_first_byte == [123]
    assert int(bgr[0, 0, 0]) == 77


def test_clear_image_buffer_drains_stale_frames_before_software_trigger():
    """Switching to software trigger calls MV_CC_ClearImageBuffer and drains residual stale frames."""
    cam = _make_stub_hik()

    class _FakeFrameInfo(ctypes.Structure):
        _fields_ = [
            ("nWidth", ctypes.c_uint),
            ("nHeight", ctypes.c_uint),
            ("nFrameLen", ctypes.c_uint),
            ("enPixelType", ctypes.c_uint),
        ]

    class _StaleBufferSDK:
        def __init__(self):
            self.clear_called = 0
            self.stale_left = 3

        def MV_CC_SetEnumValue(self, key, val):
            return 0

        def MV_CC_ClearImageBuffer(self):
            self.clear_called += 1
            return 0

        def MV_CC_GetOneFrameTimeout(self, buf, payload, st_frame, timeout_ms):
            if self.stale_left > 0:
                self.stale_left -= 1
                st_frame.nWidth = 4
                st_frame.nHeight = 4
                st_frame.nFrameLen = 16
                st_frame.enPixelType = cam._pt.PixelType_Gvsp_Mono8
                return 0
            return 0x80000007

    sdk = _StaleBufferSDK()
    cam._mv.MV_FRAME_OUT_INFO_EX = _FakeFrameInfo
    cam._cam = sdk

    cam.set_trigger_mode(True)
    assert sdk.clear_called == 1
    assert sdk.stale_left == 0
    assert cam.is_trigger_mode() is True


def test_disconnect_detection_by_consecutive_timeouts_emits_signal():
    """CameraGrabThread emits camera_disconnected when consecutive timeouts reach threshold."""
    qapp = QApplication.instance() or QApplication(sys.argv)

    class _TimeoutCam:
        def get_frame(self, timeout_ms=300):
            raise CameraTimeoutError("timeout")

        def is_connected(self):
            return True

    disconnected = []
    thread = CameraGrabThread(_TimeoutCam(), per_part_mode=False, max_consecutive_timeouts=3)
    thread.camera_disconnected.connect(disconnected.append)
    thread.start()
    assert thread.wait(5000) is True
    qapp.processEvents()
    assert len(disconnected) == 1
    assert "连续取流超时" in disconnected[0]


def test_reconnect_restores_serial_exposure_and_mode(monkeypatch):
    """HikMVSCamera.reconnect() matches previous serial and restores exposure/stream_mode/trigger_mode."""
    cam = _make_stub_hik()
    cam._last_open_params = {
        "device_index": 0,
        "serial": "SN-TARGET",
        "exposure_us": 6500.0,
        "stream_mode": "full",
        "trigger_mode": True,
    }
    opened_args = {}

    monkeypatch.setattr(cam, "close", lambda: None)
    monkeypatch.setattr(
        cam,
        "enum_devices",
        lambda: [
            HikDeviceInfo(0, "MV-OTHER", "SN-OTHER", "169.254.0.2", 1),
            HikDeviceInfo(1, "MV-CE200-10GM", "SN-TARGET", "169.254.0.1", 1),
        ],
    )

    def _fake_open(device_index=0, exposure_us=15000.0, stream_mode="full", trigger_mode=False):
        opened_args.update(
            dict(device_index=device_index, exposure_us=exposure_us, stream_mode=stream_mode, trigger_mode=trigger_mode)
        )
        return True

    monkeypatch.setattr(cam, "open", _fake_open)
    assert cam.reconnect(max_attempts=2, retry_delay_s=0.01) is True
    assert opened_args == {
        "device_index": 1,
        "exposure_us": 6500.0,
        "stream_mode": "full",
        "trigger_mode": True,
    }


def test_no_personal_hardcoded_paths_and_env_discovery(monkeypatch):
    """Verify D:\\360Downloads is removed from driver & machine_config.yaml, and env vars are discovered."""
    root = Path(r"E:\检测仪")
    hik_src = (root / "flash_measure" / "camera" / "hik_mvs_camera.py").read_text(encoding="utf-8")
    cfg_src = (root / "config" / "machine_config.yaml").read_text(encoding="utf-8")
    assert "360Downloads" not in hik_src
    assert "360Downloads" not in cfg_src

    monkeypatch.setenv("MVS_SDK_DIR", r"C:\CustomMVS\MvImport")
    monkeypatch.setenv("MVCAM_COMMON_RUNENV", r"C:\EnvMVS\Development")
    cands = [str(p) for p in HikMVSCamera.resolve_sdk_candidates()]
    assert r"C:\CustomMVS\MvImport" in cands
    assert str(Path(r"C:\EnvMVS\Development") / "Samples" / "Python" / "MvImport") in cands


def test_ui_disconnect_state_sync_and_one_click_reconnect(monkeypatch, tmp_path: Path):
    """UI switches connect button to 重连相机 on disconnect and restores on _reconnect_hik_camera()."""
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    win._on_camera_disconnected("网线松动")
    assert win._camera_disconnected is True
    assert win.btn_connect.text() == "重连相机"
    assert "重连相机" in win.statusBar().currentMessage()

    class _FakeReconnCam:
        def __init__(self):
            self.reconnected = False

        def reconnect(self, max_attempts=3, retry_delay_s=0.4):
            self.reconnected = True
            return True

        def is_opened(self):
            return True

        def is_trigger_mode(self):
            return False

        def get_resolution(self):
            return (640, 480)

        def get_device_identity(self):
            return {"model": "MV-CE200-10GM", "serial": "00G94152801", "ip": "169.254.142.2"}

        def close(self):
            pass

    fake_cam = _FakeReconnCam()
    win._hik_cam = fake_cam  # type: ignore[assignment]
    monkeypatch.setattr(win, "_start_grab_thread", lambda per_part_mode=False: None)
    assert win._reconnect_hik_camera() is True
    assert fake_cam.reconnected is True
    assert win._camera_disconnected is False
    assert win.btn_connect.text() == "断开相机"
    win.close()
