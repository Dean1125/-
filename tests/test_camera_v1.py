"""Camera driver tests (HikMVSCamera Mock SDK + live enumeration + VirtualMockCamera)."""

import ctypes
from types import SimpleNamespace
import numpy as np
import pytest

from flash_measure.camera import HikMVSCamera, VirtualMockCamera, create_camera
from flash_measure.camera.camera_base import CameraConnectionError, CameraError
from flash_measure.camera.hik_mvs_camera import decode_packed_mono10, decode_packed_mono12


def test_hik_sdk_availability_and_enum():
    avail, msg = HikMVSCamera.is_sdk_available()
    assert avail, f"Expected MVS SDK to be available: {msg}"
    cam = HikMVSCamera()
    devs = cam.enum_devices()
    assert isinstance(devs, list)


def test_packed_mono_decoders():
    # Encode 2 pixels (0xABC=2748, 0x123=291) into 3 bytes:
    # b0 = p0 >> 4 = 0xAB, b2 = p1 >> 4 = 0x12, b1 = ((p1 & 0xF) << 4) | (p0 & 0xF) = 0x3C
    raw12 = np.array([0xAB, 0x3C, 0x12], dtype=np.uint8)
    out12 = decode_packed_mono12(raw12, 2, 1)
    assert out12.shape == (1, 2)
    assert int(out12[0, 0]) == 0xABC
    assert int(out12[0, 1]) == 0x123

    raw10 = np.array([0x40, 0x21, 0x80], dtype=np.uint8)
    out10 = decode_packed_mono10(raw10, 2, 1)
    assert out10.shape == (1, 2)
    assert int(out10[0, 0]) == ((0x40 << 2) | 0x01)
    assert int(out10[0, 1]) == ((0x80 << 2) | 0x02)


def test_hik_decode_pixel_buffer_strict_validation():
    cam = HikMVSCamera()
    pt = cam._pt

    # Valid Mono8
    st = SimpleNamespace(nWidth=4, nHeight=3, nFrameLen=12, enPixelType=pt.PixelType_Gvsp_Mono8)
    raw = np.arange(12, dtype=np.uint8)
    img, fmt = cam._decode_pixel_buffer(st, raw)
    assert fmt == "Mono8" and img.shape == (3, 4)

    # Unsupported pixel format MUST raise CameraError (never silent Mono8 coercion)
    st_bad = SimpleNamespace(nWidth=4, nHeight=3, nFrameLen=12, enPixelType=0x7FFFFFFF)
    with pytest.raises(CameraError):
        cam._decode_pixel_buffer(st_bad, raw)

    # Truncated frame length MUST raise CameraError
    st_trunc = SimpleNamespace(nWidth=4, nHeight=3, nFrameLen=6, enPixelType=pt.PixelType_Gvsp_Mono8)
    with pytest.raises(CameraError):
        cam._decode_pixel_buffer(st_trunc, raw[:6])

    # Idempotent close on unopened camera
    cam.close()
    cam.close()


def test_virtual_mock_camera_full_lifecycle():
    cam = create_camera("mock", {"width": 640, "height": 480, "random_seed": 11})
    assert isinstance(cam, VirtualMockCamera)
    assert cam.open()
    cam.output_mode = "good_part"
    f1 = cam.software_trigger()
    assert f1.frame_id == 1 and f1.width == 640 and f1.height == 480
    cam.start_grabbing()
    f2 = cam.get_frame(2000)
    assert f2.frame_id >= 2
    cam.stop_grabbing()
    cam.close()
    cam.close()


def test_camera_frame_high_bit_depth_scaling():
    from flash_measure.camera import CameraFrame

    # Mono10 / Mono10Packed: monotonic [0, 256, 512, 1023] -> [0, 63, 127, 255]
    for fmt in ("Mono10", "Mono10Packed"):
        arr10 = np.array([[0, 256], [512, 1023]], dtype=np.uint16)
        f10 = CameraFrame(arr10.copy(), 2, 2, fmt, 0.0, 1)
        u8_10 = f10.to_gray_uint8()
        assert list(u8_10.ravel()) == [0, 63, 127, 255]
        assert f10.image.dtype == np.uint16 and int(f10.image[1, 1]) == 1023
        f32_10 = f10.to_gray_float32()
        assert abs(float(f32_10[0, 1]) - 63.8123) < 0.05

    # Mono12 / Mono12Packed: exposure-invariant (same pixel 500 maps identically regardless of frame max)
    for fmt in ("Mono12", "Mono12Packed"):
        low_exp = CameraFrame(np.array([[0, 500], [700, 900]], dtype=np.uint16), 2, 2, fmt, 0.0, 2)
        high_exp = CameraFrame(np.array([[0, 500], [2048, 4095]], dtype=np.uint16), 2, 2, fmt, 0.0, 3)
        assert int(low_exp.to_gray_uint8()[0, 1]) == int(high_exp.to_gray_uint8()[0, 1])
        assert int(high_exp.to_gray_uint8()[1, 1]) == 255

    # Mono16: exposure-invariant (frame max 900 vs 1500 vs 65535 must NEVER change denominator)
    m16_low = CameraFrame(np.array([[0, 900]], dtype=np.uint16), 2, 1, "Mono16", 0.0, 4)
    m16_mid = CameraFrame(np.array([[900, 1500]], dtype=np.uint16), 2, 1, "Mono16", 0.0, 5)
    m16_full = CameraFrame(np.array([[900, 65535]], dtype=np.uint16), 2, 1, "Mono16", 0.0, 6)
    assert int(m16_low.to_gray_uint8()[0, 1]) == int(m16_mid.to_gray_uint8()[0, 0]) == int(m16_full.to_gray_uint8()[0, 0])
    assert abs(float(m16_low.to_gray_float32()[0, 1]) - float(m16_mid.to_gray_float32()[0, 0])) < 1e-6
    assert int(m16_full.to_gray_uint8()[0, 1]) == 255

    # Unknown uint16 pixel_format MUST raise ValueError rather than guessing from max pixel
    unknown = CameraFrame(np.array([[0, 900]], dtype=np.uint16), 2, 1, "UnknownRaw16", 0.0, 7)
    with pytest.raises(ValueError):
        unknown.to_gray_uint8()
    with pytest.raises(ValueError):
        unknown.to_gray_float32()
