"""回归测试：双倍率相机角色按物理标定当量自动校验防反置 + 互换防误触 + 操作员锁定。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from PyQt5.QtWidgets import QApplication, QMessageBox

import app  # configures Qt plugin path
from flash_measure.ui.main_window import FlashMeasureWindow


_QAPP = None


def _ensure_app() -> QApplication:
    global _QAPP
    if _QAPP is None:
        _QAPP = QApplication.instance() or QApplication(sys.argv)
    return _QAPP


def _make_window(monkeypatch, tmp_path: Path) -> FlashMeasureWindow:
    monkeypatch.setattr(FlashMeasureWindow, "_prefs_path", lambda self: tmp_path / "prefs.json")
    monkeypatch.setattr(FlashMeasureWindow, "_history_db_path", lambda self: tmp_path / "hist.db")
    monkeypatch.setattr(FlashMeasureWindow, "_data_root_dir", lambda self: tmp_path)
    monkeypatch.setattr(FlashMeasureWindow, "_start_async_auto_connect_hik_camera", lambda self: None)
    return FlashMeasureWindow()


def test_reconcile_inverted_roles_from_calibration_files(tmp_path: Path, monkeypatch) -> None:
    _ensure_app()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # 物理低倍：0.0221 mm/px；物理高倍：0.00554 mm/px
    (data_dir / "calibration_SN_LOW.json").write_text(
        json.dumps({"H": [[0.0221, 0.0, 0.0], [0.0, 0.0221, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )
    (data_dir / "calibration_SN_HIGH.json").write_text(
        json.dumps({"H": [[0.00554, 0.0, 0.0], [0.0, 0.00554, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )

    win = _make_window(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(win, "_data_root_dir", lambda: tmp_path)
        # 故意配置反置：low=SN_HIGH, high=SN_LOW
        win._active_mag_role = "low"
        win._dual_camera_serials = {"low": "SN_HIGH", "high": "SN_LOW"}
        win._dual_camera_exposures_us = {"low": 5000.0, "high": 12000.0}
        win._dual_camera_scales = {
            "low": {"mm_per_pixel": 0.00554, "calibration_verified": True, "scale_camera_serial": "SN_HIGH"},
            "high": {"mm_per_pixel": 0.0221, "calibration_verified": True, "scale_camera_serial": "SN_LOW"},
        }

        corrected = win._reconcile_dual_camera_roles_by_scale(sync_active_ui=True)
        assert corrected is True
        assert win._dual_camera_serials == {"low": "SN_LOW", "high": "SN_HIGH"}
        assert win._dual_camera_exposures_us == {"low": 12000.0, "high": 5000.0}
        assert win._dual_camera_scales["low"]["scale_camera_serial"] == "SN_LOW"
        assert win._dual_camera_scales["high"]["scale_camera_serial"] == "SN_HIGH"
        assert abs(win.spin_scale.value() - 0.0221) < 1e-5
        assert win._active_mag_role == "low"

        # 再次校验应保持幂等（不再触发纠正）
        assert win._reconcile_dual_camera_roles_by_scale(sync_active_ui=True) is False
    finally:
        win.close()


def test_assign_dual_camera_roles_ignores_random_enum_order(tmp_path: Path, monkeypatch) -> None:
    _ensure_app()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "calibration_SN_LOW.json").write_text(
        json.dumps({"H": [[0.0221, 0.0, 0.0], [0.0, 0.0221, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )
    (data_dir / "calibration_SN_HIGH.json").write_text(
        json.dumps({"H": [[0.00554, 0.0, 0.0], [0.0, 0.00554, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )

    win = _make_window(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(win, "_data_root_dir", lambda: tmp_path)
        win._dual_camera_serials = {"low": "", "high": ""}
        # 模拟路由器先枚举到高倍、后枚举到低倍
        devs = [SimpleNamespace(serial="SN_HIGH"), SimpleNamespace(serial="SN_LOW")]
        win._assign_dual_camera_roles(devs)
        assert win._dual_camera_serials == {"low": "SN_LOW", "high": "SN_HIGH"}
    finally:
        win.close()


def test_swap_requires_confirmation_and_respects_operator_lock(tmp_path: Path, monkeypatch) -> None:
    _ensure_app()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "calibration_SN_LOW.json").write_text(
        json.dumps({"H": [[0.0221, 0.0, 0.0], [0.0, 0.0221, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )
    (data_dir / "calibration_SN_HIGH.json").write_text(
        json.dumps({"H": [[0.00554, 0.0, 0.0], [0.0, 0.00554, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )

    win = _make_window(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(win, "_data_root_dir", lambda: tmp_path)
        win._dual_camera_serials = {"low": "SN_LOW", "high": "SN_HIGH"}

        # 弹窗选 No 时严禁互换
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.No)
        win._swap_dual_mag_roles()
        assert win._dual_camera_serials == {"low": "SN_LOW", "high": "SN_HIGH"}

        # 操作员模式下切换倍率后，btn_mag_swap 必须继续保持禁用
        win.set_operator_mode(True)
        assert not win.btn_mag_swap.isEnabled()
        win._set_mag_switch_controls_enabled(True)
        assert not win.btn_mag_swap.isEnabled()
    finally:
        win.close()


def test_startup_self_heals_inverted_user_prefs_before_connect(tmp_path: Path, monkeypatch) -> None:
    _ensure_app()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "calibration_SN_LOW.json").write_text(
        json.dumps({"H": [[0.0221, 0.0, 0.0], [0.0, 0.0221, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )
    (data_dir / "calibration_SN_HIGH.json").write_text(
        json.dumps({"H": [[0.00554, 0.0, 0.0], [0.0, 0.00554, 0.0], [0.0, 0.0, 1.0]], "is_valid": True}),
        encoding="utf-8",
    )
    # 启动前磁盘上的 prefs.json 已被写反（模拟误点互换或配置损坏）
    (tmp_path / "prefs.json").write_text(
        json.dumps(
            {
                "active_mag_role": "low",
                "dual_camera_serials": {"low": "SN_HIGH", "high": "SN_LOW"},
                "dual_camera_exposures_us": {"low": 5000.0, "high": 12000.0},
                "dual_camera_scales": {
                    "low": {"mm_per_pixel": 0.00554, "calibration_verified": True, "scale_camera_serial": "SN_HIGH"},
                    "high": {"mm_per_pixel": 0.0221, "calibration_verified": True, "scale_camera_serial": "SN_LOW"},
                },
            }
        ),
        encoding="utf-8",
    )

    win = _make_window(monkeypatch, tmp_path)
    try:
        assert win._active_mag_role == "low"
        assert win._dual_camera_serials == {"low": "SN_LOW", "high": "SN_HIGH"}
        assert win.btn_mag_low.isChecked() is True
        assert abs(win.spin_scale.value() - 0.0221) < 1e-5
    finally:
        win.close()
