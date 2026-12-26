"""Stage 7 tests: data-dir separation, locked dependencies, packaging & compliance artifacts."""

import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication

import app  # configures Qt plugin path
from flash_measure.config_loader import resolve_data_dir
from flash_measure.ui.main_window import FlashMeasureWindow


def test_stage7_data_dir_separation(monkeypatch, tmp_path: Path):
    install_dir = tmp_path / "ProgramFilesVispec"
    install_dir.mkdir()

    # 1. Explicit VISPEC_DATA_DIR wins
    custom_data = tmp_path / "CustomData"
    monkeypatch.setenv("VISPEC_DATA_DIR", str(custom_data))
    assert resolve_data_dir(install_dir) == custom_data
    assert custom_data.exists()

    # 2. Writable install_dir -> portable/dev mode uses install_dir
    monkeypatch.delenv("VISPEC_DATA_DIR", raising=False)
    assert resolve_data_dir(install_dir, is_dir_writable=True) == install_dir

    # 3. Read-only install_dir -> falls back to %ProgramData%\Vispec
    prog_data = tmp_path / "ProgramData"
    monkeypatch.setenv("ProgramData", str(prog_data))
    ro_data = resolve_data_dir(install_dir, is_dir_writable=False)
    assert ro_data == prog_data / "Vispec"
    assert ro_data.exists()


def test_stage7_main_window_respects_vispec_data_dir(monkeypatch, tmp_path: Path):
    data_dir = tmp_path / "ProdData"
    monkeypatch.setenv("VISPEC_DATA_DIR", str(data_dir))
    qapp = QApplication.instance() or QApplication(sys.argv)
    win = FlashMeasureWindow()
    if win._grab_thread is not None:
        win._toggle_hik_camera()

    assert win._data_root_dir() == data_dir
    assert win._history_db_path() == data_dir / "data" / "inspection_history.db"
    assert win._calib_file_path() == data_dir / "data" / "calibration.json"
    assert win._prefs_path() == data_dir / "config" / "user_prefs.json"
    win.close()


def test_stage7_deployment_artifacts_exist():
    root = Path(r"E:\检测仪")
    lock_file = root / "requirements-lock.txt"
    doc_file = root / "docs" / "DEPLOYMENT_AND_COMPLIANCE.md"
    build_ps1 = root / "scripts" / "build_package.ps1"
    soak_py = root / "scripts" / "soak_test_20mp.py"

    assert lock_file.exists() and "PyQt5==" in lock_file.read_text(encoding="utf-8")
    assert doc_file.exists() and "PySide6" in doc_file.read_text(encoding="utf-8")
    assert build_ps1.exists() and "PyInstaller" in build_ps1.read_text(encoding="utf-8")
    assert soak_py.exists() and "run_soak" in soak_py.read_text(encoding="utf-8")
