"""一键闪测精密影像测量仪启动入口。"""

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def _ensure_venv_if_missing_deps() -> None:
    """If launched with system Python missing PyQt5, re-exec with the project venv."""
    if importlib.util.find_spec("PyQt5") is None:
        candidates = [
            Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe",
        ]
        for py in candidates:
            if py.exists() and Path(sys.executable).resolve() != py.resolve():
                raise SystemExit(subprocess.call([str(py), __file__, *sys.argv[1:]]))


_ensure_venv_if_missing_deps()


def _configure_qt_plugin_path() -> None: 
    """Fix Qt5 plugin discovery when Python/venv path contains non-ASCII characters."""
    try:
        import PyQt5

        plugins_dir = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5", "plugins")
        if os.path.isdir(plugins_dir):
            if sys.platform == "win32":
                buf = ctypes.create_unicode_buffer(512)
                if ctypes.windll.kernel32.GetShortPathNameW(plugins_dir, buf, 512) > 0:
                    plugins_dir = buf.value
            os.environ.setdefault("QT_PLUGIN_PATH", plugins_dir)
            os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", os.path.join(plugins_dir, "platforms"))
    except Exception:
        pass


_configure_qt_plugin_path()
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt5.QtGui import QIcon  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402
from flash_measure.config_loader import resolve_data_dir  # noqa: E402
from flash_measure.logger import setup_logging  # noqa: E402
from flash_measure.ui import FlashMeasureWindow  # noqa: E402


def main() -> None:
    os.chdir(str(ROOT))
    data_dir = resolve_data_dir(ROOT)
    setup_logging(str(data_dir / "logs"))
    app = QApplication(sys.argv)
    icon_candidates = [
        ROOT / "assets" / "vispec.ico",
        Path(getattr(sys, "_MEIPASS", ROOT)) / "assets" / "vispec.ico",
    ]
    for ic in icon_candidates:
        if ic.exists():
            app.setWindowIcon(QIcon(str(ic)))
            break
    win = FlashMeasureWindow()
    win.show()
    sys.exit(app.exec_())

  
if __name__ == "__main__":
    main()
