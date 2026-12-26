"""统一配置加载器：严格按 machine_config.yaml -> calibration.json -> recipe -> user_prefs.json 优先级收敛配置。"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from flash_measure import VISPEC_VERSION
from flash_measure.calibration.homography_calib import CalibrationData
from flash_measure.engine.flash_analyzer import DEFAULT_FEATURE_ROLES, ToleranceSpec
from flash_measure.engine.task_manager import load_task_recipe
from flash_measure.logger import get_logger

logger = get_logger("config_loader")


def resolve_data_dir(install_root: Path, is_dir_writable: Optional[bool] = None) -> Path:
    """
    Separate read-only install directory from writable user data directory:
      1. VISPEC_DATA_DIR environment variable (if set);
      2. install_root itself when writable (portable / developer workspace mode);
      3. %ProgramData%\\Vispec (or ~/.vispec) when install_root is read-only (e.g. Program Files).
    """
    env_dir = os.getenv("VISPEC_DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    root = Path(install_root)
    writable = is_dir_writable if is_dir_writable is not None else os.access(str(root), os.W_OK)
    if writable:
        return root

    prog_data = os.getenv("ProgramData", "").strip()
    base = Path(prog_data) / "Vispec" if prog_data else (Path.home() / ".vispec")
    base.mkdir(parents=True, exist_ok=True)
    return base


@dataclass
class EffectiveConfig:
    """Resolved runtime configuration with explicit source precedence."""

    version: str = VISPEC_VERSION
    camera_backend: str = "hik_mvs"
    mvs_sdk_dir: str = ""
    device_index: int = 0
    exposure_us: float = 15000.0
    gain_db: float = 0.0
    mm_per_pixel: float = 0.025
    scale_source: str = "machine_config"
    calibration_verified: bool = False
    calib_data: Optional[CalibrationData] = None
    min_area_px: float = 1500.0
    dark_on_light: bool = True
    check_tolerance: bool = False
    use_undistort: bool = False
    recipe_name: str = ""
    tolerances: Dict[str, ToleranceSpec] = field(default_factory=dict)
    feature_roles: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_FEATURE_ROLES))
    raw_user_prefs: Dict[str, Any] = field(default_factory=dict)


def load_machine_config(root_dir: Path) -> Dict[str, Any]:
    cfg_path = Path(root_dir) / "config" / "machine_config.yaml"
    if not cfg_path.exists():
        return {}
    try:
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.warning("Failed to parse machine_config.yaml: %s", exc)
        return {}


def resolve_effective_config(
    root_dir: Path,
    recipe_path: Optional[Path] = None,
    prefs_path: Optional[Path] = None,
) -> EffectiveConfig:
    """
    Resolve effective configuration with deterministic precedence:
      1. machine_config.yaml (hardware & factory defaults)
      2. data/calibration.json (physical calibration & mm_per_pixel)
      3. recipe JSON (optional product tolerances, feature_roles, min_area_px)
      4. config/user_prefs.json (operator runtime preferences; never overrides valid calibration.json)
    """
    root = Path(root_dir)
    eff = EffectiveConfig()

    # 1. machine_config.yaml
    mcfg = load_machine_config(root)
    cam_cfg = mcfg.get("camera") or {}
    eff.camera_backend = str(cam_cfg.get("backend", eff.camera_backend))
    eff.mvs_sdk_dir = str(cam_cfg.get("mvs_sdk_dir", "") or "")
    eff.device_index = int(cam_cfg.get("device_index", eff.device_index))
    eff.exposure_us = float(cam_cfg.get("exposure_us", eff.exposure_us))
    eff.gain_db = float(cam_cfg.get("gain_db", eff.gain_db))

    cal_cfg = mcfg.get("calibration") or {}
    if cal_cfg.get("mm_per_pixel") is not None:
        eff.mm_per_pixel = float(cal_cfg["mm_per_pixel"])
        eff.scale_source = "machine_config"

    task_cfg = mcfg.get("default_task") or {}
    eff.recipe_name = str(task_cfg.get("name", ""))
    if task_cfg.get("min_area_px") is not None:
        eff.min_area_px = float(task_cfg["min_area_px"])
    for k, spec in (task_cfg.get("tolerances") or {}).items():
        if isinstance(spec, dict) and spec.get("nominal") is not None:
            eff.tolerances[k] = ToleranceSpec(
                nominal=float(spec["nominal"]),
                tol_plus=float(spec.get("tol_plus", 0.05)),
                tol_minus=float(spec.get("tol_minus", -0.05)),
            )

    # 2. calibration.json
    calib_file = root / "data" / "calibration.json"
    if calib_file.exists():
        try:
            calib = CalibrationData.load_json(str(calib_file))
            eff.calib_data = calib
            if calib.is_valid:
                eff.calibration_verified = True
                eff.scale_source = "calibration.json"
                if calib.mm_per_pixel and calib.mm_per_pixel > 0:
                    eff.mm_per_pixel = float(calib.mm_per_pixel)
        except Exception as exc:
            logger.warning("Failed to load calibration.json: %s", exc)

    # 3. recipe JSON (overrides task tolerances, feature_roles, min_area_px; NEVER overrides calibration_verified)
    if recipe_path is not None and Path(recipe_path).exists():
        rdata = load_task_recipe(Path(recipe_path))
        eff.recipe_name = str(rdata.get("task_name", eff.recipe_name))
        if rdata.get("min_area_px") is not None:
            eff.min_area_px = float(rdata["min_area_px"])
        eff.tolerances = dict(rdata.get("tolerances") or {})
        eff.feature_roles = dict(rdata.get("feature_roles") or DEFAULT_FEATURE_ROLES)

    # 4. user_prefs.json (runtime operator overrides)
    ppath = Path(prefs_path) if prefs_path is not None else (root / "config" / "user_prefs.json")
    if ppath.exists():
        try:
            prefs = json.loads(ppath.read_text(encoding="utf-8")) or {}
            eff.raw_user_prefs = prefs
            if prefs.get("exposure_us") is not None:
                eff.exposure_us = float(prefs["exposure_us"])
            if prefs.get("min_area_px") is not None and recipe_path is None:
                eff.min_area_px = float(prefs["min_area_px"])
            if prefs.get("dark_on_light") is not None:
                eff.dark_on_light = bool(prefs["dark_on_light"])
            if prefs.get("check_tolerance") is not None:
                eff.check_tolerance = bool(prefs["check_tolerance"])
            if prefs.get("use_undistort") is not None:
                eff.use_undistort = bool(prefs["use_undistort"])
            if recipe_path is None:
                if isinstance(prefs.get("tolerances"), dict):
                    tols: Dict[str, ToleranceSpec] = {}
                    for k, v in prefs["tolerances"].items():
                        if isinstance(v, dict) and v.get("nominal") is not None:
                            tols[k] = ToleranceSpec(
                                nominal=float(v["nominal"]),
                                tol_plus=float(v.get("tol_plus", 0.05)),
                                tol_minus=float(v.get("tol_minus", -0.05)),
                            )
                    eff.tolerances = tols
                if isinstance(prefs.get("feature_roles"), dict):
                    roles = dict(DEFAULT_FEATURE_ROLES)
                    for k, r in prefs["feature_roles"].items():
                        roles[k] = "auxiliary" if str(r) == "auxiliary" else "required"
                    eff.feature_roles = roles
            # Only adopt quick pixel_scale from prefs when no formal calibration.json exists
            if eff.calib_data is None and prefs.get("mm_per_pixel") is not None:
                eff.mm_per_pixel = float(prefs["mm_per_pixel"])
                eff.calibration_verified = bool(prefs.get("calibration_verified", False))
                eff.scale_source = str(prefs.get("scale_source", "user_prefs"))
        except Exception as exc:
            logger.warning("Failed to parse user_prefs.json: %s", exc)

    return eff
