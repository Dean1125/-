"""测量任务配方管理（支持自动保存与调取不同工件公差与特征角色配方）。"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .flash_analyzer import DEFAULT_FEATURE_ROLES, ToleranceSpec


def save_task_recipe(
    path: Path,
    task_name: str,
    mm_per_pixel: float,
    min_area_px: float,
    tolerances: Dict[str, ToleranceSpec],
    feature_roles: Optional[Dict[str, str]] = None,
    calipers: Optional[List[Dict[str, Any]]] = None,
    virtual_features: Optional[List[Dict[str, Any]]] = None,
    datum_config: Optional[Dict[str, Any]] = None,
    gdt_specs: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """将当前测量配方（含特征角色、公差、交互式卡尺、虚拟构造与 GD&T/基准）保存为 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    roles = dict(DEFAULT_FEATURE_ROLES)
    if feature_roles:
        for k, r in feature_roles.items():
            roles[k] = "auxiliary" if str(r) == "auxiliary" else "required"
    data: Dict[str, Any] = {
        "task_name": task_name,
        "mm_per_pixel": mm_per_pixel,
        "min_area_px": min_area_px,
        "feature_roles": roles,
        "tolerances": {
            k: {
                "nominal": v.nominal,
                "tol_plus": v.tol_plus,
                "tol_minus": v.tol_minus,
            }
            for k, v in tolerances.items()
            if v is not None and v.is_valid()
        },
        "calipers": list(calipers) if calipers else [],
        "virtual_features": list(virtual_features) if virtual_features else [],
        "datum_config": dict(datum_config) if datum_config else {"datum_a_id": "", "datum_b_id": ""},
        "gdt_specs": list(gdt_specs) if gdt_specs else [],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_task_recipe(path: Path) -> dict:
    """加载 JSON 任务配方并还原 ToleranceSpec、feature_roles、calipers、virtual_features 与 GD&T（兼容旧配方）。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    tols: Dict[str, ToleranceSpec] = {}
    for k, v in (raw.get("tolerances") or {}).items():
        if not isinstance(v, dict):
            continue
        if not all(field in v and v[field] is not None for field in ("nominal", "tol_plus", "tol_minus")):
            continue
        try:
            tols[k] = ToleranceSpec(
                nominal=float(v["nominal"]),
                tol_plus=float(v["tol_plus"]),
                tol_minus=float(v["tol_minus"]),
            )
        except (TypeError, ValueError):
            continue

    roles = dict(DEFAULT_FEATURE_ROLES)
    raw_roles = raw.get("feature_roles")
    if isinstance(raw_roles, dict):
        for k, r in raw_roles.items():
            roles[str(k)] = "auxiliary" if str(r) == "auxiliary" else "required"

    raw_calipers = raw.get("calipers")
    calipers_list: List[Dict[str, Any]] = [c for c in raw_calipers if isinstance(c, dict)] if isinstance(raw_calipers, list) else []
    raw_virts = raw.get("virtual_features")
    virtuals_list: List[Dict[str, Any]] = [v for v in raw_virts if isinstance(v, dict)] if isinstance(raw_virts, list) else []
    raw_datum = raw.get("datum_config")
    datum_cfg: Dict[str, Any] = dict(raw_datum) if isinstance(raw_datum, dict) else {"datum_a_id": "", "datum_b_id": ""}
    raw_gdts = raw.get("gdt_specs")
    gdt_list: List[Dict[str, Any]] = [g for g in raw_gdts if isinstance(g, dict)] if isinstance(raw_gdts, list) else []

    return {
        "task_name": raw.get("task_name", path.stem),
        "mm_per_pixel": float(raw.get("mm_per_pixel", 0.05)),
        "min_area_px": float(raw.get("min_area_px", 1500.0)),
        "tolerances": tols,
        "feature_roles": roles,
        "calipers": calipers_list,
        "virtual_features": virtuals_list,
        "datum_config": datum_cfg,
        "gdt_specs": gdt_list,
    }
