"""V3.0 阶段三：物理平面坐标系（mm）下的形状误差与基准系 GD&T 评价引擎。

所有指标均基于畸变矫正并由 Homography 映射后的物理平面坐标（单位：mm）计算：
  - 形状公差（无基准）：直线度、圆度、线轮廓度
  - 方向与位置公差（需绑定基准 Datum A / Datum B）：平行度、垂直度、倾斜度、对称度、位置度
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flash_measure.engine.geometry import Circle2D, Line2D, fit_circle_ransac, fit_line_tls
from flash_measure.engine.virtual_geometry import GeometryElement


class GDTMetricType(str, Enum):
    STRAIGHTNESS = "straightness"
    CIRCULARITY = "circularity"
    PROFILE_OF_LINE = "profile_of_line"
    PARALLELISM = "parallelism"
    PERPENDICULARITY = "perpendicularity"
    ANGULARITY = "angularity"
    SYMMETRY = "symmetry"
    TRUE_POSITION = "true_position"


@dataclass
class DatumConfig:
    """工件基准系定义（Datum A 主基准、可选 Datum B 次基准）。"""

    datum_a_id: str = ""
    datum_b_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"datum_a_id": self.datum_a_id, "datum_b_id": self.datum_b_id}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatumConfig":
        return cls(
            datum_a_id=str(data.get("datum_a_id", "")),
            datum_b_id=str(data.get("datum_b_id", "")),
        )


@dataclass
class GDTFeatureSpec:
    """单个 GD&T 评价项配方定义。"""

    gdt_id: str
    name: str
    metric_type: str
    target_id: str
    secondary_target_id: str = ""  # 对称度时为第二对称要素，其余可选
    tolerance_mm: float = 0.05
    nominal_angle_deg: float = 45.0  # 倾斜度理论角度
    nominal_x_mm: float = 0.0  # 位置度基准系下理论 X
    nominal_y_mm: float = 0.0  # 位置度基准系下理论 Y
    use_datum: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gdt_id": self.gdt_id,
            "name": self.name,
            "metric_type": str(self.metric_type),
            "target_id": self.target_id,
            "secondary_target_id": self.secondary_target_id,
            "tolerance_mm": float(self.tolerance_mm),
            "nominal_angle_deg": float(self.nominal_angle_deg),
            "nominal_x_mm": float(self.nominal_x_mm),
            "nominal_y_mm": float(self.nominal_y_mm),
            "use_datum": bool(self.use_datum),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GDTFeatureSpec":
        return cls(
            gdt_id=str(data.get("gdt_id", "GDT_1")),
            name=str(data.get("name", data.get("gdt_id", "GD&T"))),
            metric_type=str(data.get("metric_type", GDTMetricType.CIRCULARITY.value)),
            target_id=str(data.get("target_id", "")),
            secondary_target_id=str(data.get("secondary_target_id", "")),
            tolerance_mm=float(data.get("tolerance_mm", 0.05)),
            nominal_angle_deg=float(data.get("nominal_angle_deg", 45.0)),
            nominal_x_mm=float(data.get("nominal_x_mm", 0.0)),
            nominal_y_mm=float(data.get("nominal_y_mm", 0.0)),
            use_datum=bool(data.get("use_datum", True)),
        )


@dataclass
class GDTResult:
    """GD&T 单项评价结果。"""

    gdt_id: str
    name: str
    metric_type: str
    measured_mm: Optional[float]
    tolerance_mm: float
    status: str  # "OK" | "NG" | "ERROR"
    definition_note: str = ""
    error_message: str = ""


# ---------------------------------------------------------------------------
# 核心形状公差（无基准）
# ---------------------------------------------------------------------------
def compute_straightness(pts_mm: np.ndarray) -> float:
    """直线度：有效亚像素点集到最小二乘拟合直线的正负最大法向距离之和 (d_max - d_min)。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("直线度计算至少需要 3 个有效边缘点")
    p0, _d, norm = fit_line_tls(pts)
    signed = (pts - p0[None, :]) @ norm
    return float(np.max(signed) - np.min(signed))


def compute_circularity(pts_mm: np.ndarray) -> float:
    """圆度：圆周所有有效亚像素点到最小二乘拟合圆心的最大半径与最小半径之差 (R_max - R_min)。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4:
        raise ValueError("圆度计算至少需要 4 个有效边缘点")
    # Algebraic + Gauss-Newton geometric least squares fit
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    sol, _, _, _ = np.linalg.lstsq(A, -(x**2 + y**2), rcond=None)
    cx, cy = -0.5 * float(sol[0]), -0.5 * float(sol[1])
    r = float(np.sqrt(max(cx**2 + cy**2 - float(sol[2]), 1e-12)))
    for _ in range(25):
        dx, dy = x - cx, y - cy
        dist = np.maximum(np.hypot(dx, dy), 1e-12)
        J = np.column_stack([-dx / dist, -dy / dist, -np.ones_like(dist)])
        step, _, _, _ = np.linalg.lstsq(J, -(dist - r), rcond=None)
        cx += float(step[0])
        cy += float(step[1])
        r += float(step[2])
        if np.linalg.norm(step) < 1e-10:
            break
    radii = np.hypot(x - cx, y - cy)
    return float(np.max(radii) - np.min(radii))


def compute_profile_of_line(pts_mm: np.ndarray, ref_pts_mm: np.ndarray) -> float:
    """线轮廓度：实测点集到理论轮廓/CAD点集的偏差包络宽度 (2 * max |e_i|)。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(ref_pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or len(ref) == 0:
        raise ValueError("线轮廓度需要非空的实测点集与理论轮廓点集")
    if len(ref) >= 2:
        # Distance from each measured point to closest segment of reference polyline
        p_a = ref[:-1]
        p_b = ref[1:]
        seg = p_b - p_a
        seg_len2 = np.sum(seg**2, axis=1)
        seg_len2_safe = np.where(seg_len2 < 1e-18, 1.0, seg_len2)
        diff = pts[:, None, :] - p_a[None, :, :]
        t = np.clip(np.sum(diff * seg[None, :, :], axis=2) / seg_len2_safe[None, :], 0.0, 1.0)
        proj = p_a[None, :, :] + t[:, :, None] * seg[None, :, :]
        min_d = np.min(np.linalg.norm(pts[:, None, :] - proj, axis=2), axis=1)
    else:
        min_d = np.linalg.norm(pts - ref[0][None, :], axis=1)
    return float(2.0 * np.max(min_d))


# ---------------------------------------------------------------------------
# 基准系与方向/位置公差
# ---------------------------------------------------------------------------
def build_datum_frame(
    datum_a: Optional[GeometryElement],
    datum_b: Optional[GeometryElement] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    由基准 A（必需）与可选基准 B 构造 2D 正交基准坐标系 (origin_mm, u_axis, v_axis)。
      - 若 A 为直线，u_axis 沿 A 方向，v_axis 为 A 法线；若 B 为点/圆或相交直线，原点取 B 在 A 上的投影或 A∩B 交点。
      - 若 A 为圆/点，原点取 A 中心；若 B 为圆/点，u_axis 沿 A->B 连线；若 B 为直线，u_axis 沿 B 方向。
    """
    if datum_a is None or not datum_a.valid:
        raise ValueError("第一基准 Datum A 无效或未指定")

    if datum_a.line is not None:
        u = np.asarray(datum_a.line.direction, dtype=np.float64)
        u = u / max(np.linalg.norm(u), 1e-12)
        v = np.array([-u[1], u[0]], dtype=np.float64)
        origin = np.asarray(datum_a.line.point, dtype=np.float64)
        if datum_b is not None and datum_b.valid:
            if datum_b.line is not None:
                d_b = np.asarray(datum_b.line.direction, dtype=np.float64)
                d_b = d_b / max(np.linalg.norm(d_b), 1e-12)
                cross = float(u[0] * d_b[1] - u[1] * d_b[0])
                if abs(cross) > 1e-6:
                    dp = np.asarray(datum_b.line.point, dtype=np.float64) - origin
                    t = float((dp[0] * d_b[1] - dp[1] * d_b[0]) / cross)
                    origin = origin + t * u
            elif datum_b.point_mm is not None:
                pb = np.asarray(datum_b.point_mm, dtype=np.float64)
                origin = origin + float(np.dot(pb - origin, u)) * u
        return origin, u, v

    if datum_a.point_mm is not None:
        origin = np.asarray(datum_a.point_mm, dtype=np.float64)
        u = np.array([1.0, 0.0], dtype=np.float64)
        if datum_b is not None and datum_b.valid:
            if datum_b.line is not None:
                u = np.asarray(datum_b.line.direction, dtype=np.float64)
                u = u / max(np.linalg.norm(u), 1e-12)
            elif datum_b.point_mm is not None:
                diff = np.asarray(datum_b.point_mm, dtype=np.float64) - origin
                if np.linalg.norm(diff) > 1e-9:
                    u = diff / np.linalg.norm(diff)
        v = np.array([-u[1], u[0]], dtype=np.float64)
        return origin, u, v

    raise ValueError("第一基准 Datum A 缺少有效几何坐标")


def _get_line_eval_points(el: GeometryElement) -> np.ndarray:
    if el.points_mm is not None and len(el.points_mm) >= 2:
        return np.asarray(el.points_mm, dtype=np.float64).reshape(-1, 2)
    if el.line is not None:
        p = np.asarray(el.line.point, dtype=np.float64)
        d = np.asarray(el.line.direction, dtype=np.float64)
        return np.vstack([p - 5.0 * d, p + 5.0 * d])
    raise ValueError("被测元素缺少有效直线或点集")


def compute_parallelism(target_pts_mm: np.ndarray, datum_line: Line2D) -> float:
    """平行度：被测直线有效点集相对于基准直线 A 的法向投影极差 (max - min)。"""
    n = np.asarray(datum_line.normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    proj = (np.asarray(target_pts_mm, dtype=np.float64) - datum_line.point[None, :]) @ n
    return float(np.max(proj) - np.min(proj))


def compute_perpendicularity(target_pts_mm: np.ndarray, datum_line: Line2D) -> float:
    """垂直度：被测直线有效点集沿基准直线 A 方向（即基准垂线法向）的投影极差带宽 (mm)。"""
    d = np.asarray(datum_line.direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    proj = (np.asarray(target_pts_mm, dtype=np.float64) - datum_line.point[None, :]) @ d
    return float(np.max(proj) - np.min(proj))


def compute_angularity(target_pts_mm: np.ndarray, datum_line: Line2D, nominal_angle_deg: float) -> float:
    """倾斜度：被测直线点集相对于与基准 A 成理论角度 theta0 理想方向线的法向投影极差（取最优手性分支）。"""
    d_base = np.asarray(datum_line.direction, dtype=np.float64)
    d_base = d_base / max(np.linalg.norm(d_base), 1e-12)
    pts = np.asarray(target_pts_mm, dtype=np.float64)
    errs: List[float] = []
    for sign in (1.0, -1.0):
        rad = np.deg2rad(sign * float(nominal_angle_deg))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        d_ideal = np.array([d_base[0] * c - d_base[1] * s, d_base[0] * s + d_base[1] * c], dtype=np.float64)
        n_ideal = np.array([-d_ideal[1], d_ideal[0]], dtype=np.float64)
        proj = (pts - datum_line.point[None, :]) @ n_ideal
        errs.append(float(np.max(proj) - np.min(proj)))
    return min(errs)


def compute_symmetry(el1: GeometryElement, el2: GeometryElement, datum_line: Line2D) -> float:
    """对称度：两对称要素中点/中心连线中点相对于基准中心线 A 的最大偏移量的 2 倍。"""
    if el1.point_mm is None or el2.point_mm is None:
        raise ValueError("对称度需要两个具有有效中心/位置坐标的要素")
    n = np.asarray(datum_line.normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    p1 = np.asarray(el1.point_mm, dtype=np.float64)
    p2 = np.asarray(el2.point_mm, dtype=np.float64)
    mid = 0.5 * (p1 + p2)
    offset = abs(float(np.dot(mid - datum_line.point, n)))
    return float(2.0 * offset)


def compute_true_position(
    actual_xy_mm: Tuple[float, float],
    nominal_xy_mm: Tuple[float, float],
    datum_origin_mm: Optional[np.ndarray] = None,
    datum_u: Optional[np.ndarray] = None,
    datum_v: Optional[np.ndarray] = None,
) -> float:
    """
    位置度（True Position）：TP = 2 * sqrt((X - X0)^2 + (Y - Y0)^2)。
    若提供基准系 (datum_origin_mm, datum_u, datum_v)，则将实测点转换至基准系后与理论坐标对比。
    """
    act = np.asarray(actual_xy_mm, dtype=np.float64)
    if datum_origin_mm is not None and datum_u is not None and datum_v is not None:
        rel = act - datum_origin_mm
        ax = float(np.dot(rel, datum_u))
        ay = float(np.dot(rel, datum_v))
    else:
        ax, ay = float(act[0]), float(act[1])
    dx = ax - float(nominal_xy_mm[0])
    dy = ay - float(nominal_xy_mm[1])
    return float(2.0 * np.hypot(dx, dy))


def evaluate_gdt_specs(
    specs: Sequence[GDTFeatureSpec],
    elements: Dict[str, GeometryElement],
    datum_cfg: Optional[DatumConfig] = None,
) -> List[GDTResult]:
    """批量执行配方中的所有 GD&T 评价项，返回包含 OK/NG/ERROR 的结果列表。"""
    results: List[GDTResult] = []
    dcfg = datum_cfg or DatumConfig()
    datum_a = elements.get(dcfg.datum_a_id) if dcfg.datum_a_id else None
    datum_b = elements.get(dcfg.datum_b_id) if dcfg.datum_b_id else None

    for sp in specs:
        mtype = str(sp.metric_type).lower()
        el = elements.get(sp.target_id)
        if el is None or not el.valid:
            results.append(GDTResult(sp.gdt_id, sp.name, mtype, None, sp.tolerance_mm, "ERROR", error_message=f"被测元素 '{sp.target_id}' 不存在或无效"))
            continue

        try:
            note = ""
            if mtype == GDTMetricType.STRAIGHTNESS.value:
                pts = _get_line_eval_points(el)
                val = compute_straightness(pts)
                note = "拟合直线正负最大法向距离带宽"
            elif mtype == GDTMetricType.CIRCULARITY.value:
                if el.points_mm is None or len(el.points_mm) < 4:
                    raise ValueError("圆度需要有效圆周点集")
                val = compute_circularity(el.points_mm)
                note = "最小二乘圆心 R_max - R_min"
            elif mtype == GDTMetricType.PROFILE_OF_LINE.value:
                ref_el = elements.get(sp.secondary_target_id)
                if el.points_mm is None or ref_el is None or ref_el.points_mm is None:
                    raise ValueError("线轮廓度需要实测点集与理论参考轮廓点集")
                val = compute_profile_of_line(el.points_mm, ref_el.points_mm)
                note = "2 × 最大法向轮廓偏差"
            elif mtype in (
                GDTMetricType.PARALLELISM.value,
                GDTMetricType.PERPENDICULARITY.value,
                GDTMetricType.ANGULARITY.value,
                GDTMetricType.SYMMETRY.value,
            ):
                if datum_a is None or not datum_a.valid or datum_a.line is None:
                    raise ValueError("该方向/对称公差需要有效的直线基准 Datum A")
                if mtype == GDTMetricType.PARALLELISM.value:
                    val = compute_parallelism(_get_line_eval_points(el), datum_a.line)
                    note = "相对基准 A 法向投影极差"
                elif mtype == GDTMetricType.PERPENDICULARITY.value:
                    val = compute_perpendicularity(_get_line_eval_points(el), datum_a.line)
                    note = "沿基准 A 垂线方向投影全长带宽"
                elif mtype == GDTMetricType.ANGULARITY.value:
                    val = compute_angularity(_get_line_eval_points(el), datum_a.line, sp.nominal_angle_deg)
                    note = f"相对基准 A 理论 {sp.nominal_angle_deg:.1f}° 投影带宽"
                else:
                    el2 = elements.get(sp.secondary_target_id)
                    if el2 is None or not el2.valid:
                        raise ValueError("对称度需要指定第二对称要素")
                    val = compute_symmetry(el, el2, datum_a.line)
                    note = "2 × 对称中点相对基准 A 偏移"
            elif mtype == GDTMetricType.TRUE_POSITION.value:
                if el.point_mm is None:
                    raise ValueError("位置度需要有效中心/点坐标")
                if sp.use_datum and dcfg.datum_a_id:
                    orig, u, v = build_datum_frame(datum_a, datum_b)
                    val = compute_true_position(el.point_mm, (sp.nominal_x_mm, sp.nominal_y_mm), orig, u, v)
                    note = f"基准 {dcfg.datum_a_id}/{dcfg.datum_b_id or '-'} 下 2√(ΔX²+ΔY²)"
                else:
                    val = compute_true_position(el.point_mm, (sp.nominal_x_mm, sp.nominal_y_mm))
                    note = "物理坐标系下 2√(ΔX²+ΔY²)"
            else:
                raise ValueError(f"未知 GD&T 类型: {mtype}")

            tol = float(sp.tolerance_mm)
            status = "OK" if (tol > 0.0 and val <= tol) else ("NG" if tol > 0.0 else "ERROR")
            results.append(GDTResult(sp.gdt_id, sp.name, mtype, float(val), tol, status, definition_note=note))
        except Exception as exc:
            results.append(GDTResult(sp.gdt_id, sp.name, mtype, None, sp.tolerance_mm, "ERROR", error_message=str(exc)))

    return results
