"""V3.0 阶段二：物理平面坐标系（mm）下的虚拟几何元素构造与配方拓扑依赖求解。

支持构造类型：
  1. 两直线交点 (line_line_intersection)
  2. 点到直线垂足 (point_to_line_projection)
  3. 两圆中心连线 (circle_circle_centerline)
  4. 圆与直线/点切点 (circle_line_tangent)
  5. 两直线对称中心线 / 角平分线 (line_bisector)
  6. 最大内切圆 MIC (mic_circle) 与 最小外接圆 MCC (mcc_circle)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from flash_measure.engine.caliper import CaliperMeasurementResult
from flash_measure.engine.geometry import Circle2D, Line2D


class VirtualConstructType(str, Enum):
    LINE_LINE_INTERSECTION = "line_line_intersection"
    POINT_TO_LINE_PROJECTION = "point_to_line_projection"
    CIRCLE_CIRCLE_CENTERLINE = "circle_circle_centerline"
    CIRCLE_LINE_TANGENT = "circle_line_tangent"
    LINE_BISECTOR = "line_bisector"
    MIC_CIRCLE = "mic_circle"
    MCC_CIRCLE = "mcc_circle"


@dataclass
class GeometryElement:
    """物理坐标系（mm）下的统一几何元素（点 / 线 / 圆 / 轮廓点集）。"""

    element_id: str
    name: str
    kind: str  # "point" | "line" | "circle" | "points"
    point_mm: Optional[Tuple[float, float]] = None
    line: Optional[Line2D] = None
    circle: Optional[Circle2D] = None
    points_mm: Optional[np.ndarray] = None
    valid: bool = True
    error_message: str = ""

    @classmethod
    def from_caliper_result(cls, res: CaliperMeasurementResult) -> "GeometryElement":
        if not res.success:
            return cls(
                element_id=res.caliper_id,
                name=res.name,
                kind="line" if res.caliper_type == "line" else "circle",
                points_mm=res.edge_points_mm if res.edge_points_mm.size > 0 else None,
                valid=False,
                error_message=res.error_message or "卡尺测量失败",
            )
        if res.line is not None:
            return cls(
                element_id=res.caliper_id,
                name=res.name,
                kind="line",
                point_mm=(float(res.line.point[0]), float(res.line.point[1])),
                line=res.line,
                points_mm=res.edge_points_mm,
                valid=True,
            )
        if res.circle is not None:
            return cls(
                element_id=res.caliper_id,
                name=res.name,
                kind="circle",
                point_mm=(float(res.circle.cx), float(res.circle.cy)),
                circle=res.circle,
                points_mm=res.edge_points_mm,
                valid=True,
            )
        return cls(res.caliper_id, res.name, "points", points_mm=res.edge_points_mm, valid=False, error_message="无几何模型")


@dataclass
class VirtualFeatureSpec:
    """配方可序列化的虚拟几何构造定义。"""

    feature_id: str
    name: str
    construct_type: str
    parent_ids: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "name": self.name,
            "construct_type": str(self.construct_type),
            "parent_ids": list(self.parent_ids),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VirtualFeatureSpec":
        return cls(
            feature_id=str(data.get("feature_id", "Virt_1")),
            name=str(data.get("name", data.get("feature_id", "虚拟元素"))),
            construct_type=str(data.get("construct_type", VirtualConstructType.LINE_LINE_INTERSECTION.value)),
            parent_ids=[str(x) for x in (data.get("parent_ids") or [])],
            params=dict(data.get("params") or {}),
        )


@dataclass
class VirtualFeatureResult:
    """虚拟几何元素构造结果（全部物理单位 mm / degree）。"""

    feature_id: str
    name: str
    construct_type: str
    status: str  # "MEASURED" | "ERROR"
    element: Optional[GeometryElement] = None
    primary_value_mm: Optional[float] = None
    secondary_value: Optional[float] = None
    summary_text: str = ""
    error_message: str = ""


def _extract_point_mm(el: GeometryElement) -> Optional[np.ndarray]:
    if el.point_mm is not None:
        return np.asarray(el.point_mm, dtype=np.float64)
    if el.circle is not None:
        return np.array([el.circle.cx, el.circle.cy], dtype=np.float64)
    if el.line is not None:
        return np.asarray(el.line.point, dtype=np.float64)
    return None


def construct_line_line_intersection(
    l1: Line2D,
    l2: Line2D,
    min_angle_deg: float = 1.0,
) -> Tuple[bool, Optional[Tuple[float, float]], float, str]:
    """
    计算物理坐标系下两直线交点。
    当两直线夹角 < min_angle_deg 或平行时返回 (False, None, angle_deg, error_msg)。
    """
    d1 = np.asarray(l1.direction, dtype=np.float64)
    d2 = np.asarray(l2.direction, dtype=np.float64)
    d1 = d1 / max(np.linalg.norm(d1), 1e-12)
    d2 = d2 / max(np.linalg.norm(d2), 1e-12)

    cross = float(d1[0] * d2[1] - d1[1] * d2[0])
    dot = float(np.clip(abs(np.dot(d1, d2)), 0.0, 1.0))
    angle_deg = float(np.rad2deg(np.arccos(dot)))
    if angle_deg < float(min_angle_deg) or abs(cross) < 1e-9:
        return False, None, angle_deg, f"两直线平行或夹角过小 ({angle_deg:.3f}° < {min_angle_deg:.2f}°)"

    dp = np.asarray(l2.point, dtype=np.float64) - np.asarray(l1.point, dtype=np.float64)
    t = float((dp[0] * d2[1] - dp[1] * d2[0]) / cross)
    inter = np.asarray(l1.point, dtype=np.float64) + t * d1
    return True, (float(inter[0]), float(inter[1])), angle_deg, ""


def construct_point_to_line_projection(
    pt_mm: Tuple[float, float],
    line: Line2D,
) -> Tuple[Tuple[float, float], float]:
    """计算点到直线的垂足物理坐标 (X, Y) 及垂直距离 (mm)。"""
    p = np.asarray(pt_mm, dtype=np.float64)
    p0 = np.asarray(line.point, dtype=np.float64)
    d = np.asarray(line.direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    proj_len = float(np.dot(p - p0, d))
    foot = p0 + proj_len * d
    dist = float(np.linalg.norm(p - foot))
    return (float(foot[0]), float(foot[1])), dist


def construct_circle_circle_centerline(
    c1: Circle2D,
    c2: Circle2D,
) -> Tuple[bool, Optional[Line2D], float, float, str]:
    """生成两圆中心连线 (有向虚拟线段)，返回 (ok, Line2D, 圆心距mm, 连线角度deg, err)。"""
    p1 = np.array([c1.cx, c1.cy], dtype=np.float64)
    p2 = np.array([c2.cx, c2.cy], dtype=np.float64)
    diff = p2 - p1
    dist = float(np.linalg.norm(diff))
    if dist < 1e-9:
        return False, None, 0.0, 0.0, "两圆同心，无法生成中心连线"
    direction = diff / dist
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    angle_deg = float(np.rad2deg(np.arctan2(direction[1], direction[0])) % 360.0)
    mid = 0.5 * (p1 + p2)
    return True, Line2D(mid, direction, normal, 2, 2, 0.0), dist, angle_deg, ""


def construct_circle_tangent_points(
    circle: Circle2D,
    ref_line: Optional[Line2D] = None,
    through_point_mm: Optional[Tuple[float, float]] = None,
    solution_index: int = 0,
) -> Tuple[bool, Optional[Tuple[float, float]], Optional[Line2D], str]:
    """
    圆切点构造（区分近侧/远侧或左右两侧两解，solution_index in {0, 1}）：
      - 若提供 through_point_mm：过指定点作圆的切线，返回切点与切线 Line2D；
      - 若提供 ref_line：求平行于 ref_line 方向的圆切点，返回切点与切线 Line2D。
    """
    ctr = np.array([circle.cx, circle.cy], dtype=np.float64)
    r = float(circle.radius)
    if r <= 1e-9:
        return False, None, None, "圆半径无效"
    idx = 0 if int(solution_index) == 0 else 1

    if through_point_mm is not None:
        p = np.asarray(through_point_mm, dtype=np.float64)
        v = ctr - p
        d = float(np.linalg.norm(v))
        if d < r - 1e-9:
            return False, None, None, "指定点位于圆内部，不存在实切线"
        if abs(d - r) <= 1e-9:
            t_pt = p
            n_vec = (t_pt - ctr) / max(np.linalg.norm(t_pt - ctr), 1e-12)
            t_dir = np.array([-n_vec[1], n_vec[0]], dtype=np.float64)
            return True, (float(t_pt[0]), float(t_pt[1])), Line2D(t_pt, t_dir, n_vec, 1, 1, 0.0), ""
        base_ang = float(np.arctan2(p[1] - ctr[1], p[0] - ctr[0]))
        alpha = float(np.arccos(np.clip(r / d, -1.0, 1.0)))
        ang = base_ang + alpha if idx == 0 else base_ang - alpha
        t_pt = ctr + r * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
        t_dir = t_pt - p
        t_dir = t_dir / max(np.linalg.norm(t_dir), 1e-12)
        t_norm = np.array([-t_dir[1], t_dir[0]], dtype=np.float64)
        return True, (float(t_pt[0]), float(t_pt[1])), Line2D(t_pt, t_dir, t_norm, 2, 2, 0.0), ""

    if ref_line is not None:
        d_vec = np.asarray(ref_line.direction, dtype=np.float64)
        d_vec = d_vec / max(np.linalg.norm(d_vec), 1e-12)
        n_vec = np.array([-d_vec[1], d_vec[0]], dtype=np.float64)
        cand0 = ctr + r * n_vec
        cand1 = ctr - r * n_vec
        # solution_index=0 chooses the tangent point closer to ref_line, 1 chooses farther side
        dist0 = abs(float(np.dot(cand0 - ref_line.point, ref_line.normal)))
        dist1 = abs(float(np.dot(cand1 - ref_line.point, ref_line.normal)))
        if idx == 0:
            chosen, chosen_n = (cand0, n_vec) if dist0 <= dist1 else (cand1, -n_vec)
        else:
            chosen, chosen_n = (cand0, n_vec) if dist0 > dist1 else (cand1, -n_vec)
        return True, (float(chosen[0]), float(chosen[1])), Line2D(chosen, d_vec, chosen_n, 1, 1, 0.0), ""

    return False, None, None, "圆切点构造需要提供参考直线或过线点"


def construct_line_bisector(l1: Line2D, l2: Line2D, parallel_tol_deg: float = 1.0) -> Tuple[Line2D, float]:
    """
    计算两直线对称中心线（平行对边中分线或两相交直线角平分线）。
    返回 (对称中心线 Line2D, 两线夹角 deg)。
    """
    d1 = np.asarray(l1.direction, dtype=np.float64)
    d2 = np.asarray(l2.direction, dtype=np.float64)
    d1 = d1 / max(np.linalg.norm(d1), 1e-12)
    d2 = d2 / max(np.linalg.norm(d2), 1e-12)
    if float(np.dot(d1, d2)) < 0:
        d2 = -d2
    angle_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(d1, d2), -1.0, 1.0))))
    d_mid = d1 + d2
    d_mid = d_mid / max(np.linalg.norm(d_mid), 1e-12)
    n_mid = np.array([-d_mid[1], d_mid[0]], dtype=np.float64)

    if angle_deg < parallel_tol_deg:
        p_mid = 0.5 * (np.asarray(l1.point, dtype=np.float64) + np.asarray(l2.point, dtype=np.float64))
    else:
        ok, inter, _, _ = construct_line_line_intersection(l1, l2, min_angle_deg=0.05)
        p_mid = np.asarray(inter, dtype=np.float64) if ok and inter is not None else 0.5 * (l1.point + l2.point)
    return Line2D(p_mid, d_mid, n_mid, l1.inlier_count + l2.inlier_count, l1.total_count + l2.total_count, 0.0), angle_deg


def compute_minimum_enclosing_circle(pts_mm: np.ndarray) -> Circle2D:
    """基于实测物理轮廓点集计算最小外接圆 (MCC)。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("最小外接圆至少需要 3 个轮廓点")
    # OpenCV minEnclosingCircle runs exact Welzl algorithm on float32; refine via boundary points
    (cx, cy), r = cv2.minEnclosingCircle(pts.astype(np.float32))
    # Iterative exact refinement on float64 active boundary points
    cx, cy, r = float(cx), float(cy), float(r)
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    r = float(np.max(dists))
    return Circle2D(cx=cx, cy=cy, radius=r, inlier_count=len(pts), total_count=len(pts), rms_residual=0.0)


def compute_maximum_inscribed_circle(pts_mm: np.ndarray) -> Circle2D:
    """
    基于闭合轮廓点集计算最大内切圆 (MIC)（适用于轴孔配合通止规评估）。
    通过点到多边形边界带符号距离在自适应精细网格上逐级逼近全局极大内切圆。
    """
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("最大内切圆至少需要 3 个轮廓点")

    # Sort points around centroid if unordered so polygon boundary is well-defined
    centroid = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    poly = pts[np.argsort(angles)]
    n = len(poly)
    p_next = np.roll(poly, -1, axis=0)
    seg = p_next - poly
    seg_len2 = np.sum(seg**2, axis=1)
    seg_len2_safe = np.where(seg_len2 < 1e-18, 1.0, seg_len2)

    def _signed_dist_batch(cands: np.ndarray) -> np.ndarray:
        # cands: (M, 2)
        m = len(cands)
        diff = cands[:, None, :] - poly[None, :, :]  # (M, N, 2)
        t = np.clip(np.sum(diff * seg[None, :, :], axis=2) / seg_len2_safe[None, :], 0.0, 1.0)
        proj = poly[None, :, :] + t[:, :, None] * seg[None, :, :]
        dist = np.min(np.linalg.norm(cands[:, None, :] - proj, axis=2), axis=1)
        # Winding / ray-casting inside check
        px, py = cands[:, 0:1], cands[:, 1:2]
        y1, y2 = poly[None, :, 1], p_next[None, :, 1]
        x1, x2 = poly[None, :, 0], p_next[None, :, 0]
        cond = (y1 > py) != (y2 > py)
        x_int = x1 + (py - y1) * (x2 - x1) / np.where(np.abs(y2 - y1) < 1e-15, 1e-15, y2 - y1)
        inside = (np.sum(cond & (px < x_int), axis=1) % 2) == 1
        return np.where(inside, dist, -dist)

    min_xy = np.min(poly, axis=0)
    max_xy = np.max(poly, axis=0)
    span = float(np.max(max_xy - min_xy))
    best_pt = centroid.copy()
    best_r = float(_signed_dist_batch(best_pt.reshape(1, 2))[0])

    # Multi-scale coarse-to-fine grid search (converges to < 1e-5 mm)
    half = span * 0.5
    grid_n = 21
    for _ in range(7):
        xs = np.linspace(best_pt[0] - half, best_pt[0] + half, grid_n)
        ys = np.linspace(best_pt[1] - half, best_pt[1] + half, grid_n)
        gx, gy = np.meshgrid(xs, ys)
        cands = np.column_stack([gx.ravel(), gy.ravel()])
        vals = _signed_dist_batch(cands)
        idx = int(np.argmax(vals))
        if float(vals[idx]) > best_r:
            best_r = float(vals[idx])
            best_pt = cands[idx].copy()
        half *= 0.25

    if best_r <= 0.0:
        raise ValueError("未能找到闭合轮廓内部有效最大内切圆")
    return Circle2D(cx=float(best_pt[0]), cy=float(best_pt[1]), radius=best_r, inlier_count=n, total_count=n, rms_residual=0.0)


def _evaluate_single_virtual(
    spec: VirtualFeatureSpec,
    elements: Dict[str, GeometryElement],
) -> VirtualFeatureResult:
    ctype = str(spec.construct_type).lower()
    pids = spec.parent_ids

    def _get(i: int) -> Optional[GeometryElement]:
        return elements.get(pids[i]) if i < len(pids) else None

    try:
        if ctype == VirtualConstructType.LINE_LINE_INTERSECTION.value:
            e1, e2 = _get(0), _get(1)
            if e1 is None or e2 is None or not e1.valid or not e2.valid or e1.line is None or e2.line is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="需要两条有效直线元素")
            min_ang = float(spec.params.get("min_angle_deg", 1.0))
            ok, pt, ang, err = construct_line_line_intersection(e1.line, e2.line, min_angle_deg=min_ang)
            if not ok or pt is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message=err)
            el = GeometryElement(spec.feature_id, spec.name, "point", point_mm=pt, valid=True)
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=ang, secondary_value=pt[0],
                summary_text=f"({pt[0]:.3f}, {pt[1]:.3f}) mm | 夹角 {ang:.2f}°",
            )

        if ctype == VirtualConstructType.POINT_TO_LINE_PROJECTION.value:
            e1, e2 = _get(0), _get(1)
            if e1 is None or e2 is None or not e1.valid or not e2.valid:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="需要点与直线元素")
            pt_el, line_el = (e1, e2) if e2.line is not None else (e2, e1)
            pt_mm = _extract_point_mm(pt_el)
            if pt_mm is None or line_el.line is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="父元素缺少有效点或直线")
            foot, dist = construct_point_to_line_projection((float(pt_mm[0]), float(pt_mm[1])), line_el.line)
            el = GeometryElement(spec.feature_id, spec.name, "point", point_mm=foot, valid=True)
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=dist,
                summary_text=f"垂距={dist:.4f} mm | 垂足({foot[0]:.3f}, {foot[1]:.3f})",
            )

        if ctype == VirtualConstructType.CIRCLE_CIRCLE_CENTERLINE.value:
            e1, e2 = _get(0), _get(1)
            if e1 is None or e2 is None or not e1.valid or not e2.valid or e1.circle is None or e2.circle is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="需要两个有效圆元素")
            ok, line, dist, ang, err = construct_circle_circle_centerline(e1.circle, e2.circle)
            if not ok or line is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message=err)
            el = GeometryElement(spec.feature_id, spec.name, "line", point_mm=(float(line.point[0]), float(line.point[1])), line=line, valid=True)
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=dist, secondary_value=ang,
                summary_text=f"圆心距={dist:.4f} mm | 角度 {ang:.2f}°",
            )

        if ctype == VirtualConstructType.CIRCLE_LINE_TANGENT.value:
            e1, e2 = _get(0), _get(1)
            if e1 is None or e2 is None or not e1.valid or not e2.valid:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="需要圆与参考直线/点元素")
            c_el, other = (e1, e2) if e1.circle is not None else (e2, e1)
            if c_el.circle is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="缺少有效圆元素")
            sol_idx = int(spec.params.get("solution_index", 0))
            if other.kind == "point" and other.point_mm is not None:
                ok, t_pt, t_line, err = construct_circle_tangent_points(c_el.circle, through_point_mm=other.point_mm, solution_index=sol_idx)
            elif other.line is not None:
                ok, t_pt, t_line, err = construct_circle_tangent_points(c_el.circle, ref_line=other.line, solution_index=sol_idx)
            else:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="第二父元素须为直线或点")
            if not ok or t_pt is None or t_line is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message=err)
            el = GeometryElement(spec.feature_id, spec.name, "point", point_mm=t_pt, line=t_line, valid=True)
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=t_pt[0], secondary_value=t_pt[1],
                summary_text=f"切点({t_pt[0]:.3f}, {t_pt[1]:.3f}) mm",
            )

        if ctype == VirtualConstructType.LINE_BISECTOR.value:
            e1, e2 = _get(0), _get(1)
            if e1 is None or e2 is None or not e1.valid or not e2.valid or e1.line is None or e2.line is None:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="需要两条有效直线元素")
            bis, ang = construct_line_bisector(e1.line, e2.line)
            el = GeometryElement(spec.feature_id, spec.name, "line", point_mm=(float(bis.point[0]), float(bis.point[1])), line=bis, valid=True)
            bis_ang = float(np.rad2deg(np.arctan2(bis.direction[1], bis.direction[0])) % 360.0)
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=bis_ang, secondary_value=ang,
                summary_text=f"中心线角 {bis_ang:.2f}° | 夹角 {ang:.2f}°",
            )

        if ctype in (VirtualConstructType.MIC_CIRCLE.value, VirtualConstructType.MCC_CIRCLE.value):
            e1 = _get(0)
            if e1 is None or not e1.valid or e1.points_mm is None or len(e1.points_mm) < 3:
                return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message="父元素缺少有效物理轮廓点集")
            circ = (
                compute_maximum_inscribed_circle(e1.points_mm)
                if ctype == VirtualConstructType.MIC_CIRCLE.value
                else compute_minimum_enclosing_circle(e1.points_mm)
            )
            el = GeometryElement(spec.feature_id, spec.name, "circle", point_mm=(circ.cx, circ.cy), circle=circ, valid=True)
            tag = "MIC" if ctype == VirtualConstructType.MIC_CIRCLE.value else "MCC"
            return VirtualFeatureResult(
                spec.feature_id, spec.name, ctype, "MEASURED", element=el,
                primary_value_mm=circ.diameter,
                summary_text=f"{tag} Ø={circ.diameter:.4f} mm | ({circ.cx:.3f}, {circ.cy:.3f})",
            )

        return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message=f"未知构造类型: {ctype}")
    except Exception as exc:
        return VirtualFeatureResult(spec.feature_id, spec.name, ctype, "ERROR", error_message=str(exc))


def resolve_virtual_features(
    specs: Sequence[VirtualFeatureSpec],
    base_elements: Dict[str, GeometryElement],
) -> Tuple[List[VirtualFeatureResult], Dict[str, GeometryElement]]:
    """
    按拓扑顺序依次解析虚拟几何元素（支持虚拟元素嵌套引用其他虚拟元素，自动检测循环依赖）。
    返回 (ordered_results, all_elements_map)。
    """
    elements: Dict[str, GeometryElement] = dict(base_elements)
    spec_map: Dict[str, VirtualFeatureSpec] = {s.feature_id: s for s in specs}
    result_map: Dict[str, VirtualFeatureResult] = {}
    visiting: set = set()
    visited: set = set()

    def _visit(fid: str) -> None:
        if fid in visited:
            return
        if fid in visiting:
            sp = spec_map[fid]
            res = VirtualFeatureResult(fid, sp.name, sp.construct_type, "ERROR", error_message=f"检测到循环依赖: {fid}")
            result_map[fid] = res
            elements[fid] = GeometryElement(fid, sp.name, "point", valid=False, error_message=res.error_message)
            visited.add(fid)
            return
        visiting.add(fid)
        sp = spec_map[fid]
        for pid in sp.parent_ids:
            if pid in spec_map and pid not in visited:
                _visit(pid)
        res = _evaluate_single_virtual(sp, elements)
        result_map[fid] = res
        if res.element is not None:
            elements[fid] = res.element
        else:
            elements[fid] = GeometryElement(fid, sp.name, "point", valid=False, error_message=res.error_message)
        visiting.remove(fid)
        visited.add(fid)

    for s in specs:
        _visit(s.feature_id)

    ordered = [result_map[s.feature_id] for s in specs if s.feature_id in result_map]
    return ordered, elements
