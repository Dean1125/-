"""V3.0 阶段四：DXF 实体点选自动编程与轮廓偏差矢量色谱图计算引擎（纯物理 mm 坐标系）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .caliper import (
    CaliperROI,
    CaliperType,
    EdgePolarity,
    EdgeSelection,
    FixturePose,
)
from .dxf_importer import DXFEntity


@dataclass(frozen=True)
class DXFProgramProposal:
    """Result of clicking a DXF entity in CAD programming mode."""

    entity_index: int
    entity_kind: str
    caliper: CaliperROI
    feature_key: str
    feature_name: str
    nominal_mm: float
    theoretical_center_mm: Tuple[float, float]
    summary_text: str


@dataclass(frozen=True)
class DeviationSample:
    """Single contour-to-DXF nearest-normal deviation sample in physical mm."""

    actual_xy: Tuple[float, float]
    nominal_xy: Tuple[float, float]
    normal_xy: Tuple[float, float]
    signed_error_mm: float  # >0 outward expansion, <0 inward shrinkage
    signed_error_um: float
    status: str  # "OK" | "NG_PLUS" | "NG_MINUS"


@dataclass
class DeviationMapResult:
    """Aggregated contour deviation whisker/heatmap result."""

    samples: List[DeviationSample] = field(default_factory=list)
    max_pos_mm: float = 0.0
    max_neg_mm: float = 0.0
    rms_mm: float = 0.0
    profile_error_mm: float = 0.0
    tol_plus_mm: float = 0.05
    tol_minus_mm: float = -0.05
    compute_ms: float = 0.0


def _dxf_entity_sample_points(entities: Sequence[DXFEntity], step_deg: float = 10.0) -> np.ndarray:
    """Sample representative physical mm points from DXF entities for centroid/alignment."""
    pts: List[Tuple[float, float]] = []
    for ent in entities:
        if ent.kind == "line" and len(ent.points) == 2:
            p1, p2 = ent.points
            for t in np.linspace(0.0, 1.0, 9):
                pts.append((p1[0] + (p2[0] - p1[0]) * float(t), p1[1] + (p2[1] - p1[1]) * float(t)))
        elif ent.kind == "circle" and ent.radius > 0:
            n = max(16, int(round(360.0 / max(2.0, step_deg))))
            for k in range(n):
                ang = 2.0 * math.pi * k / n
                pts.append((ent.center[0] + ent.radius * math.cos(ang), ent.center[1] + ent.radius * math.sin(ang)))
        elif ent.kind in ("arc", "polyline") and len(ent.points) >= 2:
            pts.extend(ent.points)
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def align_dxf_entities(
    entities: Sequence[DXFEntity],
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    angle_deg: float = 0.0,
    pivot_xy: Optional[Tuple[float, float]] = None,
) -> List[DXFEntity]:
    """Rigidly transform DXF entities by rotation around pivot_xy and translation offset_xy (mm)."""
    if not entities:
        return []
    dx, dy = float(offset_xy[0]), float(offset_xy[1])
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    px, py = (0.0, 0.0) if pivot_xy is None else (float(pivot_xy[0]), float(pivot_xy[1]))

    def _xform(x: float, y: float) -> Tuple[float, float]:
        rx = x - px
        ry = y - py
        return (px + rx * c - ry * s + dx, py + rx * s + ry * c + dy)

    out: List[DXFEntity] = []
    for ent in entities:
        new_pts = tuple(_xform(x, y) for x, y in ent.points)
        new_center = _xform(ent.center[0], ent.center[1])
        out.append(
            DXFEntity(
                kind=ent.kind,
                points=new_pts,
                center=new_center,
                radius=ent.radius,
                start_angle_deg=(ent.start_angle_deg + float(angle_deg)) % 360.0,
                end_angle_deg=(ent.end_angle_deg + float(angle_deg)) % 360.0
                if abs(ent.end_angle_deg - ent.start_angle_deg) < 359.9
                else 360.0,
                closed=ent.closed,
            )
        )
    return out


def auto_align_dxf_to_contour(
    entities: Sequence[DXFEntity],
    measured_contour_mm: np.ndarray,
) -> Tuple[List[DXFEntity], Tuple[float, float]]:
    """Align DXF drawing centroid to measured workpiece contour centroid in physical mm space."""
    if not entities:
        return [], (0.0, 0.0)
    dxf_pts = _dxf_entity_sample_points(entities)
    meas_pts = np.asarray(measured_contour_mm, dtype=np.float64).reshape(-1, 2)
    if len(dxf_pts) == 0 or len(meas_pts) == 0:
        return list(entities), (0.0, 0.0)
    dxf_center = np.mean(dxf_pts, axis=0)
    meas_center = np.mean(meas_pts, axis=0)
    offset = (float(meas_center[0] - dxf_center[0]), float(meas_center[1] - dxf_center[1]))
    return align_dxf_entities(entities, offset_xy=offset, angle_deg=0.0), offset


def _point_to_segment_dist(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[float, Tuple[float, float]]:
    px, py = pt
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    seg_len2 = vx * vx + vy * vy
    if seg_len2 < 1e-12:
        return math.hypot(px - ax, py - ay), (ax, ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len2))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy), (qx, qy)


def _is_arc_entity(ent: DXFEntity) -> bool:
    return (ent.kind == "arc" or (ent.kind == "polyline" and not ent.closed)) and ent.radius > 0.0


def _angle_in_arc_deg(ang_deg: float, start_deg: float, end_deg: float) -> bool:
    span = (end_deg - start_deg) % 360.0
    if span <= 1e-6 or abs(end_deg - start_deg) >= 359.9:
        return True
    rel = (ang_deg - start_deg) % 360.0
    return rel <= span + 1e-6


def hit_test_dxf_entity(
    entities: Sequence[DXFEntity],
    world_pt_mm: Tuple[float, float],
    tol_mm: float = 0.6,
) -> Optional[int]:
    """Return index of closest DXF entity within tol_mm of world_pt_mm, or None."""
    if not entities:
        return None
    px, py = float(world_pt_mm[0]), float(world_pt_mm[1])
    best_idx: Optional[int] = None
    best_dist = float(tol_mm)

    for idx, ent in enumerate(entities):
        dist = float("inf")
        if ent.kind == "line" and len(ent.points) == 2:
            dist, _ = _point_to_segment_dist((px, py), ent.points[0], ent.points[1])
        elif ent.kind == "circle" and ent.radius > 0:
            r_pt = math.hypot(px - ent.center[0], py - ent.center[1])
            dist = abs(r_pt - ent.radius)
        elif _is_arc_entity(ent):
            ang = math.degrees(math.atan2(py - ent.center[1], px - ent.center[0])) % 360.0
            if _angle_in_arc_deg(ang, ent.start_angle_deg, ent.end_angle_deg):
                dist = abs(math.hypot(px - ent.center[0], py - ent.center[1]) - ent.radius)
            elif len(ent.points) >= 2:
                d0 = math.hypot(px - ent.points[0][0], py - ent.points[0][1])
                d1 = math.hypot(px - ent.points[-1][0], py - ent.points[-1][1])
                dist = min(d0, d1)
        elif ent.kind == "polyline" and len(ent.points) >= 2:
            n_pts = len(ent.points)
            seg_cnt = n_pts if ent.closed else n_pts - 1
            for k in range(seg_cnt):
                d, _ = _point_to_segment_dist((px, py), ent.points[k], ent.points[(k + 1) % n_pts])
                if d < dist:
                    dist = d
        if dist <= best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def create_caliper_from_dxf_entity(
    entity: DXFEntity,
    entity_index: int,
    fixture: FixturePose,
    caliper_id: str,
    search_band_mm: float = 0.5,
    click_world_mm: Optional[Tuple[float, float]] = None,
) -> DXFProgramProposal:
    """Auto-generate a fixture-bound CaliperROI and nominal spec from a clicked DXF entity."""
    band = max(0.15, float(search_band_mm))

    if entity.kind == "circle" and entity.radius > 0:
        local_c = fixture.world_to_local(np.array([entity.center], dtype=np.float64))[0]
        r = float(entity.radius)
        cal = CaliperROI(
            caliper_id=caliper_id,
            caliper_type=CaliperType.CIRCLE.value,
            name=f"DXF圆 {caliper_id}",
            center_local_mm=(float(local_c[0]), float(local_c[1])),
            inner_radius_mm=max(0.15, r - band),
            outer_radius_mm=r + band,
            start_angle_local_deg=0.0,
            end_angle_local_deg=360.0,
            num_rays=36,
            polarity=EdgePolarity.ALL_EDGES.value,
            selection=EdgeSelection.STRONGEST.value,
            grad_threshold=12.0,
        )
        diam = 2.0 * r
        return DXFProgramProposal(
            entity_index=entity_index,
            entity_kind="circle",
            caliper=cal,
            feature_key=f"caliper_{caliper_id}_diameter",
            feature_name=f"DXF圆直径 ({caliper_id})",
            nominal_mm=diam,
            theoretical_center_mm=entity.center,
            summary_text=f"整圆卡尺 {caliper_id}: 理论 Ø={diam:.3f} mm, 圆心=({entity.center[0]:.2f}, {entity.center[1]:.2f}), 搜索带=±{band:.2f} mm",
        )

    if _is_arc_entity(entity):
        local_c = fixture.world_to_local(np.array([entity.center], dtype=np.float64))[0]
        r = float(entity.radius)
        a1 = (entity.start_angle_deg - fixture.angle_deg) % 360.0
        span = (entity.end_angle_deg - entity.start_angle_deg) % 360.0
        if span <= 1e-3:
            span = 90.0
        cal = CaliperROI(
            caliper_id=caliper_id,
            caliper_type=CaliperType.ARC.value,
            name=f"DXF圆弧 {caliper_id}",
            center_local_mm=(float(local_c[0]), float(local_c[1])),
            inner_radius_mm=max(0.15, r - band),
            outer_radius_mm=r + band,
            start_angle_local_deg=float(a1),
            end_angle_local_deg=float(a1 + span),
            num_rays=24,
            polarity=EdgePolarity.ALL_EDGES.value,
            selection=EdgeSelection.STRONGEST.value,
            grad_threshold=12.0,
        )
        diam = 2.0 * r
        return DXFProgramProposal(
            entity_index=entity_index,
            entity_kind="arc",
            caliper=cal,
            feature_key=f"caliper_{caliper_id}_diameter",
            feature_name=f"DXF圆弧直径 ({caliper_id})",
            nominal_mm=diam,
            theoretical_center_mm=entity.center,
            summary_text=f"圆弧卡尺 {caliper_id}: 理论 Ø={diam:.3f} mm (R={r:.3f}), 张角={span:.1f}°, 搜索带=±{band:.2f} mm",
        )

    # LINE or LWPOLYLINE (select closest segment to click if polyline)
    p1, p2 = (0.0, 0.0), (1.0, 0.0)
    if entity.kind == "line" and len(entity.points) == 2:
        p1, p2 = entity.points[0], entity.points[1]
    elif len(entity.points) >= 2:
        n_pts = len(entity.points)
        seg_cnt = n_pts if entity.closed else n_pts - 1
        best_seg = 0
        if click_world_mm is not None:
            best_d = float("inf")
            for k in range(seg_cnt):
                d, _ = _point_to_segment_dist(click_world_mm, entity.points[k], entity.points[(k + 1) % n_pts])
                if d < best_d:
                    best_d = d
                    best_seg = k
        p1, p2 = entity.points[best_seg], entity.points[(best_seg + 1) % n_pts]

    mid_w = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
    length_mm = max(0.2, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    ang_w = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    local_mid = fixture.world_to_local(np.array([mid_w], dtype=np.float64))[0]
    # Scan direction is perpendicular to the DXF line tangent
    local_scan_ang = (ang_w + 90.0 - fixture.angle_deg) % 360.0

    cal = CaliperROI(
        caliper_id=caliper_id,
        caliper_type=CaliperType.LINE.value,
        name=f"DXF直线 {caliper_id}",
        center_local_mm=(float(local_mid[0]), float(local_mid[1])),
        angle_local_deg=float(local_scan_ang),
        length_mm=float(length_mm * 0.85),
        search_width_mm=float(2.0 * band),
        num_rays=max(12, min(60, int(round(length_mm * 4.0)))),
        polarity=EdgePolarity.ALL_EDGES.value,
        selection=EdgeSelection.STRONGEST.value,
        grad_threshold=12.0,
    )
    return DXFProgramProposal(
        entity_index=entity_index,
        entity_kind="line",
        caliper=cal,
        feature_key=f"caliper_{caliper_id}_length",
        feature_name=f"DXF直线 ({caliper_id})",
        nominal_mm=length_mm,
        theoretical_center_mm=mid_w,
        summary_text=f"直线卡尺 {caliper_id}: 理论长={length_mm:.3f} mm, 中点=({mid_w[0]:.2f}, {mid_w[1]:.2f}), 搜索带=±{band:.2f} mm",
    )


def deviation_error_to_rgb(
    error_mm: float,
    tol_plus_mm: float = 0.05,
    tol_minus_mm: float = -0.05,
) -> Tuple[int, int, int]:
    """Map signed normal error (mm) to RGB heatmap color.

    - error_mm > tol_plus_mm  -> pure red (220, 38, 38)
    - error_mm < tol_minus_mm -> deep blue (29, 78, 216)
    - within tolerance        -> smooth green -> yellow -> orange gradient by normalized |e| / tol
    """
    e = float(error_mm)
    tp = max(1e-6, float(tol_plus_mm))
    tm = min(-1e-6, float(tol_minus_mm))
    if e > tp:
        return (220, 38, 38)
    if e < tm:
        return (29, 78, 216)
    ratio = abs(e) / (tp if e >= 0.0 else abs(tm))
    ratio = max(0.0, min(1.0, ratio))
    if ratio <= 0.5:
        # Green (34, 197, 94) -> Yellow (234, 179, 8)
        u = ratio * 2.0
        r = int(round(34 + (234 - 34) * u))
        g = int(round(197 + (179 - 197) * u))
        b = int(round(94 + (8 - 94) * u))
    else:
        # Yellow (234, 179, 8) -> Orange (249, 115, 22)
        u = (ratio - 0.5) * 2.0
        r = int(round(234 + (249 - 234) * u))
        g = int(round(179 + (115 - 179) * u))
        b = int(round(8 + (22 - 8) * u))
    return (r, g, b)


def compute_contour_deviation_map(
    measured_pts_mm: np.ndarray,
    dxf_entities: Sequence[DXFEntity],
    tol_plus_mm: float = 0.05,
    tol_minus_mm: float = -0.05,
    max_samples: int = 360,
) -> DeviationMapResult:
    """Compute vectorized nearest-normal signed deviations from measured points to DXF entities.

    Sign convention:
      - Outward expansion (away from DXF reference centroid) -> positive (+e_i)
      - Inward shrinkage (toward DXF reference centroid)    -> negative (-e_i)
    """
    t0 = time.perf_counter()
    pts = np.asarray(measured_pts_mm, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or not dxf_entities:
        return DeviationMapResult(tol_plus_mm=float(tol_plus_mm), tol_minus_mm=float(tol_minus_mm))

    # Uniformly subsample if needed so computation stays < 5ms and UI never blocks
    if max_samples > 0 and len(pts) > max_samples:
        idx = np.linspace(0, len(pts) - 1, int(max_samples), dtype=int)
        pts = pts[idx]

    ref_samples = _dxf_entity_sample_points(dxf_entities)
    dxf_centroid = np.mean(ref_samples, axis=0) if len(ref_samples) > 0 else np.mean(pts, axis=0)

    n = len(pts)
    best_dist = np.full(n, np.inf, dtype=np.float64)
    best_nom = np.zeros((n, 2), dtype=np.float64)
    best_nrm = np.zeros((n, 2), dtype=np.float64)
    best_signed = np.zeros(n, dtype=np.float64)

    # Collect all straight segments from LINE and POLYLINE
    seg_a_list: List[Tuple[float, float]] = []
    seg_b_list: List[Tuple[float, float]] = []
    circles: List[Tuple[float, float, float, float, float, bool]] = []

    for ent in dxf_entities:
        if ent.kind == "line" and len(ent.points) == 2:
            seg_a_list.append(ent.points[0])
            seg_b_list.append(ent.points[1])
        elif _is_arc_entity(ent):
            circles.append((ent.center[0], ent.center[1], ent.radius, ent.start_angle_deg, ent.end_angle_deg, False))
        elif ent.kind == "polyline" and len(ent.points) >= 2:
            m = len(ent.points)
            sc = m if ent.closed else m - 1
            for k in range(sc):
                seg_a_list.append(ent.points[k])
                seg_b_list.append(ent.points[(k + 1) % m])
        elif ent.kind == "circle" and ent.radius > 0:
            circles.append((ent.center[0], ent.center[1], ent.radius, 0.0, 360.0, True))

    # 1. Vectorized projection onto all line segments
    if seg_a_list:
        A = np.asarray(seg_a_list, dtype=np.float64)  # (S, 2)
        B = np.asarray(seg_b_list, dtype=np.float64)  # (S, 2)
        AB = B - A  # (S, 2)
        seg_len2 = np.maximum(np.sum(AB * AB, axis=1), 1e-12)  # (S,)
        seg_len = np.sqrt(seg_len2)
        # Candidate outward normals for each segment: orient away from dxf_centroid
        mid = 0.5 * (A + B)
        nrm = np.stack([-AB[:, 1] / seg_len, AB[:, 0] / seg_len], axis=1)  # (S, 2)
        out_dot = np.sum(nrm * (mid - dxf_centroid[None, :]), axis=1)
        nrm[out_dot < 0] *= -1.0

        # Broadcast: pts (N, 1, 2), A (1, S, 2)
        AP = pts[:, None, :] - A[None, :, :]
        t = np.sum(AP * AB[None, :, :], axis=2) / seg_len2[None, :]
        t = np.clip(t, 0.0, 1.0)
        Q = A[None, :, :] + t[:, :, None] * AB[None, :, :]  # (N, S, 2)
        diff = pts[:, None, :] - Q  # (N, S, 2)
        d = np.hypot(diff[:, :, 0], diff[:, :, 1])  # (N, S)

        min_s = np.argmin(d, axis=1)
        row_idx = np.arange(n)
        d_min = d[row_idx, min_s]
        q_min = Q[row_idx, min_s]
        n_min = nrm[min_s]
        signed = np.sum((pts - q_min) * n_min, axis=1)

        mask = d_min < best_dist
        best_dist[mask] = d_min[mask]
        best_nom[mask] = q_min[mask]
        best_nrm[mask] = n_min[mask]
        best_signed[mask] = signed[mask]

    # 2. Vectorized projection onto circles & arcs
    for cx, cy, rad, a1, a2, is_full in circles:
        dv = pts - np.array([cx, cy], dtype=np.float64)
        r_pt = np.hypot(dv[:, 0], dv[:, 1])
        safe_r = np.maximum(r_pt, 1e-9)
        unit = dv / safe_r[:, None]
        if not is_full:
            ang = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 360.0
            span = (a2 - a1) % 360.0
            rel = (ang - a1) % 360.0
            in_arc = rel <= (span + 1e-6)
            # Clamp out-of-arc angles to nearest endpoint
            dist_to_start = np.minimum(rel, 360.0 - rel)
            dist_to_end = np.minimum(np.abs(rel - span), 360.0 - np.abs(rel - span))
            clamped_ang = np.where(dist_to_start <= dist_to_end, a1, a2)
            clamped_rad = np.radians(clamped_ang)
            clamped_unit = np.stack([np.cos(clamped_rad), np.sin(clamped_rad)], axis=1)
            proj_unit = np.where(in_arc[:, None], unit, clamped_unit)
            q_pt = np.array([cx, cy], dtype=np.float64) + rad * proj_unit
            d_pt = np.hypot(pts[:, 0] - q_pt[:, 0], pts[:, 1] - q_pt[:, 1])
            signed = np.sum((pts - q_pt) * proj_unit, axis=1)
            n_pt = proj_unit
        else:
            q_pt = np.array([cx, cy], dtype=np.float64) + rad * unit
            d_pt = np.abs(r_pt - rad)
            signed = r_pt - rad
            n_pt = unit

        mask = d_pt < best_dist
        best_dist[mask] = d_pt[mask]
        best_nom[mask] = q_pt[mask]
        best_nrm[mask] = n_pt[mask]
        best_signed[mask] = signed[mask]

    tp = float(tol_plus_mm)
    tm = float(tol_minus_mm)
    samples: List[DeviationSample] = []
    for i in range(n):
        if not np.isfinite(best_dist[i]):
            continue
        e = float(best_signed[i])
        st = "NG_PLUS" if e > tp else ("NG_MINUS" if e < tm else "OK")
        samples.append(
            DeviationSample(
                actual_xy=(float(pts[i, 0]), float(pts[i, 1])),
                nominal_xy=(float(best_nom[i, 0]), float(best_nom[i, 1])),
                normal_xy=(float(best_nrm[i, 0]), float(best_nrm[i, 1])),
                signed_error_mm=e,
                signed_error_um=e * 1000.0,
                status=st,
            )
        )

    errs = np.array([s.signed_error_mm for s in samples], dtype=np.float64)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if len(errs) == 0:
        return DeviationMapResult(tol_plus_mm=tp, tol_minus_mm=tm, compute_ms=dt_ms)

    return DeviationMapResult(
        samples=samples,
        max_pos_mm=float(np.max(errs)),
        max_neg_mm=float(np.min(errs)),
        rms_mm=float(np.sqrt(np.mean(errs * errs))),
        profile_error_mm=float(2.0 * np.max(np.abs(errs))),
        tol_plus_mm=tp,
        tol_minus_mm=tm,
        compute_ms=dt_ms,
    )
