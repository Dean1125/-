"""远心镜头像素当量标定模块（支持标准圆、棋盘格及多角度内参畸变标定）。"""

from typing import List, Optional, Tuple
import cv2
import numpy as np


CANDIDATE_GRIDS = [
    (13, 8), (12, 8), (12, 7), (11, 7), (10, 7), (10, 6), (9, 6), (8, 6), (8, 5), (7, 5), (6, 4), (37, 36), (36, 35)
]


def detect_chessboard_corners_fast(
    bgr_image: np.ndarray,
    preferred_grid: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, Tuple[int, int], Optional[np.ndarray]]:
    """
    优先使用 findChessboardCornersSB + 边缘残缺黑格清理与白框防裁切掩膜检测棋盘格内角点，
    再映射回原图做亚像素精修。若传入 preferred_grid 且仅检出更大完整网格，则自动居中截取对应子网格。
    返回 (found, (cols, rows), refined_corners)。
    """
    from .homography_calib import detect_chessboard_robust

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
    grids = [preferred_grid] + [g for g in CANDIDATE_GRIDS if g != preferred_grid] if preferred_grid else CANDIDATE_GRIDS
    for cols, rows in grids:
        found, refined = detect_chessboard_robust(gray, (cols, rows), fast_mode=True)
        if found and refined is not None:
            if preferred_grid is not None and (cols, rows) != preferred_grid:
                p_cols, p_rows = preferred_grid
                if cols >= p_cols and rows >= p_rows:
                    pts = refined.reshape(rows, cols, 2)
                    r0 = (rows - p_rows) // 2
                    c0 = (cols - p_cols) // 2
                    sub = pts[r0 : r0 + p_rows, c0 : c0 + p_cols, :].reshape(-1, 1, 2).astype(np.float32)
                    return True, preferred_grid, sub
            return True, (cols, rows), refined
    return False, (0, 0), None


def calibrate_intrinsics_from_samples(
    corner_samples: List[np.ndarray],
    board_size: Tuple[int, int],
    image_size: Tuple[int, int],
    square_size_mm: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    使用多角度采集到的棋盘格角点序列执行张正友相机内参+畸变标定。
    增加姿态多样性校验，返回 (rms_error_px, camera_matrix, dist_coeffs)。
    """
    if len(corner_samples) < 5:
        raise ValueError(f"至少需要 5 组不同角度的棋盘格样本（当前 {len(corner_samples)} 组）")

    from .homography_calib import CameraCalibrator

    CameraCalibrator._validate_pose_diversity(corner_samples, image_size[0], image_size[1])

    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    obj_points = [objp for _ in corner_samples]
    print(f"[MultiCalib] 开始求解内参矩阵: 样本数={len(corner_samples)}, 网格={cols}x{rows}, 图像={image_size}")
    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, corner_samples, image_size, None, None)

    total_err, total_pts = 0.0, 0
    for obj_p, img_p, rv, tv in zip(obj_points, corner_samples, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj_p, rv, tv, mtx, dist)
        diffs = np.linalg.norm(img_p.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
        total_err += float(np.sum(diffs))
        total_pts += len(diffs)
    mean_err = total_err / max(1, total_pts)

    print(f"[MultiCalib] 标定完成! RMS重投影误差={rms:.4f} px, 平均重投影误差={mean_err:.4f} px")
    print(f"[MultiCalib] 内参矩阵 K:\n{mtx}")
    print(f"[MultiCalib] 畸变系数 D: {dist.ravel()}")
    return float(rms), mtx, dist


def calibrate_pixel_scale_by_chessboard(
    bgr_image: np.ndarray,
    square_size_mm: float,
    fast_live: bool = False,
) -> Tuple[float, str, np.ndarray]:
    """
    【快速像素当量估算】使用单张棋盘格计算 mm/pixel（仅适用于远心镜头或正交平面，不等同于内参/Homography标定）。
    fast_live=True 时跳过耗时的多尺寸完整网格搜索，直接用降采样方格法实现高帧率实时检测标定。
    """
    import time

    t0 = time.perf_counter()
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
    vis = bgr_image.copy() if bgr_image.ndim == 3 else cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    line_thick = max(2, w // 700)
    font_scale = max(0.7, w / 1800.0)
    font_thick = max(2, w // 1000)
    if not fast_live:
        print(f"[ChessboardCalib] 开始标定: 图像尺寸={w}x{h}, 方格边长={square_size_mm} mm")

    ds_scale = min(1.0, 2000.0 / max(w, h))
    small = cv2.resize(gray, (int(w * ds_scale), int(h * ds_scale)), interpolation=cv2.INTER_AREA) if ds_scale < 1.0 else gray
    inv_scale = 1.0 / ds_scale

    if not fast_live:
        from .homography_calib import detect_chessboard_robust

        for cols, rows in CANDIDATE_GRIDS:
            t_step = time.perf_counter()
            found, refined = detect_chessboard_robust(gray, (cols, rows), fast_mode=False)
            dt = (time.perf_counter() - t_step) * 1000.0
            print(f"[ChessboardCalib] 尝试网格 ({cols}x{rows}): found={found}, 耗时={dt:.1f} ms")
            if found and refined is not None:
                pts = refined.reshape(rows, cols, 2)
                dx = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=2)
                dy = np.linalg.norm(pts[1:, :, :] - pts[:-1, :, :], axis=2)
                mean_px = float(np.median(np.concatenate([dx.ravel(), dy.ravel()])))
                if mean_px > 5.0:
                    scale = float(square_size_mm / mean_px)
                    cv2.drawChessboardCorners(vis, (cols, rows), refined, True)
                    banner = f"Grid {cols}x{rows} | Square: {square_size_mm:.3f}mm ({mean_px:.2f}px) | {scale:.5f} mm/px"
                    cv2.putText(vis, banner, (30, int(55 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, (0, 0, 0), font_thick + 4, cv2.LINE_AA)
                    cv2.putText(vis, banner, (30, int(55 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, (0, 230, 0), font_thick, cv2.LINE_AA)
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    print(
                        f"[ChessboardCalib] 成功(角点网格 {cols}x{rows}): 单格={square_size_mm:.3f}mm ({mean_px:.3f} px), "
                        f"像素当量={scale:.6f} mm/px, 总耗时={total_ms:.1f} ms"
                    )
                    return scale, f"角点网格({cols}x{rows}, 单格={square_size_mm:.3f}mm/{mean_px:.2f}px)", vis

    # 2. 回退：铺满视野/裁边/高密度棋盘格 -> 用“相邻黑格中心距 (√2 × 格边长)”标定
    if not fast_live:
        print("[ChessboardCalib] 未匹配完整网格，切换至抗背光泛白【相邻黑格中心距】标定法...")
    sh, sw = small.shape
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    # 局部自适应阈值，避免背光板四周黑色边框干扰全局阈值
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8
    )
    erode_r = 1
    k_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * erode_r + 1, 2 * erode_r + 1))
    separated = cv2.erode(binary, k_erode)
    contours, _ = cv2.findContours(separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    margin = 4
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= margin or y <= margin or x + bw >= sw - margin or y + bh >= sh - margin:
            continue
        area = cv2.contourArea(cnt)
        if area < 40:
            continue
        rect = cv2.minAreaRect(cnt)
        (rcx, rcy), (rw, rh), r_angle = rect
        if min(rw, rh) > 4 and 0.80 <= (min(rw, rh) / max(rw, rh)) <= 1.0:
            if area / float(rw * rh) >= 0.78:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx_full = (M["m10"] / M["m00"]) * inv_scale
                    cy_full = (M["m01"] / M["m00"]) * inv_scale
                    full_w = (rw + 2 * erode_r) * inv_scale
                    full_h = (rh + 2 * erode_r) * inv_scale
                    expanded_rect = ((cx_full, cy_full), (full_w, full_h), r_angle)
                    candidates.append((area, cx_full, cy_full, np.intp(cv2.boxPoints(expanded_rect))))

    if len(candidates) < 4:
        if not fast_live:
            print(f"[ChessboardCalib] 失败: 仅找到 {len(candidates)} 个完整方格")
        raise ValueError("未能识别到足够的完整棋盘格方格，请调整曝光或对焦后重试")

    # 按中位面积过滤掉标定板旁边的字母/小logo（如 Caliboptics 的 "o"）和杂点
    med_area = float(np.median([c[0] for c in candidates]))
    filtered = [c for c in candidates if 0.55 * med_area <= c[0] <= 1.60 * med_area]
    if len(filtered) >= 4:
        candidates = filtered

    centers = [(c[1], c[2]) for c in candidates]
    valid_boxes = [(c[1], c[2], c[3]) for c in candidates]

    pts_arr = np.asarray(centers, dtype=np.float64)
    diff = pts_arr[:, None, :] - pts_arr[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dist_mat, np.inf)
    nn_idx = np.argmin(dist_mat, axis=1)
    nn_dists = dist_mat[np.arange(len(pts_arr)), nn_idx]

    # 取第 25 百分位作为基准对角间距，过滤掉偶发缺失对角邻居而跳到 2*S 的距离
    q25 = float(np.percentile(nn_dists, 25))
    inlier_mask = (nn_dists >= 0.85 * q25) & (nn_dists <= 1.15 * q25)
    diag_px = float(np.median(nn_dists[inlier_mask])) if np.any(inlier_mask) else float(np.median(nn_dists))
    pitch_px = diag_px / np.sqrt(2.0)

    for idx, (rcx, rcy, box) in enumerate(valid_boxes, start=1):
        cv2.drawContours(vis, [box], 0, (0, 220, 0), line_thick, cv2.LINE_AA)
        j = int(nn_idx[idx - 1])
        if inlier_mask[idx - 1]:
            p1 = (int(rcx), int(rcy))
            p2 = (int(pts_arr[j, 0]), int(pts_arr[j, 1]))
            cv2.line(vis, p1, p2, (255, 220, 0), max(1, line_thick // 2), cv2.LINE_AA)
        cv2.circle(vis, (int(rcx), int(rcy)), max(4, line_thick * 2), (0, 255, 255), -1)

    scale = float(square_size_mm / pitch_px)
    banner = f"Squares: {len(valid_boxes)} | Square: {square_size_mm:.3f}mm ({pitch_px:.2f}px) | {scale:.5f} mm/px"
    cv2.putText(vis, banner, (30, int(55 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, (0, 0, 0), font_thick + 4, cv2.LINE_AA)
    cv2.putText(vis, banner, (30, int(55 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, (0, 230, 0), font_thick, cv2.LINE_AA)

    if not fast_live:
        total_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[ChessboardCalib] 成功(黑格中心距法): 有效黑格={len(valid_boxes)} 个, 单格={square_size_mm:.3f}mm ({pitch_px:.3f} px), "
            f"对角中心距={diag_px:.3f} px, 像素当量={scale:.6f} mm/px, 总耗时={total_ms:.1f} ms"
        )
    return scale, f"中心距标定({len(valid_boxes)}格, 单格={square_size_mm:.3f}mm / {pitch_px:.2f}px)", vis


def calibrate_pixel_scale_by_circle(
    bgr_image: np.ndarray,
    known_diameter_mm: float,
    dark_object: bool = True,
) -> float:
    """使用已知直径的标准圆规/玻璃标定片计算像素当量 (mm/pixel)。"""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    flag = cv2.THRESH_BINARY_INV if dark_object else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, flag | cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("未检测到标准标定圆，请检查光源或阈值")

    largest = max(contours, key=cv2.contourArea)
    pts = largest.reshape(-1, 2).astype(np.float64)
    _, _, radius_px = fit_circle_algebric(pts)
    if radius_px <= 0:
        raise RuntimeError("标定圆拟合半径无效")
    return float(known_diameter_mm / (2.0 * radius_px))


def fit_circle_algebric(points: np.ndarray) -> tuple:
    """最小二乘圆拟合，返回 (cx, cy, radius)。"""
    x = points[:, 0]
    y = points[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x ** 2 + y ** 2)
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = -c[0] / 2.0
    cy = -c[1] / 2.0
    radius = np.sqrt(max(0.0, cx ** 2 + cy ** 2 - c[2]))
    return float(cx), float(cy), float(radius)


def _build_camera_aligned_2d_lut_calib(
    img_pts: np.ndarray,
    board_mm_pts: np.ndarray,
    img_w: int,
    img_h: int,
    rows: int,
    cols: int,
    square_size_mm: float,
    camera_source: str = "HikMVSCamera",
    camera_model: str = "",
    camera_serial: str = "",
    outer_offset_um: float = 0.0,
    inner_offset_um: float = 0.0,
):
    """
    由刚体玻璃标定板格点对应关系 (img_pts <-> board_mm_pts) 构建保持相机正立朝向的全视野 2D 残差 LUT CalibrationData：
    1) 用正交 Procrustes (纯刚体旋转/镜像 + 平移，不缩放不剪切) 将标定板真值坐标对齐至相机坐标轴方向，
       100% 严格保持任意两点间欧氏物理距离不变；
    2) 以各向同性平均当量 H = diag(scale, scale, 1) 为线性基，拟合高斯 RBF 二维畸变残差网格 (lut_dx_mm, lut_dy_mm)。
    """
    from datetime import datetime
    from .homography_calib import CalibrationData, CameraCalibrator

    P = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    B = np.asarray(board_mm_pts, dtype=np.float64).reshape(-1, 2)
    p_mean = np.mean(P, axis=0)
    b_mean = np.mean(B, axis=0)
    Pc = P - p_mean[None, :]
    Bc = B - b_mean[None, :]

    # Exact RMS metric scale
    p_rms = float(np.sqrt(np.mean(np.sum(Pc ** 2, axis=1))))
    b_rms = float(np.sqrt(np.mean(np.sum(Bc ** 2, axis=1))))
    scale = float(b_rms / max(p_rms, 1e-9))

    # Orthogonal Procrustes alignment B -> camera-oriented frame (det(R_orth) = +-1, exact rigid isometry!)
    u_svd, _, vt_svd = np.linalg.svd(Bc.T @ Pc, full_matrices=False)
    R_orth = vt_svd.T @ u_svd.T  # maps Bc -> camera frame without altering any pairwise distance
    W_true = (Bc @ R_orth.T) + (scale * p_mean)[None, :]
    W_base = scale * P
    residuals_mm = W_true - W_base

    raw_rms_um = float(np.sqrt(np.mean(np.sum(residuals_mm ** 2, axis=1))) * 1000.0)
    lut_dx, lut_dy, post_rms_um = CameraCalibrator.fit_residual_lut_2d(P, residuals_mm, img_w, img_h)

    H = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K = np.eye(3, dtype=np.float64)
    K[0, 2], K[1, 2] = img_w * 0.5, img_h * 0.5
    D = np.zeros((1, 5), dtype=np.float64)

    return CalibrationData(
        camera_matrix=K,
        dist_coeffs=D,
        homography=H,
        image_width=int(img_w),
        image_height=int(img_h),
        chessboard_rows=int(rows),
        chessboard_cols=int(cols),
        square_size_mm=float(square_size_mm),
        mean_reprojection_error_px=float(post_rms_um / max(scale * 1000.0, 1e-6)),
        rms_reprojection_error_px=float(raw_rms_um / max(scale * 1000.0, 1e-6)),
        homography_reprojection_error_mm=float(post_rms_um / 1000.0),
        per_image_errors_px=[float(post_rms_um / max(scale * 1000.0, 1e-6))],
        valid_image_count=1,
        calibration_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        version="1.1.0",
        camera_source=camera_source,
        camera_model=camera_model,
        camera_serial=camera_serial,
        lens_model="telecentric_2d_lut",
        mm_per_pixel=scale,
        lut_dx_mm=lut_dx,
        lut_dy_mm=lut_dy,
        lut_residual_rms_um=post_rms_um,
        outer_offset_um=float(outer_offset_um),
        inner_offset_um=float(inner_offset_um),
        is_valid=True,
        notes=f"2D_LUT nodes={len(P)}, raw_rms={raw_rms_um:.2f}um -> lut_rms={post_rms_um:.2f}um",
    )


def calibrate_2d_lut_by_chessboard(
    bgr_image: np.ndarray,
    square_size_mm: float,
    camera_source: str = "HikMVSCamera",
    camera_model: str = "",
    camera_serial: str = "",
    outer_offset_um: float = 0.0,
    inner_offset_um: float = 0.0,
) -> Tuple[float, str, np.ndarray, Optional[object]]:
    """
    单帧全视野 2D 畸变残差网格标定（兼容完整内角点子网格与满屏裁切高密棋盘格黑格拓扑晶格）：
    - 若能检出完整内角点子网格 (>=12 角点)，直接构建角点二维残差 LUT；
    - 若高倍/大板裁切无法检出矩形内角点网格，则对所有完整黑格做灰度反转亚像素重心定位 + 正交对角晶格 BFS 拓扑编号，
      同样构建精确二维畸变残差 LUT！
    返回 (scale_mm_per_px, desc, vis_bgr, Optional[CalibrationData])。
    """
    from collections import deque
    from .homography_calib import detect_chessboard_robust

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
    h, w = gray.shape[:2]

    # Path 1: Exact inner-corner chessboard sub-grid
    for cols, rows in CANDIDATE_GRIDS:
        found, refined = detect_chessboard_robust(gray, (cols, rows), fast_mode=False)
        if found and refined is not None and cols * rows >= 12:
            img_pts = refined.reshape(-1, 2).astype(np.float64)
            board_pts = np.zeros((rows * cols, 2), dtype=np.float64)
            board_pts[:, :] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)
            calib = _build_camera_aligned_2d_lut_calib(
                img_pts, board_pts, w, h, rows, cols, square_size_mm,
                camera_source=camera_source, camera_model=camera_model, camera_serial=camera_serial,
                outer_offset_um=outer_offset_um, inner_offset_um=inner_offset_um,
            )
            scale, desc0, vis = calibrate_pixel_scale_by_chessboard(bgr_image, square_size_mm=square_size_mm)
            desc = f"{desc0} + 2D网格LUT({cols*rows}点, 残差{calib.lut_residual_rms_um:.2f}µm)"
            return float(calib.mm_per_pixel or scale), desc, vis, calib

    # Path 2: Clipped / full-FOV chessboard -> subpixel black-square centers + 2D diagonal lattice BFS indexing
    scale, desc0, vis = calibrate_pixel_scale_by_chessboard(bgr_image, square_size_mm=square_size_mm)
    ds_scale = min(1.0, 2000.0 / max(w, h))
    small = cv2.resize(gray, (int(w * ds_scale), int(h * ds_scale)), interpolation=cv2.INTER_AREA) if ds_scale < 1.0 else gray
    inv_scale = 1.0 / ds_scale
    sh, sw = small.shape
    binary = cv2.adaptiveThreshold(
        cv2.GaussianBlur(small, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8
    )
    separated = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_cands = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 4 or y <= 4 or x + bw >= sw - 4 or y + bh >= sh - 4:
            continue
        area = cv2.contourArea(cnt)
        if area < 40:
            continue
        (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(cnt)
        if min(rw, rh) > 4 and 0.80 <= (min(rw, rh) / max(rw, rh)) <= 1.0 and area / float(rw * rh) >= 0.78:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx_f = (M["m10"] / M["m00"]) * inv_scale
                cy_f = (M["m01"] / M["m00"]) * inv_scale
                raw_cands.append((area, cx_f, cy_f, max(rw, rh) * inv_scale))

    if len(raw_cands) < 12:
        return scale, desc0, vis, None

    med_a = float(np.median([c[0] for c in raw_cands]))
    cands = [c for c in raw_cands if 0.55 * med_a <= c[0] <= 1.60 * med_a]
    if len(cands) < 12:
        return scale, desc0, vis, None

    # Refine each black square center directly on full-res gray via darkness-weighted subpixel centroid
    refined_centers = []
    for _, cx_0, cy_0, side_est in cands:
        half_r = max(4, int(round(side_est * 0.42)))
        x0, x1 = max(0, int(round(cx_0)) - half_r), min(w, int(round(cx_0)) + half_r + 1)
        y0, y1 = max(0, int(round(cy_0)) - half_r), min(h, int(round(cy_0)) + half_r + 1)
        patch = gray[y0:y1, x0:x1].astype(np.float64)
        hi = float(np.percentile(patch, 85))
        lo = float(np.percentile(patch, 15))
        if hi - lo > 25.0:
            thr_p = 0.5 * (hi + lo)
            w_dark = np.maximum(0.0, thr_p - patch)
            w_sum = float(np.sum(w_dark))
            if w_sum > 1e-3:
                yy_p, xx_p = np.mgrid[y0:y1, x0:x1].astype(np.float64)
                cx_0 = float(np.sum(w_dark * xx_p) / w_sum)
                cy_0 = float(np.sum(w_dark * yy_p) / w_sum)
        refined_centers.append([cx_0, cy_0])

    pts_arr = np.array(refined_centers, dtype=np.float64)
    diff = pts_arr[:, None, :] - pts_arr[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dmat, np.inf)
    nn_d = np.min(dmat, axis=1)
    d_diag = float(np.median(nn_d))
    if d_diag < 8.0:
        return scale, desc0, vis, None

    # Estimate orthogonal 90-deg periodic lattice orientation from nearest-neighbor vectors
    pair_i, pair_j = np.where((dmat >= 0.84 * d_diag) & (dmat <= 1.16 * d_diag))
    if len(pair_i) < 12:
        return scale, desc0, vis, None
    vecs = pts_arr[pair_j] - pts_arr[pair_i]
    ang4 = 4.0 * np.arctan2(vecs[:, 1], vecs[:, 0])
    theta0 = 0.25 * float(np.arctan2(np.mean(np.sin(ang4)), np.mean(np.cos(ang4))))
    e1 = np.array([np.cos(theta0), np.sin(theta0)], dtype=np.float64) * d_diag
    e2 = np.array([-np.sin(theta0), np.cos(theta0)], dtype=np.float64) * d_diag

    # BFS propagate integer lattice coordinates (i, j) starting from square closest to image center
    seed_idx = int(np.argmin(np.hypot(pts_arr[:, 0] - w * 0.5, pts_arr[:, 1] - h * 0.5)))
    lattice_ij = {seed_idx: (0, 0)}
    q = deque([seed_idx])
    tol_px = 0.20 * d_diag
    steps_ij = [(1, 0, e1), (-1, 0, -e1), (0, 1, e2), (0, -1, -e2)]
    while q:
        cur = q.popleft()
        ci, cj = lattice_ij[cur]
        p_cur = pts_arr[cur]
        for di, dj, step_vec in steps_ij:
            pred = p_cur + step_vec
            dists = np.hypot(pts_arr[:, 0] - pred[0], pts_arr[:, 1] - pred[1])
            best_n = int(np.argmin(dists))
            if dists[best_n] <= tol_px and best_n not in lattice_ij:
                lattice_ij[best_n] = (ci + di, cj + dj)
                q.append(best_n)

    if len(lattice_ij) < 12:
        return scale, desc0, vis, None

    idx_list = sorted(lattice_ij.keys())
    img_valid = pts_arr[idx_list]
    diag_mm = float(square_size_mm) * np.sqrt(2.0)
    board_valid = np.array([[lattice_ij[k][0] * diag_mm, lattice_ij[k][1] * diag_mm] for k in idx_list], dtype=np.float64)

    span_i = max(lattice_ij[k][0] for k in idx_list) - min(lattice_ij[k][0] for k in idx_list) + 1
    span_j = max(lattice_ij[k][1] for k in idx_list) - min(lattice_ij[k][1] for k in idx_list) + 1
    calib = _build_camera_aligned_2d_lut_calib(
        img_valid, board_valid, w, h, span_j, span_i, square_size_mm,
        camera_source=camera_source, camera_model=camera_model, camera_serial=camera_serial,
        outer_offset_um=outer_offset_um, inner_offset_um=inner_offset_um,
    )
    desc = f"{desc0} + 2D网格LUT({len(idx_list)}格, 残差{calib.lut_residual_rms_um:.2f}µm)"
    return float(calib.mm_per_pixel or scale), desc, vis, calib
