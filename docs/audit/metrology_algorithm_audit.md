# Vispec Workstation v1.0 — 精密测量算法与标定系统审计报告

> **审计原则**：精密计量优先；严禁在未证明数学等价前建议替换核心算法；严格区分算法拟合误差、重投影误差、重复性误差、系统偏差与最终测量准确度。

---

## 1. 标定系统与坐标转换审计

### 1.1 当前标定体系盘点
项目实际包含两类标定实现，分别位于：
- `flash_measure/calibration/homography_calib.py`：`CalibrationData` 与 `CameraCalibrator`（张正友内参 `K` + 畸变 `D` + 平面单应性矩阵 `H`）。
- `flash_measure/calibration/telecentric_calib.py`：快速单张棋盘格 `mm/px`（含降采样方格中心距回退法）、标准圆 `mm/px`、`detect_chessboard_corners_fast`、`calibrate_intrinsics_from_samples`。

### 1.2 标定与坐标转换发现的问题

#### [CAL-01] `CalibrationData.matches_camera()` 对空序列号/型号默认放行
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/calibration/homography_calib.py:47-52`、`data/calibration_example.json:72-73`
- **代码证据**：
  ```python
  def matches_camera(self, model: str = "", serial: str = "") -> bool:
      if self.camera_serial and serial and self.camera_serial != serial:
          return False
      if self.camera_model and model and self.camera_model != model:
          return False
      return True
  ```
- **问题分析**：当标定文件中 `camera_serial == ""`（例如示例文件 `calibration_example.json`）时，无论当前连接哪台实体相机，`matches_camera()` 均返回 `True`，可能把虚拟相机或其他设备的标定参数误用于当前实机。
- **整改建议**：当在线设备存在 `serial` 而标定文件缺失 `camera_serial` 时，应返回“未绑定设备（需人工确认）”而非静默放行；同时在 `CalibrationData` 中补充记录 `roi_offset_x/y`、`binning`、`lens_info` 与标定算法版本。
- **验证方法**：单元测试验证空 `camera_serial` 的标定文件加载到实机 `SN=00G94152801` 时触发拦截或告警。

#### [CAL-02] `MetrologyEngine` 关闭去畸变时仍向 Homography 传入 `already_undistorted=True`
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/engine/metrology_engine.py:85-87, 140, 169`
- **代码证据**：`if self.config.use_undistort:` 为 `False` 时跳过 `undistort_image`，但后续 `_fit_hole_subpixel_world`（140 行）与 `_measure_rect`（169 行）仍硬编码 `already_undistorted=True`，直接对畸变图像像素应用基于去畸变点求得的 `H`。
- **影响范围**：在镜头存在径向/切向畸变且关闭整图去畸变时，边缘区域产生系统性物理尺寸误差。
- **整改建议**：将 `already_undistorted=self.config.use_undistort` 动态传入 `pixels_to_world_batch()`。
- **验证方法**：对比 `use_undistort=True` 与 `use_undistort=False` 在同一畸变虚拟图上的测量误差，两者应趋于一致。

#### [CAL-03] 标定与分析入口对非 `uint8` 图像硬编码按 12-bit (`4095.0`) 缩放
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/calibration/homography_calib.py:166-167`、`flash_measure/engine/flash_analyzer.py:433-434`
- **代码证据**：`if gray.dtype != np.uint8: gray = np.clip((gray.astype(np.float32) / 4095.0) * 255.0, 0, 255).astype(np.uint8)`。
- **问题分析**：若相机输出 `Mono10`（最大值 `1023`），画面被压暗至 1/4 亮度；若为 `Mono16`（`65535`），图像大部分过曝截断为 255。
- **整改建议**：依据 `CameraFrame.pixel_format` 的实际位深缩放，或保留位深元数据传递。

#### [CAL-04] 远心快速标定回退法在降采样图上直接计算质心且无空间均匀性检核
- **风险等级**：`P2`（已确认问题 / 待实机验证）
- **相关文件**：`flash_measure/calibration/telecentric_calib.py:136-195, 219-252`
- **代码证据**：
  1. `calibrate_pixel_scale_by_chessboard()` 的回退“相邻黑格中心距法”在最大 `2000 px` 降采样图上二值化 + `erode(3x3)` 后算矩质心再乘以 `inv_scale`（20MP 下 `inv_scale = 2.736`），未在全分辨率上做亚像素精修，也未统计视野中心与四角的格距差异（无法识别非远心镜头的透视梯形畸变）。
  2. `calibrate_pixel_scale_by_circle()` 使用整像素轮廓点 + 代数圆拟合，无亚像素精修与圆度/残差校验。
- **整改建议**：保留快速估算定位，但明确标注其“仅作初估/远心参考”，输出中心与边缘格距偏差作为质量指标；正式精密测量应优先使用多角度内参 + 平面 Homography 标定。

#### [CAL-05] 调取 Recipe 配方时直接无条件将 `_calibration_verified` 置为 `True`
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:2221-2229`
- **代码证据**：`_load_recipe()` 读取 JSON 中的 `mm_per_pixel` 后直接执行 `self._calibration_verified = True`，绕过了分辨率与相机身份一致性校验。
- **整改建议**：Recipe 仅保存工件名称、特征与公差规范，禁止覆盖或伪造物理标定状态。

---

## 2. 图像预处理、亚像素边缘与几何拟合审计

### 2.1 预处理对边缘位置的潜在偏移分析
- **形态学开闭运算**（`flash_analyzer.py:452-455`）：`MORPH_CLOSE` + `MORPH_OPEN`（核上限 `7×7`）仅用于生成**初始轮廓 `contours`**，后续圆/矩形/六角螺母的法线亚像素定位 `refine_edge_points_subpixel` 读取的是未形态学滤波的原始灰度 `gray`（`flash_analyzer.py:443`），这一点设计正确，避免了形态学对亚像素边缘的系统性偏移。
- **需要注意的例外**：
  1. 对**异形件、多边形、面积与周长**（`flash_analyzer.py:617-644`），未经过亚像素法线精修，直接使用二值化+形态学后的轮廓点计算 `phys_area`、`phys_peri`、`short_px`/`long_px`，会受到阈值与形态学核大小影响。
  2. **跨亮度背景去划痕**（`vispec_worker.py:89-115`）：`mask_bg = (diff <= tol) & (gray >= fg_floor)` 中 `fg_floor = max(40, int(round(cur_level * 0.42)))`——**潜在风险**：若工件边缘半过渡带灰度恰好位于 `[fg_floor, cur_level]` 且空载背景同位置恰好存在一条灰度相近的划痕，该局部边缘点的亚像素过渡斜坡可能被置平为 `bg_clean_val`，引入局部亚像素偏移。建议将该现象列为**待实机验证项**，并在正式高精度计量时尽量在干净区域或通过光学对焦解决划痕。

### 2.2 亚像素边缘定位审计（`subpixel_edge.py`）

#### [ALG-01] `_bilinear_sample` 边界钳位可能引入边缘假梯度
- **风险等级**：`P2`（潜在风险）
- **相关文件**：`flash_measure/engine/subpixel_edge.py:112-129, 148-158`
- **代码证据**：`x = np.clip(xs, 0.0, w - 1.001)` 对超出图像范围的法线采样点进行边界钳位而非标记无效；当零件非常接近图像边界（距边 `< half_window_px`）时，采样剖面一侧变为平直常值，可能导致梯度重心偏斜。
- **调用方同步检查**：经核查，`refine_edge_points_subpixel` 返回 `(refined[valid], valid)`，其所有调用方（`flash_analyzer.py:242, 278, 331, 394`、`metrology_engine.py:136, 164`）均只消费过滤后的 `refined_uv`，未与其他未过滤数组按索引混用，**当前审计范围内未发现调用方 `valid` 掩码错位 bug**。

### 2.3 几何拟合与尺寸计算审计

#### [ALG-02] 六角螺母 `_measure_hex_s_e()` 中 RANSAC 阈值与回退值存在像素/毫米单位混用
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/engine/flash_analyzer.py:403, 424`
- **代码证据**：
  1. 第 403 行：`edge_lines_phys.append(fit_line_ransac(ep, iterations=100, threshold=max(0.03, L * 0.005)))` —— `ep` 已通过 `_to_physical_points` 转为 **mm** 坐标，而 `L` 是像素边长（20MP 下 `L ≈ 1000 px`，`L * 0.005 = 5.0`），等于把 RANSAC 内点容差设成了 **±5.0 mm**，导致离群点剔除基本失效！
  2. 第 424 行：`s_final = float(np.median(s_vals)) if s_vals else fallback_short` —— 当 `s_vals` 为空回退时，`fallback_short` 是**像素值**而未乘以比例尺，直接以 `mm` 单位输出！
- **整改建议**：第 403 行阈值改为基于物理边长 `L_phys = np.hypot(*(verts_phys[(k+1)%6] - verts_phys[k]))` 的比例；第 424 行回退返回 `None` 触发 `ERROR`（或明确换算且标注回退状态）。
- **验证方法**：构建 20MP 含毛刺/缺口的六角螺母测试图，验证修改前后 RANSAC 内点率与对边宽 `S` 误差。

#### [ALG-03] `fit_circle_ransac()` 在内点不足时静默退化且缺乏异常值/残差保护
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/engine/geometry.py:100-130`
- **代码证据**：第 126 行 `inlier_pts = pts[best_inliers] if best_count >= 3 else pts`——即使 RANSAC 250 次迭代未能找到任何 >=3 点的有效圆模型，仍静默回退用全部脏点做代数+几何拟合；且第 86-97 行 `_fit_circle_geometric` 为无阻尼 Gauss-Newton，在近直线/极小圆弧点集上可能发散到超大半径。
- **注意**：`FlashAnalyzer._fit_circle_full()`（`flash_analyzer.py:294-297`）已额外增加了 12 扇区角度覆盖检查（`occupied_bins >= 4`，约 >= 90°~120°）与残差上限（`rms < 0.15 * radius`），降低了风险；但 `MetrologyEngine` 直接调用 `fit_circle_ransac()` 并未检查圆弧覆盖角与发散半径。

#### [ALG-04] 几何公差（同心度/平行度/垂直度）的数学定义与 ISO/ASME GD&T 存在差异
- **风险等级**：`P2`（已确认问题 — 定义透明性）
- **相关文件**：`flash_measure/engine/geometry.py:141-156`、`flash_measure/engine/flash_analyzer.py:570`
- **代码证据**：
  1. `concentricity_mm()` 返回 `2.0 * hypot(c1.cx - c2.cx, c1.cy - c2.cy)`，这是二维拟合圆心偏移的直径公差带（2D 同轴/圆心偏心距 ×2），而非 ISO 1101 / ASME Y14.5 严格定义的中位点同心度；且 `flash_analyzer.py:570` 直接计算 `2.0 * hypot(...)`，并在界面直接标为“同心度”。
  2. `line_parallelism_mm` 与 `line_perpendicularity_mm`（`geometry.py:141-148`）使用的是**全部原始采样点**（含未剔除离群点）的最大最小投影差，未仅限 RANSAC 内点，且易受边缘毛刺影响。
- **整改建议**：在 UI 与报表中明确标注定义（例如 `同心度(2×圆心距)`），并将平行度/垂直度计算限定在已剔除离群点的内点集上。

#### [ALG-05] 多孔命名稳定性不足
- **风险等级**：`P2`（已确认问题）
- **相关文件**：`flash_measure/engine/flash_analyzer.py:531-555`、`flash_measure/engine/metrology_engine.py:197-198, 233-234`
- **代码证据**：`FlashAnalyzer` 按轮廓树遍历顺序命名 `孔1/孔2...`（工件旋转后顺序可能变化）；`MetrologyEngine` 按直径排序命名（等径孔或 NG 孔缩径时会发生孔号互换）。
- **整改建议**：引入基于工件主轴局部坐标系（质心 + 主方向 / 定位特征角）的空间排序编号方案。

---

## 3. 公差管理与 OK/NG 判定审计

#### [TOL-01] `ToleranceEvaluator` 对未配置公差的特征自动以实测值伪造标准值并判 `OK`
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/engine/tolerance.py:95-97`
- **代码证据**：`spec = self.specs.get(feature_name) or ToleranceSpecExt(feature_name, physical_value if physical_value is not None else 0.0, 0.15, -0.15)`。
- **影响范围**：任何拼写错或未配置的特征名都会无条件输出 `status=OK, deviation=0.0`，严重违背工业计量安全原则。

#### [TOL-02] `FlashAnalyzer._eval_item()` 在 `MEASURED` 状态设置 `is_ok=True`，且主窗口把 `MEASURED` 计入 `累计OK`
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/engine/flash_analyzer.py:166-171`、`flash_measure/ui/main_window.py:1591-1592`
- **代码证据**：
  - `flash_analyzer.py:169`：`status="MEASURED"` 时 `is_ok=True`；
  - `main_window.py:1591-1592`：`elif any(r.status in ("OK", "MEASURED") for r in results): self._cum_ok += 1`。
- **影响范围**：关闭公差判定或仅测出未判定的零件，在累计统计中被算作“合格品 OK”，污染良率数据。
- **整改建议**：`MEASURED` 应单独计入 `已测未判` 计数，不得混入 `OK` 良率；且需新增 `INVALID` 与 `CANCELLED` 明确状态。

---

## 4. 测量准确度、计量溯源与不确定度专项分析

当前从像素到物理尺寸的主链路：
`原始灰度 -> [可选去畸变 remap] -> [可选背景去划痕] -> 高斯+Otsu/手动阈值+形态学 -> 初始轮廓 -> 法线双线性亚像素精修 -> Homography / mm_per_pixel 物理映射 -> RANSAC 最小二乘几何拟合 -> 尺寸与公差判定`。

**必须严格区分的计量概念（现状评估）**：
1. **算法拟合残差（`rms_residual`）**：当前仅保存了直线/圆的局部拟合残差（`fit_residual`），它只反映轮廓点偏离理想几何的程度，**不等于测量准确度**。
2. **标定重投影误差（`mean/rms_reprojection_error_px`）**：示例标定（虚拟相机）为 `0.0886 px / 0.0959 px`，仅反映棋盘格角点与投影模型一致性；当前实机 `MV-CE200-10GM` **尚未保存有效的 `data/calibration.json`**（当前仅使用缓存估算当量 `0.00376 mm/px`）。
3. **重复性误差（Type A 不确定度）**：源码尚无 GR&R / 连续 N 次静止与重放重复性统计模块。
4. **系统偏差与最终准确度（需实机+标准件验证）**：以下因素无法通过源码审计得出结论，必须使用有溯源证书的玻璃标准线纹尺/标准量块/标准环规在真实海康相机下实测：
   - 镜头远心度误差与零件高度变化引起的倍率漂移；
   - 背光准直度、曝光过曝/欠曝引起的光学边缘衍射偏移；
   - 视野中心与四角（9 点位）及 0°/45°/90°/135° 不同摆放角度下的示值误差；
   - 环境温度漂移对镜头与工作台的影响。

**明确声明**：在完成实机 `data/calibration.json` 正式标定与可溯源标准件 9 点位重复性实测前，**不存在任何证据支持宣称实机已达到 0.05 mm 或某微米级测量准确度**。
