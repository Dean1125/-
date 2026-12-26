# Vispec Workstation v1.0 — 双测量管线专项审计报告

> **审计范围**：追踪 `FrameProcessor` / `FlashAnalyzer` / `NGDimensionAnalyzer` / `CameraGrabThread` 与 `MeasurementWorker` / `MetrologyEngine` / `tolerance.py` 在全项目的真实调用关系、算法异同与职责边界。

---

## 1. 两套测量管线的真实调用关系（源码实证）

通过全项目源码调用追踪（覆盖全部 37 个 `.py` 文件），两套管线的真实存在与调用情况如下：

| 维度 | 管线 A：Vispec 生产主线（Active） | 管线 B：MetrologyEngine 独立管线（Orphaned / Test-Only） |
|---|---|---|
| **核心组件** | `CameraGrabThread` + `FrameProcessor` (`vispec_worker.py`) -> `FlashAnalyzer` (`flash_analyzer.py`) + `NGDimensionAnalyzer` + `YOLODefectInspector` | `MeasurementWorker` (`measurement_worker.py`) -> `MetrologyEngine` (`metrology_engine.py`) -> `ToleranceEvaluator` (`tolerance.py`) |
| **创建者** | `FlashMeasureWindow.__init__` (`main_window.py:366, 1383`) | `MeasurementWorker`：**无任何调用者**；`MetrologyEngine`：仅在 `tests/self_test.py:38` 实例化 |
| **主窗口接入状态** | **完全接入**（承担实时预览、一键闪测、软触发单次、逐件连续检测全部入口） | **未接入**（`main_window.py` 与 `app.py` 均未导入） |
| **是否同时处理同一帧** | 否（两套管线未并发运行） | 否（仅在离线自检脚本中独立运行） |
| **实时预览入口** | `CameraGrabThread.run()` (`vispec_worker.py:418`) | 无 |
| **正式测量入口** | ① 在线软触发/逐件：`CameraGrabThread.run()` (`vispec_worker.py:395`)<br>② 离线软触发：`main_window.py:1549`<br>③ 一键闪测/切参数重算：`main_window.py:1993` | 仅 `tests/self_test.py:72` 离线脚本验证 |

---

## 2. 两套管线的核心差异对比（标定、坐标、算法、公差与结果模型）

| 对比项 | 管线 A：`FlashAnalyzer`（主界面实际运行） | 管线 B：`MetrologyEngine`（仅自检脚本运行） | 风险评估 |
|---|---|---|---|
| **多工件支持** | 支持多工件自动定位、排序与编号（`flash_analyzer.py:494-696`） | **仅测面积最大的单个外轮廓**（`metrology_engine.py:100-107`） | 管线 B 无法直接替代主界面多工件闪测 |
| **支持形状** | 圆形、圆环、多孔圆盘、六角螺母、矩形、正方形、多边形、腰形、异形件 + 棋盘格误入拦截 + 划痕过滤 | 仅硬编码 `rect_stamping`（3孔矩形冲压件）与 `flange_connector`（4孔法兰盘）两种虚拟零件模板 | 管线 B 强耦合虚拟零件孔数 |
| **标定与坐标规则** | 支持三级回退：`homography_world` -> `undistorted_scale` / `pixel_scale` -> `pixel_uncalibrated`（`flash_analyzer.py:114-124`） | **强制要求**有效 `CalibrationData` + `H`，否则返回 `CALIBRATION_REQUIRED`（`metrology_engine.py:76-80`） | 口径不同；管线 A 允许单像素当量，管线 B 不支持远心纯当量 |
| **去畸变行为** | `FrameProcessor` 预去畸变传 `did_undistort`；若未去畸变则在 `analyze()` 内按需去畸变 | `use_undistort=True` 时对 `gray_u8` 和 `gray_f` **重复去畸变两次**；`use_undistort=False` 时却错误硬编码 `already_undistorted=True`（`metrology_engine.py:140, 169`） | **P0 缺陷**（管线 B 关闭去畸变时 Homography 映射失真） |
| **孔位命名规则** | 按内孔遍历顺序编号 `孔1/孔2...`（未按空间坐标稳定排序） | **按圆孔直径从小到大排序**并硬编码映射 `h3/h1/h2` 与 `m2/m1/m3/in`（`metrology_engine.py:197-198, 233-234`） | **P1 风险**（同径或超差孔会导致孔位编号互换） |
| **公差判定模型** | `ToleranceSpec` + `MeasureItemResult`；区分 `OK / NG / MEASURED / ERROR / CALIBRATION_REQUIRED / CALIBRATION_BOARD_DETECTED` | `ToleranceSpecExt` + `FeatureResult` + `MeasurementRecord`；缺少 `MEASURED`，且缺失配置时自动以实测值伪造标准值并判 `OK`（`tolerance.py:95-97`） | **P0 缺陷**（管线 B 未配置公差会假判 OK） |
| **队列与丢帧策略** | `CameraGrabThread` 预览丢旧帧、逐件 FIFO 有界队列（满时发 `queue_full_warning`） | `MeasurementWorker.submit_frame()` 队列满时**静默丢弃最旧帧**（`measurement_worker.py:54-62`） | `MeasurementWorker` 不可直接用于正式逐件检测 |

---

## 3. 发现的具体问题

### [PIPE-01] 自检脚本验证的引擎与主界面实际运行的引擎不一致
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`tests/self_test.py:18, 38`、`flash_measure/ui/main_window.py:366`
- **代码证据**：`tests/self_test.py` 评测的是 `MetrologyEngine`，而操作员在 Vispec 界面上实际执行的是 `FlashAnalyzer`。虽然 `tests/test_metrology_v1.py` 对 `FlashAnalyzer` 做了部分测试，但端到端 30 组多角度精度报告（`data/reports/v1_test_report.json` / `self_test`）并未覆盖主界面真正执行的 `FlashAnalyzer` 管线。
- **影响范围**：可能产生“自检报告精度达标，但现场主软件算法存在未测盲区”的假象（如 `FlashAnalyzer._measure_hex_s_e` 的单位错误未被 `self_test.py` 暴露）。
- **整改建议**：让端到端自检同时验证生产主线 `FlashAnalyzer`（或合并后的唯一核心测量引擎）。
- **验证方法**：在 `tests/self_test.py` 中增加或切换为主线引擎精度统计并留存前后对比。

### [PIPE-02] 主界面存在多个“正式测量”入口且记录/状态行为不统一
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:505, 1525-1550, 1966-2003`
- **代码证据**：
  1. `一键闪测`（`_run_flash_measure(is_live=False)`）在 UI 主线程调用 `self._processor.process()`，**不分配 `task_id`、不写入 `_inspection_history`、不计入累计 OK/NG/ERR**；
  2. `软触发单次`（`_trigger_single_measure()`）在在线相机时走后台 FIFO 队列，在离线虚拟相机时却在 UI 主线程同步执行（`main_window.py:1549`）；
  3. 多种 UI 控件变更（切换 NG 模式、勾选十字准线、去划痕背景、调整阈值）都会直接触发 `_run_flash_measure(is_live=False)`。
- **影响范围**：用户点击“一键闪测”后误以为已生成正式历史记录，导出逐件历史 CSV 时却找不到该次结果；且 UI 交互频繁触发主线程同步重算引发并发竞争。
- **整改建议**：明确区分“预览/重绘刷新”与“正式测量任务提交”，所有正式测量（一键闪测、软触发单次、逐件连续）统一经由单一任务调度入口分配唯一 `task_id` 并入库。

### [PIPE-03] `NGDimensionAnalyzer` 仅使用单像素当量，未接入 Homography 物理坐标
- **风险等级**：`P2`（已确认问题）
- **相关文件**：`flash_measure/engine/ng_dimension_analyzer.py:94, 136-144`
- **代码证据**：`NGDimensionAnalyzer` 仅乘以标量 `self.mm_per_pixel`，未使用 `CalibrationData.homography`，且未做 `calibration_verified` 校验（即使相机未标定也直接按默认 `mm_per_pixel` 判定 `OK/NG`）。
- **整改建议**：当系统未完成有效物理标定时禁止 `NGDimensionAnalyzer` 输出物理 `OK/NG`；有 Homography 时复用统一坐标映射函数。

---

## 4. 关键结论与统一演进建议

1. **当前项目真正的正式测量入口是什么？**
   - 实际生效的唯一生产主线是 **`FrameProcessor` -> `FlashAnalyzer`**（经由 `CameraGrabThread` 后台线程或 `main_window.py` 直接调用）。
2. **两套管线应如何分工与逐步整合（禁止直接粗暴删除）？**
   - **保留并强化主线**：以 `FlashAnalyzer` 作为唯一多工件通用测量引擎，将 `MetrologyEngine` 中有价值的几何指标（如 `line_parallelism_mm`、`line_perpendicularity_mm`、`angle_between_lines_deg`）吸收到主线；
   - **统一结果模型**：将 `FlashAnalyzer` 的 `WorkpieceResult` / `MeasureItemResult` 与 `tolerance.py` 的 `MeasurementRecord` / `MeasurementStatus` 对齐（补齐 `MEASURED`、`INVALID`、`CANCELLED` 状态与 `task_id`、相机序列号、标定版本等追溯字段）；
   - **复用已有异步导出**：将 `main_window.py` 中的同步 CSV 导出逐步迁移至已有的 `ExportWorker`（适配统一记录模型）；
   - **明确 `MetrologyEngine` / `MeasurementWorker` / `CameraWorker` / `TemplateMatcher` 定位**：在主线完全覆盖其功能并完成新旧精度对比回归前，保持原文件只读或标记为 `legacy/reference`，切勿直接删除。
