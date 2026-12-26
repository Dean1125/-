# Vispec Workstation v1.0 — 全项目架构审计报告

> **审计对象**：`E:\检测仪`（Vispec Workstation v1.0，目标相机 Hikrobot MV-CE200-10GM，20MP `5472×3648`）
> **审计原则**：只读审计，不修改任何业务源码与配置；所有结论均基于实际源码与调用关系证据。
> **排除范围**：`.venv/`、`__pycache__/`、`.pytest_cache/`、二进制权重 `weights/*.pt` 与历史日志文件 `logs/*`。

---

## 1. 项目真实架构与模块职责

通过全局扫描，项目实际包含 **37 个 `.py` 文件**（不含 `.venv`）、2 个配置文件（`config/machine_config.yaml`、`config/user_prefs.json`）、1 个启动批处理（`run_flash_ui.bat`）与 1 个依赖清单（`requirements.txt`）。

### 1.1 当前真实架构图（区分现状与未来建议）

```mermaid
flowchart TD
    Entry["入口层: run_flash_ui.bat / main.py / app.py"] --> UI["UI层: FlashMeasureWindow (main_window.py) + CADPreviewWidget (cad_preview.py)"]
    UI -->|"直接持有并跨线程共享"| FP["FrameProcessor (vispec_worker.py)"]
    UI -->|"创建/启停"| GT["CameraGrabThread (vispec_worker.py)"]
    GT -->|"后台调用"| FP
    GT -->|"取流/软触发"| CAM["HikMVSCamera (hik_mvs_camera.py)"]
    UI -->|"离线路径直接调用"| MOCK["VirtualMockCamera / generate_flash_test_image (mock_camera.py)"]
    FP --> FA["FlashAnalyzer (flash_analyzer.py)"]
    FP --> NG["NGDimensionAnalyzer (ng_dimension_analyzer.py)"]
    FP --> YOLO["YOLODefectInspector (yolo_inspector.py)"]
    FP --> TC["telecentric_calib.py"]
    FA --> SP["subpixel_edge.py + geometry.py"]
    FA --> HC["homography_calib.py (CalibrationData / CameraCalibrator)"]
    UI -->|"直接同步读写"| CFG["config/user_prefs.json + machine_config.yaml + tasks/*.json + CSV"]

    subgraph Orphaned["未接入主UI的独立管线与模块（仅测试或导出可见）"]
        CW["CameraWorker (camera_worker.py)"]
        MW["MeasurementWorker (measurement_worker.py)"]
        ME["MetrologyEngine (metrology_engine.py)"]
        TOL["tolerance.py (MeasurementRecord / ToleranceEvaluator)"]
        EW["ExportWorker (export_worker.py)"]
        TM["TemplateMatcher (template_matcher.py)"]
        ST["tests/self_test.py"]
        MW --> ME --> TOL
        ST --> ME
        EW --> TOL
    end
```

### 1.2 程序启动流程（实证）

1. `run_flash_ui.bat` 或 `python main.py` -> `app.py`：
   - `_ensure_venv_if_missing_deps()`（`app.py:11-22`）：若当前解释器缺少 `PyQt5`，自动使用 `.venv\Scripts\python.exe` 重启自身。
   - `_configure_qt_plugin_path()`（`app.py:25-42`）：通过 `GetShortPathNameW` 设置 `QT_PLUGIN_PATH` 与 `QT_QPA_PLATFORM_PLUGIN_PATH`（此外 `flash_measure/__init__.py` 与 `.venv\Lib\site-packages\qt5_plugin_fix.pth` 也做了兜底）。
   - `setup_logging()`（`flash_measure/logger.py:8-28`）：初始化按天轮转日志至 `logs/flash_measure.log`。
2. `FlashMeasureWindow.__init__`（`main_window.py:408-416`）：
   - 构建菜单/工具栏与三栏界面 -> 绑定防误触滚轮 -> `_load_user_prefs()` -> `_try_load_calibration_file()` -> `_try_load_bg_reference()` -> `_auto_load_default_yolo()` -> `_push_snapshot()` -> `_auto_connect_hik_camera()`（失败则回退 `_load_mock_scene()`）。

### 1.3 正式测量与结果输出真实调用链

```mermaid
flowchart LR
    A["用户操作: 一键闪测 / 软触发 / 逐件连续 / 实时预览"] --> B{"运行路径"}
    B -->|"在线实时预览"| C["CameraGrabThread.run() -> FrameProcessor.process() -> latest_pkg -> UI"]
    B -->|"在线软触发/逐件"| D["enqueue_trigger() -> CameraGrabThread FIFO -> FrameProcessor.process() -> _on_triggered_result()"]
    B -->|"离线软触发 / 一键闪测"| E["UI主线程直接调用 self._processor.process() -> _update_measure_panels()"]
    D --> F["内存列表 _inspection_history"]
    E --> G["仅更新 self._last_results（未写入历史）"]
    F --> H["UI主线程同步 _export_history_csv()"]
    G --> I["UI主线程同步 _export_csv()"]
```

---

## 2. 架构核心问题清单

### [ARCH-01] `FlashMeasureWindow` 为 2287 行上帝类，UI/业务/相机/标定/IO 高度耦合
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:339-2287`
- **代码证据**：单文件承担 2287 行代码，同时负责 PyQt5 控件布局、海康/虚拟相机生命周期（`_auto_connect_hik_camera`、`_toggle_hik_camera`）、12 角度标定状态机、背景去划痕持久化、Recipe 读写、历史记录维护、同步 CSV 导出，以及在主线程直接调用 `self._processor.process()`（`main_window.py:1549, 1993`）。
- **实际调用关系**：`app.py -> FlashMeasureWindow` 几乎直接依赖所有底层模块。
- **问题分析与影响**：难以对测量业务编排、标定状态机和历史记录管理进行独立单元测试；任意 UI 改动均可能波及采集与测量状态。
- **整改建议**：按渐进式路线将相机/标定/测量任务调度抽离到轻量 Application Controller 层，UI 仅负责信号交互与渲染。
- **验证方法**：拆分后无头运行业务控制器单测与现有 `tests/test_ui_v1.py` 回归通过。

### [ARCH-02] 存在多套未接入主流程的重复/孤立模块与数据模型分裂
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/workers/measurement_worker.py`、`camera_worker.py`、`export_worker.py`、`flash_measure/engine/metrology_engine.py`、`tolerance.py`、`template_matcher.py`
- **代码证据**：全局调用追踪显示，`MeasurementWorker`、`CameraWorker`、`ExportWorker`、`TemplateMatcher` 在 `main_window.py` 和 `app.py` 中 **0 次引用**；`MetrologyEngine` 仅被 `tests/self_test.py:38` 调用。系统中同时存在两套公差与结果模型：`FlashAnalyzer` 体系（`ToleranceSpec` / `MeasureItemResult` / `WorkpieceResult`）与 `MetrologyEngine` 体系（`ToleranceSpecExt` / `FeatureResult` / `MeasurementRecord` / `MeasurementStatus`）。
- **影响范围**：维护成本翻倍；自检脚本 `tests/self_test.py` 验证的 `MetrologyEngine` 精度不能直接代表主界面实际运行的 `FlashAnalyzer` 精度。
- **整改建议**：保留现状代码不直接删除，先在阶段五中以主线 `FlashAnalyzer` 为基准统一结果模型与 CSV 异步导出（复用 `ExportWorker`），明确 `MetrologyEngine` 定位（详见《双测量管线专项审计报告》）。
- **验证方法**：核对自检脚本与主 UI 调用同一核心测量接口并通过回归对比。

### [ARCH-03] 配置来源分散且口径不统一（YAML / JSON / Recipe / 硬编码默认值）
- **风险等级**：`P2`（已确认问题）
- **相关文件**：`config/machine_config.yaml`、`config/user_prefs.json`、`flash_measure/engine/task_manager.py`、`flash_measure/ui/main_window.py:973-1168, 2217-2231`、`flash_measure/camera/hik_mvs_camera.py:27, 59-71`
- **代码证据**：
  1. `machine_config.yaml` 定义了 `camera.backend`、`mvs_sdk_dir`、`exposure_us: 15000.0`、`calibration.mm_per_pixel: 0.025`、`default_task.tolerances`，但 `main_window.py` 仅读取其中的 `tolerances`（`_load_default_tolerances`），未读取 `camera.backend` 与 `exposure_us`；
  2. `user_prefs.json` 又独立存了一份 `mm_per_pixel`、`tolerances`、`exposure_us`；
  3. `load_task_recipe()`（`main_window.py:2217-2230`）加载后直接设 `self._calibration_verified = True` 且未同步更新 `tol_table` UI。
- **影响范围**：用户或现场工程师修改 `machine_config.yaml` 后发现部分配置不生效；加载旧 Recipe 可能把错误像素当量标记为已标定。
- **整改建议**：确立单一配置优先级（出厂默认 YAML -> 相机标定档案 `calibration.json` -> 工件配方 Recipe -> 用户界面偏好），严禁 Recipe 越权覆盖物理标定状态。
- **验证方法**：编写配置加载优先级单元测试，验证加载 Recipe 不会将未标定相机置为已标定。

### [ARCH-04] 循环依赖与模块内隐式导入检查
- **风险等级**：`P3`（已确认问题 / 低风险）
- **相关文件**：`flash_measure/calibration/telecentric_calib.py:52`
- **代码证据**：`calibrate_intrinsics_from_samples()` 内部延迟导入 `from .homography_calib import CameraCalibrator` 以复用 `_validate_pose_diversity`；当前未触发顶层循环导入异常，但模块间单向依赖不够清晰。
- **审计结论**：当前审计范围内未发现顶层循环依赖崩溃。

### [ARCH-05] 错误处理机制不统一（`print`、吞异常 `except Exception: pass`、日志混用）
- **风险等级**：`P2`（已确认问题）
- **相关文件**：`flash_measure/calibration/telecentric_calib.py:61,72-74,97,111,127,135,171,212`、`flash_measure/workers/vispec_worker.py:255`、`flash_measure/camera/hik_mvs_camera.py:69-70, 407-412`
- **代码证据**：`telecentric_calib.py` 大量使用 `print()` 而未走 `flash_measure.logger`；`vispec_worker.py:255` 实时标定捕获 `except Exception:` 后静默吞掉异常原因。
- **整改建议**：统一替换为结构化 `logger`，并在 UI 层对关键错误保留可追踪错误码/原因。

---

## 3. 当前架构优缺点总结

- **优点**：
  - 具备完整的海康 MVS SDK 实机接入能力与 `VirtualMockCamera` 无硬件仿真能力；
  - 已初步引入 `ProcessingSnapshot` 隔离思路和 `CameraGrabThread` 的预览/逐件双模式；
  - 标定、亚像素、RANSAC 几何拟合、CAD 矢量预览、公差表格、背景去划痕等工业核心功能已具备可运行的端到端基础。
- **短板**：
  - 主窗口职责过重，UI 线程与工作线程共享可变 `FrameProcessor` 存在并发竞争；
  - 双管线与双数据模型并存但主线仅用其一；
  - 正式测量记录仅存内存、缺乏持久化与完整追溯元数据。

## 4. 目标分层架构建议（渐进式演进方向，非当前现状）

```mermaid
flowchart TD
    UI["UI Layer (FlashMeasureWindow / CADPreviewWidget — 仅展示与交互)"]
    APP["Application Layer (InspectionController / CalibrationController / RecipeService)"]
    CAM["Camera Service (HikMVSCamera / VirtualMockCamera / 状态机与断连恢复)"]
    CAL["Calibration Service (CalibrationData / 版本与硬件身份严格校验)"]
    ENG["Measurement Engine (统一几何引擎: FlashAnalyzer 融合 MetrologyEngine 精度能力)"]
    QUAL["Quality Service (统一 OK / NG / MEASURED / ERROR / INVALID / CANCELLED)"]
    DATA["Data Service (SQLite/JSONL 持久化 + 异步 ExportWorker + 图像追溯)"]
    INFRA["Infrastructure (统一配置、结构化日志、资源生命周期)"]

    UI --> APP
    APP --> CAM
    APP --> CAL
    APP --> ENG
    APP --> QUAL
    APP --> DATA
    APP --> INFRA
```
