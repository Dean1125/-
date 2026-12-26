# Vispec Workstation v1.0 — 全项目审计覆盖清单

> **审计根目录**：`E:\检测仪`
> **排除范围**：`.venv/`（虚拟环境及第三方库）、`__pycache__/`、`.pytest_cache/`、`weights/*.pt`（二进制模型权重）、`logs/*`（运行时日志）。
> **状态说明**：`已完成` / `部分完成` / `未检查` / `不适用`。

---

## 1. Python 源码文件覆盖明细（37 / 37 全部覆盖）

| # | 文件路径 | 所属模块 | 审计状态 | 追踪调用关系 | 是否发现问题 | 对应审计报告 | 需运行/硬件验证 | 备注 |
|---|---|---|---|---|---|---|---|---|
| 1 | `app.py` | 项目入口 | 已完成 | 是 | 是（打包路径风险） | 报告1、报告5 | 否 | 含 `.venv` 自举与 Qt 插件路径配置 |
| 2 | `main.py` | 项目入口 | 已完成 | 是 | 否 | 报告1 | 否 | 转发至 `app.main()` |
| 3 | `examples/test_flash_measure.py` | 示例/自检 | 已完成 | 是 | 否 | 报告1、报告5 | 否 | 批量闪测与海康枚举示例 |
| 4 | `flash_measure/__init__.py` | 核心包 | 已完成 | 是 | 是（版本号 `0.1.0` 不统一） | 报告1、报告5 | 否 | 含 `_ensure_qt_plugin_path()` |
| 5 | `flash_measure/logger.py` | 基础设施 | 已完成 | 是 | 是（相对路径 `logs/` 写权限） | 报告1、报告5 | 否 | 按天轮转日志 |
| 6 | `flash_measure/calibration/__init__.py` | 标定模块 | 已完成 | 是 | 否 | 报告3 | 否 | 导出入口 |
| 7 | `flash_measure/calibration/homography_calib.py` | 标定模块 | 已完成 | 是 | 是（`[CAL-01][CAL-03]`） | 报告3、报告4 | 是（实机标定） | 核心 K/D/H 标定与校验 |
| 8 | `flash_measure/calibration/telecentric_calib.py` | 标定模块 | 已完成 | 是 | 是（`[CAL-04][ARCH-05]`） | 报告1、报告3 | 是（实机远心） | 快速当量、降采样中心距法、大量 `print` |
| 9 | `flash_measure/camera/__init__.py` | 相机模块 | 已完成 | 是 | 否 | 报告1、报告4 | 否 | 工厂函数 `create_camera()` |
| 10 | `flash_measure/camera/camera_base.py` | 相机模块 | 已完成 | 是 | 是（`[CAM-01]` P0） | 报告4、报告6 | 否（单测可验） | `Mono10`/`Mono16` 截断回绕 |
| 11 | `flash_measure/camera/hik_mvs_camera.py` | 相机模块 | 已完成 | 是 | 是（`[CAM-02][CAM-03]`） | 报告4、报告5 | 是（实机联调） | 越界检查、触发清缓存、断线重连、硬编码路径 |
| 12 | `flash_measure/camera/mock_camera.py` | 相机模块 | 已完成 | 是 | 否（测试支撑） | 报告1、报告4 | 否 | 物理针孔虚拟相机与静态图生成 |
| 13 | `flash_measure/engine/__init__.py` | 测量引擎 | 已完成 | 是 | 否 | 报告1、报告2 | 否 | 引擎导出入口 |
| 14 | `flash_measure/engine/flash_analyzer.py` | 测量引擎 | 已完成 | 是 | 是（`[ALG-02][TOL-02][CAL-03]` P0） | 报告2、报告3、报告4 | 是（标准件） | 主线引擎：六角阈值单位错误、`MEASURED` 语义、重复建标定器 |
| 15 | `flash_measure/engine/geometry.py` | 测量引擎 | 已完成 | 是 | 是（`[ALG-03][ALG-04]`） | 报告3 | 否 | RANSAC 退化回退与 GD&T 定义 |
| 16 | `flash_measure/engine/metrology_engine.py` | 测量引擎 | 已完成 | 是 | 是（`[CAL-02][PIPE-01][ALG-05]` P0） | 报告2、报告3 | 否 | 仅 `self_test.py` 调用；去畸变标志 bug、孔径排序不稳定 |
| 17 | `flash_measure/engine/ng_dimension_analyzer.py` | 测量引擎 | 已完成 | 是 | 是（`[PIPE-03]`） | 报告2 | 否 | 未接 Homography 与标定校验 |
| 18 | `flash_measure/engine/subpixel_edge.py` | 测量引擎 | 已完成 | 是 | 是（`[ALG-01]`） | 报告3 | 是（边缘对比） | 边界钳位潜在偏置；调用方掩码已核查安全 |
| 19 | `flash_measure/engine/task_manager.py` | 配方管理 | 已完成 | 是 | 是（`[ARCH-03]`） | 报告1、报告3 | 否 | 仅存旧字段，缺版本/分辨率校验 |
| 20 | `flash_measure/engine/template_matcher.py` | 模板匹配 | 已完成 | 是 | 是（`[ARCH-02]` 未接入） | 报告1、报告2 | 否 | 全项目 0 生产调用者 |
| 21 | `flash_measure/engine/tolerance.py` | 公差管理 | 已完成 | 是 | 是（`[TOL-01]` P0） | 报告2、报告3 | 否 | 未配置公差自动伪造标准值判 OK |
| 22 | `flash_measure/engine/yolo_inspector.py` | AI 缺陷检测 | 已完成 | 是 | 是（AGPL 商业授权风险） | 报告4、报告5 | 是（20MP 实测） | `ultralytics` 商业许可与依赖未写入 `requirements.txt` |
| 23 | `flash_measure/ui/__init__.py` | UI 模块 | 已完成 | 是 | 否 | 报告1 | 否 | 导出入口 |
| 24 | `flash_measure/ui/cad_preview.py` | UI 模块 | 已完成 | 是 | 否（可增强联动） | 报告1、报告5 | 否 | 物理坐标缓存与防重叠标注已实现 |
| 25 | `flash_measure/ui/main_window.py` | UI 模块 | 已完成 | 是 | 是（`[CONC-01][CONC-03][DATA-01][TOL-02][CAL-05][ARCH-01]` P0） | 报告1~6 | 是（并发+实机） | 2287 行上帝类、共享 `FrameProcessor` 竞态、内存历史、同步导出 |
| 26 | `flash_measure/workers/__init__.py` | 线程模块 | 已完成 | 是 | 否 | 报告1、报告4 | 否 | 导出入口 |
| 27 | `flash_measure/workers/camera_worker.py` | 线程模块 | 已完成 | 是 | 是（`[ARCH-02][CONC-05]`） | 报告1、报告4 | 否 | 未接入主线；`stop` 竞态 |
| 28 | `flash_measure/workers/export_worker.py` | 线程模块 | 已完成 | 是 | 是（`[ARCH-02][DATA-02]`） | 报告1、报告5 | 否 | 未接入主线；非原子写盘 |
| 29 | `flash_measure/workers/measurement_worker.py` | 线程模块 | 已完成 | 是 | 是（`[ARCH-02][CONC-05]`） | 报告2、报告4 | 否 | 未接入主线；满队列静默丢帧 |
| 30 | `flash_measure/workers/vispec_worker.py` | 线程模块 | 已完成 | 是 | 是（`[CONC-01][CONC-02][CONC-04]` + 20MP 热点） | 报告2、报告4 | 是（20MP 压测） | 主线工作线程；停止丢队列、80MB float32 背景缩放、软触发转 BGR |
| 31 | `tests/__init__.py` | 测试模块 | 已完成 | 否 | 否 | 报告5 | 否 | 包标识 |
| 32 | `tests/self_test.py` | 测试模块 | 已完成 | 是 | 是（`[PIPE-01]`） | 报告2、报告5 | 否 | 仅验证 `MetrologyEngine`，未覆盖主线 `FlashAnalyzer` |
| 33 | `tests/test_camera_v1.py` | 测试模块 | 已完成 | 是 | 是（漏测 `Mono10` 转 `CameraFrame`） | 报告4、报告5 | 是（部分） | 相机与解码单测 |
| 34 | `tests/test_integrated_system.py` | 测试模块 | 已完成 | 是 | 否 | 报告5 | 否 | 虚拟相机与经典批量测试 |
| 35 | `tests/test_metrology_v1.py` | 测试模块 | 已完成 | 是 | 是（漏测六角螺母与边界） | 报告3、报告5 | 否 | `FlashAnalyzer` 状态与 Homography 测试 |
| 36 | `tests/test_subpixel_v1.py` | 测试模块 | 已完成 | 是 | 否 | 报告3、报告5 | 否 | 合成边缘与遮挡圆弧亚像素单测 |
| 37 | `tests/test_ui_v1.py` | 测试模块 | 已完成 | 是 | 是（缺并发压力与关窗排空测试） | 报告4、报告5 | 否 | 主窗口启动、表格、公差、满队列测试 |

---

## 2. 配置、部署与数据示例文件覆盖明细

| 文件路径 | 所属类别 | 审计状态 | 是否发现问题 | 对应审计报告 | 说明 |
|---|---|---|---|---|---|
| `config/machine_config.yaml` | 核心配置 | 已完成 | 是（硬编码 `D:\360Downloads`；部分字段未被 UI 读取） | 报告1、报告5 | 出厂默认配置 |
| `config/user_prefs.json` | 用户配置 | 已完成 | 是（实机仅有缓存估算当量 `0.00376`，无 `calibration.json`） | 报告1、报告3 | 界面偏好缓存 |
| `requirements.txt` | 依赖管理 | 已完成 | 是（未锁版本、漏 `ultralytics`、含未用 `pyserial`） | 报告5 | 生产环境需锁定版本 |
| `run_flash_ui.bat` | 启动部署 | 已完成 | 否 | 报告1、报告5 | 调用 `.venv\Scripts\python.exe app.py` |
| `README.md` | 文档 | 已完成 | 否 | 报告1 | 启动与测试说明 |
| `data/calibration_example.json` | 标定示例 | 已完成 | 是（`camera_model`/`camera_serial` 为空字符串） | 报告3 | 虚拟相机示例标定档案 |
| `data/bg_reference.png` | 背景基准图 | 已检查元信息 | 否（7.15 MB 20MP 灰度图） | 报告4 | 二进制图像，不适用源码审查 |
| `weights/yolov8s.pt`, `weights/yolo26s.pt` | AI 模型权重 | 不适用（二进制） | 是（商业授权风险） | 报告5 | 需评估商业许可 |
| `.venv/`, `__pycache__/`, `.pytest_cache/`, `logs/` | 运行环境与缓存 | 不适用（已排除） | 是（`.venv` 为 Python 3.15 预览版风险） | 报告5 | 已说明排除范围 |

---

## 3. 报告间一致性交叉复核结论

- **架构 vs 双管线**：两份报告一致确认 `FrameProcessor + FlashAnalyzer` 为唯一生产主线，`MeasurementWorker + MetrologyEngine` 未接入主 UI（仅 `self_test.py` 使用）。
- **算法 vs 并发 vs 路线图**：全部 P0 问题（`[CONC-01]` 共享 `FrameProcessor` 竞态、`[CAM-01]` Mono10/16 截断、`[ALG-02]` 六角螺母单位混用、`[CAL-02]` MetrologyEngine 去畸变标志、`[TOL-01]` 伪造标准值判 OK、`[TOL-02]` `MEASURED` 计入 `_cum_ok`、`[CAL-05]` Recipe 覆盖标定状态、`[DATA-01]` 内存记录无持久化与失败任务丢失）在各报告中编号、文件位置与整改阶段完全一致，无矛盾。
- **只读原则复核**：本次审计全程未修改任何业务代码、配置、依赖或测试文件，仅新建 `docs/audit/` 下 7 份审计报告。
