# Vispec Workstation v1.0 — 渐进式重构与整改路线图

> **执行纪律**：严禁一次性推倒重写；每个阶段独立建分支/备份，仅修改明确范围，改动前后均需保留测试基线与新旧精度对比；未证明不损精度前不得替换核心拟合算法。

---

## 阶段一：测量正确性、公差安全与数据可靠性（最高优先级 — 消除全部 P0 计量缺陷）

- **目标**：彻底杜绝假 OK 判定、单位混用、高位深截断与标定状态越权，建立可信的计量底线。
- **涉及文件**：
  - `flash_measure/camera/camera_base.py`
  - `flash_measure/engine/flash_analyzer.py`
  - `flash_measure/engine/metrology_engine.py`
  - `flash_measure/engine/tolerance.py`
  - `flash_measure/calibration/homography_calib.py`
  - `flash_measure/ui/main_window.py`（仅涉及 `_load_recipe` 与 `_on_triggered_result` 统计逻辑）
- **需要解决的问题**：
  1. `[CAM-01]` 修复 `CameraFrame.to_gray_uint8()` / `to_gray_float32()` 遗漏 `Mono10`/`Mono10Packed`/`Mono16` 的截断回绕问题，并同步修正 `flash_analyzer.py:433` 与 `homography_calib.py:166` 的硬编码 `/ 4095.0`；
  2. `[ALG-02]` 修复 `FlashAnalyzer._measure_hex_s_e()` 第 403 行像素/毫米混用阈值与第 424 行像素回退值；
  3. `[CAL-02]` 修复 `MetrologyEngine` 关闭去畸变时仍传 `already_undistorted=True` 的 bug；
  4. `[TOL-01]` 修复 `ToleranceEvaluator` 未配置特征伪造标准值并判 `OK` 的 bug；
  5. `[TOL-02]` 将 `MEASURED` 从 `_cum_ok` 剥离为独立 `已测未判` 计数，修复 `FlashAnalyzer._eval_item()` 的 `is_ok` 语义；
  6. `[CAL-05]` 禁止 `_load_recipe()` 越权设置 `_calibration_verified = True`，并同步刷新 `tol_table`；
  7. `[CAL-01]` 强化 `CalibrationData.matches_camera()` 对空序列号标定文件的拦截提示。
- **前置条件**：建立当前 Git 提交或目录快照备份，记录现有 `pytest` 12 项基准结果。
- **修改风险**：低~中（均属明确缺陷定点修复，不改变正常已标定矩形/圆的核心几何公式）。
- **测试与验收标准**：
  - 新增 `Mono10`/`Mono16`、六角螺母含毛刺、未配置公差、`MEASURED` 统计、Recipe 不覆盖标定、空序列号拦截等单元测试全部通过；
  - 既有 12 项 `pytest` 与 `self_test.py` 精度误差不劣化（`|误差| <= 0.05 mm`）。
- **回滚方案**：直接回退本阶段独立分支/提交。

---

## 阶段二：线程安全、任务完整性与崩溃不丢数据（消除 P0/P1 并发与数据隐患）

- **目标**：消除 UI 与后台线程对 `FrameProcessor` 的无锁竞争，保证正式逐件任务 100% 不静默丢失、可持久化追溯。
- **涉及文件**：
  - `flash_measure/workers/vispec_worker.py`
  - `flash_measure/workers/export_worker.py`
  - `flash_measure/ui/main_window.py`
- **需要解决的问题**：
  1. `[CONC-01]` 解耦 `FrameProcessor` 并发访问：UI 主线程不再共享后台线程的 `FrameProcessor`，所有“一键闪测”与“离线触发”统一走独立工作队列异步执行；
  2. `[CONC-02]` 为 `CameraGrabThread` 建立 `RUNNING -> DRAINING / CANCELLING -> STOPPED` 状态机，停止时区分排空完成或记录 `CANCELLED`；
  3. `[CONC-03]` 修复 `closeEvent()`：先停所有 `QTimer`，严格等待线程退出后再释放 SDK；
  4. `[CONC-04]` 将 `ToleranceSpec` 设为 `frozen=True`，标定矩阵加载后设为只读；
  5. `[DATA-01][DATA-02]` 为正式测量记录增加 SQLite（或追加写 JSONL）持久化，补齐失败任务（`trigger_error`）入库与相机序列号/标定版本/残差/LSL/USL 追溯字段，限制内存列表上限并改用 `ExportWorker` 异步原子导出 CSV；
  6. 禁止相机未连接时静默把虚拟仿真图计入实机正式产线统计（显式区分“实机模式”与“仿真演示模式”）。
- **前置条件**：阶段一验收通过。
- **修改风险**：中（涉及线程交互与信号槽时序）。
- **测试与验收标准**：新增并发压力测试（取流同时高频操作 UI 100 次零异常）、停止队列排空测试、异常退出后重启历史记录可恢复测试全部通过。
- **回滚方案**：按阶段分支回滚。

---

## 阶段三：相机系统稳定性与异常恢复

- **目标**：提升海康 `MV-CE200-10GM` 实机在工业现场的鲁棒性与断线恢复能力。
- **涉及文件**：`flash_measure/camera/hik_mvs_camera.py`、`config/machine_config.yaml`、`flash_measure/ui/main_window.py`
- **需要解决的问题**：
  1. `[CAM-02]` 补齐 `nFrameLen <= self._payload_size` 越界检查，修复 `MV_CC_ConvertPixelTypeEx` 源缓冲区引用；
  2. 切换软触发前增加驱动缓存排空，确保首次触发获取的是触发后的新帧；
  3. 对接 MVS 断线回调或连续超时检测，提供状态同步与一键重连恢复机制；
  4. 移除个人路径 `D:\360Downloads\...` 硬编码。
- **前置条件**：阶段二验收通过；具备实体海康相机 `MV-CE200-10GM` 进行现场联调。
- **测试与验收标准**：实机连续软触发 100 次帧号连续且无旧帧残留；实机拔插网线后状态栏准确提示且可一键恢复取流。
- **回滚方案**：保留原 `hik_mvs_camera.py` 备份，出现 SDK 兼容异常即刻回退。

---

## 阶段四：20MP 性能打点与无损内存优化

- **目标**：在不降低正式测量 20MP 分辨率的前提下，建立可量化的性能监测并消除明显大内存浪费。
- **涉及文件**：`flash_measure/workers/vispec_worker.py`、`flash_measure/engine/flash_analyzer.py`
- **需要解决的问题**：
  1. 增加分阶段耗时打点（取流、去畸变、背景去划痕、轮廓与亚像素拟合、YOLO、NG、Overlay/QImage）；
  2. 将 `_apply_bg_clean()` 的 20MP `float32` 缩放改为 256 项 `cv2.LUT`（消除每帧 80 MB 分配，需验证与原实现像素级等价）；
  3. 逐件软触发路径（`vispec_worker.py:394`）保持 `Mono8` 2D 传递而非先膨胀为 60 MB BGR；
  4. 在 `FlashAnalyzer` 内复用 `CameraCalibrator` 实例以保留去畸变 remap 缓存。
- **前置条件**：阶段一~三完成；先录制优化前的 20MP 基准耗时与峰值内存数据。
- **测试与验收标准**：优化前后同一组 20MP 测试图尺寸差异 `< 1e-6 mm`（数学等价），单帧耗时与峰值内存有实测对比报告。
- **回滚方案**：独立小提交，逐项可回退。

---

## 阶段五：统一测量模型、标定存档与业务分层

- **目标**：消除双管线分裂，拆解 `main_window.py` 上帝类，建立单一可信配置与标定体系。
- **涉及文件**：`flash_measure/ui/main_window.py`、`flash_measure/engine/flash_analyzer.py`、`flash_measure/engine/ng_dimension_analyzer.py`、`tests/self_test.py`
- **需要解决的问题**：
  1. 抽离 `InspectionController` / `CalibrationController` 承载业务编排，让 `FlashMeasureWindow` 回归纯 UI 层；
  2. 将 `MetrologyEngine` 中的平行度/垂直度/夹角指标并入主线 `FlashAnalyzer`（或统一结果对象），让 `tests/self_test.py` 直接验证生产主线精度；
  3. 为 `NGDimensionAnalyzer` 接入有效标定校验与 Homography 物理坐标；
  4. 增加基于工件局部坐标系的稳定多孔编号策略，并明确标注几何公差定义（如 `同心度(2×圆心距)`）；
  5. 统一 `machine_config.yaml` -> `calibration.json` -> `recipe` -> `user_prefs.json` 配置加载优先级，收敛全局版本号。
- **前置条件**：阶段一~四稳定通过；完成实机 `MV-CE200-10GM` 的 `data/calibration.json` 正式标定与标准件 9 点位实测。
- **测试与验收标准**：无头业务控制器单测 + 全量 `pytest` + 端到端自检报告全部通过，实机标准件测试记录真实误差报告。
- **回滚方案**：按子模块分批 PR 合并，保留旧管线模块作为参考直至回归完全一致。

---

## 阶段六：工业 UI 交互升级与现场易用性

- **目标**：提升工业现场操作效率与防误触安全性。
- **涉及文件**：`flash_measure/ui/main_window.py`、`flash_measure/ui/cad_preview.py`
- **需要解决的问题**：
  1. 画布状态栏实时显示鼠标悬停处的像素坐标 `(u, v)`、灰度值与物理坐标 `(X mm, Y mm)`；
  2. 实现测量结果表行点击 <-> 左侧影像画布与 CAD 预览区特征高亮联动；
  3. 增加“操作员模式 / 工程师模式”锁定开关（防止误改标定当量与公差）；
  4. 提供简单的重复性测试辅助面板（连续触发 N 次自动统计均值/极差/标准差）。
- **验收标准**：人工走查与 UI 自动化测试通过，连续操作无卡顿。

---

## 阶段七：商业部署、环境锁定与许可证合规

- **目标**：满足跨机安装、7×24 稳定性与对外商业化合规要求。
- **涉及文件**：`requirements.txt`（新增 `requirements-lock.txt`）、打包脚本、部署文档
- **需要解决的问题**：
  1. 生产交付环境迁至稳定 LTS **Python 3.10 / 3.11** 并精确锁定所有依赖版本；
  2. 分离安装目录（只读）与用户数据目录（`%ProgramData%\Vispec` 或可配置数据目录）；
  3. 商业化合规决策：对外闭源销售前完成 **PyQt5 商业授权或评估迁移 PySide6（LGPL）**、以及 **YOLOv8 商业授权或迁移 ONNX Runtime + 自有权重**；
  4. 完成 8~24 小时 20MP 实机拷机稳定性测试与标准件计量验收报告归档。
- **验收标准**：在全新纯净 Windows 机器（无开发环境、仅装 MVS Runtime）一键安装运行通过，且完成 24h 拷机与合规审查。
