# Vispec Workstation v1.0 — 工业软件商业化准备度与数据完整性审计报告

---

## 1. 测量结果追溯与数据完整性审计

### [DATA-01] 正式测量记录仅存内存、无持久化、断电/崩溃即全丢，且失败触发任务不入历史
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:1575-1604, 2232-2278`
- **代码证据**：
  1. `_on_triggered_result()` 将结果仅追加到内存列表 `self._inspection_history`（第 1594 行），无 SQLite 或追加写 JSONL/WAL 持久化；一旦崩溃或断电，历史数据全部丢失。
  2. 当触发失败（`pkg["type"] == "trigger_error"`，第 1576-1579 行），函数仅递增 `self._cum_err` 并提前 `return`，**未写入 `_inspection_history`**，导致任务编号 `task_id` 断号、无法事后追溯失败原因。
  3. `一键闪测`（`_run_flash_measure`）结果完全不进入 `_inspection_history`。
- **追溯字段核查（对照工业计量追溯要求）**：
  - 已具备：`task_id`（仅逐件模式）、`timestamp`、`elapsed_ms`、`part_id`、`shape_type`、测量项名/实测值/单位/判定、`coord_source`（仅单次 CSV 导出）。
  - **缺失**：相机型号与序列号、标定档案版本/日期/哈希、配方名称与版本、测量参数快照、原始图像存储路径关联、拟合残差（逐件历史 CSV 未导出）、标准值/LSL/USL（逐件历史 CSV 未导出）、取消任务（`CANCELLED`）与失败原因记录。

### [DATA-02] CSV 导出在 UI 主线程同步写入、非原子写、未复用 `ExportWorker`
- **风险等级**：`P2`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:2232-2277`、`flash_measure/workers/export_worker.py`
- **代码证据**：`_export_csv()` 与 `_export_history_csv()` 均在 UI 线程直接 `open(path, "w", encoding="utf-8-sig")` 同步写盘；若导出万条记录会卡顿 UI，若中途磁盘满或异常退出会留下半截损坏文件；且 `_export_history_csv()` 导出期间遍历 `self._inspection_history` 若后台仍在逐件追加，存在并发修改风险。
- **整改建议**：复用并扩展 `ExportWorker` 在后台线程导出数据快照，采用“写临时文件 -> `fsync` -> `os.replace` 原子替换”。

---

## 2. 工业软件故障状态与安全机制审计

当前代码通过多个离散布尔变量管理状态（`_is_open`、`_is_grabbing`、`_trigger_mode`、`_per_part_mode`、`_running`、`_calib_active`、`_freeze_canvas`、`_calibration_verified`），**缺少显式的集中状态机**（`UNINITIALIZED -> IDLE -> PREVIEWING -> MEASURING -> CALIBRATING -> STOPPING -> FAULT -> CLOSED`）：

1. **非法状态触发风险**：相机未连接时点击 `软触发单次` 会自动静默切换到 `VirtualMockCamera` 并写入同一份 `_inspection_history` 与 `_cum_ok/_cum_ng` 统计（`main_window.py:1543-1550`），现场操作员若未注意相机断线，可能把**虚拟仿真零件**的测量结果混入真实产线报表（**P1 风险**）。
2. **断线恢复机制缺失**：`CameraGrabThread.run()` 遇到非超时 SDK 异常时直接 `break` 退出线程（`vispec_worker.py:412-415`），UI 仅弹窗/状态栏提示，缺少自动或一键断线重连与状态同步（此时 `btn_connect` 仍可能停留在“断开相机”文案）。
3. **状态语义混淆**：`MEASURED`（未启用公差）在 `main_window.py:1591` 被计入 `_cum_ok`；尚无 `INVALID` 与 `CANCELLED` 状态。

---

## 3. 工业 UI 与交互体验审计（参考海克斯康/基恩士专业测量标准）

- **已具备优势**：
  - Vispec 三栏布局清晰，左侧大图支持 30x 滚轮缩放+左键拖拽+还原，右侧“放大图像”已直通 20MP 原生 ROI 裁切（无 640px 马赛克），白色 CAD 矢量预览具备引出线防重叠与比例尺；
  - 标定模式与测量模式已做互斥切换与棋盘格误入拦截；
  - 可编辑公差表格已支持实时计算 LSL/USL 与一键采标。
- **待改进短板**：
  1. **图像坐标反馈缺失**：`ZoomableImageWidget` 尚未在鼠标悬停时实时显示光标所在的像素坐标 `(u, v)`、灰度值与物理坐标 `(X mm, Y mm)`；
  2. **图像与表格反向联动不足**：点击测量结果表的某一行尺寸特征时，左侧画布与 CAD 预览区尚未高亮对应特征（如高亮点亮的圆孔或两条平行拟合边）；
  3. **主线程阻塞交互**：点击一键闪测、切换阈值、导出 CSV、采集空载背景均在 UI 线程同步执行，20MP 下操作有明显瞬时顿挫；
  4. **无操作员/工程师权限分级**：标定参数、公差上下限、当量输入框对所有操作员直接开放，工业现场易误触改坏公差或当量。

---

## 4. 工程化部署、依赖与商业许可证合规审计

### 4.1 依赖与环境部署风险

| 检查项 | 现状证据 | 风险等级 | 说明与建议 |
|---|---|---|---|
| **Python 版本** | `.venv` 运行 **Python 3.15.0**（开发/预览版） | `P1` | 极高兼容性风险：大量工业轮子（PyTorch/ultralytics/PyQt5/MVS SDK）尚未对 3.15 提供长期稳定支持，商业交付应锁定 **Python 3.10 或 3.11 LTS** |
| **依赖锁定缺失** | `requirements.txt` 仅写 `>=`（且漏列 `ultralytics`/`torch`，`pyserial` 未见实际调用） | `P1` | 在其他电脑安装可能拉取不兼容新版本（此前 OpenCV 5.1 已导致 `HoughLinesP` 维度变更崩溃）；需提供精确锁定的 `requirements-lock.txt` |
| **SDK 路径硬编码** | `hik_mvs_camera.py:27` 与 `config/machine_config.yaml:3` 硬编码 `D:\360Downloads\MVS\...` | `P1` | 换机必失效，应移除个人下载目录硬编码，改为优先读取 `MVCAM_COMMON_RUNENV` + 标准安装目录 + UI 选择保存 |
| **写权限与路径** | 配置、标定、背景图、日志、报表均写入程序安装目录下相对路径（`config/`、`data/`、`logs/`） | `P2` | 若将来安装到 `C:\Program Files\Vispec\`，普通 Windows 用户无写权限会导致保存失败；应分离程序目录与 `%ProgramData%\Vispec\` / `%APPDATA%\Vispec\` |
| **中文路径 Qt5 问题** | 当前通过 `app.py` + `flash_measure/__init__.py` + `.venv/.../qt5_plugin_fix.pth` 三重兜底 | `P2` | 打包（PyInstaller/Nuitka）时 `.pth` 不会自动带入，必须确保打包入口显式设置 Qt 插件路径并使用纯英文安装目录 |
| **版本号与升级** | `flash_measure/__init__.py` 写 `__version__ = "0.1.0"`，窗口标题写 `v1.0`，`README` 写 `v1.0` | `P3` | 版本号不统一，需收敛为单一版本常量 |

### 4.2 商业化许可证合规风险分析（关键提醒）

> 以下仅作合规风险提示，不擅自更换任何依赖或框架。

1. **PyQt5（GPL v3 / 商业付费授权）— `P0 商业合规风险`**：
   - PyQt5 采用 **GPL v3** 协议。若仅公司内部自用不对外分发，无开源义务；**若作为闭源商业软件销售给外部客户**，必须购买 Riverbank Computing 的 PyQt 商业授权，或在商业化前评估迁移至官方 **LGPL v3** 协议的 **PySide6**（动态链接下允许闭源商用）。
2. **YOLOv8 / Ultralytics（AGPL-3.0 / 商业授权）— `P0 商业合规风险`**：
   - 项目 `weights/yolov8s.pt`、`weights/yolo26s.pt` 与 `yolo_inspector.py` 依赖 `ultralytics` 库（AGPL-3.0 协议）。若商业交付包含 `ultralytics` 推理代码或官方预训练权重，需购买 Ultralytics 企业商业授权，或将模型导出为 ONNX 并使用 **MIT/Apache-2.0 协议的 ONNX Runtime / OpenCV DNN** 推理（且使用自有训练权重）。
3. **海康机器人 MVS SDK（专有许可）— `P1 分发限制`**：
   - 海康 MVS 运行时与驱动通常要求客户在目标机安装官方 MVS Runtime/SDK，禁止随意拆分再分发其未授权组件，部署手册应明确引导安装官方 MVS Runtime。
4. **OpenCV / NumPy / PyYAML（Apache-2.0 / BSD / MIT）— 低风险**：
   - 允许闭源商用，随安装包保留对应版权与许可证声明即可。

---

## 5. 可执行工业测量测试矩阵与验收标准

> 注：标注“待硬件验证”的项目当前无真实标准件或长期拷机数据，严禁视为已通过。

| 类别 | 测试项 | 输入与条件 | 预期结果 | 当前状态 / 对应测试 | 是否需真实硬件 |
|---|---|---|---|---|---|
| **相机** | Mono8 / Mono10 / Mono12 / Packed 解码 | 有效帧与截断帧、未知 PixelType | 10/12-bit 单调映射不回绕；异常帧抛 `CameraError` | `test_camera_v1.py` 部分通过；**Mono10 进 `CameraFrame` 存在已知 P0 缺陷** | Packed 实流需实机验证 |
| **相机** | 20MP 断线与重连 | 运行中拔插 GigE 网线 | 优雅提示断线、释放旧句柄、重插后可恢复 | **缺失自动化测试** | 是（实机） |
| **标定** | 15+ 姿态内参 + Homography | 虚拟/实机多姿态棋盘格 | 虚拟平均重投影 `<0.2 px`；实机保存 `data/calibration.json` | 虚拟通过（`self_test.py`）；**实机尚未标定存档** | 实机待验证 |
| **标定** | 空序列号 / 分辨率失配拦截 | 不匹配或无序列号 `calibration.json` | 拒绝用于正式测量并提示重标 | 分辨率失配已拦截；**空序列号存在放行漏洞** | 否（单测可验） |
| **测量** | 圆/矩形/六角螺母/多孔/划痕场景 | 含噪声、毛刺、弱边缘、不同角度与背光亮度 | `|误差| <= 0.05 mm`（虚拟）；六角 RANSAC 有效剔除毛刺 | 矩形/圆虚拟已测；**六角螺母存在 P0 阈值单位 bug** | 实机需标准件 9 点位实测 |
| **公差** | OK / NG / MEASURED / ERROR / INVALID / CANCELLED | 边界值、未配置特征、拟合失败、取消任务 | 严禁把失败/未配置/未判项算作 OK | `test_metrology_v1.py` 测了部分；**存在 P0 漏洞（`tolerance.py` & `_cum_ok`）** | 否（单测可验） |
| **并发** | 实时预览 + 一键闪测 + 调参并发压力 | 连续取流同时高频操作 UI 100 次 | 无竞态异常、无参数串扰、无界面假死 | **缺失并发压力测试**（已知 P0 共享 `FrameProcessor` 竞态） | 虚拟+实机 |
| **并发** | 逐件队列满载与停止排空 | 超频触发至队列满，中途点停止或关窗 | 队列满明确报警；已入队任务完成或记 `CANCELLED` | 队列满告警已测（`test_ui_v1.py`）；**停止排空缺失** | 否（单测可验） |
| **数据** | 持久化、崩溃恢复与原子导出 | 连续测 1000 件后模拟异常退出与 CSV 导出 | 记录不丢失、可按 `task_id` 全链路追溯 | **尚未实现持久化** | 否 |
| **稳定性** | 20MP 连续 8~24 小时拷机 | 实机连续取流/逐件测量 | 内存稳定无泄漏、无线程泄漏、无 SDK 崩溃 | **未验证** | 是（实机） |
