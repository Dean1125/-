# Vispec Workstation v0.2 → v1.0 升级变更记录 (`UPGRADE_CHANGELOG.md`)

**备份目录**：`E:\检测仪_backup_v0.2`  
**审查报告**：[UPGRADE_AUDIT.md](UPGRADE_AUDIT.md)

---

## 一、保留的原有功能
1. Vispec 三栏主窗口布局（左栏影像+读数+光学与标定引导、中栏任务区/AI与NG配置+工具箱+白色 CAD 绘图区、右栏测量结果表+放大图像+测量设置+对象属性）。
2. 海康机器人 MVS 驱动基础架构与全画幅 / 2×2 合并 / 中心 1080P / 中心 720P 画幅切换。
3. 批处理多工件形状分类、YOLO 表面缺陷检测（`yolov8s.pt` / `yolo26s.pt`）、免模板 NG 专项分析（线段/长度/Mask）、模板匹配、任务配方 JSON、CSV 导出及画布缩放拖拽（`ZoomableImageWidget`）。

---

## 二、核心修改与修复清单

### 1. 海康 MVS 实体相机驱动 (`flash_measure/camera/hik_mvs_camera.py`)
- **SDK 路径解析升级**：依次搜索显式传参 → `config/machine_config.yaml` → 环境变量 `MVCAM_COMMON_RUNENV` → `D:\360Downloads\MVS` / `C:\Program Files (x86)\MVS` / `C:\Program Files\MVS`。
- **严格像素格式解码与校验**：明确支持 `Mono8`、`BGR8`、`RGB8`、`Mono10`、`Mono12`、`Mono16`、`Mono10Packed`、`Mono12Packed`、`Bayer8` 及 SDK 官方 `MV_CC_ConvertPixelTypeEx` 转换；禁止未知格式静默当成 Mono8，强制校验宽高、帧长与数据完整性。
- **SDK 返回值校验与安全资源释放**：所有关键节点/句柄/取流调用检查返回码；打开失败自动清理已分配句柄；`close()` 幂等可重入。
- **画幅节点读回确认**：`BinningHorizontal/Vertical` 同时兼容 Enum 与 Int 节点，切换画幅后读回实际 `Width/Height` 与 `PayloadSize` 并重分配缓存，失败时安全回退 `full`。
- **真软件触发模式**：新增 `set_trigger_mode(bool)` 与 `software_trigger()`，独立区分连续预览 (`TriggerMode=OFF`) 与软件触发 (`TriggerMode=ON` + `TriggerSource=Software` + `TriggerSoftware`)。

### 2. 多线程安全与逐件队列 (`flash_measure/workers/vispec_worker.py`, `flash_measure/ui/main_window.py`)
- **不可变参数快照 (`ProcessingSnapshot`)**：主线程生成快照，后台线程 (`CameraGrabThread` + `FrameProcessor`) 只读快照，彻底消除工作线程跨线程读取 PyQt 控件的隐患。
- **双队列策略**：连续预览模式保持最新帧高响应；逐件触发模式使用有界 FIFO 队列并分配唯一 `task_id`，保证每次触发必有独立结果，队列满时明确弹窗/状态栏告警，禁止静默丢弃。
- **安全退出**：`CameraGrabThread.stop(timeout_ms=4000)` 等待采集/推理完成，超时明确报警后再关闭资源。

### 3. 标定系统升级 (`flash_measure/calibration/telecentric_calib.py`, `homography_calib.py`)
- 明确区分：**快速像素当量估算**（单张棋盘格 `mm/px`）、**相机内参畸变标定**（`K, D`、RMS 与 Mean 误差、每张图误差、姿态多样性检查）与 **测量平面 Homography 标定**（`pixel_to_world` / `world_to_pixel`）。
- 标定档案 (`data/calibration.json`) 完整保存相机型号、序列号、分辨率、镜头模型、`K/D/H`、`mm/px` 与误差；切换相机或分辨率不匹配时自动告警并禁用无效矫正。

### 4. 亚像素测量、公差与 CAD 预览升级 (`subpixel_edge.py`, `flash_analyzer.py`, `cad_preview.py`, `main_window.py`)
- 矩形与六角螺母升级为：轮廓分区 + 法线方向亚像素边缘精修 (`refine_edge_points_subpixel`) + RANSAC 直线拟合求对边距离；圆与圆孔先映射至物理坐标后再行 RANSAC + 几何最小二乘拟合，输出逐孔坐标与残差。
- 物理面积与周长在 Homography 物理坐标下计算；缺少有效标定时标记 `CALIBRATION_REQUIRED` / `未完成物理标定`。
- 区分 `OK`、`NG`、`MEASURED` (`已测(未判)`)、`ERROR`、`CALIBRATION_REQUIRED`，关闭公差时不再误显示为 `OK`。
- `CADPreviewWidget` 新增物理坐标 mm 模式、比例尺、拟合直线/圆、尺寸标注与点击表格选中工件高亮。
- 新增 `main.py` 根级启动入口与 5 种明确操作模式（连续预览 / 一键闪测 / 软触发单次 / 逐件连续 / 本地图像与虚拟仿真）。
