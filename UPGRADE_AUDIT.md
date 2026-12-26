# Vispec Workstation v0.2 → v1.0 工程全面审查报告 (`UPGRADE_AUDIT.md`)

**审查对象**：`E:\检测仪`（原始代码已完整备份至 `E:\检测仪_backup_v0.2`）  
**当前版本**：v0.2 → **目标版本**：v1.0  
**目标实机硬件**：Hikrobot `MV-CE200-10GM` (GigE)  
**本地 MVS SDK**：`D:\360Downloads\MVS\Development\Samples\Python\MvImport`

---

## 一、实际目录结构与已有功能

```text
E:\检测仪\
├── app.py / main.py (待补充)        # 启动入口（含 Qt 中文路径修复与 venv 自举）
├── config/
│   ├── machine_config.yaml         # 相机后端、MVS SDK 路径、默认公差配置
│   └── user_prefs.json             # 界面运行参数、标定矩阵与阈值持久化
├── flash_measure/
│   ├── logger.py                   # 按天滚动日志
│   ├── camera/
│   │   ├── camera_base.py          # BaseCamera 抽象基类与 CameraFrame
│   │   ├── hik_mvs_camera.py       # 海康 MVS SDK 驱动 (HikMVSCamera)
│   │   └── mock_camera.py          # 静态背光图生成 + VirtualMockCamera 物理仿真相机
│   ├── calibration/
│   │   ├── telecentric_calib.py    # 快速像素当量、标准圆、多角度内参标定
│   │   └── homography_calib.py     # 内参 + 畸变矫正 + 测量平面 Homography
│   ├── engine/
│   │   ├── flash_analyzer.py       # 批量多工件测量 (圆形/圆环/六角螺母/矩形/异形件)
│   │   ├── subpixel_edge.py        # 梯度重心亚像素轮廓、MAD 圆拟合、法线抛物线亚像素
│   │   ├── geometry.py             # RANSAC 直线/圆拟合、高斯牛顿优化、GD&T
│   │   ├── metrology_engine.py     # Homography + RANSAC 单件精密测量引擎
│   │   ├── ng_dimension_analyzer.py# 免模板线段/长度/Mask NG 专项分析
│   │   ├── template_matcher.py     # 线段/长度/Mask Hu矩+IoU 模板匹配
│   │   ├── yolo_inspector.py       # ultralytics YOLO 表面缺陷/目标检测
│   │   ├── task_manager.py         # JSON 任务配方保存/加载
│   │   └── tolerance.py            # 独立公差状态模型
│   ├── ui/
│   │   ├── main_window.py          # Vispec 三栏主窗口 + ZoomableImageWidget
│   │   └── cad_preview.py          # 白色 CAD 矢量轮廓预览控件
│   └── workers/                    # 独立工作线程与 UTF-8-SIG CSV 导出
├── weights/                        # yolov8s.pt / yolo26s.pt
├── examples/test_flash_measure.py  # 批量闪测自检示例
└── tests/                          # 自动化单元测试与精度自检
```

---

## 二、模块实际依赖关系

- `app.py` → `flash_measure.logger` + `flash_measure.ui.FlashMeasureWindow`
- `ui/main_window.py` →
  - `flash_measure.camera` (`HikMVSCamera`, `generate_flash_test_image`)
  - `flash_measure.engine` (`FlashAnalyzer`, `NGDimensionAnalyzer`, `YOLODefectInspector`, `save_task_recipe`, `load_task_recipe`)
  - `flash_measure.calibration.telecentric_calib` (延迟导入 `detect_chessboard_corners_fast`, `calibrate_pixel_scale_by_chessboard`, `calibrate_intrinsics_from_samples`)
  - `flash_measure.ui.cad_preview` (`CADPreviewWidget`)
- `engine/flash_analyzer.py` → `engine/subpixel_edge.py`
- `engine/metrology_engine.py` → `calibration/homography_calib.py` + `engine/geometry.py` + `engine/subpixel_edge.py` + `engine/tolerance.py`

---

## 三、审查发现的核心工程问题

### 1. 海康相机驱动 (`flash_measure/camera/hik_mvs_camera.py`)
1. **不支持像素格式被静默当成 Mono8**：第 221–223 行对未知格式直接 `raw[:w*h].reshape((h,w))`，会导致 `Mono10/Mono12/Packed/Bayer` 输出花屏或错误灰度图；缺少 `nFrameLen`、宽高、数据完整性校验。
2. **SDK 返回值与节点类型未校验**：`MV_CC_SetEnumValue("BinningHorizontal", ...)` 未校验返回值及节点是 `Enum` 还是 `Int`；切换画幅后未读回实际 `Width / Height / OffsetX / OffsetY` 进行确认和失败回退；`open()` 中途失败或重复 `close()` 的资源防护不完善。
3. **缺少真正的软件触发模式**：仅支持 `TriggerMode = OFF` 连续取流，缺少 `TriggerMode = ON` + `TriggerSource = Software` + `MV_CC_SetCommandValue("TriggerSoftware")` 与单帧触发采集接口。
4. **未与 `BaseCamera` / `CameraFrame` 完全对齐**，缺少 SDK 环境变量 (`MVCAM_COMMON_RUNENV`) 与配置文件联动加载。

### 2. 多线程安全 (`flash_measure/ui/main_window.py`)
1. **工作线程直接读取 PyQt 控件**：`CameraGrabThread` 调用 `self._process_frame_in_worker()`，该函数内部直接读取 `self.chk_realtime_calib.isChecked()`、`self.chk_realtime.isChecked()`、`self.combo_mode.currentIndex()`、`self.spin_conf.value()`、`self.combo_imgsz.currentText()`、`self.combo_ng_mode.currentData()`、`self.chk_undistort.isChecked()`、`self.chk_crosshair.isChecked()`，违反 Qt 线程安全规范。
2. **线程退出粗糙**：`stop()` 仅 `self.wait(1500)` 无条件继续关闭相机，若取流或 YOLO 推理尚未结束可能引发崩溃或超时无异常提示。
3. **预览队列与逐件检测混淆**：仅有 `_latest_pkg` 覆盖式缓存，无法保证工业逐件检测模式下“每次触发必有独立编号与独立结果、队列满时报警不丢任务”。

### 3. 标定系统 (`telecentric_calib.py` & `homography_calib.py`)
1. **概念混淆与缺少校验**：单张棋盘格 `mm/px` 快速估算与多角度内参标定、平面 Homography 标定在 UI 中缺少明确区分；`user_prefs.json` 仅存 `K/D`，未记录相机型号、序列号、分辨率、标定模型与误差，换相机或切分辨率（如 `full` ↔ `bin2`）时未提示不匹配。
2. **多角度样本缺少姿态变化度与质量评估**：仅检查了角点网格大小一致。

### 4. 亚像素算法与 `FlashAnalyzer` (`subpixel_edge.py` & `flash_analyzer.py`)
1. **矩形尺寸仍直接依赖 `minAreaRect`**：虽然 `subpixel_edge.py` 已有 `refine_edge_points_subpixel`，但 `FlashAnalyzer` 对矩形仍直接使用 `minAreaRect` 像素宽高乘以 `mm_per_pixel`，未做四边分区 + 法线亚像素精修 + RANSAC 直线拟合求对边距离。
2. **缺少物理坐标体系与标定有效校验**：默认 `0.05 mm/px` 直接当有效物理尺寸；面积/周长未在 Homography 物理坐标下计算；`Roundness` 异常或边缘拟合点不足时未显式标记拟合失败；多孔工件仅输出最多两孔中心距，缺少逐孔编号/坐标/残差。
3. **公差关闭时的误导性状态**：关闭公差时 `_eval_item` 把实测值当成标准值并将 `is_ok` 设为 `True`，UI 显示绿色 `OK` 极易误导。应明确区分 `OK` / `NG` / `MEASURED` / `ERROR` / `CALIBRATION_REQUIRED`。

### 5. CAD 预览与操作模式 (`cad_preview.py` & `main_window.py`)
1. **CAD 绘图仅用像素坐标**：缺少 mm 标尺、长宽/孔径/孔距标注、拟合直线/圆叠加、选中工件高亮及标准/实测对照。
2. **缺少明确的操作模式与 `main.py` 入口**：需整合 5 种明确操作模式（连续预览、一键闪测、软触发单次、连续逐件检测、本地图像分析）并提供根级 `main.py`。

---

## 四、修改计划与兼容性保护策略

1. 保持原有类与方法名完全兼容（`HikMVSCamera`, `FlashAnalyzer`, `WorkpieceResult`, `MeasureItemResult`, `ToleranceSpec`, `CADPreviewWidget`, `FlashMeasureWindow`），新增参数均提供默认值。
2. 保留全部 YOLO、NG 专项分析、模板匹配、Recipe、CSV 与虚拟相机功能。
3. 修复后分阶段通过 `pytest` 回归测试、合成边缘亚像素精度测试、30+ 姿态精度测试、UI 冒烟测试及真实 `MV-CE200-10GM` 在线验证。
