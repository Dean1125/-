# Vispec Workstation v1.0 — 工业机器视觉精密闪测系统 (`E:\检测仪`)

面向 **海康机器人 GigE/USB 工业相机（如 `MV-CE200-10GM` 2000万像素黑白相机）** 与 **无硬件虚拟仿真相机** 的精密影像闪测软件系统。

---

## 一、快速启动

```powershell
cd E:\检测仪
python main.py
# 或使用项目独立虚拟环境直接启动：
.\.venv\Scripts\python.exe main.py
# 或双击：
E:\检测仪\run_flash_ui.bat
```
> `app.py` 与 `main.py` 均已内置中文路径 Qt5 插件自举与依赖虚拟环境自动切换。

---

## 二、核心功能（v1.0）

1. **海康 MVS 实机驱动 (`HikMVSCamera`)**：支持配置/环境变量/常见路径自动查找 `MvImport`，严格解码 `Mono8`、`Mono10/12`、`Mono10/12Packed`、`RGB8/BGR8`、`Bayer`，支持全画幅/Bin2/1080P/720P 画幅验证与真软触发 (`TriggerSoftware`)。
2. **完整虚拟仿真相机 (`VirtualMockCamera`)**：支持物理针孔畸变投影、棋盘格序列、标准矩形多孔件、阶梯法兰盘、圆环、六角螺母及超差 NG 样本。
3. **三级标定体系**：快速像素当量估算 + 多角度张正友内参/畸变标定 + 测量平面 `Homography` 标定（含相机型号/序列号/分辨率严格校验）。
4. **亚像素几何测量与形位公差**：法线抛物线亚像素定位 + RANSAC 直线/圆拟合，支持矩形长宽、六角螺母对边宽 `S`/对角长 `e`、圆环内外径/壁厚/同心度、多孔中心距，严格区分 `OK / NG / MEASURED / ERROR / CALIBRATION_REQUIRED`。
5. **Vispec 三栏工作台与 5 种工作模式**：连续预览、一键闪测、软触发单次、逐件连续检测（FIFO 队列不丢任务）、本地图像分析，集成白色物理坐标 CAD 预览、YOLO 缺陷检测、NG 专项分析、Recipe 与 UTF-8-SIG CSV 报表导出。

---

## 三、运行自动化测试与自检

```powershell
cd E:\检测仪
# 运行全部自动化测试（相机、亚像素合成边缘、精度与公差、UI 线程安全）
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 运行端到端标定与精度自检（生成 JSON / CSV 报告）
.\.venv\Scripts\python.exe tests/self_test.py

# 运行经典批量闪测与海康设备枚举自检
.\.venv\Scripts\python.exe examples/test_flash_measure.py
```
