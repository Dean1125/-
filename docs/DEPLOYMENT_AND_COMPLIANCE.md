# Vispec Workstation v1.0 — 商业部署、环境锁定与许可证合规指南

---

## 一、运行环境与依赖锁定

1. **开发验证环境 vs 生产交付环境**：
   - 当前开发机使用 Python 3.15（精确版本快照已锁定于 [requirements-lock.txt](../requirements-lock.txt)）。
   - **生产交付建议**：迁移至长期支持版本 **Python 3.10.x 或 3.11.x LTS** 后，在纯净虚拟环境中重新执行 `pip freeze > requirements-lock.txt` 并进行离线 Wheel 归档。
2. **目标机前置条件（纯净 Windows 机器）**：
   - 仅需安装 **海康机器人 MVS Runtime**（保证 `MvCameraControl.dll` 与环境变量 `MVCAM_COMMON_RUNENV` 就绪），无需安装 IDE 或 Python 开发工具。
   - 驱动自动按 `显式路径 -> MVS_SDK_DIR -> config/machine_config.yaml -> MVCAM_COMMON_RUNENV -> 标准目录` 查找 `MvImport`，无任何个人路径硬编码。

---

## 二、安装目录与用户数据目录分离

为支持将软件安装到只读系统目录（如 `C:\Program Files\Vispec`）：

- **解析规则**（见 [config_loader.py](../flash_measure/config_loader.py) `resolve_data_dir()`）：
  1. 若设置了环境变量 `VISPEC_DATA_DIR`，优先使用该目录；
  2. 否则若安装目录本身可写（绿色便携版 / 开发工作区），沿用安装目录以保持零配置兼容；
  3. 否则（只读 `Program Files`），自动将 `user_prefs.json`、`calibration.json`、`inspection_history.db`（SQLite WAL）、`bg_reference.png` 与导出 CSV 写入 **`%ProgramData%\Vispec\`**。

---

## 三、对外商业闭源销售许可证合规清单

| 依赖组件 | 当前许可证 | 闭源商业销售风险 | 商业化处理建议（二选一） |
|---|---|---|---|
| **PyQt5** | **GPL v3 / 商业授权** | 高（GPL 要求衍生软件开源） | 1. 购买 Riverbank Computing PyQt5 商业授权；<br>2. **迁移至官方 PySide6（LGPL v3）**，动态链接允许闭源商业分发。 |
| **Ultralytics (YOLOv8)** | **AGPL-3.0 / 企业授权** | 高（AGPL 传染性最强） | 1. 购买 Ultralytics 商业授权；<br>2. **替换为 ONNX Runtime（MIT）+ 自研训练权重**，移除 `ultralytics` 运行时依赖。 |
| **OpenCV (`opencv-python`)** | Apache 2.0 | 低（商业友好） | 保留组件声明与 LICENSE 文本即可。 |
| **NumPy / PyYAML / Pytest** | BSD / MIT | 低（`pytest` 仅开发测试使用，打包已排除） | 保留版权声明即可。 |
| **海康 MVS SDK / Runtime** | 厂商专有 SDK | 需随海康相机硬件配套使用 | 目标机通过海康官方 MVS 安装包部署。 |

---

## 四、出厂前 8–24 小时拷机与计量验收清单

1. **打包验证**：运行 `scripts\build_package.ps1` 生成独立包并在无 Python 环境的干净 Windows 机启动验证。
2. **20MP 长时间拷机**：
   - 离线 20MP 内存/耗时漂移预演：`python scripts/soak_test_20mp.py --iterations 500`
   - 接实机 8~24 小时拷机：`python scripts/soak_test_20mp.py --iterations 100000 --duration-hours 24 --real-cam`
   - 验收标准：`errors == 0`，`mem_trend_mb` 无持续线性泄漏，延迟稳定。
3. **实机计量建档**：
   - 使用 2mm 精密棋盘格在 `MV-CE200-10GM` 完成 12+ 角度内参 + 平面 Homography 正式标定并保存 `data/calibration.json`；
   - 使用可溯源标准规块（及典型零件如 M4 六角螺母）在视野 **9 点位 × 多旋转角度** 实测，归档误差统计与重复性报告。
