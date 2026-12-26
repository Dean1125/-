# Vispec Workstation v1.0 — 多线程、相机采集与 20MP 性能审计报告

> **目标硬件**：Hikrobot MV-CE200-10GM（GigE，5472×3648 ≈ 20MP，Mono8 单帧 ~19.96 MB）。

---

## 1. 相机系统与图像采集审计（`camera_base.py` / `hik_mvs_camera.py` / `mock_camera.py`）

### 1.1 生命周期与 SDK 资源管理
- **已做好部分**：`HikMVSCamera` 具备 `_io_lock`（`RLock`）、打开失败时的 `try/except` 清理（`CloseDevice` + `DestroyHandle`）、幂等 `close()`（`hik_mvs_camera.py:634-664`）、GigE 最佳包大小设置、以及 `Mono8/BGR8/RGB8/Mono10/Mono12/Mono10Packed/Mono12Packed/Bayer8` 严格解码与未知格式拒收。
- **已确认问题与潜在风险**：

#### [CAM-01] `CameraFrame.to_gray_uint8()` / `to_gray_float32()` 漏处理 `Mono10`、`Mono10Packed`、`Mono16` 导致高位截断回绕
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/camera/camera_base.py:46-61`
- **代码证据**：
  ```python
  if fmt in ("Mono12", "Mono12Packed") and img.dtype == np.uint16:
      return np.clip((img.astype(np.float32) / 4095.0) * 255.0, 0, 255).astype(np.uint8)
  ...
  return img.astype(np.uint8, copy=False)
  ```
- **问题分析**：`HikMVSCamera._decode_pixel_buffer()` 已正确返回 `uint16` 的 `Mono10`、`Mono10Packed`、`Mono16`；但一旦调用 `CameraFrame.to_gray_uint8()` 或 `to_bgr_uint8()`，这些格式全部漏掉分支而直接执行 `img.astype(np.uint8)`（按 256 取模截断！例如 10-bit 像素值 256 变成 0、511 变成 255），图像完全花屏、边缘测量彻底错误。
- **整改建议**：补全 `Mono10`/`Mono10Packed`（`/ 1023.0 * 255.0`）和 `Mono16`（`/ 65535.0 * 255.0`）分支，并在 `to_gray_float32()` 中保持对应位深归一化。
- **验证方法**：新增 `Mono10`/`Mono10Packed`/`Mono16` 端到端 `CameraFrame` 转换单测（输入 0、512、1023 等值验证单调映射到 0~255）。

#### [CAM-02] `get_frame()` 未校验 `nFrameLen <= self._payload_size` 即构造 ctypes 视图，且软触发前未清空旧缓存帧
- **风险等级**：`P1`（已确认问题 / 潜在风险）
- **相关文件**：`flash_measure/camera/hik_mvs_camera.py:518-534, 545-576`
- **代码证据**：
  1. 第 551 行：`raw = np.ctypeslib.as_array(self._data_buf, shape=(int(st_frame.nFrameLen),))` —— 若相机侧像素格式/ROI 动态变化导致 `nFrameLen > self._payload_size`，此处越界读取内存。
  2. 第 525 行：`MV_CC_ConvertPixelTypeEx` 分支直接使用 `self._data_buf` 而非入参 `raw`。
  3. 第 568-575 行：`software_trigger()` 在连续取流切换至 `TriggerMode=ON` 后直接下发 `TriggerSoftware` 并 `get_frame()`，未清空 SDK 内部残留的连续帧队列，首次触发可能取到切换前的旧帧。
- **整改建议**：增加 `if st_frame.nFrameLen > self._payload_size: raise CameraError(...)`；切软触发前清空驱动帧缓存（如 `MV_CC_ClearImageBuffer` 或短超时排空）；并考虑对接 `MV_CC_RegisterExceptionCallBack` 实现 GigE 断线感知与自动重连。

#### [CAM-03] 图像内存所有权分析（已确认安全点与隐患点）
- **安全点**：`HikMVSCamera._decode_pixel_buffer()` 对所有返回数组均调用 `.copy()`（或 `cv2.cvtColor` 返回新内存），`bgr_to_qimage()` 返回 `QImage(...).copy()`，因此 **SDK 缓冲区复用不会覆盖下游 NumPy 数组，NumPy 释放也不会导致 `QImage` 悬空指针**。
- **隐患点**：`hik_mvs_camera.py` 未调用 MVS v4.x 推荐的全局 `MV_CC_Initialize()` / `MV_CC_Finalize()`（待在当前 MVS 版本实测确认是否必需）；且 `closeEvent` 在工作线程停止超时时仍强制调用 `self._hik_cam.close()`（见下节 `[CONC-03]`）。

---

## 2. 多线程、任务调度与并发安全审计

### [CONC-01] UI 主线程与 `CameraGrabThread` 无锁并发共享同一个 `FrameProcessor` 实例
- **风险等级**：`P0`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:366, 1383, 1549, 1993`、`flash_measure/workers/vispec_worker.py:267-284, 348, 395, 418`
- **代码证据**：
  - `main_window.py:366` 创建单一实例 `self._processor = FrameProcessor()`，并在 `main_window.py:1383` 将其直接传给后台线程 `CameraGrabThread(..., processor=self._processor)`；
  - 后台线程在 `vispec_worker.py:395, 418` 调用 `self.processor.process(...)`；
  - 与此同时，UI 主线程在 `main_window.py:1993`（`_run_flash_measure`）和 `1549`（离线 `_trigger_single_measure`）直接调用 `self._processor.process(...)`！
  - `FrameProcessor.process()` 内部直接改写 `self.analyzer.mm_per_pixel`、`self.analyzer.tolerances`、`self.analyzer.manual_thresh`、`self.analyzer._tmp_already_undistorted`、`self.ng_analyzer.*`、`self._map1/_map2`，**全程无锁保护**。
- **影响范围**：实时取流期间只要点击“一键闪测”、拖动阈值滑块、切换 NG 模式或勾选参数，双线程同时读写同一个 `FlashAnalyzer` 状态，可能导致**串参、测出错误尺寸、甚至状态错乱崩溃**；同时主线程调用 `process()` 会直接阻塞 PyQt5 事件循环。
- **整改建议**：
  1. 短期止血：在 `FrameProcessor` 内加处理互斥锁，或将预览/主线程重算彻底移出共享实例（各自独立实例或全部经工作线程异步执行）；
  2. 中期目标：拆分为“预览处理线程”与“正式测量任务线程”，UI 主线程严禁直接调用 `process()`。
- **验证方法**：编写并发压力测试（实时取流 + 高频修改阈值/触发一键闪测 100 次），确认无参数串扰与界面卡顿。

### [CONC-02] 停止逐件线程时直接丢弃 FIFO 队列中已接受但未执行的正式测量任务
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/workers/vispec_worker.py:384-401, 436-445`、`flash_measure/ui/main_window.py:1564-1570`
- **代码证据**：`CameraGrabThread.stop()` 直接置 `self._running = False`，`run()` 退出 `while self._running:` 循环，`_trigger_queue` 中尚未出队的 `(task_id, pre_frame, snap)` 全部静默丢失，既不完成处理也不向 UI/历史记录发出 `CANCELLED` 通知。
- **整改建议**：引入 `RUNNING -> DRAINING(正常停止) / CANCELLING(紧急停止) -> STOPPED` 状态机：正常停止先拒收新任务并排空已入队任务；紧急停止则排空队列并为每个未执行 `task_id` 写入 `CANCELLED` 记录。

### [CONC-03] `closeEvent` 未先停定时器，且线程停止超时后仍强行关闭海康 SDK 句柄
- **风险等级**：`P1`（已确认问题）
- **相关文件**：`flash_measure/ui/main_window.py:2279-2287`
- **代码证据**：
  ```python
  def closeEvent(self, event) -> None:
      exited = self._stop_grab_thread()
      if not exited:
          logger.warning("Grab thread did not stop cleanly before closeEvent")
      if self._hik_cam is not None:
          self._hik_cam.close()
  ```
- **问题分析**：
  1. 若逐件连续定时器 `self._continuous_trigger_timer` 正在运行，`closeEvent` 未先 `stop()` 它；
  2. 若 `_stop_grab_thread()` 超时返回 `False`，意味着后台线程仍在 `MV_CC_GetOneFrameTimeout()` 内部，此时主线程强行 `close()`（调用 `DestroyHandle`）有引发 C/C++ SDK 段错误崩溃的风险（即使有 `_io_lock`，若主线程等锁期间超时或被阻塞也会导致退出卡死）。
- **整改建议**：`closeEvent` 先停止所有 `QTimer`，等待线程正常退出并给足超时保护；若确认超时未退出，记录致命日志并避免破坏正在使用的原生句柄。

### [CONC-04] `ProcessingSnapshot` 为浅不可变，内部 `calib_data` 与 `ToleranceSpec` 仍可变
- **风险等级**：`P2`（潜在风险）
- **相关文件**：`flash_measure/workers/vispec_worker.py:39-66`、`flash_measure/ui/main_window.py:434-435`
- **代码证据**：`ProcessingSnapshot` 使用 `frozen=True`，但 `tolerances=dict(self._tolerances)` 仅浅拷贝外层字典，其值 `ToleranceSpec` 可变；`calib_data=self._calib_data` 直接共享 `CalibrationData` 及内部可变 `np.ndarray`。
- **整改建议**：将 `ToleranceSpec` 设为 `frozen=True`（或不可变元组映射），`CalibrationData` 加载后将其 NumPy 矩阵设为只读 `arr.flags.writeable = False`。

### [CONC-05] `CameraWorker` 与 `MeasurementWorker` 的 `_stop_event.clear()` 竞态（孤立模块遗留）
- **风险等级**：`P2`（潜在风险）
- **相关文件**：`flash_measure/workers/camera_worker.py:40`、`flash_measure/workers/measurement_worker.py:69`
- **代码证据**：`run()` 入口执行 `self._stop_event.clear()`，若调用方在 `start()` 后、`run()` 尚未调度前调用 `stop()`，停止信号会被覆盖丢失。

---

## 3. 20MP (`5472×3648`) 图像性能与内存管理审计

### 3.1 当前已实测基准与热点拆解
- **已观测基准**（本轮审计前在同机 `.venv` 对 20MP Mono8 合成圆环图实测）：
  - 不开启去畸变与背景去划痕：`FrameProcessor.process()` 5 次热身平均 **`62.8 ms`**；
  - 开启跨亮度背景去划痕（`use_bg_clean=True`）：单帧约 **`86.7 ms`**（因新增 20MP `float32` 缩放与 `absdiff`）。
- **尚未实测（待硬件/标准场景基准测试）**：20MP 下同时开启 `use_undistort=True` + `YOLO` + `NGDimensionAnalyzer` + 多工件时的真实端到端阶段耗时与多小时内存趋势。

### 3.2 关键内存与性能热点（源码实证）
1. **`_apply_bg_clean()` 的 20MP `float32` 临时数组**（`vispec_worker.py:100`）：
   - 当光源亮度变化 `abs(gain - 1.0) > 0.05` 时，`bg_ref.astype(np.float32) * gain` 每帧分配 **~80 MB** 临时浮点数组；改为 **256 项 uint8 LUT (`cv2.LUT(bg_ref, lut)`)** 可消除 80 MB 分配并提速数倍（且数学结果等价）。
2. **`FlashAnalyzer.analyze()` 重复实例化 `CameraCalibrator()`**（`flash_analyzer.py:439`）：
   - 若外部调用 `FlashAnalyzer` 且 `already_undistorted=False`，每次调用都会新建 `CameraCalibrator()`，丢弃 `_undistort_map_cache`，每帧重新计算 160 MB `CV_32FC1` remap 表。
3. **软触发路径强制 `to_bgr_uint8()` 造成 3 倍内存膨胀**（`vispec_worker.py:394`）：
   - 连续预览路径（第 406 行）已优化为保持 `Mono8` 2D 数组（~20 MB）；但逐件软触发路径（第 394 行）仍调用 `cframe.to_bgr_uint8()`，把 20 MB 灰度图膨胀为 **60 MB** BGR 图，再在 `FlashAnalyzer` 内转回灰度。
4. **`_inspection_history` 内存无界增长**（`main_window.py:1594-1599`）：
   - 每条历史记录都持有完整 `List[WorkpieceResult]`，而每个 `WorkpieceResult` 持有 20MP 全分辨率 `outer_contour` / `inner_contours` 点集；7×24 连续逐件运行数万件后内存必然持续上涨（且程序崩溃即全丢）。
5. **缺少分阶段性能打点**：当前仅记录 `FrameProcessor.process()` 总耗时 `elapsed_ms`，无法区分取流耗时、解码耗时、去畸变耗时、几何拟合耗时、YOLO 耗时与 UI 刷新耗时。

### 3.3 性能优化原则提醒
- 严禁为了提高帧率而对**正式测量**图像做降采样；
- 预览与正式测量应保持独立预算：预览可复用显示尺度叠加（当前 `_build_display_vis` 最大宽 `1600 px` 方向正确），正式测量必须始终在完整 20MP 原图上执行亚像素与几何拟合；
- 任何优化（包括 LUT、缓存复用或未来局部 C++ 加速）均需先补齐分阶段计时基准，用实测数据驱动，不可盲目归咎 Python/GIL。
