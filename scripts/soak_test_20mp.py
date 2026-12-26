"""20MP 7×24 长时间拷机稳定性与内存漂移测试脚本（支持实机与仿真）。"""

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_measure.workers.vispec_worker import FrameProcessor, ProcessingSnapshot


def run_soak(iterations: int = 100, duration_hours: float = 0.0, use_real_cam: bool = False) -> dict:
    w, h = 5472, 3648
    fp = FrameProcessor()
    bg_ref = np.full((h, w), 220, dtype=np.uint8)
    fp.set_bg_reference(bg_ref)
    snap = ProcessingSnapshot(
        realtime_measure=True,
        use_bg_clean=True,
        dark_on_light=True,
        mm_per_pixel=0.005,
        calibration_verified=True,
    )

    synth_img = np.full((h, w), 240, dtype=np.uint8)
    cv2.circle(synth_img, (2736, 1824), 1000, 25, -1)
    cv2.circle(synth_img, (2736, 1824), 500, 240, -1)

    cam = None
    if use_real_cam:
        from flash_measure.camera.hik_mvs_camera import HikMVSCamera

        cam = HikMVSCamera()
        cam.open(device_index=0, exposure_us=5451.0, stream_mode="full", trigger_mode=True)

    tracemalloc.start()
    t_start = time.perf_counter()
    deadline = t_start + duration_hours * 3600.0 if duration_hours > 0 else float("inf")
    latencies = []
    mem_samples_mb = []
    errors = 0
    done = 0

    try:
        while done < iterations and time.perf_counter() < deadline:
            done += 1
            try:
                if cam is not None:
                    cframe = cam.software_trigger(timeout_ms=2500)
                    frame = cframe.image if cframe.pixel_format == "Mono8" else cframe.to_bgr_uint8()
                else:
                    frame = synth_img
                t0 = time.perf_counter()
                pkg = fp.process(frame, snap, task_id=done, force_measure=True)
                dt = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt)
                if done == 1 or done % 10 == 0 or done == iterations:
                    cur, _ = tracemalloc.get_traced_memory()
                    mem_samples_mb.append(cur / (1024.0 * 1024.0))
            except Exception:
                errors += 1
    finally:
        if cam is not None:
            cam.close()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    report = {
        "iterations_completed": done,
        "errors": errors,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "max_latency_ms": round(float(np.max(latencies)), 2) if latencies else 0.0,
        "peak_traced_mb": round(peak / (1024.0 * 1024.0), 2),
        "mem_trend_mb": [round(m, 2) for m in mem_samples_mb],
        "passed": errors == 0 and done > 0,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vispec 20MP Soak Test")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--duration-hours", type=float, default=0.0)
    parser.add_argument("--real-cam", action="store_true")
    args = parser.parse_args()
    rep = run_soak(iterations=args.iterations, duration_hours=args.duration_hours, use_real_cam=args.real_cam)
    sys.exit(0 if rep["passed"] else 1)
