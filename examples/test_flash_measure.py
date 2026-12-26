"""一键闪测批量测量、公差判定与海康 MVS SDK 枚举自检。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flash_measure.camera import HikMVSCamera, generate_flash_test_image
from flash_measure.engine import FlashAnalyzer


def main() -> None:
    # 1. 批量闪测仿真验证（4 个工件：3 OK + 1 NG）
    img = generate_flash_test_image()
    analyzer = FlashAnalyzer(mm_per_pixel=0.05, min_area_px=1500.0, check_tolerance=True)
    results = analyzer.analyze(img)
    print(f"[FlashMeasure] 检测到工件数: {len(results)}")
    for r in results:
        summary = ", ".join(
            f"{it.name}={it.actual_mm:.2f}mm({it.status})"
            if it.actual_mm is not None
            else f"{it.name}=--({it.status})"
            for it in r.items
        )
        print(f"  工件 #{r.part_id} [{r.status}]: {summary}")

    assert len(results) == 4, f"期望 4 个工件，实际 {len(results)}"
    ok_count = sum(1 for r in results if r.status == "OK")
    ng_count = sum(1 for r in results if r.status == "NG")
    assert ok_count == 3 and ng_count == 1, f"期望 3 OK + 1 NG，实际 {ok_count} OK + {ng_count} NG"
    print("[PASS] 批量闪测与公差判定测试通过！")

    # 2. 海康 MVS SDK 枚举测试
    try:
        cam = HikMVSCamera()
        devs = cam.enum_devices()
        print(f"[MVS] 在线海康相机数: {len(devs)}")
        for d in devs:
            print(f"  - [{d.index}] {d.model} | IP={d.ip} | SN={d.serial}")
    except Exception as exc:
        print(f"[MVS] 跳过实机枚举: {exc}")


if __name__ == "__main__":
    main()
