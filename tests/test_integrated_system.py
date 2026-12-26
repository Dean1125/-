"""Camera & batch flash analyzer tests."""

import numpy as np
from flash_measure.camera import VirtualMockCamera, create_camera, generate_flash_test_image
from flash_measure.engine import FlashAnalyzer


def test_virtual_mock_camera_modes():
    cam = create_camera("mock", {"width": 1024, "height": 768, "random_seed": 42})
    assert isinstance(cam, VirtualMockCamera)
    assert cam.open()
    cam.output_mode = "good_part"
    f1 = cam.software_trigger()
    assert f1.frame_id == 1
    assert f1.width == 1024 and f1.height == 768
    cam.output_mode = "ng_part"
    f2 = cam.software_trigger()
    assert f2.frame_id == 2
    assert cam.get_last_ground_truth().is_ng
    cam.close()


def test_legacy_batch_flash_analyzer():
    img = generate_flash_test_image()
    analyzer = FlashAnalyzer(mm_per_pixel=0.05, check_tolerance=True)
    results = analyzer.analyze(img)
    assert len(results) == 4
    assert sum(1 for r in results if not r.is_ok) >= 1
