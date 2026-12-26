"""YOLOv8 目标与表面缺陷检测推理引擎。"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class YOLODetection:
    """单个 YOLO 检测结果。"""

    label: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    center_px: Tuple[float, float]


class YOLODefectInspector:
    """基于 ultralytics YOLO 的工业目标与缺陷检测器（自动优先使用 CUDA GPU）。"""

    def __init__(self, weights_path: str):
        from flash_measure.camera.hik_mvs_camera import NATIVE_DLL_INIT_LOCK

        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到 YOLO 权重文件: {path}")
        self.weights_path = str(path)
        with NATIVE_DLL_INIT_LOCK:
            from ultralytics import YOLO

            self.model = YOLO(self.weights_path)

    def predict(
        self,
        bgr_image: np.ndarray,
        conf: float = 0.35,
        imgsz: int = 1280,
    ) -> List[YOLODetection]:
        """执行单帧推理并输出标准检测框列表。"""
        preds = self.model.predict(
            bgr_image,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )
        detections: List[YOLODetection] = []
        for pred in preds:
            names = pred.names
            for box in pred.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                detections.append(
                    YOLODetection(
                        label=str(names.get(cls_id, cls_id)),
                        confidence=score,
                        bbox_xyxy=(x1, y1, x2, y2),
                        center_px=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    )
                )
        return detections

    @staticmethod
    def draw_overlay(
        bgr_image: np.ndarray,
        detections: List[YOLODetection],
    ) -> np.ndarray:
        """在图像上叠加 YOLO 检测框与类别置信度标签（自适应高分辨率）。"""
        vis = bgr_image.copy() if bgr_image.ndim == 3 else cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
        w_img = vis.shape[1]
        line_thick = max(2, w_img // 650)
        font_scale = max(0.7, w_img / 1700.0)
        font_thick = max(2, w_img // 950)

        for d in detections:
            x1, y1, x2, y2 = d.bbox_xyxy
            box_color = (0, 165, 255)  # 橙色区分亚像素轮廓的绿/红
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, line_thick)
            text = f"{d.label} {d.confidence:.2f}"
            ty = max(int(30 * font_scale), y1 - 8)
            cv2.putText(vis, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick + 3, cv2.LINE_AA)
            cv2.putText(vis, text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, box_color, font_thick, cv2.LINE_AA)
        return vis
