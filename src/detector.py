# src/detector.py
import numpy as np
import cv2
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium
from rfdetr.util.coco_classes import COCO_CLASSES

# COCO class name for phone is "cell phone" (index 67 in standard COCO order)
# We'll look up its id from COCO_CLASSES to be robust across libs.
CELL_PHONE_NAME = "cell phone"
CELL_PHONE_ID = next(k for k, v in COCO_CLASSES.items() if v == CELL_PHONE_NAME)
PERSON_ID = next(k for k, v in COCO_CLASSES.items() if v == "person")

class RfDetrDetector:
    def __init__(
        self,
        size="nano",           # 'nano' | 'small' | 'medium'
        resolution=672,        # must be divisible by 56 for RF-DETR
        threshold=0.35,
        optimize=True
    ):
        if size == "nano":
            self.model = RFDETRNano(resolution=resolution)
        elif size == "small":
            self.model = RFDETRSmall(resolution=resolution)
        elif size == "medium":
            self.model = RFDETRMedium(resolution=resolution)
        else:
            raise ValueError("size must be nano|small|medium")

        if optimize:
            self.model.optimize_for_inference()  # ~2× faster on many setups

        self.threshold = threshold

    def detect(self, frame_bgr):
        # RF-DETR expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        dets = self.model.predict(frame_rgb, threshold=self.threshold)
        # dets has .xyxy (Nx4), .confidence (N,), .class_id (N,)
        boxes = dets.xyxy.astype(float)
        scores = dets.confidence.astype(float)
        classes = dets.class_id.astype(int)

        persons, phones = [], []
        # COCO 'person' id is 0 in standard COCO ordering
        for box, score, cls in zip(boxes, scores, classes):
            if cls == PERSON_ID:
                persons.append((box, float(score)))
            elif cls == CELL_PHONE_ID:
                phones.append((box, float(score)))
        return persons, phones
#python src/infer.py --input test/20250718_150650_075a44fc.mp4  --output out.mp4   --report report.csv  --summary summary.md   --rfdetr_size nano --resolution 672 --conf_phone 0.35 --conf_person 0.35