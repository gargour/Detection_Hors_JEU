from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, model_path="yolov8x-pose.pt", conf=0.4):
        self.model = YOLO(model_path)
        self.conf  = conf

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        dets = []
        for i, box in enumerate(results.boxes):
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            kpts = None
            if results.keypoints is not None and cls == 0:
                kpts = results.keypoints.data[i].cpu().numpy()
            dets.append({"bbox": [x1,y1,x2,y2], "conf": float(box.conf[0]),
                         "cls": cls, "keypoints": kpts})
        return dets

    def get_foot_point(self, det):
        """Retourne (x,y) du pied dans l image camera."""
        kpts = det.get("keypoints")
        x1, y1, x2, y2 = det["bbox"]
        if kpts is not None:
            la, ra = kpts[15], kpts[16]
            cands = [a for a in [la, ra] if a[2] > 0.3]
            if cands:
                foot = max(cands, key=lambda a: a[1])
                return int(foot[0]), int(foot[1])
        return (x1+x2)//2, y2