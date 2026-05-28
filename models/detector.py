from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, conf_person=0.4, conf_ball=0.25):
        # Modele pose pour les joueurs
        self.pose_model = YOLO("yolov8x-pose.pt")
        # Modele standard pour le ballon (class 32 = sports ball)
        self.det_model  = YOLO("yolov8x.pt")
        self.conf_person = conf_person
        self.conf_ball   = conf_ball

    def detect(self, frame):
        dets = []

        # Joueurs via pose
        r_pose = self.pose_model(frame, conf=self.conf_person, verbose=False)[0]
        for i, box in enumerate(r_pose.boxes):
            if int(box.cls[0]) != 0:
                continue
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            kpts = None
            if r_pose.keypoints is not None:
                kpts = r_pose.keypoints.data[i].cpu().numpy()
            dets.append({"bbox":[x1,y1,x2,y2],
                         "conf": float(box.conf[0]),
                         "cls": 0,
                         "keypoints": kpts})

        # Ballon via detection standard
        r_det = self.det_model(frame, conf=self.conf_ball,
                                classes=[32], verbose=False)[0]
        for box in r_det.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            dets.append({"bbox":[x1,y1,x2,y2],
                         "conf": float(box.conf[0]),
                         "cls": 32,
                         "keypoints": None})
        return dets

    def get_foot_point(self, det):
        kpts = det.get("keypoints")
        x1,y1,x2,y2 = det["bbox"]
        if kpts is not None:
            la, ra = kpts[15], kpts[16]
            cands = [a for a in [la,ra] if a[2] > 0.3]
            if cands:
                foot = max(cands, key=lambda a: a[1])
                return int(foot[0]), int(foot[1])
        return (x1+x2)//2, y2