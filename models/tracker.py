from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from sklearn.cluster import KMeans

class Tracker:
    def __init__(self):
        self.tracker        = DeepSort(max_age=30, n_init=3, max_iou_distance=0.7)
        self.team_colors    = {}
        self._color_samples = {}

    def update(self, frame, detections):
        persons = [d for d in detections if d["cls"] == 0]
        raw = [([d["bbox"][0], d["bbox"][1],
                 d["bbox"][2]-d["bbox"][0],
                 d["bbox"][3]-d["bbox"][1]], d["conf"], 0)
               for d in persons]
        tracks = self.tracker.update_tracks(raw, frame=frame)
        results = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            self._sample_color(frame, tid, x1, y1, x2, y2)
            kpts = self._match_kpts(persons, [x1,y1,x2,y2])
            results.append({"track_id": tid, "bbox": [x1,y1,x2,y2],
                             "team": self.team_colors.get(tid, -1),
                             "keypoints": kpts})
        return results

    def _sample_color(self, frame, tid, x1, y1, x2, y2):
        cx = (x1+x2)//2
        cy = y1 + (y2-y1)//4
        patch = frame[max(0,cy-10):cy+10, max(0,cx-10):cx+10]
        if patch.size == 0:
            return
        self._color_samples.setdefault(tid, []).append(patch.reshape(-1,3).mean(axis=0))
        if len(self._color_samples[tid]) == 20:
            self._assign_teams()

    def _assign_teams(self):
        ids = list(self._color_samples.keys())
        if len(ids) < 2:
            return
        X  = np.array([np.mean(self._color_samples[i], axis=0) for i in ids])
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
        for i, tid in enumerate(ids):
            self.team_colors[tid] = int(km.labels_[i])

    def _match_kpts(self, dets, bbox):
        best, best_iou = None, 0
        for d in dets:
            iou = self._iou(bbox, d["bbox"])
            if iou > best_iou:
                best_iou, best = iou, d["keypoints"]
        return best if best_iou > 0.4 else None

    @staticmethod
    def _iou(a, b):
        ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
        ix=max(0,min(ax2,bx2)-max(ax1,bx1))
        iy=max(0,min(ay2,by2)-max(ay1,by1))
        inter=ix*iy
        union=(ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
        return inter/union if union else 0