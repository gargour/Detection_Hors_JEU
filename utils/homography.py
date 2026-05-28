import cv2
import numpy as np

PITCH_W, PITCH_H = 105.0, 68.0
SCALE = 8

OUT_W = int(PITCH_W * SCALE)
OUT_H = int(PITCH_H * SCALE)

class Homography:
    def __init__(self):
        self.H    = None
        self.Hinv = None

    def calibrate(self, frame):
        success = self._try_grass_mask(frame)
        if not success:
            self._fallback(frame)
        self.Hinv = np.linalg.inv(self.H)
        return True

    def _try_grass_mask(self, frame):
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (30, 35, 35), (90, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25,25), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 0.2 * frame.shape[0] * frame.shape[1]:
            return False
        peri   = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        if len(approx) < 4:
            x, y, w, h = cv2.boundingRect(largest)
            pts4 = np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        else:
            pts4 = approx.reshape(-1, 2)[:4].astype(np.float32)
        return self._set_H(pts4)

    def _fallback(self, frame):
        h, w = frame.shape[:2]
        pts4 = np.float32([[0,0],[w,0],[w,h],[0,h]])
        self._set_H(pts4)

    def _set_H(self, pts4):
        dst = np.float32([[0,0],[OUT_W,0],[OUT_W,OUT_H],[0,OUT_H]])
        s = pts4.sum(axis=1)
        d = np.diff(pts4, axis=1).ravel()
        ordered = np.float32([
            pts4[np.argmin(s)],
            pts4[np.argmin(d)],
            pts4[np.argmax(s)],
            pts4[np.argmax(d)]
        ])
        self.H, _ = cv2.findHomography(ordered, dst)
        return self.H is not None

    def project(self, point_img):
        """(x,y) camera -> (x,y) plan 2D"""
        if self.H is None:
            return None
        pt   = np.float32([[point_img]])
        proj = cv2.perspectiveTransform(pt, self.H)[0][0]
        x = int(np.clip(proj[0], 0, OUT_W))
        y = int(np.clip(proj[1], 0, OUT_H))
        return x, y

    def make_canvas(self):
        canvas = np.full((OUT_H, OUT_W, 3), (34, 139, 34), dtype=np.uint8)
        cv2.rectangle(canvas, (2,2), (OUT_W-3, OUT_H-3), (255,255,255), 2)
        cv2.line(canvas, (OUT_W//2, 0), (OUT_W//2, OUT_H), (255,255,255), 2)
        cv2.circle(canvas, (OUT_W//2, OUT_H//2), int(9.15*SCALE), (255,255,255), 2)
        return canvas