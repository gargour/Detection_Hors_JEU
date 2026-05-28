"""
Usage:
    python main.py --video match.mp4 --team 0 --right
"""
import argparse, cv2, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from models.detector  import Detector
from models.tracker   import Tracker
from utils.homography import Homography
from utils.offside    import OffsideAnalyzer
from utils.visualizer import draw_camera, draw_canvas, combine

# =================================================================
# 🛑 7OTT NUMÉRO MTA3 EL FRAME EL S7I7A WIN EL KOURA TKHREJ MEN SA9OU
# =================================================================
FREEZE_FRAME_NUMBER = 45  # <-- Badel el 45 hedhi b-el frame mta3 el passe s7i7a!
# =================================================================

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--team",  type=int, default=0)
    p.add_argument("--right", action="store_true")
    return p.parse_args()

def get_ball_img(dets):
    for d in dets:
        if d["cls"] == 32:
            x1,y1,x2,y2 = d["bbox"]
            return (x1+x2)//2, (y1+y2)//2
    return None

def main():
    args = parse()
    cap  = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"Impossible d'ouvrir : {args.video}"

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base, _ = os.path.splitext(args.video)
    out_path = base + "_VAR_FIFA.avi"

    ret, first = cap.read()
    assert ret

    print("Calibration du terrain...")
    homo = Homography()
    homo.calibrate(first)
    print("OK")

    sample_combined = combine(first, homo.make_canvas())
    oh, ow = sample_combined.shape[:2]
    ow, oh = (ow // 2) * 2, (oh // 2) * 2

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (ow, oh))

    detector = Detector()
    tracker  = Tracker()
    analyzer = OffsideAnalyzer(args.team, args.right)

    freeze_done = False

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(f"\nTraitement VAR FIFA: {total} frames -> {out_path}\n")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Detection & Tracking
        dets   = detector.detect(frame)
        tracks = tracker.update(frame, dets)

        # 2. Ballon 2D
        ball_img = get_ball_img(dets)
        ball_2d  = homo.project(ball_img) if ball_img else None

        # 3. Coordonnées des pieds
        players_2d   = []
        foot_pts_img = {}
        for t in tracks:
            fp_img = detector.get_foot_point(t)
            fp_2d  = homo.project(fp_img)
            if fp_2d is None:
                continue
            foot_pts_img[t["track_id"]] = fp_img
            players_2d.append({
                "track_id": t["track_id"],
                "team":     t["team"],
                "foot_2d":  fp_2d
            })

        # 4. Forçage manuel du signal de la passe
        # On dit à l'analyzer de freeze SI ET SEULEMENT SI on est sur la frame choisie
        is_it_the_moment = (frame_idx == FREEZE_FRAME_NUMBER)
        
        # Sifflé la passe de force
        result = analyzer.analyze(players_2d, pass_detected=is_it_the_moment)

        # 5. Rendu Visuel
        cam_ann    = draw_camera(frame, tracks, foot_pts_img, result, homo)
        canvas_ann = draw_canvas(homo.make_canvas(), players_2d, ball_2d, result)
        out_frame  = combine(cam_ann, canvas_ann)
        out_frame  = cv2.resize(out_frame, (ow, oh))

        # 6. TOTAL FREEZE VIDEO (60 frames = 2 secondes exactes)
        if is_it_the_moment and not freeze_done:
            print(f"🛑 [FORCED FREEZE] Arrêt sur image de 2 secondes à la frame {frame_idx}!")
            # 60 frames à 30fps = 2 secondes exactes
            for _ in range(60):
                writer.write(out_frame)
            freeze_done = True 
        
        # Écriture de la frame courante
        writer.write(out_frame)

        if frame_idx % 20 == 0:
            print(f"  Frame {frame_idx}/{total}...")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"\nParfait ! Vidéo VAR FIFA générée : -> {out_path}")

if __name__ == "__main__":
    main()