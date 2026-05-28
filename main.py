"""
Usage:
    python main.py --video path/to/video.mp4 [--team 0] [--right]

Pipeline :
  1. YOLO detecte joueurs + ballon sur la frame camera originale
  2. Pieds de chaque joueur projetes en 2D via homographie
  3. Analyse hors-jeu sur coordonnees 2D
  4. Output : video cote-a-cote (camera annotee | plan 2D)
"""
import argparse, cv2, sys, os
sys.path.insert(0, os.path.dirname(__file__))

from models.detector  import Detector
from models.tracker   import Tracker
from utils.homography import Homography
from utils.offside    import OffsideAnalyzer
from utils.visualizer import draw_camera, draw_canvas, combine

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
    assert cap.isOpened(), f"Impossible d ouvrir : {args.video}"

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base, _ = os.path.splitext(args.video)
    out_path = base + "_result.mp4"

    ret, first = cap.read()
    assert ret

    # Calibration automatique
    print("Calibration du terrain...")
    homo = Homography()
    homo.calibrate(first)
    print("OK")

    # Taille output = camera + canvas cote a cote
    sample_combined = combine(first, homo.make_canvas())
    oh, ow = sample_combined.shape[:2]

    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    detector = Detector()
    tracker  = Tracker()
    analyzer = OffsideAnalyzer(args.team, args.right)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(f"\nTraitement {total} frames -> {out_path}\n")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Detection sur frame camera
        dets   = detector.detect(frame)
        tracks = tracker.update(frame, dets)

        # 2. Ballon
        ball_img = get_ball_img(dets)
        ball_2d  = homo.project(ball_img) if ball_img else None
        analyzer.update_ball(ball_2d)

        # 3. Projeter pieds en 2D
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

        # 4. Analyse hors-jeu
        result = analyzer.analyze(players_2d)

        # 5. Rendu
        cam_ann    = draw_camera(frame, tracks, foot_pts_img, result, homo)
        canvas_ann = draw_canvas(homo.make_canvas(), players_2d, ball_2d, result)
        out_frame  = combine(cam_ann, canvas_ann)
        writer.write(out_frame)

        if frame_idx % 100 == 0:
            print(f"  {frame_idx}/{total} frames...")
        if result["verdict"] == "HORS-JEU":
            print(f"  [frame {frame_idx}] HORS-JEU -> joueurs {result['offside_players']}")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"\nTermine ! -> {out_path}")

if __name__ == "__main__":
    main()