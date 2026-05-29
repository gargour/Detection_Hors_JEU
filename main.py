import cv2
import numpy as np
from models.detector import Detector
from models.tracker import Tracker
from utils.homography import Homography
from utils.offside import OffsideAnalyzer
from utils.visualizer import draw_camera, draw_canvas, combine

def main():
    print("[+] Initialisation du système VAR (YOLOv8 & DeepSORT)...")
    detector = Detector(conf_person=0.4, conf_ball=0.25)
    tracker = Tracker()
    homo = Homography()
    
    video_path = "match.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[-] Impossible d'ouvrir la vidéo: {video_path}")
        return

    # Info de la vidéo
    fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 30
    
    # Prendre une frame de référence pour les tailles
    ret, first_frame = cap.read()
    if not ret:
        print("[-] Vidéo vide ou illisible.")
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # 150 frames de freeze (5 secondes pile)
    freeze_duration_frames = 150  

    # --- CALCUL EXACT DES DIMENSIONS DU SPLIT-SCREEN ---
    target_h = 540
    h1, w1 = first_frame.shape[:2]
    canvas_base = homo.make_canvas()
    h2, w2 = canvas_base.shape[:2]
    
    new_w1 = int(w1 * target_h / h1)
    new_w2 = int(w2 * target_h / h2)
    final_width = new_w1 + new_w2
    final_height = target_h

    output_path = "match_result.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (final_width, final_height))
    
    print(f"[+] Traitement de l'action en arrière-plan. Fichier final: '{output_path}'")

    analyzer = OffsideAnalyzer(attacking_team=0, attacking_right=True)
    kick_done = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # Action complète lill-e5er frame fil-video mte3ek

        # --- DYNAMIC HOMOGRAPHY CALIBRATION ---
        # On recalibre à chaque frame pour adapter le mouvement de caméra 
        # et s'assurer que les points bougent en temps réel !
        homo.calibrate(frame)

        # 1. Détection et Tracking
        detections = detector.detect(frame)
        tracks = tracker.update(frame, detections)
        ball_det = [d for d in detections if d["cls"] == 32]
        
        players_2d = []
        foot_pts_img = {}
        ball_2d = None

        # Projection dynamique des joueurs -> Points mouvants sur le plan 2D
        for t in tracks:
            tid = t["track_id"]
            fake_det = {"bbox": t["bbox"], "keypoints": t["keypoints"]}
            fx, fy = detector.get_foot_point(fake_det)
            foot_pts_img[tid] = (fx, fy)
            
            # Calcul du point exact sur le terrain vert
            pt_2d = homo.project((fx, fy))
            if pt_2d:
                players_2d.append({
                    "track_id": tid,
                    "foot_2d": pt_2d,
                    "team": t["team"]
                })

        # Projection dynamique du ballon
        if ball_det:
            best_ball = max(ball_det, key=lambda x: x["conf"])
            bx1, by1, bx2, by2 = best_ball["bbox"]
            bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
            ball_2d = homo.project((bcx, bcy))

        # 2. Détection de la passe
        pass_detected = analyzer.update_ball(ball_2d)
        result = analyzer.analyze(players_2d, pass_detected)

        # 3. Génération du rendu Side-by-Side (Caméra + Terrain 2D Vert)
        canvas_base = homo.make_canvas()
        frame_ann = draw_camera(frame, tracks, foot_pts_img, result, homo)
        canvas_ann = draw_canvas(canvas_base, players_2d, ball_2d, result)
        final_render = combine(frame_ann, canvas_ann, target_h=target_h)

        # Écrire la frame de l'action en cours (les points bougent en direct)
        video_writer.write(final_render)

        # 4. Injection du freeze de 5 secondes UNIQUEMENT sur l'instant de la passe
        if pass_detected and not kick_done:
            # On bloque l'image de la passe pendant 150 frames exactes dans le mp4
            for _ in range(freeze_duration_frames):
                video_writer.write(final_render)
            kick_done = True  # Bloquer le déclenchement pour le reste de l'action

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    
    print(f"\n[+] Succès total ! Le fichier vidéo est prêt : '{output_path}'")
    print("[+] Les joueurs sont désormais projetés en points dynamiques qui bougent selon l'action !")

if __name__ == "__main__":
    main()