import cv2
import numpy as np

TEAM_COLORS   = [(50, 50, 255), (255, 150, 50)]   # rouge, bleu
OFFSIDE_COLOR = (0, 0, 255)
ONSIDE_COLOR  = (0, 220, 80)
BALL_COLOR    = (0, 255, 255)
FREEZE_COLOR  = (0, 215, 255)   # or

def draw_camera(frame, tracks, foot_pts_img, result, homo):
    out     = frame.copy()
    verdict = result["verdict"]
    frozen  = result.get("frozen", False)
    line_x  = result["offside_line_x"]
    lc      = OFFSIDE_COLOR if verdict == "HORS-JEU" else ONSIDE_COLOR

    if frozen:
        cv2.rectangle(out, (0,0), (out.shape[1]-1, out.shape[0]-1), FREEZE_COLOR, 8)

    # Ligne hors-jeu reprojetee sur camera
    if line_x is not None and homo.Hinv is not None:
        ch = homo.make_canvas().shape[0]
        ti = cv2.perspectiveTransform(np.float32([[[line_x, 0]]]),   homo.Hinv)[0][0]
        bi = cv2.perspectiveTransform(np.float32([[[line_x, ch]]]),  homo.Hinv)[0][0]
        cv2.line(out, (int(ti[0]),int(ti[1])), (int(bi[0]),int(bi[1])), lc, 3)

    for t in tracks:
        x1,y1,x2,y2 = t["bbox"]
        tid  = t["track_id"]
        team = t["team"]
        tc   = TEAM_COLORS[team] if team in (0,1) else (180,180,180)
        is_off = tid in result["offside_players"]
        c = OFFSIDE_COLOR if is_off else tc
        cv2.rectangle(out, (x1,y1), (x2,y2), c, 2)
        cv2.putText(out, "HORS-JEU" if is_off else f"T{tid}",
                    (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)

    for pt in foot_pts_img.values():
        cv2.circle(out, pt, 5, (0,255,255), -1)

    # ---- TEXTE DYNAMIQUE STYLE FIFA ----
    if frozen:
        label = f"VAR : MOMENT DE LA PASSE ({verdict})"
        color_text = FREEZE_COLOR
    else:
        label = "LIVE : PAS DE PASSE"
        color_text = ONSIDE_COLOR

    (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(out, (0,0), (tw+20, th+20), (0,0,0), -1)
    cv2.putText(out, label, (10, th+8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_text, 2)
    return out


def draw_canvas(canvas, players_2d, ball_2d, result):
    out    = canvas.copy()
    line_x = result["offside_line_x"]
    verdict= result["verdict"]
    frozen = result.get("frozen", False)
    lc     = OFFSIDE_COLOR if verdict == "HORS-JEU" else ONSIDE_COLOR

    if line_x is not None:
        cv2.line(out, (line_x,0), (line_x, out.shape[0]), lc, 3)
        cv2.putText(out, "Ligne hors-jeu", (line_x+4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, lc, 2)

    for p in players_2d:
        fx,fy = p["foot_2d"]
        team  = p.get("team", -1)
        tc    = TEAM_COLORS[team] if team in (0,1) else (180,180,180)
        is_off= p["track_id"] in result["offside_players"]
        c     = OFFSIDE_COLOR if is_off else tc
        cv2.circle(out, (fx,fy), 10, c, -1)
        cv2.circle(out, (fx,fy), 10, (255,255,255), 1)
        cv2.putText(out, str(p["track_id"]), (fx+11,fy+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

    if ball_2d:
        cv2.circle(out, ball_2d, 9, BALL_COLOR, -1)
        cv2.circle(out, ball_2d, 9, (0,0,0), 1)

    # ---- TEXTE DYNAMIQUE CANVAS ----
    if frozen:
        label = f"VAR : {verdict}"
        color_text = FREEZE_COLOR
    else:
        label = "LIVE : PAS DE PASSE"
        color_text = ONSIDE_COLOR

    (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(out, (0,0), (tw+16,th+16), (0,0,0), -1)
    cv2.putText(out, label, (8,th+6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_text, 2)
    return out


def combine(frame_ann, canvas_ann, target_h=540):
    h1,w1 = frame_ann.shape[:2]
    h2,w2 = canvas_ann.shape[:2]
    f = cv2.resize(frame_ann,  (int(w1*target_h/h1), target_h))
    c = cv2.resize(canvas_ann, (int(w2*target_h/h2), target_h))
    return np.hstack([f, c])