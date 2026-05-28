import cv2
import numpy as np

TEAM_COLORS   = [(50, 50, 255), (255, 150, 50)]
OFFSIDE_COLOR = (0, 0, 255)
ONSIDE_COLOR  = (0, 220, 80)
BALL_COLOR    = (0, 255, 255)

def draw_camera(frame, tracks, foot_pts_img, result, homo):
    """Vue camera : boxes + ligne hors-jeu projetee en arriere."""
    out     = frame.copy()
    verdict = result["verdict"]
    line_x  = result["offside_line_x"]
    lc      = OFFSIDE_COLOR if verdict == "HORS-JEU" else ONSIDE_COLOR

    # Ligne hors-jeu : reprojeter depuis 2D -> image camera
    if line_x is not None and homo.Hinv is not None:
        ch = homo.make_canvas().shape[0]
        t2 = np.float32([[[line_x, 0]]])
        b2 = np.float32([[[line_x, ch]]])
        ti = cv2.perspectiveTransform(t2, homo.Hinv)[0][0]
        bi = cv2.perspectiveTransform(b2, homo.Hinv)[0][0]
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
                    (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)

    for pt in foot_pts_img.values():
        cv2.circle(out, pt, 5, (0,255,255), -1)

    (tw,th),_ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
    cv2.rectangle(out, (0,0), (tw+20, th+20), (0,0,0), -1)
    cv2.putText(out, verdict, (10, th+8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, lc, 2)
    return out


def draw_canvas(canvas, players_2d, ball_2d, result):
    """Vue 2D top-down."""
    out    = canvas.copy()
    line_x = result["offside_line_x"]
    verdict= result["verdict"]
    lc     = OFFSIDE_COLOR if verdict == "HORS-JEU" else ONSIDE_COLOR

    if line_x is not None:
        cv2.line(out, (line_x,0), (line_x, out.shape[0]), lc, 3)

    for p in players_2d:
        fx, fy = p["foot_2d"]
        team   = p.get("team", -1)
        tc     = TEAM_COLORS[team] if team in (0,1) else (180,180,180)
        is_off = p["track_id"] in result["offside_players"]
        c      = OFFSIDE_COLOR if is_off else tc
        cv2.circle(out, (fx,fy), 10, c, -1)
        cv2.circle(out, (fx,fy), 10, (255,255,255), 1)
        cv2.putText(out, str(p["track_id"]), (fx+11,fy+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)

    if ball_2d:
        cv2.circle(out, ball_2d, 8, BALL_COLOR, -1)

    (tw,th),_ = cv2.getTextSize(verdict, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(out, (0,0), (tw+16,th+16), (0,0,0), -1)
    cv2.putText(out, verdict, (8,th+6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, lc, 2)
    return out


def combine(frame_ann, canvas_ann, target_h=540):
    """Cote a cote : camera | plan 2D."""
    h1,w1 = frame_ann.shape[:2]
    h2,w2 = canvas_ann.shape[:2]
    f = cv2.resize(frame_ann,  (int(w1*target_h/h1), target_h))
    c = cv2.resize(canvas_ann, (int(w2*target_h/h2), target_h))
    return np.hstack([f, c])
