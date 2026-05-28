import numpy as np

TOLERANCE_PX  = 4
PASS_SPEED_PX = 18
FREEZE_FRAMES = 90   # ~3 sec a 30fps

class OffsideAnalyzer:
    def __init__(self, attacking_team=0, attacking_right=True):
        self.attacking_team = attacking_team
        self.sign           = 1 if attacking_right else -1
        self._ball_prev      = None
        self._frozen        = False
        self._frozen_result = None
        self._freeze_counter= 0

    def update_ball(self, ball_2d):
        if ball_2d is None or self._ball_prev is None:
            self._ball_prev = ball_2d
            return False
        
        # Calcul de la vitesse du ballon
        speed = np.hypot(ball_2d[0]-self._ball_prev[0],
                         ball_2d[1]-self._ball_prev[1])
        self._ball_prev = ball_2d
        
        # Si la vitesse dépasse le seuil, on déclenche le kick
        if speed > PASS_SPEED_PX and not self._frozen:
            return True
        return False

    def analyze(self, players_2d, pass_detected):
        # Si le mode frozen est actif, on renvoie le résultat figé m3a flag frozen=True
        if self._frozen:
            self._freeze_counter -= 1
            if self._freeze_counter <= 0:
                self._frozen = False
            return {**self._frozen_result, "frozen": True}

        attackers = [p for p in players_2d if p["team"] == self.attacking_team]
        defenders = [p for p in players_2d if p["team"] != self.attacking_team and p["team"] != -1]

        if not attackers or len(defenders) < 2:
            return {"offside_line_x": None, "offside_players": [],
                    "verdict": "EN ATTENTE", "frozen": False}

        # Détermination de la ligne de hors-jeu (avant-dernier défenseur)
        def_x  = sorted([d["foot_2d"][0] for d in defenders], reverse=(self.sign == 1))
        line_x = def_x[1] if len(def_x) >= 2 else def_x[0]

        # Détection des joueurs hors-jeu
        offside_ids = [
            a["track_id"] for a in attackers
            if self.sign * (a["foot_2d"][0] - line_x) > TOLERANCE_PX
        ]

        result = {
            "offside_line_x": line_x,
            "offside_players": offside_ids,
            "verdict": "HORS-JEU" if offside_ids else "REGULIER",
            "frozen": False
        }

        # Moment exact de la passe
        if pass_detected:
            self._frozen         = True
            self._freeze_counter = FREEZE_FRAMES
            self._frozen_result  = result
            # Flag "is_kick_frame" bch el main.py ya3raf el frame exact mta3 el freeze
            return {**result, "frozen": True, "is_kick_frame": True}

        return result