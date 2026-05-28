import numpy as np

class OffsideAnalyzer:
    def __init__(self, attacking_team=0, attacking_right=True):
        self.attacking_team = attacking_team
        self.sign           = 1 if attacking_right else -1
        self._ball_prev     = None
        self._line_frozen   = None  # C'est ici qu'on stocke la ligne fixe

    def update_ball(self, ball_2d):
        # On désactive la détection de passe par le ballon qui fait bugger le fix
        pass

    def analyze(self, players_2d):
        if not players_2d:
            return {
                "offside_line_x": self._line_frozen,
                "offside_players": [],
                "verdict": "EN ATTENTE"
            }

        # S'il n'y a pas encore de ligne figée, on la calcule sur les premières frames
        if self._line_frozen is None:
            all_x = sorted([p["foot_2d"][0] for p in players_2d], reverse=(self.sign == 1))
            # On prend la position du dernier défenseur
            line_x = all_x[1] if len(all_x) >= 2 else all_x[0]
            self._line_frozen = line_x  # On la sauvegarde pour TOUTE la vidéo

        # La ligne ne bouge plus ! Elle reste égale à self._line_frozen
        return {
            "offside_line_x": self._line_frozen,
            "offside_players": [],
            "verdict": "LIGNE FIXE OK"
        }