"""Pilotes « classiques » servant de référence pour mesurer les progrès de l'IA.

- PiloteLigneDroite : plane à la finesse max et revient vers le pilote quand il s'éloigne.
- PiloteThermique   : idem, mais spirale dès que le vario monte (centrage simple de Reichmann)
                      et fait des allers-retours devant la crête en vol de pente.
- PiloteChercheur   : PiloteThermique qui, au lieu d'errer, va chercher les ascendances là où la
                      carte d'anticipation les prévoit (sources apprises ou connues à l'avance).
Ils utilisent les mêmes capteurs que l'IA et produisent les mêmes actions [-1, 1].
"""
from __future__ import annotations

import math

import numpy as np

from .env import EnvPlaneur


def _angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class PiloteLigneDroite:
    INCLINAISON_RETOUR = 30.0

    def __init__(self, env: EnvPlaneur):
        self.env = env

    def reset(self):
        pass

    def _action(self, inclinaison_deg: float, vitesse: float) -> np.ndarray:
        p = self.env.planeur
        v_min = self.env.boucle.v_min(math.radians(inclinaison_deg))
        a_v = 2 * (vitesse - v_min) / max(p.v_max - v_min, 1e-6) - 1
        return np.array([inclinaison_deg / p.inclinaison_max, np.clip(a_v, -1, 1)], dtype=np.float32)

    def _vers(self, cap_voulu: float, gain: float = 60.0) -> float:
        """Inclinaison (°) pour rejoindre un cap (rad). Positif = gauche."""
        c = self.env.capteurs
        erreur = _angle(cap_voulu - c["cap"])
        return float(np.clip(gain * erreur, -self.INCLINAISON_RETOUR, self.INCLINAISON_RETOUR))

    def _cap_pour_route(self, route: float, vitesse: float) -> float:
        """Cap à tenir pour suivre une route sol donnée, en corrigeant la dérive du vent."""
        vx, vy = self.env.capteurs["vent"]
        vent_travers = -vx * math.sin(route) + vy * math.cos(route)   # composante vers la gauche
        return route - math.asin(float(np.clip(vent_travers / vitesse, -0.95, 0.95)))

    def _vitesse_croisiere(self) -> float:
        """Finesse max, majorée par vent fort (règle classique du vol à voile)."""
        vx, vy = self.env.capteurs["vent"]
        return min(self.env.planeur.v_finesse_max + 0.5 * math.hypot(vx, vy), self.env.planeur.v_max)

    def _croisiere(self) -> np.ndarray:
        c = self.env.capteurs
        distance = math.hypot(c["x"], c["y"])
        v = self._vitesse_croisiere()
        incl = 0.0
        if distance > 0.6 * self.env.cfg.rayon_vol:
            incl = self._vers(self._cap_pour_route(math.atan2(-c["y"], -c["x"]), v))
        return self._action(incl, v)

    def __call__(self, obs) -> np.ndarray:
        return self._croisiere()


class PiloteThermique(PiloteLigneDroite):
    SEUIL_ENTREE = 0.6        # m/s de vario énergie totale
    INCLINAISON = 35.0
    DUREE_TEST = 25.0         # s : si la moyenne reste négative sur cette durée, on sort

    def reset(self):
        self.mode = "croisiere"
        self.historique = []
        self.debut = 0.0
        self.attente = 0.0
        self.vario_prec = 0.0
        self.sens_pente = 1.0

    def __call__(self, obs) -> np.ndarray:
        env, c = self.env, self.env.capteurs
        t, vario = env.t, c["vario"]

        if c["pente"]:
            return self._pente()

        distance = math.hypot(c["x"], c["y"])
        if self.mode == "croisiere":
            if vario > self.SEUIL_ENTREE and t > self.attente and distance < 0.9 * env.cfg.rayon_vol:
                self.mode, self.debut, self.historique = "spirale", t, []
            else:
                return self._croisiere()

        # Spirale à gauche, centrage : on élargit quand ça monte mieux, on serre quand ça baisse
        self.historique.append(vario)
        tendance = vario - self.vario_prec
        self.vario_prec = vario
        incl = self.INCLINAISON + (10.0 if tendance < 0 else -12.0)
        moyenne = float(np.mean(self.historique[-int(self.DUREE_TEST / env.cfg.dt_decision):]))
        if (t - self.debut > self.DUREE_TEST and moyenne < 0.05) or distance > env.cfg.rayon_vol \
                or c["altitude"] > env.cfg.altitude_max:
            self.mode, self.attente = "croisiere", t + 15.0
            return self._croisiere()
        return self._action(incl, env.planeur.v_chute_min * 1.1)

    def _pente(self) -> np.ndarray:
        """Allers-retours Nord-Sud un peu devant la crête, demi-tours face au vent."""
        env, c = self.env, self.env.capteurs
        crete = env.atmo.config.pente_distance
        if abs(c["y"]) > 200.0:
            self.sens_pente = -math.copysign(1.0, c["y"])
        route = math.pi / 2 * self.sens_pente
        # Corrige l'écart par rapport à la ligne idéale (40 m devant le sommet, côté vent)
        ecart = c["x"] - (crete + 40.0)
        route += self.sens_pente * float(np.clip(ecart / 60.0, -0.8, 0.8))  # vers l'Ouest si trop à l'Est
        v = self._vitesse_croisiere()
        return self._action(self._vers(self._cap_pour_route(route, v)), v)


class PiloteChercheur(PiloteThermique):
    """Cherche les thermiques là où la carte les prévoit (colonne au-dessus d'une source probable,
    penchée par le vent). Un point visité sans succès est laissé de côté pendant 2 minutes."""

    TABOU = 120.0      # s
    ARRIVEE = 40.0     # m

    def reset(self):
        super().reset()
        self.visites = []   # (x, y, jusqu'à t)

    def _croisiere(self) -> np.ndarray:
        env, c = self.env, self.env.capteurs
        t = env.t
        self.visites = [v for v in self.visites if v[2] > t]
        cibles = env.carte.candidats(c["x"], c["y"], c["altitude"], c["vent"], k=6, portee=900.0)
        cible = None
        for px, py, _ in cibles:
            if math.hypot(px, py) > 0.85 * env.cfg.rayon_vol:
                continue
            if any(math.hypot(px - vx, py - vy) < 80.0 for vx, vy, _ in self.visites):
                continue
            cible = (px, py)
            break
        if cible is None:
            return super()._croisiere()
        if math.hypot(cible[0] - c["x"], cible[1] - c["y"]) < self.ARRIVEE:
            self.visites.append((cible[0], cible[1], t + self.TABOU))
        v = self._vitesse_croisiere()
        route = math.atan2(cible[1] - c["y"], cible[0] - c["x"])
        return self._action(self._vers(self._cap_pour_route(route, v)), v)
