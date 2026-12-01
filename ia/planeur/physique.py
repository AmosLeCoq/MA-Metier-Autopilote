"""Mécanique du vol du planeur (modèle point-masse, bilan d'énergie).

L'IA ne commande pas directement les gouvernes : elle donne une *inclinaison* et une *vitesse*
cibles, comme on le ferait à un autopilote (ArduPilot, ou le C# du projet). Une boucle interne
simple les suit, en protégeant contre le décrochage et la survitesse.
Avantage : la même IA fonctionne sur des planeurs différents, et le passage au vrai modèle RC
ne demande que de régler cette boucle interne.

Équations (vent horizontal uniforme, air vertical w) :
    énergie totale   he = h + V² / 2g
    dhe/dt = w - chute(V, inclinaison)
    dh/dt  = dhe/dt - V dV/dt / g
    dpsi/dt = g tan(inclinaison) / V
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .modeles import G, Planeur


@dataclass
class EtatPlaneur:
    x: float = 0.0
    y: float = 0.0
    h: float = 150.0
    v: float = 8.0          # vitesse air (m/s)
    cap: float = 0.0        # rad, 0 = Est, sens trigonométrique
    inclinaison: float = 0.0  # rad, positif = virage à gauche (sens trigo)

    @property
    def energie(self) -> float:
        """Hauteur d'énergie totale (m)."""
        return self.h + self.v * self.v / (2 * G)


class BoucleInterne:
    """Suivi des consignes d'inclinaison et de vitesse avec protections."""

    MARGE_DECROCHAGE = 1.15   # vitesse mini = 1.15 x vitesse de décrochage à l'inclinaison courante
    TEMPS_VITESSE = 1.5       # s, constante de temps du suivi de vitesse
    ACCEL_MAX = 2.0           # m/s², limite d'accélération/décélération (piqué / cabré)

    def __init__(self, planeur: Planeur):
        self.p = planeur

    def v_min(self, inclinaison: float) -> float:
        return self.MARGE_DECROCHAGE * self.p.v_decrochage(inclinaison)

    def pas(self, e: EtatPlaneur, inclinaison_cmd: float, v_cmd: float, dt: float) -> tuple[float, float]:
        """Renvoie (dphi, dV) appliqués pendant dt."""
        p = self.p
        phi_max = math.radians(p.inclinaison_max)
        inclinaison_cmd = max(-phi_max, min(phi_max, inclinaison_cmd))
        taux = math.radians(p.taux_roulis_max)
        dphi = max(-taux * dt, min(taux * dt, inclinaison_cmd - e.inclinaison))

        v_cible = max(self.v_min(e.inclinaison + dphi), min(p.v_max, v_cmd))
        accel = max(-self.ACCEL_MAX, min(self.ACCEL_MAX, (v_cible - e.v) / self.TEMPS_VITESSE))
        return dphi, accel * dt


def integrer(e: EtatPlaneur, p: Planeur, dphi: float, dv: float, w_air: float,
             vent: tuple[float, float], dt: float) -> float:
    """Avance l'état de dt. Renvoie le taux de chute propre du planeur (m/s)."""
    e.inclinaison += dphi
    v_moy = e.v + dv / 2
    chute = p.taux_chute(v_moy, e.inclinaison)
    dhe = (w_air - chute) * dt
    # L'énergie cinétique échangée contre de l'altitude
    e.h += dhe - v_moy * dv / G
    e.v += dv
    e.cap = (e.cap + G * math.tan(e.inclinaison) / v_moy * dt) % (2 * math.pi)
    e.x += (v_moy * math.cos(e.cap) + vent[0]) * dt
    e.y += (v_moy * math.sin(e.cap) + vent[1]) * dt
    return chute
