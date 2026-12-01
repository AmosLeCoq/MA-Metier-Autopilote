"""Modèle d'atmosphère : vent, thermiques, ascendance de pente (vol « dynamique ») et turbulence.

Repère : x vers l'Est, y vers le Nord, h vers le haut (mètres). Origine = point de départ (le pilote).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConfigAtmosphere:
    # Vent moyen
    vent_min: float = 0.0          # m/s
    vent_max: float = 5.0

    # Thermiques
    densite_thermiques: float = 3.0    # nombre moyen de thermiques actives par km²
    zone_thermiques: float = 2000.0    # côté (m) du carré, centré sur le départ, où elles naissent
    w_min: float = 1.0                 # m/s, force au cœur
    w_max: float = 3.5
    rayon_min: float = 40.0            # m, rayon caractéristique
    rayon_max: float = 90.0
    duree_min: float = 300.0           # s, durée de vie
    duree_max: float = 1200.0
    plafond_min: float = 600.0         # m, hauteur de la couche convective
    plafond_max: float = 1200.0
    descendance_generale: float = 0.25 # m/s, descendance de l'air entre les thermiques

    # Pente (relief en forme de crête Nord-Sud, vent d'Est qui frappe sa face Est)
    pente: bool = False
    vent_pente_min: float = 4.0        # m/s : il faut du vent pour faire du vol de pente
    vent_pente_max: float = 9.0
    pente_hauteur_min: float = 40.0    # m
    pente_hauteur_max: float = 120.0
    pente_largeur: float = 80.0        # m (demi-largeur de la crête)
    pente_distance: float = -60.0      # m : position x du sommet (à l'Ouest du départ,
                                       # le pilote est sur la face au vent)

    # Turbulence (processus d'Ornstein-Uhlenbeck sur la vitesse verticale)
    turbulence: float = 0.3            # m/s (écart type)
    turbulence_temps: float = 3.0      # s


@dataclass
class Thermique:
    x: float
    y: float
    w_coeur: float
    rayon: float
    naissance: float
    duree: float

    def force(self, t: float) -> float:
        """Force au cœur selon l'âge : montée puis déclin en sinus."""
        age = (t - self.naissance) / self.duree
        if age <= 0.0 or age >= 1.0:
            return 0.0
        return self.w_coeur * float(np.sin(np.pi * age)) ** 0.5


@dataclass
class Atmosphere:
    config: ConfigAtmosphere
    rng: np.random.Generator
    vent: np.ndarray = field(init=False)           # (vx, vy) m/s, vers où souffle le vent
    plafond: float = field(init=False)
    thermiques: list[Thermique] = field(init=False)
    t: float = field(init=False, default=0.0)
    _turb: float = field(init=False, default=0.0)
    pente_hauteur: float = field(init=False, default=0.0)

    def __post_init__(self):
        c = self.config
        r = self.rng
        self.plafond = r.uniform(c.plafond_min, c.plafond_max)
        if c.pente:
            vitesse = r.uniform(c.vent_pente_min, c.vent_pente_max)
            # Pour le vol de pente, le vent vient de l'Est et frappe la face de la crête
            # (vent vers l'Ouest, ± 30°)
            direction = np.pi + r.uniform(-np.pi / 6, np.pi / 6)
            self.pente_hauteur = r.uniform(c.pente_hauteur_min, c.pente_hauteur_max)
        else:
            vitesse = r.uniform(c.vent_min, c.vent_max)
            direction = r.uniform(0, 2 * np.pi)
        self.vent = vitesse * np.array([np.cos(direction), np.sin(direction)])
        self.thermiques = []
        # Population initiale à l'équilibre (âges au hasard)
        for _ in range(r.poisson(self._nombre_moyen())):
            th = self._nouvelle_thermique(0.0)
            th.naissance -= r.uniform(0, th.duree)
            self.thermiques.append(th)

    # ------------------------------------------------------------------ thermiques
    def _nombre_moyen(self) -> float:
        c = self.config
        return c.densite_thermiques * (c.zone_thermiques / 1000.0) ** 2

    def _nouvelle_thermique(self, t: float) -> Thermique:
        c, r = self.config, self.rng
        demi = c.zone_thermiques / 2
        return Thermique(
            x=r.uniform(-demi, demi),
            y=r.uniform(-demi, demi),
            w_coeur=r.uniform(c.w_min, c.w_max),
            rayon=r.uniform(c.rayon_min, c.rayon_max),
            naissance=t,
            duree=r.uniform(c.duree_min, c.duree_max),
        )

    def avancer(self, dt: float) -> None:
        """Fait évoluer l'atmosphère : dérive des thermiques avec le vent, naissances, morts, turbulence."""
        self.t += dt
        c = self.config
        for th in self.thermiques:
            th.x += self.vent[0] * dt
            th.y += self.vent[1] * dt
        self.thermiques = [th for th in self.thermiques if self.t - th.naissance < th.duree]
        # Taux de naissance qui maintient le nombre moyen de thermiques
        duree_moy = (c.duree_min + c.duree_max) / 2
        if self.rng.random() < self._nombre_moyen() * dt / duree_moy:
            self.thermiques.append(self._nouvelle_thermique(self.t))
        # Turbulence
        a = dt / c.turbulence_temps
        self._turb += -a * self._turb + c.turbulence * np.sqrt(2 * a) * self.rng.standard_normal()

    def w_thermiques(self, x: float, y: float, h: float) -> float:
        if not self.thermiques or h >= self.plafond:
            return 0.0
        z = max(h, 1.0) / self.plafond
        # Le rayon grandit avec la hauteur, la force diminue près du sol et sous le plafond
        echelle_rayon = max(z ** (1 / 3), 0.4)
        profil_vertical = min(1.0, z / 0.1) * (1.0 - z ** 4)
        w = 0.0
        for th in self.thermiques:
            ratio2 = ((x - th.x) ** 2 + (y - th.y) ** 2) / (th.rayon * echelle_rayon) ** 2
            if ratio2 > 9.0:
                continue
            # Profil en « chapeau mexicain » : ascendance au cœur, couronne descendante autour
            w += th.force(self.t) * np.exp(-ratio2) * (1.0 - ratio2 / 2.5)
        return float(w * profil_vertical)

    # ------------------------------------------------------------------ relief
    def sol(self, x: float, y: float) -> float:
        """Hauteur du sol (m) : plat, ou crête Nord-Sud si le vol de pente est activé."""
        if not self.config.pente:
            return 0.0
        c = self.config
        return self.pente_hauteur * float(np.exp(-(((x - c.pente_distance) / c.pente_largeur) ** 2)))

    def w_pente(self, x: float, y: float, h: float) -> float:
        """Ascendance de pente : le vent suit le relief (w = u · grad(sol)), s'atténue avec la hauteur."""
        if not self.config.pente:
            return 0.0
        c = self.config
        dx = x - c.pente_distance
        hauteur_sol = self.sol(x, y)
        dsol_dx = -2 * dx / c.pente_largeur**2 * hauteur_sol
        hauteur_relative = max(h - hauteur_sol, 0.0)
        attenuation = np.exp(-hauteur_relative / (1.5 * self.pente_hauteur))
        return float(self.vent[0] * dsol_dx * attenuation)

    # ------------------------------------------------------------------ total
    def w(self, x: float, y: float, h: float) -> float:
        """Vitesse verticale de l'air (m/s, positive = ascendance)."""
        return (
            self.w_thermiques(x, y, h)
            + self.w_pente(x, y, h)
            - self.config.descendance_generale
            + self._turb
        )
