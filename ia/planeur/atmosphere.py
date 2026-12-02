"""Modèle d'atmosphère : vent, thermiques, ascendance de pente (vol « dynamique ») et turbulence.

Thermiques : colonnes ancrées à leur point de naissance (souvent une « source » fixe : champ,
parking, village), penchées par le vent. À la hauteur h, le centre est décalé sous le vent de
vent × h / vitesse_de_montée. C'est le bon modèle aux hauteurs du vol RC (< 400-500 m) ;
plus haut, les thermiques se détachent en bulles qui dérivent.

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

    # Sources de thermiques (champs, routes, villages... qui chauffent plus que le reste) :
    # la plupart des thermiques naissent toujours aux mêmes endroits, puis dérivent avec le vent.
    # C'est ce qui permet de les anticiper.
    nb_sources_min: int = 3
    nb_sources_max: int = 8
    part_sources: float = 0.75         # part des thermiques qui naissent sur une source
    dispersion_source: float = 30.0    # m, écart entre le point de naissance et la source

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
    sources: np.ndarray | None = None              # (n, 3) : x, y, poids relatif (None = tirées au hasard)
    vent_journee: np.ndarray | None = None         # vent imposé (même journée que le vol précédent)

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
        if self.vent_journee is not None:
            # Même journée : le vent tourne et varie un peu d'un vol à l'autre
            self.vent = np.asarray(self.vent_journee, dtype=float) + r.normal(0, 0.5, 2)
        demi = c.zone_thermiques / 2
        if self.sources is None:
            n = r.integers(c.nb_sources_min, c.nb_sources_max + 1)
            self.sources = np.column_stack([r.uniform(-demi, demi, n), r.uniform(-demi, demi, n),
                                            r.uniform(0.3, 1.0, n)])
        self.thermiques = []
        # Population initiale à l'équilibre (âges au hasard, déjà dérivées avec le vent)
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
        if len(self.sources) and r.random() < c.part_sources:
            sx, sy, _ = self.sources[r.choice(len(self.sources), p=self.sources[:, 2] / self.sources[:, 2].sum())]
            x, y = sx + r.normal(0, c.dispersion_source), sy + r.normal(0, c.dispersion_source)
        else:
            x, y = r.uniform(-demi, demi), r.uniform(-demi, demi)
        return Thermique(
            x=x,
            y=y,
            w_coeur=r.uniform(c.w_min, c.w_max),
            rayon=r.uniform(c.rayon_min, c.rayon_max),
            naissance=t,
            duree=r.uniform(c.duree_min, c.duree_max),
        )

    def avancer(self, dt: float) -> None:
        """Fait évoluer l'atmosphère : naissances, morts des thermiques, turbulence."""
        self.t += dt
        c = self.config
        self.thermiques = [th for th in self.thermiques if self.t - th.naissance < th.duree]
        # Taux de naissance qui maintient le nombre moyen de thermiques
        duree_moy = (c.duree_min + c.duree_max) / 2
        if self.rng.random() < self._nombre_moyen() * dt / duree_moy:
            self.thermiques.append(self._nouvelle_thermique(self.t))
        # Turbulence
        a = dt / c.turbulence_temps
        self._turb += -a * self._turb + c.turbulence * np.sqrt(2 * a) * self.rng.standard_normal()

    def profil(self, h: float) -> tuple[float, float]:
        """(échelle du rayon, facteur de force) à la hauteur h :
        le rayon grandit avec la hauteur, la force diminue près du sol et sous le plafond."""
        if h >= self.plafond:
            return 1.0, 0.0
        z = max(h, 1.0) / self.plafond
        return max(z ** (1 / 3), 0.4), min(1.0, z / 0.1) * (1.0 - z ** 4)

    def centre(self, th: Thermique, h: float) -> tuple[float, float]:
        """Centre de la colonne à la hauteur h : décalé sous le vent (l'air a mis h / w secondes à monter)."""
        decalage = max(h, 0.0) / max(th.w_coeur, 1.0)
        return th.x + self.vent[0] * decalage, th.y + self.vent[1] * decalage

    def thermique_la_plus_proche(self, x: float, y: float, h: float, portee: float = 250.0):
        """Vérité du simulateur (pour entraîner le détecteur) : (thermique, force effective, distance)
        de la thermique utilisable (> 0.5 m/s à cette hauteur) la plus proche, ou None."""
        _, facteur = self.profil(h)
        meilleure = None
        for th in self.thermiques:
            w = th.force(self.t) * facteur
            if w < 0.5:
                continue
            cx, cy = self.centre(th, h)
            d = float(np.hypot(x - cx, y - cy))
            if d < portee and (meilleure is None or d < meilleure[2]):
                meilleure = (th, w, d)
        return meilleure

    def w_thermiques(self, x: float, y: float, h: float) -> float:
        if not self.thermiques or h >= self.plafond:
            return 0.0
        echelle_rayon, profil_vertical = self.profil(h)
        w = 0.0
        for th in self.thermiques:
            cx, cy = self.centre(th, h)
            ratio2 = ((x - cx) ** 2 + (y - cy) ** 2) / (th.rayon * echelle_rayon) ** 2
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
