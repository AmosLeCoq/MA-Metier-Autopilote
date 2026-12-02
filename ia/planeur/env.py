"""Environnement d'apprentissage (gymnasium) : voler le plus longtemps possible sans moteur.

Observations : uniquement ce qu'un vrai planeur RC peut mesurer (vitesse air, inclinaison, altitude
baro, vario énergie totale, GPS, estimation du vent, carte du relief), pour pouvoir réutiliser
l'IA dans Flight Simulator puis sur le vrai modèle.

Actions (toutes les 0.5 s), dans [-1, 1] :
    0 : inclinaison cible  (-1 = inclinaison max à droite, +1 = max à gauche)
    1 : vitesse cible      (-1 = vitesse mini de sécurité, +1 = vitesse max)
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

import gymnasium as gym
import numpy as np

from .atmosphere import Atmosphere, ConfigAtmosphere
from .modeles import CONFIG_PAR_DEFAUT, Planeur, charger_config, charger_planeur, planeur_aleatoire
from .perception import (CarteThermiques, DetecteurNeuronal, FiltreKalmanThermique, Historique,
                         vers_repere_avion)
from .physique import BoucleInterne, EtatPlaneur, integrer

N_OBS_PERCEPTION = 4 + 3 * 3   # détection (présence, devant, gauche, force) + 3 candidats de la carte


@dataclass
class ConfigEnv:
    planeurs: tuple[str, ...] = ("f5j", "flamingo_2006")
    varier_planeur: bool = True
    proba_pente: float = 0.3            # part des vols en vol de pente
    atmosphere: ConfigAtmosphere = field(default_factory=ConfigAtmosphere)

    duree_max: float = 1200.0           # s, durée maximale d'un vol simulé (20 min)
    dt: float = 0.1                     # s, pas de la physique
    dt_decision: float = 0.5            # s, l'IA décide 2 fois par seconde
    rayon_vol: float = 600.0            # m, au-delà le pilote perd de vue le planeur
    altitude_largage_min: float = 100.0 # m (fin de montée moteur F5J / treuil / main)
    altitude_largage_max: float = 200.0
    altitude_max: float = 400.0         # m, plafond réglementaire / de visibilité (au-dessus : pénalité)

    bruit_vario: float = 0.15           # m/s
    bruit_vent: float = 0.5             # m/s
    memoire_vario: int = 12             # nombre d'échantillons de vario mémorisés
    pas_memoire: float = 1.0            # s entre deux échantillons

    # Perception des thermiques donnée à l'IA :
    #   None        : vario brut seulement
    #   "kalman"    : filtre de Kalman classique (ArduPilot) + carte d'anticipation
    #   "neuronal"  : détecteur neuronal (fichier `detecteur`) + carte d'anticipation
    perception: str | None = None
    detecteur: str | None = None

    # Journée de vol : plusieurs vols de suite sur le même terrain (mêmes sources de thermiques,
    # vent proche). La carte d'anticipation garde sa mémoire d'un vol à l'autre, comme un pilote
    # qui apprend où ça « déclenche » sur son terrain.
    vols_par_journee: int = 1

    # Sources de thermiques connues avant le vol (repérées sur une carte / photo satellite) :
    # positions imprécises (écart type `bruit_sources` m) et quelques fausses pistes (`leurres`).
    # Pénalité sur les changements brusques d'inclinaison (évite le va-et-vient en roulis,
    # mauvais pour la finesse, fatigant pour les servos et peu « pilote » à regarder)
    penalite_roulis: float = 0.0
    sources_connues: bool = False
    bruit_sources: float = 50.0
    leurres: int = 3


class EnvPlaneur(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: ConfigEnv | None = None, chemin_planeurs=CONFIG_PAR_DEFAUT):
        super().__init__()
        self.cfg = config or ConfigEnv()
        conf = charger_config(chemin_planeurs)
        self._variation = conf.get("variation", {})
        self._types = [charger_planeur(n, chemin_planeurs) for n in self.cfg.planeurs]
        n_obs = 12 + 3 * self.cfg.memoire_vario + 3
        if self.cfg.perception:
            n_obs += N_OBS_PERCEPTION
        self._detecteur = None
        if self.cfg.perception == "neuronal":
            if not self.cfg.detecteur:
                raise ValueError("perception='neuronal' demande le chemin du fichier `detecteur`")
            self._detecteur = DetecteurNeuronal(self.cfg.detecteur)
        self.kalman = FiltreKalmanThermique()
        self.carte = CarteThermiques()
        self._vol_du_jour = 0
        self._journee = None     # (sources, vent) de la journée en cours
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    # ------------------------------------------------------------------ cycle de vie
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        options = options or {}
        c = self.cfg

        base = self._types[r.integers(len(self._types))]
        if "planeur" in options:
            base = options["planeur"] if isinstance(options["planeur"], Planeur) else charger_planeur(options["planeur"])
        self.planeur = planeur_aleatoire(base, self._variation, r) if c.varier_planeur else base
        # Le planeur ne connaît que sa polaire *nominale* (le vrai peut différer : erreurs de mesure)
        self.historique = Historique(base)
        self.kalman.reset()
        self.netto = 0.0
        self.detection = (0.0, 0.0, 0.0, 0.0)
        self.candidats = []
        self._passages = deque(maxlen=40)   # thermiques traversées pendant les 20 dernières secondes
        self.boucle = BoucleInterne(self.planeur)

        pente = options.get("pente", r.random() < c.proba_pente)
        nouvelle = (seed is not None or options.get("nouvelle_journee", False) or pente
                    or self._journee is None or self._vol_du_jour >= c.vols_par_journee)
        if nouvelle:
            self.carte.reset()
            self._vol_du_jour = 0
            self.atmo = Atmosphere(replace(c.atmosphere, pente=pente), r)
            self._journee = None if pente else (self.atmo.sources.copy(), self.atmo.vent.copy())
            if c.sources_connues and not pente:
                self._sources_a_priori(r)
        else:
            sources, vent = self._journee
            self.atmo = Atmosphere(replace(c.atmosphere, pente=False), r, sources=sources.copy(), vent_journee=vent)
        self._vol_du_jour += 1

        sol0 = self.atmo.sol(0.0, 0.0)
        if pente:
            h0 = sol0 + r.uniform(20.0, 50.0)   # lancer main depuis la pente
        else:
            h0 = r.uniform(c.altitude_largage_min, c.altitude_largage_max)
        self.etat = EtatPlaneur(
            x=r.uniform(-50, 50) if not pente else 0.0,
            y=r.uniform(-50, 50) if not pente else 0.0,
            h=h0,
            v=self.planeur.v_finesse_max,
            # En pente, on lance face au vent (vers l'Est, loin de la crête)
            cap=r.uniform(-0.3, 0.3) if pente else r.uniform(0, 2 * math.pi),
        )
        self.t = 0.0
        self.vario_mesure = 0.0
        self._memoire = deque(maxlen=c.memoire_vario)
        self._prochain_echantillon = 0.0
        self._acc_vario = []
        self._meilleure = None   # (vario, x, y, t) meilleure ascendance des 60 dernières secondes
        self._vent_estime = self.atmo.vent + r.normal(0, c.bruit_vent, 2)
        self.energie_max = self.etat.energie
        self._action_prec = 0.0
        return self._observation(), self._info()

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        delta_incl = abs(float(a[0]) - self._action_prec)
        self._action_prec = float(a[0])
        phi_cmd = float(a[0]) * math.radians(self.planeur.inclinaison_max)
        v_min = self.boucle.v_min(phi_cmd)
        v_cmd = v_min + (float(a[1]) + 1.0) / 2.0 * (self.planeur.v_max - v_min)

        e = self.etat
        energie_avant = e.energie
        n = max(1, round(c.dt_decision / c.dt))
        varios = []
        pose = False
        for _ in range(n):
            dphi, dv = self.boucle.pas(e, phi_cmd, v_cmd, c.dt)
            w = self.atmo.w(e.x, e.y, e.h)
            he_avant = e.energie
            integrer(e, self.planeur, dphi, dv, w, tuple(self.atmo.vent), c.dt)
            self.atmo.avancer(c.dt)
            self.t += c.dt
            varios.append((e.energie - he_avant) / c.dt)
            if e.h <= self.atmo.sol(e.x, e.y):
                pose = True
                break

        # Vario énergie totale mesuré (moyenne sur la décision + bruit capteur)
        self.vario_mesure = float(np.mean(varios)) + self.np_random.normal(0, c.bruit_vario)
        self._memoriser()
        self._percevoir()
        self.energie_max = max(self.energie_max, e.energie)

        distance = math.hypot(e.x, e.y)
        recompense = 0.1 * (e.energie - energie_avant) + 0.02 - c.penalite_roulis * delta_incl
        if distance > c.rayon_vol:
            recompense -= 0.02 * (distance - c.rayon_vol) / 100.0
        if e.h > c.altitude_max:
            recompense -= 0.1 * (e.h - c.altitude_max) / 100.0 + 0.1 * max(0.0, e.energie - energie_avant)

        perdu = distance > 1.5 * c.rayon_vol
        terminated = pose or perdu
        if perdu:
            recompense -= 5.0
        truncated = self.t >= c.duree_max
        return self._observation(), float(recompense), terminated, truncated, self._info(pose=pose, perdu=perdu)

    # ------------------------------------------------------------------ capteurs
    def _sources_a_priori(self, r):
        src = self.atmo.sources
        demi = self.atmo.config.zone_thermiques / 2
        for x, y, poids in src:
            self.carte.ajouter_a_priori(x + r.normal(0, self.cfg.bruit_sources),
                                        y + r.normal(0, self.cfg.bruit_sources), 0.5 + 0.5 * poids)
        for _ in range(self.cfg.leurres):
            self.carte.ajouter_a_priori(r.uniform(-demi, demi), r.uniform(-demi, demi), r.uniform(0.6, 1.0))

    def _memoriser(self):
        c = self.cfg
        self._acc_vario.append(self.vario_mesure)
        if self.t >= self._prochain_echantillon:
            v = float(np.mean(self._acc_vario))
            self._acc_vario = []
            self._memoire.append((self.etat.x, self.etat.y, v))
            self._prochain_echantillon = self.t + c.pas_memoire
            if self._meilleure is None or v > self._meilleure[0] or self.t - self._meilleure[3] > 60.0:
                self._meilleure = (v, self.etat.x, self.etat.y, self.t)

    def _percevoir(self):
        """Met à jour l'historique, le détecteur et la carte d'anticipation."""
        e, vent = self.etat, self._vent_estime
        # Vérité (pour l'entraînement du détecteur) : thermiques réellement touchées
        echelle, facteur = self.atmo.profil(e.h)
        touchees = set()
        for th in self.atmo.thermiques:
            cx, cy = self.atmo.centre(th, e.h)
            if th.force(self.t) * facteur >= 0.5 and math.hypot(cx - e.x, cy - e.y) < 1.2 * th.rayon * echelle:
                touchees.add(id(th))
        self._passages.append(touchees)
        self.netto = self.historique.ajouter(self.t, e.x, e.y, self.vario_mesure, e.v, e.inclinaison)
        netto_moyen = float(np.mean([m[3] for m in list(self.historique.mesures)[-6:]]))
        self.carte.observer(self.t, e.x, e.y, e.h, netto_moyen, vent)
        if not self.cfg.perception:
            return
        xa, ya = e.x, e.y
        self.kalman.mettre_a_jour(xa, ya, self.netto)
        if self._detecteur is not None:
            p, devant, gauche, w = self._detecteur(self.entrees_detecteur())[0]
        else:
            p, dx, dy, w = self.kalman.estimation(xa, ya)
            devant, gauche = vers_repere_avion(dx, dy, e.cap)
        self.detection = (float(p), float(devant), float(gauche), float(w))
        self.candidats = self.carte.candidats(e.x, e.y, e.h, vent)

    def entrees_detecteur(self) -> np.ndarray:
        e = self.etat
        return self.historique.entrees_detecteur(self.t, e.x, e.y, e.cap, e.v, e.inclinaison)

    def verite_thermique(self) -> np.ndarray:
        """Cible d'apprentissage du détecteur : (présence, devant, gauche, force) de la thermique
        utilisable la plus proche *parmi celles que le planeur a traversées depuis 20 s*
        (les autres sont indétectables avec un simple vario)."""
        e = self.etat
        vues = set().union(*self._passages) if self._passages else set()
        _, facteur = self.atmo.profil(e.h)
        meilleure = None
        for th in self.atmo.thermiques:
            if id(th) not in vues:
                continue
            w = th.force(self.t) * facteur
            cx, cy = self.atmo.centre(th, e.h)
            d = math.hypot(cx - e.x, cy - e.y)
            if w >= 0.5 and (meilleure is None or d < meilleure[2]):
                meilleure = (cx, cy, w, d)
        if meilleure is None:
            return np.zeros(4, dtype=np.float32)
        cx, cy, w, _ = meilleure
        devant, gauche = vers_repere_avion(cx - e.x, cy - e.y, e.cap)
        return np.array([1.0, devant, gauche, w], dtype=np.float32)

    def _vers_repere_avion(self, dx: float, dy: float) -> tuple[float, float]:
        """Vecteur monde -> (devant, gauche) dans le repère de l'avion."""
        cc, sc = math.cos(self.etat.cap), math.sin(self.etat.cap)
        return dx * cc + dy * sc, -dx * sc + dy * cc

    @property
    def capteurs(self) -> dict:
        """Mesures brutes (pour le pilote heuristique, l'affichage et la future intégration C#)."""
        e = self.etat
        return {
            "vitesse": e.v,
            "inclinaison": e.inclinaison,
            "altitude": e.h,
            "hauteur_sol": e.h - self.atmo.sol(e.x, e.y),
            "vario": self.vario_mesure,
            "x": e.x, "y": e.y, "cap": e.cap,
            "vent": tuple(self._vent_estime),
            "pente": self.atmo.config.pente,
        }

    def _observation(self) -> np.ndarray:
        e, c, p = self.etat, self.cfg, self.planeur
        devant_maison, gauche_maison = self._vers_repere_avion(-e.x, -e.y)
        vent_devant, vent_gauche = self._vers_repere_avion(*self._vent_estime)
        sol = self.atmo.sol(e.x, e.y)
        cc, sc = math.cos(e.cap), math.sin(e.cap)
        sol_50 = self.atmo.sol(e.x + 50 * cc, e.y + 50 * sc)
        sol_150 = self.atmo.sol(e.x + 150 * cc, e.y + 150 * sc)

        obs = [
            e.v / p.v_finesse_max - 1.0,
            e.inclinaison / math.radians(p.inclinaison_max),
            (e.h - sol) / 100.0,
            e.h / c.altitude_max,
            self.vario_mesure / 2.0,
            p.chute_min,                       # le planeur « connaît » sa polaire
            devant_maison / c.rayon_vol,
            gauche_maison / c.rayon_vol,
            vent_devant / 5.0,
            vent_gauche / 5.0,
            (e.h - sol_50) / 100.0,
            (e.h - sol_150) / 100.0,
        ]
        # Mémoire des dernières mesures de vario, positionnées par rapport à l'avion
        memoire = list(self._memoire)
        for i in range(c.memoire_vario):
            if i < len(memoire):
                mx, my, mv = memoire[-1 - i]
                d, g = self._vers_repere_avion(mx - e.x, my - e.y)
                obs += [d / 100.0, g / 100.0, mv / 2.0]
            else:
                obs += [0.0, 0.0, 0.0]
        # Meilleure ascendance récente
        if self._meilleure is not None:
            d, g = self._vers_repere_avion(self._meilleure[1] - e.x, self._meilleure[2] - e.y)
            obs += [d / 100.0, g / 100.0, self._meilleure[0] / 2.0]
        else:
            obs += [0.0, 0.0, 0.0]
        if c.perception:
            p, devant, gauche, w = self.detection
            obs += [p, devant / 100.0, gauche / 100.0, w / 2.0]
            for i in range(3):
                if i < len(self.candidats):
                    cx, cy, score = self.candidats[i]
                    d, g = self._vers_repere_avion(cx - e.x, cy - e.y)
                    obs += [d / 500.0, g / 500.0, min(score, 5.0)]
                else:
                    obs += [0.0, 0.0, 0.0]
        return np.clip(np.array(obs, dtype=np.float32), -10.0, 10.0)

    def _info(self, pose=False, perdu=False) -> dict:
        return {
            "temps_vol": self.t,
            "altitude": self.etat.h,
            "energie_max": self.energie_max,
            "pose": pose,
            "perdu": perdu,
            "pente": self.atmo.config.pente,
            "planeur": self.planeur.nom,
            "vol_du_jour": self._vol_du_jour,
        }
