"""Tests de la perception des thermiques (détection et anticipation)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from planeur.atmosphere import Atmosphere, ConfigAtmosphere, Thermique  # noqa: E402
from planeur.env import ConfigEnv, EnvPlaneur  # noqa: E402
from planeur.perception import (CarteThermiques, DetecteurNeuronal, FiltreKalmanThermique,  # noqa: E402
                                N_ENTREES_DETECTEUR, depuis_repere_avion, vers_repere_avion)

DETECTEUR = RACINE / "modeles" / "detecteur.npz"


def test_changement_de_repere_aller_retour():
    for cap in (0.0, 1.0, 3.0, -2.0):
        d, g = vers_repere_avion(30.0, -12.0, cap)
        x, y = depuis_repere_avion(d, g, cap)
        assert (x, y) == pytest.approx((30.0, -12.0))
    # Cap 0 = vers l'Est : un point au Nord est à gauche
    assert vers_repere_avion(0.0, 10.0, 0.0) == pytest.approx((0.0, 10.0))


def test_colonne_penchee_sous_le_vent():
    a = Atmosphere(ConfigAtmosphere(vent_min=4, vent_max=4, turbulence=0.0), np.random.default_rng(0))
    th = Thermique(x=0, y=0, w_coeur=2.0, rayon=50, naissance=-100, duree=1000)
    x0, y0 = a.centre(th, 0.0)
    x2, y2 = a.centre(th, 200.0)
    assert (x0, y0) == (0.0, 0.0)
    # 200 m à 2 m/s = 100 s de montée, à 4 m/s de vent = 400 m sous le vent
    assert math.hypot(x2, y2) == pytest.approx(400.0)
    assert np.dot([x2, y2], a.vent) > 0


def test_kalman_retrouve_une_thermique_en_spiralant():
    xc, yc, W, R = 40.0, -25.0, 2.5, 50.0
    f = FiltreKalmanThermique()
    rng = np.random.default_rng(0)
    for k in range(200):     # cercle de 30 m de rayon autour d'un point décalé du centre
        a = k * 0.3
        x, y = 20 + 30 * math.cos(a), -10 + 30 * math.sin(a)
        netto = W * math.exp(-((x - xc) ** 2 + (y - yc) ** 2) / R**2) + rng.normal(0, 0.1)
        f.mettre_a_jour(x, y, netto)
    presence, dx, dy, w = f.estimation(0.0, 0.0)
    assert presence == 1.0
    assert math.hypot(dx - xc, dy - yc) < 15.0
    assert w == pytest.approx(W, abs=0.5)


def test_carte_retrouve_la_source():
    carte = CarteThermiques()
    vent = np.array([3.0, 0.0])
    source = (-200.0, 100.0)
    # Ascendances rencontrées à différentes hauteurs au-dessus de la même source (w = 2 m/s)
    for k, h in enumerate([80, 150, 220, 300]):
        x = source[0] + vent[0] * h / 2.0
        carte.observer(10.0 * k, x, source[1], h, 1.8, vent)
    i, j = np.unravel_index(np.argmax(carte.sources), carte.sources.shape)
    sx = (i + 0.5) * carte.case - carte.demi
    sy = (j + 0.5) * carte.case - carte.demi
    assert math.hypot(sx - source[0], sy - source[1]) < 3 * carte.case
    # Prédiction à 200 m : au-dessus de la source, décalée sous le vent
    cx, cy, _ = carte.candidats(0.0, 0.0, 200.0, vent)[0]
    attendu = source[0] + vent[0] * 200.0 / carte.W_TYPIQUE
    assert abs(cx - attendu) < 150 and abs(cy - source[1]) < 100


@pytest.mark.skipif(not DETECTEUR.exists(), reason="lancer entrainer_detecteur.py")
def test_detecteur_neuronal():
    det = DetecteurNeuronal(DETECTEUR)
    sortie = det(np.zeros((5, N_ENTREES_DETECTEUR), dtype=np.float32))
    assert sortie.shape == (5, 4)
    assert np.all((sortie[:, 0] >= 0) & (sortie[:, 0] <= 1))
    env = EnvPlaneur(ConfigEnv(perception="neuronal", detecteur=str(DETECTEUR), vols_par_journee=3))
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


def test_journee_garde_sources_et_carte():
    env = EnvPlaneur(ConfigEnv(perception="kalman", vols_par_journee=3, proba_pente=0.0))
    env.reset(seed=1)
    sources = env.atmo.sources.copy()
    env.carte.sources[10, 10] = 5.0          # simule une carte déjà apprise
    env.reset()                              # vol 2 : même journée
    assert np.array_equal(env.atmo.sources, sources)
    assert env.carte.sources[10, 10] == 5.0
    env.reset()                              # vol 3
    env.reset()                              # vol 4 = nouvelle journée
    assert not np.array_equal(env.atmo.sources, sources) or env.carte.sources[10, 10] == 0.0
    assert env.carte.sources[10, 10] == 0.0


def test_sources_connues_aident_le_chercheur():
    from planeur.heuristique import PiloteChercheur, PiloteThermique
    duree = {}
    for nom, Pilote, cfg in (("classique", PiloteThermique, {}),
                             ("chercheur", PiloteChercheur, {"sources_connues": True})):
        env = EnvPlaneur(ConfigEnv(proba_pente=0.0, **cfg))
        pilote, total = Pilote(env), 0.0
        for g in range(20):
            env.reset(seed=g)
            pilote.reset()
            fini = False
            while not fini:
                _, _, te, tr, info = env.step(pilote(None))
                fini = te or tr
            total += info["temps_vol"]
        duree[nom] = total
    assert duree["chercheur"] > duree["classique"]
