"""Tests de cohérence physique du simulateur et de l'environnement."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planeur.atmosphere import Atmosphere, ConfigAtmosphere, Thermique  # noqa: E402
from planeur.env import ConfigEnv, EnvPlaneur  # noqa: E402
from planeur.heuristique import PiloteLigneDroite, PiloteThermique  # noqa: E402
from planeur.modeles import charger_planeur  # noqa: E402
from planeur.physique import BoucleInterne, EtatPlaneur, integrer  # noqa: E402

AIR_CALME = ConfigAtmosphere(vent_max=0.0, densite_thermiques=0.0, descendance_generale=0.0, turbulence=0.0)


@pytest.mark.parametrize("nom", ["f5j", "flamingo_2006"])
def test_polaire_realiste(nom):
    p = charger_planeur(nom)
    assert 4.0 < p.v_decrochage() < 9.0
    assert 0.15 < p.chute_min < 0.6
    assert 12 < p.finesse_max < 35
    # La chute augmente en virage et à grande vitesse
    assert p.taux_chute(p.v_chute_min * 1.3, math.radians(40)) > p.taux_chute(p.v_chute_min * 1.3)
    assert p.taux_chute(p.v_max) > 3 * p.chute_min


def test_vol_plane_suit_la_polaire():
    p = charger_planeur("f5j")
    e = EtatPlaneur(h=100.0, v=p.v_finesse_max)
    for _ in range(600):   # 60 s
        integrer(e, p, 0.0, 0.0, 0.0, (0.0, 0.0), 0.1)
    assert e.h == pytest.approx(100.0 - 60 * p.taux_chute(p.v_finesse_max), abs=0.05)
    assert math.hypot(e.x, e.y) / (100.0 - e.h) == pytest.approx(p.finesse_max, rel=0.01)


def test_energie_conservee_quand_on_accelere():
    """Accélérer sans traînée échange de l'altitude contre de la vitesse : énergie constante."""
    from dataclasses import replace
    p = replace(charger_planeur("f5j"), cd0=0.0, oswald=1e9)
    e = EtatPlaneur(h=100.0, v=8.0)
    he = e.energie
    for _ in range(50):
        integrer(e, p, 0.0, 0.1, 0.0, (0.0, 0.0), 0.1)
    assert e.v == pytest.approx(13.0)
    assert e.energie == pytest.approx(he, abs=1e-6)
    assert e.h < 100.0


def test_boucle_interne_empeche_le_decrochage():
    p = charger_planeur("f5j")
    b = BoucleInterne(p)
    e = EtatPlaneur(v=p.v_finesse_max, inclinaison=math.radians(40))
    for _ in range(200):
        dphi, dv = b.pas(e, math.radians(40), 0.0, 0.1)   # on demande une vitesse nulle !
        integrer(e, p, dphi, dv, 0.0, (0.0, 0.0), 0.1)
    assert e.v >= p.v_decrochage(e.inclinaison) * 1.1


def test_virage_rayon_theorique():
    p = charger_planeur("f5j")
    e = EtatPlaneur(v=8.0, inclinaison=math.radians(30))
    n = 0
    while e.cap < 2 * math.pi - 0.01 and n < 10_000:
        cap_avant = e.cap
        integrer(e, p, 0.0, 0.0, 0.0, (0.0, 0.0), 0.01)
        n += 1
        if e.cap < cap_avant:
            break
    periode = 2 * math.pi * 8.0 / (9.81 * math.tan(math.radians(30)))
    assert n * 0.01 == pytest.approx(periode, rel=0.01)


def test_thermique_monte_au_coeur_et_descend_autour():
    a = Atmosphere(AIR_CALME, np.random.default_rng(0))
    a.plafond = 1000.0
    a.thermiques = [Thermique(x=0, y=0, w_coeur=3.0, rayon=60, naissance=-500, duree=1000)]
    assert a.w(0, 0, 400) > 2.0
    assert a.w(100, 0, 400) < 0.0
    assert a.w(500, 0, 400) == pytest.approx(0.0, abs=1e-9)
    assert a.w(0, 0, 1100) == 0.0       # au-dessus du plafond


def test_ascendance_de_pente_face_au_vent():
    a = Atmosphere(ConfigAtmosphere(pente=True, vent_pente_min=6, vent_pente_max=6, turbulence=0.0,
                                    densite_thermiques=0.0, descendance_generale=0.0),
                   np.random.default_rng(1))
    crete = a.config.pente_distance
    # vent vers l'Ouest : face Est (x > crête) = ascendance, face Ouest = descendance
    assert a.w(crete + 40, 0, a.sol(crete + 40, 0) + 10) > 0.5
    assert a.w(crete - 40, 0, a.sol(crete - 40, 0) + 10) < -0.5


def test_environnement_gymnasium():
    from gymnasium.utils.env_checker import check_env
    env = EnvPlaneur()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_meme_graine_meme_vol():
    env = EnvPlaneur()
    resultats = []
    for _ in range(2):
        env.reset(seed=42)
        pilote = PiloteLigneDroite(env)
        fini, n = False, 0
        while not fini and n < 300:
            _, _, te, tr, info = env.step(pilote(None))
            fini, n = te or tr, n + 1
        resultats.append((env.etat.x, env.etat.h))
    assert resultats[0] == resultats[1]


def test_pilote_thermique_meilleur_que_ligne_droite():
    env = EnvPlaneur(ConfigEnv(proba_pente=0.0))
    duree = {}
    for Pilote in (PiloteLigneDroite, PiloteThermique):
        pilote, total = Pilote(env), 0.0
        for g in range(12):
            env.reset(seed=g)
            pilote.reset()
            fini = False
            while not fini:
                _, _, te, tr, info = env.step(pilote(None))
                fini = te or tr
            total += info["temps_vol"]
        duree[Pilote] = total
    assert duree[PiloteThermique] > duree[PiloteLigneDroite]
