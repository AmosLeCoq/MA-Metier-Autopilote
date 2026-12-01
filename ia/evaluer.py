"""Compare l'IA aux pilotes de référence sur les mêmes conditions météo (mêmes graines).

    python evaluer.py modeles/ia_planeur.zip
    python evaluer.py modeles/ia_planeur.zip --vols 100 --planeur flamingo_2006 --trace vol.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from entrainer import ajouter_options_perception, config_atmosphere, config_perception
from planeur.env import ConfigEnv, EnvPlaneur
from planeur.heuristique import PiloteChercheur, PiloteLigneDroite, PiloteThermique


class PiloteIA:
    def __init__(self, chemin: Path):
        from stable_baselines3 import PPO
        self.modele = PPO.load(chemin, device="cpu")

    def reset(self):
        pass

    def __call__(self, obs):
        action, _ = self.modele.predict(obs, deterministic=True)
        return action


def voler(env: EnvPlaneur, pilote, graine: int | None, pente: bool, planeur: str | None, trace=False):
    """Un vol. graine=None : vol suivant de la même journée (mêmes sources, carte conservée)."""
    options = {"pente": pente}
    if planeur:
        options["planeur"] = planeur
    obs, info = env.reset(seed=graine, options=options)
    pilote.reset()
    points, thermiques = [], []
    fini = False
    while not fini:
        obs, _, te, tr, info = env.step(pilote(obs))
        fini = te or tr
        if trace:
            points.append((env.etat.x, env.etat.y, env.etat.h, env.vario_mesure))
            if len(points) % 20 == 1:   # centre des colonnes actives à la hauteur de l'avion
                for th in env.atmo.thermiques:
                    if th.force(env.t) > 0.3:
                        cx, cy = env.atmo.centre(th, env.etat.h)
                        thermiques.append((cx, cy, th.rayon))
    return info, np.array(points), thermiques


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modele", type=Path, nargs="?")
    ap.add_argument("--vols", type=int, default=50)
    ap.add_argument("--planeur", help="f5j, flamingo_2006... (par défaut : au hasard)")
    ap.add_argument("--trace", type=Path, help="image PNG d'un vol en plaine de chaque pilote")
    ap.add_argument("--densite-thermiques", type=float, help="thermiques par km² (défaut : 3)")
    ap.add_argument("--w-max", type=float, help="force max des thermiques en m/s (défaut : 3.5)")
    ajouter_options_perception(ap)
    args = ap.parse_args()

    env = EnvPlaneur(ConfigEnv(atmosphere=config_atmosphere(args), **config_perception(args)))
    pilotes = {"Ligne droite": PiloteLigneDroite(env), "Thermique (classique)": PiloteThermique(env),
               "Chercheur (carte)": PiloteChercheur(env)}
    if args.modele:
        pilotes["IA"] = PiloteIA(args.modele)

    graines = range(10_000, 10_000 + args.vols)   # graines jamais vues à l'entraînement
    print(f"{'Pilote':<24}{'Terrain':<9}{'moyenne':>9}{'médiane':>9}{'20 min':>8}{'perdu':>7}")
    for nom, pilote in pilotes.items():
        for pente in (False, True):
            # En journée, seule la première graine de chaque journée crée un nouveau terrain
            n_jour = 1 if pente else args.vols_par_journee
            infos = [voler(env, pilote, g if (g - graines[0]) % n_jour == 0 else None, pente, args.planeur)[0]
                     for g in graines]
            d = np.array([i["temps_vol"] for i in infos])
            perdus = np.mean([i["perdu"] for i in infos]) * 100
            print(f"{nom:<24}{'pente' if pente else 'plaine':<9}{d.mean():8.0f}s{np.median(d):8.0f}s"
                  f"{np.mean(d >= env.cfg.duree_max - 1) * 100:7.0f}%{perdus:6.0f}%")

    if args.trace:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(pilotes), figsize=(6 * len(pilotes), 5.5))
        for ax, (nom, pilote) in zip(np.atleast_1d(axes), pilotes.items()):
            info, pts, thermiques = voler(env, pilote, graines[0], False, args.planeur, trace=True)
            for x, y, rayon in thermiques:
                ax.add_patch(plt.Circle((x, y), rayon, color="orange", alpha=0.04, lw=0))
            sc = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=2, cmap="viridis")
            ax.plot(0, 0, "r^", label="pilote")
            ax.set_title(f"{nom} : {info['temps_vol']:.0f} s")
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            fig.colorbar(sc, ax=ax, label="altitude (m)")
        fig.tight_layout()
        fig.savefig(args.trace, dpi=110)
        print(f"Trace enregistrée : {args.trace}")


if __name__ == "__main__":
    main()
