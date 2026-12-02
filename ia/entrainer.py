"""Entraînement de l'IA de vol à voile (PPO, stable-baselines3).

Exemples :
    python entrainer.py                          # 5 millions de pas, tous les planeurs
    python entrainer.py --pas 2e6 --planeurs f5j
    python entrainer.py --reprendre modeles/ia_planeur.zip --pas 3e6
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from planeur.atmosphere import ConfigAtmosphere
from planeur.env import ConfigEnv, EnvPlaneur


def config_atmosphere(args) -> ConfigAtmosphere:
    """Météo réglable en ligne de commande (pour un apprentissage progressif)."""
    reglages = {}
    if args.densite_thermiques is not None:
        reglages["densite_thermiques"] = args.densite_thermiques
    if args.w_max is not None:
        reglages["w_max"] = args.w_max
    return ConfigAtmosphere(**reglages)


def ajouter_options_perception(ap):
    ap.add_argument("--perception", choices=["kalman", "neuronal"],
                    help="donne à l'IA un détecteur de thermiques et la carte d'anticipation")
    ap.add_argument("--detecteur", default=str(DOSSIER / "detecteur.npz"),
                    help="fichier du détecteur neuronal (entrainer_detecteur.py)")
    ap.add_argument("--vols-par-journee", type=int, default=1,
                    help="vols consécutifs sur le même terrain (la carte garde sa mémoire)")
    ap.add_argument("--sources-connues", action="store_true",
                    help="la carte part des sources de thermiques repérées avant le vol (imprécises, avec leurres)")


def config_perception(args) -> dict:
    return {"perception": args.perception,
            "detecteur": args.detecteur if args.perception == "neuronal" else None,
            "vols_par_journee": args.vols_par_journee,
            "sources_connues": args.sources_connues}

DOSSIER = Path(__file__).resolve().parent / "modeles"


class SuiviVols(BaseCallback):
    """Affiche la durée moyenne des vols terminés pendant l'entraînement."""

    def __init__(self, tous_les: int = 100_000):
        super().__init__()
        self.tous_les = tous_les
        self.durees: list[float] = []
        self._prochain = None
        self._debut = time.time()
        self._depart = 0

    def _on_training_start(self) -> None:
        # En reprise d'entraînement, le compteur de pas ne repart pas de zéro
        self._depart = self.num_timesteps
        self._prochain = self.num_timesteps + self.tous_les

    def _on_step(self) -> bool:
        for info, fini in zip(self.locals["infos"], self.locals["dones"]):
            if fini:
                self.durees.append(info["temps_vol"])
        if self.num_timesteps >= self._prochain and self.durees:
            d = np.array(self.durees[-200:])
            self.logger.record("vol/duree_moyenne_s", float(d.mean()))
            print(f"{self.num_timesteps:>9} pas | vols récents : moyenne {d.mean():5.0f} s, "
                  f"médiane {np.median(d):5.0f} s, 20 min atteintes {np.mean(d >= 1199) * 100:3.0f} % "
                  f"| {(self.num_timesteps - self._depart) / (time.time() - self._debut):.0f} pas/s", flush=True)
            self._prochain += self.tous_les
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pas", type=float, default=5e6, help="nombre de pas d'entraînement (1 pas = 0.5 s de vol)")
    ap.add_argument("--planeurs", nargs="+", default=["f5j", "flamingo_2006"])
    ap.add_argument("--proba-pente", type=float, default=0.3)
    ap.add_argument("--envs", type=int, default=4, help="simulations en parallèle (≈ nombre de cœurs)")
    ap.add_argument("--reprendre", type=Path, help="modèle .zip à continuer d'entraîner")
    ap.add_argument("--sortie", type=Path, default=DOSSIER / "ia_planeur.zip")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--penalite-roulis", type=float, default=0.0,
                    help="pénalité par changement d'inclinaison (0.02 : vol plus coulé, moins de va-et-vient)")
    ap.add_argument("--densite-thermiques", type=float, help="thermiques par km² (défaut : 3)")
    ap.add_argument("--w-max", type=float, help="force max des thermiques en m/s (défaut : 3.5)")
    ajouter_options_perception(ap)
    args = ap.parse_args()

    # Le réseau est petit : un seul fil de calcul suffit et laisse les cœurs aux simulations
    torch.set_num_threads(1)

    config = ConfigEnv(planeurs=tuple(args.planeurs), proba_pente=args.proba_pente, penalite_roulis=args.penalite_roulis,
                       atmosphere=config_atmosphere(args), **config_perception(args))
    envs = make_vec_env(EnvPlaneur, n_envs=args.envs, seed=args.graine,
                        env_kwargs={"config": config}, vec_env_cls=SubprocVecEnv)

    if args.reprendre:
        modele = PPO.load(args.reprendre, env=envs)
    else:
        modele = PPO(
            "MlpPolicy", envs,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.995, gae_lambda=0.95,
            learning_rate=3e-4, clip_range=0.2, ent_coef=0.002,
            policy_kwargs={"net_arch": [256, 256]},
            seed=args.graine, verbose=0,
            tensorboard_log=str(DOSSIER / "tensorboard"),
        )

    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        SuiviVols(),
        CheckpointCallback(save_freq=max(500_000 // args.envs, 1), save_path=str(args.sortie.parent / "checkpoints"),
                           name_prefix=args.sortie.stem),
    ]
    modele.learn(total_timesteps=int(args.pas), callback=callbacks, reset_num_timesteps=not args.reprendre)
    modele.save(args.sortie)
    print(f"Modèle enregistré : {args.sortie}")
    envs.close()


if __name__ == "__main__":
    main()
