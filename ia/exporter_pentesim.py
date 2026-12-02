"""Exporte le réseau de pilotage entraîné vers PenteSim (simulateur 3D dans le navigateur).

    python exporter_pentesim.py modeles/ia_sans_perception.zip ../../pentesim/ia/politique.json

Le fichier contient les poids du réseau « acteur » (51 -> 256 -> 256 -> 2, tanh), en float32
encodé base64, et les constantes de polaire que l'IA reçoit dans ses observations.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from planeur.env import ConfigEnv, EnvPlaneur
from planeur.modeles import charger_planeur


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modele", type=Path)
    ap.add_argument("sortie", type=Path)
    args = ap.parse_args()

    from stable_baselines3 import PPO
    pol = PPO.load(args.modele, device="cpu").policy
    couches = [m for m in pol.mlp_extractor.policy_net if hasattr(m, "weight")] + [pol.action_net]
    cfg = ConfigEnv()
    sortie = {
        "source": f"MA-Metier-Autopilote / {args.modele.name}",
        "entrees": int(couches[0].weight.shape[1]),
        "couches": [{"n_in": int(c.weight.shape[1]), "n_out": int(c.weight.shape[0]),
                     "W": b64(c.weight.detach().numpy().T), "b": b64(c.bias.detach().numpy())} for c in couches],
        "env": {"rayon_vol": cfg.rayon_vol, "altitude_max": cfg.altitude_max, "memoire_vario": cfg.memoire_vario,
                "pas_memoire": cfg.pas_memoire, "dt_decision": cfg.dt_decision},
        "planeurs": {},
    }
    for nom, id_pentesim in (("f5j", "f5j"), ("flamingo_2006", "flamingo")):
        p = charger_planeur(nom)
        sortie["planeurs"][id_pentesim] = {"v_finesse_max": p.v_finesse_max, "chute_min": p.chute_min,
                                           "v_decrochage": p.v_decrochage(), "v_max": p.v_max,
                                           "inclinaison_max": p.inclinaison_max}
    # Vérification : sortie du réseau numpy == sortie de PyTorch
    import torch
    env = EnvPlaneur(cfg)
    obs, _ = env.reset(seed=3)
    z = obs.astype(np.float32)
    for i, c in enumerate(couches):
        z = z @ c.weight.detach().numpy().T + c.bias.detach().numpy()
        if i < len(couches) - 1:
            z = np.tanh(z)
    with torch.no_grad():
        ref = pol.get_distribution(torch.tensor(obs[None])).distribution.mean.numpy()[0]
    assert np.allclose(z, ref, atol=1e-5), (z, ref)
    sortie["test"] = {"obs": obs.tolist(), "action": z.tolist()}
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(sortie, separators=(",", ":")))
    print(f"{args.sortie} : {args.sortie.stat().st_size / 1024:.0f} Ko, action test {z}")


if __name__ == "__main__":
    main()
