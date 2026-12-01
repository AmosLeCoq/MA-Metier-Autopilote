"""Exporte la politique entraînée en ONNX, pour l'utiliser en C# (Microsoft.ML.OnnxRuntime)
dans l'autopilote Flight Simulator, ou sur un calculateur embarqué (Raspberry Pi...).

    python exporter_onnx.py modeles/ia_planeur.zip modeles/ia_planeur.onnx

Entrée  « observation » : float32 [1, N]  (voir planeur/env.py, _observation)
Sortie  « action »      : float32 [1, 2]  dans [-1, 1] : inclinaison cible, vitesse cible
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO


class Politique(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        latent_pi = self.policy.mlp_extractor.forward_actor(self.policy.extract_features(obs))
        return torch.clamp(self.policy.action_net(latent_pi), -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modele", type=Path)
    ap.add_argument("sortie", type=Path)
    args = ap.parse_args()

    modele = PPO.load(args.modele, device="cpu")
    net = Politique(modele.policy).eval()
    n_obs = modele.observation_space.shape[0]
    exemple = torch.zeros(1, n_obs)
    torch.onnx.export(net, exemple, args.sortie, input_names=["observation"], output_names=["action"],
                      dynamic_axes={"observation": {0: "lot"}, "action": {0: "lot"}}, opset_version=17,
                      dynamo=False)

    # Vérification : ONNX donne la même chose que stable-baselines3
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.sortie))
    obs = np.random.default_rng(0).uniform(-1, 1, (16, n_obs)).astype(np.float32)
    onnx_actions = session.run(None, {"observation": obs})[0]
    sb3_actions, _ = modele.predict(obs, deterministic=True)
    ecart = float(np.abs(onnx_actions - sb3_actions).max())
    print(f"Exporté : {args.sortie} ({n_obs} entrées, écart max avec le modèle d'origine {ecart:.2e})")
    assert ecart < 1e-4


if __name__ == "__main__":
    main()
