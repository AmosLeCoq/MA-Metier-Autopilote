"""Entraîne le détecteur neuronal de thermiques (apprentissage supervisé) et le compare au
filtre de Kalman classique.

Dans le simulateur on connaît la position exacte des thermiques : on fait voler un pilote
explorateur, on enregistre (mesures des capteurs, vraie thermique), et le réseau apprend à
retrouver la thermique à partir des seules mesures.

    python entrainer_detecteur.py                  # ≈ 10 min sur 4 cœurs
    python entrainer_detecteur.py --vols 1500 --epoques 40
"""
from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from planeur.atmosphere import ConfigAtmosphere
from planeur.env import ConfigEnv, EnvPlaneur
from planeur.heuristique import PiloteThermique

DOSSIER = Path(__file__).resolve().parent / "modeles"


class PiloteExplorateur(PiloteThermique):
    """Pilote thermique classique entrecoupé de manœuvres au hasard (pour des données variées)."""

    def reset(self):
        super().reset()
        self.manoeuvre_fin = 0.0
        self.manoeuvre = None

    def __call__(self, obs):
        env, r = self.env, self.env.np_random
        t = env.t
        if t >= self.manoeuvre_fin:
            if r.random() < 0.4:
                self.manoeuvre = (r.uniform(-1, 1), r.uniform(-1, 0.5))   # inclinaison, vitesse
            else:
                self.manoeuvre = None
            self.manoeuvre_fin = t + r.uniform(5, 25)
        distance = math.hypot(env.etat.x, env.etat.y)
        if self.manoeuvre is not None and distance < 0.7 * env.cfg.rayon_vol:
            return np.array(self.manoeuvre, dtype=np.float32)
        return super().__call__(obs)


def collecter(args):
    """Fait voler `n` vols et renvoie (entrées, vérité, estimation Kalman)."""
    graine, n = args
    entrees, verites, kalmans = [], [], []
    rng = np.random.default_rng(graine)
    for k in range(n):
        # Météo variée : de rares à nombreuses thermiques
        atmo = ConfigAtmosphere(densite_thermiques=float(rng.uniform(2, 10)), w_max=float(rng.uniform(2.5, 4.5)))
        env = EnvPlaneur(ConfigEnv(proba_pente=0.0, perception="kalman", atmosphere=atmo))
        env.reset(seed=graine * 100_000 + k)
        pilote = PiloteExplorateur(env)
        pilote.reset()
        fini = False
        while not fini:
            _, _, te, tr, _ = env.step(pilote(None))
            fini = te or tr
            if len(env.historique.mesures) >= 10:      # au moins 5 s d'historique
                entrees.append(env.entrees_detecteur())
                verites.append(env.verite_thermique())
                kalmans.append(np.array(env.detection, dtype=np.float32))
    return np.array(entrees), np.array(verites), np.array(kalmans)


def scores(pred, verite, seuil=0.5):
    """Précision / rappel de la détection et erreur de position du centre (m)."""
    p = pred[:, 0] > seuil
    v = verite[:, 0] > 0.5
    precision = (p & v).sum() / max(p.sum(), 1)
    rappel = (p & v).sum() / max(v.sum(), 1)
    les_deux = p & v
    erreur = np.hypot(pred[les_deux, 1] - verite[les_deux, 1], pred[les_deux, 2] - verite[les_deux, 2])
    proches = v & (np.hypot(verite[:, 1], verite[:, 2]) < 100)
    rappel_proche = (p & proches).sum() / max(proches.sum(), 1)
    return {
        "précision": precision, "rappel": rappel, "rappel <100 m": rappel_proche,
        "erreur centre médiane (m)": float(np.median(erreur)) if len(erreur) else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vols", type=int, default=800)
    ap.add_argument("--epoques", type=int, default=30)
    ap.add_argument("--coeurs", type=int, default=4)
    ap.add_argument("--sortie", type=Path, default=DOSSIER / "detecteur.npz")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.coeurs)

    debut = time.time()
    par_coeur = max(1, args.vols // (args.coeurs * 4))
    taches = [(g + 1, par_coeur) for g in range(args.coeurs * 4)]
    with Pool(args.coeurs) as pool:
        lots = pool.map(collecter, taches)
    X = np.concatenate([l[0] for l in lots]).astype(np.float32)
    Y = np.concatenate([l[1] for l in lots]).astype(np.float32)
    K = np.concatenate([l[2] for l in lots]).astype(np.float32)
    print(f"{len(X)} exemples collectés en {time.time() - debut:.0f} s "
          f"({Y[:, 0].mean() * 100:.0f} % près d'une thermique)", flush=True)

    # Séparation entraînement / test par vols entiers (le dernier quart des lots = test)
    n_test_lots = max(1, len(lots) // 4)
    n_test = sum(len(l[0]) for l in lots[-n_test_lots:])
    Xtr, Ytr, Xte, Yte, Kte = X[:-n_test], Y[:-n_test], X[-n_test:], Y[-n_test:], K[-n_test:]

    moy = Xtr.mean(0)
    ecart = Xtr.std(0) + 1e-3
    xt = torch.tensor((Xtr - moy) / ecart)
    yt = torch.tensor(Ytr)

    reseau = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 4),
    )
    opt = torch.optim.AdamW(reseau.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epoques)
    bce = torch.nn.BCEWithLogitsLoss()

    for epoque in range(args.epoques):
        perm = torch.randperm(len(xt))
        total = 0.0
        for i in range(0, len(xt), 1024):
            idx = perm[i:i + 1024]
            sortie, cible = reseau(xt[idx]), yt[idx]
            masque = cible[:, 0]
            perte = bce(sortie[:, 0], masque)
            if masque.sum() > 0:
                erreur_pos = torch.nn.functional.smooth_l1_loss(
                    sortie[:, 1:3], cible[:, 1:3] / 100.0, reduction="none").sum(1)
                erreur_w = (sortie[:, 3] - cible[:, 3] / 2.0) ** 2
                perte = perte + ((erreur_pos + erreur_w) * masque).sum() / masque.sum()
            opt.zero_grad()
            perte.backward()
            opt.step()
            total += float(perte.detach()) * len(idx)
        sched.step()
        if epoque % 5 == 4 or epoque == args.epoques - 1:
            print(f"  époque {epoque + 1:>3} : perte {total / len(xt):.4f}", flush=True)

    # Sauvegarde en numpy (exécution sans torch, portable en C#)
    poids = {"moy": moy, "ecart": ecart}
    lineaires = [m for m in reseau if isinstance(m, torch.nn.Linear)]
    for i, couche in enumerate(lineaires):
        poids[f"W{i}"] = couche.weight.detach().numpy().T.copy()
        poids[f"b{i}"] = couche.bias.detach().numpy().copy()
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.sortie, **poids)

    from planeur.perception import DetecteurNeuronal
    det = DetecteurNeuronal(args.sortie)
    pred = det(Xte)
    print(f"\nRésultats sur {len(Xte)} exemples de test (vols jamais vus) :")
    print(f"{'':28}{'Kalman (ArduPilot)':>20}{'Réseau de neurones':>20}")
    sk, sn = scores(Kte, Yte), scores(pred, Yte)
    for cle in sk:
        print(f"{cle:28}{sk[cle]:>20.2f}{sn[cle]:>20.2f}")
    print(f"\nDétecteur enregistré : {args.sortie} ({time.time() - debut:.0f} s au total)")


if __name__ == "__main__":
    main()
