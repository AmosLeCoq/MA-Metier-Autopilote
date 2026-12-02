"""Perception des thermiques : les « yeux » de l'IA.

Un planeur ne voit pas les thermiques ; il ne sent que son variomètre. Ce module transforme
l'historique des mesures en informations utiles :

1. DÉTECTER   : y a-t-il une thermique près de moi, où est son centre, quelle est sa force ?
   - `FiltreKalmanThermique` : méthode classique (utilisée par ArduPilot en mode SOAR),
     ajuste un modèle de thermique gaussien aux mesures.
   - `DetecteurNeuronal`     : réseau de neurones entraîné en simulation (où l'on connaît la vérité)
     par `entrainer_detecteur.py`.

2. ANTICIPER  : `CarteThermiques` retient où des thermiques ont été rencontrées, remonte le vent
   pour en déduire leurs *sources* (les thermiques repartent toujours des mêmes endroits), et
   prédit où elles seront à la hauteur de l'avion (colonne penchée sous le vent).

Les positions sont dans le repère sol : à hauteur constante, une colonne thermique ne bouge pas.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

from .modeles import Planeur

N_HISTORIQUE = 40            # échantillons (toutes les 0.5 s) = 20 s de vol
N_ENTREES_DETECTEUR = 3 * N_HISTORIQUE + 2


def vers_repere_avion(dx, dy, cap):
    """Vecteur(s) monde -> (devant, gauche) dans le repère de l'avion."""
    c, s = math.cos(cap), math.sin(cap)
    return dx * c + dy * s, -dx * s + dy * c


def depuis_repere_avion(devant, gauche, cap):
    c, s = math.cos(cap), math.sin(cap)
    return devant * c - gauche * s, devant * s + gauche * c


class Historique:
    """Mémoire glissante des mesures, avec calcul du vario « netto » (mouvement de l'air seul)."""

    def __init__(self, planeur_nominal: Planeur, n: int = N_HISTORIQUE):
        self.planeur = planeur_nominal
        self.mesures = deque(maxlen=n)   # (t, x, y, netto)
        self.n = n

    def reset(self):
        self.mesures.clear()

    def ajouter(self, t, x, y, vario_te, vitesse, inclinaison) -> float:
        # netto = vario énergie totale + chute propre du planeur (polaire nominale, donc imparfaite)
        netto = vario_te + self.planeur.taux_chute(vitesse, inclinaison)
        self.mesures.append((t, x, y, netto))
        return netto

    def positions_relatives(self, x, y):
        """Positions des mesures par rapport à l'avion (repère sol)."""
        m = np.array(self.mesures) if self.mesures else np.zeros((0, 4))
        return m[:, 1] - x, m[:, 2] - y, m[:, 3]

    def entrees_detecteur(self, t, x, y, cap, vitesse, inclinaison) -> np.ndarray:
        dx, dy, netto = self.positions_relatives(x, y)
        devant, gauche = vers_repere_avion(dx, dy, cap)
        k = len(netto)
        bloc = np.zeros((self.n, 3), dtype=np.float32)
        if k:   # le plus récent en premier
            bloc[:k, 0] = devant[::-1] / 100.0
            bloc[:k, 1] = gauche[::-1] / 100.0
            bloc[:k, 2] = netto[::-1] / 2.0
        extra = np.array([vitesse / self.planeur.v_finesse_max - 1.0,
                          inclinaison / math.radians(45)], dtype=np.float32)
        return np.concatenate([bloc.ravel(), extra])


# ---------------------------------------------------------------------------------------------
class FiltreKalmanThermique:
    """Filtre de Kalman étendu sur un modèle de thermique gaussien (méthode d'ArduPilot / Tabor).

    État : [W (force), R (rayon), xc, yc (centre, repère sol)].
    Mesure : netto = W exp(-((x-xc)² + (y-yc)²) / R²).
    """

    SEUIL_ACTIVATION = 0.6   # m/s de netto pour lancer le filtre
    SEUIL_ABANDON = -0.2     # si la force estimée tombe sous ce seuil, on abandonne

    def __init__(self):
        self.actif = False

    def reset(self):
        self.actif = False

    def mettre_a_jour(self, xa, ya, netto):
        """xa, ya : position de l'avion."""
        if not self.actif:
            if netto > self.SEUIL_ACTIVATION:
                self.x = np.array([max(netto, 0.5), 60.0, xa, ya])
                self.P = np.diag([1.0, 400.0, 900.0, 900.0])
                self.actif = True
            return
        # Prédiction : thermique quasi immobile dans la masse d'air (bruit de processus)
        self.P += np.diag([0.001, 0.5, 2.0, 2.0])
        W, R, xc, yc = self.x
        R = max(R, 15.0)
        r2 = (xa - xc) ** 2 + (ya - yc) ** 2
        e = math.exp(-r2 / R**2)
        h = W * e
        H = np.array([e, 2 * W * e * r2 / R**3, 2 * W * e * (xa - xc) / R**2, 2 * W * e * (ya - yc) / R**2])
        S = H @ self.P @ H + 0.3**2
        K = self.P @ H / S
        self.x = self.x + K * (netto - h)
        self.P = (np.eye(4) - np.outer(K, H)) @ self.P
        self.x[1] = float(np.clip(self.x[1], 15.0, 200.0))
        if self.x[0] < self.SEUIL_ABANDON:
            self.actif = False

    def estimation(self, xa, ya):
        """(présence, dx, dy, force) avec dx, dy du centre par rapport à l'avion."""
        if not self.actif:
            return 0.0, 0.0, 0.0, 0.0
        W, _, xc, yc = self.x
        return float(W > 0.3), xc - xa, yc - ya, float(W)


# ---------------------------------------------------------------------------------------------
class DetecteurNeuronal:
    """Petit réseau de neurones (perceptron multicouche) exécuté en numpy pur : rapide et
    facile à porter en C# ou sur un microcontrôleur.

    Sorties : probabilité qu'une thermique soit à moins de 250 m, position de son centre
    (devant / gauche, en mètres), force au cœur (m/s).
    """

    def __init__(self, chemin: str | Path):
        poids = np.load(chemin)
        n = len([k for k in poids.files if k.startswith("W")])
        self.couches = [(poids[f"W{i}"], poids[f"b{i}"]) for i in range(n)]
        self.moy = poids["moy"]
        self.ecart = poids["ecart"]

    def __call__(self, entrees: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(entrees) - self.moy) / self.ecart
        for i, (W, b) in enumerate(self.couches):
            z = z @ W + b
            if i < len(self.couches) - 1:
                z = np.maximum(z, 0.0)
        proba = 1.0 / (1.0 + np.exp(-z[:, 0]))
        return np.column_stack([proba, z[:, 1] * 100.0, z[:, 2] * 100.0, z[:, 3] * 2.0])


# ---------------------------------------------------------------------------------------------
class CarteThermiques:
    """Carte d'anticipation : où sont les sources de thermiques, où passeront les prochaines ?

    À chaque ascendance confirmée à la position P et à la hauteur h, la source au sol se trouve
    *au vent* de P, à une distance vent × h / w (w = vitesse de montée, inconnue entre ~1 et
    4,5 m/s) : on vote pour ce segment. Plusieurs ascendances issues de la même source, à des
    hauteurs différentes, donnent des segments qui se recoupent → la source apparaît.
    Les zones survolées sans ascendance perdent des points.
    Les ascendances sont ensuite attendues au-dessus des sources probables, décalées sous le vent
    selon la hauteur de l'avion.
    """

    W_TYPIQUE = 2.5   # m/s, vitesse de montée supposée pour prédire le décalage

    def __init__(self, taille: float = 3000.0, case: float = 40.0):
        self.case = case
        self.n = int(taille / case)
        self.demi = taille / 2
        self.reset()

    def reset(self):
        self.sources = np.zeros((self.n, self.n), dtype=np.float32)
        self._dernier_vote = -1e9

    def _indice(self, x, y):
        i = np.floor((np.asarray(x) + self.demi) / self.case).astype(int)
        j = np.floor((np.asarray(y) + self.demi) / self.case).astype(int)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        return i, j, ok

    def observer(self, t, x, y, h, netto_moyen, vent):
        """À appeler régulièrement avec le netto moyenné (quelques secondes)."""
        if netto_moyen > 0.8 and t - self._dernier_vote > 5.0:
            montee = np.linspace(1.0, 4.5, 40)
            # Vraisemblance de chaque vitesse de montée (les thermiques à ~2,5 m/s sont les plus courantes)
            vraisemblance = np.exp(-0.5 * ((montee - self.W_TYPIQUE) / 1.0) ** 2)
            decalage = max(h, 0.0) / montee
            i, j, ok = self._indice(x - vent[0] * decalage, y - vent[1] * decalage)
            # Une case ne reçoit qu'un vote par observation (le plus vraisemblable)
            votes: dict[tuple[int, int], float] = {}
            for ci, cj, v in zip(i[ok].tolist(), j[ok].tolist(), vraisemblance[ok].tolist()):
                votes[(ci, cj)] = max(votes.get((ci, cj), 0.0), v)
            total = sum(votes.values())
            for (ci, cj), v in votes.items():
                self.sources[ci, cj] += (netto_moyen - 0.5) * v / total * 3.0
            self._dernier_vote = t
        elif netto_moyen < 0.0:
            # Pas d'ascendance ici : la source qui aurait produit une colonne à cet endroit
            # (au vent, selon la hauteur) est un peu moins probable
            decalage = max(h, 0.0) / self.W_TYPIQUE
            i, j, ok = self._indice(x - vent[0] * decalage, y - vent[1] * decalage)
            if ok:
                self.sources[i, j] *= 0.98

    def ajouter_a_priori(self, x, y, poids: float = 1.0):
        """Source connue avant le vol (champ moissonné, parking, village repéré sur une carte
        ou une photo satellite) : la carte part avec ces sources, puis le vol les confirme ou non."""
        i, j, ok = self._indice(x, y)
        if ok:
            self.sources[i, j] += poids

    def candidats(self, x, y, h, vent, k: int = 3, portee: float = 800.0):
        """Les k points les plus prometteurs (position sol, score) à la hauteur de l'avion."""
        if not self.sources.any():
            return []
        # Lissage léger : une source est un peu étalée (incertitude de position)
        carte = self.sources.copy()
        carte[1:, :] += 0.5 * self.sources[:-1, :]
        carte[:-1, :] += 0.5 * self.sources[1:, :]
        carte[:, 1:] += 0.5 * self.sources[:, :-1]
        carte[:, :-1] += 0.5 * self.sources[:, 1:]
        plats = np.argsort(carte.ravel())[::-1][: 6 * k]
        resultats = []
        decalage = max(h, 0.0) / self.W_TYPIQUE
        for idx in plats:
            score = float(carte.ravel()[idx])
            if score <= 0.05:
                break
            i, j = divmod(int(idx), self.n)
            sx = (i + 0.5) * self.case - self.demi
            sy = (j + 0.5) * self.case - self.demi
            px, py = sx + vent[0] * decalage, sy + vent[1] * decalage
            d = math.hypot(px - x, py - y)
            if d < portee:
                resultats.append((px, py, score / (1.0 + d / 300.0)))
        resultats.sort(key=lambda c: -c[2])
        # Évite deux candidats quasi au même endroit
        filtres = []
        for c in resultats:
            if all(math.hypot(c[0] - f[0], c[1] - f[1]) > 100 for f in filtres):
                filtres.append(c)
            if len(filtres) == k:
                break
        return filtres
