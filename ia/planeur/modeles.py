"""Caractéristiques des planeurs et calcul de leur polaire."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

G = 9.81
RHO = 1.225  # densité de l'air au niveau de la mer (kg/m³)

CONFIG_PAR_DEFAUT = Path(__file__).resolve().parent.parent / "configs" / "planeurs.yaml"


@dataclass(frozen=True)
class Planeur:
    nom: str
    envergure: float
    surface: float
    masse: float
    cd0: float
    oswald: float
    cl_max: float
    v_max: float
    taux_roulis_max: float  # °/s
    inclinaison_max: float  # °
    description: str = ""

    # ---- grandeurs dérivées ----

    @property
    def allongement(self) -> float:
        return self.envergure**2 / self.surface

    @property
    def k(self) -> float:
        """Coefficient de traînée induite : CD = cd0 + k CL²."""
        return 1.0 / (math.pi * self.oswald * self.allongement)

    def v_decrochage(self, inclinaison: float = 0.0) -> float:
        """Vitesse de décrochage (m/s) pour une inclinaison donnée (rad)."""
        n = 1.0 / max(math.cos(inclinaison), 0.2)
        return math.sqrt(2 * self.masse * G * n / (RHO * self.surface * self.cl_max))

    def cl(self, v: float, inclinaison: float = 0.0) -> float:
        n = 1.0 / max(math.cos(inclinaison), 0.2)
        return 2 * self.masse * G * n / (RHO * v * v * self.surface)

    def taux_chute(self, v: float, inclinaison: float = 0.0) -> float:
        """Taux de chute (m/s, positif vers le bas) en vol stabilisé : puissance de traînée / poids."""
        cl = min(self.cl(v, inclinaison), self.cl_max)
        cd = self.cd0 + self.k * cl * cl
        trainee = 0.5 * RHO * v * v * self.surface * cd
        return trainee * v / (self.masse * G)

    def polaire(self, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        v = np.linspace(self.v_decrochage() * 1.02, self.v_max, n)
        return v, np.array([self.taux_chute(x) for x in v])

    @property
    def v_chute_min(self) -> float:
        v, s = self.polaire()
        return float(v[np.argmin(s)])

    @property
    def v_finesse_max(self) -> float:
        v, s = self.polaire()
        return float(v[np.argmax(v / s)])

    @property
    def chute_min(self) -> float:
        return self.taux_chute(self.v_chute_min)

    @property
    def finesse_max(self) -> float:
        v = self.v_finesse_max
        return v / self.taux_chute(v)

    def resume(self) -> str:
        return (
            f"{self.nom}: {self.envergure} m, {self.masse} kg, "
            f"charge alaire {self.masse / self.surface * 10:.0f} g/dm², "
            f"décrochage {self.v_decrochage():.1f} m/s, "
            f"chute mini {self.chute_min:.2f} m/s à {self.v_chute_min:.1f} m/s, "
            f"finesse {self.finesse_max:.1f} à {self.v_finesse_max:.1f} m/s"
        )


def charger_config(chemin: str | Path = CONFIG_PAR_DEFAUT) -> dict:
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def charger_planeur(nom: str, chemin: str | Path = CONFIG_PAR_DEFAUT) -> Planeur:
    config = charger_config(chemin)
    if nom not in config or nom == "variation":
        types = [k for k in config if k != "variation"]
        raise KeyError(f"Planeur inconnu '{nom}'. Disponibles : {', '.join(types)}")
    return Planeur(nom=nom, **config[nom])


def planeur_aleatoire(base: Planeur, variation: dict, rng: np.random.Generator) -> Planeur:
    """Tire un planeur au hasard autour de `base` (± variation relative, loi uniforme)."""
    changes = {}
    for champ, amplitude in variation.items():
        valeur = getattr(base, champ)
        changes[champ] = valeur * (1 + rng.uniform(-amplitude, amplitude))
    return replace(base, **changes)
