"""Image d'un vol de pente simulé pour le F5J et le Flamingo 2006 (pilote classique et IA).

    python tracer_pente.py   ->  docs/vol_pente.png
"""
import sys
from pathlib import Path
RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluer import PiloteIA
from planeur.env import ConfigEnv, EnvPlaneur
from planeur.heuristique import PiloteThermique

BLEU, ORANGE, TXT, TXT2, GRILLE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT,
                     "axes.spines.top": False, "axes.spines.right": False})

env = EnvPlaneur(ConfigEnv(varier_planeur=False))
pilotes = {"Pilote classique": (PiloteThermique(env), BLEU),
           "IA (sans perception)": (PiloteIA(RACINE / "modeles" / "ia_sans_perception.zip"), ORANGE)}
GRAINE = 10003
planeurs = [("f5j", "F5J (3,8 m, 1,4 kg)"), ("flamingo_2006", "Flamingo 2006 (2,85 m, 2,5 kg)")]

fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), gridspec_kw={"width_ratios": [1.1, 1.3, 1.3]})
for ligne, (pl, titre) in enumerate(planeurs):
    traces = {}
    for nom, (p, _) in pilotes.items():
        obs, _ = env.reset(seed=GRAINE, options={"pente": True, "planeur": pl}); p.reset()
        pts, fini = [], False
        while not fini:
            obs, _, te, tr, info = env.step(p(obs)); fini = te or tr
            pts.append((env.t, env.etat.x, env.etat.y, env.etat.h, env.atmo.sol(env.etat.x, env.etat.y)))
        traces[nom] = (np.array(pts), info["temps_vol"])
    a = env.atmo
    # 1) vue de dessus : ascendance de pente à 20 m au-dessus du sol
    ax = axes[ligne, 0]
    xs, ys = np.linspace(-260, 140, 160), np.linspace(-320, 320, 200)
    W = np.array([[a.w_pente(x, y, a.sol(x, y) + 20) for x in xs] for y in ys])
    m = np.abs(W).max()
    im = ax.imshow(W, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin="lower", cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    for nom, (p, c) in pilotes.items():
        pts = traces[nom][0]
        ax.plot(pts[:, 1], pts[:, 2], color=c, lw=1, alpha=0.8, label=nom)
    ax.axvline(a.config.pente_distance, color=TXT2, ls="--", lw=1)
    ax.text(a.config.pente_distance + 4, ys[-1] - 30, "crête", color=TXT2)
    vx, vy = a.vent
    ax.annotate("", xy=(xs[-1] - 50 + vx * 6, ys[0] + 40 + vy * 6), xytext=(xs[-1] - 50, ys[0] + 40),
                arrowprops=dict(arrowstyle="->", color=TXT, lw=1.5))
    ax.text(xs[-1] - 95, ys[0] + 60, f"vent {np.hypot(vx, vy):.1f} m/s", color=TXT)
    fig.colorbar(im, ax=ax, label="ascendance à 20 m du sol (m/s)", fraction=0.05)
    ax.set_title(f"{titre}\nvue de dessus", loc="left")
    ax.set_xlabel("x (m) — Ouest ← → Est"); ax.set_ylabel("y (m)")
    # 2) coupe : hauteur selon x, avec le relief
    ax = axes[ligne, 1]
    xr = np.linspace(-300, 200, 300)
    sol = np.array([a.sol(x, 0) for x in xr])
    ax.fill_between(xr, 0, sol, color="#d9d0c1", lw=0)
    for nom, (p, c) in pilotes.items():
        pts = traces[nom][0]
        ax.scatter(pts[::5, 1], pts[::5, 3], s=3, color=c, alpha=0.5, lw=0)
    ax.set_title("coupe Ouest-Est : altitude et relief", loc="left")
    ax.set_xlabel("x (m)"); ax.set_ylabel("altitude (m)"); ax.grid(color=GRILLE, lw=0.6)
    # 3) hauteur au-dessus du sol dans le temps
    ax = axes[ligne, 2]
    fins = []
    for nom, (p, c) in pilotes.items():
        pts, duree = traces[nom]
        ax.plot(pts[:, 0], pts[:, 3] - pts[:, 4], color=c, lw=2)
        fins.append([pts[-1, 3] - pts[-1, 4], pts[-1, 0], nom, duree, c])
    haut = max((traces[n][0][:, 3] - traces[n][0][:, 4]).max() for n in traces) * 1.1
    fins.sort(key=lambda f: f[0])
    for k in range(1, len(fins)):   # écarte les étiquettes trop proches
        fins[k][0] = max(fins[k][0], fins[k - 1][0] + 0.14 * haut)
    for y, x, nom, duree, c in fins:
        etat = "20 min" if duree >= 1199 else f"posé / crash à {duree:.0f} s"
        ax.text(x + 15, max(y, 0.06 * haut), f"{nom}\n{etat}", color=TXT, va="center", fontsize=9)
    ax.set_ylim(0, haut)
    ax.set_xlim(0, 1450); ax.set_ylim(bottom=0)
    ax.set_title("hauteur au-dessus du sol", loc="left")
    ax.set_xlabel("temps (s)"); ax.set_ylabel("hauteur (m)"); ax.grid(color=GRILLE, lw=0.6)
axes[0, 0].legend(loc="upper left", fontsize=8, frameon=True)
fig.suptitle("Vol de pente simulé — même crête, même vent (graine 10003)", x=0.01, ha="left", fontsize=13, color=TXT)
fig.tight_layout()
fig.savefig(RACINE / "docs" / "vol_pente.png", dpi=110)
print("ok")
