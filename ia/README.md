# IA de vol à voile — planeur RC autonome

Objectif : un planeur RC **sans moteur** qui vole le plus longtemps possible en exploitant
seul les **thermiques** et l'**ascendance de pente** (le « vol dynamique » des modélistes).

## Pourquoi un simulateur à nous ?

L'IA apprend par **renforcement** : elle essaie, se trompe, et garde ce qui marche.
Il lui faut des **millions** de pas d'essai. Flight Simulator tourne en temps réel
(10 pas/s) : 5 millions de pas = **6 jours** de simulation non-stop.
Notre simulateur Python est simplifié mais fait **~1 600 pas/s par cœur** :
le même entraînement prend **environ une heure**.

L'idée (classique en robotique) : **apprendre vite en simulation simple → vérifier dans
Flight Simulator → voler en vrai**.

```
 ┌──────────────────────┐   ONNX   ┌───────────────────────┐        ┌──────────────────────┐
 │ 1. Simulateur Python │ ───────► │ 2. Flight Simulator   │ ─────► │ 3. Planeur RC réel   │
 │  apprentissage (PPO) │          │  autopilote C# du     │        │  ArduPilot + Pi      │
 │  ~1 600 pas/s/cœur   │          │  projet (SimConnect)  │        │  (MAVLink)           │
 └──────────────────────┘          └───────────────────────┘        └──────────────────────┘
```

## Ce que voit et fait l'IA

L'IA ne touche **pas directement les gouvernes**. Elle donne, deux fois par seconde :
- une **inclinaison cible** (virer à gauche / à droite, et de combien),
- une **vitesse cible**.

Une boucle interne classique (comme la classe `Pilote`/`Drive` du C#, ou ArduPilot sur
le vrai modèle) traduit ça en ailerons / profondeur et **interdit le décrochage**.
C'est ce qui permet d'utiliser la même IA sur des planeurs différents.

Elle ne reçoit que ce qu'un vrai planeur peut mesurer :
vitesse air, inclinaison, altitude, **vario énergie totale**, position GPS par rapport au pilote,
vent estimé, relief devant (carte), et la **mémoire des 12 dernières secondes de vario**
avec leur position (pour retrouver le cœur d'une thermique).

**Récompense** : gagner de l'énergie (altitude + vitesse), rester en l'air, rester à
moins de 600 m du pilote (visibilité) et sous 400 m de hauteur. Perdre le planeur = grosse pénalité.

## Plusieurs types de planeurs

Les planeurs sont décrits dans [`configs/planeurs.yaml`](configs/planeurs.yaml) par leurs
grandeurs physiques (envergure, surface, masse, traînée) : la polaire en est déduite.

- `f5j` : F5J typique (3,8 m, 1,4 kg). Bon choix : la règle F5J (moteur coupé après la montée,
  puis vol pur) correspond exactement à l'objectif.
- `flamingo_2006` : **valeurs estimées**, à remplacer par vos mesures (pesée, envergure, surface).

Pendant l'entraînement, chaque vol se fait avec un planeur **tiré au hasard** autour de ces
modèles (masse ±20 %, traînée ±25 %...). L'IA apprend donc à piloter « un planeur » et pas
un seul réglage précis : elle reste valable si vos mesures sont imparfaites, ou si vous
changez de modèle. Pour ajouter un planeur, il suffit d'ajouter un bloc dans le YAML.

## Utilisation

```bash
cd ia
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python -m pytest tests                       # tests de la physique
python entrainer.py --pas 6e6                # ≈ 1 h sur 4 cœurs
python evaluer.py modeles/ia_planeur.zip --vols 100 --trace vol.png
python exporter_onnx.py modeles/ia_planeur.zip modeles/ia_planeur.onnx
tensorboard --logdir modeles/tensorboard     # courbes d'apprentissage
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `planeur/modeles.py` | caractéristiques et polaire des planeurs |
| `planeur/atmosphere.py` | vent, thermiques (dérive, durée de vie, couronne descendante), crête, turbulence |
| `planeur/physique.py` | mécanique du vol (bilan d'énergie) + boucle interne |
| `planeur/env.py` | environnement d'apprentissage (gymnasium) |
| `planeur/heuristique.py` | pilotes classiques de référence |
| `entrainer.py`, `evaluer.py`, `exporter_onnx.py` | entraîner, comparer, exporter |

## Limites actuelles du simulateur

- Modèle point-masse : pas de dynamique fine de tangage / roulis (gérée par la boucle interne).
- Thermiques en colonnes idéalisées ; pas de nuages, pas de bulles qui se détachent.
- Pente : crête droite et infinie, vent régulier ; pas de rotor détaillé.
- Pas de **dynamic soaring** (vol en cisaillement de vent à très haute vitesse derrière une
  crête) : il demande un modèle 3D complet et reste une étape ultérieure.

## Feuille de route

1. ✅ Simulateur, environnement, pilotes de référence, entraînement PPO.
2. ⬜ Mesurer le vrai planeur (masse, surface, si possible polaire en vol) et mettre à jour le YAML.
3. ⬜ Brancher l'IA dans l'autopilote C# (`Microsoft.ML.OnnxRuntime`) comme nouveau mode
   et comparer avec Flight Simulator (planeur de MSFS).
4. ⬜ Planeur RC réel : ArduPilot (qui a déjà un mode « SOAR » thermique classique — bonne
   référence de sécurité) + Raspberry Pi qui exécute l'IA et envoie inclinaison/vitesse par MAVLink.
   Toujours avec un pilote humain prêt à reprendre la main.
