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
| `planeur/atmosphere.py` | vent, thermiques (sources, colonnes penchées, durée de vie, couronne descendante), crête, turbulence |
| `planeur/physique.py` | mécanique du vol (bilan d'énergie) + boucle interne |
| `planeur/env.py` | environnement d'apprentissage (gymnasium) |
| `planeur/heuristique.py` | pilotes classiques de référence (ligne droite, thermique, chercheur) |
| `planeur/perception.py` | détection (Kalman, réseau de neurones) et carte d'anticipation |
| `entrainer_detecteur.py` | entraîne le détecteur neuronal |
| `entrainer.py`, `evaluer.py`, `exporter_onnx.py` | entraîner, comparer, exporter |

## Limites actuelles du simulateur

- Modèle point-masse : pas de dynamique fine de tangage / roulis (gérée par la boucle interne).
- Thermiques en colonnes idéalisées ; pas de nuages, pas de bulles qui se détachent.
- Pente : crête droite et infinie, vent régulier ; pas de rotor détaillé.
- Pas de **dynamic soaring** (vol en cisaillement de vent à très haute vitesse derrière une
  crête) : il demande un modèle 3D complet et reste une étape ultérieure.

## Détecter et anticiper les thermiques (`planeur/perception.py`)

Un planeur ne « voit » pas les thermiques, il ne sent que son vario. Pour qu'il soit autonome :

1. **Détecter** : à partir des 20 dernières secondes de vario + GPS, dire s'il y a une thermique,
   où est son centre et sa force.
   - `FiltreKalmanThermique` : méthode classique d'ArduPilot (mode SOAR).
   - `DetecteurNeuronal` : réseau de neurones entraîné en simulation (`entrainer_detecteur.py`),
     exécuté en numpy pur (facile à porter en C# ou sur microcontrôleur).
2. **Anticiper** : `CarteThermiques` retient les ascendances, remonte le vent pour retrouver la
   *source* au sol (champ, parking… les thermiques repartent toujours des mêmes endroits) et
   prédit où passera la colonne, penchée par le vent, à la hauteur de l'avion.
   La carte peut partir de **sources connues avant le vol** (`--sources-connues` : repérées sur
   une carte / photo satellite, volontairement imprécises de ±50 m, avec 3 fausses pistes).
3. **Chercher** : `PiloteChercheur` va voir là où la carte prévoit une colonne au lieu d'errer.

Le simulateur modélise des sources fixes, des colonnes ancrées au sol et penchées par le vent, et
des « journées » de plusieurs vols sur le même terrain (`--vols-par-journee`).

| Détecteur (vols de test) | Kalman (ArduPilot) | Réseau de neurones |
|---|---|---|
| Quand il annonce une thermique, il a raison | 15 % | **77 %** |
| Thermiques traversées signalées | 80 % | 55 % |
| Erreur sur le centre (médiane) | 41 m | **30 m** |

## Résultats actuels (100 vols de test, jamais vus à l'entraînement)

Durée moyenne de vol en plaine (thermiques seules, 20 min = maximum simulé) :

| Pilote | Plaine | Pente |
|---|---|---|
| Ligne droite | 239 s | 254 s |
| Thermique classique (vario seul) | 248 s | 1200 s (100 %) |
| Chercheur, carte apprise en vol (journée de 5 vols) | 249 s | — |
| **Chercheur, sources connues avant le vol (imprécises)** | **336 s** | — |
| IA sans perception (6 M pas) | 247 s | 1046 s (79 %) |
| IA avec détecteur neuronal + carte (6 M pas) | 259 s | 1081 s (75 %) |
| *Oracle : connaît toutes les thermiques à moins de 80 m (30 vols)* | *312 s* | |
| *Oracle : connaît toutes les thermiques (30 vols)* | *697 s* | |

Ce qu'on en tire :
- **Savoir *où* chercher compte bien plus que bien centrer.** Un pilote parfait qui ne perçoit
  que les thermiques proches (comme un vario) plafonne à ~310 s ; s'il savait où elles sont, il
  tiendrait ~700 s. Le vario seul ne peut pas voir loin.
- La perception aide l'IA (+5 %), mais peu : elle ne peut pas inventer une information absente.
- La carte apprise en vol n'apporte presque rien : trop peu d'ascendances par vol pour
  localiser les sources, et une source ne « déclenche » pas en permanence.
- **Les sources connues à l'avance donnent +35 %**, même imprécises et avec des leurres :
  c'est la piste la plus prometteuse pour l'autonomie.
- Vol de pente : appris par l'IA seule, mais toujours un peu en dessous du pilote classique.

Pistes suivantes :
1. Carte de sources **a priori** construite depuis l'occupation du sol (champs, routes, villages :
   données OpenStreetMap / photo satellite) + exposition au soleil, puis affinée en vol.
2. Entraîner l'IA avec cette carte (`--perception neuronal --sources-connues`).
3. Autres indices à distance : cumulus, oiseaux, autres planeurs, et la mémoire d'une saison
   entière sur le terrain (journées successives).
4. Réseau à mémoire (LSTM) et entraînements plus longs sur une machine plus puissante.

## Feuille de route

1. ✅ Simulateur, environnement, pilotes de référence, entraînement PPO.
1. 🟨 Détection et anticipation des thermiques (en cours, pistes ci-dessus).
2. ⬜ Mesurer le vrai planeur (masse, surface, si possible polaire en vol) et mettre à jour le YAML.
3. ⬜ Brancher l'IA dans l'autopilote C# (`Microsoft.ML.OnnxRuntime`) comme nouveau mode
   et comparer avec Flight Simulator (planeur de MSFS).
4. ⬜ Planeur RC réel : ArduPilot (qui a déjà un mode « SOAR » thermique classique — bonne
   référence de sécurité) + Raspberry Pi qui exécute l'IA et envoie inclinaison/vitesse par MAVLink.
   Toujours avec un pilote humain prêt à reprendre la main.
