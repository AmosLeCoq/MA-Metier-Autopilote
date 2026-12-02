# MA-Metier-Autopilote

Autopilote pour planeur dans Microsoft Flight Simulator, écrit en C# (.NET 10) avec SimConnect.

## Fonctionnalités

| Touche | Action |
|---|---|
| `C` | Cercle complet à gauche (360° mesurés), puis retour en ligne droite |
| `T` | Active / désactive la détection automatique des thermiques |
| `Q` | Quitter (les gouvernes sont remises au neutre) |

- **Croisière** : ailes à plat et tenue du cap de départ (régulation proportionnelle).
- **Thermique** : si le variomètre netto dépasse 4 ft/s, l'avion spirale (≈ 40° d'inclinaison).
  Il ressort quand l'ascendance est restée sous 1 ft/s pendant ~2 s, et garde son nouveau cap.
- **Enregistrement** : un fichier CSV par vol (Bureau/MA-Metier-Autopilote) et, si disponible, la table MySQL `mydb.Data`.
  Si MySQL n'est pas joignable, le programme continue avec le CSV seul.

## Structure

```
controlsV2/
  commandes/         librairie : gouvernes via SimConnect (voir instruction.txt)
  autopilote/        exécutable
    Program.cs       boucle principale (lecture SimConnect, clavier, affichage)
    Pilote.cs        machine à états : croisière / cercle / thermique
    Drive.cs         lois de commande et réglages (gains, débattements)
    Enregistreur.cs  CSV + MySQL
  autopilote.Tests/  tests unitaires (sans simulateur)
Doc/schema.sql       création de la base MySQL
```

## Environnement de développement

- Visual Studio 2026 / .NET 10.0
- Packages NuGet : `MySql.Data`, `SimConnect.NET` (restaurés automatiquement)
- Flight Simulator installé avec le SimConnect SDK :
  https://docs.flightsimulator.com/html/Programming_Tools/SimConnect/SimConnect_SDK.htm

## Configuration (facultative)

| Variable d'environnement | Rôle | Défaut |
|---|---|---|
| `AUTOPILOTE_MYSQL` | Chaîne de connexion MySQL (`off` pour désactiver) | `Server=localhost;Port=3306;Database=mydb;User Id=root;Password=...` |
| `AUTOPILOTE_DATA` | Dossier des CSV | `Bureau/MA-Metier-Autopilote` |

Base de données : `mysql -u root -p < Doc/schema.sql` (la table est aussi créée automatiquement au lancement).

## Compiler et tester

```
cd controlsV2
dotnet build controlsV2.slnx
dotnet test controlsV2.slnx
```

Les réglages (gains, seuils de thermique) sont des constantes en haut de `Drive.cs` et `Pilote.cs`, à ajuster après les essais en vol.
