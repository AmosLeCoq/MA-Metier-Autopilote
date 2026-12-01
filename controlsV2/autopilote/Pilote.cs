using commandes.Interfaces;

namespace autopilote
{
    /// <summary>Données de vol lues à chaque cycle.</summary>
    public record EtatVol(
        double Altitude,      // pieds
        double Vitesse,       // nœuds
        double Boussole,      // degrés
        double Roulis,        // radians
        double Vario);        // pieds / seconde (variomètre netto)

    public enum ModeVol
    {
        /// <summary>Ailes à plat et tenue du cap de consigne.</summary>
        Croisiere,
        /// <summary>Cercle complet à gauche (360°), puis retour en croisière.</summary>
        Cercle,
        /// <summary>Spirale dans une ascendance thermique.</summary>
        Thermique,
    }

    /// <summary>
    /// Machine à états de l'autopilote : décide quoi faire à chaque cycle
    /// selon le mode courant et les données de vol.
    /// </summary>
    public class Pilote
    {
        // Seuils de détection de thermique (hystérésis pour éviter d'osciller entre deux modes)
        public const double SeuilEntreeThermique = 4.0;  // ft/s
        public const double SeuilSortieThermique = 1.0;  // ft/s
        public const int CyclesSortieThermique = 20;     // ≈ 2 s à 100 ms par cycle

        readonly Icommandes _controls;

        double? _capConsigne;
        double _capPrecedent;
        double _virageCumule;
        int _cyclesSansAscendance;

        public Pilote(Icommandes controls)
        {
            _controls = controls ?? throw new ArgumentNullException(nameof(controls));
        }

        public ModeVol Mode { get; private set; } = ModeVol.Croisiere;

        /// <summary>Active ou non la détection automatique des thermiques.</summary>
        public bool ThermiqueAuto { get; set; } = true;

        /// <summary>Cap tenu en croisière (null tant qu'aucune mesure n'a été reçue).</summary>
        public double? CapConsigne => _capConsigne;

        /// <summary>Degrés tournés depuis le début du cercle en cours.</summary>
        public double VirageCumule => _virageCumule;

        /// <summary>Message décrivant le dernier changement de mode (pour la console).</summary>
        public event Action<string>? Info;

        /// <summary>Demande un cercle complet à gauche.</summary>
        public void DemanderCercle()
        {
            if (Mode == ModeVol.Cercle) return;
            Mode = ModeVol.Cercle;
            _virageCumule = 0;
            Info?.Invoke("Début du cercle gauche");
        }

        /// <summary>Exécute un cycle de pilotage.</summary>
        public async Task Cycle(EtatVol etat)
        {
            // Le cap de départ est mémorisé à la première mesure
            if (_capConsigne is null)
            {
                _capConsigne = etat.Boussole;
                _capPrecedent = etat.Boussole;
            }

            double variationCap = Drive.NormalizeAngle(etat.Boussole - _capPrecedent);
            _capPrecedent = etat.Boussole;

            switch (Mode)
            {
                case ModeVol.Cercle:
                    await Cercle(etat, variationCap);
                    break;

                case ModeVol.Thermique:
                    await Thermique(etat);
                    break;

                default:
                    if (ThermiqueAuto && etat.Vario >= SeuilEntreeThermique)
                    {
                        Mode = ModeVol.Thermique;
                        _cyclesSansAscendance = 0;
                        Info?.Invoke($"Thermique détectée ({etat.Vario:F1} ft/s)");
                        await Thermique(etat);
                        break;
                    }
                    await Drive.vol_Plat(_controls, etat.Roulis);
                    await Drive.cap(_controls, etat.Boussole, _capConsigne.Value);
                    break;
            }
        }

        async Task Cercle(EtatVol etat, double variationCap)
        {
            // On additionne les variations de cap : le cercle est fini après 360° réels,
            // quelle que soit la vitesse de virage (l'ancienne version s'arrêtait vers 280°).
            _virageCumule += Math.Abs(variationCap);

            if (_virageCumule >= 360)
            {
                await Drive.neutre(_controls);
                Mode = ModeVol.Croisiere;
                Info?.Invoke("Cercle gauche terminé");
                return;
            }

            // Virage constant à gauche (mêmes commandes que la version testée en vol)
            const double angle = 0.05;
            await _controls.SetAileron(-angle);
            await _controls.SetRudder(-angle);
            await _controls.SetElevator(0.02);
        }

        async Task Thermique(EtatVol etat)
        {
            _cyclesSansAscendance = etat.Vario < SeuilSortieThermique ? _cyclesSansAscendance + 1 : 0;

            if (_cyclesSansAscendance >= CyclesSortieThermique)
            {
                await Drive.neutre(_controls);
                // On repart tout droit sur le cap actuel plutôt que de revenir sur l'ancien
                _capConsigne = etat.Boussole;
                Mode = ModeVol.Croisiere;
                Info?.Invoke($"Sortie de thermique, nouveau cap {etat.Boussole:F0}°");
                return;
            }

            await Drive.tourner(_controls, etat.Roulis);
            await _controls.SetRudder(0);
        }
    }
}
