using commandes.Interfaces;

namespace autopilote
{
    /// <summary>
    /// Lois de commande de base (vol plat, tenue de cap, virage à inclinaison donnée).
    /// Les fonctions "Calcul..." sont pures (testables sans simulateur),
    /// les fonctions async appliquent le résultat sur les commandes.
    ///
    /// Conventions reprises du code d'origine (testées dans le simulateur) :
    ///  - roulis (PLANE BANK DEGREES, en radians) positif  => aileron positif pour corriger ;
    ///  - erreur de cap positive (trop à droite)           => palonnier négatif.
    /// </summary>
    public static class Drive
    {
        // ---- Réglages (à ajuster en vol) ----

        /// <summary>Gain aileron par radian d'erreur de roulis (0.01 rad => 0.05, comme l'ancien seuil).</summary>
        public const double GainRoulis = 5.0;

        /// <summary>Gain palonnier par degré d'erreur de cap (2° => 0.05, comme l'ancien seuil).</summary>
        public const double GainCap = 0.025;

        /// <summary>Débattement maximum autorisé pour l'aileron et le palonnier (sécurité).</summary>
        public const double DebattementMax = 0.2;

        /// <summary>Inclinaison utilisée pour spiraler dans une thermique (≈ 40°).</summary>
        public const double InclinaisonThermique = 0.7;

        // ---- Calculs purs ----

        /// <summary>Commande aileron proportionnelle pour atteindre l'inclinaison cible (radians).</summary>
        public static double CalculAileron(double angleRoulis, double roulisCible = 0)
            => Clamp(GainRoulis * (angleRoulis - roulisCible), DebattementMax);

        /// <summary>Commande palonnier proportionnelle pour revenir sur le cap de consigne (degrés).</summary>
        public static double CalculPalonnier(double boussole, double capConsigne)
            => Clamp(-GainCap * NormalizeAngle(boussole - capConsigne), DebattementMax);

        /// <summary>Ramène un angle en degrés dans l'intervalle ]-180 ; 180].</summary>
        public static double NormalizeAngle(double angle)
        {
            angle %= 360;
            if (angle <= -180) angle += 360;
            if (angle > 180) angle -= 360;
            return angle;
        }

        static double Clamp(double value, double max) => Math.Max(-max, Math.Min(max, value));

        // ---- Application sur l'avion ----

        /// <summary>Garde les ailes à plat.</summary>
        public static Task vol_Plat(Icommandes controls, double angleRoulis)
            => controls.SetAileron(CalculAileron(angleRoulis));

        /// <summary>Tient le cap de consigne.</summary>
        public static Task cap(Icommandes controls, double boussole, double capConsigne)
            => controls.SetRudder(CalculPalonnier(boussole, capConsigne));

        /// <summary>Maintient une inclinaison donnée (virage), avec un peu de profondeur pour ne pas perdre d'altitude.</summary>
        public static async Task tourner(Icommandes controls, double angleRoulis, double angleFinal = InclinaisonThermique)
        {
            await controls.SetAileron(CalculAileron(angleRoulis, angleFinal));
            await controls.SetElevator(0.05);
        }

        /// <summary>Remet toutes les gouvernes au neutre.</summary>
        public static async Task neutre(Icommandes controls)
        {
            await controls.SetAileron(0);
            await controls.SetRudder(0);
            await controls.SetElevator(0);
        }
    }
}
