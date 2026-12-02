using autopilote;
using commandes;
using SimConnect.NET;

class Program
{
    static async Task Main()
    {
        // Configuration (variables d'environnement facultatives)
        //  AUTOPILOTE_MYSQL : chaîne de connexion MySQL ("" ou "off" pour désactiver)
        //  AUTOPILOTE_DATA  : dossier des fichiers CSV (par défaut : Bureau/MA-Metier-Autopilote)
        string? connexion = Environment.GetEnvironmentVariable("AUTOPILOTE_MYSQL") ?? Enregistreur.ConnexionParDefaut;
        if (connexion.Equals("off", StringComparison.OrdinalIgnoreCase)) connexion = null;

        string dossier = Environment.GetEnvironmentVariable("AUTOPILOTE_DATA")
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "MA-Metier-Autopilote");

        using var enregistreur = new Enregistreur(dossier, connexion);
        Console.WriteLine($"Enregistrement CSV : {enregistreur.CheminCsv}");

        // Connexion SimConnect
        var client = new SimConnectClient();
        try
        {
            await client.ConnectAsync();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Impossible de se connecter à Flight Simulator : {ex.Message}");
            Console.WriteLine("Vérifiez que le simulateur est lancé avant le programme.");
            return;
        }
        Console.WriteLine("Connexion à Flight Simulator réussie");

        var controls = new SimConnectControls(client);
        var pilote = new Pilote(controls);
        pilote.Info += message => Console.WriteLine($">> {message}");

        Console.WriteLine("Q = quitter | C = cercle gauche | T = thermique auto (on/off)");

        bool running = true;
        while (running)
        {
            // Gestion clavier
            while (Console.KeyAvailable)
            {
                switch (Console.ReadKey(true).Key)
                {
                    case ConsoleKey.Q:
                        running = false;
                        break;
                    case ConsoleKey.C:
                        pilote.DemanderCercle();
                        break;
                    case ConsoleKey.T:
                        pilote.ThermiqueAuto = !pilote.ThermiqueAuto;
                        Console.WriteLine($">> Thermique auto : {(pilote.ThermiqueAuto ? "activée" : "désactivée")}");
                        break;
                }
            }
            if (!running) break;

            // Données avion
            var etat = new EtatVol(
                Altitude: await client.SimVars.GetAsync<double>("PLANE ALTITUDE", "feet"),
                Vitesse:  await client.SimVars.GetAsync<double>("AIRSPEED INDICATED", "knots"),
                Boussole: await client.SimVars.GetAsync<double>("MAGNETIC COMPASS", "degrees"),
                Roulis:   await client.SimVars.GetAsync<double>("PLANE BANK DEGREES", "radians"),
                Vario:    await client.SimVars.GetAsync<double>("VARIOMETER NETTO", "feet per second"));

            double ax = await client.SimVars.GetAsync<double>("ACCELERATION BODY X", "feet per second squared");
            double ay = await client.SimVars.GetAsync<double>("ACCELERATION BODY Y", "feet per second squared");
            double az = await client.SimVars.GetAsync<double>("ACCELERATION BODY Z", "feet per second squared");

            // Pilotage
            await pilote.Cycle(etat);

            Console.WriteLine($"[{pilote.Mode}] cap {etat.Boussole:F0}°/{pilote.CapConsigne:F0}° " +
                              $"roulis {etat.Roulis:F2} rad | alt {etat.Altitude:F0} ft | vario {etat.Vario:F1} ft/s");

            // Enregistrement
            enregistreur.Ecrire(DateTime.Now, etat, ax, ay, az, pilote.Mode);

            await Task.Delay(100);
        }

        // On rend les commandes au neutre avant de quitter
        await Drive.neutre(controls);
        Console.WriteLine("Enregistrement arrêté.");
    }
}
