using autopilote;

namespace autopilote.Tests;

public class EnregistreurTests
{
    static readonly EtatVol Etat = new(Altitude: 3000, Vitesse: 60, Boussole: 90, Roulis: 0.1, Vario: 2.5);

    [Fact]
    public void SansMySql_EcritQuandMemeLeCsv()
    {
        string dossier = Path.Combine(Path.GetTempPath(), "autopilote-tests-" + Guid.NewGuid());
        string chemin;
        using (var e = new Enregistreur(dossier, "Server=127.0.0.1;Port=1;Database=x;User Id=x;Password=x;Connection Timeout=1;"))
        {
            Assert.False(e.MySqlActif);
            e.Ecrire(DateTime.Now, Etat, 0.1, 0.2, 0.3, ModeVol.Thermique);
            chemin = e.CheminCsv;
        }

        var lignes = File.ReadAllLines(chemin);
        Assert.Equal(2, lignes.Length);
        Assert.StartsWith("Timestamp;", lignes[0]);
        Assert.EndsWith(";2.50;Thermique", lignes[1]);
        Directory.Delete(dossier, true);
    }

    /// <summary>Test d'intégration : lancé seulement si AUTOPILOTE_MYSQL_TEST contient une chaîne de connexion.</summary>
    [Fact]
    public void AvecMySql_CreeLaTableEtInsere()
    {
        string? connexion = Environment.GetEnvironmentVariable("AUTOPILOTE_MYSQL_TEST");
        if (string.IsNullOrEmpty(connexion)) return;

        string dossier = Path.Combine(Path.GetTempPath(), "autopilote-tests-" + Guid.NewGuid());
        using (var e = new Enregistreur(dossier, connexion))
        {
            Assert.True(e.MySqlActif);
            e.Ecrire(DateTime.Now, Etat, 0.1, 0.2, 0.3, ModeVol.Croisiere);
        }
        Directory.Delete(dossier, true);
    }
}
