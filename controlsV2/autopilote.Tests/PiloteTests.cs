using autopilote;
using commandes.Interfaces;

namespace autopilote.Tests;

/// <summary>Fausses commandes : mémorise la dernière valeur envoyée, sans simulateur.</summary>
class FakeCommandes : Icommandes
{
    public double Aileron, Elevator, Rudder;
    public int? Heading;
    public Task SetAileron(double value) { Aileron = value; return Task.CompletedTask; }
    public Task SetElevator(double value) { Elevator = value; return Task.CompletedTask; }
    public Task SetRudder(double value) { Rudder = value; return Task.CompletedTask; }
    public Task SetAutopilotHeading(int heading) { Heading = heading; return Task.CompletedTask; }
}

public class DriveTests
{
    [Theory]
    [InlineData(370, 10)]
    [InlineData(-190, 170)]
    [InlineData(180, 180)]
    [InlineData(-180, 180)]
    [InlineData(359 - 1, -2)]
    public void NormalizeAngle_RameneEntreMoins180Et180(double angle, double attendu)
        => Assert.Equal(attendu, Drive.NormalizeAngle(angle), 6);

    [Fact]
    public void Aileron_CorrigeLeRoulisDansLeMemeSensQueLaVersionDOrigine()
    {
        Assert.True(Drive.CalculAileron(0.02) > 0);
        Assert.True(Drive.CalculAileron(-0.02) < 0);
        Assert.Equal(0, Drive.CalculAileron(0));
        Assert.Equal(0.05, Drive.CalculAileron(0.01), 6);
    }

    [Fact]
    public void Aileron_EstLimite()
        => Assert.Equal(Drive.DebattementMax, Drive.CalculAileron(1.0));

    [Fact]
    public void Palonnier_TropADroite_DonnePalonnierNegatif()
    {
        Assert.True(Drive.CalculPalonnier(boussole: 100, capConsigne: 90) < 0);
        Assert.True(Drive.CalculPalonnier(boussole: 80, capConsigne: 90) > 0);
    }

    [Fact]
    public void Palonnier_GereLePassageParLeNord()
    {
        // 355° pour une consigne de 5° : on est 10° trop à gauche, pas 350° trop à droite
        Assert.True(Drive.CalculPalonnier(boussole: 355, capConsigne: 5) > 0);
    }
}

public class PiloteTests
{
    static EtatVol Etat(double cap, double roulis = 0, double vario = 0)
        => new(Altitude: 3000, Vitesse: 60, Boussole: cap, Roulis: roulis, Vario: vario);

    [Fact]
    public async Task PremierCycle_MemoriseLeCapDeDepart()
    {
        var pilote = new Pilote(new FakeCommandes());
        await pilote.Cycle(Etat(cap: 123));
        Assert.Equal(123, pilote.CapConsigne);
        Assert.Equal(ModeVol.Croisiere, pilote.Mode);
    }

    [Fact]
    public async Task Cercle_SeTermineApres360Degres()
    {
        var cmd = new FakeCommandes();
        var pilote = new Pilote(cmd);
        await pilote.Cycle(Etat(cap: 90));
        pilote.DemanderCercle();

        // Virage à gauche de 10° par cycle : 36 cycles pour un tour complet
        double cap = 90;
        for (int i = 0; i < 35; i++)
        {
            cap = (cap - 10 + 360) % 360;
            await pilote.Cycle(Etat(cap));
            Assert.Equal(ModeVol.Cercle, pilote.Mode);
        }

        // L'ancienne version se serait arrêtée vers 280° : on vérifie qu'on est toujours en cercle
        Assert.True(pilote.VirageCumule >= 340);

        await pilote.Cycle(Etat((cap - 10 + 360) % 360));
        Assert.Equal(ModeVol.Croisiere, pilote.Mode);
        Assert.Equal(0, cmd.Aileron);
        Assert.Equal(0, cmd.Rudder);
    }

    [Fact]
    public async Task Thermique_DetecteeEtSpirale()
    {
        var cmd = new FakeCommandes();
        var pilote = new Pilote(cmd);
        await pilote.Cycle(Etat(cap: 0, roulis: 0, vario: 5));

        Assert.Equal(ModeVol.Thermique, pilote.Mode);
        // Ailes à plat alors qu'on vise 0.7 rad : il faut augmenter le roulis (aileron négatif)
        Assert.True(cmd.Aileron < 0);
    }

    [Fact]
    public async Task Thermique_IgnoreeSiDesactivee()
    {
        var pilote = new Pilote(new FakeCommandes()) { ThermiqueAuto = false };
        await pilote.Cycle(Etat(cap: 0, vario: 8));
        Assert.Equal(ModeVol.Croisiere, pilote.Mode);
    }

    [Fact]
    public async Task Thermique_SortieAvecHysteresisEtNouveauCap()
    {
        var pilote = new Pilote(new FakeCommandes());
        await pilote.Cycle(Etat(cap: 0, vario: 5));

        // Une petite baisse passagère ne fait pas sortir de la thermique
        for (int i = 0; i < Pilote.CyclesSortieThermique - 1; i++)
            await pilote.Cycle(Etat(cap: 200, roulis: 0.7, vario: 0));
        Assert.Equal(ModeVol.Thermique, pilote.Mode);

        await pilote.Cycle(Etat(cap: 210, roulis: 0.7, vario: 0));
        Assert.Equal(ModeVol.Croisiere, pilote.Mode);
        Assert.Equal(210, pilote.CapConsigne);
    }
}
