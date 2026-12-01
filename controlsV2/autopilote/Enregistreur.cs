using MySql.Data.MySqlClient;
using System.Globalization;

namespace autopilote
{
    /// <summary>
    /// Enregistre les données de vol dans un fichier CSV et, si la base est disponible, dans MySQL.
    /// Si MySQL n'est pas joignable, le programme continue avec le CSV seul.
    /// </summary>
    public sealed class Enregistreur : IDisposable
    {
        public const string ConnexionParDefaut =
            "Server=localhost;Port=3306;Database=mydb;User Id=root;Password=Pa$$w0rd;";

        readonly StreamWriter _csv;
        readonly MySqlConnection? _sql;

        public string CheminCsv { get; }
        public bool MySqlActif => _sql != null;

        public Enregistreur(string dossier, string? connexionMySql)
        {
            Directory.CreateDirectory(dossier);
            CheminCsv = Path.Combine(dossier, $"FlightData_{DateTime.Now:yyyyMMdd_HHmmss}.csv");
            _csv = new StreamWriter(CheminCsv);
            _csv.WriteLine("Timestamp;Altitude_ft;Airspeed_kts;AccelX;AccelY;AccelZ;Heading_deg;Bank_rad;Vario_fts;Mode");

            if (string.IsNullOrWhiteSpace(connexionMySql))
                return;

            try
            {
                var sql = new MySqlConnection(connexionMySql);
                sql.Open();
                using (var cmd = new MySqlCommand(SchemaSql.CreerTableData, sql))
                    cmd.ExecuteNonQuery();
                _sql = sql;
                Console.WriteLine("Connexion MySQL réussie");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"MySQL indisponible ({ex.Message}) : enregistrement en CSV uniquement.");
            }
        }

        public void Ecrire(DateTime timestamp, EtatVol etat, double ax, double ay, double az, ModeVol mode)
        {
            var c = CultureInfo.InvariantCulture;
            _csv.WriteLine(string.Join(";",
                timestamp.ToString("HH:mm:ss.fff", c),
                etat.Altitude.ToString("F0", c),
                etat.Vitesse.ToString("F0", c),
                ax.ToString("F3", c),
                ay.ToString("F3", c),
                az.ToString("F3", c),
                etat.Boussole.ToString("F1", c),
                etat.Roulis.ToString("F3", c),
                etat.Vario.ToString("F2", c),
                mode));
            _csv.Flush();

            if (_sql == null) return;

            const string query = @"
                INSERT INTO Data
                (`Timestamp`, `Altitude_ft`, `Airspeed_kts`, `AccelX_ft_s2`, `AccelY_ft_s2`, `AccelZ_ft_s2`)
                VALUES (@ts, @alt, @spd, @ax, @ay, @az)";

            using var cmd = new MySqlCommand(query, _sql);
            cmd.Parameters.AddWithValue("@ts", timestamp);
            cmd.Parameters.AddWithValue("@alt", (int)etat.Altitude);
            cmd.Parameters.AddWithValue("@spd", (int)etat.Vitesse);
            cmd.Parameters.AddWithValue("@ax", ax);
            cmd.Parameters.AddWithValue("@ay", ay);
            cmd.Parameters.AddWithValue("@az", az);
            cmd.ExecuteNonQuery();
        }

        public void Dispose()
        {
            _csv.Dispose();
            _sql?.Dispose();
        }
    }

    public static class SchemaSql
    {
        /// <summary>Même définition que Doc/schema.sql.</summary>
        public const string CreerTableData = @"
            CREATE TABLE IF NOT EXISTS Data (
                Id            INT AUTO_INCREMENT PRIMARY KEY,
                `Timestamp`   DATETIME(3) NOT NULL,
                Altitude_ft   INT         NOT NULL,
                Airspeed_kts  INT         NOT NULL,
                AccelX_ft_s2  DOUBLE      NOT NULL,
                AccelY_ft_s2  DOUBLE      NOT NULL,
                AccelZ_ft_s2  DOUBLE      NOT NULL
            )";
    }
}
