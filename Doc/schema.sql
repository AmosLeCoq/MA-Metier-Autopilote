-- Base de données de l'autopilote (MySQL 8)
-- Usage : mysql -u root -p < Doc/schema.sql
-- Le programme crée aussi la table automatiquement si elle n'existe pas.

CREATE DATABASE IF NOT EXISTS mydb;
USE mydb;

CREATE TABLE IF NOT EXISTS Data (
    Id            INT AUTO_INCREMENT PRIMARY KEY,
    `Timestamp`   DATETIME(3) NOT NULL,
    Altitude_ft   INT         NOT NULL,
    Airspeed_kts  INT         NOT NULL,
    AccelX_ft_s2  DOUBLE      NOT NULL,
    AccelY_ft_s2  DOUBLE      NOT NULL,
    AccelZ_ft_s2  DOUBLE      NOT NULL
);
