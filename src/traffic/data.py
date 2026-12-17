"""Étape 1 — Charger et nettoyer les données brutes.

Chaque règle de nettoyage est justifiée et comptée : le rapport de nettoyage
dit exactement combien de lignes chaque règle a retirées.
"""
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType)

from . import config

# Schéma explicite : on ne laisse pas Spark deviner les types (inferSchema est
# plus lent et peut se tromper, par exemple sur les dates).
RAW_SCHEMA = StructType([
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", IntegerType()),
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("date_time", StringType()),
    StructField("traffic_volume", IntegerType()),
])


def load_raw(spark: SparkSession, path=config.RAW_CSV) -> DataFrame:
    """Lit le CSV original (jamais modifié) avec le schéma explicite."""
    df = spark.read.option("header", True).schema(RAW_SCHEMA).csv(str(path))
    return df.withColumn("date_time", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"))


def clean(df: DataFrame) -> tuple[DataFrame, dict]:
    """Nettoie le jeu brut et retourne (données propres, rapport chiffré).

    1. Jours fériés : le CSV ne marque que la ligne de minuit ; on étend
       l'information à toutes les heures de ce jour  ->  colonne is_holiday.
    2. Une seule ligne par heure : une même heure apparaît plusieurs fois
       (une ligne par condition météo) avec le même volume ; on en garde une.
    3. Valeurs impossibles : température < 150 K ou > 330 K, pluie > 100 mm/h,
       neige > 10 mm/h, nuages hors [0, 100], volume manquant ou négatif.
    """
    report = {"lignes_brutes": df.count()}

    # 1) Jours fériés étendus à la journée entière
    holiday_days = (df.filter(F.col("holiday") != "None")
                      .select(F.to_date("date_time").alias("day")).distinct()
                      .withColumn("is_holiday", F.lit(1)))
    df = (df.withColumn("day", F.to_date("date_time"))
            .join(F.broadcast(holiday_days), "day", "left")   # petite table -> broadcast
            .fillna({"is_holiday": 0})
            .drop("day", "holiday"))
    report["jours_feries"] = holiday_days.count()

    # 2) Une ligne par heure (ordre déterministe pour que le résultat soit reproductible)
    report["heures_avec_volumes_contradictoires"] = (
        df.groupBy("date_time").agg(F.countDistinct("traffic_volume").alias("n"))
          .filter("n > 1").count())
    w = Window.partitionBy("date_time").orderBy("weather_main", "weather_description")
    df = df.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
    report["lignes_apres_dedoublonnage"] = df.count()
    report["heures_en_double_retirees"] = report["lignes_brutes"] - report["lignes_apres_dedoublonnage"]

    # 3) Valeurs physiquement impossibles
    rules = {
        "temperature_impossible": (F.col("temp") < config.TEMP_MIN_K) | (F.col("temp") > config.TEMP_MAX_K),
        "pluie_impossible": F.col("rain_1h") > config.RAIN_MAX_MM,
        "neige_impossible": F.col("snow_1h") > config.SNOW_MAX_MM,
        "nuages_hors_plage": (F.col("clouds_all") < 0) | (F.col("clouds_all") > 100),
        "volume_invalide": F.col("traffic_volume").isNull() | (F.col("traffic_volume") < 0),
    }
    counts = df.select([F.sum(F.when(rule, 1).otherwise(0)).alias(name)
                        for name, rule in rules.items()]).first().asDict()
    report.update({name: int(v or 0) for name, v in counts.items()})

    bad = None
    for rule in rules.values():
        bad = rule if bad is None else bad | rule
    df = df.filter(~bad).drop("weather_description")   # redondante avec weather_main

    report["lignes_finales"] = df.count()
    return df, report
