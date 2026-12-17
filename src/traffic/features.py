"""Étape 2 — Créer les variables explicatives et le pipeline Spark ML.

La MÊME fonction add_features() sert pour l'entraînement ET pour le streaming :
les données en temps réel sont transformées exactement comme les données
d'entraînement (pas d'écart entre entraînement et production).
"""
import math

from pyspark.ml import Pipeline
from pyspark.ml.feature import (OneHotEncoder, StandardScaler, StringIndexer,
                                VectorAssembler)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config

TARGET = "traffic_volume"
CATEGORICAL = ["weather_main"]
NUMERIC = [
    # calendrier
    "hour", "dow", "month", "is_weekend", "is_holiday", "is_rush_hour",
    # encodage cyclique : 23 h et 0 h deviennent voisines
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    # météo
    "temp_c", "rain_1h", "snow_1h", "clouds_all", "is_raining", "is_snowing",
]


def add_features(df: DataFrame) -> DataFrame:
    """Ajoute les variables calendaires, cycliques et météo."""
    two_pi = 2 * math.pi
    rush = F.col("hour").isin(config.RUSH_HOURS) & (F.col("is_weekend") == 0) & (F.col("is_holiday") == 0)
    return (df
        .withColumn("temp_c", F.round(F.col("temp") - 273.15, 2))      # kelvin -> °C
        .withColumn("hour", F.hour("date_time"))
        .withColumn("dow", F.dayofweek("date_time"))                    # 1 = dimanche … 7 = samedi
        .withColumn("month", F.month("date_time"))
        .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
        .withColumn("is_rush_hour", rush.cast("int"))
        .withColumn("is_raining", (F.col("rain_1h") > 0).cast("int"))
        .withColumn("is_snowing", (F.col("snow_1h") > 0).cast("int"))
        .withColumn("hour_sin", F.sin(two_pi * F.col("hour") / 24))
        .withColumn("hour_cos", F.cos(two_pi * F.col("hour") / 24))
        .withColumn("dow_sin", F.sin(two_pi * F.col("dow") / 7))
        .withColumn("dow_cos", F.cos(two_pi * F.col("dow") / 7))
        .withColumn("month_sin", F.sin(two_pi * F.col("month") / 12))
        .withColumn("month_cos", F.cos(two_pi * F.col("month") / 12)))


def chronological_split(df: DataFrame, split_date: str = config.SPLIT_DATE):
    """Entraînement = avant split_date ; test = à partir de split_date.

    Jamais de découpage aléatoire sur une série temporelle : ce serait
    apprendre sur le futur pour prédire le passé (fuite d'information).
    """
    train = df.filter(F.col("date_time") < F.lit(split_date))
    test = df.filter(F.col("date_time") >= F.lit(split_date))
    return train, test


def build_pipeline(estimator) -> Pipeline:
    """Préparation + modèle dans UN SEUL objet Pipeline.

    pipeline.fit(train) apprend TOUTES les étapes sur le train uniquement
    (catégories, moyennes de normalisation, modèle) : aucune fuite vers le test.
    Le modèle sauvegardé contient donc aussi la préparation.
    """
    stages = []
    encoded = []
    for col in CATEGORICAL:
        stages.append(StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep"))
        stages.append(OneHotEncoder(inputCol=f"{col}_idx", outputCol=f"{col}_ohe"))
        encoded.append(f"{col}_ohe")
    stages.append(VectorAssembler(inputCols=NUMERIC + encoded, outputCol="raw_features"))
    stages.append(StandardScaler(inputCol="raw_features", outputCol="features"))
    stages.append(estimator)
    return Pipeline(stages=stages)
