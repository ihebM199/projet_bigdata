"""Étape 5 (optionnelle) — Simuler l'arrivée de nouvelles observations.

On découpe la période de TEST (jamais vue par les modèles) en un fichier
par mois. Spark Structured Streaming lit un fichier à chaque micro-lot,
calcule les mêmes variables qu'à l'entraînement, applique les modèles
sauvegardés, puis agrège par jour.
"""
import shutil

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType)

from . import config
from .features import add_features
from .models import add_level, load_thresholds

# Format d'un événement entrant : les colonnes « brutes » nettoyées.
EVENT_SCHEMA = StructType([
    StructField("date_time", StringType()),
    StructField("is_holiday", IntegerType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", IntegerType()),
    StructField("weather_main", StringType()),
    StructField("traffic_volume", IntegerType()),
])


def write_replay_files(clean: DataFrame, split_date: str = config.SPLIT_DATE,
                       out_dir=config.STREAM_DIR) -> list[str]:
    """Écrit un CSV par mois de la période de test (petits volumes -> pandas suffit)."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    pdf = (clean.filter(F.col("date_time") >= F.lit(split_date))
                .select(*[f.name for f in EVENT_SCHEMA.fields])
                .withColumn("date_time", F.date_format("date_time", "yyyy-MM-dd HH:mm:ss"))
                .orderBy("date_time").toPandas())
    for month, group in pdf.groupby(pdf["date_time"].str[:7]):
        group.to_csv(out_dir / f"trafic_{month}.csv", index=False)
    return sorted(p.name for p in out_dir.glob("*.csv"))


def build_daily_stream(spark: SparkSession) -> DataFrame:
    """Flux : lecture -> variables -> prédictions -> agrégats par jour."""
    regressor = PipelineModel.load(str(config.REGRESSOR_PATH))
    classifier = PipelineModel.load(str(config.CLASSIFIER_PATH))
    thresholds = load_thresholds()

    events = (spark.readStream.schema(EVENT_SCHEMA).option("header", True)
              .option("maxFilesPerTrigger", 1)              # 1 fichier = 1 micro-lot
              .csv(str(config.STREAM_DIR))
              .withColumn("date_time", F.to_timestamp("date_time")))
    events = add_features(events)                              # mêmes variables qu'à l'entraînement
    base = events.columns

    scored = (regressor.transform(events).select(*base, F.col("prediction").alias("pred_volume")))
    scored = (classifier.transform(scored)
              .select(*base, "pred_volume", F.col("prediction").alias("pred_level")))
    scored = add_level(scored, thresholds)                     # niveau réel, pour comparer

    return (scored
        .withWatermark("date_time", "1 day")                    # tolère 1 jour de retard
        .groupBy(F.window("date_time", "1 day").alias("jour"))
        .agg(F.count("*").alias("heures"),
             F.round(F.avg("traffic_volume")).alias("volume_moyen_reel"),
             F.round(F.avg("pred_volume")).alias("volume_moyen_predit"),
             F.round(F.avg(F.abs(F.col("traffic_volume") - F.col("pred_volume")))).alias("erreur_moy"),
             F.sum((F.col("pred_level") == 2).cast("int")).alias("heures_elevees_predites"),
             F.sum((F.col("level") == 2).cast("int")).alias("heures_elevees_reelles")))


def run_stream(spark: SparkSession, query_name: str = "trafic_par_jour"):
    """Lance le flux jusqu'à épuisement des fichiers, puis s'arrête tout seul.

    trigger(availableNow=True) : traite tout ce qui est disponible, lot par lot,
    puis s'arrête -> démonstration reproductible, sans attente arbitraire.
    Le checkpoint mémorise les fichiers déjà lus (reprise après panne).
    """
    shutil.rmtree(config.CHECKPOINT_DIR, ignore_errors=True)   # démo : on repart de zéro
    query = (build_daily_stream(spark).writeStream
             .outputMode("append")                             # une ligne par jour, une fois clôturé
             .format("memory").queryName(query_name)
             .option("checkpointLocation", str(config.CHECKPOINT_DIR))
             .trigger(availableNow=True)
             .start())
    query.awaitTermination()
    return query
