"""Création d'une session Spark locale, identique dans tout le projet."""
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession


def _windows_setup() -> None:
    """Sous Windows, Spark a besoin de winutils.exe pour écrire des fichiers."""
    if os.name != "nt":
        return
    hadoop = os.environ.get("HADOOP_HOME", r"C:\hadoop")
    if (Path(hadoop) / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = hadoop
        os.environ["PATH"] = str(Path(hadoop) / "bin") + os.pathsep + os.environ["PATH"]
    else:
        print("ATTENTION : winutils.exe introuvable. Lisez la section Windows du README "
              "(l'écriture Parquet et la sauvegarde des modèles échoueront).")


def get_spark(app_name: str = "TrafficSpark", master: str = "local[*]") -> SparkSession:
    """Retourne une session Spark configurée pour un petit jeu de données local.

    - local[*]                : utilise tous les cœurs de la machine ;
    - shuffle.partitions = 8  : 200 (la valeur par défaut) est trop pour ~40 000 lignes ;
    - AQE activé              : Spark ajuste lui-même le plan pendant l'exécution ;
    - fuseau UTC              : les horodatages ne changent pas selon le PC.
    """
    _windows_setup()
    # Les workers Python doivent utiliser le même interpréteur que le notebook.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    spark = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
