"""Étapes 3 et 4 — Prédire le volume, puis classer le niveau de trafic.

Principe : on compare toujours les modèles à des références simples
(« baselines »). Un modèle n'a de valeur que s'il fait mieux qu'elles.
"""
import json
import time

import pandas as pd
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config
from .features import TARGET, build_pipeline

# ---------------------------------------------------------------- régression

def regression_models() -> dict:
    return {
        "Régression linéaire": LinearRegression(labelCol=TARGET, maxIter=50, regParam=0.01),
        "Forêt aléatoire": RandomForestRegressor(labelCol=TARGET, numTrees=50, maxDepth=10,
                                                 seed=config.SEED),
        "Gradient boosting (GBT)": GBTRegressor(labelCol=TARGET, maxIter=50, maxDepth=5,
                                                seed=config.SEED),
    }


def regression_metrics(pred: DataFrame, pred_col: str = "prediction") -> dict:
    ev = RegressionEvaluator(labelCol=TARGET, predictionCol=pred_col)
    return {m: round(ev.evaluate(pred, {ev.metricName: m}), 4) for m in ("rmse", "mae", "r2")}


def baseline_predictions(train: DataFrame, test: DataFrame) -> dict:
    """Deux références simples, calculées sur le train uniquement.

    - Moyenne globale : on prédit toujours la même valeur.
    - Profil horaire  : moyenne du train pour (week-end ?, heure).
    """
    mean = train.agg(F.avg(TARGET)).first()[0]
    profile = train.groupBy("is_weekend", "hour").agg(F.avg(TARGET).alias("prediction"))
    return {
        "Référence : moyenne globale": test.withColumn("prediction", F.lit(mean)),
        "Référence : profil horaire": test.join(F.broadcast(profile), ["is_weekend", "hour"]),
    }


def train_regressors(train: DataFrame, test: DataFrame):
    """Entraîne les références et les modèles, retourne (tableau, meilleur modèle, prédictions)."""
    rows, fitted = [], {}
    for name, pred in baseline_predictions(train, test).items():
        rows.append({"modele": name, **regression_metrics(pred), "duree_s": 0.0})
    for name, estimator in regression_models().items():
        start = time.time()
        model = build_pipeline(estimator).fit(train)
        duration = round(time.time() - start, 1)
        pred = model.transform(test)
        rows.append({"modele": name, **regression_metrics(pred), "duree_s": duration})
        fitted[name] = model
    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    best_name = next(n for n in results["modele"] if n in fitted)
    return results, best_name, fitted[best_name]


# ------------------------------------------------------------ niveaux de trafic

def level_thresholds(train: DataFrame) -> list[float]:
    """Seuils faible / moyen / élevé = tiers du volume, sur le TRAIN uniquement."""
    return train.approxQuantile(TARGET, config.LEVEL_QUANTILES, 0.0)


def add_level(df: DataFrame, thresholds: list[float], source: str = TARGET,
              out: str = "level") -> DataFrame:
    """0 = faible, 1 = moyen, 2 = élevé."""
    low, high = thresholds
    return df.withColumn(out, F.when(F.col(source) < low, 0.0)
                                .when(F.col(source) < high, 1.0).otherwise(2.0))


def save_thresholds(thresholds: list[float], path=config.THRESHOLDS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seuils": thresholds, "niveaux": config.LEVEL_NAMES},
                               ensure_ascii=False, indent=2), encoding="utf-8")


def load_thresholds(path=config.THRESHOLDS_PATH) -> list[float]:
    return json.loads(path.read_text(encoding="utf-8"))["seuils"]


def classification_models() -> dict:
    return {
        "Régression logistique": LogisticRegression(labelCol="level", maxIter=100),
        "Forêt aléatoire": RandomForestClassifier(labelCol="level", numTrees=50, maxDepth=10,
                                                  seed=config.SEED),
    }


def classification_metrics(pred: DataFrame, pred_col: str = "prediction") -> dict:
    ev = MulticlassClassificationEvaluator(labelCol="level", predictionCol=pred_col)
    return {"accuracy": round(ev.evaluate(pred, {ev.metricName: "accuracy"}), 4),
            "f1_pondere": round(ev.evaluate(pred, {ev.metricName: "f1"}), 4)}


def train_classifiers(train: DataFrame, test: DataFrame, regressor=None):
    """train/test doivent déjà contenir la colonne 'level'.

    IMPORTANT : traffic_volume N'EST PAS une variable d'entrée (il sert
    seulement à construire l'étiquette), sinon la tâche serait triviale.
    """
    rows, fitted = [], {}

    # Référence 1 : toujours prédire la classe la plus fréquente du train
    majority = train.groupBy("level").count().orderBy(F.desc("count")).first()["level"]
    rows.append({"modele": "Référence : classe majoritaire",
                 **classification_metrics(test.withColumn("prediction", F.lit(majority))),
                 "duree_s": 0.0})

    # Référence 2 : régression du volume puis application des seuils
    if regressor is not None:
        thresholds = level_thresholds(train)
        pred = add_level(regressor.transform(test), thresholds, source="prediction", out="pred_level")
        rows.append({"modele": "Régresseur + seuils",
                     **classification_metrics(pred, "pred_level"), "duree_s": 0.0})

    for name, estimator in classification_models().items():
        start = time.time()
        model = build_pipeline(estimator).fit(train)
        duration = round(time.time() - start, 1)
        rows.append({"modele": name, **classification_metrics(model.transform(test)),
                     "duree_s": duration})
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values("f1_pondere", ascending=False).reset_index(drop=True)
    best_name = next(n for n in results["modele"] if n in fitted)
    return results, best_name, fitted[best_name]
