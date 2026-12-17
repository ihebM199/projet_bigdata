"""Figures du projet.

Règle : Spark calcule les agrégats (petits), pandas/matplotlib ne fait que
dessiner. On ne fait JAMAIS toPandas() sur les données complètes.
"""
import matplotlib

matplotlib.use("Agg")   # fonctionne aussi sans écran (serveur, script)
import matplotlib.pyplot as plt
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlesize": 12,
    "lines.linewidth": 2, "legend.frameon": False, "axes.axisbelow": True,
})


def _save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def hourly_profile(df: DataFrame):
    """Volume moyen par heure : jour ouvré, week-end, jour férié."""
    kind = (F.when(F.col("is_holiday") == 1, "Jour férié")
             .when(F.col("is_weekend") == 1, "Week-end").otherwise("Jour ouvré"))
    p = (df.withColumn("type_jour", kind).groupBy("type_jour", "hour")
           .agg(F.avg("traffic_volume").alias("v")).toPandas()
           .pivot(index="hour", columns="type_jour", values="v"))
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, color in [("Jour ouvré", BLUE), ("Week-end", ORANGE), ("Jour férié", AQUA)]:
        ax.plot(p.index, p[name], color=color, label=name)
    ax.set(xticks=range(0, 24, 2), xlim=(0, 23), xlabel="Heure", ylabel="Véhicules / heure",
           title="Profil horaire moyen du trafic")
    ax.legend(loc="upper left")
    return _save(fig, "01_profil_horaire.png")


def volume_distribution(df: DataFrame, thresholds):
    """Histogramme du volume avec les seuils des niveaux."""
    h = (df.withColumn("bin", F.floor(F.col("traffic_volume") / 250) * 250)
           .groupBy("bin").count().orderBy("bin").toPandas())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(h["bin"] + 125, h["count"], width=230, color=BLUE)
    for t, name in zip(thresholds, ["seuil faible/moyen", "seuil moyen/élevé"]):
        ax.axvline(t, color=TEXT, ls="--", lw=1)
        ax.annotate(f"{name}\n{t:.0f}", (t, ax.get_ylim()[1] * 0.92), xytext=(5, 0),
                    textcoords="offset points", fontsize=9, color=TEXT, va="top")
    ax.set(xlabel="Véhicules / heure", ylabel="Nombre d'heures",
           title="Distribution du volume et seuils des niveaux (calculés sur le train)")
    return _save(fig, "02_distribution_volume.png")


def regression_comparison(results):
    """RMSE de chaque modèle (plus court = meilleur)."""
    r = results.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [MUTED if n.startswith("Référence") else BLUE for n in r["modele"]]
    ax.barh(r["modele"], r["rmse"], color=colors, height=0.6)
    for i, v in enumerate(r["rmse"]):
        ax.text(v + 15, i, f"{v:.0f}", va="center", fontsize=9, color=TEXT)
    ax.set(xlabel="RMSE (véhicules / heure) — plus petit = meilleur",
           title="Prédiction du volume : modèles vs références (gris)")
    ax.grid(axis="y", visible=False)
    return _save(fig, "03_comparaison_regression.png")


def one_week(pred: DataFrame, start: str = "2018-03-05"):
    """Volume réel vs prédit sur une semaine de la période de test."""
    w = (pred.filter((F.col("date_time") >= start) &
                     (F.col("date_time") < F.date_add(F.lit(start), 7)))
             .select("date_time", "traffic_volume", "prediction").orderBy("date_time").toPandas())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(w["date_time"], w["traffic_volume"], color=BLUE, label="Réel")
    ax.plot(w["date_time"], w["prediction"], color=ORANGE, label="Prédit")
    ax.set(ylabel="Véhicules / heure", title=f"Une semaine de test (à partir du {start})")
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    return _save(fig, "04_semaine_reel_vs_predit.png")


def confusion(pred: DataFrame, pred_col: str = "prediction"):
    """Matrice de confusion des niveaux (en % de chaque niveau réel)."""
    c = (pred.groupBy("level", pred_col).count().toPandas()
             .pivot(index="level", columns=pred_col, values="count").fillna(0))
    c = c.reindex(index=[0.0, 1.0, 2.0], columns=[0.0, 1.0, 2.0], fill_value=0)
    pct = c.div(c.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            v = pct.values[i, j]
            ax.text(j, i, f"{v:.0f} %", ha="center", va="center",
                    color="white" if v > 55 else TEXT, fontsize=11)
    ax.set_xticks(range(3), config.LEVEL_NAMES)
    ax.set_yticks(range(3), config.LEVEL_NAMES)
    ax.set(xlabel="Niveau prédit", ylabel="Niveau réel", title="Matrice de confusion (test)")
    ax.grid(False)
    return _save(fig, "05_matrice_confusion.png")
