"""Exécute tout le projet en une seule commande.

    python run_pipeline.py                 # tout
    python run_pipeline.py --sans-streaming

Étapes : 1) nettoyage  2) prédiction du volume  3) niveaux de trafic  4) streaming.
Les résultats sont écrits dans results/ et les modèles dans models/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from traffic import config, plots  # noqa: E402
from traffic.data import clean, load_raw  # noqa: E402
from traffic.features import add_features, chronological_split  # noqa: E402
from traffic.models import (add_level, level_thresholds, save_thresholds,  # noqa: E402
                            train_classifiers, train_regressors)
from traffic.spark import get_spark  # noqa: E402
from traffic.streaming import run_stream, write_replay_files  # noqa: E402


def title(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main(with_streaming: bool = True):
    t0 = time.time()
    config.ensure_dirs()
    spark = get_spark()

    title("1. Chargement et nettoyage")
    df, report = clean(load_raw(spark))
    df.write.mode("overwrite").parquet(str(config.CLEAN_DIR))      # format colonnes, rapide
    (config.RESULTS_DIR / "rapport_nettoyage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in report.items():
        print(f"  {k:40s} {v}")

    data = add_features(spark.read.parquet(str(config.CLEAN_DIR))).cache()
    train, test = chronological_split(data)
    print(f"  train : {train.count()} lignes | test : {test.count()} lignes "
          f"(coupure au {config.SPLIT_DATE})")
    plots.hourly_profile(data)

    title("2. Prédiction du volume (régression)")
    reg_results, reg_name, regressor = train_regressors(train, test)
    reg_results.to_csv(config.RESULTS_DIR / "resultats_regression.csv", index=False)
    print(reg_results.to_string(index=False))
    print(f"  -> meilleur modèle : {reg_name}")
    regressor.write().overwrite().save(str(config.REGRESSOR_PATH))
    plots.regression_comparison(reg_results)
    plots.one_week(regressor.transform(test))

    title("3. Niveaux de trafic (classification)")
    thresholds = level_thresholds(train)
    save_thresholds(thresholds)
    print(f"  seuils (train) : faible < {thresholds[0]:.0f} <= moyen < {thresholds[1]:.0f} <= élevé")
    train_l, test_l = add_level(train, thresholds), add_level(test, thresholds)
    clf_results, clf_name, classifier = train_classifiers(train_l, test_l, regressor)
    clf_results.to_csv(config.RESULTS_DIR / "resultats_classification.csv", index=False)
    print(clf_results.to_string(index=False))
    print(f"  -> meilleur modèle : {clf_name}")
    classifier.write().overwrite().save(str(config.CLASSIFIER_PATH))
    plots.volume_distribution(train, thresholds)
    plots.confusion(classifier.transform(test_l))

    if with_streaming:
        title("4. Streaming simulé (période de test, 1 fichier = 1 mois)")
        files = write_replay_files(spark.read.parquet(str(config.CLEAN_DIR)))
        print(f"  {len(files)} fichiers : {files[0]} … {files[-1]}")
        query = run_stream(spark)
        daily = spark.sql("""
            SELECT date_format(jour.start, 'yyyy-MM-dd') AS jour, heures,
                   volume_moyen_reel, volume_moyen_predit, erreur_moy,
                   heures_elevees_predites, heures_elevees_reelles
            FROM trafic_par_jour ORDER BY jour""").toPandas()
        daily.to_csv(config.RESULTS_DIR / "streaming_par_jour.csv", index=False)
        print(f"  micro-lots traités : {len(query.recentProgress)} | jours agrégés : {len(daily)}")
        print(daily.head(7).to_string(index=False))

    print(f"\nTerminé en {time.time() - t0:.0f} s. Résultats : {config.RESULTS_DIR}")
    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sans-streaming", action="store_true",
                        help="ne pas lancer l'étape 4 (streaming)")
    args = parser.parse_args()
    main(with_streaming=not args.sans_streaming)
