"""Tests rapides : chaque règle importante du projet est vérifiée sur un mini-jeu."""
import csv
from pyspark.sql import functions as F

from traffic import config
from traffic.data import RAW_SCHEMA, clean
from traffic.features import add_features, chronological_split
from traffic.models import add_level


def raw_rows(spark, rows):
    """Crée un petit DataFrame au format brut (date_time déjà en timestamp)."""
    df = spark.createDataFrame(rows, RAW_SCHEMA)
    return df.withColumn("date_time", F.to_timestamp("date_time"))


def row(dt, holiday="None", temp=280.0, rain=0.0, weather="Clear", volume=1000):
    return (holiday, temp, rain, 0.0, 10, weather, "sky is clear", dt, volume)


def test_raw_csv_is_present_and_complete():
    with config.RAW_CSV.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n = sum(1 for _ in reader)
    assert header[-1] == "traffic_volume" and len(header) == 9
    assert n == 48204


def test_holiday_is_extended_to_the_whole_day(spark):
    df = raw_rows(spark, [row("2016-12-25 00:00:00", holiday="Christmas Day"),
                          row("2016-12-25 08:00:00"),
                          row("2016-12-26 08:00:00")])
    out, _ = clean(df)
    # On extrait l'heure et le jour côté Spark (UTC) : collect() convertirait en heure locale.
    flags = {r.d: r.is_holiday for r in out.filter(F.hour("date_time") == 8)
             .select(F.dayofmonth("date_time").alias("d"), "is_holiday").collect()}
    assert flags == {25: 1, 26: 0}


def test_one_row_per_hour_and_impossible_values_removed(spark):
    df = raw_rows(spark, [row("2016-01-01 10:00:00", weather="Clouds"),
                          row("2016-01-01 10:00:00", weather="Mist"),     # même heure
                          row("2016-01-01 11:00:00", temp=0.0),           # 0 K impossible
                          row("2016-01-01 12:00:00", rain=9831.3)])       # pluie impossible
    out, report = clean(df)
    assert out.count() == 1
    assert report["heures_en_double_retirees"] == 1
    assert report["temperature_impossible"] == 1
    assert report["pluie_impossible"] == 1


def test_features(spark):
    df = spark.sql("SELECT timestamp'2018-03-05 07:00:00' AS date_time, 0 AS is_holiday, "
                   "290.15D AS temp, 0.5D AS rain_1h, 0.0D AS snow_1h")   # lundi 7 h, pluie
    r = add_features(df).first()
    assert (r.hour, r.dow, r.is_weekend, r.is_rush_hour, r.is_raining) == (7, 2, 0, 1, 1)
    assert abs(r.temp_c - 17.0) < 1e-9
    assert abs(r.hour_sin ** 2 + r.hour_cos ** 2 - 1) < 1e-9


def test_split_is_chronological(spark):
    df = spark.sql("SELECT * FROM VALUES (timestamp'2017-09-30 23:00:00'), "
                   "(timestamp'2017-10-01 00:00:00') AS t(date_time)")
    train, test = chronological_split(df, "2017-10-01")
    fmt = F.date_format("date_time", "yyyy-MM-dd HH")
    assert [r[0] for r in train.select(fmt).collect()] == ["2017-09-30 23"]
    assert [r[0] for r in test.select(fmt).collect()] == ["2017-10-01 00"]


def test_levels(spark):
    df = spark.createDataFrame([(100,), (3000,), (6000,)], "traffic_volume int")
    levels = [r.level for r in add_level(df, [2000, 4000]).collect()]
    assert levels == [0.0, 1.0, 2.0]
