"""Tous les réglages du projet au même endroit.

Règle simple : aucun chemin ni aucun seuil n'est écrit « en dur » ailleurs.
Pour changer un réglage, on le change ici, et tout le projet suit.
"""
from pathlib import Path

# --- Chemins (relatifs à la racine du projet, donc portables Windows / Linux / Mac)
ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
CLEAN_DIR = ROOT / "data" / "processed" / "traffic_clean"   # Parquet nettoyé
STREAM_DIR = ROOT / "data" / "stream_input"                 # fichiers rejoués en streaming
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINT_DIR = ROOT / "checkpoints" / "stream"

REGRESSOR_PATH = MODELS_DIR / "volume_regressor"
CLASSIFIER_PATH = MODELS_DIR / "level_classifier"
THRESHOLDS_PATH = MODELS_DIR / "level_thresholds.json"

# --- Reproductibilité
SEED = 42

# --- Séparation chronologique : on apprend sur le passé, on teste sur le futur
SPLIT_DATE = "2017-10-01"   # test = les 12 derniers mois

# --- Règles de nettoyage (valeurs physiquement impossibles)
TEMP_MIN_K, TEMP_MAX_K = 150.0, 330.0   # soit −123 °C … +57 °C
RAIN_MAX_MM = 100.0                     # > 100 mm en 1 h = erreur de capteur
SNOW_MAX_MM = 10.0

# --- Niveaux de trafic (calculés sur la période d'entraînement uniquement)
LEVEL_QUANTILES = [1 / 3, 2 / 3]
LEVEL_NAMES = ["faible", "moyen", "élevé"]

# --- Heures de pointe (jours ouvrés)
RUSH_HOURS = [6, 7, 8, 15, 16, 17]


def ensure_dirs() -> None:
    """Crée les dossiers de sortie s'ils n'existent pas encore."""
    for d in (CLEAN_DIR.parent, STREAM_DIR, MODELS_DIR, FIGURES_DIR, CHECKPOINT_DIR.parent):
        d.mkdir(parents=True, exist_ok=True)
