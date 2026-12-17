# Prédiction du trafic urbain avec PySpark

Projet Big Data simple et complet sur le jeu **Metro Interstate Traffic Volume**
(UCI n° 492, autoroute I‑94, Minneapolis–Saint Paul, 2012‑2018).

Il répond à trois questions :

1. **Combien de véhicules passeront dans une heure donnée ?** → régression
2. **Le trafic sera‑t‑il faible, moyen ou élevé ?** → classification
3. **Peut‑on traiter les observations au fil de l'eau ?** → Spark Structured Streaming (simulé)

> Tout le projet se lance avec **une seule commande** (`python run_pipeline.py`, ~2 min)
> ou pas à pas avec **4 notebooks courts et commentés**.

---

## Sommaire

1. [Résultats en un coup d'œil](#1-résultats-en-un-coup-dœil)
2. [Structure du projet](#2-structure-du-projet)
3. [Guide de démarrage](#3-guide-de-démarrage)
4. [Lancer le projet](#4-lancer-le-projet)
5. [Comprendre le projet en 5 étapes](#5-comprendre-le-projet-en-5-étapes)
6. [Les bonnes pratiques appliquées](#6-les-bonnes-pratiques-appliquées)
7. [Dépannage](#7-dépannage)
8. [Limites et améliorations](#8-limites-et-améliorations)

Pour préparer l'oral : **[docs/GUIDE_SOUTENANCE.md](docs/GUIDE_SOUTENANCE.md)**.
Pour savoir ce qui vient de chaque projet d'origine : **[docs/ORIGINE_DU_PROJET.md](docs/ORIGINE_DU_PROJET.md)**.

---

## 1. Résultats en un coup d'œil

**Données :** 48 204 lignes brutes → **40 564 heures propres**.
Entraînement : avant le 1er octobre 2017 (31 831 heures). Test : les 12 mois suivants (8 733 heures).

**Prédiction du volume (test)**

| Modèle | RMSE | MAE | R² |
|---|---:|---:|---:|
| **Forêt aléatoire** | **396** | **237** | **0,960** |
| Gradient boosting (GBT) | 398 | 243 | 0,960 |
| *Référence : profil horaire* | *539* | *327* | *0,926* |
| Régression linéaire | 717 | 551 | 0,869 |
| *Référence : moyenne globale* | *1 978* | *1 733* | *0,000* |

→ Environ **26 % d'erreur en moins** que la référence « profil horaire ».

**Niveaux de trafic (test)** — seuils calculés sur le train : faible < 2 256 ≤ moyen < 4 584 ≤ élevé

| Modèle | Accuracy | F1 pondéré |
|---|---:|---:|
| Régresseur + seuils | 0,903 | 0,903 |
| **Forêt aléatoire** | 0,901 | 0,901 |
| Régression logistique | 0,820 | 0,820 |
| *Référence : classe majoritaire* | *0,347* | *0,179* |

→ Un seul bon régresseur suffit à classer les niveaux aussi bien qu'un classifieur dédié.

Les figures sont dans `results/figures/` après exécution.

---

## 2. Structure du projet

```text
traffic-spark/
├── README.md                  ← ce guide
├── requirements.txt           ← dépendances (versions fixées)
├── pyproject.toml             ← rend le dossier src/ installable (pip install -e .)
├── run_pipeline.py            ← lance TOUT le projet en une commande
│
├── data/raw/                  ← CSV original (jamais modifié)
├── src/traffic/               ← le code, un fichier par étape
│   ├── config.py              ←   tous les chemins et réglages
│   ├── spark.py               ←   création de la session Spark
│   ├── data.py                ←   étape 1 : chargement + nettoyage
│   ├── features.py            ←   étape 2 : variables + pipeline Spark ML
│   ├── models.py              ←   étapes 3-4 : régression + niveaux
│   ├── streaming.py           ←   étape 5 : streaming simulé
│   ├── plots.py               ←   figures
│   └── check_env.py           ←   vérification de l'installation
├── notebooks/                 ← 4 notebooks qui EXPLIQUENT (ils appellent src/)
│   ├── 01_exploration_nettoyage.ipynb
│   ├── 02_prediction_volume.ipynb
│   ├── 03_niveaux_trafic.ipynb
│   └── 04_streaming.ipynb
├── tests/                     ← tests automatiques (pytest)
└── docs/                      ← guide de soutenance, origine du projet
```

Créés automatiquement à l'exécution (ignorés par Git) :
`data/processed/` (Parquet nettoyé), `data/stream_input/` (fichiers rejoués),
`models/` (modèles sauvegardés), `checkpoints/` (état du streaming).
Le dossier `results/` (tableaux et figures) est régénéré à chaque exécution mais conservé
dans le projet, pour pouvoir consulter les résultats sans rien lancer.

**Principe :** le code vit dans `src/` (réutilisable, testé) ; les notebooks
l'appellent et expliquent les résultats. Aucune logique n'est copiée‑collée
d'un notebook à l'autre.

---

## 3. Guide de démarrage

### 3.1 Ce qu'il faut installer

| Outil | Version | Pourquoi |
|---|---|---|
| **Python** | **3.11** (3.10 accepté) | PySpark 3.5 n'est pas prévu pour Python 3.12+ |
| **Java (JDK)** | **17** (11 ou 21 acceptés) | Spark tourne dans la machine virtuelle Java |
| **winutils** | Windows seulement | Spark en a besoin pour écrire des fichiers sous Windows |

Vérifier ce qui est déjà installé :

```bash
python --version      # ou : py -3.11 --version   (Windows)
java -version
```

### 3.2 Installer Java 17

- **Windows / macOS :** téléchargez *Temurin 17 (LTS)* sur <https://adoptium.net>. Sous Windows,
  cochez pendant l'installation **« Set JAVA_HOME »** et **« Add to PATH »**.
- **Ubuntu / Debian :** `sudo apt install openjdk-17-jdk`
- **macOS avec Homebrew :** `brew install openjdk@17`

Fermez puis rouvrez le terminal, et vérifiez avec `java -version`.

### 3.3 Windows uniquement : winutils

Sans cette étape, l'écriture du Parquet et la sauvegarde des modèles échouent.

1. Créez le dossier `C:\hadoop\bin`.
2. Téléchargez **`winutils.exe`** et **`hadoop.dll`** (version Hadoop 3.3.x), par exemple depuis le
   dépôt GitHub `cdarlint/winutils`, dossier `hadoop-3.3.5/bin`, et placez‑les dans `C:\hadoop\bin`.
3. Déclarez la variable d'environnement (PowerShell) puis **rouvrez le terminal** :
   ```powershell
   [Environment]::SetEnvironmentVariable("HADOOP_HOME", "C:\hadoop", "User")
   ```

Le code ajoute lui‑même `C:\hadoop\bin` au `PATH` au démarrage de Spark (voir `src/traffic/spark.py`).

### 3.4 Créer l'environnement Python

Placez‑vous **à la racine du projet** (le dossier qui contient ce README).

**Windows (PowerShell)**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```
Si PowerShell refuse l'activation :
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, puis recommencez.

**macOS / Linux**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` installe le dossier `src/traffic` comme un paquet : on peut alors écrire
`import traffic` depuis n'importe où (notebooks, tests, scripts).

### 3.5 Vérifier l'installation

```bash
python -m traffic.check_env
```

Résultat attendu :
```text
  [OK] Python 3.11
  [OK] Java : openjdk version "17..."
  [OK] PySpark 3.5.8
  [OK] winutils.exe dans C:\hadoop\bin      (Windows seulement)
  [OK] Jeu de données présent

Tout est prêt !
```

Le CSV est fourni dans `data/raw/`. S'il manque, téléchargez‑le sur
<https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume>
et placez `Metro_Interstate_Traffic_Volume.csv` dans `data/raw/` **sans le renommer**.

---

## 4. Lancer le projet

Toujours depuis la racine du projet, environnement activé.

### Option A — Tout en une commande (recommandé pour vérifier)

```bash
python run_pipeline.py                  # ~2 minutes
python run_pipeline.py --sans-streaming # sans l'étape 4
```

Le script affiche chaque étape et écrit :

| Fichier | Contenu |
|---|---|
| `results/rapport_nettoyage.json` | combien de lignes chaque règle a retirées |
| `results/resultats_regression.csv` | les 5 lignes du tableau de régression |
| `results/resultats_classification.csv` | les 4 lignes du tableau de classification |
| `results/streaming_par_jour.csv` | les agrégats journaliers du flux |
| `results/figures/*.png` | 5 figures pour le rapport |
| `models/` | régresseur, classifieur et seuils sauvegardés |

### Option B — Pas à pas dans les notebooks (pour comprendre et présenter)

```bash
jupyter notebook
```
Ouvrez le dossier `notebooks/` et exécutez **dans l'ordre**, de haut en bas :

| Notebook | Ce qu'il fait | Il produit |
|---|---|---|
| `01_exploration_nettoyage` | audit, nettoyage, variables, profil horaire | `data/processed/` |
| `02_prediction_volume` | références + 3 modèles de régression | `models/volume_regressor` |
| `03_niveaux_trafic` | seuils + classification des niveaux | `models/level_classifier` |
| `04_streaming` *(optionnel)* | rejoue la période de test en flux | `results/streaming_par_jour.csv` |

Chaque notebook dépend du précédent. Les notebooks fournis contiennent déjà leurs sorties :
vous pouvez les lire sans rien exécuter.

### Lancer les tests

```bash
pytest
```
6 tests (~15 s) vérifient le CSV, l'extension des jours fériés, le dédoublonnage, les
valeurs impossibles, les variables créées, la séparation chronologique et les niveaux.

### Interface Spark (facultatif)

Pendant qu'un notebook tourne, ouvrez <http://localhost:4040> : on y voit les jobs, les
étapes, le cache et, pendant le notebook 04, l'onglet **Streaming**.
Si le port est pris, Spark utilise 4041, 4042… : `spark.sparkContext.uiWebUrl` donne l'adresse exacte.

---

## 5. Comprendre le projet en 5 étapes

```text
 CSV brut ──► 1. nettoyage ──► Parquet ──► 2. variables ──► découpage chronologique
                                                                │
                               ┌────────────────────────────────┴───────────────┐
                               ▼                                                ▼
                     3. régression du volume                       4. niveaux faible/moyen/élevé
                               │                                                │
                               └──────────────► modèles sauvegardés ◄───────────┘
                                                        │
                                                        ▼
                                5. streaming : nouveaux fichiers ──► prédictions ──► agrégats/jour
```

### Étape 1 — Nettoyage (`data.py`)

| Problème trouvé | Preuve | Traitement |
|---|---|---|
| Jour férié marqué **seulement à minuit** | 61 lignes, toutes à 0 h | étendu à toute la journée (`is_holiday`) |
| **7 629 heures en double** (une ligne par météo) | 0 heure avec des volumes différents | une ligne par heure, ordre déterministe |
| Température à **0 K** | 10 lignes | supprimées (< 150 K ou > 330 K) |
| Pluie de **9 831 mm/h** | 1 ligne | supprimée (> 100 mm/h) |
| `weather_description` redondante | 38 valeurs, détail de `weather_main` | colonne retirée |

### Étape 2 — Variables (`features.py`)

- **Calendrier :** heure, jour de la semaine, mois, week‑end, jour férié, heure de pointe (6‑8 h et 15‑17 h en jour ouvré, choisies d'après le profil horaire).
- **Cycliques :** `sin` et `cos` de l'heure, du jour et du mois, pour que 23 h et 0 h soient voisines.
- **Météo :** température en °C, pluie, neige, nuages, « il pleut », « il neige », catégorie météo.

Tout est mis dans **un `Pipeline` Spark ML** : encodage de la météo → assemblage → normalisation → modèle.

### Étape 3 — Régression (`models.py`)

On compare 3 modèles à 2 références. Le meilleur (forêt aléatoire) est sauvegardé.

### Étape 4 — Niveaux de trafic (`models.py`)

Les seuils sont les tiers du volume **sur le train**. Le volume sert à créer l'étiquette mais
**n'est pas une entrée** du classifieur.

### Étape 5 — Streaming (`streaming.py`)

La période de test est découpée en 12 fichiers mensuels. Spark lit **1 fichier par micro‑lot**,
calcule les mêmes variables (même fonction `add_features`), applique les modèles sauvegardés et
agrège par **fenêtre d'un jour**, avec un **watermark** d'un jour et un **checkpoint**.

---

## 6. Les bonnes pratiques appliquées

| Bonne pratique | Où | Pourquoi |
|---|---|---|
| Code dans `src/`, notebooks courts | tout le projet | pas de copier‑coller, code testable |
| Configuration centralisée | `config.py` | un réglage = un seul endroit |
| Chemins relatifs | `config.py` | marche sur n'importe quel PC |
| Schéma explicite | `data.py` | types sûrs, lecture plus rapide |
| Règles de nettoyage chiffrées | `rapport_nettoyage.json` | décisions justifiables |
| Séparation chronologique | `features.py` | pas d'apprentissage sur le futur |
| Références (baselines) | `models.py` | mesurer le vrai gain du ML |
| `Pipeline` appris sur le train seul | `features.py` | pas de fuite de données |
| Seuils calculés sur le train seul | `models.py` | pas de fuite de données |
| Même code pour l'entraînement et le flux | `add_features` | pas d'écart entraînement / production |
| Parquet pour les données propres | `run_pipeline.py` | format colonnes, rapide, typé |
| `shuffle.partitions = 8`, AQE activé | `spark.py` | adapté à ~40 000 lignes |
| Agrégats calculés par Spark, dessinés par pandas | `plots.py` | jamais `toPandas()` sur tout le jeu |
| Graine aléatoire fixée | `config.py` | résultats reproductibles |
| Versions fixées | `requirements.txt` | même environnement pour tous |
| Tests automatiques | `tests/` | les règles importantes sont vérifiées |
| Données générées ignorées par Git | `.gitignore` | dépôt léger |

---

## 7. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `JAVA_HOME is not set` / `Java gateway process exited` | Java absent ou pas dans le PATH | installer Java 17, rouvrir le terminal, `java -version` |
| `HADOOP_HOME and hadoop.home.dir are unset` ou `UnsatisfiedLinkError` (Windows) | winutils manquant | section 3.3 ; installer aussi le *Visual C++ Redistributable* si `hadoop.dll` ne se charge pas |
| `Python worker failed to connect back` | Spark utilise un autre Python | lancer depuis le `.venv` activé (le code fixe `PYSPARK_PYTHON` automatiquement) |
| `ModuleNotFoundError: traffic` | paquet non installé | `pip install -e .` depuis la racine |
| `Path does not exist: .../traffic_clean` | notebooks lancés dans le désordre | exécuter 01, puis 02, 03, 04 |
| `OutOfMemoryError` | mémoire du driver insuffisante | fermer les autres notebooks ; augmenter `spark.driver.memory` dans `spark.py` |
| Port 4040 occupé | une autre session Spark tourne | normal, Spark prend 4041 ; ou redémarrer le kernel |
| Heures décalées d'une heure dans un `collect()` | Python convertit en heure locale, Spark est en UTC | extraire heures et dates **dans Spark** (`F.hour`, `date_format`) ou utiliser `toPandas()` |
| Le streaming ne lit rien | checkpoint d'une ancienne exécution | `run_stream()` le supprime ; sinon effacer `checkpoints/` |

---

## 8. Limites et améliorations

**Limites (à dire à l'oral)**
- Le jeu ne contient **ni vitesse ni densité** : les niveaux sont des niveaux de **volume**, pas une congestion mesurée.
- **Un seul découpage** chronologique (pas de validation glissante).
- Pas de variables de retard (volume de l'heure précédente), car la série a des **trous**.
- Les seuils sont **relatifs** à la période d'entraînement ; ils devront être recalculés si le trafic évolue.
- Le streaming est une **relecture** de données historiques, pas un vrai capteur.
- Exécution en **mode local** : pas de mesure de performance sur un vrai cluster.

**Améliorations possibles**
- Validation glissante (*rolling origin*) et recherche d'hyperparamètres chronologique.
- Variables de retard après traitement des trous de la série.
- Source Kafka et écriture du flux vers Parquet/Delta.
- Surveillance de la dérive des données et ré‑entraînement périodique.

---

**Source des données :** Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset].
UCI Machine Learning Repository. <https://doi.org/10.24432/C5X60B>
