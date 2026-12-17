# Origine du projet : ce qui vient de chaque projet

Ce projet regroupe les points forts de deux projets précédents sur le même jeu de données :

- **Projet A** — `Traffic-Prediction-Project` (notebooks en français, code dans `src/`) ;
- **Projet B** — `bigdata` (notebooks en anglais, nettoyage et streaming très complets).

## Ce qui a été repris

| Point fort | Projet d'origine | Où dans ce projet |
|---|---|---|
| Code rangé dans `src/`, notebooks qui l'appellent | A | `src/traffic/` |
| Configuration et chemins centralisés | A | `config.py` |
| Schéma explicite à la lecture du CSV | A | `data.py` |
| Tests automatiques | A | `tests/` (passés à pytest) |
| Prudence : volume ≠ congestion | A | README, notebook 03 |
| Notebooks en français | A | `notebooks/` |
| Dédoublonnage par heure (7 629 lignes) | B | `data.py` |
| Règles de valeurs impossibles chiffrées | B | `data.py`, `rapport_nettoyage.json` |
| Variables cycliques et heures de pointe | B | `features.py` |
| Références (moyenne, profil horaire) | B | `models.py` |
| `Pipeline` complet appris sur le train seul | B | `features.py` |
| Seuils des niveaux calculés sur le train seul | A et B | `models.py` |
| Volume exclu des entrées du classifieur | B | `models.py` |
| Données nettoyées en Parquet | B | `run_pipeline.py`, notebook 01 |
| Modèles sauvegardés comme Pipelines | B | `models/` |
| Streaming : fenêtre, watermark, checkpoint | B | `streaming.py` |
| Guide de soutenance avec questions | B | `docs/GUIDE_SOUTENANCE.md` |

## Ce qui a été simplifié ou retiré

| Élément | Pourquoi |
|---|---|
| 5 notebooks très longs (jusqu'à 54 cellules) | remplacés par 4 notebooks courts qui appellent `src/` |
| Code dupliqué d'un notebook à l'autre | une seule fonction par tâche dans `src/` |
| Chemins Windows écrits en dur (`C:\hadoop`) dans chaque notebook | gérés une seule fois dans `spark.py` |
| Notebook « monitoring et optimisation » | hors du sujet principal ; cité comme extension |
| K‑means | n'apportait pas de résultat exploitable (silhouette < 0,15 dans le projet B) |
| Générateurs de notebooks et de rapport PDF | outils internes, inutiles pour comprendre le projet |
| Arbre de décision seul | proche de la forêt aléatoire ; on garde 3 modèles bien distincts |
| 4 niveaux (quartiles) | 3 niveaux, plus simples à expliquer |

## Ce qui est nouveau

| Nouveauté | Pourquoi |
|---|---|
| **Jours fériés étendus à toute la journée** | le CSV ne marque que minuit ; aucun des deux projets ne le corrigeait |
| Référence « régresseur + seuils » | montre qu'un seul modèle suffit pour les deux tâches |
| Le streaming rejoue **seulement la période de test** | les modèles n'ont jamais vu ces données |
| Le streaming réutilise `add_features()` | aucun écart entre entraînement et production |
| `trigger(availableNow=True)` et sortie en mémoire | démo reproductible, résultats visibles dans le notebook |
| Script unique `run_pipeline.py` | tout le projet en une commande |
| `python -m traffic.check_env` | diagnostic de l'installation |
| `pyproject.toml` (`pip install -e .`) | `import traffic` fonctionne partout |
| Gestion du fuseau horaire documentée | évite les heures décalées d'une heure (UTC vs heure locale) |

## Résultats comparés

| | Projet A | Projet B | Ce projet |
|---|---:|---:|---:|
| Lignes après nettoyage | 48 204 (pas de dédoublonnage par heure) | 40 564 | 40 564 |
| Meilleur RMSE (régression) | 555 | 452 | **396** |
| Meilleur R² | 0,920 | 0,948 | **0,960** |
| Meilleure accuracy (niveaux) | 0,848 (4 niveaux) | 0,895 (3 niveaux) | **0,903** (3 niveaux) |

Les chiffres des projets A et B viennent de leurs fichiers de résultats. Plusieurs choix
diffèrent à la fois (jours fériés, heures de pointe, réglages des modèles), on ne peut donc pas
attribuer le gain à un seul changement. Les scores du projet A ne sont pas directement
comparables : il garde les doublons, coupe le test vers novembre 2017 (projet B et ce projet :
1er octobre 2017) et utilise 4 niveaux.
