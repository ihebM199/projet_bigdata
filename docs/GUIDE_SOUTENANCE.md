# Guide de soutenance

Tout ce qu'il faut pour **expliquer** le projet simplement et **répondre** aux questions.

---

## 1. Le pitch en 30 secondes

> « Nous avons construit une chaîne PySpark sur 6 ans de comptages horaires de l'autoroute I‑94.
> Après nettoyage — 7 629 heures en double, 11 valeurs de capteur impossibles, et des jours fériés
> marqués seulement à minuit que nous avons étendus à toute la journée — il reste 40 564 heures.
> En apprenant sur le passé et en testant sur les 12 derniers mois, une forêt aléatoire prédit le
> volume avec une erreur de 396 véhicules/heure (R² = 0,96), soit 26 % de mieux que le simple
> profil horaire. Pour les niveaux faible/moyen/élevé, nous atteignons 90 % de bonnes réponses
> contre 35 % pour la référence. Enfin, nous rejouons l'année de test en streaming : Spark applique
> les modèles sauvegardés à chaque nouveau fichier et agrège les résultats par jour. »

## 2. La démo en 2 minutes : suivre la donnée

Montrez chaque élément en le nommant :

1. `data/raw/…csv` — « les données brutes, jamais modifiées » ;
2. `results/rapport_nettoyage.json` — « chaque règle de nettoyage est chiffrée » ;
3. `results/figures/01_profil_horaire.png` — « deux pointes en semaine, pas le week‑end » ;
4. `results/figures/03_comparaison_regression.png` — « les modèles battent les références grises » ;
5. `results/figures/04_semaine_reel_vs_predit.png` — « les courbes se superposent » ;
6. `results/figures/05_matrice_confusion.png` — « les erreurs sont entre niveaux voisins » ;
7. `notebooks/04_streaming.ipynb` — « le même modèle appliqué au fil de l'eau ».

## 3. Les 6 idées à retenir (et à savoir expliquer)

| Idée | Explication simple |
|---|---|
| **Séparation chronologique** | On apprend sur le passé, on teste sur le futur, comme dans la réalité. |
| **Références (baselines)** | Un R² de 0,96 ne veut rien dire seul ; le profil horaire fait déjà 0,93. |
| **Pipeline Spark ML** | Préparation + modèle dans un seul objet, appris sur le train seulement. |
| **Pas de fuite de données** | Seuils, encodage et normalisation viennent du train ; le volume n'est pas une entrée du classifieur. |
| **Même code partout** | `add_features()` sert à l'entraînement ET au streaming. |
| **Honnêteté** | Volume ≠ congestion ; streaming = simulation ; le gain du ML est réel mais modéré. |

## 4. Questions probables et réponses

**Pourquoi Spark pour 48 000 lignes ?**
Le jeu est petit, mais la chaîne (lecture, nettoyage, pipeline ML, streaming) est exactement celle
qu'on utiliserait sur des millions de lignes : le code passerait sur un cluster sans être réécrit.
Nous avons adapté la configuration à la taille réelle (`shuffle.partitions = 8` au lieu de 200).

**Pourquoi ne pas découper au hasard ?**
Ce sont des données dans le temps. Un découpage aléatoire mettrait des heures de 2018 dans
l'entraînement pour prédire 2013 : le score serait trop optimiste.

**Pourquoi avoir supprimé des lignes « en double » ?**
La même heure apparaît plusieurs fois, une fois par condition météo, avec **le même volume**
(0 heure contradictoire). Garder ces copies donnerait plus de poids à certaines heures sans
apporter d'information.

**Pourquoi étendre les jours fériés ?**
Le CSV ne marque que la ligne de minuit. À 8 h, un jour férié compte environ 2 900 véhicules
contre 5 600 un jour normal : sans correction, le modèle ne verrait pas cette différence.

**Comment avez‑vous évité les fuites de données ?**
Tout ce qui est « appris » (catégories météo, moyennes de normalisation, seuils des niveaux,
modèle) l'est sur le train seulement ; le test sert uniquement à mesurer. Le volume n'est pas
une variable d'entrée du classifieur.

**Pourquoi la régression linéaire est‑elle mauvaise ?**
Le trafic a deux pointes par jour : la relation entre l'heure et le volume n'est pas une droite.
Les arbres (forêt, GBT) découpent naturellement la journée en tranches.

**Pourquoi la forêt aléatoire et pas le GBT ?**
Ils sont quasi à égalité (396 contre 398 de RMSE). Nous gardons le meilleur au RMSE ; la
différence n'est pas significative et il faut le dire.

**Votre classifieur détecte‑t‑il vraiment la congestion ?**
Non, et nous le disons : sans vitesse ni densité, nous classons des **niveaux de volume**. Un
volume élevé indique un risque de congestion, pas une congestion mesurée.

**Pourquoi un classifieur si « régresseur + seuils » fait aussi bien ?**
C'est justement un résultat : un seul bon modèle de régression suffit pour les deux tâches, ce qui
simplifie le déploiement. Le classifieur dédié confirme ce résultat par une autre méthode.

**Le streaming est‑il du temps réel ?**
C'est une relecture accélérée des données de test. Mais les notions sont les vraies : temps de
l'événement, fenêtre, watermark, état, checkpoint. Avec Kafka, seule la source changerait.

**À quoi sert le watermark ?**
À dire à Spark combien de temps attendre les données en retard (ici 1 jour). Passé ce délai, la
fenêtre est close, émise une seule fois, et son état est libéré de la mémoire.

**À quoi sert le checkpoint ?**
Il mémorise les fichiers déjà lus et l'état des agrégats. Si le programme plante, il reprend là où
il s'était arrêté, sans compter deux fois les mêmes données.

**Quelles sont les limites ?**
Un seul découpage ; pas de variables de retard à cause des trous dans la série ; des seuils relatifs
à la période d'entraînement ; un streaming simulé ; un mode local seulement.

## 5. Le vocabulaire des métriques

| Métrique | En une phrase | Meilleur si |
|---|---|---|
| RMSE | erreur moyenne, en véhicules/heure, qui pénalise les grosses erreurs | petit |
| MAE | erreur moyenne en valeur absolue, en véhicules/heure | petit |
| R² | part de la variation du trafic expliquée par le modèle | proche de 1 |
| Accuracy | part de niveaux correctement prédits | proche de 1 |
| F1 pondéré | équilibre précision/rappel, moyenné sur les 3 niveaux | proche de 1 |
