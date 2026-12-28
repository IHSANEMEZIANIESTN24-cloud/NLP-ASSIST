# Données

Tous les chiffres ont été mesurés sur les fichiers de `DATASETS/`. Le script `scripts/setup_course.py` les télécharge. Aucun dataset ne contient de texte vide.

| Dataset | Utilisé pour | Langue | Train | Validation | Test | Taille |
|---|---|---|---|---|---|---|
| IMDB | Sentiment | anglais | 25 000 | prise dans le train | 25 000 | 41 Mo |
| Allociné | Sentiment, vecteurs de mots | français | 160 000 | prise dans le train | 20 000 | 75 Mo |
| WikiANN | Entités nommées | fr, en, ar | 20 000 par langue | 10 000 par langue | 10 000 par langue | 8 Mo |
| Tatoeba (`fra-eng`) | Traduction Seq2Seq | en → fr | 167 130 paires en tout | | | 3 Mo |
| Trois romans de Jules Verne | Génération de texte | français | 338 417 tokens | | | 2 Mo |
| SMS Spam Collection | Spam, prétraitement | anglais | 5 574 en tout | | | 0,4 Mo |
| CNN / DailyMail, partie test | Prétraitement | anglais | 11 490 articles | | | 30 Mo |
| DrugProt | Prétraitement | anglais | 3 500 résumés | | | 7 Mo |
| Tweets du support client | Prétraitement | surtout anglais | 2 000 conversations | | | 1 Mo |

## Classes

| Dataset | Répartition |
|---|---|
| IMDB | équilibré : 12 500 avis positifs et 12 500 négatifs dans chaque partie |
| Allociné, train | 80 587 positifs, 79 413 négatifs |
| SMS Spam | 4 827 messages normaux, 747 spams (13 %) |
| WikiANN, train fr | 8 965 personnes, 7 764 organisations, 9 718 lieux |
| WikiANN, train en | 9 164 personnes, 9 422 organisations, 9 345 lieux |
| WikiANN, train ar | 7 539 personnes, 7 183 organisations, 7 779 lieux |

Les spams sont rares. Un modèle qui répond toujours « normal » aurait 87 % d'exactitude : nous regardons donc surtout le F1.

## Doublons et fuites

Un texte présent à la fois dans le train et dans le test gonfle les scores. Nous l'avons vérifié :

- **IMDB :** 96 doublons dans le train, 199 dans le test, et 123 avis du test aussi présents dans le train. Tous sont retirés. Il reste 22 303 avis d'entraînement, 2 478 de validation et 24 801 de test.
- **Allociné :** 539 doublons dans le train, 72 dans le test, et 24 avis du train aussi présents dans le test. Tous sont retirés. Il reste 143 494 avis d'entraînement, 15 943 de validation (pris dans le train) et 19 928 de test.
- **SMS Spam :** les doublons sont retirés avant le découpage. Il reste 5 159 messages, dont 1 032 pour le test.
- **WikiANN :** les phrases du train présentes dans la validation ou le test sont retirées du train.
- **Tatoeba :** une phrase anglaise a souvent plusieurs traductions. Le découpage se fait par phrase anglaise, donc une phrase de test n'est jamais vue pendant l'entraînement.

## Préparation

Les modifications faites pour chaque cas d'usage (nettoyage, découpage, vocabulaire, longueur) sont détaillées dans [RESULTATS.md](RESULTATS.md).

## Fusion

Aucune fusion entre datasets : les tâches et les étiquettes sont différentes. Pour WikiANN, les trois langues sont entraînées ensemble, car elles ont les mêmes étiquettes BIO.

## Corpus de prétraitement

- **CNN / DailyMail :** nous prenons la partie test du corpus, où les articles sont déjà séparés de leurs résumés.
- **Tweets :** un échantillon de 2 000 conversations remplace le fichier complet.
- **DrugProt :** même contenu que l'original, au format Parquet.

## Limites

- WikiANN est annoté automatiquement à partir de Wikipédia : certaines étiquettes sont fausses.
- Les modèles de sentiment ne connaissent que des critiques de films.
- La licence d'IMDB n'a pas été vérifiée. L'usage reste académique.
