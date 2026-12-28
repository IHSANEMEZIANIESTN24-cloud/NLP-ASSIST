# Résultats détaillés

Pour chaque cas d'usage : les données et leurs modifications, le modèle et ses réglages, les scores sur le train et sur le test, les courbes et les matrices de confusion. L'application montre la même chose dans la page « Résultats ».

Le modèle gardé est celui de la meilleure époque en validation. Le test sert une seule fois, à la fin. Les courbes du train sont mesurées sans dropout, sur une partie fixe du train ; les scores des tableaux portent sur le train entier, sauf pour la traduction.

Ce fichier est créé par `python scripts/make_results.py` à partir de `docs/resultats/`.

## Sentiment en français

Dire si un avis de film en français est positif ou négatif. L'application montre la réponse des modèles CNN, RNN simple, LSTM et GRU côte à côte (Deep Learning > Sentiment).

### Données et modifications : Allociné

| Étape | Ce qui a été fait |
| --- | --- |
| Avis bruts | 160 000 pour le train, 20 000 pour le test, étiquetés positif ou négatif |
| Doublons retirés | 539 dans le train, 72 dans le test |
| Fuite retirée | 24 avis du train présents aussi dans le test |
| Découpage | 10 % du train gardés pour la validation : 143 494 train, 15 943 validation, 19 928 test |
| Équilibre des classes | 50,4 % d'avis positifs dans le train, 48,0 % dans le test |
| Nettoyage | balises HTML &lt;br /> retirées, tout en minuscules, ponctuation retirée sauf « ! » et « ? » |
| Vocabulaire | 20 002 entrées, apprises sur le train seulement ; 4,2 % des mots du test sont inconnus |
| Longueur | 300 derniers mots gardés ; 2,1 % des avis du train sont coupés |

### Réglages

| Réglage | Valeur |
| --- | --- |
| CNN | Embedding → convolutions de 2, 3 et 4 mots (100 filtres chacune) → 1-max pooling → Dropout → Dense |
| RNN simple, LSTM, GRU | Embedding → une couche récurrente de 128 unités → Dropout → Dense |
| Perte | entropie croisée binaire |
| Optimiseur | Adam, 0,001 (0,0005 pour le RNN simple) |
| Lot | 64 avis |
| Embedding | 128 dimensions |
| Dropout | 0,5 |
| Arrêt | après 2 époques sans progrès en validation, 12 au plus |

### Scores sur le train et sur le test

| Modèle | Exactitude train | Exactitude test | Écart | Précision test | Rappel test | F1 train | F1 test | Époque gardée | Durée |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | 94,4 % | 93,4 % | +1,0 pts | 94,1 % | 92,2 % | 94,4 % | 93,1 % | 6 sur 8 | 354 s |
| RNN simple | 90,8 % | 90,5 % | +0,4 pts | 89,3 % | 91,0 % | 91,0 % | 90,2 % | 8 sur 10 | 867 s |
| LSTM | 94,3 % | 93,8 % | +0,5 pts | 93,2 % | 93,8 % | 94,4 % | 93,5 % | 3 sur 5 | 291 s |
| GRU | 96,5 % | 94,9 % | +1,7 pts | 94,2 % | 95,2 % | 96,6 % | 94,7 % | 7 sur 9 | 560 s |

### Courbes d'apprentissage

![Courbes de perte et d'exactitude, Sentiment en français](figures/sentiment_fr_courbes.png)

### Matrices de confusion

![Matrices de confusion, Sentiment en français](figures/sentiment_fr_confusion.png)

### Ce que l'on observe

- Le GRU est le meilleur : 94,9 % sur le test. Il a aussi le meilleur score en validation.
- Aucun modèle ne surapprend beaucoup : l'écart entre le train et le test va de 0,4 à 1,7 point. Il y a six fois plus d'avis qu'en anglais.
- Le RNN simple est encore le dernier, avec 90,5 %. Sa courbe est très irrégulière : l'exactitude de validation tombe de 89,7 % à 83,6 % en une seule époque.
- Pour le LSTM, la perte de validation remonte après l'époque 3 : c'est le début du surapprentissage, et l'arrêt anticipé garde l'époque 3.
- Les scores du test sont un peu plus hauts que ceux de la validation pour les quatre modèles (0,8 à 0,9 point). Le test est la partie officielle du corpus, alors que la validation est prise dans le train.
- Deux entraînements identiques ne donnent pas toujours le même score sur carte graphique : le CNN a obtenu 93,9 % la première fois et 93,4 % la seconde. Une différence de moins d'un point entre deux modèles est donc à lire avec prudence.

## Sentiment en anglais

Dire si un avis de film en anglais est positif ou négatif. L'application montre la réponse des modèles CNN, RNN simple, LSTM et GRU côte à côte (Deep Learning > Sentiment).

### Données et modifications : IMDB

| Étape | Ce qui a été fait |
| --- | --- |
| Avis bruts | 25 000 pour le train, 25 000 pour le test, étiquetés positif ou négatif |
| Doublons retirés | 96 dans le train, 199 dans le test |
| Fuite retirée | 123 avis du train présents aussi dans le test |
| Découpage | 10 % du train gardés pour la validation : 22 303 train, 2 478 validation, 24 801 test |
| Équilibre des classes | 50,3 % d'avis positifs dans le train, 50,2 % dans le test |
| Nettoyage | balises HTML &lt;br /> retirées, tout en minuscules, ponctuation retirée sauf « ! » et « ? » |
| Vocabulaire | 20 002 entrées, apprises sur le train seulement ; 3,2 % des mots du test sont inconnus |
| Longueur | 300 derniers mots gardés ; 23,2 % des avis du train sont coupés |

### Réglages

| Réglage | Valeur |
| --- | --- |
| CNN | Embedding → convolutions de 2, 3 et 4 mots (100 filtres chacune) → 1-max pooling → Dropout → Dense |
| RNN simple, LSTM, GRU | Embedding → une couche récurrente de 128 unités → Dropout → Dense |
| Perte | entropie croisée binaire |
| Optimiseur | Adam, 0,001 (0,0005 pour le RNN simple) |
| Lot | 64 avis |
| Embedding | 128 dimensions |
| Dropout | 0,5 |
| Arrêt | après 2 époques sans progrès en validation, 12 au plus |

### Scores sur le train et sur le test

| Modèle | Exactitude train | Exactitude test | Écart | Précision test | Rappel test | F1 train | F1 test | Époque gardée | Durée |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | 91,8 % | 87,7 % | +4,1 pts | 86,4 % | 89,7 % | 92,0 % | 88,0 % | 11 sur 12 | 83 s |
| RNN simple | 64,2 % | 63,3 % | +0,9 pts | 64,8 % | 59,0 % | 62,7 % | 61,7 % | 1 sur 3 | 43 s |
| LSTM | 86,2 % | 83,3 % | +2,9 pts | 82,9 % | 84,0 % | 86,4 % | 83,4 % | 8 sur 10 | 194 s |
| GRU | 88,8 % | 85,8 % | +3,0 pts | 84,5 % | 87,6 % | 89,1 % | 86,1 % | 5 sur 7 | 121 s |
| LSTM sans masque | 82,2 % | 80,1 % | +2,1 pts | 80,1 % | 80,4 % | 82,5 % | 80,2 % | 11 sur 12 | 194 s |

### Courbes d'apprentissage

![Courbes de perte et d'exactitude, Sentiment en anglais](figures/sentiment_en_courbes.png)

### Matrices de confusion

![Matrices de confusion, Sentiment en anglais](figures/sentiment_en_confusion.png)

### Ce que l'on observe

- Le CNN est le meilleur : 87,7 % sur le test. Il surapprend un peu, avec 4,1 points de plus sur le train.
- Le RNN simple reste à 63,3 % sur le test et à 64,2 % sur le train. Ce n'est donc pas du surapprentissage : il n'arrive pas à apprendre ces longs textes. Un RNN simple oublie vite le début d'une longue suite, ce que le LSTM et le GRU corrigent avec leurs portes.
- Les courbes du LSTM et du GRU montent et descendent d'une époque à l'autre. C'est pourquoi nous gardons la meilleure époque en validation, et non la dernière.
- Le CNN se trompe plus souvent sur les avis négatifs (1 753 pris pour positifs) que sur les positifs (1 287 pris pour négatifs).
- Le LSTM sans masque lit aussi les zéros ajoutés pour égaliser les longueurs : il perd 3,1 points sur le test. Il sert de comparaison et n'est pas utilisé dans l'application.

## Entités nommées

Trouver les personnes, les organisations et les lieux dans un texte français, anglais ou arabe. L'application montre les étiquettes des deux modèles, et surligne les entités du Bi-LSTM-CRF (Deep Learning > Entités).

### Données et modifications : WikiANN fr + en + ar

| Étape | Ce qui a été fait |
| --- | --- |
| Phrases brutes | 60 000 train, 30 000 validation, 30 000 test ; un tiers par langue, découpage officiel |
| Fusion | français, anglais et arabe réunis : même source (Wikipédia) et mêmes étiquettes |
| Fuite retirée | 7 127 phrases du train présentes aussi en validation ou en test ; il en reste 52 873 |
| Étiquettes | schéma BIO à 7 étiquettes : O, puis B et I pour PER, ORG et LOC |
| Vocabulaire | 24 354 mots en minuscules et 421 caractères, appris sur le train |
| Mots inconnus | 5 % des mots du train masqués au hasard, pour apprendre à les gérer |

### Réglages

| Réglage | Valeur |
| --- | --- |
| Architecture | mots + caractères → Bi-LSTM → Dense, puis softmax ou CRF |
| Perte | entropie croisée par mot (Bi-LSTM) ; -log P de la suite entière (CRF) |
| Optimiseur | Adam, 0,001 |
| Lot | 64 phrases |
| Embedding | 128 dimensions, plus 64 filtres sur les caractères |
| LSTM | 160 unités par sens |
| Dropout | 0,5 |
| Arrêt | après 2 époques sans progrès du F1 en validation, 12 au plus |

### Scores sur le train et sur le test

Une entité compte seulement si ses limites et son type sont exacts.

| Modèle | F1 train | F1 test | Écart | Précision test | Rappel test | Étiquettes justes (test) | Phrases avec une suite BIO impossible (test) | Époque gardée | Durée |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bi-LSTM | 82,2 % | 74,7 % | +7,5 pts | 72,9 % | 76,6 % | 90,4 % | 2 669 | 12 sur 12 | 1001 s |
| Bi-LSTM-CRF | 87,0 % | 80,4 % | +6,6 pts | 81,2 % | 79,5 % | 90,7 % | 0 | 12 sur 12 | 1352 s |

F1 sur le test, par langue et par type :

| Modèle | Français | Anglais | Arabe | Personnes | Organisations | Lieux |
| --- | --- | --- | --- | --- | --- | --- |
| Bi-LSTM | 78,3 % | 69,8 % | 76,7 % | 81,9 % | 65,3 % | 76,4 % |
| Bi-LSTM-CRF | 83,0 % | 76,5 % | 82,0 % | 86,1 % | 72,8 % | 81,4 % |

### Courbes d'apprentissage

Les pertes des deux modèles ne se comparent pas : l'une est calculée par mot, l'autre par phrase entière.

![Courbes de perte et de F1 des modèles d'entités](figures/ner_courbes.png)

### Matrices de confusion

Elles comptent les mots. Le pourcentage est la part de la ligne.

![Matrices de confusion des étiquettes BIO](figures/ner_confusion.png)

### Ce que l'on observe

- Le CRF fait passer le F1 du test de 74,7 % à 80,4 %, et il améliore les trois langues et les trois types.
- Mot par mot, les deux modèles sont presque égaux : 90,4 % et 90,7 % d'étiquettes justes. Le gain du CRF vient donc de la cohérence des suites : 2 669 phrases du test ont une suite BIO impossible sans CRF, aucune avec.
- Les deux modèles surapprennent : 7,5 points d'écart sans CRF, 6,6 points avec.
- Les organisations sont les plus difficiles (72,8 % de F1 avec le CRF). La matrice montre que leur premier mot est pris pour un lieu dans 9,1 % des cas, et pour une personne dans 7,1 % des cas.
- L'anglais est la langue la moins réussie (76,5 % avec le CRF), devant l'arabe (82,0 %) et le français (83,0 %).
- Le F1 de validation montait encore à la dernière époque autorisée (12). Un entraînement plus long pourrait donc gagner encore un peu.

## Spam

Dire si un SMS en anglais est un spam. L'application utilise le SVM linéaire, choisi par validation croisée (Bonus).

### Données et modifications : SMS Spam Collection

| Étape | Ce qui a été fait |
| --- | --- |
| Messages bruts | 5 574, étiquetés spam ou normal |
| Doublons retirés | 415 messages identiques, sans tenir compte des majuscules et des espaces ; il en reste 5 159 |
| Découpage | 4 127 messages pour le train, 1 032 pour le test, avec la même part de spam |
| Déséquilibre | 12,4 % de spam ; la régression logistique et le SVM donnent plus de poids aux spams |
| Représentation | TF-IDF sur les mots et les paires de mots, réappris dans chaque fold |

### Réglages

| Réglage | Valeur |
| --- | --- |
| Validation | K-Fold stratifié, k = 5 |
| TF-IDF | 1-grams et 2-grams, TF logarithmique |
| Naive Bayes | alpha = 0,1 |
| Critère de choix | meilleur F1 moyen en K-Fold |

Modèle retenu : SVM linéaire.

### Scores sur le train et sur le test

| Modèle | F1 K-Fold | F1 train | F1 test | Écart | Précision test | Rappel test | Exactitude test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes | 93,0 % ± 1,0 % | 99,9 % | 92,6 % | +7,3 pts | 98,3 % | 87,5 % | 98,3 % |
| Régression logistique | 93,1 % ± 1,4 % | 98,8 % | 92,7 % | +6,2 pts | 91,6 % | 93,8 % | 98,2 % |
| SVM linéaire | 93,9 % ± 1,2 % | 100,0 % | 94,5 % | +5,5 pts | 95,2 % | 93,8 % | 98,6 % |

### Courbes d'apprentissage

Ces modèles n'ont pas d'époques. La courbe montre le F1 selon le nombre de messages d'entraînement, en moyenne sur les 5 folds.

![F1 selon la taille du train](figures/spam_courbes.png)

### Matrices de confusion

![Matrices de confusion du spam](figures/spam_confusion.png)

### Ce que l'on observe

- Le SVM a le meilleur F1 moyen en K-Fold, et aussi le meilleur F1 sur le test : 94,5 %. Il manque 8 spams sur 128 et bloque 6 messages normaux sur 904.
- Naive Bayes bloque seulement 2 messages normaux, mais il manque 16 spams, soit deux fois plus que le SVM.
- Les trois modèles sont presque parfaits sur le train. Ils surapprennent, avec 5,5 à 7,3 points d'écart sur le F1.
- Le F1 de validation augmente vite au début, puis presque plus après 2 000 messages pour le SVM.
- Avec 12,4 % de spam, l'exactitude est trompeuse : toujours répondre « normal » donnerait déjà 87,6 %. Nous regardons donc le F1.

## Traduction anglais → français

Traduire une phrase courte de l'anglais vers le français. L'application utilise l'encodeur-décodeur LSTM (Deep Learning > Traduction).

### Données et modifications : Tatoeba en → fr (phrases de 10 mots au plus)

| Étape | Ce qui a été fait |
| --- | --- |
| Paires brutes | 167 130 paires anglais-français |
| Phrases courtes seulement | 2 à 10 mots en anglais et 14 au plus en français : 150 220 paires gardées, soit 103 829 phrases anglaises différentes |
| Découpage | par phrase anglaise, pour qu'une phrase et ses autres traductions restent ensemble : 143 974 paires de train, 2 076 phrases de validation, 2 076 de test |
| Nettoyage | tout en minuscules, apostrophes unifiées, ponctuation séparée des mots |
| Vocabulaire | 8 847 mots anglais et 14 350 mots français, appris sur le train |
| Marques | &lt;s> au début et &lt;/s> à la fin de chaque phrase française |

### Réglages

| Réglage | Valeur |
| --- | --- |
| Architecture | encodeur LSTM (512) → vecteur de contexte → décodeur LSTM (512), sans attention |
| Perte | entropie croisée, padding ignoré |
| Optimiseur | Adam, 0,001 |
| Lot | 128 paires |
| Embedding | 256 dimensions |
| Dropout | 0,3 |
| Arrêt | après 2 époques sans progrès du BLEU en validation, 15 au plus |

### Scores sur le train et sur le test

| Partie | Phrases anglaises | BLEU | Perte | Mots justes |
| --- | --- | --- | --- | --- |
| Train (partie) | 2 076 | 63,91 | 0,41 | 87,2 % |
| Validation | 2 076 | 41,88 | 1,21 | 74,0 % |
| Test | 2 076 | 42,25 | 1,23 | 73,8 % |

« Mots justes » : le décodeur reçoit la bonne traduction jusqu'au mot précédent.

### Courbes d'apprentissage

![Perte, BLEU et BLEU selon la longueur](figures/seq2seq_courbes.png)

Pas de matrice de confusion : le modèle produit une phrase entière, et plusieurs traductions sont correctes. Le BLEU compare la phrase produite à toutes les références.

### Exemples du test

| Anglais | Modèle | Référence |
| --- | --- | --- |
| i didn't know tom played tennis . | je ne savais pas que tom était au tennis . | je ne savais pas que tom jouait au tennis . |
| the author dedicated the book to his sister . | le livre a ouvert la porte à son fils . | l' auteur dédicaçait le livre à sa sœur . |
| do you think it was tom who did that ? | penses-tu que c' était tom que c' était ? | penses-tu que c' est tom qui a fait ça ? |
| try not to eat too much . | essayez de ne pas trop manger . | tâche de ne pas trop manger . |
| is sugar a poison ? | le sucre est-il un peu ? | le sucre est-il un poison ? |
| the boys were injured . | les garçons furent blessés . | les garçons ont été blessés . |
| it's open to interpretation . | il est ouvert de mettre la porte . | c' est ouvert à interprétation . |
| he didn't show up at the party . | il ne s' est pas montré à la fête . | il n' est pas venu à la fête . |

### Ce que l'on observe

- Le BLEU est de 63,9 sur le train et de 42,3 sur le test : le modèle surapprend nettement.
- La perte de validation ne baisse presque plus après l'époque 11, alors que celle du train continue de baisser.
- L'époque gardée est la dernière autorisée (15). Un entraînement plus long pourrait donc gagner encore un peu.
- Le BLEU passe de 48,6 pour 2 à 6 mots à 32,6 pour 9 ou 10 mots. Sans attention, toute la phrase doit tenir dans un seul vecteur : c'est la limite d'un Seq2Seq simple.

## Génération de texte

Continuer un texte mot par mot, dans le style de Jules Verne. L'application utilise le LSTM (Deep Learning > Génération).

### Données et modifications : 3 romans de Jules Verne (Gutenberg)

| Étape | Ce qui a été fait |
| --- | --- |
| Texte brut | 3 romans, 338 417 mots et signes |
| Nettoyage | en-têtes et licence du projet Gutenberg retirés, tout en minuscules, apostrophes unifiées |
| Découpage | dans chaque roman, 90 % du début pour le train, puis 5 % de validation et 5 % de test : 304 575, 16 921, 16 921 |
| Vocabulaire | 11 379 entrées (mots vus au moins 2 fois dans le train) ; 5,0 % des mots du test sont inconnus |
| Séquences | le modèle lit 40 mots à la fois et prédit chaque mot suivant |

### Réglages

| Réglage | Valeur |
| --- | --- |
| Architecture | Embedding (256) → LSTM (256) → Dropout → Dense softmax |
| Perte | entropie croisée |
| Optimiseur | Adam, 0,002 |
| Lot | 32 séquences |
| Dropout | 0,5 |
| Arrêt | après 3 époques sans progrès en validation, 30 au plus |

### Scores sur le train et sur le test

| Partie | Mots | Perplexité | Mot suivant trouvé | Trouvé parmi les 5 premiers |
| --- | --- | --- | --- | --- |
| Train | 304 575 | 34,7 | 24,0 % | 50,0 % |
| Validation | 16 921 | 82,2 | 20,3 % | 43,9 % |
| Test | 16 921 | 81,9 | 19,8 % | 43,4 % |

### Courbes d'apprentissage

![Perte et perplexité](figures/generation_courbes.png)

Pas de matrice de confusion : chaque mot du vocabulaire serait une classe, soit plus de 10 000 lignes et colonnes. Le taux de mots trouvés la remplace.

### Ce que l'on observe

- La perplexité est de 34,7 sur le train et de 81,9 sur le test : le modèle surapprend. Trois romans sont peu pour apprendre une langue.
- La perplexité de validation ne baisse presque plus après l'époque 14, alors que celle du train continue de baisser.
- Sur le test, le bon mot suivant est trouvé du premier coup dans 19,8 % des cas, et parmi les cinq premiers dans 43,4 % des cas.
- Validation et test donnent presque le même score (82,2 et 81,9). Le choix de l'époque ne fausse donc pas le résultat.

## Vecteurs de mots

Représenter chaque mot par un vecteur, pour comparer des mots et des phrases. L'application montre les quatre modèles côte à côte (Représentation).

### Données et modifications : Allociné (critiques de films)

| Étape | Ce qui a été fait |
| --- | --- |
| Avis bruts | 160 000 avis du train d'Allociné, sans leurs étiquettes |
| Doublons retirés | 539 ; il reste 159 461 avis |
| Nettoyage | tout en minuscules, lettres seulement : ni chiffres ni ponctuation |
| Vocabulaire | Word2Vec et FastText : mots vus au moins 20 fois, 20 000 gardés ; GloVe : 10 000 mots les plus fréquents |
| Découpage | aucun : ces modèles apprennent sans étiquettes |

### Réglages

| Réglage | Valeur |
| --- | --- |
| Dimension | 100 |
| Fenêtre | 5 mots de chaque côté |
| Époques | 5 pour Word2Vec et FastText, 15 pour GloVe |
| GloVe | x max = 100, alpha = 0,75, Adagrad 0,05 |

### Modèles entraînés

| Modèle | Mots gardés | Durée |
| --- | --- | --- |
| Word2Vec CBOW | 20 000 | 96 s |
| Word2Vec Skip-gram | 20 000 | 246 s |
| FastText | 20 000 | 424 s |
| GloVe | 10 000 | 67 s |

### Courbe d'apprentissage

![Perte de GloVe](figures/vecteurs_glove.png)

Pas de test ni de matrice de confusion : ces modèles apprennent sans étiquettes, il n'y a donc pas de bonne réponse à comparer. Nous n'avons pas enregistré la perte de Word2Vec et de FastText. On juge les vecteurs par les mots voisins.

### Mots les plus proches

| Mot | Word2Vec CBOW | Word2Vec Skip-gram | FastText | GloVe |
| --- | --- | --- | --- | --- |
| excellent | exellent, exceptionnel, bon, époustouflant, parfait | excellant, exellent, excelent, épatant, bon | excelent, excellant, excellentissime, exellent, excelle | génial, bon, parfait, acteur, formidable |
| acteur | comédien, actrice, acteurs, èpingle, épingle | comédien, actrice, vijay, acteurs, cagney | comédien, vijay, actrice, interprète, caméléon | jeu, comédien, principal, exceptionnel, parfait |
| triste | émouvant, touchant, optimiste, mélancolique, poignant | émouvant, gai, touchant, tendre, apaisant | déprimant, touchant, émouvant, poignant, emouvant | drôle, touchant, émouvant, tendre, sensible |
| musique | bo, photographie, photo, realisation, chorégraphie | bo, jazzy, rota, entêtante, partition | bo, jazzy, musiques, morricone, ennio | sublime, bo, photographie, superbe, bande |

### Ce que l'on observe

- La perte de GloVe baisse à chaque époque, de 0,085 à 0,0189, puis de moins en moins vite.
- Skip-gram et FastText rapprochent « excellent » de ses fautes d'orthographe, comme « excelent » ou « excellant ». FastText découpe les mots en morceaux, donc il trouve aussi « excellentissime ».
- GloVe propose plutôt des mots qui apparaissent dans les mêmes phrases : « jeu » et « principal » pour « acteur ».
- Des mots de sens contraire sont parfois voisins : « gai » ou « drôle » pour « triste ». Ils apparaissent dans les mêmes contextes, et ces modèles ne voient que le contexte.
