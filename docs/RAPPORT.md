# Rapport

## 1. Sujet

L'application importe un PDF en français, en anglais ou en arabe, puis suit ce texte du nettoyage jusqu'aux réseaux de neurones. Une page d'introduction présente le domaine, avec des exemples à essayer. Nous avons entraîné nous-mêmes les réseaux de neurones et les vecteurs de mots.

## 2. Notions couvertes

| Partie | Notion | Où la voir | Code |
|---|---|---|---|
| Introduction | NLU et NLG, évolution, applications, niveaux du langage, défis | Introduction | `web/components/introduction.tsx` |
| Introduction | ELIZA : petit chatbot à règles, en français | Introduction > Évolution et ELIZA | `course/intro.py` |
| Introduction | Ironie, texte bruyant et ponctuation, testés sur nos modèles | Introduction > Défis | `course/infer.py`, `course/prep.py` |
| Introduction | Expressions régulières : extraction et nettoyage | Introduction > Bibliothèques et regex | `course/intro.py` |
| Prétraitement | Abréviations, emojis, nombres, casse, ponctuation, mots vides | Prétraitement > Normalisation | `course/prep.py` |
| Prétraitement | Tokenisation et phrases, NLTK et spaCy ; attributs `shape_`, `is_alpha`, `is_stop` | Prétraitement > Tokenisation | `course/prep.py` |
| Prétraitement | Règles de segmentation : « : » comme fin de phrase, abréviations arabes avec Stanza | Prétraitement > Tokenisation | `course/prep.py` |
| Prétraitement | Porter, Snowball, Lancaster, lemmatisation | Prétraitement > Stemming | `course/prep.py` |
| Prétraitement | POS, NER, dépendances (spaCy ; Stanza pour l'arabe, sans NER) | Prétraitement | `course/prep.py` |
| Prétraitement | POS et NER avec NLTK, en anglais | Prétraitement > Étiquettes, Entités | `course/prep.py` |
| Prétraitement | Matcher, PhraseMatcher, DependencyMatcher | Prétraitement > Matchers | `course/prep.py` |
| Prétraitement | Arbre de constituants | Prétraitement > Constituants | `course/prep.py` |
| Représentation | Sac de mots, N-grams, TF-IDF à la main et avec scikit-learn | Représentation | `course/vectors.py` |
| Représentation | Les trois calculs de TF : brute, normalisée, logarithmique | Représentation > TF-IDF | `course/vectors.py` |
| Représentation | Exemples chiffrés CBOW et Skip-gram | Représentation > Word2Vec pas à pas | `course/vectors.py` |
| Représentation | Matrice de co-occurrences et P(j \| i) | Représentation > Co-occurrences de GloVe | `course/vectors.py` |
| Représentation | Word2Vec (CBOW, Skip-gram), GloVe, FastText | Représentation | `course/vectors.py` |
| Représentation | Similarité cosinus entre mots et entre phrases | Représentation > Similarité | `course/vectors.py` |
| Deep Learning | CNN, RNN, LSTM, GRU pour le sentiment | Deep Learning > Sentiment | `course/nets.py` |
| Deep Learning | Bi-LSTM-CRF et schéma BIO | Deep Learning > Entités | `course/nets.py` |
| Deep Learning | Génération de texte avec un LSTM | Deep Learning > Génération | `course/nets.py` |
| Deep Learning | Encodeur-décodeur Seq2Seq | Deep Learning > Traduction | `course/nets.py` |
| Corpus | Prétraitement comparé sur quatre corpus | `ACADEMIC_EXPERIMENTS/TP1/` | notebook |

Nous utilisons PyTorch, car TensorFlow n'accepte plus les cartes graphiques sous Windows.

**Bonus :** résumé d'un document par TF-IDF, et détection de spam avec validation croisée (K-Fold).

## 3. Scores

Le modèle gardé est celui qui a le meilleur score de validation. Le test n'est utilisé qu'une fois, à la fin.

Le détail de chaque cas d'usage est dans **[RESULTATS.md](RESULTATS.md)** : modifications des données, réglages, scores sur le train et sur le test, courbes et matrices de confusion. L'application montre la même chose dans la page « Résultats ».

### Sentiment

Exactitude sur le train entier, puis sur 24 801 avis de test IMDB et 19 928 avis de test Allociné. Les classes sont équilibrées : le hasard donne environ 50 %.

| Modèle | IMDB train | IMDB test | Allociné train | Allociné test |
|---|---|---|---|---|
| CNN | 91,8 % | 87,7 % | 94,4 % | 93,4 % |
| RNN simple | 64,2 % | 63,3 % | 90,8 % | 90,5 % |
| LSTM | 86,2 % | 83,3 % | 94,3 % | 93,8 % |
| GRU | 88,8 % | 85,8 % | 96,5 % | 94,9 % |
| LSTM sans masque | 82,2 % | 80,1 % | – | – |

Le CNN est le meilleur en anglais, le GRU en français. Le RNN simple est toujours le dernier : il retient mal les longs textes. Avec six fois plus d'avis en français, l'écart entre les modèles se réduit beaucoup, mais les deux corpus sont aussi différents par la langue et la longueur des avis.

### Entités nommées

WikiANN, 30 000 phrases de test. Une entité compte seulement si ses limites et son type sont exacts.

| Modèle | F1 train | F1 test | Précision test | Rappel test | F1 français | F1 anglais | F1 arabe | Phrases avec une suite BIO impossible |
|---|---|---|---|---|---|---|---|---|
| Bi-LSTM | 82,2 % | 74,7 % | 72,9 % | 76,6 % | 78,3 % | 69,8 % | 76,7 % | 2 669 |
| Bi-LSTM-CRF | 87,0 % | 80,4 % | 81,2 % | 79,5 % | 83,0 % | 76,5 % | 82,0 % | 0 |

Le CRF améliore le F1 dans les trois langues et ne produit aucune suite BIO impossible, par exemple un `I-LOC` juste après un `O`. Mot par mot, les deux modèles sont presque égaux (90,4 % et 90,7 % d'étiquettes justes) : le gain vient de la cohérence des suites.

### Spam

SMS Spam Collection, 1 032 messages de test. Le modèle est choisi par K-Fold (k = 5) sur le train.

| Modèle | F1 en K-Fold | F1 train | F1 test | Précision | Rappel |
|---|---|---|---|---|---|
| Naive Bayes | 93,0 % ± 1,0 % | 99,9 % | 92,6 % | 98,3 % | 87,5 % |
| Régression logistique | 93,1 % ± 1,4 % | 98,8 % | 92,7 % | 91,6 % | 93,8 % |
| SVM linéaire | 93,9 % ± 1,2 % | 100,0 % | 94,5 % | 95,2 % | 93,8 % |

Modèle retenu : SVM linéaire.

### Traduction et génération

- **Seq2Seq :** BLEU de 42,25 sur 2 076 phrases anglaises de test, de 10 mots au plus, contre 63,91 sur une partie du train : le modèle surapprend. Ce score ne vaut que pour des phrases courtes.
- **Génération :** perplexité de 81,9 sur le test et de 34,7 sur le train, pour un vocabulaire de 11 379 mots. Plus elle est basse, mieux c'est : le modèle surapprend aussi, car trois romans sont peu.

## 4. Limites

- Trois points ne sont pas traités, car ils demandent d'autres données et un nouvel entraînement : les dates dans notre Bi-LSTM-CRF, la classe « neutre » pour le sentiment, et l'exemple CNN + LSTM sur des images.
- L'attention, les Transformers, BERT et GPT ne sont pas mis en pratique ici.
- Les modèles de sentiment n'ont vu que des critiques de films. Un autre type de texte peut les tromper.
- Le modèle d'entités se trompe encore sur des phrases simples. Dans « Le Maroc a gagné contre la France. », il trouve « France » mais manque « Maroc ». Sans le point final, il prend toute la phrase pour une organisation.
- Un entraînement sur carte graphique ne redonne pas toujours exactement le même score. Le CNN français a obtenu 93,9 %, puis 93,4 %.
- Le Seq2Seq n'a pas d'attention : il perd des détails quand la phrase dépasse 10 mots.
- La génération produit des phrases dans le style de Jules Verne, mais sans vrai sens.
- La grammaire de constituants est écrite à la main et ne connaît que quelques mots.
- Les petits modèles spaCy se trompent parfois. Exemple : dans « une pomme rouge », le modèle français prend « rouge » pour le nom.
- Un PDF scanné n'a pas de texte. L'interface le signale, mais l'OCR n'y est pas branché.
- Le registre `configs/models.yaml` de la première version marque encore comme disponibles des modèles absents du disque. L'interface web, elle, vérifie les fichiers.
- L'application est prévue pour un usage local : elle n'a pas de comptes utilisateurs.
