# Plan — vue d'ensemble

> **Changements depuis ce plan :** l'interface est en Next.js (`web/`) et non en Streamlit, et les modèles sont entraînés avec PyTorch et non Keras. L'état réel du projet est dans `docs/RAPPORT.md`.

## Principe

Consigne du prof : faire ce qui est vu en cours, avec éventuellement un petit plus, et rester simple.

Chaque écran de l'application doit donc correspondre à une notion du cours. Le reste du code n'est pas supprimé : il est gelé, c'est-à-dire hors de l'interface principale, ni corrigé ni étendu.

## Trois niveaux

| Niveau | Contenu | Effort |
|---|---|---|
| **Cœur** | Extraction du texte d'un PDF + notions des chapitres 2, 3 et 4 + TP1 | Presque tout |
| **Bonus** | K-Fold sur la classification, OCR Tesseract, un modèle pré-entraîné de traduction (application de Seq2Seq) | Seulement si le cœur est fini |
| **Gelé** | Docling, LayoutLMv3, PaddleOCR, Table Transformer, parole (Whisper, MMS, SpeechT5), BGE-M3, E5, LaBSE | Aucun |

## Couverture du cours

État relevé dans le code. « Existe » veut dire que le code est présent, pas que le résultat a été validé.

| Chapitre | Notion | État | Phase |
|---|---|---|---|
| 2 | Tokenisation, segmentation en phrases | Existe | 3 (à montrer) |
| 2 | Casse, ponctuation, emojis, stopwords, stopwords personnalisés | Existe | 3 (à montrer) |
| 2 | Abréviations, masquage des nombres `<NUM>` | `<NUM>` absent, abréviations à vérifier | 3 |
| 2 | Stemming (Porter, Snowball, Lancaster), lemmatisation WordNet | Existe | 3 (comparaison) |
| 2 | POS, NER, dépendances | Existe, modèles Stanza à installer | 3 |
| 2 | Constituants | Benepar anglais, poids absents | 3 (petite grammaire NLTK) |
| 2 | Matcher | Démo existante | 3 |
| 2 | PhraseMatcher, DependencyMatcher | À vérifier / à compléter | 3 |
| 3 | Bag-of-Words, N-grams | **Manquant** comme démonstration | 3 |
| 3 | TF-IDF | Utilisé en interne, jamais montré | 3 |
| 3 | Word2Vec CBOW / Skip-gram | Existe, checkpoints absents | 3 |
| 3 | GloVe | **Manquant** | 3 |
| 3 | FastText | **Manquant** | 3 |
| 3 | Similarité cosinus mots / phrases | Existe en partie | 3 |
| 4 | CNN pour le texte | **Manquant** | 3 |
| 4 | RNN / LSTM / GRU sentiment | Existe, avec un bug | 2 puis 3 |
| 4 | Génération de texte | **Manquant** | 3 |
| 4 | Seq2Seq | Modèles pré-entraînés seulement | 3 |
| 4 | Bi-LSTM-CRF, schéma BIO | **Manquant** | 3 |
| TP1 | CNN stories, SPAM, DrugProt, tweets | **Manquant** | 1 |

Le chapitre 1 (introduction) a été ajouté le 27 décembre 2026 : page « Introduction » de l'application.

## Ordre de travail

0. Préparation (ci-dessous)
1. [Datasets](01_DATASETS.md)
2. [Correction des bugs](02_BUGS.md)
3. [Notions du cours](03_NOTIONS_DU_COURS.md) — la phase la plus importante
4. [Interface et API](04_INTERFACE_ET_API.md)
5. [Tests et métriques](05_TESTS_ET_METRIQUES.md)
6. [Bilan final](06_BILAN_FINAL.md)

Si le temps manque : 0 → 2 → 3 → 4, puis un bilan court.

## Étape 0 — Préparation

- [ ] Créer un commit de sauvegarde. Il y a déjà beaucoup de modifications non commitées, dont 229 suppressions : vérifier d'abord qu'elles sont voulues.
- [ ] Décider si `Cours_prof/` doit rester hors de Git (documents du prof, à ne pas publier sans son accord).
- [ ] Installer Python 3.12. Le projet le demande, mais cette machine n'a que 3.11 et 3.13.
- [ ] Créer `.venv`, puis installer `requirements.lock`, l'extra `dev`, l'extra `sentiment` (TensorFlow) et `gensim`.
- [ ] Demander aux autres membres s'ils ont encore `DATASETS/` et `model resultats/`. Ces dossiers sont absents ici.

Espace disque : environ 29 Go libres. Le cœur n'a besoin d'aucun gros modèle.

## Différences avec le prompt de cadrage

| Demande initiale | Décision proposée | Raison |
|---|---|---|
| Auditer tous les datasets | Seulement ceux utilisés | Environ 28 Go au total, surtout parole et PDF, hors cours |
| Vérifier les 40 modèles | Seulement ceux du cœur | La plupart sont hors cours |
| Intégrer Docling, LayoutLMv3, PaddleOCR | Gelé | Hors cours, installation lourde |
| 9 statuts de modèles | 3 statuts | Suffisant et compréhensible à l'oral |
| K-Fold évalué partout | Classification seulement | Bonus, pas dans le cours |
| Export PDF | Optionnel, en dernier | Hors cours |
| Authentification de l'API | Non | Application locale |
| 10 rapports | 3 documents | Plus facile à lire et à noter |

Les règles du prompt restent valables : sauvegarde avant modification, aucun résultat inventé, aucun placeholder, aucun entraînement long sans accord, aucun chemin absolu.
