# Atelier TLN

Application de traitement du langage naturel en français, en anglais et en arabe. On importe un PDF, puis on applique au texte chaque notion des chapitres 1 à 4 du cours.

- **Interface :** Next.js, dans `web/`
- **API :** FastAPI, dans `src/pdf_nlp_assistant/`
- **Modèles :** entraînés dans ce projet avec PyTorch, scikit-learn et gensim

## Installation (Windows)

Il faut Python 3.12 et Node.js 20.9 ou plus récent.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\setup_course.py
```

La dernière commande télécharge les données et les modèles de langue. Avec une carte NVIDIA, installer la version CUDA de PyTorch avant l'entraînement : voir https://pytorch.org.

Pour utiliser l'application sans refaire l'entraînement, remplacer la dernière commande par celle-ci. Elle télécharge les modèles déjà entraînés (273 Mo) et les modèles de langue, sans les jeux de données :

```powershell
.\.venv\Scripts\python.exe scripts\setup_course.py --modeles
```

## Entraîner les modèles

```powershell
.\.venv\Scripts\python.exe -m pdf_nlp_assistant.course.train spam sentiment-en sentiment-fr ner generation seq2seq vectors
```

On peut donner une seule tâche. Avec une RTX 4070 portable, l'ensemble demande environ deux heures. Ajouter `--quick` fait un essai rapide sans rien enregistrer.

Pour refaire ensuite `docs/RESULTATS.md` et ses figures (courbes, matrices de confusion) :

```powershell
.\.venv\Scripts\python.exe scripts\make_results.py
```

Sans entraînement, l'application démarre quand même. Les notions qui ont besoin d'un modèle absent affichent la commande à lancer.

## Lancer

Double-cliquer sur `START_ATELIER.bat`, ou ouvrir deux terminaux :

```powershell
.\.venv\Scripts\python.exe run_api.py
```

```powershell
cd web
npm ci
npm run build
npm start
```

Le site est sur http://localhost:3100 et l'API sur http://127.0.0.1:8000.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Un test qui a besoin d'un fichier ou d'une bibliothèque absente est ignoré, avec la raison affichée.

## Structure

```
web/                                 interface Next.js
src/pdf_nlp_assistant/course/        notions du cours : prep (ch. 2), vectors (ch. 3), nets, train et infer (ch. 4)
src/pdf_nlp_assistant/api/course.py  routes utilisées par l'interface
src/pdf_nlp_assistant/modules/       modules de la première version (OCR, parole, etc.)
ACADEMIC_EXPERIMENTS/TP1/            notebook du TP n°1
docs/RAPPORT.md                      notions couvertes, bugs corrigés, scores, limites
docs/DATASETS.md                     description des données
docs/resultats/                      scores mesurés, au format JSON
tests/                               tests automatiques
```

`DATASETS/`, `storage/` et `Cours_prof/` ne sont pas dans Git.

La première version avait une interface Streamlit, toujours disponible avec `START_PDF_NLP_ASSISTANT.bat`. Ses fonctions hors du cours demandent des modèles qui ne sont pas fournis.
