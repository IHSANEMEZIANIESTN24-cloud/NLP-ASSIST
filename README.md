# Atelier TLN

Application de traitement du langage naturel en français, en anglais et en arabe. On importe un PDF, puis on suit son texte du nettoyage jusqu'aux réseaux de neurones.

- **Interface :** Next.js, dans `web/`
- **API :** FastAPI, dans `src/pdf_nlp_assistant/`
- **Modèles :** entraînés dans ce projet avec PyTorch, scikit-learn et gensim

## Démarrage rapide (Windows)

1. Télécharger le projet : `git clone https://github.com/IHSANEMEZIANIESTN24-cloud/NLP-ASSIST.git`
2. Double-cliquer sur **`final_INSTALLER.bat`**, une seule fois. Il installe tout : Python 3.12 et Node.js s'ils manquent (il demande avant), les bibliothèques, les modèles entraînés et le site. Il faut Internet et environ 5 Go libres.
3. Double-cliquer sur **`final_START_ATELIER.bat`** à chaque utilisation. Le site s'ouvre sur http://localhost:3100.

Après un `git pull`, relancer `final_INSTALLER.bat` pour mettre le site à jour.

## Installation à la main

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

Double-cliquer sur `final_START_ATELIER.bat`, ou ouvrir deux terminaux :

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
src/pdf_nlp_assistant/course/        traitements : prep (prétraitement), vectors (vecteurs), nets, train et infer (réseaux)
src/pdf_nlp_assistant/api/course.py  routes utilisées par l'interface
src/pdf_nlp_assistant/modules/       modules de la première version (OCR, parole, etc.)
ACADEMIC_EXPERIMENTS/TP1/            notebook de prétraitement sur quatre corpus
docs/RAPPORT.md                      notions couvertes, scores, limites
docs/DATASETS.md                     description des données
docs/resultats/                      scores mesurés, au format JSON
tests/                               tests automatiques
```

`DATASETS/`, `storage/` et `Cours_prof/` ne sont pas dans Git.

La première version avait une interface Streamlit, toujours disponible avec `START_PDF_NLP_ASSISTANT.bat`. Ses autres fonctions demandent des modèles qui ne sont pas fournis.
