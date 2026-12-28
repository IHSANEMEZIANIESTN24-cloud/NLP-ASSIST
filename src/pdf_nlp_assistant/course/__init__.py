"""Traitements de l'atelier : un fichier par étape.

- ``intro.py``   : ELIZA et expressions régulières
- ``prep.py``    : prétraitement
- ``vectors.py`` : représentation du texte
- ``nets.py``    : architectures (PyTorch)
- ``train.py``   : entraînement des modèles
- ``infer.py``   : utilisation des modèles entraînés
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "DATASETS"
MODELS = ROOT / "storage" / "models" / "course"
RESULTS = ROOT / "docs" / "resultats"


class ModelMissing(RuntimeError):
    """Modèle non entraîné ou non installé : on le dit, on ne simule pas."""
