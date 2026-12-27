"""Notions du cours de TLN : un fichier par chapitre.

- ``intro.py``   : chapitre 1, ELIZA et expressions régulières
- ``prep.py``    : chapitre 2, prétraitement
- ``vectors.py`` : chapitre 3, représentation du texte
- ``nets.py``    : chapitre 4, architectures (PyTorch)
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
