"""Expériences, évaluations et entraînement (lancés avec  python -m experiments.<script>).

Ce fichier s'exécute AVANT chaque script du dossier : il rend importable le package `app`
(qui se trouve dans backend/). Ainsi, l'ordre des imports dans les scripts n'a plus
d'importance : Ruff peut les trier sans rien casser.
"""

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
