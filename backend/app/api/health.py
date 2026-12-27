"""Route d'état : le système est-il prêt ? (étape 8)

Utile pour l'interface (afficher « LLM indisponible ») et pour la démonstration : on voit
d'un coup d'œil si la base, Tesseract, le modèle TF-IDF et Ollama répondent.
- ok          : tout fonctionne ;
- degrade     : l'essentiel fonctionne, mais pas tout (ex. Ollama éteint : règles seules) ;
- hors_service: la base ou l'OCR ne répond pas, on ne peut pas analyser de documents.

Performance (TP intégrateur, test de charge) : vérifier Tesseract lance un programme, et
vérifier Ollama attend une réponse réseau (jusqu'à 4 s sous Windows quand il est éteint).
Ces deux vérifications sont donc gardées en mémoire CACHE_SECONDS secondes : la route
répond en quelques millisecondes, même appelée par 20 utilisateurs à la fois. La base de
données, elle, est vérifiée à chaque appel (c'est rapide).
"""

import threading
import time

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ai import llm_client
from app.api.deps import get_db
from app.config import settings

router = APIRouter(prefix="/api", tags=["Système"])

CACHE_SECONDS = 30.0
_CACHE: dict[str, tuple[float, dict]] = {}  # nom -> (instant de la mesure, résultat)
_LOCK = threading.Lock()


def _cached(name: str, check) -> dict:
    """Résultat de check(), recalculé au plus toutes les CACHE_SECONDS secondes.

    Pendant qu'UNE requête recalcule, les autres reçoivent la valeur précédente au lieu
    d'attendre : une vérification lente ne ralentit jamais tout le monde.
    """
    entry = _CACHE.get(name)
    if entry and time.monotonic() - entry[0] < CACHE_SECONDS:
        return entry[1]
    if entry is not None and not _LOCK.acquire(blocking=False):
        return entry[1]  # une autre requête est déjà en train de recalculer
    if entry is None:
        _LOCK.acquire()  # toute première mesure : on l'attend
    try:
        entry = _CACHE.get(name)
        if entry and time.monotonic() - entry[0] < CACHE_SECONDS:
            return entry[1]
        result = check()
        _CACHE[name] = (time.monotonic(), result)
        return result
    finally:
        _LOCK.release()


def reset_cache() -> None:
    """Vide le cache (utilisé par les tests)."""
    _CACHE.clear()


def _check_ollama() -> dict:
    return {"ok": llm_client.is_available(), "detail": settings.ollama_model}


def warm_up() -> None:
    """Fait les vérifications lentes au démarrage du serveur, avant la première requête."""
    _cached("tesseract", _check_tesseract)
    _cached("ollama", _check_ollama)


def _check_database(db: Session) -> dict:
    try:
        db.execute(text("SELECT 1"))
        return {
            "ok": True,
            "detail": db.get_bind().dialect.name,
        }  # postgresql ou sqlite
    except Exception as exc:
        return {"ok": False, "detail": f"{type(exc).__name__}"}


def _check_tesseract() -> dict:
    try:
        import pytesseract

        import app.ai.ocr.tesseract  # noqa: F401  (règle le chemin de tesseract.exe sous Windows)

        return {
            "ok": True,
            "detail": f"Tesseract {pytesseract.get_tesseract_version()}",
        }
    except Exception as exc:
        return {"ok": False, "detail": f"{type(exc).__name__}"}


@router.get("/health", summary="État des composants")
def health(db: Session = Depends(get_db)) -> dict:
    components = {
        "base_de_donnees": _check_database(db),
        "tesseract": _cached("tesseract", _check_tesseract),
        "classifieur": {
            "ok": settings.classifier_model_path.exists(),
            "detail": settings.classifier,
        },
        "ollama": _cached("ollama", _check_ollama),
    }
    essential = components["base_de_donnees"]["ok"] and components["tesseract"]["ok"]
    if all(c["ok"] for c in components.values()):
        status = "ok"
    else:
        status = "degrade" if essential else "hors_service"
    return {
        "status": status,
        "extracteur": settings.extractor,
        "composants": components,
    }
