"""Route d'inférence légère : classer un TEXTE (TP intégrateur).

C'est l'équivalent de la route /predict du TP : une prédiction rapide (quelques
millisecondes), sans fichier, sans OCR ni base de données. Elle sert :
- au test de charge JMeter (l'import de documents, lui, est asynchrone et lent) ;
- aux smoke tests après le déploiement sur Azure ;
- au monitoring (compteur docusense_classifications_total).

Elle ne stocke rien et ne renvoie que la catégorie : elle est publique, comme /predict.
La taille du texte est limitée pour qu'une requête ne puisse pas bloquer le serveur.
"""

import os  # EXPERIENCE 1 (TP partie 11) : import inutilisé, Ruff doit refuser (F401)
from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.ai.classification.base import Classifier, get_classifier
from app.config import settings
from app.core.metrics import CLASSIFICATIONS

router = APIRouter(prefix="/api", tags=["Inférence"])

MAX_TEXT_CHARS = 20_000


class ClassifyIn(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_CHARS,
        description="Texte du document (déjà lu, par exemple par l'OCR)",
        examples=[
            "FACTURE N° 2024-17  Total HT 1 000,00  TVA 20 %  Total TTC 1 200,00 DH"
        ],
    )


class ClassifyOut(BaseModel):
    categorie: str
    confiance: float
    scores: dict[str, float]


@lru_cache(maxsize=1)
def get_text_classifier() -> Classifier:
    """Le classifieur, chargé UNE fois (les tests le remplacent par un faux classifieur)."""
    return get_classifier(
        settings.classifier,
        settings.classifier_model_path,
        settings.classifier_threshold,
    )


@router.post(
    "/classify",
    response_model=ClassifyOut,
    summary="Classer un texte (facture, attestation, formulaire, autre)",
)
def classify(
    body: ClassifyIn, clf: Classifier = Depends(get_text_classifier)
) -> ClassifyOut:
    result = clf.classify(body.text)
    CLASSIFICATIONS.labels(categorie=result.category).inc()
    return ClassifyOut(
        categorie=result.category,
        confiance=round(result.confidence, 4),
        scores=result.scores,
    )
