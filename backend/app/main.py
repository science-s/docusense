"""Point d'entrée de l'API DocuSense (étape 8).

Lancer le serveur (depuis la racine du projet) :
    uvicorn app.main:app --reload --app-dir backend
puis ouvrir http://localhost:8000/docs : la documentation interactive, générée automatiquement
par FastAPI, où l'on peut essayer chaque route.

--reload : le serveur redémarre tout seul quand on modifie le code (développement seulement).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.api import auth, classify, documents, health, integrations, reports
from app.db.session import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # au démarrage : crée les tables manquantes (sans toucher aux données)
    # Préchauffage (TP intégrateur, test de charge) : le modèle TF-IDF est chargé et les
    # vérifications lentes de /api/health sont faites AVANT la première requête. Sinon les
    # premiers utilisateurs attendraient tous en même temps le chargement (plusieurs secondes).
    classify.get_text_classifier()
    health.warm_up()
    yield  # le serveur tourne ; rien à faire à l'arrêt


app = FastAPI(
    title="DocuSense",
    version="0.10.0",
    description="Numérisation, classification et extraction intelligente de documents "
    "(factures et reçus, attestations, formulaires), avec validation humaine.",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(reports.router)
app.include_router(integrations.router)
app.include_router(classify.router)

# Monitoring (TP intégrateur) : /metrics, au format texte de Prometheus. On y trouve
# automatiquement le nombre de requêtes et leur durée par route et par code de réponse
# (http_requests_total, http_request_duration_seconds), plus nos métriques métier
# (app/core/metrics.py). Hors du schéma /docs : ce n'est pas une route pour les humains.
Instrumentator().instrument(app).expose(
    app, endpoint="/metrics", include_in_schema=False
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
