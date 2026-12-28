"""Tests du TP intégrateur (MLOps) : route d'inférence /api/classify et route /metrics.

Comme dans le TP, le modèle est REMPLACÉ par un faux classifieur (dependency_overrides) :
on teste l'API sans dépendre du fichier .joblib. Un dernier test utilise le vrai modèle.
"""

import pytest

from app.ai.classification.base import ClassificationResult, Classifier
from app.api.classify import MAX_TEXT_CHARS, get_text_classifier
from app.main import app


class FauxClassifieur(Classifier):
    name = "faux"

    def classify(self, text: str) -> ClassificationResult:
        return ClassificationResult("facture", 0.93, {"facture": 0.93, "autre": 0.07})


@pytest.fixture
def faux_modele():
    app.dependency_overrides[get_text_classifier] = FauxClassifieur
    yield
    app.dependency_overrides.pop(get_text_classifier, None)


def _compteur(client, categorie: str) -> float:
    """Valeur actuelle de docusense_classifications_total{categorie=...} lue sur /metrics."""
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(
            f'docusense_classifications_total{{categorie="{categorie}"}}'
        ):
            return float(line.split()[-1])
    return 0.0


def test_classify_renvoie_la_prediction(client, faux_modele):
    r = client.post(
        "/api/classify", json={"text": "FACTURE N° 12  Total TTC 1 200,00 DH"}
    )
    assert r.status_code == 200
    assert r.json() == {
        "categorie": "facture",
        "confiance": 0.93,
        "scores": {"facture": 0.93, "autre": 0.07},
    }


def test_classify_refuse_un_texte_vide_ou_trop_long(client, faux_modele):
    assert client.post("/api/classify", json={"text": ""}).status_code == 422
    trop_long = "a" * (MAX_TEXT_CHARS + 1)
    assert client.post("/api/classify", json={"text": trop_long}).status_code == 422
    assert client.post("/api/classify", json={}).status_code == 422


def test_metrics_expose_les_metriques_techniques_et_metier(client, faux_modele):
    avant = _compteur(client, "facture")
    client.post("/api/classify", json={"text": "facture"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "http_requests_total" in r.text  # métrique technique (instrumentator)
    assert "http_request_duration_seconds" in r.text  # pour le P95 dans Grafana
    assert _compteur(client, "facture") == avant + 1  # métrique métier


def test_metrics_hors_de_la_documentation(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_classify_avec_le_vrai_modele(client):
    get_text_classifier.cache_clear()
    texte = (
        "FACTURE N° FA-2024-0042  Date : 12/03/2024  Client : Société Atlas\n"
        "Désignation  Quantité  Prix unitaire  Total HT 1 000,00  TVA 20 % 200,00\n"
        "Total TTC 1 200,00 DH  ICE 001234567000089"
    )
    r = client.post("/api/classify", json={"text": texte})
    assert r.status_code == 200
    # EXPERIENCE 3 : attente volontairement fausse, Pytest doit refuser
    assert r.json()["categorie"] == "contrat"


def test_health_garde_les_verifications_lentes_en_cache(client, monkeypatch):
    """Ollama n'est interrogé qu'UNE fois, même si /api/health est appelée 20 fois."""
    from app.ai import llm_client

    appels = []
    monkeypatch.setattr(llm_client, "is_available", lambda: appels.append(1) or False)
    for _ in range(20):
        assert client.get("/api/health").status_code == 200
    assert len(appels) == 1


def test_health_recalcule_apres_expiration(client, monkeypatch):
    from app.ai import llm_client
    from app.api import health

    monkeypatch.setattr(health, "CACHE_SECONDS", 0.0)  # cache expiré à chaque appel
    appels = []
    monkeypatch.setattr(llm_client, "is_available", lambda: appels.append(1) or False)
    client.get("/api/health")
    client.get("/api/health")
    assert len(appels) == 2


def test_demarrage_prechauffe_le_modele_et_l_etat(monkeypatch):
    """Le démarrage (lifespan) charge le modèle et fait les vérifications lentes."""
    from fastapi.testclient import TestClient

    from app.ai import llm_client
    from app.api import health

    health.reset_cache()
    monkeypatch.setattr(llm_client, "is_available", lambda: False)
    monkeypatch.setattr(
        "app.main.init_db", lambda: None
    )  # ne touche à aucune vraie base
    with TestClient(app):  # « with » : FastAPI exécute le démarrage (lifespan)
        assert {"tesseract", "ollama"} <= set(health._CACHE)
    health.reset_cache()
