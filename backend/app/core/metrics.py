"""Métriques MÉTIER exposées à Prometheus sur /metrics (TP intégrateur, partie « Monitoring »).

Les métriques TECHNIQUES (nombre de requêtes, durée, codes d'erreur) sont produites
automatiquement par prometheus-fastapi-instrumentator (voir app/main.py). Celles-ci
disent ce que fait l'IA : c'est l'équivalent du compteur « iris_predictions_total » du TP.

Un Counter ne fait qu'augmenter ; Prometheus en calcule le rythme avec rate(...[5m]).
Chaque combinaison d'étiquettes (labels) est une série distincte dans Grafana.
"""

from prometheus_client import Counter

CLASSIFICATIONS = Counter(
    "docusense_classifications_total",
    "Textes classés par la route /api/classify, par catégorie prédite",
    ["categorie"],
)

DOCUMENTS = Counter(
    "docusense_documents_total",
    "Documents importés et analysés (OCR + classification + extraction), par résultat",
    ["statut", "categorie"],
)
