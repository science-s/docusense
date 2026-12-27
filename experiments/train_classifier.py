"""Entraîne le classifieur TF-IDF et l'enregistre dans backend/models/.

Données d'entraînement : le texte natif des 270 PDF du split « train » (gabarits 0 à 2).
Pour chaque document, on ajoute DEUX copies bruitées qui imitent les erreurs d'OCR
(lettres confondues, caractères perdus, mots collés ou coupés) : c'est l'AUGMENTATION
DE DONNÉES.

Pourquoi : en production, le classifieur recevra du texte OCR, donc abîmé. On pourrait
OCRiser les 270 images d'entraînement, mais c'est lent (6 minutes chez vous). Le bruit
simulé est instantané et rend le modèle robuste. L'évaluation, elle, se fera sur le VRAI
texte OCR des images de test (expérience 2) : c'est elle qui dira si l'idée fonctionne.

    python -m experiments.train_classifier
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import sklearn

from app.ai.classification.tfidf import (
    DEFAULT_PARAMS,
    TfidfClassifier,
    train,
)  # noqa: E402
from app.config import settings  # noqa: E402
from app.schemas.fields import CATEGORIES  # noqa: E402
from experiments.common import ROOT, load_docs, native_text

# Confusions typiques de l'OCR : un « e » lu « c », un « l » lu « 1 », « rn » lu « m »...
CONFUSIONS = {
    "e": "c",
    "i": "l",
    "l": "1",
    "o": "0",
    "a": "o",
    "rn": "m",
    "m": "rn",
    "é": "e",
    "à": "a",
    "s": "5",
}


def ocr_noise(text: str, rate: float, rng: random.Random) -> str:
    """Abîme un texte comme le ferait l'OCR. `rate` = proportion approximative de caractères touchés."""
    out = []
    for ch in text:
        r = rng.random()
        if r < rate * 0.5 and ch.lower() in CONFUSIONS:
            out.append(CONFUSIONS[ch.lower()])  # lettre confondue
        elif r < rate * 0.7:
            continue  # caractère perdu
        elif r < rate * 0.8 and ch == " ":
            continue  # deux mots collés
        elif r < rate * 0.9 and ch.isalpha():
            out.append(ch + " ")  # mot coupé en deux
        else:
            out.append(ch)
    return "".join(out)


def default_extra_dirs() -> list[str]:
    """Textes réels supplémentaires (ajoutés à l'étape 11 dans data/public/extra/)."""
    base = ROOT / "data" / "public" / "extra"
    return (
        [str(p.relative_to(ROOT)) for p in sorted(base.iterdir()) if p.is_dir()]
        if base.exists()
        else []
    )


def build_training_set(
    extra_dirs: list[str], seed: int = 0
) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    texts, labels = [], []
    for d in load_docs("train"):
        base = native_text(d["pdf"])
        texts.append(base)  # le texte propre
        labels.append(d["category"])
        for rate in (0.05, 0.12):  # + deux copies bruitées (5 % et 12 %)
            texts.append(ocr_noise(base, rate, rng))
            labels.append(d["category"])
    for folder in extra_dirs:  # textes réels : <dossier>/*.json {"text", "category"}
        for js in sorted((ROOT / folder).glob("*.json")):
            item = json.loads(js.read_text(encoding="utf-8"))
            texts.append(item["text"])
            labels.append(item["category"])
    return texts, labels


EVAL_FILE = ROOT / "data" / "public" / "eval" / "classification_test.json"
EXPERIMENT = "docusense-classification"


def evaluate(clf: TfidfClassifier, rows: list[dict]) -> dict:
    """Évalue le classifieur sur des documents qu'il n'a JAMAIS vus (mêmes calculs qu'à l'étape 11)."""
    from sklearn.metrics import accuracy_score, f1_score

    def scores(sel: list[dict]) -> tuple[float, float]:
        y_true = [r["category"] for r in sel]
        y_pred = [clf.classify(r["text"]).category for r in sel]
        labels = [
            c for c in CATEGORIES if c in y_true
        ]  # catégories présentes dans ce jeu
        f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        return float(f1), float(accuracy_score(y_true, y_pred))

    f1, acc = scores(rows)
    metrics = {"f1_macro": round(f1, 4), "accuracy": round(acc, 4)}
    for source in sorted({r["source"] for r in rows}):
        f1_s, _ = scores([r for r in rows if r["source"] == source])
        metrics[f"f1_macro_{source.lower().replace('-', '_')}"] = round(f1_s, 4)
    return metrics


def main():
    ap = argparse.ArgumentParser(
        description="Entraîne, évalue, suit (MLflow) et VALIDE le classifieur."
    )
    ap.add_argument(
        "--extra",
        nargs="*",
        default=None,
        help="dossiers de textes réels (défaut : data/public/extra/*)",
    )
    ap.add_argument(
        "--C", type=float, default=DEFAULT_PARAMS["C"], help="régularisation"
    )
    ap.add_argument("--max-features", type=int, default=DEFAULT_PARAMS["max_features"])
    ap.add_argument("--min-df", type=int, default=DEFAULT_PARAMS["min_df"])
    # Seuil de validation : sous ce F1 macro (documents réels de test), le modèle est REFUSÉ.
    ap.add_argument("--f1-min", type=float, default=float(os.getenv("F1_MIN", "0.80")))
    ap.add_argument("--output", type=Path, default=settings.classifier_model_path)
    args = ap.parse_args()

    import mlflow  # outil de développement (requirements-dev.txt), absent en production

    extra = default_extra_dirs() if args.extra is None else args.extra
    if extra:
        print("Textes réels ajoutés :", ", ".join(extra))
    texts, labels = build_training_set(extra)
    n_reel = sum(len(list((ROOT / f).glob("*.json"))) for f in extra)
    print(
        f"Entraînement sur {len(texts)} textes : "
        + ", ".join(f"{c}={labels.count(c)}" for c in sorted(set(labels)))
    )
    if not EVAL_FILE.exists():
        sys.exit(
            f"Jeu de test absent : {EVAL_FILE}. Lancez  python -m experiments.export_eval_set"
        )
    test_rows = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    params = {"C": args.C, "max_features": args.max_features, "min_df": args.min_df}

    # Où MLflow enregistre les expériences : une base SQLite locale (dans le pipeline : sur la
    # machine de GitHub Actions, puis publiée comme « artifact » du job).
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"tfidf-C{args.C}"):
        mlflow.set_tags(
            {
                "modele": "TF-IDF (mots + caractères) + régression logistique",
                "git_commit": os.getenv("GITHUB_SHA", "local"),
                "declencheur": (
                    "github-actions" if os.getenv("GITHUB_ACTIONS") else "local"
                ),
            }
        )
        mlflow.log_params(
            {
                **params,
                "class_weight": "balanced",
                "seuil_autre": settings.classifier_threshold,
                "f1_min": args.f1_min,
                "n_textes_entrainement": len(texts),
                "n_textes_reels": n_reel,
                "n_documents_test": len(test_rows),
                "scikit_learn": sklearn.__version__,
            }
        )

        t0 = time.perf_counter()
        clf = TfidfClassifier(
            pipeline=train(texts, labels, **params),
            threshold=settings.classifier_threshold,
        )
        train_seconds = time.perf_counter() - t0
        metrics = evaluate(clf, test_rows)
        mlflow.log_metrics({**metrics, "duree_entrainement_s": round(train_seconds, 2)})
        print("Évaluation sur les documents réels de test :")
        for name, value in metrics.items():
            print(f"  {name:28s} {value}")

        # VALIDATION : un modèle trop faible ne doit JAMAIS remplacer celui de production.
        if metrics["f1_macro"] < args.f1_min:
            mlflow.set_tag("validation", "refuse")
            raise ValueError(
                f"Modèle REFUSÉ : F1 macro {metrics['f1_macro']:.4f} < seuil {args.f1_min:.2f}. "
                "Il n'est pas enregistré et le pipeline s'arrête avant le déploiement."
            )
        mlflow.set_tag("validation", "accepte")
        clf.save(args.output)
        mlflow.log_artifact(str(args.output), artifact_path="model")
        print(
            f"Modèle VALIDÉ (F1 macro {metrics['f1_macro']:.4f} >= {args.f1_min:.2f})"
        )
        print(f"Modèle enregistré : {args.output}")

    print("\nMots qui pèsent le plus pour chaque catégorie :")
    for cat, words in clf.top_features().items():
        print(f"  {cat:12s} {', '.join(words)}")


if __name__ == "__main__":
    main()
