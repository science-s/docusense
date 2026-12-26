"""Exporte le jeu de TEST réel de la classification pour le pipeline CI/CD (TP intégrateur).

Pourquoi : le job « training » de GitHub Actions doit ré-entraîner le classifieur et le
VALIDER sur de vrais documents. Mais les images des jeux publics (SROIE, XFUND-fr, RVL-CDIP)
sont lourdes et ne sont pas publiées, et leur OCR prendrait 30 à 50 minutes à chaque
exécution. On publie donc seulement leur TEXTE OCR (déjà calculé, en cache) et leur catégorie.

- entraînement : data/public/extra/<jeu>/*.json  (écrit par prepare_real_training.py)
- test         : data/public/eval/classification_test.json  (écrit par ce script)

Les documents réels personnels (data/real/) ne sont JAMAIS exportés.

    python -m experiments.export_eval_set
"""

import json
import sys

from experiments.common import DATA
from experiments.eval_real import read_texts
from experiments.real_data import load_all, load_training

PUBLIC_SETS = [
    "SROIE",
    "XFUND-fr",
    "RVL-CDIP",
]  # jeux publics uniquement (pas « réel »)
OUT = DATA / "public" / "eval" / "classification_test.json"


def main() -> None:
    test = load_all(PUBLIC_SETS)
    if not test:
        sys.exit(
            "Aucun document de test : lancez d'abord  python data/public/download.py"
        )
    train_ids = {d["id"] for d in load_training()}
    common = train_ids & {d["id"] for d in test}
    if common:
        sys.exit(
            f"ERREUR : documents à la fois en entraînement et en test : {sorted(common)[:5]}"
        )

    texts = read_texts(test, True)  # tout est déjà en cache : aucun OCR à refaire
    rows = [
        {
            "id": d["id"],
            "source": d["source"],
            "category": d["category"],
            "text": texts[d["id"]]["text"],
        }
        for d in sorted(test, key=lambda d: d["id"])
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")

    counts: dict[tuple[str, str], int] = {}
    for r in rows:
        counts[(r["source"], r["category"])] = (
            counts.get((r["source"], r["category"]), 0) + 1
        )
    for (source, cat), n in sorted(counts.items()):
        print(f"  {source:9s} {cat:11s} {n}")
    size = OUT.stat().st_size / 1e6
    print(
        f"{len(rows)} documents de test écrits dans {OUT.relative_to(DATA.parent)} ({size:.2f} Mo)"
    )
    print("Vérifié : aucun document de test n'est aussi un document d'entraînement.")


if __name__ == "__main__":
    main()
