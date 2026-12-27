"""Vérifie les résultats du test de charge JMeter (TP intégrateur, partie « Performance »).

Lit le fichier .jtl (CSV) produit par JMeter et vérifie deux critères :
- taux d'erreur <= 1 %      (une requête en erreur = code HTTP inattendu OU assertion échouée)
- P95 <= 500 ms             (95 % des requêtes répondent en moins de 500 ms)
Si un critère n'est pas respecté, le script se termine avec le code 1 : dans GitHub Actions,
le job « performance » échoue et le déploiement n'a pas lieu.

    python performance/check_results.py reports/results.jtl
    python performance/check_results.py reports/results.jtl --max-error-rate 1 --max-p95-ms 500
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path


def percentile(values: list[int], p: float) -> int:
    """Percentile « au rang le plus proche » : la valeur sous laquelle se trouvent p % des mesures."""
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(rows: list[dict]) -> dict:
    elapsed = [int(r["elapsed"]) for r in rows]
    errors = sum(1 for r in rows if r["success"].strip().lower() != "true")
    return {
        "requetes": len(rows),
        "erreurs": errors,
        "taux_erreur": 100 * errors / len(rows),
        "moyenne_ms": sum(elapsed) / len(elapsed),
        "p95_ms": percentile(elapsed, 95),
        "max_ms": max(elapsed),
    }


def load(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"Fichier de résultats introuvable : {path}")
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"Aucun résultat dans {path} : le test de charge n'a rien envoyé.")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "jtl", type=Path, help="fichier de résultats JMeter (.jtl, format CSV)"
    )
    ap.add_argument(
        "--max-error-rate", type=float, default=float(os.getenv("MAX_ERROR_RATE", "1"))
    )
    ap.add_argument(
        "--max-p95-ms", type=float, default=float(os.getenv("MAX_P95_MS", "500"))
    )
    args = ap.parse_args(argv)

    rows = load(args.jtl)
    total = summarize(rows)
    lines = [
        "| Requête | Nombre | Erreurs | Moyenne (ms) | P95 (ms) | Max (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for label in sorted({r["label"] for r in rows}):
        s = summarize([r for r in rows if r["label"] == label])
        lines.append(
            f"| {label} | {s['requetes']} | {s['erreurs']} | {s['moyenne_ms']:.0f} | {s['p95_ms']} | {s['max_ms']} |"
        )
    lines.append(
        f"| **Total** | {total['requetes']} | {total['erreurs']} | {total['moyenne_ms']:.0f} "
        f"| {total['p95_ms']} | {total['max_ms']} |"
    )

    checks = [
        ("Taux d'erreur", total["taux_erreur"], args.max_error_rate, "%"),
        ("P95", total["p95_ms"], args.max_p95_ms, " ms"),
    ]
    verdicts = []
    for name, value, limit, unit in checks:
        ok = value <= limit
        verdicts.append(ok)
        lines.append(
            f"\n{'OK   ' if ok else 'ÉCHEC'} {name} : {value:.2f}{unit} (maximum {limit:g}{unit})"
        )
    report = "\n".join(lines)
    print(report)

    # Dans GitHub Actions : le tableau s'affiche aussi dans le résumé de l'exécution
    if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write("## Test de charge JMeter\n\n" + report + "\n")

    if not all(verdicts):
        print("\nPerformance INSUFFISANTE : le déploiement est bloqué.")
        return 1
    print("\nPerformance conforme.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
