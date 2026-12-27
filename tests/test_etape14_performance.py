"""Tests du script qui juge le test de charge JMeter (performance/check_results.py)."""

import pytest

from performance.check_results import main, percentile

ENTETE = "timeStamp,elapsed,label,responseCode,responseMessage,threadName,success\n"


@pytest.fixture(autouse=True)
def sans_resume_github(monkeypatch):
    """Dans GitHub Actions, check_results.py écrit dans le résumé de l'exécution : ces faux
    résultats de test ne doivent pas s'y afficher comme un vrai test de charge."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def _jtl(tmp_path, lignes):
    path = tmp_path / "results.jtl"
    path.write_text(ENTETE + "".join(lignes), encoding="utf-8")
    return path


def _ligne(ms, ok=True, label="POST /api/classify"):
    code = "200" if ok else "500"
    return f"1,{ms},{label},{code},OK,t1,{'true' if ok else 'false'}\n"


def test_percentile_au_rang_le_plus_proche():
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([10], 95) == 10


def test_performance_conforme(tmp_path):
    path = _jtl(tmp_path, [_ligne(20)] * 99 + [_ligne(300)])
    assert main([str(path)]) == 0


def test_trop_d_erreurs_bloque(tmp_path):
    path = _jtl(tmp_path, [_ligne(20)] * 97 + [_ligne(20, ok=False)] * 3)  # 3 % > 1 %
    assert main([str(path)]) == 1


def test_p95_trop_lent_bloque(tmp_path):
    path = _jtl(tmp_path, [_ligne(20)] * 90 + [_ligne(900)] * 10)  # P95 = 900 ms
    assert main([str(path)]) == 1
    assert main([str(path), "--max-p95-ms", "1000"]) == 0  # seuil plus souple : accepté
