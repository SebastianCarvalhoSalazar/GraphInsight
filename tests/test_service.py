"""Fachada (graphinsight.service) y algoritmos registrados (graphinsight.algorithms)."""

from __future__ import annotations

import filecmp
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from reference_original import original_scores

from graphinsight import available_algorithms, read_interactions, recommend, run_pipeline
from graphinsight.algorithms import DEFAULT_K, EncodedInteractions
from graphinsight.models import build
from graphinsight.models.base import ItemItemModel
from graphinsight.models.neighborhood import graph_knn
from graphinsight.presets import PRESETS
from graphinsight.service import DEFAULT_ALGORITHM, EASE_MAX_ITEMS, catalog_size_warning

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample" / "dataset.csv"
EXAMPLES = ROOT / "data" / "sample" / "output"


@pytest.fixture(scope="module")
def df():
    return read_interactions(DATA)


def test_algorithms_registry():
    assert available_algorithms() == ["original", *sorted(PRESETS)]
    with pytest.raises(ValueError, match="Algoritmo desconocido"):
        recommend(pd.DataFrame({"source": ["u"], "target": ["p"]}), algorithm="no-existe")


def test_examples_are_reproduced_byte_for_byte(tmp_path):
    """data/sample/output se generó con el algoritmo original: el pipeline actual lo reproduce exacto."""
    report = run_pipeline(DATA, tmp_path, algorithm="original")
    for name in ("Recommendations.csv", "SimilarUsers.csv"):
        assert filecmp.cmp(EXAMPLES / name, tmp_path / name, shallow=False), name
    assert report.n_users == 992 and report.output_dir == tmp_path


def test_original_matches_reference_implementation(df):
    """Orden del original: nº de vecinos que tienen el producto (desc.) y, a igualdad, etiqueta (asc.)."""
    sub = df.head(2000)
    oracle = original_scores(sub)
    res = recommend(sub, algorithm="original", details=False)
    assert set(res.recommendations.index) == set(oracle)
    for u, (counts, similar) in oracle.items():
        expected = [p for p, _ in sorted(Counter(counts).items(), key=lambda x: (-x[1], str(x[0])))]
        got = [p for p in res.recommendations.loc[u] if p != "NA"]
        assert got == expected
        assert set(res.similar_users.loc[u]) - {"NA"} == similar


def test_default_algorithm_is_ease(df):
    """Valor por defecto (docs/DECISION_MODELO_POR_DEFECTO.md): EASE, top-10, sin usuarios similares."""
    assert DEFAULT_ALGORITHM == "ease"
    res = recommend(df)
    rec = res.recommendations
    assert res.similar_users is None
    assert list(rec.columns[:DEFAULT_K]) == list(range(DEFAULT_K))
    assert list(rec.columns[DEFAULT_K:]) == [f"puntuacion_{i}" for i in range(10)] + [
        f"porque_{i}" for i in range(10)
    ]
    assert len(rec) == df["source"].nunique()  # ningún usuario omitido
    seen = df.groupby("source")["target"].apply(set)
    for u, row in rec[list(range(DEFAULT_K))].iterrows():  # nunca recomienda algo que ya tiene
        assert not (set(row) - {"NA"}) & seen[u]


@pytest.mark.parametrize("algorithm", ["original", "ease"])
def test_f06_deterministic_across_hash_seeds(algorithm):
    code = (
        "from graphinsight import read_interactions, recommend;"
        f"r = recommend(read_interactions({str(DATA)!r}), algorithm={algorithm!r}).recommendations;"
        "print(r.head(200).to_json())"
    )
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outs.append(p.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


def test_catalog_size_warning():
    assert catalog_size_warning(EASE_MAX_ITEMS, "ease") is None
    warning = catalog_size_warning(EASE_MAX_ITEMS + 1, "ease")
    assert warning is not None and "itemknn" in warning
    assert catalog_size_warning(10**6, "itemknn") is None


def test_invalid_k(df):
    with pytest.raises(ValueError, match="entero positivo"):
        recommend(df, k=0)


def test_original_rejects_params(df):
    with pytest.raises(ValueError, match="no admite parámetros"):
        recommend(df, algorithm="original", reg=1)


def test_params_override_preset(df):
    a = recommend(df, algorithm="ease", k=5, details=False).recommendations
    b = recommend(df, algorithm="ease", k=5, details=False, reg=1.0).recommendations
    assert not a.equals(b)


def test_graphknn_all_users_and_sorted_neighbours(df):
    """graphknn: todos los usuarios con k productos (F02) y vecinos de más a menos parecido."""
    res = recommend(df, algorithm="graphknn", k=5)
    rec, sim = res.recommendations, res.similar_users
    assert sim is not None
    assert len(rec) == df["source"].nunique()
    assert list(rec.columns) == list(range(5)) + [f"puntuacion_{c}" for c in range(5)]
    seen = df.groupby("source")["target"].apply(set)
    for u, row in rec[list(range(5))].iterrows():
        assert not set(row) & seen[u]
    data = EncodedInteractions.from_frame(df)
    m = graph_knn().fit(data.X)
    for u0 in sim.index[:20]:
        w = m.neighbours(np.array([data.enc.users.get_loc(u0)]))[0]
        vals = [w[data.enc.users.get_loc(v)] for v in sim.loc[u0] if v != "NA"]
        assert vals == sorted(vals, reverse=True) and min(vals) > 0


@pytest.mark.parametrize("algorithm", ["ease", "itemknn", "rp3beta"])
def test_details_item_item_match_model(df, algorithm):
    """puntuacion = score del modelo; porque = producto ya comprado con mayor aporte y su % de aportes > 0."""
    rec = recommend(df, algorithm, k=5).recommendations
    plain = recommend(df, algorithm, k=5, details=False).recommendations
    assert list(rec.columns[:5]) == list(range(5))
    assert (rec[list(range(5))].values == plain.values).all()  # las columnas de productos no cambian
    data = EncodedInteractions.from_frame(df)
    enc, X = data.enc, data.X
    name, params = PRESETS[algorithm]
    m = build(name, **params).fit(X)
    assert isinstance(m, ItemItemModel)
    M = m.item_item()
    M = M.toarray() if hasattr(M, "toarray") else M
    for u in rec.index[:40]:
        ui = enc.users.get_loc(u)
        S = m.score(np.array([ui]))[0]
        seen = X.indices[X.indptr[ui] : X.indptr[ui + 1]]
        scores = [float(rec.loc[u, f"puntuacion_{c}"]) for c in range(5)]
        assert scores == sorted(scores, reverse=True)
        for c in range(5):
            i = enc.items.get_loc(rec.loc[u, c])
            assert np.isclose(scores[c], S[i], atol=1e-6)
            contrib = M[seen, i]
            j = seen[np.argmax(contrib)]
            pct = 100 * contrib.max() / contrib[contrib > 0].sum()
            assert rec.loc[u, f"porque_{c}"] == f"{enc.items[j]} ({pct:.0f}%)"


def test_details_original_is_neighbour_count_and_graphknn_fallback_is_zero():
    df = pd.DataFrame(
        {"source": ["U1", "U2", "U2", "U3", "U3", "U3"], "target": ["P1", "P2", "P3", "P2", "P3", "P4"]}
    )
    rec = recommend(df, "original", k=3).recommendations
    assert rec.loc["U2", 0] == "P4" and rec.loc["U2", "puntuacion_0"] == 1  # un vecino (U3) lo tiene
    assert "porque_0" not in rec.columns  # el original no es un modelo producto–producto
    g = recommend(df, "graphknn", k=3).recommendations
    # U1 no comparte productos con nadie: sin vecinos, todo entra por popularidad -> puntuación 0
    assert [g.loc["U1", f"puntuacion_{c}"] for c in range(3)] == [0, 0, 0]
    assert g.loc["U2", "puntuacion_0"] > 0  # P4 sí tiene evidencia colaborativa (vecino U3)


def test_f11_core_works_without_gui():
    """El núcleo no importa PySimpleGUI ni tkinter: funciona en un servidor sin interfaz gráfica."""
    code = (
        "import builtins; real = builtins.__import__\n"
        "def imp(n, *a, **k):\n"
        "    if n.startswith(('PySimpleGUI', 'tkinter')): raise ImportError(n)\n"
        "    return real(n, *a, **k)\n"
        "builtins.__import__ = imp\n"
        "import pandas as pd; from graphinsight import recommend\n"
        "df = pd.DataFrame({'source': ['u1', 'u1', 'u2'], 'target': ['a', 'b', 'a']})\n"
        "print(recommend(df, 'mostpop', k=1).recommendations.loc['u2', 0])"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.stdout.strip() == "b", p.stderr
