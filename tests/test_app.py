"""Regresión de los bugs confirmados en la auditoría (F01, F06–F09, F11, F13)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from RSystem import RecomendationSystem
from utils import Utils

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample" / "dataset.csv"


def test_f01_output_contains_user(tmp_path):
    import main
    rec, sim = main.main(str(DATA), output_dir=str(tmp_path), algorithm="original", notify=False)
    out = pd.read_csv(tmp_path / "Recommendations.csv", sep=";", encoding="utf-8-sig")
    assert out.columns[0] == "usuario"
    assert set(out.usuario) == set(rec.index)
    assert (tmp_path / "SimilarUsers.csv").exists()


def test_f06_deterministic_across_hash_seeds():
    code = ("import sys; sys.path.insert(0, %r); import tests.conftest; import main;"
            "r,_=main.main(%r, output_dir=%r, algorithm='original', notify=False); print(r.head(50).to_json())")
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", code % (str(ROOT), str(DATA), "/tmp/gi_det_" + seed)],
                           env=env, capture_output=True, text=True, cwd=ROOT, check=True)
        outs.append(p.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


def test_reference_and_vectorized_engines_agree():
    df = Utils()._read_data(str(DATA)).head(2000)
    rs = RecomendationSystem()
    G = rs._buildGraph(df)
    a, sa = rs._predict(df, G, engine="reference")
    b, sb = rs._predict(df, G, engine="vectorized")
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())
    pd.testing.assert_frame_equal(sa.sort_index(), sb.sort_index())


def test_f07_name_collision_is_a_clear_error():
    df = pd.DataFrame({"source": ["A", "A", "B", "X"], "target": ["X", "Y", "Y", "Z"]})
    with pytest.raises(ValueError, match="usuario y como producto"):
        RecomendationSystem()._buildGraph(df)


def test_f08_no_file_selected():
    with pytest.raises(ValueError, match="No se seleccionó"):
        Utils()._read_data(None)


def test_f09_wrong_delimiter_message(tmp_path):
    f = tmp_path / "comma.csv"
    f.write_text("source,target\nu1,a\n")
    with pytest.raises(ValueError, match="delimitador"):
        Utils()._read_data(str(f))


def test_f11_core_importable_without_gui():
    code = ("import sys, builtins; real=builtins.__import__\n"
            "def imp(n,*a,**k):\n"
            "    if n.startswith(('PySimpleGUI','tkinter')): raise ImportError(n)\n"
            "    return real(n,*a,**k)\n"
            "builtins.__import__=imp; sys.path.insert(0, %r)\n"
            "import utils, RSystem; utils.Utils()._successful_process('ok'); print('OK')") % str(ROOT)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.stdout.strip().endswith("OK"), p.stderr


def test_f13_cli_headless(tmp_path):
    import main
    assert main.run(["--input", str(DATA), "--output-dir", str(tmp_path), "--algorithm", "itemknn", "--k", "5"]) == 0
    out = pd.read_csv(tmp_path / "Recommendations.csv", sep=";", encoding="utf-8-sig")
    # usuario + 5 productos + 5 puntuaciones + 5 explicaciones (ItemKNN es producto-producto)
    assert out.shape[1] == 16 and out.usuario.nunique() == len(out)


def test_cli_reports_bad_input(tmp_path):
    import main
    f = tmp_path / "bad.csv"
    f.write_text("a;b\n1;2\n")
    assert main.run(["--input", str(f), "--output-dir", str(tmp_path)]) == 2


def test_f15_ids_with_leading_zeros_are_kept(tmp_path):
    f = tmp_path / "ids.csv"
    f.write_text("source;target\n001;P1\n1;P2\n002;P1\n")
    assert Utils()._read_data(str(f))["source"].nunique() == 3


def test_default_algorithm_is_ease(tmp_path):
    """Valor por defecto (docs/DECISION_MODELO_POR_DEFECTO.md): EASE, top-10, sin SimilarUsers.csv."""
    import main
    assert main.parse_args(["--input", "x.csv"]).algorithm == "ease"
    rec, sim = main.main(str(DATA), output_dir=str(tmp_path), notify=False)
    assert sim is None and not (tmp_path / "SimilarUsers.csv").exists()
    out = pd.read_csv(tmp_path / "Recommendations.csv", sep=";", encoding="utf-8-sig", dtype=str)
    # columnas históricas primero (usuario, 0..9) y, al final, puntuación y explicación de cada posición
    assert list(out.columns[:11]) == ["usuario"] + [str(i) for i in range(10)]
    assert list(out.columns[11:]) == [f"puntuacion_{i}" for i in range(10)] + [f"porque_{i}" for i in range(10)]
    assert len(out) == Utils()._read_data(str(DATA))["source"].nunique()  # ningún usuario omitido
    seen = Utils()._read_data(str(DATA)).groupby("source")["target"].apply(set)
    for _, row in out.iterrows():  # nunca recomienda algo que el usuario ya tiene
        assert not (set(row.iloc[1:11].dropna()) - {"NA"}) & seen[row.usuario]


def test_default_algorithm_deterministic_across_hash_seeds():
    code = ("import sys; sys.path.insert(0, %r); import tests.conftest; import main;"
            "r,_=main.main(%r, output_dir=%r, notify=False); print(r.to_json())")
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", code % (str(ROOT), str(DATA), "/tmp/gi_det_ease_" + seed)],
                           env=env, capture_output=True, text=True, cwd=ROOT, check=True)
        outs.append(p.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


def test_catalog_size_warning():
    import main
    assert main.catalog_size_warning(main.EASE_MAX_ITEMS, "ease") is None
    assert "itemknn" in main.catalog_size_warning(main.EASE_MAX_ITEMS + 1, "ease")
    assert main.catalog_size_warning(10**6, "itemknn") is None


def test_cli_graphknn(tmp_path):
    """graphknn: todos los usuarios con k productos y SimilarUsers ordenado por similitud."""
    import main
    rec, sim = main.main(str(DATA), output_dir=str(tmp_path), algorithm="graphknn", k=5, notify=False)
    df = Utils()._read_data(str(DATA))
    assert len(rec) == df["source"].nunique()  # F02: ningún usuario omitido
    assert list(rec.columns) == list(range(5)) + [f"puntuacion_{c}" for c in range(5)]
    assert (tmp_path / "SimilarUsers.csv").exists()
    seen = df.groupby("source")["target"].apply(set)
    for u, row in rec[list(range(5))].iterrows():
        assert not set(row) & seen[u]
    # orden de los vecinos = similitud descendente (comprobado con el modelo)
    from graphinsight.data import Interactions
    from graphinsight.models.neighborhood import graph_knn
    d = df.rename(columns={"source": "user", "target": "item"})
    enc = Interactions.from_frame(d)
    m = graph_knn().fit(enc.matrix(d))
    u0 = sim.index[0]
    w = m.neighbours(np.array([enc.users.get_loc(u0)]))[0]
    vals = [w[enc.users.get_loc(v)] for v in sim.loc[u0] if v != "NA"]
    assert vals == sorted(vals, reverse=True) and min(vals) > 0


# ---------------------------------------------------------------- puntuación y explicación
def _enc_X(df):
    from graphinsight.data import Interactions
    d = df.rename(columns={"source": "user", "target": "item"})
    enc = Interactions.from_frame(d)
    return enc, enc.matrix(d)


@pytest.mark.parametrize("algorithm", ["ease", "itemknn", "rp3beta"])
def test_details_item_item_match_model(algorithm):
    """puntuacion = score del modelo; porque = producto ya comprado con mayor aporte y su % de aportes > 0."""
    from graphinsight.models import build
    from graphinsight.presets import PRESETS
    df = Utils()._read_data(str(DATA))
    rec = RecomendationSystem().recommend(df, algorithm, k=5, details=True)
    assert list(rec.columns[:5]) == list(range(5))
    plain = RecomendationSystem().recommend(df, algorithm, k=5)
    assert (rec[list(range(5))].values == plain.values).all()  # las columnas históricas no cambian
    assert list(rec.index) == list(plain.index)
    enc, X = _enc_X(df)
    name, params = PRESETS[algorithm]
    m = build(name, **params).fit(X)
    M = m.item_item()
    M = M.toarray() if hasattr(M, "toarray") else M
    for u in rec.index[:40]:
        ui = enc.users.get_loc(u)
        S = m.score(np.array([ui]))[0]
        seen = X.indices[X.indptr[ui]:X.indptr[ui + 1]]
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
    df = pd.DataFrame({"source": ["U1", "U2", "U2", "U3", "U3", "U3"],
                       "target": ["P1", "P2", "P3", "P2", "P3", "P4"]})
    rs = RecomendationSystem()
    rec = rs.recommend(df, "original", k=3, details=True)
    assert rec.loc["U2", 0] == "P4" and rec.loc["U2", "puntuacion_0"] == 1  # un vecino (U3) lo tiene
    assert "porque_0" not in rec.columns  # el original no es un modelo producto-producto
    g, _ = rs._predict_graphknn(df, k=3, details=True)
    # U1 no comparte productos con nadie: sin vecinos, todo entra por popularidad -> puntuación 0
    assert [g.loc["U1", f"puntuacion_{c}"] for c in range(3)] == [0, 0, 0]
    assert g.loc["U2", "puntuacion_0"] > 0  # P4 sí tiene evidencia colaborativa (vecino U3)
