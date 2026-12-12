"""Regresión de los bugs confirmados en la auditoría (F01, F06–F09, F11, F13)."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from RSystem import RecomendationSystem
from utils import Utils

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "input" / "dataset.csv"


def test_f01_output_contains_user(tmp_path):
    import main
    rec, sim = main.main(str(DATA), output_dir=str(tmp_path), notify=False)
    out = pd.read_csv(tmp_path / "Recommendations.csv", sep=";", encoding="utf-8-sig")
    assert out.columns[0] == "usuario"
    assert set(out.usuario) == set(rec.index)
    assert (tmp_path / "SimilarUsers.csv").exists()


def test_f06_deterministic_across_hash_seeds():
    code = ("import sys; sys.path.insert(0, %r); import tests.conftest; import main;"
            "r,_=main.main(%r, output_dir=%r, notify=False); print(r.head(50).to_json())")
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
    assert out.shape[1] == 6 and out.usuario.nunique() == len(out)


def test_cli_reports_bad_input(tmp_path):
    import main
    f = tmp_path / "bad.csv"
    f.write_text("a;b\n1;2\n")
    assert main.run(["--input", str(f), "--output-dir", str(tmp_path)]) == 2


def test_f15_ids_with_leading_zeros_are_kept(tmp_path):
    f = tmp_path / "ids.csv"
    f.write_text("source;target\n001;P1\n1;P2\n002;P1\n")
    assert Utils()._read_data(str(f))["source"].nunique() == 3
