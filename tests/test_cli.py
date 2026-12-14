"""Línea de comandos (graphinsight.cli): F13 (uso sin GUI) y códigos de salida."""

from __future__ import annotations

import filecmp
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from graphinsight import cli

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample" / "dataset.csv"


def test_f13_recommend_headless(tmp_path):
    code = cli.main(
        ["recommend", "--input", str(DATA), "--output-dir", str(tmp_path), "--algorithm", "itemknn", "--k", "5"]
    )
    assert code == 0
    out = pd.read_csv(tmp_path / "Recommendations.csv", sep=";", encoding="utf-8-sig")
    # usuario + 5 productos + 5 puntuaciones + 5 explicaciones (ItemKNN es producto–producto)
    assert out.shape[1] == 16 and out.usuario.nunique() == len(out)
    assert not (tmp_path / "SimilarUsers.csv").exists()


def test_default_algorithm_is_ease():
    args = cli.build_parser().parse_args(["recommend", "--input", "x.csv"])
    assert args.algorithm == "ease" and args.k is None and args.output_dir == "output"


def test_original_reproduces_examples(tmp_path):
    assert cli.main(["recommend", "--input", str(DATA), "--output-dir", str(tmp_path), "--algorithm", "original"]) == 0
    for name in ("Recommendations.csv", "SimilarUsers.csv"):
        assert filecmp.cmp(ROOT / "data" / "sample" / "output" / name, tmp_path / name, shallow=False)


@pytest.mark.parametrize("content", ["a;b\n1;2\n", "source,target\nu1,a\n"])
def test_bad_input_exit_code(tmp_path, content):
    f = tmp_path / "bad.csv"
    f.write_text(content)
    assert cli.main(["recommend", "--input", str(f), "--output-dir", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


def test_missing_file_exit_code(tmp_path):
    assert cli.main(["recommend", "--input", str(tmp_path / "no.csv"), "--output-dir", str(tmp_path)]) == 2


def test_directory_as_input_exit_code(tmp_path, caplog):
    assert cli.main(["recommend", "--input", str(tmp_path), "--output-dir", str(tmp_path / "o")]) == 2
    assert caplog.records[-1].levelname == "ERROR"  # mensaje del sistema, sin traceback


def test_output_dir_that_is_a_file_exit_code(tmp_path):
    blocker = tmp_path / "salida"
    blocker.write_text("no es una carpeta")
    assert cli.main(["recommend", "--input", str(DATA), "--output-dir", str(blocker)]) == 2


def test_invalid_algorithm_is_rejected_by_argparse():
    with pytest.raises(SystemExit) as e:
        cli.main(["recommend", "--input", str(DATA), "--algorithm", "nope"])
    assert e.value.code == 2


def test_command_is_required():
    with pytest.raises(SystemExit):
        cli.main([])


def test_gui_without_gui_dependencies(monkeypatch):
    from graphinsight.ui import desktop

    def unavailable():
        raise desktop.GuiUnavailableError("sin tkinter")

    monkeypatch.setattr(desktop, "load_gui", unavailable)
    assert cli.main(["gui"]) == 2


def test_python_dash_m(tmp_path):
    """``python -m graphinsight`` es el mismo punto de entrada que el comando ``graphinsight``."""
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "graphinsight",
            "recommend",
            "--input",
            str(DATA),
            "--output-dir",
            str(tmp_path),
            "--algorithm",
            "mostpop",
            "--k",
            "3",
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    assert "usuarios con recomendaciones" in p.stderr
    assert (tmp_path / "Recommendations.csv").exists()
