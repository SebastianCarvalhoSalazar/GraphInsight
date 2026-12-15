"""Lectura, validación y escritura de CSV (graphinsight.io). Regresión de F01, F07, F08, F09 y F15."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import pytest

from graphinsight.algorithms import RecommendationResult
from graphinsight.io import read_interactions, validate_interactions, write_result

DATA = Path(__file__).resolve().parents[1] / "data" / "sample" / "dataset.csv"


def test_reads_sample_dataset():
    df = read_interactions(DATA)
    assert list(df.columns[:2]) == ["source", "target"] and len(df) == 5000
    assert df["source"].map(type).eq(str).all()


def test_f08_no_file_selected():
    with pytest.raises(ValueError, match="No se seleccionó"):
        read_interactions(None)  # type: ignore[arg-type]


def test_empty_path_is_a_clear_error():
    with pytest.raises(ValueError, match="No se seleccionó"):
        read_interactions("")


def test_reads_uploaded_bytes_with_bom_same_as_file(caplog):
    """Un archivo subido desde un navegador llega como bytes (con BOM si viene de Excel)."""
    upload = io.BytesIO(b"\xef\xbb\xbf" + DATA.read_bytes().removeprefix(b"\xef\xbb\xbf"))
    upload.name = "dataset.csv"
    with caplog.at_level(logging.INFO, logger="graphinsight.io"):
        df = read_interactions(upload)
    assert "Leyendo dataset.csv" in caplog.text
    pd.testing.assert_frame_equal(df, read_interactions(DATA))


def test_reads_text_buffer_and_hints_delimiter():
    df = read_interactions(io.StringIO("source;target\n001;P1\n1;P2\n"))
    assert df["source"].tolist() == ["001", "1"]
    with pytest.raises(ValueError, match="delimitador"):
        read_interactions(io.StringIO("source,target\nu1,a\n"))


def test_f09_wrong_delimiter_message(tmp_path):
    f = tmp_path / "comma.csv"
    f.write_text("source,target\nu1,a\n")
    with pytest.raises(ValueError, match="delimitador"):
        read_interactions(f)


def test_f15_ids_with_leading_zeros_are_kept(tmp_path):
    f = tmp_path / "ids.csv"
    f.write_text("source;target\n001;P1\n1;P2\n002;P1\n")
    assert read_interactions(f)["source"].nunique() == 3


def test_rows_with_missing_values_are_dropped_with_warning(tmp_path, caplog):
    f = tmp_path / "gaps.csv"
    f.write_text("source;target\nu1;a\nu2;\n;b\n")
    with caplog.at_level(logging.WARNING):
        df = read_interactions(f)
    assert len(df) == 1 and "2 filas" in caplog.text


def test_f07_name_collision_is_a_clear_error():
    df = pd.DataFrame({"source": ["A", "A", "B", "X"], "target": ["X", "Y", "Y", "Z"]})
    with pytest.raises(ValueError, match="usuario y como producto"):
        validate_interactions(df)


def test_validate_requires_columns():
    with pytest.raises(ValueError, match=r"source \| target"):
        validate_interactions(pd.DataFrame({"a": [1], "b": [2]}))


def test_f01_write_result_keeps_user_column(tmp_path, caplog):
    rec = pd.DataFrame({0: ["P1"], 1: ["NA"]}, index=pd.Index(["U1"], name="usuario"))
    sim = pd.DataFrame({0: ["U2"]}, index=pd.Index(["U1"], name="usuario"))
    files = write_result(RecommendationResult(rec, sim), tmp_path / "out")
    assert [f.name for f in files] == ["Recommendations.csv", "SimilarUsers.csv"]
    out = pd.read_csv(files[0], sep=";", encoding="utf-8-sig", dtype=str)
    assert list(out.columns) == ["usuario", "0", "1"] and out.loc[0, "usuario"] == "U1"
    assert files[0].read_bytes().startswith(b"\xef\xbb\xbf")  # BOM: Excel lo abre como UTF-8
    # sin vecinos: no se borra un SimilarUsers.csv anterior, solo se avisa
    with caplog.at_level(logging.INFO):
        files = write_result(RecommendationResult(rec), tmp_path / "out")
    assert len(files) == 1 and (tmp_path / "out" / "SimilarUsers.csv").exists()
    assert "no se actualiza" in caplog.text
