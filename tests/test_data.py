"""Ubicación de la carpeta de datos (graphinsight.data.data_dir)."""

from __future__ import annotations

from pathlib import Path

from graphinsight import data

REPO = Path(__file__).resolve().parents[1]


def test_env_variable_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("GRAPHINSIGHT_DATA", str(tmp_path))
    assert data.data_dir() == tmp_path


def test_editable_install_uses_repository_data(monkeypatch):
    monkeypatch.delenv("GRAPHINSIGHT_DATA", raising=False)
    assert data.data_dir() == REPO / "data"
    assert data.SAMPLE.is_file()


def test_regular_install_falls_back_to_current_directory(monkeypatch, tmp_path):
    """Con una instalación normal, el módulo vive en site-packages y no hay repositorio al lado."""
    site = tmp_path / "lib" / "python3" / "site-packages" / "graphinsight"
    site.mkdir(parents=True)
    monkeypatch.delenv("GRAPHINSIGHT_DATA", raising=False)
    monkeypatch.setattr(data, "__file__", str(site / "data.py"))
    monkeypatch.chdir(tmp_path)
    assert data.data_dir() == tmp_path / "data"
