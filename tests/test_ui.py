"""Interfaz de escritorio (graphinsight.ui.desktop): validación del formulario sin pantalla y, si hay
PySimpleGUI, tkinter y una pantalla (p. ej. Xvfb), construcción real de la ventana."""

from __future__ import annotations

import builtins
import os
from pathlib import Path

import pytest

from graphinsight.algorithms import DEFAULT_K
from graphinsight.service import DEFAULT_ALGORITHM
from graphinsight.ui import desktop

DATA = Path(__file__).resolve().parents[1] / "data" / "sample" / "dataset.csv"


def form(**kw):
    values = {"-INPUT-": str(DATA), "-ALGORITHM-": "ease", "-K-": "10", "-OUTPUT-": "output"}
    values.update(kw)
    return values


def test_parse_form_ok():
    f = desktop.parse_form(form(**{"-K-": " 5 "}))
    assert f.input_path == DATA and f.algorithm == "ease" and f.k == 5 and f.output_dir == Path("output")
    assert desktop.parse_form(form(**{"-K-": ""})).k is None  # vacío: valor por defecto del algoritmo


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("-INPUT-", "", "Seleccione un archivo"),
        ("-INPUT-", str(DATA.with_suffix(".txt")), r"debe ser \.csv"),
        ("-INPUT-", "/no/existe.csv", "No existe"),
        ("-ALGORITHM-", "xyz", "Algoritmo desconocido"),
        ("-K-", "0", "entero positivo"),
        ("-K-", "dos", "entero positivo"),
        ("-OUTPUT-", " ", "carpeta de salida"),
    ],
)
def test_parse_form_errors(field, value, message):
    with pytest.raises(ValueError, match=message):
        desktop.parse_form(form(**{field: value}))


def test_load_gui_without_pysimplegui_gives_clear_error(monkeypatch):
    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith(("PySimpleGUI", "tkinter")):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(desktop.GuiUnavailableError, match=r"pip install -e \"\.\[gui\]\""):
        desktop.load_gui()


def test_icon_is_packaged():
    assert Path(desktop.icon_path()).is_file()


def _gui_available() -> bool:
    if not os.environ.get("DISPLAY"):
        return False
    try:
        desktop.load_gui()
    except desktop.GuiUnavailableError:
        return False
    return True


@pytest.mark.skipif(not _gui_available(), reason="requiere PySimpleGUI, tkinter y una pantalla (DISPLAY)")
def test_window_builds_with_defaults(tmp_path):
    sg = desktop.load_gui()
    window = desktop.build_window(sg, tmp_path)
    try:
        assert window["-ALGORITHM-"].get() == DEFAULT_ALGORITHM
        assert window["-K-"].get() == str(DEFAULT_K)
        assert window["-OUTPUT-"].get() == str(tmp_path)
    finally:
        window.close()
