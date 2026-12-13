"""Interfaz de escritorio (PySimpleGUI sobre tkinter): ``graphinsight gui``.

Una sola ventana: archivo CSV, algoritmo, nº de recomendaciones y carpeta de salida. El cálculo corre en
un hilo aparte para que la ventana no se congele, y el resultado o el error se muestran en la ventana.

La lógica que no necesita pantalla (``parse_form``) está separada de la vista y se prueba sin GUI.
Requiere el extra ``gui`` (``pip install -e ".[gui]"``) y un Python con tkinter.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

from ..algorithms import DEFAULT_K, available_algorithms
from ..service import DEFAULT_ALGORITHM, PipelineReport, run_pipeline

logger = logging.getLogger(__name__)

TITLE = "GraphInsight"
FONT = ("Montserrat", 12)  # si la fuente no está instalada, tkinter usa la predeterminada
COLORS = {
    "button_color": ("#ffffff", "#108F5C"),
    "background_color": "#162022",
    "text_element_background_color": "#162022",
    "element_background_color": "#162022",
    "text_color": "#ffffff",
}
EV_DONE, EV_ERROR = "-DONE-", "-ERROR-"


class GuiUnavailableError(RuntimeError):
    """No se puede abrir la interfaz gráfica (falta PySimpleGUI o tkinter)."""


@dataclass(frozen=True)
class FormData:
    input_path: Path
    algorithm: str
    k: int | None
    output_dir: Path


def parse_form(values: Mapping[str, Any]) -> FormData:
    """Valida los campos de la ventana. ``ValueError`` con un mensaje para el usuario si algo falla."""
    raw_path = str(values.get("-INPUT-") or "").strip()
    if not raw_path:
        raise ValueError("Seleccione un archivo CSV.")
    path = Path(raw_path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"El archivo debe ser .csv (se eligió {path.name}).")
    if not path.is_file():
        raise ValueError(f"No existe el archivo {path}.")
    algorithm = str(values.get("-ALGORITHM-") or "")
    if algorithm not in available_algorithms():
        raise ValueError(f"Algoritmo desconocido: {algorithm!r}.")
    raw_k = str(values.get("-K-") or "").strip()
    k: int | None = None
    if raw_k:
        if not raw_k.isdigit() or int(raw_k) < 1:
            raise ValueError(f"El nº de recomendaciones debe ser un entero positivo (se escribió {raw_k!r}).")
        k = int(raw_k)
    out = str(values.get("-OUTPUT-") or "").strip()
    if not out:
        raise ValueError("Elija una carpeta de salida.")
    return FormData(path, algorithm, k, Path(out))


def load_gui() -> ModuleType:
    """Importa PySimpleGUI; si no se puede (falta el paquete o tkinter), un error con la solución."""
    try:
        import PySimpleGUI as sg
    except ImportError as e:  # ModuleNotFoundError de PySimpleGUI o de tkinter
        raise GuiUnavailableError(
            f"La interfaz gráfica no está disponible ({e}). Instale el extra con "
            'pip install -e ".[gui]" y use un Python con tkinter (en Ubuntu: apt install python3-tk). '
            "Sin interfaz gráfica: graphinsight recommend --input <archivo.csv>."
        ) from e
    return sg


def icon_path() -> str:
    return str(resources.files("graphinsight.ui") / "assets" / "logo.ico")


def build_window(sg: ModuleType, output_dir: str | Path = "output") -> Any:
    """Construye la ventana principal (sin mostrar ningún diálogo)."""
    sg.set_options(icon=icon_path(), font=FONT, element_padding=(10, 5), border_width=2, **COLORS)
    algorithms = available_algorithms()
    layout = [
        [sg.Text("Recomendaciones a partir de un CSV source;target", font=(FONT[0], 14))],
        [
            sg.Text("Archivo CSV", size=(16, 1)),
            sg.Input(key="-INPUT-", size=(40, 1)),
            sg.FileBrowse("Examinar", file_types=(("CSV", "*.csv"),)),
        ],
        [
            sg.Text("Algoritmo", size=(16, 1)),
            sg.Combo(algorithms, default_value=DEFAULT_ALGORITHM, key="-ALGORITHM-", readonly=True, size=(38, 1)),
        ],
        [
            sg.Text("Recomendaciones", size=(16, 1)),
            sg.Input(str(DEFAULT_K), key="-K-", size=(6, 1)),
            sg.Text("por cliente (vacío: todas con «original»)"),
        ],
        [
            sg.Text("Carpeta de salida", size=(16, 1)),
            sg.Input(str(output_dir), key="-OUTPUT-", size=(40, 1)),
            sg.FolderBrowse("Elegir"),
        ],
        [sg.Button("Recomendar", key="-RUN-", size=(14, 1)), sg.Button("Salir", size=(14, 1))],
        # 4 líneas: resultado, archivos y carpeta (una ruta larga puede ocupar dos).
        [sg.Text("", key="-STATUS-", size=(70, 4))],
    ]
    return sg.Window(TITLE, layout, finalize=True)


def _work(window: Any, form: FormData) -> None:
    try:
        report = run_pipeline(form.input_path, form.output_dir, form.algorithm, form.k)
    except Exception as e:
        logger.exception("Error al generar recomendaciones")
        window.write_event_value(EV_ERROR, str(e))
    else:
        window.write_event_value(EV_DONE, report)


def done_message(report: PipelineReport) -> str:
    files = ", ".join(f.name for f in report.files)
    return (
        f"¡Finalizado con éxito! {report.n_users} clientes con recomendaciones.\n"
        f"Archivos: {files}\n"
        f"Carpeta: {report.output_dir}"
    )


def run(output_dir: str | Path = "output") -> int:
    """Abre la ventana y atiende eventos hasta que el usuario sale. Devuelve el código de salida."""
    sg = load_gui()
    window = build_window(sg, output_dir)
    try:
        while True:
            event, values = window.read()
            if event in (None, "Salir"):
                return 0
            if event == "-RUN-":
                try:
                    form = parse_form(values)
                except ValueError as e:
                    window["-STATUS-"].update(str(e))
                    continue
                window["-RUN-"].update(disabled=True)
                window["-STATUS-"].update(f"Procesando {form.input_path.name} con {form.algorithm}…")
                threading.Thread(target=_work, args=(window, form), daemon=True).start()
            elif event == EV_DONE:
                window["-RUN-"].update(disabled=False)
                window["-STATUS-"].update(done_message(values[EV_DONE]))
            elif event == EV_ERROR:
                window["-RUN-"].update(disabled=False)
                window["-STATUS-"].update(f"Error: {values[EV_ERROR]}")
    finally:
        window.close()
