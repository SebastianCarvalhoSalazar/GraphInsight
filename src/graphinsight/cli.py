"""Línea de comandos: graphinsight (o python -m graphinsight).

    graphinsight recommend --input data/sample/dataset.csv                     # EASE, 10 por cliente
    graphinsight recommend --input data/sample/dataset.csv --algorithm graphknn --k 5
    graphinsight recommend --input data/sample/dataset.csv --algorithm original # algoritmo histórico
    graphinsight gui                                                           # interfaz de escritorio

Algoritmos: ease (por defecto; docs/DECISION_MODELO_POR_DEFECTO.md), original (algoritmo histórico del
repositorio), graphknn (el original corregido; docs/GRAPHKNN.md) y el resto de presets de
src/graphinsight/presets.py. Solo original y graphknn generan SimilarUsers.csv.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from . import __version__
from .algorithms import available_algorithms
from .service import DEFAULT_ALGORITHM, run_pipeline

logger = logging.getLogger("graphinsight")

EXIT_OK, EXIT_ERROR = 0, 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graphinsight", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{recommend,gui}")

    rec = sub.add_parser("recommend", help="genera Recommendations.csv a partir de un CSV source;target")
    rec.add_argument("--input", required=True, help="CSV con columnas source (cliente) y target (producto)")
    rec.add_argument("--output-dir", default="output", help="carpeta de salida (por defecto: output)")
    rec.add_argument(
        "--algorithm",
        default=DEFAULT_ALGORITHM,
        choices=available_algorithms(),
        help=f"por defecto: {DEFAULT_ALGORITHM}",
    )
    rec.add_argument(
        "--k",
        type=int,
        default=None,
        help="nº de recomendaciones por cliente (por defecto 10; con original, todas)",
    )
    rec.add_argument("--sep", default=";", help="delimitador del CSV (por defecto ';')")
    rec.set_defaults(func=_recommend)

    gui = sub.add_parser("gui", help="abre la interfaz de escritorio (extra [gui] y tkinter)")
    gui.add_argument("--output-dir", default="output", help="carpeta de salida propuesta en la ventana")
    gui.set_defaults(func=_gui)
    return parser


def _recommend(args: argparse.Namespace) -> int:
    try:
        run_pipeline(args.input, args.output_dir, args.algorithm, args.k, args.sep)
    except (ValueError, OSError) as e:  # entrada inválida; archivo o carpeta inexistente, sin permisos…
        logger.error(str(e))
        return EXIT_ERROR
    return EXIT_OK


def _gui(args: argparse.Namespace) -> int:
    from .ui.desktop import GuiUnavailableError
    from .ui.desktop import run as run_gui

    try:
        return run_gui(args.output_dir)
    except GuiUnavailableError as e:
        logger.error(str(e))
        return EXIT_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada del comando ``graphinsight``. Devuelve el código de salida."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
