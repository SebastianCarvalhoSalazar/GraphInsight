"""Fachada de la aplicación: lo único que usan la CLI (``cli.py``) y la GUI (``ui/``).

- ``recommend(df, ...)``: recomendaciones a partir de un DataFrame ``source``/``target``.
- ``run_pipeline(input, output_dir, ...)``: leer CSV → recomendar → escribir CSV.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .algorithms import EncodedInteractions, RecommendationResult, available_algorithms, get_algorithm
from .io import read_interactions, validate_interactions, write_result

logger = logging.getLogger(__name__)

DEFAULT_ALGORITHM = "ease"
# EASE invierte una matriz densa |I|x|I|: por encima de este tamaño de catálogo el coste en tiempo
# (O(|I|^3)) y memoria (O(|I|^2)) desaconseja usarlo (docs/DECISION_MODELO_POR_DEFECTO.md, §2.4).
EASE_MAX_ITEMS = 10_000

__all__ = [
    "DEFAULT_ALGORITHM",
    "EASE_MAX_ITEMS",
    "PipelineReport",
    "available_algorithms",
    "catalog_size_warning",
    "recommend",
    "run_pipeline",
]


def catalog_size_warning(n_items: int, algorithm: str) -> str | None:
    """Aviso si el algoritmo no es adecuado para el tamaño del catálogo; ``None`` si no hay nada que avisar."""
    if algorithm == "ease" and n_items > EASE_MAX_ITEMS:
        return (
            f"El catálogo tiene {n_items} productos (> {EASE_MAX_ITEMS}): EASE puede ser lento y usar "
            "mucha memoria. Considere --algorithm itemknn."
        )
    return None


def recommend(
    df: pd.DataFrame,
    algorithm: str = DEFAULT_ALGORITHM,
    k: int | None = None,
    details: bool = True,
    **params: Any,
) -> RecommendationResult:
    """Recomendaciones top-k para cada usuario de ``df`` (columnas ``source`` = usuario, ``target`` = producto).

    - ``algorithm``: uno de ``available_algorithms()`` (por defecto EASE).
    - ``k``: nº de productos por usuario; ``None`` = 10, salvo ``original``, que devuelve todos sus
      candidatos.
    - ``details``: añade ``puntuacion_<n>`` y, en EASE, ItemKNN y RP3beta, ``porque_<n>``.
    - ``params``: sustituyen a los del preset (p. ej. ``reg=100`` para EASE).
    """
    validate_interactions(df)
    strategy = get_algorithm(algorithm)
    if k is not None and k < 1:
        raise ValueError(f"k debe ser un entero positivo (se recibió {k}).")
    data = EncodedInteractions.from_frame(df)
    warning = catalog_size_warning(data.n_items, algorithm)
    if warning:
        logger.warning(warning)
    return strategy.run(data, k, details, **params)


@dataclass(frozen=True)
class PipelineReport:
    """Resumen de una ejecución de ``run_pipeline``."""

    result: RecommendationResult
    files: list[Path]
    n_users: int

    @property
    def output_dir(self) -> Path:
        return self.files[0].parent


def run_pipeline(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] = "output",
    algorithm: str = DEFAULT_ALGORITHM,
    k: int | None = None,
    sep: str = ";",
) -> PipelineReport:
    """Lee el CSV de interacciones, recomienda y escribe ``Recommendations.csv`` (y ``SimilarUsers.csv``)."""
    df = read_interactions(input_path, sep=sep)
    result = recommend(df, algorithm=algorithm, k=k, details=True)
    files = write_result(result, output_dir)
    report = PipelineReport(result, files, len(result.recommendations))
    logger.info("%d usuarios con recomendaciones -> %s", report.n_users, report.output_dir.resolve())
    return report
