"""Lectura, validación y escritura de los CSV de interacciones y de resultados.

Formato de entrada: CSV UTF-8 (con o sin BOM) con, al menos, las columnas ``source`` (cliente) y
``target`` (producto). Los identificadores se leen como texto, para no fusionar ``'001'`` y ``'1'``.
Formato de salida: CSV con ``;`` y UTF-8 con BOM (se abre bien en Excel), con la columna ``usuario``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import IO, TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .algorithms import RecommendationResult

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("source", "target")
RECOMMENDATIONS_FILE = "Recommendations.csv"
SIMILAR_USERS_FILE = "SimilarUsers.csv"
INDEX_LABEL = "usuario"


def read_interactions(path: str | os.PathLike[str] | IO[str] | IO[bytes], sep: str = ";") -> pd.DataFrame:
    """Lee el CSV de interacciones y devuelve un DataFrame con las columnas ``source`` y ``target``.

    ``path`` es una ruta o un archivo ya abierto (texto o bytes, p. ej. ``io.BytesIO`` con un archivo
    subido desde un navegador).

    Errores (``ValueError`` con un mensaje accionable): ruta vacía, columnas que faltan (con una pista
    si el delimitador parece otro). Las filas con ``source`` o ``target`` vacío se descartan con un aviso.
    """
    if path is None or (isinstance(path, (str, os.PathLike)) and not os.fspath(path)):
        raise ValueError("No se seleccionó ningún archivo.")
    logger.info("Leyendo %s", _describe(path))
    df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        hint = ""
        if len(df.columns) == 1:
            for cand in (",", "\t", "|"):
                if cand in df.columns[0]:
                    hint = f" El archivo parece usar {cand!r} como delimitador; se esperaba {sep!r}."
        raise ValueError(
            f"Faltan las columnas {missing}. Columnas leídas: {list(df.columns)}.{hint} "
            f"Recuerde: los nombres de columna deben ser source | target."
        )
    n = len(df)
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    if len(df) < n:
        logger.warning("Se descartaron %d filas con source/target vacío", n - len(df))
    return df


def _describe(source: object) -> str:
    """Nombre legible para el log: la ruta o, en un archivo abierto, su ``name`` si lo tiene."""
    if isinstance(source, (str, os.PathLike)):
        return str(os.fspath(source))
    return str(getattr(source, "name", f"<{type(source).__name__}>"))


def validate_interactions(df: pd.DataFrame) -> None:
    """Comprueba que ``df`` tenga ``source`` y ``target`` y que clientes y productos no compartan etiquetas.

    Un grafo bipartito necesita identificadores disjuntos: si ``'A'`` es a la vez cliente y producto,
    los dos se confundirían (hallazgo F07 de docs/AUDITORIA.md).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Los nombres de columna deben ser source | target (faltan {missing}; "
            f"columnas recibidas: {list(df.columns)})"
        )
    shared = set(df["source"]) & set(df["target"])
    if shared:
        ejemplos = sorted(map(str, shared))[:5]
        raise ValueError(
            f"{len(shared)} etiqueta(s) aparecen a la vez como usuario y como producto "
            f"(p. ej. {ejemplos}). Un grafo bipartito requiere identificadores disjuntos: "
            f"añada un prefijo a usuarios o productos."
        )


def write_frame(df: pd.DataFrame, path: str | os.PathLike[str]) -> Path:
    """Guarda ``df`` con su índice (``usuario``) como CSV ``;`` UTF-8 con BOM. Crea la carpeta si falta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True, index_label=INDEX_LABEL, header=True, sep=";", encoding="utf-8-sig")
    return path


def write_result(result: RecommendationResult, output_dir: str | os.PathLike[str]) -> list[Path]:
    """Escribe ``Recommendations.csv`` y, si el algoritmo los da, ``SimilarUsers.csv`` en ``output_dir``.

    Si el algoritmo no da vecinos y en la carpeta hay un ``SimilarUsers.csv`` de otra ejecución, no se
    borra: se avisa en el log de que no corresponde a esta ejecución.
    """
    out = Path(output_dir)
    written = [write_frame(result.recommendations, out / RECOMMENDATIONS_FILE)]
    if result.similar_users is not None:
        written.append(write_frame(result.similar_users, out / SIMILAR_USERS_FILE))
    elif (out / SIMILAR_USERS_FILE).exists():
        logger.info(
            "%s es de una ejecución anterior con un algoritmo de vecindario (original o graphknn) y no se actualiza.",
            out / SIMILAR_USERS_FILE,
        )
    return written
