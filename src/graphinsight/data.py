"""Carga y codificación de interacciones usuario-ítem.

Todas las funciones devuelven un DataFrame "largo" con columnas ``user`` e ``item`` (etiquetas
originales) y, si existen, ``timestamp`` y ``weight``. La codificación a índices enteros y la
construcción de matrices dispersas se hace con :class:`Interactions`.

Los datasets públicos NO se versionan (sus licencias prohíben redistribuirlos); se descargan con
``python experiments/download_data.py`` en ``data/raw``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp


def data_dir() -> Path:
    """Carpeta de datos, en este orden:

    1. ``$GRAPHINSIGHT_DATA``, si está definida;
    2. ``<repositorio>/data``, si el paquete se instaló en modo editable (``pip install -e .``, este
       archivo está en ``<repositorio>/src/graphinsight/``);
    3. ``./data`` (directorio actual), p. ej. con una instalación normal ejecutada desde el repositorio.
    """
    env = os.environ.get("GRAPHINSIGHT_DATA")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").is_file() and (repo / "data").is_dir():
        return repo / "data"
    return Path.cwd() / "data"


RAW = data_dir() / "raw"
SAMPLE = data_dir() / "sample" / "dataset.csv"


# --------------------------------------------------------------------------- lectura
def load_repo_csv(path: str | os.PathLike[str], sep: str = ";") -> pd.DataFrame:
    """Formato histórico del repositorio: columnas ``source`` (usuario) y ``target`` (producto)."""
    df = pd.read_csv(path, sep=sep, dtype=str)
    missing = {"source", "target"} - set(df.columns)
    if missing:
        raise ValueError(
            f"Faltan las columnas {sorted(missing)}; columnas leídas: {list(df.columns)} "
            f"(delimitador esperado: '{sep}')"
        )
    return df.rename(columns={"source": "user", "target": "item"})[["user", "item"]]


def load_movielens(name: str = "ml-100k", min_rating: float | None = 4.0, root: Path = RAW) -> pd.DataFrame:
    """MovieLens 100K / 1M (GroupLens). ``min_rating`` binariza: rating >= umbral es interacción positiva.

    Con ``min_rating=None`` se conservan todas las valoraciones como interacciones implícitas.
    """
    if name == "ml-100k":
        df = pd.read_csv(root / "ml-100k" / "u.data", sep="\t", names=["user", "item", "rating", "timestamp"])
    elif name == "ml-1m":
        df = pd.read_csv(
            root / "ml-1m" / "ratings.dat", sep="::", engine="python", names=["user", "item", "rating", "timestamp"]
        )
    else:
        raise ValueError(name)
    if min_rating is not None:
        df = df[df.rating >= min_rating]
    return df.reset_index(drop=True)


def load_movielens_items(name: str = "ml-100k", root: Path = RAW) -> pd.DataFrame:
    """Metadatos (título y géneros) para visualizaciones y análisis cualitativo."""
    if name == "ml-100k":
        genres = pd.read_csv(root / "ml-100k" / "u.genre", sep="|", names=["genre", "id"]).genre.tolist()
        cols = ["item", "title", "release", "video", "url", *genres]
        it = pd.read_csv(root / "ml-100k" / "u.item", sep="|", names=cols, encoding="latin-1")
        it["genres"] = it[genres].apply(lambda r: "|".join(g for g in genres if r[g] == 1), axis=1)
        return it[["item", "title", "genres"]]
    it = pd.read_csv(
        root / "ml-1m" / "movies.dat", sep="::", engine="python", names=["item", "title", "genres"], encoding="latin-1"
    )
    return it


def load_lastfm(root: Path = RAW) -> pd.DataFrame:
    """HetRec 2011 Last.fm 2K: feedback implícito real (nº de reproducciones por usuario-artista)."""
    df = pd.read_csv(root / "lastfm-2k" / "user_artists.dat", sep="\t")
    return df.rename(columns={"userID": "user", "artistID": "item", "weight": "weight"})


def k_core(df: pd.DataFrame, min_user: int = 5, min_item: int = 5) -> pd.DataFrame:
    """Filtrado k-core iterativo (usuarios e ítems con al menos k interacciones)."""
    while True:
        n = len(df)
        df = df[df.groupby("item")["user"].transform("size") >= min_item]
        df = df[df.groupby("user")["item"].transform("size") >= min_user]
        if len(df) == n:
            return df.reset_index(drop=True)


def load_dataset(name: str, **kw: Any) -> pd.DataFrame:
    if name in ("ml-100k", "ml-1m"):
        return load_movielens(name, **kw)
    if name == "lastfm-2k":
        return k_core(load_lastfm(), 5, 5)
    if name == "synthetic":
        return load_repo_csv(SAMPLE)
    raise ValueError(f"dataset desconocido: {name}")


# --------------------------------------------------------------------------- codificación
@dataclass
class Interactions:
    """Codifica etiquetas a índices contiguos y construye matrices usuario×ítem."""

    users: pd.Index
    items: pd.Index
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> Interactions:
        # orden estable y determinista de las etiquetas
        return cls(pd.Index(sorted(df.user.unique(), key=str)), pd.Index(sorted(df.item.unique(), key=str)))

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["u"] = self.users.get_indexer(out.user)
        out["i"] = self.items.get_indexer(out["item"])
        return out[(out.u >= 0) & (out.i >= 0)]

    def matrix(self, df: pd.DataFrame, binary: bool = True) -> sp.csr_matrix:
        enc = df if {"u", "i"} <= set(df.columns) else self.encode(df)
        vals = np.ones(len(enc), dtype=np.float32) if binary or "weight" not in enc else enc.weight.to_numpy(np.float32)
        X = sp.csr_matrix((vals, (enc.u.to_numpy(), enc.i.to_numpy())), shape=(self.n_users, self.n_items))
        X.sum_duplicates()
        if binary:
            X.data[:] = 1.0
        return X


def describe(df: pd.DataFrame) -> dict:
    """Estadísticas básicas para el inventario de datasets."""
    nu, ni, n = df.user.nunique(), df.item.nunique(), len(df.drop_duplicates(["user", "item"]))
    ud = df.groupby("user").size()
    idg = df.groupby("item").size()
    pop_sorted = np.sort(idg.to_numpy())[::-1]
    top20 = pop_sorted[: max(1, int(0.2 * ni))].sum() / pop_sorted.sum()
    return {
        "users": int(nu),
        "items": int(ni),
        "interactions": int(n),
        "density_pct": 100 * n / (nu * ni),
        "user_deg_median": float(ud.median()),
        "item_deg_median": float(idg.median()),
        "share_of_interactions_top20pct_items": float(top20),
    }
