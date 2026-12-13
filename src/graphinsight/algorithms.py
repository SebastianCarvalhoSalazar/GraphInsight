"""Algoritmos que se pueden pedir por nombre (patrón Strategy) y su registro.

Cada algoritmo recibe las interacciones codificadas y devuelve un ``RecommendationResult``. La CLI y la
GUI solo conocen el nombre: añadir un algoritmo es registrarlo aquí (o añadir un preset en
``presets.py``), sin tocar ``cli.py`` ni ``ui/``.

- ``original``: el algoritmo histórico del repositorio (docs/AUDITORIA.md), con su salida de siempre:
  todos los candidatos ordenados (o los k primeros), y sin los usuarios a los que no encuentra
  productos. Da también los usuarios similares.
- ``graphknn``: el original corregido (docs/GRAPHKNN.md). Da k productos a todos los usuarios y los
  usuarios similares, de más a menos parecido.
- El resto de presets (``presets.py``): k productos por usuario.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Interactions
from .explain import score_details
from .models import build, original_repo_algorithm
from .models.base import NeighbourModel, Recommender
from .presets import PRESETS

logger = logging.getLogger(__name__)

DEFAULT_K = 10
BATCH = 512
INDEX_NAME = "usuario"


@dataclass(frozen=True)
class RecommendationResult:
    """Salida de un algoritmo.

    - ``recommendations``: índice ``usuario``; columnas ``0..k-1`` con los productos en orden (``"NA"`` =
      vacío) y, si se pidieron detalles, ``puntuacion_<n>`` y ``porque_<n>`` al final.
    - ``similar_users``: índice ``usuario``; columnas ``0..`` con sus vecinos (solo ``original`` y
      ``graphknn``; ``None`` en el resto).
    """

    recommendations: pd.DataFrame
    similar_users: pd.DataFrame | None = None


@dataclass(frozen=True)
class EncodedInteractions:
    """Interacciones ``source``/``target`` codificadas: etiquetas (``enc``) y matriz binaria usuario×ítem."""

    enc: Interactions
    X: sp.csr_matrix

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> EncodedInteractions:
        d = df.rename(columns={"source": "user", "target": "item"})[["user", "item"]]
        enc = Interactions.from_frame(d)
        return cls(enc, enc.matrix(d))

    @property
    def n_users(self) -> int:
        return self.enc.n_users

    @property
    def n_items(self) -> int:
        return self.enc.n_items


def _wide(rows: dict[Any, list[Any]]) -> pd.DataFrame:
    """{usuario: [valores]} -> DataFrame ancho con índice ``usuario`` y ``"NA"`` en los huecos."""
    # Se rellenan las filas a la misma longitud: pandas >= 3.1 depreca construir con longitudes distintas.
    width = max(map(len, rows.values()), default=0)
    padded = {u: [*v, *[None] * (width - len(v))] for u, v in rows.items()}
    out = pd.DataFrame.from_dict(padded, orient="index").fillna("NA")
    out.index.name = INDEX_NAME
    return out


class OriginalAlgorithm:
    """El algoritmo histórico, en su forma matricial (equivalencia en tests/test_equivalence.py).

    Similitud = productos en común; vecinos = todos los empatados en el máximo; puntuación = nº de
    vecinos que tienen el producto. Orden: puntuación descendente y, a igualdad, etiqueta del producto.
    ``k=None`` devuelve todos los candidatos.
    """

    name = "original"

    def run(
        self, data: EncodedInteractions, k: int | None = None, details: bool = True, **params: Any
    ) -> RecommendationResult:
        if params:
            raise ValueError(f"El algoritmo original no admite parámetros: {sorted(params)}")
        enc, X = data.enc, data.X
        model = original_repo_algorithm().fit(X)
        products: dict[Any, list[Any]] = {}
        users: dict[Any, list[Any]] = {}
        for start in range(0, enc.n_users, BATCH):
            batch = np.arange(start, min(start + BATCH, enc.n_users))
            S = model.score(batch)
            W = model.neighbours(batch)
            S[X[batch].nonzero()] = -np.inf
            for r, u in enumerate(batch):
                cand = np.where(np.isfinite(S[r]))[0]
                if len(cand) == 0:
                    continue
                order = cand[np.lexsort((cand, -S[r, cand]))]  # índices de ítem ya ordenados por etiqueta
                products[enc.users[u]] = enc.items[order].tolist()
                users[enc.users[u]] = enc.users[np.where(W[r] > 0)[0]].tolist()
        if len(products) < enc.n_users:
            logger.warning(
                "%d de %d usuarios sin recomendaciones (sus vecinos más similares no tienen productos "
                "nuevos para ellos)",
                enc.n_users - len(products),
                enc.n_users,
            )
        rec = _wide(products)
        if k:
            rec = rec.iloc[:, :k]
        if details:
            rec = rec.join(score_details(model, enc, X, rec))
        return RecommendationResult(rec, _wide(users))


class PresetAlgorithm:
    """Un modelo de ``graphinsight.models`` con la configuración de ``presets.PRESETS[name]``.

    ``params`` sustituye a los valores del preset (p. ej. ``reg=100`` en EASE).
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.model_name, self.defaults = PRESETS[name]

    def build_model(self, **params: Any) -> Recommender:
        model: Recommender = build(self.model_name, **{**self.defaults, **params})
        return model

    def run(
        self, data: EncodedInteractions, k: int | None = None, details: bool = True, **params: Any
    ) -> RecommendationResult:
        enc, X = data.enc, data.X
        model = self.build_model(**params).fit(X)
        recs = model.recommend(np.arange(enc.n_users), k or DEFAULT_K, X)
        rows = {enc.users[u]: [enc.items[i] for i in row if i >= 0] for u, row in enumerate(recs)}
        rec = _wide({u: r for u, r in rows.items() if r})
        if details:
            rec = rec.join(score_details(model, enc, X, rec))
        return RecommendationResult(rec, self.similar_users(model, enc))

    def similar_users(self, model: Recommender, enc: Interactions) -> pd.DataFrame | None:
        return None


class NeighbourhoodAlgorithm(PresetAlgorithm):
    """Preset de vecindario de usuarios que, además, da los usuarios similares (de más a menos parecido)."""

    def similar_users(self, model: Recommender, enc: Interactions) -> pd.DataFrame | None:
        if not isinstance(model, NeighbourModel):
            raise TypeError(f"{self.name}: el modelo {type(model).__name__} no da vecinos")
        users: dict[Any, list[Any]] = {}
        for start in range(0, enc.n_users, BATCH):
            batch = np.arange(start, min(start + BATCH, enc.n_users))
            W = model.neighbours(batch)
            for r, u in enumerate(batch):
                nb = np.where(W[r] > 0)[0]
                if len(nb):
                    nb = nb[np.lexsort((nb, -W[r, nb]))]  # similitud descendente; empate: etiqueta
                    users[enc.users[u]] = enc.users[nb].tolist()
        if len(users) < enc.n_users:
            logger.info(
                "%d de %d usuarios sin vecinos con productos en común: reciben los productos más populares",
                enc.n_users - len(users),
                enc.n_users,
            )
        return _wide(users)


Algorithm = OriginalAlgorithm | PresetAlgorithm

# Presets que, además de recomendar, exportan sus usuarios similares (SimilarUsers.csv).
NEIGHBOURHOOD_PRESETS = frozenset({"graphknn"})


def _registry() -> dict[str, Algorithm]:
    reg: dict[str, Algorithm] = {"original": OriginalAlgorithm()}
    for name in sorted(PRESETS):
        reg[name] = NeighbourhoodAlgorithm(name) if name in NEIGHBOURHOOD_PRESETS else PresetAlgorithm(name)
    return reg


ALGORITHMS: dict[str, Algorithm] = _registry()


def available_algorithms() -> list[str]:
    """Nombres que acepta ``recommend`` / la CLI: ``original`` y los presets en orden alfabético."""
    return list(ALGORITHMS)


def get_algorithm(name: str) -> Algorithm:
    try:
        return ALGORITHMS[name]
    except KeyError:
        raise ValueError(f"Algoritmo desconocido {name!r}. Disponibles: {', '.join(ALGORITHMS)}") from None
