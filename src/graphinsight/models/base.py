"""Interfaz común de los recomendadores.

Todos los modelos reciben una matriz dispersa binaria usuario×ítem (CSR) en ``fit`` y devuelven
puntuaciones densas por lotes de usuarios en ``score``. ``recommend`` excluye los ítems ya vistos y
devuelve índices de ítems ordenados (desempates deterministas por índice de ítem). Una puntuación
``-inf`` significa "no recomendable": esa posición se rellena con -1.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp

# Validación durante el entrenamiento: callback(modelo, época) -> métrica; se llama en las épocas de
# ``checkpoints`` (modelos iterativos: IALS, LightGCN).
Checkpoints = Iterable[int] | None
Callback = Callable[["Recommender", int], Any] | None


class Recommender:
    name = "base"
    stochastic = False

    def __init__(self, **params: Any) -> None:
        self.params = params

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)

    def fit(self, X: sp.csr_matrix) -> Recommender:
        raise NotImplementedError

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, users: np.ndarray, k: int, X_seen: sp.csr_matrix, batch: int = 512) -> np.ndarray:
        users = np.asarray(users)
        out = np.full((len(users), k), -1, dtype=np.int64)
        for s in range(0, len(users), batch):
            ub = users[s : s + batch]
            S = np.asarray(self.score(ub), dtype=np.float64).copy()
            seen = X_seen[ub]
            S[seen.nonzero()] = -np.inf
            out[s : s + batch] = topk(S, k)
        return out


# --------------------------------------------------------------------------- capacidades opcionales
# No todos los modelos las tienen; quien las use las comprueba con isinstance(model, Protocolo).


@runtime_checkable
class ItemItemModel(Protocol):
    """Modelo producto–producto: score(u, i) = Σ_{j visto por u} M[j, i] (EASE, ItemKNN, RP3beta).

    Permite explicar cada recomendación por el producto visto j que más aporta.
    """

    def item_item(self) -> np.ndarray | sp.spmatrix: ...


@runtime_checkable
class NeighbourModel(Protocol):
    """Modelo de vecindario de usuarios: da el peso de cada vecino (original, UserKNN, GraphKNN)."""

    def neighbours(self, users: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class CollaborativeScoreModel(Protocol):
    """Modelo cuya puntuación incluye un respaldo (p. ej. popularidad) separable de la parte colaborativa."""

    def collaborative_score(self, users: np.ndarray) -> np.ndarray: ...


def topk(S: np.ndarray, k: int) -> np.ndarray:
    """Top-k por fila, orden descendente; empates -> menor índice primero; -inf -> -1."""
    n, m = S.shape
    k_eff = min(k, m)
    # argpartition sobre la clave (-score, índice) para desempates deterministas
    part = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff] if k_eff < m else np.tile(np.arange(m), (n, 1))
    vals = np.take_along_axis(S, part, 1)
    order = np.lexsort((part, -vals), axis=1)
    idx = np.take_along_axis(part, order, 1)
    vals = np.take_along_axis(vals, order, 1)
    idx[~np.isfinite(vals)] = -1
    if k_eff < k:
        idx = np.hstack([idx, -np.ones((n, k - k_eff), dtype=idx.dtype)])
    return idx


def keep_topk_per_row(W: sp.csr_matrix | np.ndarray, k: int) -> sp.csr_matrix:
    """Conserva los k valores más altos de cada fila (dispersifica una matriz de similitud)."""
    W = W.toarray() if isinstance(W, sp.spmatrix | sp.sparray) else np.asarray(W)
    n, m = W.shape
    if k >= m:
        return sp.csr_matrix(W)
    idx = np.argpartition(-W, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    vals = np.take_along_axis(W, idx, 1).ravel()
    M = sp.csr_matrix((vals, (rows, idx.ravel())), shape=(n, m))
    M.eliminate_zeros()
    return M
