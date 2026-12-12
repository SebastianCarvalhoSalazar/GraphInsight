"""Modelos de vecindario.

``UserNeighborhood`` generaliza el algoritmo original del repositorio (RSystem.py) de forma que
cada decisión de diseño es un parámetro independiente; así puede reproducirse exactamente el
algoritmo original y medir la contribución de cada componente (ablation study):

=================  ==============================  ==========================================
parámetro          algoritmo original (RSystem)    alternativas
=================  ==============================  ==========================================
similarity         'overlap' = |N(u)∩N(v)|/|P|     'jaccard', 'cosine' (+ shrink)
neighbors          'max_ties' (todos los empatados  entero k (k vecinos más similares)
                   en la similitud máxima)
weighting          'count' (cada vecino vale 1)    'similarity' (peso = similitud)
allow_zero         True (si max=0, todos vecinos)  False (sin evidencia, sin vecinos)
fallback           'none' (usuario omitido)        'popularity' (completa con populares)
=================  ==============================  ==========================================

Equivalencia con el original: score(u, i) = nº de vecinos de u (empatados en el máximo de
|N(u)∩N(v)|) que consumieron i, restringido a i ∉ N(u). Dividir por |P| es una constante que no
cambia el ranking, por eso 'overlap' usa el conteo directamente. La equivalencia se verifica en
``tests/test_equivalence.py`` contra la implementación original basada en NetworkX.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender, keep_topk_per_row


class UserNeighborhood(Recommender):
    name = "user_neighborhood"

    def __init__(self, similarity="overlap", neighbors="max_ties", weighting="count", allow_zero=True,
                 fallback="none", shrink=0.0):
        super().__init__(similarity=similarity, neighbors=neighbors, weighting=weighting,
                         allow_zero=allow_zero, fallback=fallback, shrink=shrink)

    def fit(self, X):
        self.X = sp.csr_matrix(X, dtype=np.float32)
        self.XT = sp.csr_matrix(self.X.T)
        self.deg = np.asarray(self.X.sum(1)).ravel()
        pop = np.asarray(self.X.sum(0)).ravel()
        self.pop = pop / max(pop.max(), 1.0)
        return self

    def similarity(self, users):
        p = self.params
        C = (self.X[users] @ self.XT).toarray().astype(np.float64)  # |N(u) ∩ N(v)|
        if p["similarity"] == "jaccard":
            union = self.deg[users][:, None] + self.deg[None, :] - C
            C = np.divide(C, union, out=np.zeros_like(C), where=union > 0)
        elif p["similarity"] == "cosine":
            den = np.sqrt(self.deg[users][:, None] * self.deg[None, :]) + p["shrink"]
            C = np.divide(C, den, out=np.zeros_like(C), where=den > 0)
        elif p["similarity"] != "overlap":
            raise ValueError(p["similarity"])
        C[np.arange(len(users)), users] = -np.inf  # un usuario no es vecino de sí mismo
        return C

    def neighbours(self, users):
        """Matriz de pesos W (lote × usuarios) que define el vecindario de cada usuario."""
        p = self.params
        S = self.similarity(users)
        if p["neighbors"] == "max_ties":
            m = S.max(1, keepdims=True)
            mask = S == m
            if not p["allow_zero"]:
                mask &= m > 0
        else:
            k = int(p["neighbors"])
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            mask = np.zeros_like(S, dtype=bool)
            np.put_along_axis(mask, idx, True, 1)
            mask &= np.isfinite(S)
            if not p["allow_zero"]:
                mask &= S > 0
        W = mask.astype(np.float64) if p["weighting"] == "count" else np.where(mask, S, 0.0)
        return W

    def score(self, users):
        users = np.asarray(users)
        W = self.neighbours(users)
        scores = np.asarray(self.XT @ W.T).T  # (lote × ítems) = W · X
        if self.params["fallback"] == "popularity":
            # completa con ítems populares sin alterar el orden de los ítems con evidencia colaborativa
            scale = np.abs(scores).max(1, keepdims=True)
            scale[scale == 0] = 1.0
            return scores + 1e-6 * scale * self.pop[None, :]
        scores[scores <= 0] = -np.inf  # sin evidencia: no recomendable (comportamiento original)
        return scores


class ItemKNN(Recommender):
    """Item-based CF (Sarwar et al., WWW 2001; Deshpande & Karypis, TOIS 2004) con coseno + shrink."""

    name = "itemknn"

    def __init__(self, k=100, shrink=10.0):
        super().__init__(k=k, shrink=shrink)

    def fit(self, X):
        X = sp.csr_matrix(X, dtype=np.float32)
        self.X = X
        d = np.asarray(X.sum(0)).ravel()
        C = (X.T @ X).toarray()
        S = C / (np.sqrt(np.outer(d, d)) + self.params["shrink"] + 1e-12)
        np.fill_diagonal(S, 0.0)
        # para cada ítem objetivo (columna) se conservan sus k ítems más similares
        self.S = sp.csr_matrix(keep_topk_per_row(S.T, int(self.params["k"])).T)
        return self

    def score(self, users):
        return (self.X[users] @ self.S).toarray()


def original_repo_algorithm() -> UserNeighborhood:
    """Configuración que reproduce el algoritmo original de RSystem.py."""
    return UserNeighborhood("overlap", "max_ties", "count", allow_zero=True, fallback="none")
