"""EASE^R (Steck, WWW 2019, arXiv:1905.03375).

Solución cerrada:  P = (XᵀX + λI)⁻¹ ;  B = I − P · diagMat(1 ⊘ diag(P))  (diag(B) = 0).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class EASE(Recommender):
    name = "ease"

    def __init__(self, reg: float = 250.0) -> None:
        super().__init__(reg=reg)

    def fit(self, X: sp.csr_matrix) -> EASE:
        self.X = sp.csr_matrix(X, dtype=np.float64)
        G = (self.X.T @ self.X).toarray()
        G[np.diag_indices_from(G)] += self.params["reg"]
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.X[users] @ self.B)

    def item_item(self) -> np.ndarray:
        """Pesos B[j, i]: aporte del ítem j (ya consumido) a la puntuación del ítem i (puede ser < 0)."""
        return self.B
