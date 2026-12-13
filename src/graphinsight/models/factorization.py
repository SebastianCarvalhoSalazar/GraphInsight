"""Factorización matricial implícita (iALS; Hu, Koren & Volinsky, ICDM 2008, doi:10.1109/ICDM.2008.22).

Confianza c_ui = 1 + α·r_ui, preferencia p_ui = 1[r_ui > 0]. Cada paso ALS resuelve exactamente
    x_u = (YᵀY + Yᵀ(C_u − I)Y + λI)⁻¹ Yᵀ C_u p_u
aprovechando que YᵀY se comparte entre usuarios (coste O(f²·nnz + f³·n)).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Callback, Checkpoints, Recommender


class IALS(Recommender):
    name = "ials"
    stochastic = True

    def __init__(
        self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0, iterations: int = 15, seed: int = 0
    ) -> None:
        super().__init__(factors=factors, reg=reg, alpha=alpha, iterations=iterations, seed=seed)

    def _solve(self, R: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        f, a, lam = Y.shape[1], self.params["alpha"], self.params["reg"]
        YtY = Y.T @ Y + lam * np.eye(f)
        out = np.zeros((R.shape[0], f))
        for r in range(R.shape[0]):
            idx = R.indices[R.indptr[r] : R.indptr[r + 1]]
            if len(idx) == 0:
                continue
            Yi = Y[idx]
            out[r] = np.linalg.solve(YtY + a * (Yi.T @ Yi), (1.0 + a) * Yi.sum(0))
        return out

    def fit(self, X: sp.csr_matrix, checkpoints: Checkpoints = None, callback: Callback = None) -> IALS:
        p = self.params
        X = sp.csr_matrix(X)
        XT = sp.csr_matrix(X.T)
        rng = np.random.default_rng(p["seed"])
        self.U = rng.normal(0, 0.01, (X.shape[0], p["factors"]))
        self.V = rng.normal(0, 0.01, (X.shape[1], p["factors"]))
        self.history = []
        checkpoints = set(checkpoints or [])
        for it in range(1, p["iterations"] + 1):
            self.U = self._solve(X, self.V)
            self.V = self._solve(XT, self.U)
            rec = {"iteration": it}
            if it in checkpoints and callback is not None:
                rec["valid"] = callback(self, it)
            self.history.append(rec)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.U[users] @ self.V.T
