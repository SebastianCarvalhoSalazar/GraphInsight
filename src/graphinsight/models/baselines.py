"""Baselines no personalizados."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class MostPopular(Recommender):
    name = "mostpop"

    def fit(self, X: sp.csr_matrix) -> Recommender:
        self.pop = np.asarray(X.sum(0)).ravel().astype(np.float64)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.pop, (len(users), 1))


class RandomRec(Recommender):
    name = "random"
    stochastic = True

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed=seed)

    def fit(self, X: sp.csr_matrix) -> Recommender:
        self.n_items = X.shape[1]
        self.rng = np.random.default_rng(self.params["seed"])
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.rng.random((len(users), self.n_items))
