"""Baselines no personalizados."""

from __future__ import annotations

import numpy as np

from .base import Recommender


class MostPopular(Recommender):
    name = "mostpop"

    def fit(self, X):
        self.pop = np.asarray(X.sum(0)).ravel().astype(np.float64)
        return self

    def score(self, users):
        return np.tile(self.pop, (len(users), 1))


class RandomRec(Recommender):
    name = "random"
    stochastic = True

    def __init__(self, seed=0):
        super().__init__(seed=seed)

    def fit(self, X):
        self.n_items = X.shape[1]
        self.rng = np.random.default_rng(self.params["seed"])
        return self

    def score(self, users):
        return self.rng.random((len(users), self.n_items))
