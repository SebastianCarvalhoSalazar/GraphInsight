"""Evaluación offline reproducible.

``prepare`` construye: train / test (protocolo elegido) y, dentro de train, train_sub / valid con el
MISMO protocolo, para seleccionar hiperparámetros sin mirar el test. El vocabulario de usuarios e
ítems se construye sólo con train.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Interactions
from .metrics import beyond_accuracy, ranking_metrics
from .models.base import Recommender
from .splits import split


class Evaluator:
    def __init__(
        self, X_train: sp.csr_matrix, X_test: sp.csr_matrix, ks: tuple[int, ...] = (5, 10, 20), beyond_k: int = 10
    ) -> None:
        self.X_train, self.ks, self.beyond_k = X_train, tuple(ks), beyond_k
        self.kmax = max(max(ks), beyond_k)
        has_test = np.diff(X_test.indptr) > 0
        has_train = np.diff(X_train.indptr) > 0
        self.users = np.where(has_test & has_train)[0]
        self.truth = [set(X_test.indices[X_test.indptr[u] : X_test.indptr[u + 1]].tolist()) for u in self.users]
        self.train_size = np.diff(X_train.indptr)[self.users]
        col = np.sqrt(np.asarray(X_train.power(2).sum(0)).ravel())
        self.item_norm = sp.csr_matrix(X_train.multiply(1.0 / np.maximum(col, 1e-12)).T.tocsr())

    def evaluate(self, model: Recommender, fitted: bool = True) -> dict[str, Any]:
        t = time.perf_counter()
        recs = model.recommend(self.users, self.kmax, self.X_train)
        pred_s = time.perf_counter() - t
        per_user = ranking_metrics(recs, self.truth, self.ks)
        agg = {k: float(np.mean(v)) for k, v in per_user.items()}
        agg.update(beyond_accuracy(recs, self.X_train, self.beyond_k, item_norm=self.item_norm))
        agg["predict_seconds"] = pred_s
        agg["predict_ms_per_user"] = 1000 * pred_s / max(len(self.users), 1)
        agg["users_without_recs"] = float(np.mean(recs[:, 0] < 0))
        return {"metrics": agg, "per_user": per_user, "recs": recs}


@dataclass
class Prepared:
    enc: Interactions
    X_train: sp.csr_matrix
    X_test: sp.csr_matrix
    X_sub: sp.csr_matrix
    X_valid: sp.csr_matrix
    info: dict
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def prepare(df: pd.DataFrame, protocol: str, test_frac: float = 0.2, seed: int = 0) -> Prepared:
    train, test, info = split(df, protocol, test_frac, seed)
    sub, valid, vinfo = split(train, protocol, test_frac, seed + 1)
    enc = Interactions.from_frame(train)
    info = {
        **info,
        "validation": vinfo,
        "n_users": enc.n_users,
        "n_items": enc.n_items,
        "train_interactions": len(train.drop_duplicates(["user", "item"])),
        "test_interactions": len(test),
    }
    return Prepared(enc, enc.matrix(train), enc.matrix(test), enc.matrix(sub), enc.matrix(valid), info, train, test)


def timed_fit(model: Recommender, X: sp.csr_matrix, **kw: Any) -> float:
    t = time.perf_counter()
    model.fit(X, **kw)
    return time.perf_counter() - t
