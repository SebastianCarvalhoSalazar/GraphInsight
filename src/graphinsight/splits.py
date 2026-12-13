"""Protocolos de partición train/validación/test sin fuga de información.

- ``temporal_user_holdout``: para cada usuario, sus interacciones más recientes van a test.
- ``global_temporal_split``: corte temporal global; nada posterior al corte entra en train
  (evita la fuga temporal descrita por Ji et al., TOIS 2023, arXiv:2010.11060).
- ``random_user_holdout``: para datos sin marca temporal (p. ej. Last.fm 2K), con semilla.

Todas las funciones son deterministas: los empates temporales se rompen por la etiqueta del ítem.
Las interacciones de test con ítems ausentes en train se eliminan (no son recomendables por filtrado
colaborativo) y se informa cuántas fueron, en ``info``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# (train, test, info): info resume lo descartado y el corte aplicado.
Split = tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]


def _drop_unseen(train: pd.DataFrame, test: pd.DataFrame, info: dict) -> pd.DataFrame:
    seen_items, seen_users = set(train["item"]), set(train["user"])
    mask_i = test["item"].isin(seen_items)
    mask_u = test["user"].isin(seen_users)
    info["test_dropped_unseen_items"] = int((~mask_i).sum())
    info["test_cold_start_users"] = int(test.loc[~mask_u, "user"].nunique())
    return test[mask_i & mask_u]


def temporal_user_holdout(df: pd.DataFrame, test_frac: float = 0.2, min_user_interactions: int = 3) -> Split:
    """Últimas ``ceil(test_frac·n_u)`` interacciones de cada usuario a test (si n_u >= mínimo)."""
    d = df.sort_values(["user", "timestamp", "item"], kind="mergesort")
    rank = d.groupby("user").cumcount(ascending=False)  # 0 = la más reciente
    n = d.groupby("user")["item"].transform("size")
    n_test = np.ceil(test_frac * n).astype(int)
    is_test = (rank < n_test) & (n >= min_user_interactions)
    train, test = d[~is_test], d[is_test]
    info = {"protocol": "temporal_user_holdout", "test_frac": test_frac}
    test = _drop_unseen(train, test, info)
    return train.reset_index(drop=True), test.reset_index(drop=True), info


def global_temporal_split(df: pd.DataFrame, test_frac: float = 0.2) -> Split:
    """Corte global por cuantil temporal: train = antes del corte, test = después."""
    cut = df.timestamp.quantile(1 - test_frac)
    train, test = df[df.timestamp < cut], df[df.timestamp >= cut]
    info = {
        "protocol": "global_temporal_split",
        "test_frac": test_frac,
        "cut_timestamp": float(cut),
        "test_users_total": int(test.user.nunique()),
    }
    test = _drop_unseen(train, test, info)
    return train.reset_index(drop=True), test.reset_index(drop=True), info


def random_user_holdout(
    df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0, min_user_interactions: int = 3
) -> Split:
    rng = np.random.default_rng(seed)
    d = df.sort_values(["user", "item"], kind="mergesort").copy()
    d["_r"] = rng.random(len(d))
    rank = d.groupby("user")["_r"].rank(method="first") - 1
    n = d.groupby("user")["item"].transform("size")
    is_test = (rank < np.ceil(test_frac * n)) & (n >= min_user_interactions)
    d = d.drop(columns="_r")
    train, test = d[~is_test], d[is_test]
    info = {"protocol": "random_user_holdout", "test_frac": test_frac, "seed": seed}
    test = _drop_unseen(train, test, info)
    return train.reset_index(drop=True), test.reset_index(drop=True), info


def split(df: pd.DataFrame, protocol: str, test_frac: float = 0.2, seed: int = 0) -> Split:
    if protocol == "temporal_user_holdout":
        return temporal_user_holdout(df, test_frac)
    if protocol == "global_temporal_split":
        return global_temporal_split(df, test_frac)
    if protocol == "random_user_holdout":
        return random_user_holdout(df, test_frac, seed)
    raise ValueError(protocol)
