import numpy as np
import pandas as pd

from graphinsight.splits import global_temporal_split, random_user_holdout, temporal_user_holdout


def _toy(n_users=30, n_items=40, n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "user": rng.integers(0, n_users, n),
            "item": rng.integers(0, n_items, n),
            "timestamp": rng.integers(0, 10_000, n),
        }
    )
    return df.drop_duplicates(["user", "item"])


def test_temporal_user_holdout_no_leakage():
    df = _toy()
    tr, te, _info = temporal_user_holdout(df, 0.2)
    assert not set(map(tuple, te[["user", "item"]].values)) & set(map(tuple, tr[["user", "item"]].values))
    # para cada usuario, todo lo de test es posterior (o igual) a todo lo de train
    for u, g in te.groupby("user"):
        assert g.timestamp.min() >= tr[tr.user == u].timestamp.max()
    assert set(te["item"]) <= set(tr["item"])  # ítems no vistos eliminados


def test_global_temporal_split_respects_cut():
    tr, te, _info = global_temporal_split(_toy(), 0.2)
    assert tr.timestamp.max() < te.timestamp.min()


def test_split_is_deterministic():
    df = _toy()
    a = temporal_user_holdout(df, 0.2)[1]
    b = temporal_user_holdout(df.sample(frac=1, random_state=3), 0.2)[1]
    pd.testing.assert_frame_equal(
        a.sort_values(["user", "item"]).reset_index(drop=True), b.sort_values(["user", "item"]).reset_index(drop=True)
    )
    r1 = random_user_holdout(df, 0.2, seed=7)[1]
    r2 = random_user_holdout(df, 0.2, seed=7)[1]
    pd.testing.assert_frame_equal(r1, r2)
