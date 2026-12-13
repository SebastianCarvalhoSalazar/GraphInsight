"""La implementación vectorizada reproduce exactamente el algoritmo original."""

import numpy as np
import pandas as pd
import pytest

from graphinsight.data import Interactions
from graphinsight.models import original_repo_algorithm
from reference_original import original_scores


def _vectorized(df):
    d = df.rename(columns={"source": "user", "target": "item"})
    enc = Interactions.from_frame(d)
    X = enc.matrix(d)
    m = original_repo_algorithm().fit(X)
    users = np.arange(enc.n_users)
    S = m.score(users)
    S[X.nonzero()] = -np.inf
    W = m.neighbours(users)
    res = {}
    for u in users:
        items = np.where(np.isfinite(S[u]))[0]
        if len(items):
            res[enc.users[u]] = (
                {enc.items[i]: int(S[u, i]) for i in items},
                {enc.users[v] for v in np.where(W[u] > 0)[0]},
            )
    return res


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_graphs(seed):
    rng = np.random.default_rng(seed)
    n = 300
    df = pd.DataFrame(
        {"source": [f"u{x}" for x in rng.integers(0, 60, n)], "target": [f"p{x}" for x in rng.integers(0, 25, n)]}
    )
    ref, vec = original_scores(df), _vectorized(df)
    assert set(ref) == set(vec)  # mismos usuarios con / sin recomendación
    for u, (cnt, sim) in ref.items():
        assert dict(cnt) == vec[u][0]  # mismos ítems y mismos conteos
        assert sim == vec[u][1]  # mismo vecindario (empatados en el máximo)


def test_repo_dataset_subset():
    from pathlib import Path

    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "sample" / "dataset.csv", sep=";").head(1500)
    ref, vec = original_scores(df), _vectorized(df)
    assert set(ref) == set(vec)
    assert all(dict(c) == vec[u][0] for u, (c, _) in ref.items())


def test_zero_overlap_behaviour_is_preserved():
    df = pd.DataFrame({"source": ["U1", "U2", "U3"], "target": ["P1", "P2", "P3"]})
    ref, vec = original_scores(df), _vectorized(df)
    assert dict(ref["U1"][0]) == vec["U1"][0] == {"P2": 1, "P3": 1}
