import numpy as np
import scipy.sparse as sp
import pytest

from graphinsight.models import EASE, IALS, ItemKNN, LightGCN, MostPopular, P3alpha, RP3beta, UserNeighborhood


def _X(seed=0, n_users=40, n_items=30, density=0.15):
    rng = np.random.default_rng(seed)
    X = (rng.random((n_users, n_items)) < density).astype(np.float32)
    X[:, 0] = 1  # al menos una interacción por usuario
    return sp.csr_matrix(X)


def test_ease_matches_closed_form():
    X = _X()
    m = EASE(reg=5.0).fit(X)
    G = (X.T @ X).toarray() + 5.0 * np.eye(X.shape[1])
    P = np.linalg.inv(G)
    B = np.eye(X.shape[1]) - P @ np.diag(1 / np.diag(P))
    assert np.allclose(m.B, B, atol=1e-8) and np.allclose(np.diag(m.B), 0)


def test_rp3beta_with_beta_zero_is_p3alpha():
    X = _X()
    a = RP3beta(alpha=0.7, beta=0.0, k=10).fit(X).score(np.arange(5))
    b = P3alpha(alpha=0.7, k=10).fit(X).score(np.arange(5))
    assert np.allclose(a, b)


def test_lightgcn_gradient_finite_differences():
    X = _X(n_users=8, n_items=6, density=0.4)
    m = LightGCN(dim=4, layers=2, reg=1e-2)
    m.n_users, m.n_items = X.shape
    m.A = m.normalized_adjacency(X)
    rng = np.random.default_rng(0)
    E0 = rng.normal(0, 0.5, (14, 4))
    u, i, j = np.array([0, 3, 5]), np.array([1, 2, 0]), np.array([4, 5, 3])
    _, g = m.loss_and_grad(E0, u, i, j)
    num = np.zeros_like(E0)
    for idx in np.ndindex(*E0.shape):
        e = np.zeros_like(E0); e[idx] = 1e-6
        num[idx] = (m.loss_and_grad(E0 + e, u, i, j)[0] - m.loss_and_grad(E0 - e, u, i, j)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-6)


def test_lightgcn_propagation_matches_definition():
    X = _X(n_users=5, n_items=4, density=0.5)
    m = LightGCN(layers=2)
    m.A = m.normalized_adjacency(X)
    A = sp.bmat([[None, X], [X.T, None]]).toarray()
    d = A.sum(1)
    Ah = A / np.sqrt(np.outer(d, d))
    E = np.random.default_rng(0).normal(size=(9, 3))
    assert np.allclose(m.propagate(E), (E + Ah @ E + Ah @ Ah @ E) / 3, atol=1e-5)


@pytest.mark.parametrize("model", [MostPopular(), ItemKNN(k=5), UserNeighborhood("cosine", 5, "similarity"),
                                   P3alpha(), RP3beta(beta=0.5), EASE(), IALS(factors=4, iterations=2),
                                   LightGCN(dim=4, epochs=2, batch_size=64)])
def test_recommend_excludes_seen_items(model):
    X = _X()
    recs = model.fit(X).recommend(np.arange(X.shape[0]), 5, X)
    for u, row in enumerate(recs):
        assert not set(row[row >= 0]) & set(X[u].indices)
