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
        e = np.zeros_like(E0)
        e[idx] = 1e-6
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


@pytest.mark.parametrize(
    "model",
    [
        MostPopular(),
        ItemKNN(k=5),
        UserNeighborhood("cosine", 5, "similarity"),
        P3alpha(),
        RP3beta(beta=0.5),
        EASE(),
        IALS(factors=4, iterations=2),
        LightGCN(dim=4, epochs=2, batch_size=64),
    ],
)
def test_recommend_excludes_seen_items(model):
    X = _X()
    recs = model.fit(X).recommend(np.arange(X.shape[0]), 5, X)
    for u, row in enumerate(recs):
        assert not set(row[row >= 0]) & set(X[u].indices)


# ---------------------------------------------------------------- algoritmo original corregido
def test_userknn_with_more_neighbours_than_users():
    """k vecinos > nº de usuarios ya no lanza 'kth out of bounds' (preset userknn con k=50)."""
    X = _X(n_users=5, n_items=6, density=0.5)
    m = UserNeighborhood("cosine", 50, "similarity", allow_zero=False, fallback="popularity").fit(X)
    assert m.recommend(np.arange(5), 3, X).shape == (5, 3)


def test_iuf_similarity_matches_breese_formula():
    """Voto transformado x_ui·log(|U|/|N(i)|) y coseno sobre esos votos (Breese et al. 1998, §2.2.2)."""
    X = _X(n_users=12, n_items=8, density=0.4)
    m = UserNeighborhood("cosine", 5, "similarity", allow_zero=False, shrink=0.0, iuf=True).fit(X)
    D = X.toarray()
    f = np.log(D.shape[0] / np.maximum(D.sum(0), 1))
    V = D * f
    den = np.sqrt(np.outer((V**2).sum(1), (V**2).sum(1)))
    # un usuario cuyos productos tienen todos f = 0 no tiene voto: similitud 0 (no NaN)
    expected = np.divide(V @ V.T, den, out=np.zeros_like(den), where=den > 0)
    S = m.similarity(np.arange(12))
    off = ~np.eye(12, dtype=bool)
    assert np.allclose(S[off], expected[off])
    assert np.isclose(f[0], 0.0)  # producto que tienen todos (columna 0): no aporta similitud


def test_amplification_rho_zero_is_count_and_rho_raises_weights():
    X = _X(seed=3, n_users=60, n_items=25)
    u = np.arange(60)
    common = dict(similarity="cosine", neighbors=10, allow_zero=False, fallback="popularity", shrink=0.0)
    a = UserNeighborhood(weighting="similarity", amplification=0.0, **common).fit(X)
    b = UserNeighborhood(weighting="count", **common).fit(X)
    assert np.array_equal(a.recommend(u, 10, X), b.recommend(u, 10, X))
    S = UserNeighborhood(weighting="similarity", **common).fit(X).neighbours(u)
    S2 = UserNeighborhood(weighting="similarity", amplification=2.0, **common).fit(X).neighbours(u)
    assert np.allclose(S2, S**2)


def test_corrected_original_fixes_f02_f03():
    """F03: sin solapamiento no hay vecinos (no 'todos'); F02: nadie se queda sin recomendaciones."""
    from graphinsight.models.neighborhood import graph_knn

    # U1 no comparte nada (F03); U2 ⊂ U3, así que el único vecino de U2 no aporta nada nuevo... salvo U3
    D = np.array(
        [
            [1, 0, 0, 0, 0],  # U1
            [0, 1, 1, 0, 0],  # U2
            [0, 1, 1, 1, 0],  # U3
            [0, 0, 0, 1, 1],
        ],
        dtype=np.float32,
    )
    X = sp.csr_matrix(D)
    m = graph_knn(neighbors=2, shrink=0.0, iuf=False).fit(X)
    W = m.neighbours(np.arange(4))
    assert W[0].sum() == 0  # F03 corregido: U1 no tiene vecinos
    recs = m.recommend(np.arange(4), 3, X)
    assert (recs[:, 0] >= 0).all()  # F02 corregido: todos reciben recomendaciones
    assert recs[0, 0] in (1, 2, 3)  # U1 recibe los populares (P2, P3, P4 tienen 2 usuarios), no P1
