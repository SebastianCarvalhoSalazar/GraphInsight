"""LightGCN en PyTorch == LightGCN en NumPy (misma formulación; solo cambia la biblioteca).

Se omite si PyTorch no está instalado (dependencia opcional: extra dl).
"""

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from graphinsight.models import LightGCN, LightGCNTorch  # noqa: E402


def _data(seed=0, n_users=40, n_items=30, density=0.15):
    rng = np.random.default_rng(seed)
    D = (rng.random((n_users, n_items)) < density).astype(np.float32)
    D[np.arange(n_users), rng.integers(0, n_items, n_users)] = 1  # todo usuario con ≥ 1 interacción
    return sp.csr_matrix(D)  # se construye denso y se convierte al final: sin SparseEfficiencyWarning


def _pair(layers=2, fast=True, **kw):
    X = _data()
    params = dict(dim=8, layers=layers, lr=1e-2, reg=1e-3, batch_size=64, seed=3, **kw)
    return X, LightGCN(**params), LightGCNTorch(fast=fast, **params)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("layers", [0, 1, 3])
def test_propagation_loss_and_gradient_match_numpy(layers, fast):
    X, mn, mt = _pair(layers, fast=fast)
    mn.n_users, mn.n_items = X.shape
    mn.A = LightGCN.normalized_adjacency(X)
    mt.n_users, mt.n_items = X.shape
    mt.A = mt._adjacency(X)
    mt.__dict__.pop("_sym", None)
    rng = np.random.default_rng(0)
    E0 = rng.normal(0, 0.1, (sum(X.shape), 8)).astype(np.float32)
    u = rng.integers(0, X.shape[0], 50)
    i = rng.integers(0, X.shape[1], 50)
    j = rng.integers(0, X.shape[1], 50)
    np.testing.assert_allclose(mt.propagate(torch.from_numpy(E0)).numpy(), mn.propagate(E0), rtol=1e-5, atol=1e-6)
    loss_n, grad_n = mn.loss_and_grad(E0, u, i, j)
    E0t = torch.from_numpy(E0.copy()).requires_grad_(True)
    loss_t = mt.loss(E0t, torch.from_numpy(u), torch.from_numpy(i), torch.from_numpy(j))
    loss_t.backward()
    assert abs(loss_t.item() - float(loss_n)) < 1e-5
    np.testing.assert_allclose(E0t.grad.numpy(), grad_n, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("fast", [True, False])
def test_training_trajectory_matches_numpy(fast):
    """Misma semilla -> misma inicialización, mismos lotes y negativos, Adam equivalente."""
    X, mn, mt = _pair(layers=2, fast=fast, epochs=3)
    mn.fit(X)
    mt.fit(X)
    np.testing.assert_allclose(mt.E0, mn.E0, rtol=1e-3, atol=1e-4)
    for hn, ht in zip(mn.history, mt.history, strict=True):
        assert abs(hn["bpr_loss"] - ht["bpr_loss"]) < 1e-4
    users = np.arange(X.shape[0])
    rn, rt = mn.recommend(users, 5, X), mt.recommend(users, 5, X)
    assert (rn == rt).mean() > 0.95  # empates numéricos de float32 pueden cambiar alguna posición


def test_checkpoints_and_callback():
    X, _, mt = _pair(layers=1, epochs=4)
    seen = []
    mt.fit(X, checkpoints=[2, 4], callback=lambda m, e: seen.append(e) or 0.0)
    assert seen == [2, 4]
    assert mt.U.shape == (X.shape[0], 8) and mt.V.shape == (X.shape[1], 8)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_propagation_matches_pytorch_geometric(layers):
    """Contraste con una implementación independiente y mantenida (torch_geometric.nn.models.LightGCN)."""
    pyg = pytest.importorskip("torch_geometric.nn.models")
    X = _data()
    nu, ni = X.shape
    coo = X.tocoo()
    edge_index = torch.tensor(np.vstack([np.r_[coo.row, coo.col + nu], np.r_[coo.col + nu, coo.row]]), dtype=torch.long)
    ref = pyg.LightGCN(num_nodes=nu + ni, embedding_dim=8, num_layers=layers)
    E0 = ref.embedding.weight.detach().clone()
    m = LightGCNTorch(dim=8, layers=layers)
    m.n_users, m.n_items = nu, ni
    m.A = m._adjacency(X)
    np.testing.assert_allclose(
        m.propagate(E0).numpy(), ref.get_embedding(edge_index).detach().numpy(), rtol=1e-5, atol=1e-6
    )
