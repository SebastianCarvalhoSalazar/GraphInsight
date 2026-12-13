"""Modelos basados en el grafo bipartito usuario-ítem.

- ``P3alpha``: paseo aleatorio de 3 pasos u→i→v→j con probabilidades de transición elevadas a α
  (Cooper et al., WWW 2014 Companion, doi:10.1145/2567948.2579244).
- ``RP3beta``: P3α re-ponderado dividiendo por la popularidad del ítem destino elevada a β
  (Paudel et al., ACM TiiS 2017, doi:10.1145/2955101).
- ``LightGCN``: propagación lineal normalizada E^(k+1) = D^-1/2 A D^-1/2 E^(k), combinación de
  capas con α_k = 1/(K+1) y pérdida BPR (He et al., SIGIR 2020, arXiv:2002.02126; Rendle et al.,
  UAI 2009, arXiv:1205.2618). Implementación en NumPy/SciPy sin dependencias de deep learning:
  como la propagación es lineal, E = S·E0 con S = Σ_k α_k Â^k simétrica, y el gradiente respecto a
  E0 es S·∂L/∂E (verificado con diferencias finitas en tests/test_models.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .base import Callback, Checkpoints, Recommender, keep_topk_per_row


def _row_normalize(M: sp.csr_matrix) -> sp.csr_matrix:
    d = np.asarray(M.sum(1)).ravel()
    return sp.diags(1.0 / np.maximum(d, 1e-12)) @ M


class RP3beta(Recommender):
    """Con beta=0 equivale a P3alpha."""

    name = "rp3beta"

    def __init__(self, alpha: float = 1.0, beta: float = 0.0, k: int = 200) -> None:
        super().__init__(alpha=alpha, beta=beta, k=k)

    def fit(self, X: sp.csr_matrix) -> RP3beta:
        X = sp.csr_matrix(X, dtype=np.float64)
        self.X = X
        Pui = _row_normalize(X)
        Piu = _row_normalize(sp.csr_matrix(X.T))
        a = self.params["alpha"]
        if a != 1.0:
            Pui = Pui.power(a)
            Piu = Piu.power(a)
        W = (Piu @ Pui).toarray()  # P(i → u → j)
        pop = np.asarray(X.sum(0)).ravel()
        b = self.params["beta"]
        if b:
            W = W / np.power(np.maximum(pop, 1.0), b)[None, :]
        np.fill_diagonal(W, 0.0)
        self.W = keep_topk_per_row(W, int(self.params["k"]))
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.X[users] @ self.W).toarray()

    def item_item(self) -> sp.csr_matrix:
        """Pesos W[j, i]: aporte del ítem j (ya consumido) a la puntuación del ítem i."""
        return self.W


class P3alpha(RP3beta):
    name = "p3alpha"

    def __init__(self, alpha: float = 1.0, k: int = 200) -> None:
        Recommender.__init__(self, alpha=alpha, beta=0.0, k=k)

    def get_params(self) -> dict[str, Any]:
        return {"alpha": self.params["alpha"], "k": self.params["k"]}


class LightGCN(Recommender):
    name = "lightgcn"
    stochastic = True

    def __init__(
        self,
        dim: int = 64,
        layers: int = 3,
        lr: float = 5e-3,
        reg: float = 1e-4,
        epochs: int = 100,
        batch_size: int = 4096,
        seed: int = 0,
    ) -> None:
        super().__init__(dim=dim, layers=layers, lr=lr, reg=reg, epochs=epochs, batch_size=batch_size, seed=seed)

    # ------------------------------------------------------------------ grafo
    @staticmethod
    def normalized_adjacency(X: sp.csr_matrix) -> sp.csr_matrix:
        A = sp.bmat([[None, X], [X.T, None]], format="csr").astype(np.float32)
        d = np.asarray(A.sum(1)).ravel()
        dinv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0).astype(np.float32)
        return sp.csr_matrix(sp.diags(dinv) @ A @ sp.diags(dinv))

    def propagate(self, E: np.ndarray) -> np.ndarray:
        """E_final = (1/(K+1)) Σ_{k=0..K} Â^k E  (operador lineal y simétrico)."""
        out = E.copy()
        cur = E
        for _ in range(self.params["layers"]):
            cur = self.A @ cur
            out += cur
        return out / (self.params["layers"] + 1)

    # ------------------------------------------------------------------ pérdida y gradiente
    def loss_and_grad(self, E0: np.ndarray, u: np.ndarray, i: np.ndarray, j: np.ndarray) -> tuple[float, np.ndarray]:
        nu = self.n_users
        E = self.propagate(E0)
        eu, ei, ej = E[u], E[nu + i], E[nu + j]
        x = np.sum(eu * (ei - ej), 1)
        B = len(u)
        reg = self.params["reg"]
        loss = (
            np.mean(np.logaddexp(0.0, -x))
            + 0.5 * reg * (np.sum(E0[u] ** 2) + np.sum(E0[nu + i] ** 2) + np.sum(E0[nu + j] ** 2)) / B
        )
        g = (-1.0 / (1.0 + np.exp(x)) / B)[:, None]  # dL/dx
        dE = np.zeros_like(E0)
        np.add.at(dE, u, g * (ei - ej))
        np.add.at(dE, nu + i, g * eu)
        np.add.at(dE, nu + j, -g * eu)
        dE0 = self.propagate(dE)  # S es simétrica: ∂L/∂E0 = Sᵀ ∂L/∂E = S ∂L/∂E
        np.add.at(dE0, u, reg * E0[u] / B)
        np.add.at(dE0, nu + i, reg * E0[nu + i] / B)
        np.add.at(dE0, nu + j, reg * E0[nu + j] / B)
        return loss, dE0

    def _sample_negatives(self, u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        j = rng.integers(0, self.n_items, len(u))
        keys = self.pos_keys  # claves (u·n_items + i) de positivos, ordenadas
        for _ in range(20):  # muestreo por rechazo de ítems no consumidos
            q = u.astype(np.int64) * self.n_items + j
            pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
            bad = keys[pos] == q  # equivalente exacto a np.isin(q, keys), sin re-ordenar en cada llamada
            if not bad.any():
                break
            j[bad] = rng.integers(0, self.n_items, bad.sum())
        return j

    def fit(self, X: sp.csr_matrix, checkpoints: Checkpoints = None, callback: Callback = None) -> LightGCN:
        p = self.params
        X = sp.csr_matrix(X)
        self.n_users, self.n_items = X.shape
        self.A = self.normalized_adjacency(X)
        rng = np.random.default_rng(p["seed"])
        n = self.n_users + self.n_items
        E0 = rng.normal(0.0, 0.1, (n, p["dim"])).astype(np.float32)
        coo = X.tocoo()
        pu, pi = coo.row.astype(np.int64), coo.col.astype(np.int64)
        self.pos_keys = np.sort(pu * self.n_items + pi)
        # Momentos de Adam (float32, como E0; NumPy conserva float32 al operar con escalares de Python).
        m: np.ndarray = np.zeros_like(E0)
        v: np.ndarray = np.zeros_like(E0)
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        self.history = []
        checkpoints = set(checkpoints or [])
        for epoch in range(1, p["epochs"] + 1):
            perm = rng.permutation(len(pu))
            tot = 0.0
            for s in range(0, len(perm), p["batch_size"]):
                b = perm[s : s + p["batch_size"]]
                u, i = pu[b], pi[b]
                j = self._sample_negatives(u, rng)
                loss, g = self.loss_and_grad(E0, u, i, j)
                t += 1
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                E0 -= p["lr"] * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
                tot += loss * len(b)
            self.history.append({"epoch": epoch, "bpr_loss": tot / len(perm)})
            if epoch in checkpoints and callback is not None:
                self._finalize(E0)
                self.history[-1]["valid"] = callback(self, epoch)
        self._finalize(E0)
        return self

    def _finalize(self, E0: np.ndarray) -> None:
        E = self.propagate(E0)
        self.E0 = E0
        self.U, self.V = E[: self.n_users], E[self.n_users :]

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.U[users] @ self.V.T
