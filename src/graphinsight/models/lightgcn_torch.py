"""LightGCN con PyTorch (dependencia opcional: extra ``dl`` de pyproject.toml).

Misma formulación que ``graph.LightGCN`` (NumPy/SciPy), para que la comparación mida solo el efecto de
la biblioteca:

- grafo bipartito normalizado Â = D^-1/2 A D^-1/2 y E_final = (1/(K+1)) Σ_{k=0..K} Â^k E0
  (He et al., SIGIR 2020, arXiv:2002.02126);
- pérdida BPR media + 0,5·reg·(‖e_u‖² + ‖e_i‖² + ‖e_j‖²)/B sobre los embeddings iniciales del lote
  (Rendle et al., UAI 2009, arXiv:1205.2618);
- Adam (β1 = 0,9, β2 = 0,999, ε = 1e-8), inicialización N(0, 0,1²) y el mismo muestreo de negativos
  por rechazo, con el generador de NumPy.

Lo que cambia es el cálculo: el producto disperso Â·E usa los núcleos de PyTorch (multihilo en CPU,
o GPU si ``device='cuda'``) y el gradiente lo calcula autograd en lugar de la derivación manual.
La equivalencia con la versión NumPy (propagación, pérdida, gradiente y trayectoria de entrenamiento)
se comprueba en tests/test_lightgcn_torch.py.

Optimizaciones (``fast=True``, por defecto; no cambian el resultado, ver results/lightgcn_speed.csv):
- Â es simétrica, así que el gradiente de Â·E es Â·G. Con autograd estándar, PyTorch calcula Âᵀ·G y
  transpone la matriz CSR en cada paso (incluye una ordenación); una ``autograd.Function`` propia
  reutiliza Â. Es lo mismo que hace la derivación manual de la versión NumPy.
- ``index_select`` en lugar de indexación avanzada: su gradiente se acumula con ``index_add_`` en lugar de
  ``index_put_(accumulate=True)``, que en CPU ordena los índices.
Con ``fast=False`` se usa autograd estándar (para medir el efecto de las optimizaciones).

El módulo se puede importar sin PyTorch; ``fit`` lo requiere.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from .base import Callback, Checkpoints, Recommender
from .graph import LightGCN

Tensor = Any  # torch.Tensor; PyTorch es opcional y no se importa al cargar el módulo


def _torch() -> Any:
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depende del entorno
        raise ImportError("LightGCN (PyTorch) requiere PyTorch: pip install -e '.[dl]'") from e
    return torch


class LightGCNTorch(Recommender):
    name = "lightgcn_torch"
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
        threads: int | None = None,
        device: str = "cpu",
        fast: bool = True,
    ) -> None:
        super().__init__(
            dim=dim,
            layers=layers,
            lr=lr,
            reg=reg,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            threads=threads,
            device=device,
            fast=fast,
        )

    # ------------------------------------------------------------------ grafo
    def _adjacency(self, X: sp.csr_matrix) -> Tensor:
        torch = _torch()
        A = LightGCN.normalized_adjacency(X).tocsr()
        A.sort_indices()
        with warnings.catch_warnings():  # aviso de PyTorch: "Sparse CSR tensor support is in beta state"
            warnings.simplefilter("ignore", UserWarning)
            return torch.sparse_csr_tensor(
                torch.from_numpy(A.indptr.astype(np.int64)),
                torch.from_numpy(A.indices.astype(np.int64)),
                torch.from_numpy(A.data.astype(np.float32)),
                size=A.shape,
                device=self.params["device"],
                check_invariants=True,
            )

    def _spmm(self, E: Tensor) -> Tensor:
        if not self.params.get("fast", True):
            return self.A @ E
        if not hasattr(self, "_sym"):
            torch = _torch()
            A = self.A

            class SymSpMM(torch.autograd.Function):  # type: ignore[name-defined]  # torch se importa al entrenar
                """y = Â·E con Â simétrica: ∂L/∂E = Âᵀ·G = Â·G (sin transponer Â)."""

                @staticmethod
                def forward(ctx: Any, E: Tensor) -> Tensor:
                    return A @ E

                @staticmethod
                def backward(ctx: Any, G: Tensor) -> Tensor:
                    return A @ G

            self._sym = SymSpMM
        return self._sym.apply(E)

    def propagate(self, E0: Tensor) -> Tensor:
        out, cur = E0, E0
        for _ in range(self.params["layers"]):
            cur = self._spmm(cur)
            out = out + cur
        return out / (self.params["layers"] + 1)

    def loss(self, E0: Tensor, u: Tensor, i: Tensor, j: Tensor) -> Tensor:
        torch = _torch()
        nu = self.n_users
        E = self.propagate(E0)
        rows = (lambda M, t: M.index_select(0, t)) if self.params.get("fast", True) else (lambda M, t: M[t])
        x = (rows(E, u) * (rows(E, nu + i) - rows(E, nu + j))).sum(1)
        B = u.shape[0]
        reg = self.params["reg"]
        l2 = rows(E0, u).pow(2).sum() + rows(E0, nu + i).pow(2).sum() + rows(E0, nu + j).pow(2).sum()
        return torch.nn.functional.softplus(-x).mean() + 0.5 * reg * l2 / B

    # ------------------------------------------------------------------ entrenamiento
    def fit(
        self,
        X: sp.csr_matrix,
        checkpoints: Checkpoints = None,
        callback: Callback = None,
        init: np.ndarray | None = None,
    ) -> LightGCNTorch:
        torch = _torch()
        p = self.params
        if p["threads"]:
            torch.set_num_threads(int(p["threads"]))
        X = sp.csr_matrix(X)
        self.n_users, self.n_items = X.shape
        self.A = self._adjacency(X)
        self.__dict__.pop("_sym", None)  # la función de autograd captura Â: se recrea en cada fit
        rng = np.random.default_rng(p["seed"])
        n = self.n_users + self.n_items
        E0_np = rng.normal(0.0, 0.1, (n, p["dim"])).astype(np.float32) if init is None else init
        E0 = torch.nn.Parameter(torch.from_numpy(np.array(E0_np, dtype=np.float32)).to(p["device"]))
        opt = torch.optim.Adam([E0], lr=p["lr"], betas=(0.9, 0.999), eps=1e-8)
        coo = X.tocoo()
        pu, pi = coo.row.astype(np.int64), coo.col.astype(np.int64)
        # mismo muestreo de negativos que la versión NumPy (reutiliza su implementación)
        self.pos_keys = np.sort(pu * self.n_items + pi)
        sampler = LightGCN.__new__(LightGCN)
        sampler.n_items, sampler.pos_keys = self.n_items, self.pos_keys
        dev = p["device"]
        self.history = []
        checkpoints = set(checkpoints or [])
        for epoch in range(1, p["epochs"] + 1):
            perm = rng.permutation(len(pu))
            tot = 0.0
            for s in range(0, len(perm), p["batch_size"]):
                b = perm[s : s + p["batch_size"]]
                u, i = pu[b], pi[b]
                j = sampler._sample_negatives(u, rng)
                opt.zero_grad(set_to_none=True)
                loss = self.loss(
                    E0, torch.from_numpy(u).to(dev), torch.from_numpy(i).to(dev), torch.from_numpy(j).to(dev)
                )
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(b)
            self.history.append({"epoch": epoch, "bpr_loss": tot / len(perm)})
            if epoch in checkpoints and callback is not None:
                self._finalize(E0)
                self.history[-1]["valid"] = callback(self, epoch)
        self._finalize(E0)
        return self

    def _finalize(self, E0: Tensor) -> None:
        torch = _torch()
        with torch.no_grad():
            E = self.propagate(E0).cpu().numpy()
            self.E0 = E0.detach().cpu().numpy()
        self.U, self.V = E[: self.n_users], E[self.n_users :]

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.U[users] @ self.V.T
