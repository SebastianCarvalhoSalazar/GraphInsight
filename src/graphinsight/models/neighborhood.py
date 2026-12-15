"""Modelos de vecindario.

``UserNeighborhood`` generaliza el algoritmo original del repositorio (hoy en legacy/RSystem.py) de forma que
cada decisión de diseño es un parámetro independiente; así puede reproducirse exactamente el
algoritmo original y medir la contribución de cada componente (ablation study):

=================  ==============================  ==========================================
parámetro          algoritmo original (RSystem)    alternativas
=================  ==============================  ==========================================
similarity         'overlap' = |N(u)∩N(v)|/|P|     'jaccard', 'cosine' (+ shrink)
neighbors          'max_ties' (todos los empatados  entero k (k vecinos más similares)
                   en la similitud máxima)
weighting          'count' (cada vecino vale 1)    'similarity' (peso = similitud)
allow_zero         True (si max=0, todos vecinos)  False (sin evidencia, sin vecinos)
fallback           'none' (usuario omitido)        'popularity' (completa con populares)
iuf                False                           True: cada producto compartido pesa
                                                   log(|U|/|N(i)|) en la similitud (inverse user
                                                   frequency; Breese, Heckerman & Kadie, UAI 1998,
                                                   arXiv:1301.7363, §2.2.2)
amplification      1 (sin efecto)                  ρ > 1: peso = similitud^ρ (case amplification;
                                                   Breese et al. 1998, §2.2.3)
=================  ==============================  ==========================================

Equivalencia con el original: score(u, i) = nº de vecinos de u (empatados en el máximo de
|N(u)∩N(v)|) que consumieron i, restringido a i ∉ N(u). Dividir por |P| es una constante que no
cambia el ranking, por eso 'overlap' usa el conteo directamente. La equivalencia se verifica en
``tests/test_equivalence.py`` contra la implementación original basada en NetworkX.

``graph_knn`` (GraphKNN) es el algoritmo original con sus defectos corregidos (hallazgos F02–F05 y
F17 de docs/AUDITORIA.md): ver docs/GRAPHKNN.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .base import Recommender, keep_topk_per_row


class UserNeighborhood(Recommender):
    name = "user_neighborhood"

    def __init__(
        self,
        similarity: str = "overlap",
        neighbors: str | int = "max_ties",
        weighting: str = "count",
        allow_zero: bool = True,
        fallback: str = "none",
        shrink: float = 0.0,
        iuf: bool = False,
        amplification: float = 1.0,
    ) -> None:
        super().__init__(
            similarity=similarity,
            neighbors=neighbors,
            weighting=weighting,
            allow_zero=allow_zero,
            fallback=fallback,
            shrink=shrink,
            iuf=iuf,
            amplification=amplification,
        )

    def fit(self, X: sp.csr_matrix) -> UserNeighborhood:
        self.X = sp.csr_matrix(X, dtype=np.float32)
        self.XT = sp.csr_matrix(self.X.T)
        self.deg = np.asarray(self.X.sum(1)).ravel()
        pop = np.asarray(self.X.sum(0)).ravel()
        self.pop = pop / max(pop.max(), 1.0)
        if self.params.get("iuf"):
            if self.params["similarity"] == "jaccard":
                raise ValueError("iuf solo está definido para similarity='overlap' o 'cosine'")
            # voto transformado x_ui·f_i con f_i = log(|U|/|N(i)|) (Breese et al. 1998, §2.2.2)
            f = np.log(self.X.shape[0] / np.maximum(pop, 1.0))
            f[pop == 0] = 0.0
            self.Xs = sp.csr_matrix(self.X.multiply(f[None, :].astype(np.float32)))
        else:
            self.Xs = self.X
        self.XsT = sp.csr_matrix(self.Xs.T)
        self.norm2 = np.asarray(self.Xs.multiply(self.Xs).sum(1)).ravel().astype(np.float64)  # ||x_u||²
        return self

    def similarity(self, users: np.ndarray) -> np.ndarray:
        p = self.params
        C = (self.Xs[users] @ self.XsT).toarray().astype(np.float64)  # |N(u) ∩ N(v)| (ponderado si iuf)
        if p["similarity"] == "jaccard":
            union = self.deg[users][:, None] + self.deg[None, :] - C
            C = np.divide(C, union, out=np.zeros_like(C), where=union > 0)
        elif p["similarity"] == "cosine":
            den = np.sqrt(self.norm2[users][:, None] * self.norm2[None, :]) + p["shrink"]
            C = np.divide(C, den, out=np.zeros_like(C), where=den > 0)
        elif p["similarity"] != "overlap":
            raise ValueError(p["similarity"])
        C[np.arange(len(users)), users] = -np.inf  # un usuario no es vecino de sí mismo
        return C

    def neighbours(self, users: np.ndarray) -> np.ndarray:
        """Matriz de pesos W (lote × usuarios) que define el vecindario de cada usuario."""
        p = self.params
        S = self.similarity(users)
        if p["neighbors"] == "max_ties":
            m = S.max(1, keepdims=True)
            mask = m == S
            if not p["allow_zero"]:
                mask &= m > 0
        else:
            k = min(int(p["neighbors"]), S.shape[1])  # no más vecinos que usuarios
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            mask = np.zeros_like(S, dtype=bool)
            np.put_along_axis(mask, idx, True, 1)
            mask &= np.isfinite(S)
            if not p["allow_zero"]:
                mask &= S > 0
        if p["weighting"] == "count":
            return mask.astype(np.float64)
        rho = float(p.get("amplification", 1.0))
        return np.where(mask, np.power(np.maximum(S, 0.0), rho) if rho != 1.0 else S, 0.0)

    def collaborative_score(self, users: np.ndarray) -> np.ndarray:
        """Puntuación colaborativa W·X (0 = ningún vecino tiene el ítem), sin el relleno de popularidad."""
        W = self.neighbours(np.asarray(users))
        return np.asarray(self.XT @ W.T).T  # (lote × ítems) = W · X

    def score(self, users: np.ndarray) -> np.ndarray:
        users = np.asarray(users)
        scores = self.collaborative_score(users)
        if self.params["fallback"] == "popularity":
            # completa con ítems populares sin alterar el orden de los ítems con evidencia colaborativa
            scale = np.abs(scores).max(1, keepdims=True)
            scale[scale == 0] = 1.0
            return scores + 1e-6 * scale * self.pop[None, :]
        scores[scores <= 0] = -np.inf  # sin evidencia: no recomendable (comportamiento original)
        return scores


class ItemKNN(Recommender):
    """Item-based CF (Sarwar et al., WWW 2001; Deshpande & Karypis, TOIS 2004) con coseno + shrink."""

    name = "itemknn"

    def __init__(self, k: int = 100, shrink: float = 10.0) -> None:
        super().__init__(k=k, shrink=shrink)

    def fit(self, X: sp.csr_matrix) -> ItemKNN:
        X = sp.csr_matrix(X, dtype=np.float32)
        self.X = X
        d = np.asarray(X.sum(0)).ravel()
        C = (X.T @ X).toarray()
        S = C / (np.sqrt(np.outer(d, d)) + self.params["shrink"] + 1e-12)
        np.fill_diagonal(S, 0.0)
        # para cada ítem objetivo (columna) se conservan sus k ítems más similares
        self.S = sp.csr_matrix(keep_topk_per_row(S.T, int(self.params["k"])).T)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.X[users] @ self.S).toarray()

    def item_item(self) -> sp.csr_matrix:
        """Pesos S[j, i]: aporte del ítem j (ya consumido) a la puntuación del ítem i."""
        return self.S


def original_repo_algorithm() -> UserNeighborhood:
    """Configuración que reproduce el algoritmo original (legacy/RSystem.py)."""
    return UserNeighborhood("overlap", "max_ties", "count", allow_zero=True, fallback="none")


def graph_knn(**overrides: Any) -> UserNeighborhood:
    """GraphKNN: el algoritmo original con sus defectos corregidos (docs/GRAPHKNN.md).

    Mantiene la idea original (vecindario de usuarios en el grafo bipartito; cada vecino vota por los
    productos que tiene y el usuario no) y corrige: similitud sin normalizar (F04) -> coseno con shrink
    e IUF; vecindario de todos los empatados (F05, F17) -> k vecinos; vecinos sin evidencia (F03) -> no;
    votos iguales -> peso = similitud^ρ; usuarios omitidos (F02) -> respaldo de popularidad.
    Los valores por defecto son los de src/graphinsight/presets.py (preset 'graphknn').
    """
    from ..presets import PRESETS

    return UserNeighborhood(**{**PRESETS["graphknn"][1], **overrides})
