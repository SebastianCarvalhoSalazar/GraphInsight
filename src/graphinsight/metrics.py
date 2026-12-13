"""Métricas de ranking top-K y métricas "más allá de la precisión".

Convenciones (evaluación sobre el ranking completo del catálogo, sin muestreo de negativos;
véase Krichene & Rendle, KDD 2020, doi:10.1145/3394486.3403226):

- ``recs``: matriz (n_usuarios × K_max) de índices de ítems; -1 = posición vacía.
- ``truth``: lista de conjuntos (ítems relevantes en test por usuario).
- Relevancia binaria.

Definiciones por usuario (R = ítems relevantes, rel_j = 1 si el ítem en la posición j es relevante):
    Precision@K = hits@K / K
    Recall@K    = hits@K / |R|
    HitRate@K   = 1[hits@K > 0]
    NDCG@K      = Σ_j rel_j / log2(j+1)  /  Σ_{j<=min(|R|,K)} 1 / log2(j+1)
    MAP@K       = Σ_j Precision@j · rel_j / min(|R|, K)
    MRR@K       = 1 / rango del primer acierto (0 si no hay acierto en el top-K)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def ranking_metrics(
    recs: np.ndarray, truth: list[set[int]], ks: tuple[int, ...] = (5, 10, 20)
) -> dict[str, np.ndarray]:
    """Devuelve un diccionario métrica -> vector por usuario (para tests de significancia)."""
    n, kmax = recs.shape
    hits = np.zeros((n, kmax), dtype=bool)
    for r, (row, t) in enumerate(zip(recs, truth, strict=True)):
        if t:
            hits[r] = [x in t for x in row]
    nrel = np.array([len(t) for t in truth], dtype=float)
    disc = 1.0 / np.log2(np.arange(2, kmax + 2))
    out = {}
    for k in ks:
        h = hits[:, :k]
        nh = h.sum(1)
        out[f"precision@{k}"] = nh / k
        out[f"recall@{k}"] = np.divide(nh, nrel, out=np.zeros(n), where=nrel > 0)
        out[f"hit_rate@{k}"] = (nh > 0).astype(float)
        dcg = (h * disc[:k]).sum(1)
        idcg = np.array([disc[: int(min(m, k))].sum() for m in nrel])
        out[f"ndcg@{k}"] = np.divide(dcg, idcg, out=np.zeros(n), where=idcg > 0)
        prec_at_j = np.cumsum(h, 1) / np.arange(1, k + 1)
        denom = np.minimum(nrel, k)
        out[f"map@{k}"] = np.divide((prec_at_j * h).sum(1), denom, out=np.zeros(n), where=denom > 0)
        first = np.where(h.any(1), h.argmax(1) + 1, 0)
        out[f"mrr@{k}"] = np.divide(1.0, first, out=np.zeros(n), where=first > 0)
    return out


def beyond_accuracy(
    recs: np.ndarray,
    X_train: sp.csr_matrix,
    k: int = 10,
    head_frac: float = 0.2,
    item_norm: sp.csr_matrix | None = None,
) -> dict[str, float]:
    """Cobertura, concentración (Gini), novedad, popularidad media, cola larga y diversidad intra-lista.

    - coverage@K: fracción del catálogo que aparece en algún top-K.
    - gini@K: desigualdad de exposición entre ítems (0 = uniforme, 1 = un único ítem).
    - novelty@K: media de -log2(pop_i / n_usuarios) (Zhou et al., PNAS 2010, arXiv:0808.2670).
    - arp@K: popularidad media (nº de usuarios en train) de los ítems recomendados.
    - long_tail_share@K: fracción de recomendaciones fuera del 20 % de ítems más populares.
    - ild@K: 1 - similitud coseno media entre pares de ítems de cada lista (sobre vectores de train).
    """
    R = recs[:, :k]
    n_users, n_items = X_train.shape
    pop = np.asarray(X_train.sum(0)).ravel()
    valid = R >= 0
    flat = R[valid]
    if flat.size == 0:
        return {f"{m}@{k}": float("nan") for m in ("coverage", "gini", "novelty", "arp", "long_tail_share", "ild")}
    counts = np.bincount(flat, minlength=n_items).astype(float)
    sc = np.sort(counts)
    cum = np.cumsum(sc)
    gini = (n_items + 1 - 2 * (cum / cum[-1]).sum()) / n_items
    head = set(np.argsort(-pop, kind="stable")[: max(1, int(head_frac * n_items))])
    p = np.clip(pop[flat] / n_users, 1.0 / n_users, None)
    # diversidad intra-lista
    if item_norm is None:
        col_norm = np.sqrt(np.asarray(X_train.multiply(X_train).sum(0)).ravel())
        item_norm = sp.csr_matrix(X_train.multiply(1.0 / np.maximum(col_norm, 1e-12)).T)
    ild = []
    for row in R:
        it = row[row >= 0]
        if len(it) < 2:
            continue
        V = item_norm[it]
        G = (V @ V.T).toarray()
        m = len(it)
        ild.append(1.0 - (G.sum() - np.trace(G)) / (m * (m - 1)))
    return {
        f"coverage@{k}": float((counts > 0).sum() / n_items),
        f"gini@{k}": float(gini),
        f"novelty@{k}": float(np.mean(-np.log2(p))),
        f"arp@{k}": float(pop[flat].mean()),
        f"long_tail_share@{k}": float(np.mean([x not in head for x in flat])),
        f"ild@{k}": float(np.mean(ild)) if ild else float("nan"),
        f"empty_slots@{k}": float(1 - valid.mean()),
    }


def serendipity(recs: np.ndarray, truth: list[set], baseline_recs: np.ndarray, k: int = 10) -> np.ndarray:
    """Aciertos "inesperados": relevantes y no recomendados por un modelo primitivo (popularidad).

    Definición operacional de Ge, Delgado-Battenfeld & Jannach (RecSys 2010, doi:10.1145/1864708.1864761):
    serendipity@K = |{i ∈ top-K : i relevante ∧ i ∉ top-K_baseline}| / K.
    """
    out = np.zeros(len(recs))
    for r, (row, base, t) in enumerate(zip(recs[:, :k], baseline_recs[:, :k], truth, strict=True)):
        b = set(base.tolist())
        out[r] = sum((x in t) and (x not in b) for x in row if x >= 0) / k
    return out
