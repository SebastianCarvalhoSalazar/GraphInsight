"""Puntuación y explicación de cada recomendación (columnas ``puntuacion_<n>`` y ``porque_<n>``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Interactions
from .models.base import CollaborativeScoreModel, ItemItemModel, Recommender

BATCH = 512


def score_details(model: Recommender, enc: Interactions, X: sp.csr_matrix, rec: pd.DataFrame) -> pd.DataFrame:
    """Columnas ``puntuacion_<n>`` y, en modelos producto–producto, ``porque_<n>`` para cada producto de ``rec``.

    - ``puntuacion``: la puntuación con la que el modelo ordenó el producto. Solo es comparable dentro del
      mismo modelo y los mismos datos (cada modelo tiene su escala; en EASE puede ser negativa). En los
      modelos con respaldo de popularidad (graphknn, userknn), 0 significa "sin evidencia colaborativa:
      entra por popularidad".
    - ``porque`` (EASE, ItemKNN, RP3beta): la puntuación es Σ_j aporte(j, i) sobre los productos j que el
      usuario ya tiene; se indica el producto j con mayor aporte y su parte del total de aportes positivos,
      p. ej. ``"Producto7 (62%)"``. ``"NA"`` si ningún aporte es positivo.

    ``rec`` es el DataFrame de recomendaciones (índice ``usuario``, columnas 0..k-1, ``"NA"`` = vacío).
    """
    cols = list(rec.columns)
    rows = enc.users.get_indexer(rec.index)
    items = np.stack([enc.items.get_indexer(rec[c].where(rec[c] != "NA", None)) for c in cols], 1)
    scores = np.full(items.shape, np.nan)
    explainable = isinstance(model, ItemItemModel)
    why = np.full(items.shape, "NA", dtype=object) if explainable else None
    M = model.item_item() if isinstance(model, ItemItemModel) else None
    score_fn = model.collaborative_score if isinstance(model, CollaborativeScoreModel) else model.score
    for s in range(0, len(rows), BATCH):
        b = slice(s, s + BATCH)
        S = np.asarray(score_fn(rows[b]), dtype=np.float64)
        ok = items[b] >= 0
        scores[b][ok] = np.take_along_axis(S, np.where(ok, items[b], 0), 1)[ok]
        if why is None or M is None:
            continue
        for r, u in enumerate(rows[b]):
            seen = X.indices[X.indptr[u] : X.indptr[u + 1]]
            for c in np.where(ok[r])[0]:
                i = items[b][r, c]
                contrib = np.asarray(M[seen, i].toarray()).ravel() if sp.issparse(M) else M[seen, i]
                pos = contrib[contrib > 0]
                if len(pos):
                    j = seen[int(np.argmax(contrib))]
                    why[b][r, c] = f"{enc.items[j]} ({100 * contrib.max() / pos.sum():.0f}%)"
    vals = np.round(scores, 6).astype(object)
    whole = ~np.isnan(scores) & (scores == np.round(scores))
    vals[whole] = scores[whole].astype(np.int64)  # conteos (original): 3 en lugar de 3.0
    out = pd.DataFrame(vals, index=rec.index, columns=[f"puntuacion_{c}" for c in cols])
    if why is not None:
        out = out.join(pd.DataFrame(why, index=rec.index, columns=[f"porque_{c}" for c in cols]))
    return out.where(out.notna(), "NA")
