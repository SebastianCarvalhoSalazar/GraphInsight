"""Análisis de robustez sobre los mejores hiperparámetros de run_benchmark.py.

    python experiments/robustness.py --name ml1m

1. sparsity.csv   : NDCG@10/Recall@20 en test al submuestrear train (10 %..100 % de las
                    interacciones de cada usuario, mínimo 1; semilla 0).
2. cold_start.csv : NDCG@10 por tramo de actividad del usuario en train (de per_user.npz).
3. long_tail.csv  : Recall@20 restringido a ítems de cola (fuera del 20 % más popular) y
                    serendipity@10 frente a MostPop.
4. ties.json      : diagnóstico de empates en la frontera del top-10 y tamaño del vecindario del
                    algoritmo original frente a alternativas.
"""

from __future__ import annotations

import os

# 1 hilo de BLAS por proceso: tiempos comparables entre modelos y ejecuciones en paralelo sin sobresuscripción
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]

from graphinsight.data import load_dataset  # noqa: E402
from graphinsight.evaluation import Evaluator, prepare  # noqa: E402
from graphinsight.metrics import ranking_metrics, serendipity  # noqa: E402
from graphinsight.models import build  # noqa: E402

SPARSITY_MODELS = ["MostPop", "Original (repo)", "UserKNN", "ItemKNN", "RP3beta", "EASE", "iALS"]
BUCKETS = [(1, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 10**9)]


def subsample(X: sp.csr_matrix, frac: float, seed=0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(X.shape[0]):
        idx = X.indices[X.indptr[u] : X.indptr[u + 1]]
        if len(idx) == 0:
            continue
        keep = rng.choice(idx, size=max(1, int(np.ceil(frac * len(idx)))), replace=False)
        rows += [u] * len(keep)
        cols += keep.tolist()
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=X.shape)


def main(name):
    res = ROOT / "results" / name
    cfg = json.loads((res / "config.json").read_text())
    best = json.loads((res / "best_params.json").read_text())
    spec = {m["label"]: m["model"] for m in cfg["models"]}
    df = load_dataset(cfg["dataset"])
    P = prepare(df, cfg["protocol"], cfg.get("test_frac", 0.2), cfg.get("seed", 0))

    # 1. sparsity --------------------------------------------------------------------------------
    rows = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        Xf = subsample(P.X_train, frac)
        ev = Evaluator(Xf, P.X_test)
        for label in SPARSITY_MODELS:
            if label not in best:
                continue
            params = dict(best[label])
            m = build(spec[label], **params).fit(Xf)
            r = ev.evaluate(m)["metrics"]
            rows.append(
                {
                    "train_fraction": frac,
                    "train_interactions": int(Xf.nnz),
                    "model": label,
                    "ndcg@10": r["ndcg@10"],
                    "recall@20": r["recall@20"],
                    "coverage@10": r["coverage@10"],
                    "users_without_recs": r["users_without_recs"],
                }
            )
            print(f"sparsity {frac:.2f} {label:<18} ndcg@10={r['ndcg@10']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(res / "sparsity.csv", index=False)

    # 2. cold-start por actividad -----------------------------------------------------------------
    pu = np.load(res / "per_user.npz")
    ts = pu["train_size"]
    rows = []
    for lo, hi in BUCKETS:
        mask = (ts >= lo) & (ts <= hi)
        if not mask.any():
            continue
        for label in pu.files:
            if label in ("users", "train_size"):
                continue
            rows.append(
                {
                    "bucket": f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}",
                    "users": int(mask.sum()),
                    "model": label,
                    "ndcg@10": float(pu[label][mask].mean()),
                }
            )
    pd.DataFrame(rows).to_csv(res / "cold_start.csv", index=False)

    # 3. cola larga y serendipity -------------------------------------------------------------------
    recs = np.load(res / "recs.npz")
    users = recs["users"]
    pop = np.asarray(P.X_train.sum(0)).ravel()
    head = set(np.argsort(-pop, kind="stable")[: int(0.2 * len(pop))].tolist())
    truth = [set(P.X_test.indices[P.X_test.indptr[u] : P.X_test.indptr[u + 1]].tolist()) for u in users]
    tail_truth = [t - head for t in truth]
    has_tail = np.array([len(t) > 0 for t in tail_truth])
    rows = []
    for label in recs.files:
        if label == "users":
            continue
        R = recs[label]
        mt = ranking_metrics(R[has_tail], [t for t, h in zip(tail_truth, has_tail) if h], ks=(20,))
        ser = serendipity(R, truth, recs["MostPop"], k=10) if "MostPop" in recs.files else np.full(len(R), np.nan)
        rows.append(
            {
                "model": label,
                "tail_recall@20": float(mt["recall@20"].mean()),
                "users_with_tail_test_items": int(has_tail.sum()),
                "serendipity@10": float(ser.mean()),
            }
        )
    pd.DataFrame(rows).to_csv(res / "long_tail.csv", index=False)

    # 4. empates del algoritmo original ---------------------------------------------------------------
    ties = {}
    ev = Evaluator(P.X_train, P.X_test)
    sample = ev.users[:: max(1, len(ev.users) // 1500)]
    for label in ["Original (repo)", "UserKNN", "EASE"]:
        if label not in best:
            continue
        m = build(spec[label], **best[label]).fit(P.X_train)
        S = m.score(sample).astype(float)
        S[P.X_train[sample].nonzero()] = -np.inf
        srt = -np.sort(-S, 1)
        s10, s11 = srt[:, 9], srt[:, 10]
        boundary_tie = np.isfinite(s10) & (s10 == s11)
        tied_at_boundary = np.array([(row == v).sum() if np.isfinite(v) else 0 for row, v in zip(S, s10)])
        d = {
            "users_sampled": int(len(sample)),
            "boundary_tie_share": float(boundary_tie.mean()),
            "median_candidates_tied_with_10th": float(np.median(tied_at_boundary)),
            "share_users_fewer_than_10_candidates": float(np.mean(~np.isfinite(s10))),
        }
        if label == "Original (repo)":
            W = m.neighbours(sample)
            nb = (W > 0).sum(1)
            d.update(
                {
                    "neighbourhood_size_median": float(np.median(nb)),
                    "neighbourhood_size_max": int(nb.max()),
                    "share_single_neighbour": float(np.mean(nb == 1)),
                }
            )
        ties[label] = d
        print(label, d, flush=True)
    (res / "ties.json").write_text(json.dumps(ties, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    main(ap.parse_args().name)
