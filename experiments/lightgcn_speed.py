"""Tiempo de entrenamiento de LightGCN: NumPy/SciPy frente a PyTorch (1 y N hilos de CPU).

Mide segundos por época sobre el train completo de cada dataset, con los hiperparámetros elegidos en
validación en el benchmark (results/<ds>/best_params.json). Ejecutar con la máquina sin otra carga.
Si torch_geometric está instalado, mide también un paso de entrenamiento (propagación + BPR + gradiente)
con su LightGCN, que propaga con paso de mensajes sobre la lista de aristas en lugar de CSR.

    python experiments/lightgcn_speed.py --epochs 3 --threads 1 4
Salidas: results/lightgcn_speed.csv (por época) y results/lightgcn_step.csv (por paso)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from graphinsight.data import load_dataset  # noqa: E402
from graphinsight.evaluation import prepare  # noqa: E402
from graphinsight.models import LightGCN, LightGCNTorch  # noqa: E402

DATASETS = {
    "ml100k": ("ml-100k", "temporal_user_holdout"),
    "ml1m": ("ml-1m", "temporal_user_holdout"),
    "lastfm": ("lastfm-2k", "random_user_holdout"),
}


def per_epoch(model, X, epochs):
    t = time.perf_counter()
    model.fit(X)
    return (time.perf_counter() - t) / epochs


def step_times(X, params, threads, reps=10):
    """ms por paso de entrenamiento (un lote) para cada motor, con los mismos índices u, i, j."""
    import torch

    nu, ni = X.shape
    rng = np.random.default_rng(0)
    B = params["batch_size"]
    u, i, j = rng.integers(0, nu, B), rng.integers(0, ni, B), rng.integers(0, ni, B)
    E0 = rng.normal(0, 0.1, (nu + ni, params["dim"])).astype(np.float32)
    rows = []
    mn = LightGCN(**params)
    mn.n_users, mn.n_items = nu, ni
    mn.A = LightGCN.normalized_adjacency(X)
    t = time.perf_counter()
    for _ in range(reps):
        mn.loss_and_grad(E0, u, i, j)
    rows.append({"engine": "numpy/scipy", "threads": 1, "ms_per_step": 1000 * (time.perf_counter() - t) / reps})
    ut, it, jt = (torch.from_numpy(a) for a in (u, i, j))
    try:
        from torch_geometric.nn.models import LightGCN as PyG

        coo = X.tocoo()
        ei = torch.tensor(np.vstack([np.r_[coo.row, coo.col + nu], np.r_[coo.col + nu, coo.row]]), dtype=torch.long)
    except ImportError:
        PyG = None
    for th in threads:
        torch.set_num_threads(th)
        for fast in (False, True):
            mt = LightGCNTorch(threads=th, fast=fast, **params)
            mt.n_users, mt.n_items = nu, ni
            mt.A = mt._adjacency(X)
            E = torch.nn.Parameter(torch.from_numpy(E0.copy()))
            mt.loss(E, ut, it, jt).backward()  # calentamiento (primera llamada)
            t = time.perf_counter()
            for _ in range(reps):
                E.grad = None
                mt.loss(E, ut, it, jt).backward()
            rows.append(
                {
                    "engine": f"pytorch {torch.__version__} ({'optimizado' if fast else 'autograd estándar'})",
                    "threads": th,
                    "ms_per_step": 1000 * (time.perf_counter() - t) / reps,
                }
            )
        if PyG is not None:
            import torch_geometric

            g = PyG(num_nodes=nu + ni, embedding_dim=params["dim"], num_layers=params["layers"])
            with torch.no_grad():
                g.embedding.weight.copy_(torch.from_numpy(E0))
            for rep in range(reps + 1):  # la primera iteración es de calentamiento
                if rep == 1:
                    t = time.perf_counter()
                g.zero_grad(set_to_none=True)
                Ef = g.get_embedding(ei)
                x = (Ef[ut] * (Ef[nu + it] - Ef[nu + jt])).sum(1)
                # BPR sin el término L2 (su coste es despreciable frente a la propagación)
                (torch.nn.functional.softplus(-x).mean()).backward()
            rows.append(
                {
                    "engine": f"torch_geometric {torch_geometric.__version__} (aristas)",
                    "threads": th,
                    "ms_per_step": 1000 * (time.perf_counter() - t) / reps,
                }
            )
    return rows


def main(epochs, threads, out):
    import torch

    rows, steps = [], []
    for short, (ds, proto) in DATASETS.items():
        P = prepare(load_dataset(ds), proto, 0.2, 0)
        best = json.loads((ROOT / "results" / short / "best_params.json").read_text())["LightGCN"]
        params = {k: best[k] for k in ("dim", "layers", "lr", "reg", "batch_size")}
        base = {
            "dataset": short,
            "n_users": P.X_train.shape[0],
            "n_items": P.X_train.shape[1],
            "nnz": int(P.X_train.nnz),
            **params,
            "epochs_timed": epochs,
        }
        for r in step_times(P.X_train, params, threads):
            steps.append({**base, **r})
            print(steps[-1], flush=True)
        s = per_epoch(LightGCN(epochs=epochs, **params), P.X_train, epochs)
        rows.append({**base, "engine": "numpy/scipy", "threads": 1, "sec_per_epoch": s})
        print(rows[-1], flush=True)
        for th in threads:
            for fast in (False, True):
                s = per_epoch(LightGCNTorch(epochs=epochs, threads=th, fast=fast, **params), P.X_train, epochs)
                rows.append(
                    {
                        **base,
                        "engine": f"pytorch {torch.__version__} ({'optimizado' if fast else 'autograd estándar'})",
                        "threads": th,
                        "sec_per_epoch": s,
                    }
                )
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    ref = df[df.engine == "numpy/scipy"].set_index("dataset")["sec_per_epoch"]
    df["speedup_vs_numpy"] = df.apply(lambda r: ref[r.dataset] / r.sec_per_epoch, axis=1)
    df.to_csv(out, index=False)
    print(df[["dataset", "engine", "threads", "sec_per_epoch", "speedup_vs_numpy"]].to_string(index=False))
    st = pd.DataFrame(steps)
    ref = st[st.engine == "numpy/scipy"].set_index("dataset")["ms_per_step"]
    st["speedup_vs_numpy"] = st.apply(lambda r: ref[r.dataset] / r.ms_per_step, axis=1)
    st.to_csv(Path(out).with_name("lightgcn_step.csv"), index=False)
    print(st[["dataset", "engine", "threads", "ms_per_step", "speedup_vs_numpy"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    ap.add_argument("--out", default=str(ROOT / "results" / "lightgcn_speed.csv"))
    a = ap.parse_args()
    main(a.epochs, a.threads, a.out)
