"""Escalabilidad: tiempo de entrenamiento + recomendación top-10 para TODOS los usuarios y memoria pico.

Datos sintéticos con popularidad de ítems tipo Zipf (más realista que la uniforme del dataset del
repositorio). Un hilo de BLAS (OMP_NUM_THREADS=1) para comparar algoritmos, no hardware.

    OMP_NUM_THREADS=1 python experiments/scalability.py
Salida: results/scalability/{users.csv, items.csv, memory.csv}
"""

from __future__ import annotations

import os

# 1 hilo de BLAS por proceso: tiempos comparables entre modelos y ejecuciones en paralelo sin sobresuscripción
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import io
import os
import importlib.util
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from graphinsight.data import Interactions
from graphinsight.models import EASE, IALS, ItemKNN, MostPopular, RP3beta, UserNeighborhood, original_repo_algorithm

ROOT = Path(__file__).resolve().parents[1]
LEGACY_RSYSTEM = ROOT / "legacy" / "RSystem.py"

OUT = ROOT / "results" / "scalability"
TIME_LIMIT = 150.0  # s: si un tamaño supera este tiempo, no se prueban tamaños mayores


def synthetic(n_users, n_items, per_user=20, zipf=1.0, seed=0):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, n_items + 1) ** zipf
    p /= p.sum()
    sizes = np.maximum(1, rng.poisson(per_user, n_users))
    users = np.repeat(np.arange(n_users), sizes)
    items = rng.choice(n_items, size=len(users), p=p)
    return pd.DataFrame({"user": "U" + pd.Series(users).astype(str), "item": "P" + pd.Series(items).astype(str)})


def load_legacy_engine():
    """Motor NetworkX histórico, archivado en legacy/ (solo referencia: el paquete no lo usa).

    Se carga por ruta, como el código de commits anteriores en audit_findings.py.
    """
    spec = importlib.util.spec_from_file_location("legacy_rsystem", LEGACY_RSYSTEM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RecomendationSystem()


def run_original_networkx(df):
    rs = load_legacy_engine()
    d = df.rename(columns={"user": "source", "item": "target"})
    t = time.perf_counter()
    G = rs._buildGraph(d)
    fit = time.perf_counter() - t
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        rs._predict(d, G, engine="reference")
    return fit, time.perf_counter() - t


MODELS = {
    "Original (NetworkX, bucle)": None,
    "Original (vectorizado)": original_repo_algorithm,
    "UserKNN (k=50)": lambda: UserNeighborhood("cosine", 50, "similarity", allow_zero=False),
    "ItemKNN (k=100)": lambda: ItemKNN(100, 10),
    "RP3beta": lambda: RP3beta(0.7, 0.4, 200),
    "EASE": lambda: EASE(250),
    "iALS (64f, 10 it.)": lambda: IALS(64, 1.0, 5.0, 10),
    "MostPop": MostPopular,
}


def measure(label, df):
    if MODELS[label] is None:
        return run_original_networkx(df)
    enc = Interactions.from_frame(df)
    X = enc.matrix(df)
    m = MODELS[label]()
    t = time.perf_counter()
    m.fit(X)
    fit = time.perf_counter() - t
    t = time.perf_counter()
    m.recommend(np.arange(enc.n_users), 10, X)
    pred = time.perf_counter() - t
    return fit, pred


def sweep(sizes, fixed, axis):
    rows, stopped = [], set()
    for n in sizes:
        nu, ni = (n, fixed) if axis == "users" else (fixed, n)
        df = synthetic(nu, ni)
        for label in MODELS:
            if label in stopped:
                continue
            fit, pred = measure(label, df)
            rows.append(
                {
                    "model": label,
                    "users": nu,
                    "items": ni,
                    "interactions": len(df),
                    "fit_s": fit,
                    "recommend_s": pred,
                    "total_s": fit + pred,
                }
            )
            print(f"{axis}={n:>6} {label:<28} fit={fit:8.3f}s rec={pred:8.3f}s", flush=True)
            if fit + pred > TIME_LIMIT:
                stopped.add(label)
    return pd.DataFrame(rows)


def memory(n_users=8000, n_items=2000):
    df = synthetic(n_users, n_items)
    rows = []
    for label in MODELS:
        if MODELS[label] is None:
            continue
        tracemalloc.start()
        measure(label, df)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"model": label, "users": n_users, "items": n_items, "peak_mb": peak / 1e6})
        print(f"mem {label:<28} {peak / 1e6:9.1f} MB", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("threads:", os.environ.get("OMP_NUM_THREADS"))
    sweep([1000, 2000, 4000, 8000, 16000, 32000, 64000], 2000, "users").to_csv(OUT / "users.csv", index=False)
    sweep([500, 1000, 2000, 4000, 8000], 8000, "items").to_csv(OUT / "items.csv", index=False)
    memory().to_csv(OUT / "memory.csv", index=False)
