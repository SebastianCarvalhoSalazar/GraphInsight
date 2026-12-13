"""Benchmark reproducible: selección de hiperparámetros en validación, evaluación en test.

    python experiments/run_benchmark.py --config experiments/configs/ml100k.json

Protocolo:
1. split train/test con el protocolo de la configuración; dentro de train, split train_sub/valid
   con el mismo protocolo (semilla+1).
2. Para cada modelo y cada combinación de la rejilla: fit(train_sub) -> métricas en valid.
   Los modelos iterativos (iALS, LightGCN) se evalúan en checkpoints de un único entrenamiento.
3. Mejor configuración según ``selection_metric`` -> fit(train) -> test. Los modelos estocásticos
   se repiten con ``test_seeds`` y se reporta media ± desviación estándar.
4. Test de Wilcoxon pareado por usuario (NDCG@10) frente al algoritmo original y frente al mejor
   modelo, con corrección de Holm.

Salidas en results/<nombre>/ : config.json, environment.json, split_info.json, tuning.csv,
test_summary.csv, significance.csv, per_user.npz, recs.npz, best_params.json

Reutilización: un modelo con ``"reuse_from": "<resultado previo>"`` no se re-entrena; se copian su
tuning, su resumen de test, sus métricas por usuario y sus recomendaciones del resultado previo. Solo
se permite si el split es idéntico (mismo split_info.json y mismos usuarios de test); si no, error.
"""

from __future__ import annotations

import os

# 1 hilo de BLAS por proceso: tiempos comparables entre modelos y ejecuciones en paralelo sin sobresuscripción
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.stats as st

ROOT = Path(__file__).resolve().parents[1]

from graphinsight.data import describe, load_dataset  # noqa: E402
from graphinsight.evaluation import Evaluator, prepare, timed_fit  # noqa: E402
from graphinsight.models import build  # noqa: E402


def environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": commit,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:  # dependencia opcional (LightGCN con PyTorch)
        import torch

        env["torch"] = torch.__version__
    except ImportError:
        pass
    return env


def load_reused(prev_name, label, info, users):
    """Resultados de `label` en results/<prev_name>, tras comprobar que el split es el mismo."""
    prev = ROOT / "results" / prev_name
    prev_info = json.loads((prev / "split_info.json").read_text())
    if json.dumps(prev_info, sort_keys=True, default=float) != json.dumps(info, sort_keys=True, default=float):
        raise ValueError(f"split distinto en {prev}: no se puede reutilizar {label}")
    pu = np.load(prev / "per_user.npz")
    if not np.array_equal(pu["users"], users):
        raise ValueError(f"usuarios de test distintos en {prev}: no se puede reutilizar {label}")
    S = pd.read_csv(prev / "test_summary.csv")
    row = S[S.label == label].iloc[0].to_dict()
    row["reused_from"] = prev_name
    T = pd.read_csv(prev / "tuning.csv")
    tuning = T[T.label == label].to_dict("records")
    best = json.loads((prev / "best_params.json").read_text())[label]
    return row, tuning, pu[label], np.load(prev / "recs.npz")[label], best


def grid_iter(grid: dict):
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


def tune(spec, P, ev, sel, log):
    rows = []
    fixed, grid = spec.get("fixed", {}), spec.get("grid", {})
    ckpt = spec.get("checkpoint")  # {"param": "epochs", "values": [...]}
    for g in grid_iter(grid) if grid else [{}]:
        params = {**fixed, **g}
        if ckpt:
            vals = ckpt["values"]
            params[ckpt["param"]] = max(vals)
            model = build(spec["model"], **params)
            found = {}

            def cb(m, step, found=found):
                r = ev.evaluate(m)["metrics"]
                found[step] = r
                return r[sel]

            fit_s = timed_fit(model, P.X_sub, checkpoints=vals, callback=cb)
            for step, r in found.items():
                rows.append(
                    {
                        "label": spec["label"],
                        "params": json.dumps({**params, ckpt["param"]: step}),
                        "fit_seconds_total": fit_s,
                        **r,
                    }
                )
        else:
            model = build(spec["model"], **params)
            fit_s = timed_fit(model, P.X_sub)
            r = ev.evaluate(model)["metrics"]
            rows.append({"label": spec["label"], "params": json.dumps(params), "fit_seconds_total": fit_s, **r})
        log(f"    {spec['label']:<22} {rows[-1]['params']:<90} {sel}={rows[-1][sel]:.4f}")
    return rows


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    out = ROOT / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "environment.json").write_text(json.dumps(environment(), indent=1))
    df = load_dataset(cfg["dataset"], **cfg.get("dataset_kwargs", {}))
    P = prepare(df, cfg["protocol"], cfg.get("test_frac", 0.2), cfg.get("seed", 0))
    info = {"dataset_stats": describe(df), **P.info}
    (out / "split_info.json").write_text(json.dumps(info, indent=1, default=float))
    log(f"[{cfg['name']}] {json.dumps(info, default=float)}")
    ks, sel = tuple(cfg.get("ks", [5, 10, 20])), cfg.get("selection_metric", "ndcg@10")
    ev_valid = Evaluator(P.X_sub, P.X_valid, ks)
    ev_test = Evaluator(P.X_train, P.X_test, ks)
    only = set(cfg.get("only", []))

    tuning, summary, per_user, recs, best_params = [], [], {}, {}, {}
    for spec in cfg["models"]:
        if only and spec["label"] not in only:
            continue
        if spec.get("reuse_from"):
            row, rows, pu_l, rec_l, bp = load_reused(spec["reuse_from"], spec["label"], info, ev_test.users)
            summary.append(row)
            tuning += rows
            per_user[spec["label"]] = pu_l
            recs[spec["label"]] = rec_l
            best_params[spec["label"]] = bp
            log(
                f"== {spec['label']} (reutilizado de results/{spec['reuse_from']}, split idéntico) "
                f"ndcg@10={row['ndcg@10']:.4f}"
            )
            continue
        log(f"== {spec['label']}")
        rows = tune(spec, P, ev_valid, sel, log)
        tuning += rows
        best = max(rows, key=lambda r: r[sel])
        params = json.loads(best["params"])
        best_params[spec["label"]] = params
        model_cls_stochastic = build(spec["model"], **params).stochastic
        seeds = cfg.get("test_seeds", [0, 1, 2]) if model_cls_stochastic else [None]
        runs = []
        for s in seeds:
            pr = dict(params) if s is None else {**params, "seed": s}
            model = build(spec["model"], **pr)
            fit_s = timed_fit(model, P.X_train)
            res = ev_test.evaluate(model)
            res["metrics"]["fit_seconds"] = fit_s
            runs.append(res)
        M = pd.DataFrame([r["metrics"] for r in runs])
        row = {
            "label": spec["label"],
            "model": spec["model"],
            "params": json.dumps(params),
            "n_seeds": len(runs),
            f"valid_{sel}": best[sel],
        }
        for c in M.columns:
            row[c] = M[c].mean()
            row[c + "_std"] = M[c].std(ddof=0) if len(runs) > 1 else 0.0
        summary.append(row)
        per_user[spec["label"]] = np.mean([r["per_user"]["ndcg@10"] for r in runs], 0)
        recs[spec["label"]] = runs[0]["recs"].astype(np.int32)
        log(
            f"   TEST {spec['label']}: ndcg@10={row['ndcg@10']:.4f}±{row['ndcg@10_std']:.4f} "
            f"recall@20={row['recall@20']:.4f} coverage@10={row['coverage@10']:.3f} fit={row['fit_seconds']:.2f}s"
        )

    S = pd.DataFrame(summary).sort_values("ndcg@10", ascending=False)
    S.to_csv(out / "test_summary.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "tuning.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(best_params, indent=1))
    np.savez_compressed(
        out / "per_user.npz", users=ev_test.users, train_size=ev_test.train_size, **{k: v for k, v in per_user.items()}
    )
    np.savez_compressed(out / "recs.npz", users=ev_test.users, **recs)

    # significancia: Wilcoxon pareado sobre NDCG@10 por usuario
    sig = []
    ref_labels = [cfg.get("reference_label", "Original (repo)"), S.iloc[0]["label"]]
    for ref in ref_labels:
        if ref not in per_user:
            continue
        others = [l for l in per_user if l != ref]
        pv, rows = [], []
        for l in others:
            a, b = per_user[l], per_user[ref]
            diff = a - b
            if np.allclose(diff, 0):
                p = 1.0
            else:
                p = st.wilcoxon(a, b, zero_method="wilcox").pvalue
            pv.append(p)
            rows.append(
                {
                    "reference": ref,
                    "model": l,
                    "mean_diff_ndcg@10": float(diff.mean()),
                    "wins": int((diff > 0).sum()),
                    "losses": int((diff < 0).sum()),
                    "p_value": float(p),
                }
            )
        for r, pa in zip(rows, holm(pv)):
            r["p_holm"] = float(pa)
        sig += rows
    pd.DataFrame(sig).to_csv(out / "significance.csv", index=False)
    log(
        S[
            [
                "label",
                "ndcg@10",
                "ndcg@10_std",
                "recall@20",
                "precision@10",
                "map@10",
                "mrr@10",
                "hit_rate@10",
                "coverage@10",
                "gini@10",
                "novelty@10",
                "arp@10",
                "fit_seconds",
            ]
        ].to_string(index=False)
    )
    logf.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
