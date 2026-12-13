"""Genera las configuraciones JSON de los experimentos (fuente única de verdad de las rejillas)."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "configs"
ORIGINAL = {
    "similarity": "overlap",
    "neighbors": "max_ties",
    "weighting": "count",
    "allow_zero": True,
    "fallback": "none",
}
KS = [20, 50, 100, 200]


def main_models(ds):
    big = ds == "ml-1m"
    lgcn_ckpt = {"param": "epochs", "values": list(range(25, (201 if big else 301), 25))}
    lgcn_fixed = {"dim": 64, "lr": 5e-3, "batch_size": 8192 if big else 4096}
    return [
        {"label": "Random", "model": "random"},
        {"label": "MostPop", "model": "mostpop"},
        {"label": "Original (repo)", "model": "user_neighborhood", "fixed": ORIGINAL},
        {
            "label": "UserKNN",
            "model": "user_neighborhood",
            "fixed": {"similarity": "cosine", "weighting": "similarity", "allow_zero": False, "fallback": "none"},
            "grid": {"neighbors": KS, "shrink": [0, 10]},
        },
        {"label": "ItemKNN", "model": "itemknn", "grid": {"k": [20, 50, 100, 200, 500], "shrink": [0, 10, 50]}},
        {"label": "P3alpha", "model": "p3alpha", "grid": {"alpha": [0.4, 0.7, 1.0, 1.3], "k": [50, 100, 200, 500]}},
        {
            "label": "RP3beta",
            "model": "rp3beta",
            "grid": {"alpha": [0.4, 0.7, 1.0], "beta": [0.2, 0.4, 0.6], "k": [50, 200, 500]},
        },
        {"label": "EASE", "model": "ease", "grid": {"reg": [10, 50, 100, 250, 500, 1000, 2000, 5000]}},
        {
            "label": "iALS",
            "model": "ials",
            "grid": {"factors": [64, 128], "reg": [0.1, 1.0, 10.0], "alpha": [1.0, 5.0, 20.0]},
            "checkpoint": {"param": "iterations", "values": [5, 10, 15, 20]},
        },
        {
            "label": "MF-BPR (LightGCN K=0)",
            "model": "lightgcn",
            "fixed": {**lgcn_fixed, "layers": 0},
            "grid": {"reg": [1e-4, 1e-3]},
            "checkpoint": lgcn_ckpt,
        },
        {
            "label": "LightGCN",
            "model": "lightgcn",
            "fixed": lgcn_fixed,
            "grid": {"layers": [3] if big else [1, 2, 3], "reg": [1e-4] if big else [1e-4, 1e-3]},
            "checkpoint": lgcn_ckpt,
        },
    ]


def ablation_models():
    """Del algoritmo original a UserKNN, un componente cada vez (acumulativo y 'leave-one-out')."""
    o = ORIGINAL
    return [
        {"label": "Original (repo)", "model": "user_neighborhood", "fixed": o},
        {"label": "A1 +fallback popularidad", "model": "user_neighborhood", "fixed": {**o, "fallback": "popularity"}},
        {"label": "A2 similitud Jaccard", "model": "user_neighborhood", "fixed": {**o, "similarity": "jaccard"}},
        {"label": "A3 similitud coseno", "model": "user_neighborhood", "fixed": {**o, "similarity": "cosine"}},
        {
            "label": "A4 top-k vecinos (overlap, count)",
            "model": "user_neighborhood",
            "fixed": {**o, "allow_zero": False},
            "grid": {"neighbors": KS},
        },
        {
            "label": "A5 top-k + peso=similitud (overlap)",
            "model": "user_neighborhood",
            "fixed": {**o, "allow_zero": False, "weighting": "similarity"},
            "grid": {"neighbors": KS},
        },
        {
            "label": "A6 top-k + coseno (count)",
            "model": "user_neighborhood",
            "fixed": {**o, "allow_zero": False, "similarity": "cosine"},
            "grid": {"neighbors": KS},
        },
        {
            "label": "A7 UserKNN (coseno, top-k, peso)",
            "model": "user_neighborhood",
            "fixed": {**o, "allow_zero": False, "similarity": "cosine", "weighting": "similarity"},
            "grid": {"neighbors": KS},
        },
        {
            "label": "A8 UserKNN + fallback",
            "model": "user_neighborhood",
            "fixed": {
                **o,
                "allow_zero": False,
                "similarity": "cosine",
                "weighting": "similarity",
                "fallback": "popularity",
            },
            "grid": {"neighbors": KS},
        },
        {"label": "MostPop", "model": "mostpop"},
    ]


KS2 = [20, 50, 100, 200, 400]
SHRINK = [0, 10, 50]
RHO = [1.5, 2.0, 2.5]  # Breese et al. (1998, §2.2.3): valor típico 2,5


def corrections_models():
    """Correcciones del algoritmo original, una a una y acumuladas (docs/GRAPHKNN.md)."""
    o = ORIGINAL
    c1 = {**o, "allow_zero": False, "fallback": "popularity"}
    c2 = {**c1, "similarity": "cosine"}
    return [
        {"label": "Original (repo)", "model": "user_neighborhood", "fixed": o},
        {"label": "C1 +sin vecinos sin evidencia +respaldo popularidad", "model": "user_neighborhood", "fixed": c1},
        {"label": "C2 +coseno con shrink", "model": "user_neighborhood", "fixed": c2, "grid": {"shrink": SHRINK}},
        {
            "label": "C3 +k vecinos",
            "model": "user_neighborhood",
            "fixed": c2,
            "grid": {"neighbors": KS2, "shrink": SHRINK},
        },
        {
            "label": "C4 +peso=similitud",
            "model": "user_neighborhood",
            "fixed": {**c2, "weighting": "similarity"},
            "grid": {"neighbors": KS2, "shrink": SHRINK},
        },
        {
            "label": "C5 +IUF",
            "model": "user_neighborhood",
            "fixed": {**c2, "weighting": "similarity", "iuf": True},
            "grid": {"neighbors": KS2, "shrink": SHRINK},
        },
        {
            "label": "C6 +amplificacion",
            "model": "user_neighborhood",
            "fixed": {**c2, "weighting": "similarity", "iuf": True},
            "grid": {"neighbors": KS2, "shrink": SHRINK, "amplification": RHO},
        },
        corrected_spec(),
        {"label": "MostPop", "model": "mostpop"},
    ]


def corrected_spec():
    """GraphKNN: la rejilla contiene todas las variantes C2–C6, para que la validación elija la
    combinación de correcciones: vecindario de empatados o k vecinos, IUF sí/no, y ρ = 0 (cada vecino
    vale 1, como en el original), ρ = 1 (peso = similitud) o ρ > 1 (amplificación)."""
    return {
        "label": "GraphKNN",
        "model": "user_neighborhood",
        "fixed": {"similarity": "cosine", "weighting": "similarity", "allow_zero": False, "fallback": "popularity"},
        "grid": {
            "neighbors": ["max_ties"] + KS2,
            "shrink": SHRINK,
            "iuf": [False, True],
            "amplification": [0.0, 1.0] + RHO,
        },
    }


def v2_models(short, ds, with_numpy_lightgcn=True, epochs=None):
    """Re-comparación (ronda 2): todos los modelos + GraphKNN + LightGCN en PyTorch.

    - Los modelos baratos se re-ejecutan (y deben reproducir la ronda 1: son deterministas o con semilla).
    - GraphKNN se reutiliza de <short>_correcciones (misma rejilla y mismo split).
    - LightGCN y MF-BPR en NumPy se reutilizan de la ronda 1 (cientos de segundos por entrenamiento).
    - LightGCN (PyTorch): rejilla más amplia que la de NumPy, posible por la velocidad: capas 1–3,
      reg 1e-4/1e-3 y hasta 600 épocas (400 en ML-1M), porque en la ronda 1 el óptimo de Last.fm quedó en el
      borde de la rejilla (300 épocas).
    - ``epochs``: puntos de control de épocas; por defecto 25, 50, … hasta 600 (400 en ML-1M).
    """
    big = ds == "ml-1m"
    base = [m for m in main_models(ds) if m["model"] != "lightgcn"]
    out = base[:4] + [{"label": "GraphKNN", "reuse_from": f"{short}_correcciones"}] + base[4:]
    if with_numpy_lightgcn:
        out += [{"label": "MF-BPR (LightGCN K=0)", "reuse_from": short}, {"label": "LightGCN", "reuse_from": short}]
    out.append(
        {
            "label": "LightGCN (PyTorch)",
            "model": "lightgcn_torch",
            # hilos: 2 en ML-1M y 1 en el resto, para ejecutar las cuatro corridas a la vez en 4 núcleos
            "fixed": {"dim": 64, "lr": 5e-3, "batch_size": 8192 if big else 4096, "threads": 2 if big else 1},
            "grid": {"layers": [1, 2, 3], "reg": [1e-4, 1e-3]},
            "checkpoint": {"param": "epochs", "values": epochs or list(range(25, (401 if big else 601), 25))},
        }
    )
    return out


DATASETS = {
    "ml100k": ("ml-100k", "temporal_user_holdout"),
    "ml1m": ("ml-1m", "temporal_user_holdout"),
    "lastfm": ("lastfm-2k", "random_user_holdout"),
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for short, (ds, proto) in DATASETS.items():
        base = {
            "dataset": ds,
            "protocol": proto,
            "test_frac": 0.2,
            "seed": 0,
            "ks": [5, 10, 20],
            "selection_metric": "ndcg@10",
            "test_seeds": [0, 1, 2],
            "reference_label": "Original (repo)",
        }
        (OUT / f"{short}.json").write_text(json.dumps({**base, "name": short, "models": main_models(ds)}, indent=1))
        (OUT / f"{short}_ablation.json").write_text(
            json.dumps({**base, "name": f"{short}_ablation", "models": ablation_models()}, indent=1)
        )
    # robustez: corte temporal global (sin fuga temporal entre usuarios) en ML-1M
    gt = json.loads((OUT / "ml1m.json").read_text())
    gt.update(
        name="ml1m_global_temporal",
        protocol="global_temporal_split",
        models=[m for m in gt["models"] if m["model"] != "lightgcn"],
    )
    (OUT / "ml1m_global_temporal.json").write_text(json.dumps(gt, indent=1))
    # correcciones del algoritmo original (ronda 2) en los cuatro escenarios
    for short, (ds, proto) in DATASETS.items():
        base = {
            "dataset": ds,
            "protocol": proto,
            "test_frac": 0.2,
            "seed": 0,
            "ks": [5, 10, 20],
            "selection_metric": "ndcg@10",
            "test_seeds": [0, 1, 2],
            "reference_label": "Original (repo)",
        }
        (OUT / f"{short}_correcciones.json").write_text(
            json.dumps({**base, "name": f"{short}_correcciones", "models": corrections_models()}, indent=1)
        )
    gtc = json.loads((OUT / "ml1m_correcciones.json").read_text())
    gtc.update(name="ml1m_global_temporal_correcciones", protocol="global_temporal_split")
    (OUT / "ml1m_global_temporal_correcciones.json").write_text(json.dumps(gtc, indent=1))
    # ronda 2: re-comparación completa
    for short, (ds, proto) in DATASETS.items():
        base = {
            "dataset": ds,
            "protocol": proto,
            "test_frac": 0.2,
            "seed": 0,
            "ks": [5, 10, 20],
            "selection_metric": "ndcg@10",
            "test_seeds": [0, 1, 2],
            "reference_label": "Original (repo)",
        }
        (OUT / f"{short}_v2.json").write_text(
            json.dumps({**base, "name": f"{short}_v2", "models": v2_models(short, ds)}, indent=1)
        )
    gt2 = json.loads((OUT / "ml1m_v2.json").read_text())
    gt2.update(
        name="ml1m_global_temporal_v2",
        protocol="global_temporal_split",
        models=v2_models("ml1m_global_temporal", "ml-1m", with_numpy_lightgcn=False),
    )
    (OUT / "ml1m_global_temporal_v2_rejilla25.json").write_text(
        json.dumps({**gt2, "name": "ml1m_global_temporal_v2_rejilla25"}, indent=1)
    )
    # En la corrida anterior (results/ml1m_global_temporal_v2_rejilla25) la validación de LightGCN (PyTorch)
    # bajaba de forma monótona desde la época 25, el primer punto de control: el óptimo podía estar antes.
    # Se repite solo LightGCN (PyTorch) con puntos de control desde la época 5; el resto se reutiliza.
    gt2["models"] = [
        m
        if m["label"] == "LightGCN (PyTorch)"
        else {"label": m["label"], "reuse_from": "ml1m_global_temporal_v2_rejilla25"}
        for m in gt2["models"]
    ]
    gt2["models"] = [
        v2_models(
            "ml1m_global_temporal",
            "ml-1m",
            with_numpy_lightgcn=False,
            epochs=[5, 10, 15, 20] + list(range(25, 401, 25)),
        )[-1]
        if m["label"] == "LightGCN (PyTorch)"
        else m
        for m in gt2["models"]
    ]
    (OUT / "ml1m_global_temporal_v2.json").write_text(json.dumps(gt2, indent=1))
    print(sorted(p.name for p in OUT.glob("*.json")))
