"""Genera las configuraciones JSON de los experimentos (fuente única de verdad de las rejillas)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "configs"
ORIGINAL = {"similarity": "overlap", "neighbors": "max_ties", "weighting": "count", "allow_zero": True,
            "fallback": "none"}
KS = [20, 50, 100, 200]


def main_models(ds):
    big = ds == "ml-1m"
    lgcn_ckpt = {"param": "epochs", "values": list(range(25, (201 if big else 301), 25))}
    lgcn_fixed = {"dim": 64, "lr": 5e-3, "batch_size": 8192 if big else 4096}
    return [
        {"label": "Random", "model": "random"},
        {"label": "MostPop", "model": "mostpop"},
        {"label": "Original (repo)", "model": "user_neighborhood", "fixed": ORIGINAL},
        {"label": "UserKNN", "model": "user_neighborhood",
         "fixed": {"similarity": "cosine", "weighting": "similarity", "allow_zero": False, "fallback": "none"},
         "grid": {"neighbors": KS, "shrink": [0, 10]}},
        {"label": "ItemKNN", "model": "itemknn", "grid": {"k": [20, 50, 100, 200, 500], "shrink": [0, 10, 50]}},
        {"label": "P3alpha", "model": "p3alpha", "grid": {"alpha": [0.4, 0.7, 1.0, 1.3], "k": [50, 100, 200, 500]}},
        {"label": "RP3beta", "model": "rp3beta",
         "grid": {"alpha": [0.4, 0.7, 1.0], "beta": [0.2, 0.4, 0.6], "k": [50, 200, 500]}},
        {"label": "EASE", "model": "ease", "grid": {"reg": [10, 50, 100, 250, 500, 1000, 2000, 5000]}},
        {"label": "iALS", "model": "ials", "grid": {"factors": [64, 128], "reg": [0.1, 1.0, 10.0],
                                                    "alpha": [1.0, 5.0, 20.0]},
         "checkpoint": {"param": "iterations", "values": [5, 10, 15, 20]}},
        {"label": "MF-BPR (LightGCN K=0)", "model": "lightgcn", "fixed": {**lgcn_fixed, "layers": 0},
         "grid": {"reg": [1e-4, 1e-3]}, "checkpoint": lgcn_ckpt},
        {"label": "LightGCN", "model": "lightgcn", "fixed": lgcn_fixed,
         "grid": {"layers": [3] if big else [1, 2, 3], "reg": [1e-4] if big else [1e-4, 1e-3]},
         "checkpoint": lgcn_ckpt},
    ]


def ablation_models():
    """Del algoritmo original a UserKNN, un componente cada vez (acumulativo y 'leave-one-out')."""
    o = ORIGINAL
    return [
        {"label": "Original (repo)", "model": "user_neighborhood", "fixed": o},
        {"label": "A1 +fallback popularidad", "model": "user_neighborhood", "fixed": {**o, "fallback": "popularity"}},
        {"label": "A2 similitud Jaccard", "model": "user_neighborhood", "fixed": {**o, "similarity": "jaccard"}},
        {"label": "A3 similitud coseno", "model": "user_neighborhood", "fixed": {**o, "similarity": "cosine"}},
        {"label": "A4 top-k vecinos (overlap, count)", "model": "user_neighborhood",
         "fixed": {**o, "allow_zero": False}, "grid": {"neighbors": KS}},
        {"label": "A5 top-k + peso=similitud (overlap)", "model": "user_neighborhood",
         "fixed": {**o, "allow_zero": False, "weighting": "similarity"}, "grid": {"neighbors": KS}},
        {"label": "A6 top-k + coseno (count)", "model": "user_neighborhood",
         "fixed": {**o, "allow_zero": False, "similarity": "cosine"}, "grid": {"neighbors": KS}},
        {"label": "A7 UserKNN (coseno, top-k, peso)", "model": "user_neighborhood",
         "fixed": {**o, "allow_zero": False, "similarity": "cosine", "weighting": "similarity"},
         "grid": {"neighbors": KS}},
        {"label": "A8 UserKNN + fallback", "model": "user_neighborhood",
         "fixed": {**o, "allow_zero": False, "similarity": "cosine", "weighting": "similarity",
                   "fallback": "popularity"}, "grid": {"neighbors": KS}},
        {"label": "MostPop", "model": "mostpop"},
    ]


DATASETS = {"ml100k": ("ml-100k", "temporal_user_holdout"), "ml1m": ("ml-1m", "temporal_user_holdout"),
            "lastfm": ("lastfm-2k", "random_user_holdout")}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for short, (ds, proto) in DATASETS.items():
        base = {"dataset": ds, "protocol": proto, "test_frac": 0.2, "seed": 0, "ks": [5, 10, 20],
                "selection_metric": "ndcg@10", "test_seeds": [0, 1, 2], "reference_label": "Original (repo)"}
        (OUT / f"{short}.json").write_text(json.dumps({**base, "name": short, "models": main_models(ds)}, indent=1))
        (OUT / f"{short}_ablation.json").write_text(
            json.dumps({**base, "name": f"{short}_ablation", "models": ablation_models()}, indent=1))
    # robustez: corte temporal global (sin fuga temporal entre usuarios) en ML-1M
    gt = json.loads((OUT / "ml1m.json").read_text())
    gt.update(name="ml1m_global_temporal", protocol="global_temporal_split",
              models=[m for m in gt["models"] if m["model"] != "lightgcn"])
    (OUT / "ml1m_global_temporal.json").write_text(json.dumps(gt, indent=1))
    print(sorted(p.name for p in OUT.glob("*.json")))
