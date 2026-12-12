"""Configuraciones listas para usar desde la CLI (`main.py --algorithm ...`).

Los valores por defecto proceden de la búsqueda de hiperparámetros en validación documentada en
docs/EXPERIMENTOS.md (results/*/best_params.json). Son puntos de partida razonables: para un dataset
nuevo conviene re-ajustarlos con experiments/run_benchmark.py.
"""
PRESETS = {
    "mostpop": ("mostpop", {}),
    "userknn": ("user_neighborhood", {"similarity": "cosine", "neighbors": 50, "weighting": "similarity",
                                      "allow_zero": False, "fallback": "popularity", "shrink": 0}),
    "itemknn": ("itemknn", {"k": 100, "shrink": 10}),
    "rp3beta": ("rp3beta", {"alpha": 0.7, "beta": 0.4, "k": 200}),
    "ease": ("ease", {"reg": 250.0}),
    "ials": ("ials", {"factors": 64, "reg": 1.0, "alpha": 5.0, "iterations": 15}),
}
