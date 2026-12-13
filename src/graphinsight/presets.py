"""Configuraciones listas para usar desde la CLI (`graphinsight recommend --algorithm ...`).

Los valores por defecto resumen la búsqueda de hiperparámetros en validación de los tres datasets
de docs/EXPERIMENTOS.md (results/*/best_params.json): para cada parámetro se toma el valor elegido
en la mayoría de los datasets y, en EASE (100 / 500 / 2000), la mediana. El mejor valor depende del
dataset, así que para datos nuevos conviene re-ajustarlos con experiments/run_benchmark.py.
"""

from typing import Any

PRESETS: dict[str, tuple[str, dict[str, Any]]] = {
    "mostpop": ("mostpop", {}),
    # cosine, shrink=10 en 3/3 datasets; k=50 en 2/3. El fallback solo afecta a usuarios sin candidatos.
    "userknn": (
        "user_neighborhood",
        {
            "similarity": "cosine",
            "neighbors": 50,
            "weighting": "similarity",
            "allow_zero": False,
            "fallback": "popularity",
            "shrink": 10,
        },
    ),
    # k=500 en 2/3 (ML-100K: 100); shrink=0 en 3/3
    "itemknn": ("itemknn", {"k": 500, "shrink": 0}),
    # alpha=0.4, beta=0.6 y k=500 en 2/3
    "rp3beta": ("rp3beta", {"alpha": 0.4, "beta": 0.6, "k": 500}),
    # GraphKNN (algoritmo original corregido, docs/GRAPHKNN.md). Elegido en validación
    # (results/*_correcciones/best_params.json): ML-100K y ML-1M -> k=50, shrink=50, sin IUF, ρ=2,5;
    # Last.fm -> k=100, shrink=50, IUF, ρ=2. Se toma el valor de la mayoría (2/3) en cada parámetro.
    "graphknn": (
        "user_neighborhood",
        {
            "similarity": "cosine",
            "neighbors": 50,
            "weighting": "similarity",
            "allow_zero": False,
            "fallback": "popularity",
            "shrink": 50,
            "iuf": False,
            "amplification": 2.5,
        },
    ),
    # lambda elegido: 500 (ML-100K), 2000 (ML-1M), 100 (Last.fm)
    "ease": ("ease", {"reg": 500.0}),
    # reg=10 en 3/3; factores=64, alpha=1 e iteraciones=10 en 2/3
    "ials": ("ials", {"factors": 64, "reg": 10.0, "alpha": 1.0, "iterations": 10}),
}
