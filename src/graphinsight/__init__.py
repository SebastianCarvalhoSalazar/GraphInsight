"""GraphInsight: recomendación top-N sobre el grafo bipartito cliente–producto.

API pública::

    from graphinsight import read_interactions, recommend, write_result

    df = read_interactions("data/sample/dataset.csv")     # columnas source (cliente) y target (producto)
    result = recommend(df, algorithm="ease", k=10)        # RecommendationResult
    write_result(result, "output")                        # Recommendations.csv (+ SimilarUsers.csv)

El núcleo (datos, particiones, modelos, métricas y evaluación) no depende de ninguna interfaz gráfica.
"""

from .algorithms import RecommendationResult, available_algorithms
from .io import read_interactions, validate_interactions, write_result
from .service import DEFAULT_ALGORITHM, PipelineReport, recommend, run_pipeline

__version__ = "0.3.0"

__all__ = [
    "DEFAULT_ALGORITHM",
    "PipelineReport",
    "RecommendationResult",
    "__version__",
    "available_algorithms",
    "read_interactions",
    "recommend",
    "run_pipeline",
    "validate_interactions",
    "write_result",
]
