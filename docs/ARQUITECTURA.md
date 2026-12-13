# Arquitectura: estado actual y arquitectura objetivo

## 1. Estado actual (tras la reorganización 0.3)

```
GraphInsight/
├── pyproject.toml     # paquete, extras (gui, dl, dev), comando `graphinsight`, configuración de ruff y mypy
├── src/graphinsight/
│   ├── cli.py         # `graphinsight recommend --input ... --algorithm ...` (por defecto ease) y `graphinsight gui`
│   ├── service.py     # fachada: recommend(df, ...) y run_pipeline(entrada, salida, ...)
│   ├── algorithms.py  # registro de algoritmos (Strategy): original, presets y GraphKNN
│   ├── explain.py     # columnas puntuacion_<n> y porque_<n>
│   ├── io.py          # lectura y validación de CSV, escritura de resultados
│   ├── ui/desktop.py  # GUI PySimpleGUI (opcional, extra gui)
│   ├── data.py        # loaders (formato repo, MovieLens, Last.fm), k-core, codificación → CSR
│   ├── splits.py      # holdout temporal por usuario, corte temporal global, holdout aleatorio
│   ├── metrics.py     # P/R/NDCG/MAP/HR/MRR@K, cobertura, Gini, novedad, ARP, cola larga, ILD, serendipity
│   ├── evaluation.py  # Evaluator (ranking completo), prepare() train/valid/test
│   ├── presets.py     # configuraciones listas para la CLI
│   └── models/        # Random, MostPop, UserNeighborhood (original, UserKNN, GraphKNN), ItemKNN,
│                      # P3alpha, RP3beta, EASE, iALS, LightGCN (NumPy) y LightGCN (PyTorch, opcional)
├── experiments/       # descarga verificada, configs, benchmark, robustez, escalabilidad, figuras,
│                      # reproducción de hallazgos, verificación de bibliografía
├── data/sample/       # dataset de ejemplo y su salida con el algoritmo original
├── legacy/            # RSystem.py archivado como referencia; no se importa ni se prueba
├── tests/             # equivalencia con el original, CLI, servicio, E/S, GUI, métricas, splits, gradientes
├── results/           # evidencia experimental versionada (CSV/JSON/NPZ)
└── docs/              # auditoría, estado del arte, datasets, experimentos, arquitectura, roadmap
```

Principios aplicados:
- El núcleo (`graphinsight`) no depende de la GUI: `ui/desktop.py` importa PySimpleGUI solo al abrirse.
- Todos los modelos comparten la interfaz `fit(X) / score(users) / recommend(users, k, X_seen)`.
- Los experimentos se declaran en JSON (`experiments/configs`) y escriben resultados con entorno,
  semillas y commit (`environment.json`).
- Dependencias mínimas: numpy, scipy y pandas (networkx solo en las pruebas, como oráculo). matplotlib se usa solo para las figuras;
  PySimpleGUI es opcional.
  PyTorch (extra `dl`) solo hace falta para `lightgcn_torch`; se importa de forma diferida,
  así que el resto del paquete funciona sin él (`docs/DECISION_LIGHTGCN.md`).
- Salida explicable: `Recommendations.csv` lleva la puntuación de cada producto (`puntuacion_<n>`) y,
  en los modelos producto–producto (EASE, ItemKNN, RP3beta), el producto visto que más aporta a cada
  recomendación (`porque_<n>`). Los modelos que la ofrecen exponen `item_item()`.

## 2. Arquitectura objetivo

Se diferencia entre lo necesario para un **MVP productivo** y las capacidades **posteriores**. El
criterio para avanzar de etapa es la evidencia: una capacidad entra cuando una métrica offline u
online justifica su coste.

```mermaid
flowchart LR
  subgraph Ingesta
    A[Eventos usuario-ítem<br/>CSV / tabla / stream] --> B[Validación de esquema<br/>y deduplicación]
    B --> C[(Interacciones versionadas<br/>snapshot + hash)]
  end
  subgraph Entrenamiento batch
    C --> D[Split temporal + evaluación offline<br/>graphinsight.evaluation]
    C --> E[Entrenamiento<br/>EASE / RP3β / iALS]
    D -->|gate de calidad| F[(Registro de modelos<br/>artefacto + métricas + config)]
    E --> F
  end
  subgraph Serving
    F --> G[Matriz ítem-ítem top-k<br/>o embeddings + índice ANN]
    G --> H[API de recomendación<br/>top-N por usuario]
    I[(Caché de top-N<br/>precalculado)] --> H
    G --> I
    H --> J[Reglas de negocio<br/>filtros, diversidad, fallback]
  end
  subgraph Observabilidad
    H --> K[Logs de exposición y clics]
    K --> L[Monitorización: latencia, cobertura,<br/>popularidad, drift de datos]
    L -->|re-entrenar| E
  end
```

### 2.1 MVP productivo

| Componente | Decisión | Justificación (evidencia) |
|---|---|---|
| Modelo | **Un modelo ítem-ítem** (EASE si el catálogo tiene ≲ 10⁴ ítems; RP3β o ItemKNN si es mayor) con **MostPop** como *fallback* | Son los mejores o están estadísticamente empatados con el mejor en ML-100K, ML-1M y el corte temporal global; en Last.fm los supera LightGCN por 0,018–0,025 de NDCG@10. Entrenan en segundos (`docs/EXPERIMENTOS.md`). EASE escala como O(|I|³): ver `results/scalability/items.csv`. Análisis completo: `docs/DECISION_MODELO_POR_DEFECTO.md` |
| Entrenamiento | Batch diario o semanal sobre un snapshot versionado | El coste de entrenamiento se mide en segundos o minutos a esta escala |
| Artefacto | Matriz ítem-ítem dispersa top-k (`scipy.sparse.save_npz`) + vocabularios + `config.json` + métricas | Reproducible y auditable; servir es una multiplicación dispersa |
| Serving | Top-N precalculado por usuario (tabla o caché clave-valor) y recálculo bajo demanda para usuarios con eventos nuevos (`x_u · B`, sin re-entrenar) | Los modelos ítem-ítem incorporan historia nueva sin re-entrenar el modelo |
| Usuarios nuevos | Popularidad (global o por segmento) hasta tener ≥ 1 interacción | CF no puede puntuar sin historia (`results/*/cold_start.csv`) |
| Ítems nuevos | Fuera del alcance de CF puro: regla de exposición o modelo híbrido (fase 3) | Hasta 148 interacciones de test con ítems nuevos se excluyen por este motivo (`split_info.json`) |
| Calidad | Gate offline: NDCG@10 y Recall@20 en un split temporal ≥ al modelo en producción, con Wilcoxon p < 0,05 | Protocolo ya implementado en `experiments/run_benchmark.py` |
| Reproducibilidad | Hash del snapshot de datos, commit, semillas y versiones en cada artefacto | `environment.json` ya registra commit y versiones |
| Monitorización | Latencia p50/p95, % de usuarios con fallback, cobertura@10, ARP@10 y distribución de eventos por día | Métricas ya definidas en `src/graphinsight/metrics.py` |

### 2.2 Etapas posteriores (solo con evidencia)

1. **Escala de usuarios (> 10⁵).** El vecindario usuario-usuario es O(|U|²): se descarta. Los modelos
   ítem-ítem escalan con |I|. Con embeddings (iALS), el top-k se sirve con índices ANN como HNSW
   (arXiv:1603.09320) o FAISS (arXiv:1702.08734).
2. **Escala de ítems (> 5·10⁴).** EASE denso deja de ser viable. Alternativas: RP3β o ItemKNN con
   similitud dispersa calculada por bloques, o iALS.
3. **Entrenamiento incremental.** Para modelos ítem-ítem, actualizar los conteos de co-ocurrencia
   (`XᵀX`) de forma incremental y re-normalizar. Para iALS, re-resolver solo los vectores de usuarios
   con eventos nuevos (un paso ALS es exacto por usuario).
4. **Candidatos + re-ranking** (Covington et al., doi:10.1145/2959100.2959190). Cuando existan features
   contextuales (precio, stock, temporada), un re-ranker sobre los top-200 candidatos del modelo
   ítem-ítem. Opcionalmente, re-ranking de popularidad o diversidad (Abdollahpouri et al.,
   arXiv:1901.07555).
5. **Grafos heterogéneos e híbridos** (KGAT, arXiv:1905.07854). Solo si se incorporan atributos de ítem
   y el cold-start de ítem es un problema de negocio medido.
6. **GNN (LightGCN).** Re-evaluar con los datos reales. En nuestros experimentos ganó con
   significancia solo en Last.fm, el dataset más disperso (+0,018 de NDCG@10 sobre EASE), y quedó
   quinto en ML-100K y ML-1M, con un coste de entrenamiento entre 145 y 680 veces el de EASE.
7. **Versionado de datos y experimentos.** Con varios modelos y datasets, adoptar un registro de
   experimentos y modelos. El formato actual (JSON/CSV por ejecución) es compatible con migrarlo.

### 2.3 Lo que *no* se recomienda

- Mantener el algoritmo original como modelo por defecto en producción: está por debajo de MostPop en
  ML-100K y ML-1M, y muy por debajo de cualquier vecindario top-k en los tres datasets
  (`docs/EXPERIMENTOS.md`). Se conserva por compatibilidad y como referencia.
- Construir un grafo NetworkX para el cálculo: el grafo es conceptual; las operaciones eficientes son
  matrices dispersas (|V| y |E| altos hacen que los objetos Python por nodo sean el cuello de botella,
  como mostró F10).
- Introducir un framework de deep learning solo para LightGCN: la implementación en NumPy basta para
  experimentar, y la evidencia no justifica llevarlo a producción.
