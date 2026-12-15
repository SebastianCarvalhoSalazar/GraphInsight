# Backlog priorizado y roadmap

Leyenda:
- **Impacto / valor**: A = alto, M = medio, B = bajo.
- **Esfuerzo**: S ≤ 1 día, M ≤ 1 semana, L > 1 semana.
- **Riesgo**: de implementación.
- **Estado**: ✅ hecho en esta auditoría (con su evidencia), ⏳ pendiente.

## 1. Correcciones críticas y problemas confirmados

| ID | Iniciativa | Evidencia | Impacto | Esfuerzo | Riesgo | Depende de | Prioridad | Criterio de aceptación / validación | Estado |
|---|---|---|---|---|---|---|---|---|---|
| C1 | Incluir el usuario en `Recommendations.csv` / `SimilarUsers.csv` | F01 | A | S | B | — | P0 | `tests/test_io.py::test_f01_write_result_keeps_user_column` | ✅ |
| C2 | Orden determinista de las recomendaciones | F06: 902/992 usuarios cambiaban de orden entre ejecuciones | A | S | B | — | P0 | `test_f06_deterministic_across_hash_seeds`; F06 no se reproduce sobre el código actual | ✅ |
| C3 | Error claro si una etiqueta es a la vez usuario y producto | F07 (AssertionError) | M | S | B | — | P0 | `test_f07_name_collision_is_a_clear_error` | ✅ |
| C4 | Cerrar la ventana o pulsar "Salir" no debe lanzar una excepción | F08 | M | S | B | — | P0 | F08 no se reproduce (`run()` devuelve 0) | ✅ |
| C5 | Validación de entrada con mensajes accionables (delimitador, columnas) | F09 | M | S | B | — | P0 | `test_f09_wrong_delimiter_message`, `test_bad_input_exit_code` | ✅ |
| C6 | Leer los IDs como texto (no fusionar `001` y `1`) | F15 | A | S | B | — | P0 | `test_f15_ids_with_leading_zeros_are_kept` | ✅ |
| C7 | Núcleo importable sin GUI + CLI headless | F11, F13 | A | S | B | — | P0 | `test_f11_core_works_without_gui`, `test_f13_recommend_headless` | ✅ |
| C8 | Construcción del grafo en O(|V|) y predicción vectorizada equivalente | F10 | A | S | B | — | P0 | `tests/test_equivalence.py` (resultados idénticos); exponentes empíricos medidos | ✅ |

## 2. Calidad y robustez

| ID | Iniciativa | Evidencia | Impacto | Esfuerzo | Riesgo | Depende de | Prioridad | Criterio de aceptación | Estado |
|---|---|---|---|---|---|---|---|---|---|
| Q1 | Suite de pruebas (equivalencia, métricas, splits, gradientes, regresiones) | F14 | A | M | B | — | P0 | 38 tests en verde (`pytest -q`) | ✅ |
| Q2 | Dependencias declaradas (hoy en `pyproject.toml`, con extras `gui`, `dl` y `dev`); README con instrucciones de ejecución | README original sin PySimpleGUI y con dependencias no usadas | M | S | B | — | P1 | Instalación limpia + `pytest` en un entorno nuevo | ✅ |
| Q3 | Integración continua (pytest en cada PR, Python 3.10–3.13) | — | M | S | B | Q1 | P1 | workflow en verde | ✅ `.github/workflows/ci.yml`: ruff, mypy, pytest en 3.10–3.13 y con la GUI (Xvfb); en verde en el PR #3. PyTorch no se instala en CI |
| Q4 | Avisar de los usuarios omitidos (y su número) en lugar de omitirlos en silencio | F02 | M | S | B | — | P1 | aviso en el log (hecho); opción `--fallback popularity` en la CLI (⏳) | ✅ / ⏳ |
| Q5 | Regenerar `data/sample/output/*.csv` de ejemplo con el formato nuevo (columna `usuario`) | F01 | B | S | B | C1 | P2 | archivos de ejemplo con identificador | ✅ regenerados: mismos conjuntos por usuario que la versión anterior, con columna `usuario` y orden reproducible |
| Q6 | Semilla fija en el generador de datos sintéticos del README | el snippet usa `random` sin semilla | B | S | B | — | P2 | dataset regenerable bit a bit | ⏳ |
| Q7 | Linter/formatter (ruff) y tipado gradual | estilo heterogéneo | B | S | B | Q3 | P3 | CI con ruff | ✅ ruff (lint y formato) y mypy con funciones tipadas en todo el paquete, comprobados en CI |

## 3. Mejoras algorítmicas de alto impacto

| ID | Iniciativa | Evidencia | Impacto | Esfuerzo | Riesgo | Depende de | Prioridad | Criterio de aceptación | Estado |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Sustituir el modelo por defecto por uno ítem-ítem (EASE / RP3β / ItemKNN) con MostPop como fallback | El original queda por debajo de MostPop en ML-100K y ML-1M, y todos los modelos no triviales lo superan con p < 0,001 en los 3 datasets; ver `docs/EXPERIMENTOS.md` | A | S | B | C8 | **P0** | NDCG@10 ≥ mejor baseline con p < 0,05 (Wilcoxon + Holm) en el split temporal | ✅ EASE es el valor por defecto de `main.py` (CLI y GUI), con aviso que sugiere ItemKNN por encima de 10.000 productos (`docs/DECISION_MODELO_POR_DEFECTO.md`); ⏳ validar con los datos reales (R1) |
| A2 | Si se mantiene el enfoque user-based: corregir el algoritmo original (top-k + coseno + peso por similitud + respaldo; IUF y amplificación según validación) | ablation A1–A8 (`fig_ablation.png`) y C1–C6 (`docs/GRAPHKNN.md`) | A | S | B | — | P1 | mejora significativa sobre el original | ✅ `--algorithm userknn` y `--algorithm graphknn` (GraphKNN, `docs/GRAPHKNN.md`) |
| A3 | Usar la intensidad de la interacción (repeticiones, nº de compras) como confianza en iALS / ponderación | F12: 575 duplicados descartados; Last.fm tiene recuentos | M | M | M | — | P2 | experimento con confianza `1 + α·log(1 + w)` frente a binario | ⏳ |
| A4 | Control del sesgo de popularidad (β de RP3β o re-ranking) según el objetivo de negocio | métricas ARP, cobertura y cola larga (`long_tail.csv`) | M | S | B | A1 | P2 | frontera precisión–cobertura documentada | ⏳ |

## 4. Experimentos e investigación avanzada

| ID | Iniciativa | Motivo | Impacto | Esfuerzo | Riesgo | Prioridad | Validación | Estado |
|---|---|---|---|---|---|---|---|---|
| R1 | Benchmark con datos reales del caso de uso (compras) | MovieLens y Last.fm son proxies | A | M | M | P1 | mismo protocolo (`run_benchmark.py`) | ⏳ |
| R2 | Amazon Reviews 2023 (una categoría) | feedback de compra + metadatos (`docs/DATASETS.md`) | M | M | M | P2 | ídem; revisar licencia | ⏳ |
| R3 | Híbrido CF + atributos (cold-start de ítem) | CF no puede recomendar ítems nuevos | M | L | M | P2 | métricas en ítems con < 5 interacciones | ⏳ |
| R4 | LightGCN: early stopping en validación dentro de `fit`, evaluación con datos reales; después, preset en la CLI | ✅ implementado en PyTorch (opcional, 2,3–6,4× más rápido que NumPy, equivalente): gana en Last.fm y en el corte temporal (p < 0,05), pierde frente a EASE en ML-1M; épocas óptimas de 15 a 500 según los datos (`docs/DECISION_LIGHTGCN.md`) | M | M | M | P2 | preset solo si supera a EASE con p < 0,05 en los datos reales (R1) | ⏳ early stopping y R1 |
| R5 | Grafo heterogéneo / KGAT con géneros o etiquetas | requiere un esquema con atributos | B | L | A | P3 | ídem | ⏳ |
| R6 | Búsqueda bayesiana de hiperparámetros (rejillas más finas) | las rejillas actuales son gruesas | M | M | B | P2 | ganancia en validación ≥ 2 % relativo | ⏳ |

## 5. Evolución hacia producción

Ver `docs/ARQUITECTURA.md` §2.

| ID | Iniciativa | Etapa | Prioridad | Criterio de aceptación | Estado |
|---|---|---|---|---|---|
| P1 | Pipeline batch: snapshot versionado → entrenamiento → gate offline → artefacto | MVP | P1 | artefacto con hash de datos, commit y métricas | ⏳ |
| P2 | Serving de top-N precalculado + recálculo `x_u·B` para usuarios con eventos nuevos | MVP | P1 | latencia p95 objetivo; paridad con la evaluación offline | ⏳ |
| P3 | Monitorización: % de fallback, cobertura@10, ARP@10, drift del volumen de eventos | MVP | P1 | dashboard + alertas | ⏳ |
| P4 | Actualización incremental de co-ocurrencias / pasos ALS parciales | posterior | P3 | igualdad con el re-entrenamiento completo en test | ⏳ |
| P5 | Índice ANN (HNSW/FAISS) para modelos de embeddings | posterior | P3 | recall@k del índice ≥ 0,95 frente a búsqueda exacta | ⏳ |
| P6 | Registro de experimentos y modelos | posterior | P3 | migración de `results/*/` | ⏳ |

## 6. Documentación, visualización y UX

| ID | Iniciativa | Prioridad | Estado |
|---|---|---|---|
| D1 | README con arquitectura, algoritmo, metodología, resultados, figuras y limitaciones | P0 | ✅ |
| D2 | Auditoría, estado del arte, datasets, experimentos, arquitectura y roadmap en `docs/` | P0 | ✅ |
| D3 | Figuras científicas reproducibles (`experiments/make_figures.py`) | P1 | ✅ |
| D4 | GUI: selector de algoritmo y número de recomendaciones; mostrar errores de validación | P2 | ✅ en `graphinsight gui` (reorganización 0.3); pendiente: mostrar las recomendaciones en la propia ventana |
| D5 | Explicaciones por recomendación ("porque compraste X") con la matriz ítem-ítem | P2 | ✅ columnas `puntuacion_<n>` (todos los modelos) y `porque_<n>` (EASE, ItemKNN, RP3beta) en `Recommendations.csv` |

## 7. Roadmap incremental

| Fase | Contenido | Tipo |
|---|---|---|
| **0. Hecho (esta auditoría)** | C1–C8, Q1–Q2, A2, D1–D3, framework experimental y benchmarks | quick wins + base científica |
| **1. Quick wins (≤ 1 semana)** | A1 ✅ (modelo por defecto cambiado a EASE; falta validarlo con los datos reales, R1), Q3 CI ✅, Q4 fallback en la CLI, Q5–Q6 | quick wins |
| **2. MVP productivo (2–4 semanas)** | P1–P3, A3, A4, D4 | estructural |
| **3. Mejora continua (1–3 meses)** | R2, R3, R6, D5 | investigación aplicada |
| **4. Exploratorio** | R4, R5, P4–P6, solo con evidencia previa | investigación |
