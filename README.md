# GraphInsight

Sistema de recomendación top-N sobre un **grafo bipartito usuario–producto**. Recibe un CSV de
interacciones (`source;target` = "el usuario compró, vio o consumió el producto") y genera, para cada
usuario, una lista ordenada de productos recomendados.

El repositorio incluye el **algoritmo original** (filtrado colaborativo basado en usuarios), una
**auditoría técnica y científica** completa y un **framework experimental reproducible**. Ese framework
compara el algoritmo con baselines de la literatura sobre datasets públicos: vecindarios, paseos
aleatorios en el grafo, modelos lineales, factorización y GNN.

> **Resumen de la auditoría.** El algoritmo original funciona como fue escrito: una versión vectorizada
> reproduce exactamente sus resultados y es entre 30 y 70 veces más rápida. Sin embargo, su precisión es
> baja: queda **por debajo de recomendar lo más popular en MovieLens 100K y 1M** y ligeramente por
> encima en Last.fm. La ablation localiza la causa: el vecindario "todos los empatados en la
> co-ocurrencia máxima", que en datos reales suele ser **un único usuario**, con empates masivos en el
> top-10. Limitar el vecindario a los k más similares multiplica su NDCG@10 por 1,9–5,3. Modelos
> ítem-ítem simples (EASE, RP3β, ItemKNN), iALS y LightGCN lo superan en los tres datasets con
> significancia estadística (p < 0,001). Ver [Resultados](#resultados).

## Tabla de contenidos
- [Inicio rápido](#inicio-rápido)
- [Formato de entrada y salida](#formato-de-entrada-y-salida)
- [Arquitectura](#arquitectura)
- [Fundamento algorítmico](#fundamento-algorítmico)
- [Metodología experimental](#metodología-experimental)
- [Resultados](#resultados)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Reproducir todo](#reproducir-todo)
- [Documentación](#documentación)

## Inicio rápido

```bash
pip install -e .            # núcleo: pandas, numpy, scipy
pip install -e ".[gui]"     # opcional: interfaz gráfica (PySimpleGUI; requiere tkinter)
pip install -e ".[dl]"      # opcional: LightGCN con PyTorch (~5,2 GB en Linux, ver docs/DECISION_LIGHTGCN.md)

# Interfaz gráfica
graphinsight gui

# Sin interfaz gráfica
graphinsight recommend --input data/sample/dataset.csv --output-dir output              # EASE (por defecto)
graphinsight recommend --input data/sample/dataset.csv --algorithm original             # algoritmo histórico (genera SimilarUsers.csv)
graphinsight recommend --input data/sample/dataset.csv --algorithm graphknn             # el original corregido (genera SimilarUsers.csv)
graphinsight recommend --input data/sample/dataset.csv --algorithm itemknn --k 10       # catálogos de más de 10.000 productos
graphinsight recommend --help                                                           # algoritmos: original, graphknn, ease, rp3beta, itemknn, ials, userknn, mostpop
```

`python -m graphinsight ...` es equivalente a `graphinsight ...`.

Desde Python:

```python
import graphinsight as gi

df = gi.read_interactions("data/sample/dataset.csv")
result = gi.recommend(df, algorithm="ease", k=10, details=False)  # result.recommendations: DataFrame por usuario
result = gi.recommend(df, algorithm="ease", k=10)  # + puntuación y explicación
gi.write_result(result, "output")  # Recommendations.csv (+ SimilarUsers.csv)
```

## Formato de entrada y salida

**Entrada:** CSV UTF-8 delimitado por `;` (configurable con `--sep`), con las columnas `source`
(usuario) y `target` (producto). Los identificadores se leen como **texto**, así que `001` y `1` son
distintos. Si una misma etiqueta aparece como usuario y como producto, se rechaza con un error
explicativo.

```text
source;target
Cliente642;Producto20
Cliente774;Producto5
```

**Salida** (en la carpeta de `--output-dir`, por defecto `output`):
- `Recommendations.csv`: una fila por usuario. Columnas, en este orden:
  - `usuario` y los productos recomendados en orden (`0`, `1`, …; `0` es el más recomendado);
  - `puntuacion_0`, `puntuacion_1`, …: la puntuación con la que el modelo ordenó cada producto. **Solo es
    comparable dentro del mismo modelo y los mismos datos** (cada modelo tiene su escala; en EASE puede
    ser negativa; en `original` es el nº de vecinos que tienen el producto). En `graphknn` y `userknn`,
    `0` significa que el producto entra por el respaldo de popularidad (ningún vecino lo tiene);
  - `porque_0`, `porque_1`, … (solo EASE, ItemKNN y RP3beta, los modelos producto–producto): el
    producto ya comprado que más aporta a la recomendación y su parte de los aportes positivos, p. ej.
    `Producto7 (62%)`; `NA` si ningún aporte es positivo.

  Las columnas de puntuación y explicación se añaden al final: las columnas `usuario`, `0`, `1`, … no
  cambian.
- `SimilarUsers.csv` (solo con `original` y `graphknn`): el vecindario de cada usuario. Con `graphknn`,
  ordenado de más a menos parecido.

> **Cambio de comportamiento.** Desde la versión 0.2, la CLI y la GUI usan **EASE** por
> defecto en lugar del algoritmo original ([decisión](docs/DECISION_MODELO_POR_DEFECTO.md)). Con EASE
> no se genera `SimilarUsers.csv`; si ya existe uno en la carpeta de salida, no se borra ni se
> actualiza, y el log lo indica. Si el catálogo tiene más de 10.000 productos, el log sugiere
> `--algorithm itemknn`. Para el comportamiento anterior: `--algorithm original`. La API de Python
> (`graphinsight.recommend`) también usa EASE por defecto.

> Los CSV de ejemplo de `data/sample/output/` se generaron con el algoritmo original:
> `graphinsight recommend --input data/sample/dataset.csv --output-dir data/sample/output --algorithm original`. Contienen
> exactamente los mismos conjuntos de productos y de vecinos por usuario que la versión anterior, pero
> ahora incluyen la columna `usuario` (F01), tienen un orden reproducible (F06) y llevan la puntuación de
> cada producto (`puntuacion_<n>`).

## Arquitectura

```
pyproject.toml     paquete, dependencias (extras gui, dl, dev), comando `graphinsight`, ruff y mypy
src/graphinsight/  paquete: cli, service (fachada), algorithms, explain, io, ui/desktop (GUI),
                   data, splits, metrics, evaluation, presets, models/
data/sample/       dataset de ejemplo y su salida con el algoritmo original
legacy/            RSystem.py archivado como referencia (no se importa ni se prueba)
experiments/       descarga verificada de datos, benchmarks, robustez, escalabilidad, figuras, tablas
tests/             86 pruebas (74 sin PyTorch): equivalencia con el original, métricas, splits, gradientes,
                   LightGCN NumPy = PyTorch, salida explicable, regresiones
results/           evidencia experimental (CSV/JSON/NPZ) con configuración, semillas y entorno
docs/              auditoría, estado del arte, datasets, experimentos, arquitectura objetivo, roadmap
```

Todos los modelos comparten la interfaz `fit(X) → score(users) → recommend(users, k, X_seen)` sobre una
matriz dispersa usuario×ítem (CSR). La arquitectura objetivo para producción (MVP y etapas posteriores)
está en [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

## Fundamento algorítmico

**Algoritmo original** (`--algorithm original`). Sea `N(u)` el conjunto de productos del usuario `u`:

1. `sim(u, v) = |N(u) ∩ N(v)| / |P|`. Es un conteo de co-ocurrencias: `|P|` es constante.
2. Vecinos de `u`: **todos** los usuarios empatados en la similitud máxima.
3. `score(u, i)` = número de vecinos que tienen `i`, para `i ∉ N(u)`.

![Ejemplo de vecindario](docs/figures/fig_example_neighbourhood.png)

Al no normalizar, la similitud favorece a los usuarios más activos: en MovieLens 100K los vecinos
elegidos están en el **percentil 94 de actividad**. Con vecindarios de 1–2 usuarios, casi todos los
candidatos empatan con puntuación 1, y el orden dentro del empate no contiene información.

**Modelos evaluados** (detalle matemático y referencias verificadas en
[docs/ESTADO_DEL_ARTE.md](docs/ESTADO_DEL_ARTE.md)):

| Familia | Modelo | Idea |
|---|---|---|
| No personalizado | MostPop, Random | baselines de control |
| Vecindario | GraphKNN, UserKNN, ItemKNN | coseno + top-k (Herlocker et al. 1999; Sarwar et al. 2001); GraphKNN añade respaldo de popularidad, IUF y amplificación (Breese et al. 1998): [docs/GRAPHKNN.md](docs/GRAPHKNN.md) |
| Paseo aleatorio en el grafo | P3α, RP3β | probabilidad de un paseo u→i→v→j; RP3β penaliza la popularidad (Cooper et al. 2014; Paudel et al. 2017) |
| Lineal ítem-ítem | EASE | regresión con solución cerrada `B = I − P·diagMat(1⊘diag(P))` (Steck 2019) |
| Factorización | iALS, MF-BPR | factores latentes implícitos (Hu et al. 2008; Rendle et al. 2009) |
| GNN | LightGCN | propagación lineal `D^-1/2 A D^-1/2` con K capas + BPR (He et al. 2020), en NumPy y en PyTorch (opcional): [docs/DECISION_LIGHTGCN.md](docs/DECISION_LIGHTGCN.md) |

## Metodología experimental

- **Datos** ([docs/DATASETS.md](docs/DATASETS.md)): MovieLens 100K y 1M (rating ≥ 4 = positivo) y HetRec
  2011 Last.fm 2K (reproducciones, 5-core). Se descargan desde GroupLens con verificación MD5 y **no se
  versionan**, porque sus licencias prohíben redistribuirlos.
- **Splits sin fuga de información:**
  - *holdout* temporal por usuario (20 % más reciente a test) en MovieLens;
  - *holdout* aleatorio por usuario con semilla en Last.fm (no tiene marcas temporales);
  - **corte temporal global** en ML-1M como prueba de robustez.
  - La validación se toma dentro de train con el mismo protocolo, y el vocabulario se construye solo con
    train.
- **Selección de modelos:** rejilla de hiperparámetros evaluada en validación (NDCG@10) con el mismo
  procedimiento para todos los modelos. Después, re-entrenamiento en train y evaluación única en test.
  Los modelos estocásticos se evalúan con 3 semillas (media ± desviación estándar).
- **Métricas:**
  - de ranking, sobre el **catálogo completo** (sin muestreo de negativos): Precision, Recall, NDCG,
    MAP, HitRate y MRR @K;
  - más allá de la precisión: cobertura, Gini, novedad, popularidad media (ARP), cola larga,
    diversidad intra-lista (ILD) y serendipity;
  - coste: tiempo de entrenamiento, latencia de recomendación y memoria pico.
- **Significancia:** test de Wilcoxon pareado por usuario con corrección de Holm.
- **Reproducibilidad:** configuraciones JSON (`experiments/configs`), semillas fijas, un hilo de BLAS, y
  versiones y commit guardados en `results/*/environment.json`.

## Resultados

Resumen; el detalle, con todas las métricas, figuras, resultados negativos y amenazas a la validez,
está en [`docs/EXPERIMENTOS.md`](docs/EXPERIMENTOS.md). Todas las cifras son de test y salen de
`results/`.

**NDCG@10 en test** (en negrita, el mejor de cada dataset; ± = desviación entre 3 semillas):

| Modelo | MovieLens 100K | MovieLens 1M | Last.fm 2K |
|---|---|---|---|
| LightGCN | 0.1408 ± 0.0015 | 0.1036 ± 0.0010 | **0.2880 ± 0.0009** |
| EASE | 0.1460 | **0.1142** | 0.2698 |
| ItemKNN | 0.1461 | 0.1083 | 0.2630 |
| RP3beta | 0.1423 | 0.1091 | 0.2632 |
| iALS | **0.1517 ± 0.0007** | 0.1016 ± 0.0005 | 0.2592 ± 0.0010 |
| UserKNN | 0.1402 | 0.1070 | 0.2377 |
| MostPop | 0.0797 | 0.0791 | 0.0877 |
| **Original (repo)** | 0.0511 | 0.0190 | 0.1159 |

![Benchmark](docs/figures/fig_benchmark_ndcg10.png)

**Hallazgos principales:**
1. **Todos los modelos no triviales superan al original** en los tres datasets (Wilcoxon pareado +
   Holm, p < 0,001).
2. **No hay un ganador único.**
   - ML-100K: iALS, ItemKNN y EASE están estadísticamente empatados.
   - ML-1M: EASE gana.
   - Last.fm: LightGCN gana. Es el dataset más disperso.
3. **El vecindario del original suele ser un solo usuario:** 71 %, 75 % y 59 % de los usuarios.
   Además, el 97–99,8 % de los top-10 se decide dentro de un empate.
4. **Ablation.** El componente decisivo es el tamaño del vecindario, no la similitud: pasar a top-k
   vecinos multiplica el NDCG@10 por 1,9–5,3, y normalizar la similitud sin top-k lo empeora.
5. **El original sí tiene un punto fuerte: la novedad.** Es el modelo no aleatorio con mayor
   novedad@10 en los tres datasets, y el que más ítems de cola acierta en ML-100K.

**Resultados negativos:**
- **Con solo el 10 % de los datos de train,** MostPop es el mejor de los modelos evaluados.
- **Con un corte temporal global en ML-1M,** la ventaja de los modelos ítem-ítem sobre MostPop baja a
  un 6–9 %, e iALS queda por debajo de MostPop.
- **LightGCN cuesta entre 145 y 680 veces más que EASE en entrenar** y solo gana en uno de tres
  datasets.

**Ronda 2: el original corregido (GraphKNN) y LightGCN en PyTorch.** Se añadió el corte temporal
global de ML-1M como cuarto escenario. Los modelos re-ejecutados reproducen exactamente la ronda 1.
NDCG@10 en test (`results/tables/compact_ndcg10_v2.md`):

| Modelo | MovieLens 100K | MovieLens 1M | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|---|
| LightGCN (PyTorch) | 0.1408 ± 0.0015 | 0.1084 ± 0.0007 | **0.2880 ± 0.0009** | **0.2181 ± 0.0003** |
| EASE | 0.1460 | **0.1142** | 0.2698 | 0.2071 |
| ItemKNN | 0.1461 | 0.1083 | 0.2630 | 0.2107 |
| GraphKNN | 0.1412 | 0.1082 | 0.2557 | 0.2099 |
| UserKNN | 0.1402 | 0.1070 | 0.2377 | 0.2044 |
| iALS | **0.1517 ± 0.0007** | 0.1016 ± 0.0005 | 0.2592 ± 0.0010 | 0.1695 ± 0.0024 |
| MostPop | 0.0797 | 0.0791 | 0.0877 | 0.1929 |
| **Original (repo)** | 0.0511 | 0.0190 | 0.1159 | 0.0508 |

- **GraphKNN** multiplica el NDCG@10 del original por 2,2–5,7 (p < 0,001 en los cuatro escenarios).
  - No es el mejor en ninguno, pero en ML-100K no se distingue del mejor (p = 0,077).
  - Las correcciones no suman siempre: el IUF empeora en MovieLens y mejora en Last.fm. Por eso la
    validación elige la combinación.
  - Detalle en [docs/GRAPHKNN.md](docs/GRAPHKNN.md).
- **LightGCN en PyTorch**:
  - Da los mismos resultados que la versión NumPy (pruebas de equivalencia).
  - Entrena 2,3–2,8 veces más rápido con 1 hilo y 4,2–6,4 veces con 4.
  - Es el mejor en Last.fm y en el corte temporal (p < 0,05).
  - En ML-1M gana EASE.
  - Se incluye como modelo **opcional** para evaluar con los datos reales, no como valor por defecto,
    por dos motivos: sus épocas óptimas van de 15 a 500 según los datos, e instalar PyTorch ocupa
    ~5,2 GB. Ver [docs/DECISION_LIGHTGCN.md](docs/DECISION_LIGHTGCN.md).

![Ablation](docs/figures/fig_ablation.png)
![Precisión vs cobertura](docs/figures/fig_accuracy_vs_coverage.png)
![Escalabilidad](docs/figures/fig_scalability.png)

**Escalabilidad** (datos sintéticos, 1 hilo, entrenar + top-10 para todos):
- **Con 64.000 usuarios:**
  - el original vectorizado tarda 136 s y UserKNN, 193 s (ambos crecen de forma cuadrática con los
    usuarios);
  - EASE, ItemKNN y RP3beta tardan unos 2 s.
- **Con 8.000 ítems, EASE tarda 17,7 s** (O(|I|³)), frente a 1–2 s de ItemKNN y RP3beta.

**Recomendación (implementada).** EASE es el modelo por defecto de la CLI y la GUI desde la versión 0.2; con
catálogos de más de ~10⁴ ítems conviene `--algorithm itemknn`. El análisis completo de candidatos está en
[`docs/DECISION_MODELO_POR_DEFECTO.md`](docs/DECISION_MODELO_POR_DEFECTO.md). Añade siempre un respaldo de popularidad para
usuarios sin historia. Si importan la cola larga o los datos son muy dispersos, evalúa también iALS y
LightGCN (en PyTorch) con los datos reales. Si se quiere conservar la lógica del original (clientes
parecidos), usa `--algorithm graphknn`; `--algorithm original` se mantiene por compatibilidad.

## Limitaciones conocidas

- **Datasets proxy.** MovieLens y Last.fm no son datos de compras. Las conclusiones deben confirmarse
  con los datos reales del caso de uso usando el mismo protocolo (`experiments/run_benchmark.py`).
- **Cold-start.** Ningún modelo de filtrado colaborativo puede recomendar ítems sin interacciones. Para
  usuarios sin historia, el único recurso es la popularidad. MovieLens no tiene usuarios con menos de 20
  valoraciones, así que el análisis por actividad cubre un cold-start parcial.
- **Escala.** El vecindario usuario-usuario (original y UserKNN) es O(|U|²). EASE es O(|I|³) en tiempo y
  O(|I|²) en memoria. Ver escalabilidad.
- **Rejillas de hiperparámetros gruesas.** Un ajuste más fino podría cambiar posiciones cercanas en la
  clasificación, pero no la conclusión frente al algoritmo original. LightGCN en PyTorch permitió una
  rejilla más amplia (ronda 2); no se midió en GPU.
- **Feedback binario.** No se usan repeticiones ni intensidad (roadmap A3).

## Reproducir todo

```bash
pip install -e ".[dev]"
python experiments/download_data.py                 # MovieLens 100K/1M + Last.fm 2K (verificación MD5/SHA-256)
python -m pytest -q                                 # las pruebas de PyTorch se omiten sin el extra dl
python experiments/audit_findings.py --target original && python experiments/audit_findings.py --target corregido
python experiments/make_configs.py
for c in ml100k ml1m lastfm ml100k_ablation ml1m_ablation lastfm_ablation ml1m_global_temporal; do
  python experiments/run_benchmark.py --config experiments/configs/$c.json; done
for n in ml100k ml1m lastfm; do python experiments/robustness.py --name $n; done
# ronda 2: correcciones del original (GraphKNN) y re-comparación con LightGCN en PyTorch (extra dl)
for c in ml100k ml1m lastfm ml1m_global_temporal; do
  python experiments/run_benchmark.py --config experiments/configs/${c}_correcciones.json; done
for c in ml100k_v2 ml1m_v2 lastfm_v2 ml1m_global_temporal_v2_rejilla25 ml1m_global_temporal_v2; do
  python experiments/run_benchmark.py --config experiments/configs/$c.json; done
python experiments/lightgcn_speed.py                # velocidad NumPy vs PyTorch vs PyG (máquina sin otra carga)
python experiments/scalability.py
python experiments/make_tables.py && python experiments/make_figures.py
python experiments/verify_references.py            # bibliografía contra Crossref / arXiv
```

## Documentación

| Documento | Contenido |
|---|---|
| [docs/AUDITORIA.md](docs/AUDITORIA.md) | auditoría end-to-end: 20 hallazgos con causa raíz, prueba, clasificación y estado antes/después |
| [docs/ESTADO_DEL_ARTE.md](docs/ESTADO_DEL_ARTE.md) | revisión matemática del algoritmo, familias de modelos, comparación y referencias verificadas (39/39 con las de datasets) |
| [docs/DATASETS.md](docs/DATASETS.md) | inventario, estadísticas, licencias, descarga y candidatos futuros |
| [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) | diseño experimental, resultados completos, ablation, sensibilidad, sparsity, cold-start, escalabilidad, resultados negativos |
| [docs/DECISION_MODELO_POR_DEFECTO.md](docs/DECISION_MODELO_POR_DEFECTO.md) | análisis de candidatos a modelo por defecto: por qué EASE (con ItemKNN para catálogos grandes) |
| [docs/GRAPHKNN.md](docs/GRAPHKNN.md) | revisión del algoritmo original, correcciones C1–C6 con su ablation y GraphKNN frente al resto |
| [docs/DECISION_LIGHTGCN.md](docs/DECISION_LIGHTGCN.md) | LightGCN en PyTorch: equivalencia, velocidad, coste de instalación, precisión y decisión de inclusión |
| [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md) | arquitectura actual y objetivo (MVP productivo y etapas posteriores) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | backlog priorizado con evidencia, esfuerzo, riesgo y criterios de aceptación |

## Licencia

Código bajo la licencia incluida en [LICENSE](LICENSE). Los datasets públicos tienen sus propias
licencias (ver [docs/DATASETS.md](docs/DATASETS.md)) y no se distribuyen con el repositorio.
