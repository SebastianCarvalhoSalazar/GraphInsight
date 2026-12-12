# GraphInsight

Sistema de recomendación top-N sobre un **grafo bipartito usuario–producto**. Recibe un CSV de
interacciones (`source;target` = "el usuario compró, vio o consumió el producto") y genera, para cada
usuario, una lista ordenada de productos recomendados.

El repositorio incluye el **algoritmo original** (filtrado colaborativo basado en usuarios), una
**auditoría técnica y científica** completa y un **framework experimental reproducible**. Ese framework
compara el algoritmo con baselines de la literatura sobre datasets públicos: vecindarios, paseos
aleatorios en el grafo, modelos lineales, factorización y GNN.

> **Resumen de la auditoría.** El algoritmo original funciona como fue escrito: una versión vectorizada
> reproduce exactamente sus resultados. Sin embargo, en los tres datasets evaluados **rinde por debajo de
> recomendar los productos más populares**. La ablation localiza la causa: el vecindario "todos los
> empatados en la co-ocurrencia máxima" y la similitud sin normalizar. Modelos ítem-ítem simples
> (EASE, RP3β, ItemKNN) e iALS lo superan con amplio margen y significancia estadística, y entrenan en
> segundos. Ver [Resultados](#resultados).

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
pip install -r requirements.txt          # pandas, numpy, scipy, networkx (+ PySimpleGUI opcional)

# Interfaz gráfica (comportamiento histórico)
python main.py

# Sin interfaz gráfica
python main.py --input input/dataset.csv --output-dir output                    # algoritmo original
python main.py --input input/dataset.csv --algorithm ease --k 10                # recomendado (ver resultados)
python main.py --help                                                           # algoritmos: original, ease, rp3beta, itemknn, ials, userknn, mostpop
```

Desde Python:

```python
from RSystem import RecomendationSystem
from utils import Utils

df = Utils()._read_data("input/dataset.csv")
recs = RecomendationSystem().recommend(df, algorithm="ease", k=10)   # DataFrame indexado por usuario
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

**Salida** (en `output/`):
- `Recommendations.csv`: una fila por usuario, con la columna `usuario` y los productos recomendados en
  orden (`0`, `1`, …).
- `SimilarUsers.csv` (solo con el algoritmo original): el vecindario de cada usuario.

> Los CSV de `output/` versionados en el repositorio se generaron con la versión anterior, que **no**
> incluía la columna `usuario` (hallazgo F01, corregido). Al ejecutar `main.py` se regeneran con el
> formato nuevo.

## Arquitectura

```
main.py            GUI (sin argumentos) o CLI headless
RSystem.py         algoritmo original (motor vectorizado equivalente + motor de referencia NetworkX)
                   + recommend(): cualquier modelo de graphinsight
utils.py           lectura y validación de CSV, escritura, mensajes (GUI opcional)
graphinsight/      núcleo sin GUI: data, splits, metrics, evaluation, presets, models/
experiments/       descarga verificada de datos, benchmarks, robustez, escalabilidad, figuras, tablas
tests/             35 pruebas: equivalencia con el original, métricas, splits, gradientes, regresiones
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
| Vecindario | UserKNN, ItemKNN | coseno + top-k (Herlocker et al. 1999; Sarwar et al. 2001) |
| Paseo aleatorio en el grafo | P3α, RP3β | probabilidad de un paseo u→i→v→j; RP3β penaliza la popularidad (Cooper et al. 2014; Paudel et al. 2017) |
| Lineal ítem-ítem | EASE | regresión con solución cerrada `B = I − P·diagMat(1⊘diag(P))` (Steck 2019) |
| Factorización | iALS, MF-BPR | factores latentes implícitos (Hu et al. 2008; Rendle et al. 2009) |
| GNN | LightGCN | propagación lineal `D^-1/2 A D^-1/2` con K capas + BPR (He et al. 2020), en NumPy |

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

<!-- RESULTS -->

## Limitaciones conocidas

- **Datasets proxy.** MovieLens y Last.fm no son datos de compras. Las conclusiones deben confirmarse
  con los datos reales del caso de uso usando el mismo protocolo (`experiments/run_benchmark.py`).
- **Cold-start.** Ningún modelo de filtrado colaborativo puede recomendar ítems sin interacciones. Para
  usuarios sin historia, el único recurso es la popularidad. MovieLens no tiene usuarios con menos de 20
  valoraciones, así que el análisis por actividad cubre un cold-start parcial.
- **Escala.** El vecindario usuario-usuario (original y UserKNN) es O(|U|²). EASE es O(|I|³) en tiempo y
  O(|I|²) en memoria. Ver escalabilidad.
- **Rejillas de hiperparámetros gruesas** y presupuesto limitado para LightGCN, sobre todo en ML-1M. Un
  ajuste más fino podría cambiar posiciones cercanas en la clasificación, pero no la conclusión frente al
  algoritmo original.
- **Feedback binario.** No se usan repeticiones ni intensidad (roadmap A3).

## Reproducir todo

```bash
pip install -r requirements-dev.txt
python experiments/download_data.py                 # MovieLens 100K/1M + Last.fm 2K (verificación MD5/SHA-256)
python -m pytest -q                                 # 35 pruebas
python experiments/audit_findings.py --target original && python experiments/audit_findings.py --target current
python experiments/make_configs.py
for c in ml100k ml1m lastfm ml100k_ablation ml1m_ablation lastfm_ablation ml1m_global_temporal; do
  python experiments/run_benchmark.py --config experiments/configs/$c.json; done
for n in ml100k ml1m lastfm; do python experiments/robustness.py --name $n; done
python experiments/scalability.py
python experiments/make_tables.py && python experiments/make_figures.py
python experiments/verify_references.py            # bibliografía contra Crossref / arXiv
```

## Documentación

| Documento | Contenido |
|---|---|
| [docs/AUDITORIA.md](docs/AUDITORIA.md) | auditoría end-to-end: 19 hallazgos con causa raíz, prueba, clasificación y estado antes/después |
| [docs/ESTADO_DEL_ARTE.md](docs/ESTADO_DEL_ARTE.md) | revisión matemática del algoritmo, familias de modelos, comparación y 35+ referencias verificadas |
| [docs/DATASETS.md](docs/DATASETS.md) | inventario, estadísticas, licencias, descarga y candidatos futuros |
| [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) | diseño experimental, resultados completos, ablation, sensibilidad, sparsity, cold-start, escalabilidad, resultados negativos |
| [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md) | arquitectura actual y objetivo (MVP productivo y etapas posteriores) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | backlog priorizado con evidencia, esfuerzo, riesgo y criterios de aceptación |

## Licencia

Código bajo la licencia incluida en [LICENSE](LICENSE). Los datasets públicos tienen sus propias
licencias (ver [docs/DATASETS.md](docs/DATASETS.md)) y no se distribuyen con el repositorio.
