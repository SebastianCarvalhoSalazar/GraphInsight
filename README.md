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

![La interfaz de escritorio en funcionamiento](docs/assets/gui_flujo.gif)

## Tabla de contenidos
- [Instalación](#instalación)
- [Uso](#uso)
- [Formato de entrada y salida](#formato-de-entrada-y-salida)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Datasets](#datasets)
- [Cómo se usaron los datos: división, modelos y métricas](#cómo-se-usaron-los-datos-división-modelos-y-métricas)
- [Resultados](#resultados)
- [Fundamento algorítmico](#fundamento-algorítmico)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Desarrollo](#desarrollo)
- [Documentación](#documentación)

## Instalación

Requiere Python ≥ 3.10 (probado con 3.12 y 3.13 en Linux).

```bash
git clone https://github.com/SebastianCarvalhoSalazar/GraphInsight.git
cd GraphInsight
python -m venv .venv && source .venv/bin/activate

pip install -e .            # núcleo: pandas, numpy, scipy; instala el comando `graphinsight`
pip install -e ".[gui]"     # opcional: interfaz de escritorio (PySimpleGUI)
pip install -e ".[dl]"      # opcional: LightGCN en PyTorch (~5,2 GB en Linux, ver docs/DECISION_LIGHTGCN.md)
pip install -e ".[dev]"     # opcional: pruebas, figuras, ruff y mypy
```

La interfaz de escritorio usa tkinter, que algunas distribuciones instalan aparte (Ubuntu/Debian:
`sudo apt install python3-tk`). Sin tkinter o sin PySimpleGUI, `graphinsight gui` termina con código 2 y
un mensaje que dice qué instalar; la línea de comandos y la API funcionan igual.

## Uso

### Línea de comandos

```bash
graphinsight recommend --input data/sample/dataset.csv                          # EASE, 10 por cliente, en ./output
graphinsight recommend --input data/sample/dataset.csv --algorithm graphknn --k 5
graphinsight recommend --input data/sample/dataset.csv --algorithm original     # algoritmo histórico (todas)
graphinsight recommend --input mis_datos.csv --sep , --output-dir resultados     # otro delimitador y carpeta
graphinsight recommend --help                                                    # algoritmos: original, ease, graphknn, ials, itemknn, mostpop, rp3beta, userknn
python -m graphinsight recommend --input data/sample/dataset.csv                 # equivalente
```

Salida real de la primera orden:

```text
INFO:graphinsight.io:Leyendo data/sample/dataset.csv
INFO:graphinsight.service:998 usuarios con recomendaciones -> /home/user/GraphInsight/output
```

Primeras filas de `output/Recommendations.csv` (se muestran 3 de los 10 productos, sus puntuaciones y
explicaciones; el archivo tiene 998 filas y 31 columnas):

```text
usuario;0;1;2;puntuacion_0;puntuacion_1;porque_0;porque_1
Cliente1;Producto11;Producto10;Producto4;0.110705;0.103865;Producto1 (41%);Producto13 (35%)
Cliente10;Producto9;Producto1;Producto12;0.141926;0.139096;Producto6 (28%);Producto6 (33%)
Cliente100;Producto19;Producto1;Producto5;0.133916;0.129564;Producto2 (36%);Producto12 (31%)
```

Códigos de salida: 0 éxito, 2 entrada inválida (archivo inexistente, columnas o delimitador
incorrectos, `--k` no positivo) o interfaz gráfica no disponible.

### Interfaz de escritorio

```bash
graphinsight gui                       # la carpeta de salida por defecto es ./output
graphinsight gui --output-dir resultados
```

Se elige el CSV (botón **Examinar** o escribiendo la ruta), el algoritmo, el número de recomendaciones
por cliente y la carpeta de salida. El cálculo corre en segundo plano y el resultado o el error se
muestran en la misma ventana.

| Selector de algoritmo | Resultado con `graphknn` | Error de validación |
|---|---|---|
| ![Selector de algoritmo](docs/assets/gui_algoritmos.png) | ![Resultado](docs/assets/gui_resultado.png) | ![Error](docs/assets/gui_error.png) |

Las capturas y el GIF se generaron ejecutando la aplicación en una pantalla virtual (Xvfb) con clics
simulados (xdotool). Los archivos que produjo la ejecución capturada son idénticos byte a byte a los de
la versión anterior.

### Desde Python

```python
import graphinsight as gi

df = gi.read_interactions("data/sample/dataset.csv")  # valida columnas y delimitador
result = gi.recommend(df, algorithm="ease", k=10)  # RecommendationResult
result.recommendations  # DataFrame indexado por usuario
gi.write_result(result, "output")  # Recommendations.csv (+ SimilarUsers.csv)
gi.recommend(df, "graphknn", k=10, neighbors=20).similar_users  # parámetros del preset sustituibles
gi.run_pipeline("data/sample/dataset.csv", "output")  # leer + recomendar + escribir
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

Las columnas extra se ignoran. Las filas con algún valor vacío se descartan con un aviso en el log, y
las filas repetidas cuentan una sola vez (la matriz usuario×producto es binaria).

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

## Estructura del proyecto

```text
GraphInsight/
├── pyproject.toml              paquete, dependencias y extras (gui, dl, dev), comando `graphinsight`, ruff, mypy y pytest
├── README.md · LICENSE · .gitignore
├── src/graphinsight/
│   ├── __init__.py             API pública: read_interactions, recommend, write_result, run_pipeline
│   ├── __main__.py             `python -m graphinsight`
│   ├── cli.py                  línea de comandos: `graphinsight recommend` y `graphinsight gui`
│   ├── service.py              fachada usada por la CLI y la GUI: validar, recomendar, escribir
│   ├── algorithms.py           algoritmos pedidos por nombre (patrón Strategy) y su registro
│   ├── explain.py              columnas puntuacion_<n> y porque_<n> de cada recomendación
│   ├── io.py                   lectura y validación del CSV de entrada; escritura de resultados
│   ├── presets.py              hiperparámetros por defecto de cada algoritmo de la CLI
│   ├── data.py                 loaders de MovieLens y Last.fm, k-core, codificación a matriz CSR
│   ├── splits.py               divisiones train/validación/test sin fuga de información
│   ├── metrics.py              métricas de ranking y "más allá de la precisión"
│   ├── evaluation.py           evaluación offline sobre el catálogo completo
│   ├── models/
│   │   ├── base.py             interfaz fit/score/recommend y capacidades opcionales (Protocol)
│   │   ├── baselines.py        Random y MostPop
│   │   ├── neighborhood.py     UserNeighborhood (original, UserKNN, GraphKNN) e ItemKNN
│   │   ├── graph.py            P3alpha, RP3beta y LightGCN (NumPy)
│   │   ├── linear.py           EASE
│   │   ├── factorization.py    iALS
│   │   └── lightgcn_torch.py   LightGCN en PyTorch (opcional)
│   └── ui/
│       ├── desktop.py          interfaz de escritorio (PySimpleGUI)
│       └── assets/logo.ico     icono de la ventana
├── tests/                      pruebas (pytest): CLI, servicio, E/S, GUI, equivalencia con el original, modelos, métricas, splits
├── experiments/                descarga verificada de datos, configuraciones, benchmark, robustez, escalabilidad, tablas y figuras
├── data/
│   ├── sample/                 dataset de ejemplo y su salida con el algoritmo original
│   └── raw/                    datasets públicos descargados (no se versionan)
├── results/                    resultados de los experimentos (CSV/JSON/NPZ) con entorno y commit de cada ejecución
├── docs/                       auditoría, estado del arte, datasets, experimentos, decisiones, arquitectura, roadmap
│   ├── assets/                 capturas y GIF de la GUI
│   └── figures/                figuras generadas desde results/
└── legacy/                     código archivado, solo como referencia
```

**`legacy/`** contiene `RSystem.py`, el motor histórico (algoritmo original + `recommend()`) tal como
estaba antes de esta reorganización. No lo importa el paquete ni lo ejecutan las pruebas; su lógica vive
ahora en `service.py`, `algorithms.py` y `explain.py`, con salidas idénticas byte a byte. Solo
`experiments/scalability.py` lo carga, para medir el motor histórico. Detalle en
[`legacy/README.md`](legacy/README.md).

Todos los modelos comparten la interfaz `fit(X) → score(users) → recommend(users, k, X_seen)` sobre una
matriz dispersa usuario×ítem (CSR). La arquitectura objetivo para producción está en
[docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

## Datasets

### Dataset de ejemplo (`data/sample/dataset.csv`)

- **Origen:** sintético. Lo generó el autor original con el fragmento de `random.choice` publicado en
  el README de la primera versión (commit `90fead8`): 5.000 pares cliente–producto elegidos al azar,
  **sin semilla**, así que no se puede regenerar idéntico. Se distribuye con el repositorio bajo su
  licencia ([MIT](LICENSE)).
- **Esquema:** `source` (cliente) y `target` (producto), ambos texto; delimitador `;`.
- **Tamaño:** 107.235 bytes; 5.000 filas, 998 clientes, 20 productos. 575 filas son repetidas, así que
  quedan 4.425 pares distintos.
- **Muestra real** (primeras 5 filas):

  ```text
  source;target
  Cliente642;Producto20
  Cliente774;Producto5
  Cliente849;Producto19
  Cliente500;Producto6
  Cliente10;Producto14
  ```
- **Uso:** demostración de la CLI y la GUI y pruebas de equivalencia. Su distribución es uniforme
  (no hay señal que aprender), así que **no sirve para medir calidad**; para eso se usan los datasets
  públicos.

### Datasets públicos de evaluación

Se descargan desde la fuente oficial con `python experiments/download_data.py` (verificación MD5
oficial en MovieLens; SHA-256 fijado en Last.fm) en `data/raw/`, que no se versiona. Origen, licencias
y estadísticas detalladas en [docs/DATASETS.md](docs/DATASETS.md).

| | MovieLens 100K | MovieLens 1M | HetRec 2011 Last.fm 2K |
|---|---|---|---|
| Fuente | [files.grouplens.org](https://files.grouplens.org/datasets/movielens/ml-100k.zip) | [files.grouplens.org](https://files.grouplens.org/datasets/movielens/ml-1m.zip) | [files.grouplens.org](https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip) |
| Licencia (README oficial del zip) | investigación; no redistribuir sin permiso; uso comercial solo con permiso; citar Harper & Konstan (2015), doi:10.1145/2827872 | ídem | uso no comercial; uso comercial: contactar con Last.fm |
| Archivo usado | `u.data` (tabuladores) | `ratings.dat` (separador `::`) | `user_artists.dat` (tabuladores) |
| Esquema (tipo) | `user`, `item`, `rating`, `timestamp` (enteros) | ídem | `userID`, `artistID`, `weight` = nº de reproducciones (enteros) |
| Tamaño del archivo | 1.979.173 bytes; 100.000 filas | 24.594.131 bytes; 1.000.209 filas | 1.296.455 bytes; 92.834 filas |
| Preprocesamiento | `rating ≥ 4` = interacción positiva | ídem | 5-core iterativo (usuarios e ítems con ≥ 5 interacciones); `weight` no se usa |
| Tras preprocesar: usuarios / ítems / interacciones | 942 / 1.447 / 55.375 | 6.038 / 3.533 / 575.281 | 1.859 / 2.823 / 71.355 |

**Muestra real** (primeras 5 filas de cada archivo crudo; ver la licencia de cada dataset):

```text
MovieLens 100K, u.data               MovieLens 1M, ratings.dat        Last.fm 2K, user_artists.dat
user item rating timestamp           user item rating timestamp       userID artistID weight
 196  242      3 881250949              1 1193      5 978300760            2       51  13883
 186  302      3 891717742              1  661      3 978302109            2       52  11690
  22  377      1 878887116              1  914      3 978301968            2       53  11351
 244   51      2 880606923              1 3408      4 978300275            2       54  10300
 166  346      1 886397596              1 2355      5 978824291            2       55   8983
```

Las 5 filas mostradas de MovieLens 100K tienen `rating < 4`, así que el preprocesamiento las descarta;
en MovieLens 1M se conservan las de `rating` 5, 4 y 5.

En todos los casos, el resultado del preprocesamiento es una tabla larga `user`, `item` (más
`timestamp` en MovieLens), que se codifica a una matriz binaria usuario×ítem con índices aprendidos
**solo de train** (`graphinsight.data.Interactions`).

## Cómo se usaron los datos: división, modelos y métricas

- **División train/test** (`src/graphinsight/splits.py`; 20 % a test en todos los casos):

  | Escenario | Protocolo | Train / test (interacciones) |
  |---|---|---|
  | MovieLens 100K | *holdout* temporal por usuario: las interacciones más recientes de cada usuario a test | 43.929 / 11.298 |
  | MovieLens 1M | ídem | 457.821 / 117.356 |
  | Last.fm 2K | *holdout* aleatorio por usuario, semilla 0 (no tiene marcas temporales) | 56.359 / 14.996 |
  | ML-1M, corte temporal global | todo lo posterior a un instante fijo va a test; ningún dato futuro entra en train | 460.224 / 56.969 |

  En los *holdout* por usuario, los usuarios con menos de 3 interacciones quedan enteros en train. Las interacciones de test con
  ítems que no aparecen en train se eliminan y se cuentan (`results/*/split_info.json`). La validación
  se separa **dentro de train** con el mismo protocolo.
- **Modelos:** Random, MostPop, el original, UserKNN, GraphKNN, ItemKNN, P3α, RP3β, EASE, iALS,
  MF-BPR y LightGCN (NumPy y PyTorch); descripción en [Fundamento algorítmico](#fundamento-algorítmico).
- **Selección de hiperparámetros:** rejilla evaluada en validación con NDCG@10, el mismo procedimiento
  para todos; después, re-entrenamiento en train completo y una sola evaluación en test. Los modelos
  estocásticos se evalúan con 3 semillas (media ± desviación estándar).
- **Métricas** (`src/graphinsight/metrics.py`), sobre el **catálogo completo**, sin muestreo de negativos:
  - ranking: Precision, Recall, NDCG, MAP, HitRate y MRR @K (K = 5, 10, 20);
  - más allá de la precisión: cobertura, Gini, novedad, popularidad media (ARP), cola larga, diversidad
    intra-lista (ILD) y serendipity;
  - coste: tiempo de entrenamiento y de recomendación.
- **Significancia:** test de Wilcoxon pareado por usuario, con corrección de Holm.
- **Reproducibilidad:** configuraciones JSON (`experiments/configs/`), semillas fijas, un hilo de BLAS;
  versiones, commit y fecha en `results/*/environment.json`.

## Resultados

Todas las cifras salen de ejecutar `experiments/run_benchmark.py` y están guardadas en `results/`; las
tablas se generan con `experiments/make_tables.py` (`results/tables/`). Son métricas de **test**. El
análisis completo, con resultados negativos y amenazas a la validez, está en
[docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).

**NDCG@10 por modelo y escenario** (`results/tables/compact_ndcg10_v2.md`; en negrita, el mejor de
cada escenario; ± = desviación entre 3 semillas; "–" = no evaluado en ese escenario):

| Modelo | MovieLens 100K | MovieLens 1M | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|---|
| LightGCN (PyTorch) | 0.1408 ± 0.0015 | 0.1084 ± 0.0007 | **0.2880 ± 0.0009** | **0.2181 ± 0.0003** |
| EASE | 0.1460 | **0.1142** | 0.2698 | 0.2071 |
| ItemKNN | 0.1461 | 0.1083 | 0.2630 | 0.2107 |
| RP3beta | 0.1423 | 0.1091 | 0.2632 | 0.2076 |
| GraphKNN | 0.1412 | 0.1082 | 0.2557 | 0.2099 |
| LightGCN | 0.1408 ± 0.0015 | 0.1036 ± 0.0010 | 0.2880 ± 0.0009 | – |
| UserKNN | 0.1402 | 0.1070 | 0.2377 | 0.2044 |
| iALS | **0.1517 ± 0.0007** | 0.1016 ± 0.0005 | 0.2592 ± 0.0010 | 0.1695 ± 0.0024 |
| P3alpha | 0.1096 | 0.0954 | 0.2280 | 0.2065 |
| MF-BPR (LightGCN K=0) | 0.1183 ± 0.0037 | 0.0972 ± 0.0006 | 0.2172 ± 0.0035 | – |
| MostPop | 0.0797 | 0.0791 | 0.0877 | 0.1929 |
| Original (repo) | 0.0511 | 0.0190 | 0.1159 | 0.0508 |
| Random | 0.0104 ± 0.0005 | 0.0063 ± 0.0002 | 0.0033 ± 0.0003 | 0.0148 ± 0.0009 |

**Todas las métricas en MovieLens 100K** (`results/tables/ml100k_v2_main.md`; "p vs mejor" = Wilcoxon
pareado con Holm frente al mejor modelo):

| Modelo | NDCG@10 | Recall@20 | Precision@10 | MAP@10 | MRR@10 | HR@10 | Cobertura@10 | Gini@10 | Novedad@10 | ARP@10 | ILD@10 | Entrenar (s) | p vs mejor (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **iALS** | 0.1517 ± 0.0007 | 0.2105 | 0.1103 | 0.0751 | 0.2896 | 0.6026 | 0.309 | 0.864 | 2.92 | 145 | 0.712 | 3.68 | — |
| ItemKNN | 0.1461 | 0.2066 | 0.1090 | 0.0727 | 0.2757 | 0.5828 | 0.257 | 0.919 | 2.60 | 177 | 0.626 | 0.04 | 0.203 |
| EASE | 0.1460 | 0.2130 | 0.1123 | 0.0715 | 0.2667 | 0.5913 | 0.164 | 0.940 | 2.33 | 205 | 0.646 | 0.17 | 0.203 |
| RP3beta | 0.1423 | 0.2071 | 0.1049 | 0.0712 | 0.2730 | 0.5626 | 0.174 | 0.945 | 2.35 | 206 | 0.596 | 0.05 | 0.077 |
| GraphKNN | 0.1412 | 0.2032 | 0.1068 | 0.0696 | 0.2615 | 0.5764 | 0.153 | 0.946 | 2.29 | 212 | 0.601 | 0.00 | 0.077 |
| LightGCN (PyTorch) | 0.1408 ± 0.0015 | 0.2082 | 0.1080 | 0.0681 | 0.2625 | 0.5810 | 0.371 | 0.880 | 2.78 | 167 | 0.696 | 17.65 | 0.070 |
| LightGCN | 0.1408 ± 0.0015 | 0.2082 | 0.1080 | 0.0681 | 0.2625 | 0.5810 | 0.371 | 0.880 | 2.78 | 167 | 0.696 | 116.36 | 0.070 |
| UserKNN | 0.1402 | 0.2027 | 0.1076 | 0.0690 | 0.2558 | 0.5754 | 0.153 | 0.944 | 2.30 | 210 | 0.613 | 0.00 | 0.065 |
| MF-BPR (LightGCN K=0) | 0.1183 ± 0.0037 | 0.1800 | 0.0904 | 0.0541 | 0.2263 | 0.5506 | 0.445 | 0.829 | 3.08 | 141 | 0.742 | 112.09 | <0.001 |
| P3alpha | 0.1096 | 0.1502 | 0.0845 | 0.0525 | 0.2132 | 0.4724 | 0.065 | 0.979 | 1.87 | 267 | 0.563 | 0.04 | <0.001 |
| MostPop | 0.0797 | 0.1072 | 0.0626 | 0.0368 | 0.1702 | 0.3822 | 0.039 | 0.988 | 1.73 | 290 | 0.582 | 0.00 | <0.001 |
| Original (repo) | 0.0511 | 0.0942 | 0.0376 | 0.0215 | 0.1024 | 0.2983 | 0.453 | 0.849 | 4.20 | 90 | 0.799 | 0.00 | <0.001 |
| Random | 0.0104 ± 0.0005 | 0.0155 | 0.0092 | 0.0034 | 0.0266 | 0.0878 | 0.998 | 0.213 | 6.56 | 30 | 0.956 | 0.00 | <0.001 |

**Del original a GraphKNN, corrección a corrección** (`results/tables/corrections.md`; entre
paréntesis, cambio frente al paso anterior y su p):

| Paso | MovieLens 100K | MovieLens 1M | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|---|
| Original (repo) | 0.0511 | 0.0190 | 0.1159 | 0.0508 |
| C1 +sin vecinos sin evidencia +respaldo popularidad | 0.0929 (+0.0418; p<0.001) | 0.0814 (+0.0623; p<0.001) | 0.1663 (+0.0504; p<0.001) | 0.1911 (+0.1402; p<0.001) |
| C2 +coseno con shrink | 0.1029 (+0.0100; p=0.001) | 0.0884 (+0.0071; p<0.001) | 0.1561 (-0.0102; p<0.001) | 0.1844 (-0.0066; p=0.977) |
| C3 +k vecinos | 0.1355 (+0.0326; p<0.001) | 0.1075 (+0.0191; p<0.001) | 0.2279 (+0.0718; p<0.001) | 0.2111 (+0.0266; p<0.001) |
| C4 +peso=similitud | 0.1397 (+0.0041; p<0.001) | 0.1084 (+0.0008; p=0.020) | 0.2377 (+0.0098; p<0.001) | 0.2109 (-0.0002; p=0.736) |
| C5 +IUF | 0.1314 (-0.0083; p=0.035) | 0.1046 (-0.0037; p=0.004) | 0.2517 (+0.0141; p<0.001) | 0.2078 (-0.0030; p=0.474) |
| C6 +amplificacion | 0.1348 (+0.0034; p=0.054) | 0.1053 (+0.0007; p=0.309) | 0.2557 (+0.0039; p=0.027) | 0.2087 (+0.0009; p=0.484) |
| GraphKNN | 0.1412 (+0.0901; p<0.001) | 0.1082 (+0.0892; p<0.001) | 0.2557 (+0.1398; p<0.001) | 0.2099 (+0.1591; p<0.001) |
| MostPop | 0.0797 | 0.0791 | 0.0877 | 0.1929 |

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

**GraphKNN y LightGCN en PyTorch:**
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

### Reproducir los resultados

```bash
pip install -e ".[dev]"                       # + ".[dl]" para los modelos de PyTorch
python experiments/download_data.py           # MovieLens 100K/1M + Last.fm 2K con verificación de integridad
python experiments/make_configs.py            # regenera experiments/configs/*.json

# Rápidos (segundos a minutos con 1 hilo): ablation y correcciones del original
for c in ml100k_ablation ml1m_ablation lastfm_ablation \
         ml100k_correcciones ml1m_correcciones lastfm_correcciones ml1m_global_temporal_correcciones; do
  python experiments/run_benchmark.py --config experiments/configs/$c.json; done

# Completos (horas de CPU cada uno, ver abajo); los *_v2 reutilizan modelos de la primera ronda
for c in ml100k ml1m lastfm ml1m_global_temporal ml100k_v2 ml1m_v2 lastfm_v2 \
         ml1m_global_temporal_v2_rejilla25 ml1m_global_temporal_v2; do
  python experiments/run_benchmark.py --config experiments/configs/$c.json; done

for n in ml100k ml1m lastfm; do python experiments/robustness.py --name $n; done
python experiments/scalability.py
python experiments/lightgcn_speed.py          # requiere el extra dl; máquina sin otra carga
python experiments/make_tables.py && python experiments/make_figures.py
python experiments/audit_findings.py --target original && python experiments/audit_findings.py --target corregido
```

Cada ejecución escribe en `results/<nombre>/`: configuración, entorno, división, rejilla de
validación, resumen de test, significancia y recomendaciones. Tiempo de cómputo registrado (suma de
los tiempos de entrenamiento y predicción de `tuning.csv` y `test_summary.csv`): segundos o pocos
minutos en las ablations y correcciones, 2,2–3,6 h en `ml100k`, `ml1m` y `lastfm`, y 1,4–8,6 h en cada
`*_v2` sin contar los modelos reutilizados. LightGCN y MF-BPR suman la mayor parte.

**Verificación tras la reorganización 0.3.** Se volvieron a ejecutar las cuatro configuraciones
`*_correcciones` y `ml1m_global_temporal`. Las métricas de test, la significancia, los hiperparámetros
elegidos, la división y las recomendaciones guardadas resultaron **idénticos** a los de `results/`;
solo cambian los tiempos medidos. Las tres ablations (`*_ablation`) y la validación de
`ml1m_global_temporal` (4 configuraciones de UserKNN con `shrink = 0`) se generaron antes de un cambio
de redondeo en el coseno y diferían en la tercera o cuarta cifra decimal; se actualizaron con el código
actual. El código de antes de la reorganización da los mismos valores (detalle en
[docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md), §3.2). Las demás configuraciones completas no se
re-ejecutaron por su coste: sus cifras son las de `results/`, generadas con los commits que figuran en
cada `environment.json`.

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

## Desarrollo

```bash
pip install -e ".[dev]"
python -m pytest -q          # sin PyTorch se omite tests/test_lightgcn_torch.py; sin pantalla, la prueba de la ventana
ruff check . && ruff format --check .
mypy                         # configuración en pyproject.toml (src/graphinsight, funciones con tipos)
```

La integración continua (`.github/workflows/ci.yml`) ejecuta en cada pull request y en cada push a
`master`: ruff y mypy; las pruebas con Python 3.10, 3.11, 3.12 y 3.13; y las pruebas con la interfaz
gráfica (PySimpleGUI + tkinter en una pantalla virtual). Las pruebas de PyTorch no corren en CI por el
tamaño de la instalación.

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
