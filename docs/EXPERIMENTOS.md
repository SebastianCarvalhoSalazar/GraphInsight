# Diseño experimental y resultados

> **Hechos y opiniones.** Las tablas de este documento se generan desde `results/` con
> `experiments/make_tables.py`. Las conclusiones están marcadas como **Resultado** (medido),
> **Interpretación** (hipótesis apoyada en los datos) o **Recomendación**. Todos los números
> corresponden a ejecuciones reales, con su configuración en `experiments/configs/` y su entorno en
> `results/*/environment.json`.

## 1. Preguntas

1. ¿Qué calidad tiene el algoritmo original frente a baselines simples y frente al estado del arte?
2. ¿Qué componentes del algoritmo explican su rendimiento? (ablation)
3. ¿Qué tan robustos son los modelos a la sparsity, a los usuarios con poca historia y a la cola larga?
4. ¿Cuánto cuesta cada modelo (tiempo, memoria) y cómo escala?
5. ¿Aporta valor la propagación en grafo (LightGCN) frente a modelos más simples?

## 2. Protocolo

| Elemento | Decisión | Motivo |
|---|---|---|
| Datasets | ML-100K, ML-1M (rating ≥ 4), Last.fm 2K (5-core) | `docs/DATASETS.md` |
| Split principal | *holdout* temporal por usuario, 20 % (ML); *holdout* aleatorio por usuario, 20 %, semilla 0 (Last.fm) | sin marcas temporales en Last.fm |
| Split de robustez | corte temporal global, 20 % (ML-1M) | evita la fuga temporal entre usuarios (Ji et al., arXiv:2010.11060) |
| Validación | mismo protocolo dentro de train (semilla + 1) | la selección nunca ve el test |
| Ítems de test no vistos en train | se eliminan y se informa cuántos (`split_info.json`) | CF no puede puntuarlos |
| Candidatos | todo el catálogo menos los ítems ya vistos en train | sin muestreo de negativos (Krichene & Rendle, KDD 2020) |
| Selección | rejilla en validación por NDCG@10; iALS y LightGCN con checkpoints (iteraciones / épocas) | mismo presupuesto relativo para todos |
| Test | re-entrenamiento en train completo; 3 semillas para modelos estocásticos | media ± desviación estándar |
| Significancia | Wilcoxon pareado sobre NDCG@10 por usuario + Holm, frente al original y frente al mejor | comparaciones múltiples |
| Cómputo | CPU, 1 hilo de BLAS por proceso, 3 procesos en paralelo en una máquina de 4 núcleos | tiempos comparables entre modelos, no entre máquinas |

Rejillas (`experiments/make_configs.py`):
- UserKNN: k ∈ {20, 50, 100, 200}, shrink ∈ {0, 10}.
- ItemKNN: k ∈ {20, 50, 100, 200, 500}, shrink ∈ {0, 10, 50}.
- P3α: α ∈ {0,4; 0,7; 1,0; 1,3}, k ∈ {50, 100, 200, 500}.
- RP3β: α ∈ {0,4; 0,7; 1,0}, β ∈ {0,2; 0,4; 0,6}, k ∈ {50, 200, 500}.
- EASE: λ ∈ {10, …, 5000}.
- iALS: f ∈ {64, 128}, λ ∈ {0,1; 1; 10}, α ∈ {1; 5; 20}, iteraciones ∈ {5, 10, 15, 20}.
- MF-BPR y LightGCN: d = 64, Adam con lr = 5·10⁻³, reg ∈ {10⁻⁴, 10⁻³}, K ∈ {1, 2, 3}, épocas hasta
  300 (ML-1M: K = 3, reg = 10⁻⁴, hasta 200 épocas, por presupuesto de cómputo).

## 3. Resultados

Todas las cifras son de test (salvo que se indique validación) y salen de `results/`. Las tablas
completas, con todas las métricas, están en `results/tables/*.md`.

Usuarios evaluados: 942 (ML-100K), 6.035 (ML-1M) y 1.859 (Last.fm). Las interacciones de test con
ítems ausentes de train se eliminan antes de evaluar: 148 en ML-100K, 104 en ML-1M y ninguna en Last.fm
(`split_info.json`).

### 3.1 Benchmark principal (pregunta 1)

NDCG@10 en test, de mayor a menor según la media de los tres datasets; en negrita, el mejor de cada
dataset. "±" es la desviación estándar entre 3 semillas (modelos estocásticos).

| Modelo | MovieLens 100K | MovieLens 1M | Last.fm 2K |
|---|---|---|---|
| LightGCN | 0.1408 ± 0.0015 | 0.1036 ± 0.0010 | **0.2880 ± 0.0009** |
| EASE | 0.1460 | **0.1142** | 0.2698 |
| ItemKNN | 0.1461 | 0.1083 | 0.2630 |
| RP3beta | 0.1423 | 0.1091 | 0.2632 |
| iALS | **0.1517 ± 0.0007** | 0.1016 ± 0.0005 | 0.2592 ± 0.0010 |
| UserKNN | 0.1402 | 0.1070 | 0.2377 |
| P3alpha | 0.1096 | 0.0954 | 0.2280 |
| MF-BPR (LightGCN K=0) | 0.1183 ± 0.0037 | 0.0972 ± 0.0006 | 0.2172 ± 0.0035 |
| MostPop | 0.0797 | 0.0791 | 0.0877 |
| **Original (repo)** | 0.0511 | 0.0190 | 0.1159 |
| Random | 0.0104 ± 0.0005 | 0.0063 ± 0.0002 | 0.0033 ± 0.0003 |

![Benchmark](figures/fig_benchmark_ndcg10.png)

**Resultado.**
- **El algoritmo original frente a los demás.** Los ocho modelos no triviales superan al original en
  los tres datasets. La diferencia es significativa en todos los casos (Wilcoxon pareado + Holm,
  p < 0,001; `results/tables/*_vs_original.md`). Por ejemplo, EASE mejora a 488 usuarios y empeora a
  137 en ML-100K, y mejora a 3.049 y empeora a 457 en ML-1M.
- **El original frente a MostPop.** El original queda **por debajo de MostPop en ML-100K (0,051 frente
  a 0,080) y en ML-1M (0,019 frente a 0,079)**. En Last.fm queda **por encima** (0,116 frente a 0,088;
  p < 0,001). Que el original rinda por debajo de la popularidad, por tanto, no ocurre en todos los
  datasets.
- **No hay un ganador único**:
  - ML-100K: iALS es el primero, pero **no se distingue estadísticamente** de ItemKNN ni de EASE
    (p Holm = 0,20) ni de RP3beta (p = 0,058).
  - ML-1M: EASE es mejor que todos (p Holm < 10⁻⁸).
  - Last.fm: LightGCN es mejor que todos (p Holm ≤ 2·10⁻¹¹).
- **Coste.** Los modelos ítem-ítem (ItemKNN, RP3beta, EASE) entrenan en menos de 3 s en ML-1M.
  LightGCN tarda 116 s en ML-100K, 160 s en Last.fm y 804 s en ML-1M (CPU, 1 hilo de BLAS, NumPy).

**Interpretación.** Los modelos ítem-ítem lineales y por vecindario están al nivel de los modelos
latentes en estos datasets. Coincide con lo que informan Ferrari Dacrema et al. (RecSys 2019) y
Steck (WWW 2019). LightGCN solo destaca en Last.fm, el dataset más disperso (densidad 1,36 %), donde la
propagación de varios saltos puede aportar señal que los vecinos directos no tienen. Esto es una
hipótesis: no la hemos aislado experimentalmente.

### 3.2 Ablation: ¿qué explica el rendimiento del original? (pregunta 2)

Cada variante cambia un componente respecto a la anterior (`src/graphinsight/models/neighborhood.py`). El
k de las variantes top-k se eligió en validación entre {20, 50, 100, 200}.

> **Actualización (reorganización 0.3).** La primera versión de esta tabla se generó antes del commit
> `0b2c13e`, que calcula el denominador del coseno con normas en float64 (`norm2`) en lugar de grados
> en float32. En datos binarios es la misma fórmula, pero el redondeo cambia algunos desempates. Al
> re-ejecutar las ablations con el código actual cambian A3, A6, A7 y A8 en la cuarta cifra decimal
> (p. ej. A3 en ML-100K: 0,0675 → 0,0670); las conclusiones no cambian. La tabla muestra los valores
> re-ejecutados (`results/*_ablation/`).

| Variante | ML-100K NDCG@10 | ML-100K Cob.@10 | ML-1M NDCG@10 | ML-1M Cob.@10 | Last.fm NDCG@10 | Last.fm Cob.@10 |
|---|---|---|---|---|---|---|
| Original (repo) | 0.0511 | 0.453 | 0.0190 | 0.414 | 0.1159 | 0.721 |
| A1 + *fallback* de popularidad | 0.0929 | 0.155 | 0.0814 | 0.075 | 0.1663 | 0.380 |
| A2 similitud Jaccard | 0.0724 | 0.556 | 0.0501 | 0.708 | 0.0956 | 0.735 |
| A3 similitud coseno | 0.0670 | 0.566 | 0.0501 | 0.716 | 0.0948 | 0.736 |
| A4 top-k vecinos (solapamiento, conteo) | 0.1263 | 0.117 | 0.1004 | 0.068 | 0.2248 | 0.143 |
| A5 top-k + peso = similitud | 0.1268 | 0.121 | 0.1006 | 0.071 | 0.2322 | 0.175 |
| A6 top-k + coseno (conteo) | 0.1350 | 0.152 | 0.1047 | 0.135 | 0.2309 | 0.166 |
| A7 UserKNN (coseno, top-k, peso) | 0.1371 | 0.160 | 0.1055 | 0.141 | 0.2390 | 0.202 |
| A8 UserKNN + *fallback* | 0.1371 | 0.160 | 0.1055 | 0.141 | 0.2390 | 0.202 |
| MostPop | 0.0797 | 0.039 | 0.0791 | 0.025 | 0.0877 | 0.010 |

![Ablation](figures/fig_ablation.png)

**Resultado.**
- **El cambio decisivo es pasar de "todos los empatados en el máximo" a top-k vecinos (A4).** Por sí
  solo multiplica el NDCG@10 por 2,5 (ML-100K), 5,3 (ML-1M) y 1,9 (Last.fm).
- **Normalizar la similitud manteniendo el vecindario por empates (A2, A3) empeora la precisión** en
  los tres datasets, aunque aumenta la cobertura. *Hipótesis no medida:* con el vecindario por argmax,
  una similitud normalizada tiende a elegir un único vecino con pocas interacciones, que aporta pocos
  candidatos fiables.
- **El coseno y la ponderación aportan una mejora menor y consistente** una vez que hay top-k
  (A4 → A7: +0,011 en ML-100K, +0,005 en ML-1M y +0,014 en Last.fm).
- **A8 = A7.** El *fallback* no cambia nada porque, con top-k, ningún usuario evaluado se queda sin
  candidatos. En el original sí importa (A1) porque cubre a los usuarios del caso F03.
- **Precisión frente a cobertura.** Las variantes top-k pierden cobertura del catálogo: de 0,45 a 0,16
  en ML-100K.

**Interpretación.** Los datos refutan la hipótesis de que el problema principal era la similitud sin
normalizar: el factor dominante es el **tamaño no controlado del vecindario** (F05, F17). La
normalización solo ayuda combinada con top-k.

### 3.3 Sensibilidad a los hiperparámetros

Variación relativa del NDCG@10 de validación entre la peor y la mejor configuración de la rejilla.
Entre paréntesis, el nº de configuraciones evaluadas; en iALS, MF-BPR y LightGCN cada checkpoint de
iteraciones o épocas cuenta como configuración. Fuente: `results/*/tuning.csv`.

| Modelo | ML-100K | ML-1M | Last.fm |
|---|---|---|---|
| UserKNN | 10 % (8) | 7 % (8) | 6 % (8) |
| ItemKNN | 9 % (15) | 8 % (15) | 14 % (15) |
| EASE | 13 % (8) | 14 % (8) | 19 % (8) |
| P3alpha | 15 % (16) | 3 % (16) | 12 % (16) |
| RP3beta | 31 % (27) | 27 % (27) | 54 % (27) |
| iALS | 33 % (72) | 13 % (72) | 31 % (72) |
| MF-BPR | 11 % (24) | 9 % (16) | 24 % (24) |
| LightGCN | 33 % (72) | 2 % (8)\* | 26 % (72) |

\* En ML-1M solo se evaluó una configuración de LightGCN (K = 3, reg = 10⁻⁴), con 8 checkpoints de
épocas, por presupuesto de cómputo.

**Resultado.**
- **Los más sensibles son RP3beta, iALS y LightGCN**: el ajuste importa. En RP3beta, la peor
  configuración es siempre α = 1 con β = 0,6 (en Last.fm, 0,094 frente a 0,202 de la mejor).
- **UserKNN, ItemKNN y EASE son robustos**: menos del 20 % entre la peor y la mejor configuración.
- **El valor óptimo depende del dataset.** Por ejemplo, el λ de EASE es 500, 2.000 y 100, y el k de
  ItemKNN es 100, 500 y 500 (`results/*/best_params.json`). Los valores por defecto de la CLI
  (`src/graphinsight/presets.py`) toman la mayoría o la mediana de los tres datasets.
- **En Last.fm, la mejor configuración de LightGCN quedó en el borde de la rejilla** (K = 3,
  reg = 10⁻³, 300 épocas). Una rejilla más amplia podría mejorarlo.

### 3.4 Robustez a la *sparsity* (pregunta 3)

Se submuestrea train conservando una fracción de las interacciones de cada usuario (mínimo 1;
semilla 0). Los hiperparámetros son los mejores del benchmark, sin volver a ajustarlos. Se usa una
sola semilla de entrenamiento; por eso iALS con el 100 % (0,1525) difiere un poco del benchmark
(0,1517 ± 0,0007).

| Fracción de train | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| ML-100K · MostPop | **0.0479** | 0.0483 | 0.0592 | 0.0797 |
| ML-100K · iALS | 0.0458 | 0.0556 | 0.0769 | 0.1525 |
| ML-100K · ItemKNN | 0.0177 | 0.0296 | 0.0753 | 0.1461 |
| ML-1M · MostPop | **0.0414** | **0.0454** | 0.0518 | 0.0791 |
| ML-1M · EASE | 0.0391 | 0.0453 | 0.0567 | 0.1142 |
| ML-1M · RP3beta | 0.0078 | 0.0402 | 0.0580 | 0.1091 |
| Last.fm · MostPop | **0.0539** | 0.0624 | 0.0693 | 0.0877 |
| Last.fm · EASE | 0.0514 | 0.1003 | 0.1495 | 0.2698 |
| Last.fm · Original | 0.0359 | 0.0500 | 0.0681 | 0.1159 |

(Tablas completas con los 7 modelos en `results/tables/*_sparsity.md`.)

![Sparsity](figures/fig_sparsity.png)

**Resultado (negativo para el filtrado colaborativo).**
- **Con el 10 % de train, MostPop es el mejor de los 7 modelos en los tres datasets**, aunque por poco
  (entre 0,001 y 0,002 de NDCG@10 por encima del segundo).
- **ItemKNN y RP3beta son los que más sufren con pocos datos.** Por ejemplo, RP3beta obtiene 0,008 en
  ML-1M con el 10 %. Su k y su β se ajustaron con todos los datos.
- **EASE, UserKNN e iALS degradan de forma más gradual.**
- **El original mejora poco con más datos en ML-100K (0,033 → 0,051) y empeora en ML-1M
  (0,025 → 0,019).** *Interpretación:* más datos crean más empates en la co-ocurrencia máxima, lo que
  es coherente con F05 y F17.

**Recomendación.** Con historiales muy cortos, combinar con popularidad (*fallback* o mezcla) y volver
a ajustar k, β y λ para el régimen de datos real.

### 3.5 Usuarios con poca historia (cold-start parcial)

NDCG@10 por tramo de interacciones del usuario en train. Entre paréntesis, el nº de usuarios del
tramo. MovieLens no tiene usuarios con menos de 20 valoraciones, pero tras filtrar rating ≥ 4 algunos
quedan con pocas interacciones positivas.

| Tramo | ML-100K mejor modelo | ML-100K Original | ML-100K MostPop | ML-1M mejor modelo | ML-1M Original | ML-1M MostPop |
|---|---|---|---|---|---|---|
| 1–5 | 0.1927 iALS (22) | 0.0532 | 0.0261 | 0.1348 RP3β (30) | 0.0127 | 0.0000 |
| 6–10 | 0.1529 iALS (102) | 0.0733 | 0.0535 | 0.1049 iALS (269) | 0.0224 | 0.0310 |
| 21–50 | 0.1261 iALS (278) | 0.0384 | 0.0692 | 0.0918 EASE (1.769) | 0.0104 | 0.0494 |
| > 100 | 0.2239 EASE (118) | 0.0630 | 0.1444 | 0.1687 RP3β (1.455) | 0.0325 | 0.1516 |

![Cold-start](figures/fig_cold_start.png)

**Resultado.**
- **Los modelos de filtrado colaborativo superan a MostPop también en los usuarios con 1–10
  interacciones.** La diferencia se reduce en los usuarios muy activos, para quienes MostPop es
  competitivo en ML-1M (0,152 frente a 0,169).
- **Los tramos de 1–5 usuarios son pequeños** (13 a 30 usuarios), así que sus cifras tienen alta
  varianza.
- **Este análisis no cubre el cold-start total** (usuarios sin interacciones). Ningún modelo de
  filtrado colaborativo puede tratarlo, salvo con un *fallback* de popularidad.

### 3.6 Más allá de la precisión: cola larga, novedad, serendipity

| Modelo | ML-100K recall@20 en cola | ML-100K serendipity@10 | ML-1M recall@20 en cola | ML-1M serendipity@10 | Last.fm recall@20 en cola | Last.fm serendipity@10 |
|---|---|---|---|---|---|---|
| Original (repo) | **0.0597** | 0.0321 | 0.0104 | 0.0161 | 0.0696 | 0.0669 |
| LightGCN | 0.0453 | 0.0811 | **0.0323** | 0.0674 | **0.0894** | **0.1515** |
| iALS | 0.0460 | **0.0917** | 0.0081 | **0.0714** | 0.0692 | 0.1513 |
| EASE | 0.0097 | 0.0759 | 0.0030 | 0.0625 | 0.0481 | 0.1407 |
| ItemKNN | 0.0273 | 0.0811 | 0.0027 | 0.0542 | 0.0890 | 0.1313 |
| MostPop | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Los "ítems de cola" son los que quedan fuera del 20 % más popular de train. Serendipity@10 es el nº
de aciertos del top-10 que MostPop no habría recomendado, dividido por 10 (definición operacional de
Ge et al., RecSys 2010).

![Precisión vs cobertura](figures/fig_accuracy_vs_coverage.png)

**Resultado.**
- **El original tiene un punto fuerte real.** Es el que más ítems de cola acierta en ML-100K (0,060) y
  el de mayor novedad@10 entre los modelos no aleatorios en los tres datasets (4,2; 5,2 y 5,1). Su
  cobertura es la más alta en ML-100K y Last.fm; en ML-1M la supera LightGCN (`*_main.md`).
- **Ese punto fuerte no compensa su baja precisión global.** Su serendipity, es decir, los aciertos no
  triviales, queda por debajo de la de todos los modelos competitivos.
- **EASE, RP3beta y P3alpha concentran las recomendaciones en lo popular** (ARP alto, Gini ≥ 0,93).
  P3alpha no acierta ningún ítem de cola en ML-100K ni en ML-1M.
- **En MovieLens, LightGCN e iALS aciertan más ítems de cola que los modelos ítem-ítem**, con precisión
  alta. En Last.fm, ItemKNN y RP3beta están a su nivel en cola larga.

### 3.7 Empates y tamaño del vecindario del original (F05, F17)

De `results/*/ties.json`. ML-1M usa una muestra de 1.509 usuarios.

| Métrica | ML-100K | ML-1M | Last.fm |
|---|---|---|---|
| Usuarios con empate en la posición 10 del top-10 | 99,0 % | 99,8 % | 97,3 % |
| Mediana de candidatos empatados con el 10º | 137,5 | 623 | 25 |
| Usuarios con **un único vecino** | 71,3 % | 74,6 % | 58,7 % |
| Tamaño del vecindario: mediana / máximo | 1 / 41 | 1 / 79 | 1 / 20 |
| UserKNN y EASE: usuarios con empate en la posición 10 | 0 % | 0 % | 0 % |

**Resultado.** En los datos reales, el vecindario del original suele ser **un solo usuario**, y el
top-10 se decide **casi siempre dentro de un empate**: decenas o cientos de ítems con la misma
puntuación entera. El orden dentro del empate lo fija el desempate por etiqueta, que no aporta
información. Esto explica tanto la baja precisión como la alta cobertura.

### 3.8 Corte temporal global (ML-1M)

Todo lo posterior al corte va a test. Solo se evalúan los usuarios con interacciones a ambos lados del
corte: 1.124. Otros 660 usuarios de test no tienen historia en train y se excluyen. La rejilla se
volvió a ajustar con el mismo protocolo. No se incluyeron LightGCN ni MF-BPR, por coste.

| Modelo | NDCG@10 | Recall@20 | p Holm frente al mejor |
|---|---|---|---|
| **ItemKNN** | 0.2107 | 0.0873 | — |
| RP3beta | 0.2076 | 0.0877 | 0.75 |
| EASE | 0.2071 | 0.0968 | 0.75 |
| P3alpha | 0.2065 | 0.0866 | 0.65 |
| UserKNN | 0.2044 | 0.0896 | 0.75 |
| MostPop | 0.1929 | 0.0778 | < 0.001 |
| iALS | 0.1695 ± 0.0024 | 0.0853 | < 0.001 |
| Original (repo) | 0.0508 | 0.0165 | < 0.001 |

**Resultado.**
- **Con un corte temporal global la ventaja sobre MostPop se reduce mucho.** Los cuatro modelos
  ítem-ítem y UserKNN quedan empatados entre sí (p ≥ 0,65) y solo un 6–9 % por encima de MostPop.
- **iALS cae por debajo de MostPop**, al contrario que en el *holdout* por usuario.
- **El original sigue siendo el peor modelo no aleatorio.**

**Interpretación.** El corte global elimina la fuga temporal: con un *holdout* por usuario, el modelo
ve interacciones de otros usuarios posteriores al test (Ji et al., TOIS 2023). Además, premia lo que
es popular en el periodo de test. Las cifras absolutas del *holdout* por usuario son, por tanto,
optimistas. La conclusión principal (original ≪ alternativas) se mantiene con ambos protocolos.

### 3.9 Escalabilidad y memoria (pregunta 4)

Datos sintéticos con popularidad Zipf (~20 interacciones por usuario). Tiempo = entrenar +
recomendar el top-10 a **todos** los usuarios, con 1 hilo. Si un tamaño supera 150 s, no se prueban
tamaños mayores. Tablas: `results/tables/scalability_*.md`.

| Usuarios (2.000 ítems) | 1.000 | 4.000 | 16.000 | 64.000 |
|---|---|---|---|---|
| Original (NetworkX, bucle del repo) | 1,6 s | 29,1 s | 502 s | — |
| Original (vectorizado, mismo resultado) | 0,05 s | 0,50 s | 7,6 s | 136 s |
| UserKNN (k = 50) | 0,05 s | 0,67 s | 10,9 s | 193 s |
| ItemKNN (k = 100) | 0,07 s | 0,18 s | 0,56 s | 2,1 s |
| RP3beta | 0,07 s | 0,20 s | 0,61 s | 1,8 s |
| EASE | 0,34 s | 0,56 s | 0,82 s | 1,9 s |
| iALS (64 factores, 10 it.) | 1,0 s | 2,3 s | 7,1 s | 25,6 s |

| Ítems (8.000 usuarios) | 500 | 2.000 | 8.000 |
|---|---|---|---|
| EASE | 0,07 s | 0,62 s | **17,7 s** |
| ItemKNN | 0,10 s | 0,30 s | 2,0 s |
| RP3beta | 0,13 s | 0,34 s | 1,0 s |
| iALS | 3,2 s | 3,8 s | 6,1 s |
| Original (vectorizado) | 1,2 s | 1,7 s | 2,3 s |

Memoria pico (tracemalloc, 8.000 usuarios × 2.000 ítems): de 27 MB (MostPop) a 131 MB (EASE); el
original vectorizado usa 87 MB.

![Escalabilidad](figures/fig_scalability.png)

**Resultado.**
- **La versión vectorizada del original es entre 30 y 70 veces más rápida** que el bucle con
  NetworkX. Los resultados son idénticos (`tests/test_equivalence.py`).
- **Los modelos usuario-usuario siguen siendo cuadráticos en el nº de usuarios.** De 32.000 a 64.000
  usuarios, el tiempo se multiplica por ~4 tanto en el original vectorizado como en UserKNN.
- **EASE escala bien con los usuarios pero mal con los ítems.** Invierte una matriz de |I| × |I|, que
  es O(|I|³) en tiempo y O(|I|²) en memoria: 17,7 s con 8.000 ítems frente a 1,0 s de RP3beta.
- **Los modelos ítem-ítem dispersos (ItemKNN, RP3beta) son los más baratos en ambos ejes.**

### 3.10 LightGCN: efecto del número de capas (pregunta 5)

![LightGCN](figures/fig_lightgcn_layers.png)

**Resultado.**
- **La propagación sobre el grafo mejora a la factorización equivalente sin propagación** (MF-BPR,
  K = 0) en los tres datasets:
  - ML-100K: +0,023
  - ML-1M: +0,006
  - Last.fm: +0,071
- **El número de capas óptimo depende del dataset.** En validación, K = 2 en ML-100K y K = 3 en
  Last.fm. En ML-1M solo se probó K = 3.
- **Frente a modelos más simples, LightGCN solo gana en Last.fm.** En ML-100K queda quinto, a 0,011
  de iALS (p Holm = 0,046), y en ML-1M queda quinto, a 0,011 de EASE (p < 0,001). Además, entrenarlo
  cuesta entre 145 y 680 veces más que EASE.

### 3.11 Ronda 2: el original corregido (GraphKNN) y LightGCN en PyTorch

Configuraciones: `experiments/configs/*_correcciones.json` y `*_v2.json`. Resultados en
`results/*_correcciones/` y `results/*_v2/`. Tablas en `results/tables/corrections.md`,
`graphknn_v2.md` y `compact_ndcg10_v2.md`.

**Reproducibilidad.** Los modelos re-ejecutados en la ronda 2 dan exactamente el mismo NDCG@10 de test
que en la ronda 1 en los cuatro escenarios (diferencia máxima 0). Son MostPop, Original, UserKNN,
ItemKNN, P3alpha, RP3beta, EASE, iALS y Random.

**GraphKNN (detalle en `docs/GRAPHKNN.md`).**
- Mejora al original en los cuatro escenarios (p < 0,001): NDCG@10 ×2,2–5,7.
- Las correcciones no se acumulan de forma monótona:
  - el coseno solo (C2) empeora en Last.fm;
  - el IUF (C5) empeora en ML-100K y ML-1M y mejora en Last.fm.
- Queda 5.º, 5.º, 7.º y 3.º. Frente a UserKNN solo es significativamente mejor en Last.fm.

**LightGCN en PyTorch (detalle en `docs/DECISION_LIGHTGCN.md`).**
- Es equivalente a la versión NumPy: pruebas de propagación, gradiente y trayectoria, y el mismo NDCG
  de test con la misma configuración.
- Velocidad en una máquina sin otra carga: 2,3–2,8 veces más rápido con 1 hilo y 4,2–6,4 veces con 4.
- La velocidad permitió una rejilla más amplia: capas 1–3, reg 1e-4/1e-3 y épocas cada 25.
- Resultados en test:
  - ML-100K: 0,1408 (6.º; p = 0,070 frente a iALS).
  - ML-1M: 0,1084 (3.º; EASE es mejor, p < 0,001). Sube desde 0,1036 en la ronda 1.
  - Last.fm: 0,2880 (1.º).
  - Corte temporal global: 0,2181 (1.º; p = 0,039 frente a ItemKNN).
- **Corrección durante el experimento.** En el corte temporal la primera rejilla empezaba en la época
  25 y la validación caía desde ahí: el óptimo estaba en el borde.
  - Se repitió solo LightGCN con puntos de control desde la época 5; el resto de modelos se reutilizó,
    con el mismo split. La corrida anterior se conserva en `results/ml1m_global_temporal_v2_rejilla25/`.
  - El óptimo pasó a 15 épocas.
  - El NDCG@10 de test pasó de 0,2166 a 0,2181.

## 4. Resultados negativos y amenazas a la validez

**Resultados negativos que no se ocultan:**
1. **Con pocos datos, MostPop es tan bueno o mejor** que el resto: el 10 % de train en los tres
   datasets (§3.4).
2. **Con un corte temporal global, iALS queda por debajo de MostPop**, y la ventaja de los demás sobre
   MostPop baja a un 6–9 % (§3.8).
3. **LightGCN no compensa su coste en dos de tres datasets** (§3.10, ronda 1). En la ronda 2, con
   PyTorch y una rejilla más amplia, gana en 2 de 4 escenarios, pero sigue perdiendo frente a EASE en
   ML-1M (§3.11).
4. **Normalizar la similitud sin limitar el vecindario empeora el algoritmo original** (§3.2, A2 y A3).
5. **Las correcciones de Breese et al. (1998) no siempre mejoran**: el IUF empeora el vecindario de
   usuarios en ML-100K y ML-1M (§3.11, `docs/GRAPHKNN.md`).

**Amenazas a la validez:**
- **Datasets proxy.** Son valoraciones de películas y escuchas de música, no compras.
- **Rejillas gruesas.** En la ronda 1, el presupuesto de LightGCN en ML-1M fue de una sola configuración
  (en la ronda 2, con PyTorch, de seis, §3.11). Un ajuste
  más fino podría reordenar modelos cercanos entre sí. Es poco probable que cierre la distancia con el
  original: el modelo no trivial más cercano lo supera por más de 0,058 de NDCG@10 en todos los
  escenarios.
- **Split de Last.fm.** Last.fm no tiene marcas temporales, así que su split es aleatorio por usuario
  y probablemente optimista. Además, en los datos originales el 96,7 % de los usuarios tiene
  exactamente 50 artistas y ninguno tiene más, lo que indica un tope por usuario en el dataset.
- **Usuarios activos y tiempos.** El análisis de usuarios con poca historia tiene tramos pequeños.
  Los tiempos de cómputo dependen de la máquina y de la carga.

## 5. Conclusiones y recomendación

1. **Algoritmo original.** Es correcto respecto a su especificación, pero su formulación (vecindario
   por empates en una co-ocurrencia sin normalizar) lo deja por debajo de cualquier vecindario top-k
   y, en dos de tres datasets, por debajo de la popularidad.
2. **Corrección mínima.** Limitar el vecindario a top-k vecinos (A4) multiplica su precisión por 1,9–5,3
   sin cambiar su naturaleza. Con coseno y ponderación (UserKNN) mejora un poco más.
3. **Recomendación por defecto para un sistema nuevo: un modelo ítem-ítem.** EASE si el catálogo tiene
   menos de ~10⁴ ítems; ItemKNN o RP3beta si es mayor. Son los mejores o están empatados
   estadísticamente con el mejor en tres de los cuatro escenarios evaluados en la ronda 1 (ML-100K, ML-1M
   y corte temporal global). En Last.fm los supera LightGCN por 0,018–0,025 de NDCG@10. En la ronda 2,
   LightGCN en PyTorch con más épocas probadas también los supera en el corte temporal (+0,007 frente a
   ItemKNN, p = 0,039; §3.11). Entrenan en segundos y
   son fáciles de explicar ("porque compraste X").
4. **iALS y LightGCN (en PyTorch, `docs/DECISION_LIGHTGCN.md`) merecen evaluarse con los datos reales
   del caso de uso** si importan la cola
   larga y la serendipity, o si los datos son tan dispersos como Last.fm.
5. **Si se quiere conservar la lógica del original** (clientes parecidos y `SimilarUsers.csv`), usar
   GraphKNN (`--algorithm graphknn`, `docs/GRAPHKNN.md`).
6. **Popularidad como respaldo.** Siempre debe haber un *fallback* de popularidad para usuarios sin
   historia o con muy poca.

Estas recomendaciones se trasladan al backlog en `docs/ROADMAP.md`.

