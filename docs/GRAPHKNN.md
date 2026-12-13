# GraphKNN: el algoritmo original, corregido

**Qué es.** GraphKNN (`--algorithm graphknn`) es el algoritmo original (`--algorithm original`, archivado en `legacy/RSystem.py`) con sus defectos
corregidos. Conserva la idea: vecinos en el grafo usuario–producto que "votan" por los productos que
tienen y el usuario no. Cambia cómo se mide el parecido, cuántos vecinos se usan, cuánto vale cada voto
y qué pasa cuando no hay evidencia.

`--algorithm original` y `graphinsight.recommend(df, "original")` siguen dando el algoritmo histórico, sin cambios, para no
romper la interfaz ni la reproducibilidad de los resultados anteriores.

## 1. Revisión del algoritmo original

**Hechos (verificados en código y con pruebas, `docs/AUDITORIA.md`).** Los errores de implementación ya
estaban corregidos (F01, F06–F11, F13, F15). Lo que quedaba eran defectos del *algoritmo*, que se
conservaron a propósito en `original`:

| Hallazgo | Defecto | Evidencia |
|---|---|---|
| F02 | usuarios **omitidos** si sus vecinos no tienen productos nuevos | 6 de 998 en `data/sample/dataset.csv` |
| F03 | sin productos en común con nadie, **todos** los usuarios son vecinos | recomienda el catálogo de todos sin evidencia |
| F04 | la "similitud" es un **conteo sin normalizar** `|N(u)∩N(v)|/|P|` | vecinos en el percentil 94 de actividad (ML-100K) |
| F05 / F17 | vecindario = **todos los empatados en el máximo** | 71 % / 75 % / 59 % de usuarios con un solo vecino; empates masivos en el top-10 |
| — | cada vecino vale 1, sea muy o poco parecido | puntuaciones enteras y pequeñas |

**Bug nuevo encontrado en esta revisión.** `--algorithm userknn` fallaba con `ValueError: kth out of
bounds` si había menos usuarios que vecinos pedidos (k = 50). Corregido en
`src/graphinsight/models/neighborhood.py` (`k = min(k, nº de usuarios)`), con prueba de regresión
(`test_userknn_with_more_neighbours_than_users`).

## 2. Correcciones

| Paso | Corrección | Defecto | Parámetro | Fuente |
|---|---|---|---|---|
| C1 | sin vecinos cuando no hay nada en común; respaldo de popularidad para completar | F03, F02 | `allow_zero=False`, `fallback="popularity"` | práctica estándar; ver `docs/ESTADO_DEL_ARTE.md` §1 |
| C2 | similitud **coseno** `|N(u)∩N(v)| / (√(|N(u)|·|N(v)|) + shrink)` | F04 | `similarity="cosine"`, `shrink` | Breese et al. (1998), §2.1.2 "vector similarity": normaliza "so that users that vote on more titles will not a priori be more similar to other users". El término `shrink` del denominador (castiga similitudes con pocos productos en común) es un ajuste que se elige en validación |
| C3 | **k vecinos** más parecidos en lugar de los empatados | F05, F17 | `neighbors=k` | Herlocker et al. (SIGIR 1999) |
| C4 | cada voto **pesa su similitud** | votos iguales | `weighting="similarity"` | Breese et al. (1998), ecuación 1: la predicción es una suma ponderada por la similitud |
| C5 | **IUF**: un producto compartido pesa `log(|U|/|N(i)|)`; los que tiene casi todo el mundo pesan poco | F04 (sesgo hacia lo popular) | `iuf=True` | Breese, Heckerman y Kadie (UAI 1998, arXiv:1301.7363), §2.2.2 |
| C6 | **amplificación**: peso = similitud^ρ, realza a los vecinos más parecidos | — | `amplification=ρ` | Breese et al. (1998), §2.2.3 (valor típico ρ = 2,5) |

Las fórmulas de C2, C4, C5 y C6 se cotejaron con el texto del artículo (arXiv:1301.7363). El artículo
reporta que el IUF mejoró el *ranked score* en todos sus experimentos (significativo en 23 de 24) y que
la amplificación lo mejoró un 4,8 % de media (significativa en 11 de 12); **aquí no se cumple siempre**
(§3).

**GraphKNN** no fija la combinación: su rejilla incluye todas las variantes (empatados o k vecinos;
IUF sí o no; ρ = 0, que equivale a "cada vecino vale 1"; ρ = 1; ρ > 1) y la **validación** elige. Es la
misma regla que se aplica a todos los modelos del benchmark.

## 3. Resultados de las correcciones (ablation acumulativa)

Protocolo: el de `docs/EXPERIMENTOS.md` (validación para elegir, test para reportar). Cada paso añade
una corrección al anterior; entre paréntesis, el cambio frente al paso anterior y su p (Wilcoxon pareado
por usuario, Holm dentro de cada escenario). Fuente: `results/*_correcciones/`, tabla generada por
`experiments/make_tables.py` (`results/tables/corrections.md`).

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

| Parámetros elegidos en validación (GraphKNN) | MovieLens 100K | MovieLens 1M | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|---|
| neighbors | 50 | 50 | 100 | 400 |
| shrink | 50 | 50 | 50 | 10 |
| iuf | False | False | True | True |
| amplification | 2.5 | 2.5 | 2.0 | 0.0 |

**Resultados experimentales.**
- **GraphKNN mejora al original en los cuatro escenarios** (p < 0,001): NDCG@10 ×2,2 en Last.fm, ×2,8 en
  ML-100K, ×4,1 en el corte temporal y ×5,7 en ML-1M.
- **Las correcciones no suman siempre.** El coseno por sí solo (C2) empeora en Last.fm (p < 0,001). El
  IUF (C5) empeora en ML-100K y ML-1M (p = 0,035 y 0,004) y mejora en Last.fm (p < 0,001). La
  amplificación (C6) no es significativa salvo en Last.fm (p = 0,027).
- **Lo que más aporta es usar k vecinos (C3)**, junto con no inventar vecinos y completar con
  popularidad (C1).
- **Parámetros elegidos en validación:** ML-100K y ML-1M coinciden (k = 50, shrink = 50, sin IUF,
  ρ = 2,5); Last.fm prefiere IUF y k = 100; el corte temporal, k = 400 con IUF y ρ = 0. El preset de la
  CLI toma el valor de la mayoría en los tres datasets principales: **k = 50, shrink = 50, sin IUF,
  ρ = 2,5** (`src/graphinsight/presets.py`).

## 4. Re-comparación con todos los modelos (ronda 2)

Fuente: `results/*_v2/` (`experiments/configs/*_v2.json`). Los modelos deterministas reproducen la
ronda 1 al cuarto decimal (verificado: MostPop, Original, UserKNN, ItemKNN, P3alpha, RP3beta, EASE e
iALS dan las mismas cifras).

| Escenario | GraphKNN NDCG@10 | Puesto | Mejor modelo | Δ vs mejor | p vs mejor (Holm) | Δ vs UserKNN | p vs UserKNN (Holm) |
|---|---|---|---|---|---|---|---|
| MovieLens 100K | 0.1412 | 5 / 13 | iALS (0.1517) | -0.0104 | 0.077 | +0.0011 | 0.367 |
| MovieLens 1M | 0.1082 | 5 / 13 | EASE (0.1142) | -0.0060 | <0.001 | +0.0012 | 0.160 |
| Last.fm 2K | 0.2557 | 7 / 13 | LightGCN (PyTorch) (0.2880) | -0.0324 | <0.001 | +0.0180 | <0.001 |
| ML-1M corte temporal global | 0.2099 | 3 / 11 | LightGCN (PyTorch) (0.2181) | -0.0082 | 0.039 | +0.0055 | 0.112 |

NDCG@10 de todos los modelos en los cuatro escenarios: `results/tables/compact_ndcg10_v2.md`.

**Resultados experimentales.**
- GraphKNN **no es el mejor modelo en ningún escenario**. Queda 5.º en ML-100K y ML-1M, 7.º en Last.fm
  y 3.º en el corte temporal.
- La distancia al mejor es pequeña salvo en Last.fm. En ML-100K no es significativa (−0,010; p = 0,077).
  En ML-1M es de −0,006 frente a EASE (p < 0,001) y en el corte temporal de −0,008 frente a LightGCN
  (PyTorch) (p = 0,039). En Last.fm está a −0,032 de LightGCN (p < 0,001).
- Frente a UserKNN (la versión anterior "mejorada" del original, sin respaldo, IUF ni amplificación),
  GraphKNN solo es significativamente mejor en Last.fm (+0,018, p < 0,001). En los otros tres escenarios
  la mejora es de +0,001 a +0,006 y no significativa (p de 0,11 a 0,37).

**Recomendación.** Si se quiere conservar la lógica del original (clientes parecidos que recomiendan y
`SimilarUsers.csv`), usar `graphknn` en lugar de `original`. Para la mejor precisión media, el valor por
defecto sigue siendo EASE (`docs/DECISION_MODELO_POR_DEFECTO.md`).

## 5. Uso

```bash
graphinsight recommend --input data/sample/dataset.csv --algorithm graphknn --k 10
```

- `Recommendations.csv`: k productos para **todos** los usuarios, con `puntuacion_<n>`. Una puntuación 0
  indica que el producto entra por el respaldo de popularidad (ningún vecino lo tiene).
- `SimilarUsers.csv`: los k vecinos de cada usuario, **de más a menos parecido**. Los usuarios sin
  ningún producto en común con nadie no aparecen (no tienen vecinos).

Desde Python: `graphinsight.recommend(df, "graphknn", k=10)` devuelve `result.recommendations` y
`result.similar_users`; los parámetros del preset se pueden cambiar en la misma llamada
(`graphinsight.recommend(df, "graphknn", k=10, neighbors=20)`) o construyendo el modelo con
`graphinsight.models.neighborhood.graph_knn(**params)`.

## 6. Limitaciones

- Sigue siendo **O(|U|²)** en el número de usuarios, como el original (`docs/EXPERIMENTOS.md`,
  escalabilidad).
- El mejor ajuste depende del dataset (§3): con datos nuevos conviene re-ajustarlo con
  `experiments/run_benchmark.py`.
- Datasets proxy (MovieLens, Last.fm): confirmar con los datos reales (roadmap R1).

## Referencias

- Breese, J. S., Heckerman, D., Kadie, C. (1998). *Empirical Analysis of Predictive Algorithms for
  Collaborative Filtering.* UAI 1998. https://arxiv.org/abs/1301.7363
- Herlocker, J. L., Konstan, J. A., Borchers, A., Riedl, J. (1999). *An algorithmic framework for
  performing collaborative filtering.* SIGIR. https://doi.org/10.1145/312624.312682
