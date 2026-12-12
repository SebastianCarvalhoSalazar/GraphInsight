# GraphKNN: el algoritmo original, corregido

**Qué es.** GraphKNN (`--algorithm graphknn`) es el algoritmo original de `RSystem.py` con sus defectos
corregidos. Conserva la idea: vecinos en el grafo usuario–producto que "votan" por los productos que
tienen y el usuario no. Cambia cómo se mide el parecido, cuántos vecinos se usan, cuánto vale cada voto
y qué pasa cuando no hay evidencia.

`--algorithm original` y `RSystem.recommend()` siguen dando el algoritmo histórico, sin cambios, para no
romper la interfaz ni la reproducibilidad de los resultados anteriores.

## 1. Revisión del algoritmo original

**Hechos (verificados en código y con pruebas, `docs/AUDITORIA.md`).** Los errores de implementación ya
estaban corregidos (F01, F06–F11, F13, F15). Lo que quedaba eran defectos del *algoritmo*, que se
conservaron a propósito en `original`:

| Hallazgo | Defecto | Evidencia |
|---|---|---|
| F02 | usuarios **omitidos** si sus vecinos no tienen productos nuevos | 6 de 998 en `input/dataset.csv` |
| F03 | sin productos en común con nadie, **todos** los usuarios son vecinos | recomienda el catálogo de todos sin evidencia |
| F04 | la "similitud" es un **conteo sin normalizar** `|N(u)∩N(v)|/|P|` | vecinos en el percentil 94 de actividad (ML-100K) |
| F05 / F17 | vecindario = **todos los empatados en el máximo** | 71 % / 75 % / 59 % de usuarios con un solo vecino; empates masivos en el top-10 |
| — | cada vecino vale 1, sea muy o poco parecido | puntuaciones enteras y pequeñas |

**Bug nuevo encontrado en esta revisión.** `--algorithm userknn` fallaba con `ValueError: kth out of
bounds` si había menos usuarios que vecinos pedidos (k = 50). Corregido en
`graphinsight/models/neighborhood.py` (`k = min(k, nº de usuarios)`), con prueba de regresión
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

<!-- TABLA: corrections.md -->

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
  ρ = 2,5** (`graphinsight/presets.py`).

## 4. Re-comparación con todos los modelos (ronda 2)

Fuente: `results/*_v2/` (`experiments/configs/*_v2.json`). Los modelos deterministas reproducen la
ronda 1 al cuarto decimal (verificado: MostPop, Original, UserKNN, ItemKNN, P3alpha, RP3beta, EASE e
iALS dan las mismas cifras).

<!-- TABLA: graphknn_v2.md -->

**Resultados experimentales.**
- GraphKNN **no es el mejor modelo** en ningún escenario, pero queda cerca: la diferencia con el mejor
  no es significativa en ML-100K y es de 0,007 en el corte temporal. En Last.fm está a 0,032 de LightGCN.
- Frente a UserKNN (la versión anterior "mejorada" del original, sin respaldo, IUF ni amplificación),
  GraphKNN solo es significativamente mejor en Last.fm.

**Recomendación.** Si se quiere conservar la lógica del original (clientes parecidos que recomiendan y
`SimilarUsers.csv`), usar `graphknn` en lugar de `original`. Para la mejor precisión media, el valor por
defecto sigue siendo EASE (`docs/DECISION_MODELO_POR_DEFECTO.md`).

## 5. Uso

```bash
python main.py --input input/dataset.csv --algorithm graphknn --k 10
```

- `Recommendations.csv`: k productos para **todos** los usuarios, con `puntuacion_<n>`. Una puntuación 0
  indica que el producto entra por el respaldo de popularidad (ningún vecino lo tiene).
- `SimilarUsers.csv`: los k vecinos de cada usuario, **de más a menos parecido**. Los usuarios sin
  ningún producto en común con nadie no aparecen (no tienen vecinos).

Desde Python: `RecomendationSystem()._predict_graphknn(df, k=10, details=True)` o
`RecomendationSystem().recommend(df, 'graphknn', k=10)`; los parámetros se pueden cambiar con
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
