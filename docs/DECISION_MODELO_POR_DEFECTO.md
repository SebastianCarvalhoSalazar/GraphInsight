# Decisión: modelo por defecto

**Estado:** aceptada por el mantenedor e implementada (roadmap A1). En `src/graphinsight/service.py`,
`DEFAULT_ALGORITHM = 'ease'` para la CLI, la GUI y la API de Python (`graphinsight.recommend`); si el
catálogo supera `EASE_MAX_ITEMS = 10_000` productos, el log sugiere `--algorithm itemknn` (no cambia de
modelo automáticamente). Hasta la versión 0.2, la API histórica (`RSystem.recommend`, hoy en `legacy/`)
conservaba `'original'` como valor por defecto; desde la reorganización 0.3 la API también usa EASE.
Pendiente: validar con los datos reales (riesgo 1, roadmap R1).
**Decisión:** **EASE** (`--algorithm ease`, λ = 500), con dos salvaguardas:
- **Catálogo grande:** si tiene más de ~10⁴ productos, usar **ItemKNN** (`--algorithm itemknn`).
- **Respaldo:** popularidad para los usuarios sin historia.

Todas las cifras de este documento salen de `results/` y están explicadas en `docs/EXPERIMENTOS.md`.
Las afirmaciones marcadas como *estimación* o *interpretación* no están medidas directamente.

## 1. Requisitos de un modelo por defecto

Un valor por defecto debe funcionar bien **sin ajuste**, con datos que no conocemos. Por eso no basta
con ganar en un dataset. Se evaluó a cada candidato con estos criterios, en orden de importancia:

1. **Precisión consistente** en los cuatro escenarios evaluados: ML-100K, ML-1M y Last.fm con *holdout*
   por usuario, y ML-1M con corte temporal global.
2. **Robustez con pocos datos** (*sparsity*, usuarios con poca historia), habitual en un despliegue
   nuevo.
3. **Robustez de los hiperparámetros:** cuánto se pierde con el valor fijo del preset.
4. **Coste y escalabilidad** para catálogos de tamaño pequeño o medio.
5. **Reproducibilidad y explicabilidad**: el mismo resultado en cada ejecución (hallazgo F06) y una
   recomendación que se pueda justificar.
6. **Diversidad**: cobertura y novedad. Es un criterio secundario.

## 2. Candidatos y evidencia

### 2.1 Precisión: NDCG@10 en test, en % del mejor modelo de cada escenario

Entre paréntesis, la comparación con el mejor modelo de ese escenario (Wilcoxon pareado + Holm):
"empate" significa p ≥ 0,05.

| Modelo | ML-100K | ML-1M | Last.fm | ML-1M temporal global | Media | Mejor o empatado |
|---|---|---|---|---|---|---|
| **EASE** | 96,3 % (empate) | **100 %** | 93,7 % (p < 10⁻¹⁰) | 98,3 % (empate) | **97,1 %** | **3 de 4** |
| ItemKNN | 96,3 % (empate) | 94,8 % (p < 10⁻⁸) | 91,3 % (p < 10⁻²⁰) | **100 %** | 95,6 % | 2 de 4 |
| RP3beta | 93,8 % (empate) | 95,5 % (p < 10⁻⁸) | 91,4 % (p < 10⁻²²) | 98,6 % (empate) | 94,8 % | 2 de 4 |
| UserKNN | 92,4 % (p = 0,046) | 93,7 % (p < 10⁻¹³) | 82,5 % (p < 10⁻⁵⁸) | 97,0 % (empate) | 91,4 % | 1 de 4 |
| iALS | **100 %** | 88,9 % (p < 10⁻¹⁴) | 90,0 % (p < 10⁻²³) | 80,5 % (p < 10⁻¹⁰) | 89,8 % | 1 de 4 |
| LightGCN | 92,8 % (p = 0,046) | 90,7 % (p < 10⁻⁸) | **100 %** | no evaluado | — | 1 de 3 |
| MostPop | 52,6 % | 69,3 % | 30,5 % | 91,5 % | 61,0 % | 0 de 4 |
| Original | 33,7 % | 16,7 % | 40,2 % | 24,1 % | 28,7 % | 0 de 4 |

**Resultado.**
- **EASE tiene la mejor media (97,1 %)** y es el mejor o está empatado con el mejor en 3 de los 4
  escenarios.
- **Su peor caso es Last.fm (93,7 %)**, donde gana LightGCN.
- **iALS gana en ML-100K, pero es el más irregular.** En el corte temporal global cae al 80,5 % y queda
  por debajo de MostPop.

### 2.2 Robustez con pocos datos

NDCG@10 en test al conservar solo el 10 % de las interacciones de train (hiperparámetros sin volver a
ajustar). Entre paréntesis, el valor con el 25 %.

| Modelo | ML-100K | ML-1M | Last.fm |
|---|---|---|---|
| MostPop (referencia) | 0,048 (0,048) | 0,041 (0,045) | 0,054 (0,062) |
| **EASE** | 0,042 (0,057) | 0,039 (0,045) | 0,051 (**0,100**) |
| UserKNN | 0,045 (0,059) | 0,040 (0,045) | 0,052 (0,094) |
| iALS | 0,046 (0,056) | 0,035 (0,041) | 0,049 (0,082) |
| ItemKNN | **0,018** (0,030) | **0,012** (0,040) | **0,013** (0,061) |
| RP3beta | **0,016** (0,038) | **0,008** (0,040) | **0,019** (0,063) |

**Resultado.**
- **EASE degrada de forma gradual:** con el 10 % de los datos queda a menos de 0,006 de MostPop en los
  tres datasets.
- **ItemKNN y RP3beta se hunden con el 10 % de los datos**, por debajo de la mitad de MostPop.
- En usuarios con 1–5 interacciones, EASE obtiene 0,153 (ML-100K), 0,133 (ML-1M) y 0,263 (Last.fm),
  frente a 0,000–0,026 de MostPop (`*_cold_start.md`).

**Interpretación.** Un modelo por defecto se usará a menudo con poca historia. La fragilidad de
ItemKNN y RP3beta en ese régimen es el principal argumento contra elegirlos como opción general, a
pesar de que son más baratos.

### 2.3 Robustez de los hiperparámetros del preset

NDCG@10 de validación con el valor fijo del preset (`src/graphinsight/presets.py`), frente al mejor de la
rejilla de cada dataset.

| Modelo (preset) | ML-100K | ML-1M | Last.fm |
|---|---|---|---|
| EASE (λ = 500) | −0,0 % | −1,1 % | −6,6 % |
| ItemKNN (k = 500, shrink = 0) | −0,4 % | −0,0 % | −0,0 % |
| RP3beta (α = 0,4, β = 0,6, k = 500) | −0,9 % | −0,0 % | −4,0 % |

En toda la rejilla, EASE varía un 13–19 % entre su peor y su mejor λ. RP3beta varía un 27–54 %
(`docs/EXPERIMENTOS.md` §3.3).

**Resultado.**
- **EASE tiene un único hiperparámetro.**
- **Con el λ fijo pierde hasta un 6,6 % en Last.fm**, donde el mejor λ es 100. El λ óptimo crece con el
  tamaño de los datos: 100, 500 y 2.000.

**Recomendación.** Volver a ajustar λ con los datos reales usando `experiments/run_benchmark.py`. Son
8 valores y cada ajuste tarda segundos.

### 2.4 Coste y escalabilidad

Datos sintéticos, 1 hilo de CPU (`results/scalability/`).

| Escala | EASE | ItemKNN | RP3beta | iALS |
|---|---|---|---|---|
| 64.000 usuarios, 2.000 ítems (entrenar + top-10 para todos) | 1,9 s | 2,1 s | 1,8 s | 25,6 s |
| 8.000 usuarios, 8.000 ítems | **17,7 s** | 2,0 s | 1,0 s | 6,1 s |
| Entrenamiento en ML-1M (6.038 × 3.456) | 2,3 s | 0,4 s | 0,5 s | 7,8 s |

**Resultado.**
- **EASE escala bien con los usuarios y mal con los ítems.** Pasar de 4.000 a 8.000 ítems multiplica su
  entrenamiento por 6,2.
- **Su implementación (`src/graphinsight/models/linear.py`) mantiene a la vez tres matrices densas de
  |I| × |I|** en float64 (XᵀX, su inversa y B).

**Estimación** a partir de esa implementación: unos 24·|I|² bytes de memoria pico, es decir, ~1,5 GB
con 8.000 ítems y ~2,4 GB con 10.000. Extrapolando el crecimiento cúbico, más de 30 s de entrenamiento
con 10.000 ítems. Por eso el umbral para pasar a ItemKNN se fija en ~10⁴ ítems.

El caso de uso del repositorio (`data/sample/dataset.csv`: 998 clientes, 20 productos) está muy por debajo
de ese límite.

### 2.5 Reproducibilidad y explicabilidad

| Modelo | Determinista | Explicación de una recomendación |
|---|---|---|
| EASE | **sí**: solución cerrada, sin semillas | suma de pesos ítem-ítem `B[j, i]` de los productos que el usuario ya tiene; los pesos pueden ser negativos |
| ItemKNN, RP3beta | sí | "porque compraste X", con similitudes no negativas: la más directa |
| iALS, LightGCN | no: dependen de la semilla (desviación entre semillas de 0,0005 a 0,0024 en NDCG@10) | factores latentes, difíciles de explicar |

Con el desempate determinista de `src/graphinsight/models/base.py`, EASE da exactamente la misma salida en
cada ejecución. Es lo que exige el hallazgo F06.

### 2.6 Diversidad (criterio secundario)

Cobertura@10 / novedad@10 en test:

| Modelo | ML-100K | ML-1M | Last.fm |
|---|---|---|---|
| EASE | 0,164 / 2,33 | 0,171 / 2,36 | 0,293 / 3,85 |
| ItemKNN | 0,257 / 2,60 | 0,195 / 2,24 | 0,429 / 4,19 |
| iALS | 0,309 / 2,92 | 0,228 / 2,91 | 0,315 / 4,43 |
| Original | 0,453 / 4,20 | 0,414 / 5,21 | 0,721 / 5,13 |

**Resultado.** EASE es de los modelos más concentrados en lo popular (Gini@10 entre 0,93 y 0,97). Es
su punto débil. Si la diversidad es un objetivo de negocio, puede compensarse con un re-ranking
(roadmap A4), aunque eso no está evaluado aquí.

## 3. Decisión y alternativas descartadas

| Candidato | Veredicto | Motivo principal |
|---|---|---|
| **EASE** | **elegido** | mejor precisión media (97,1 %), mejor o empatado en 3 de 4 escenarios, robusto con pocos datos, un hiperparámetro, determinista, entrena en segundos con menos de ~10⁴ ítems |
| ItemKNN | **respaldo para catálogos grandes** | barato y escalable, la explicación más simple, mejor en el corte temporal; pero se hunde con pocos datos (§2.2) |
| RP3beta | descartado | muy sensible a α y β (27–54 %) y frágil con pocos datos |
| iALS | descartado | irregular: el mejor en ML-100K, pero por debajo de MostPop en el corte temporal global; además no es determinista |
| LightGCN | descartado como valor por defecto | gana solo en Last.fm; entrenarlo cuesta entre 145 y 680 veces más que EASE; no es determinista |
| UserKNN | descartado | inferior a EASE en todos los escenarios; cuadrático en el nº de usuarios (193 s con 64.000) |
| Original | se mantiene solo por compatibilidad | 28,7 % del mejor de media; por debajo de MostPop en 3 de 4 escenarios |

### Riesgos y cómo mitigarlos

1. **Los datasets son proxies.** MovieLens y Last.fm no son compras. *Mitigación:* repetir el benchmark con
   los datos reales antes de usarlo en producción (roadmap R1, pendiente). El criterio
   de aceptación es que EASE supere a MostPop y al original con p < 0,05 en un split temporal.
2. **λ fijo:** puede costar hasta un 6,6 % (§2.3). *Mitigación:* ajustarlo con los datos reales.
3. **Catálogos grandes:** el coste crece con |I|³ y la memoria con |I|². *Mitigación:* usar ItemKNN a
   partir de ~10⁴ ítems; la CLI y la GUI lo sugieren en el log por encima de 10.000 productos.
4. **Sesgo de popularidad:** cobertura baja (§2.6). *Mitigación:* re-ranking opcional (roadmap A4).
5. **Interfaz.** Cambiar el valor por defecto cambia la salida de la CLI y la GUI. Con EASE no se
   genera `SimilarUsers.csv`, que es propio del algoritmo original. *Mitigación (aplicada):*
   `--algorithm original` sigue disponible; el cambio se anuncia en el README (sección de salida); un
   `SimilarUsers.csv` previo no se borra y el log avisa de que no se actualiza.

## 4. Cómo verificarlo

```bash
python experiments/run_benchmark.py --config experiments/configs/<tu_dataset>.json
python experiments/make_tables.py        # compara EASE, ItemKNN, MostPop y el original
```
