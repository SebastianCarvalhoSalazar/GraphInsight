# LightGCN con PyTorch: ¿vale la pena incluirlo?

**Pregunta.** LightGCN (He et al., SIGIR 2020) es el modelo más preciso en Last.fm, pero en la ronda 1
era el más caro de entrenar (implementación propia en NumPy/SciPy). ¿Una biblioteca de deep learning lo
hace viable? Aquí se separan **hechos** (medidos y comprobados con pruebas), **resultados experimentales**
(benchmark con el protocolo de `docs/EXPERIMENTOS.md`) y **recomendación**.

## 1. Qué se hizo

- `src/graphinsight/models/lightgcn_torch.py` (`LightGCNTorch`, registro `lightgcn_torch`): **la misma
  formulación** que la versión NumPy (`graph.LightGCN`): Â = D^-1/2 A D^-1/2, media de las capas
  0..K, pérdida BPR + L2 sobre los embeddings iniciales del lote, Adam, inicialización N(0, 0,1²) y el
  mismo muestreo de negativos con el generador de NumPy. Solo cambia el cálculo: productos dispersos y
  gradientes de PyTorch (Paszke et al. 2019, arXiv:1912.01703).
- Dos optimizaciones que **no cambian el resultado** (`fast=True`, por defecto):
  1. Â es simétrica, así que el gradiente de Â·E es Â·G. Con autograd estándar PyTorch transpone la
     matriz CSR en cada paso (incluye una ordenación); una `autograd.Function` propia reutiliza Â.
  2. `index_select` en lugar de indexación avanzada (su gradiente no ordena índices en CPU).
  Ambas se encontraron con el profiler de PyTorch (`aten::sort` dominaba el paso hacia atrás).
- PyTorch es una **dependencia opcional** (extra `dl`: `pip install -e ".[dl]"`). El módulo se importa sin PyTorch;
  solo `fit` lo exige, con un mensaje que indica cómo instalarlo.

## 2. Hechos: equivalencia (tests/test_lightgcn_torch.py, se omite sin PyTorch)

| Comprobación | Tolerancia | Resultado |
|---|---|---|
| Propagación, pérdida y gradiente frente a NumPy (K = 0, 1, 3; con y sin optimizaciones) | rtol 1e-5 (propagación), 1e-4 (gradiente); pérdida < 1e-5 | ✅ |
| Trayectoria de entrenamiento (3 épocas, misma semilla): embeddings, pérdida por época y top-5 | rtol 1e-3; pérdida < 1e-4; ≥ 95 % de posiciones iguales | ✅ |
| Propagación frente a una implementación independiente (`torch_geometric.nn.models.LightGCN` 2.8.1), K = 1–3 | rtol 1e-5 | ✅ |

En el benchmark, con la misma configuración, las dos versiones dan **el mismo NDCG@10 en test**
(ML-100K: 0,140835 en ambas, capas = 2, reg = 1e-3, 275 épocas).

## 3. Hechos: velocidad (máquina sin otra carga, CPU, sin GPU)

Fuente: `experiments/lightgcn_speed.py` → `results/lightgcn_speed.csv` (segundos por época, media de 3
épocas) y `results/lightgcn_step.csv` (un paso de entrenamiento). Aceleración = NumPy / PyTorch.

| Dataset | NumPy (s/época) | PyTorch estándar, 1 hilo | **PyTorch optimizado, 1 hilo** | optimizado, 2 hilos | optimizado, 4 hilos |
|---|---|---|---|---|---|
| ML-100K | 0,182 | ×1,13 | **×2,82** | ×3,09 | ×5,19 |
| ML-1M | 4,656 | ×0,36 | **×2,45** | ×4,07 | ×6,42 |
| Last.fm 2K | 0,301 | ×0,83 | **×2,35** | ×3,41 | ×4,17 |

Un paso de entrenamiento en ML-1M (3 capas, lote de 8192): NumPy 78 ms; PyTorch optimizado 29,6 ms (1
hilo) y 10,7 ms (4 hilos); **torch_geometric 1112 ms (1 hilo) y 455 ms (4 hilos)**, es decir, de 6 a
14 veces más lento que NumPy en CPU, usado con la lista de aristas (`edge_index`); no se probó con matriz
dispersa.

**Lectura.**
- Cambiar de biblioteca **no basta**: con autograd estándar PyTorch es *más lento* que NumPy en ML-1M y
  Last.fm. La mejora viene de aprovechar la simetría de Â, como ya hacía la derivación manual en NumPy.
- Con 1 hilo, la versión optimizada es 2,3–2,8 veces más rápida que NumPy; con 4 hilos, 4,2–6,4 veces.
  La versión NumPy solo se midió con 1 hilo.
- **No se midió en GPU** (el entorno no tiene). El código acepta `device="cuda"`, sin validar.

## 4. Hechos: coste de instalación (`results/lightgcn_footprint.json`)

| Paquete | Tamaño en disco (Linux x86_64, `du -sm`) |
|---|---|
| Dependencias base (numpy, scipy, pandas, networkx) | 275 MB |
| torch 2.15.0 desde PyPI, con bibliotecas CUDA | **5232 MB** |
| torch_geometric 2.8.1 | 12 MB (no se usa en el modelo; solo en la prueba de contraste) |

La rueda solo-CPU de `download.pytorch.org` es más pequeña, pero ese servidor no era accesible desde el
entorno de pruebas: **su tamaño no se midió**.

## 5. Resultados experimentales: precisión (ronda 2)

Protocolo de `docs/EXPERIMENTOS.md`: los hiperparámetros se eligen en validación y se reportan en test,
con 3 semillas; Wilcoxon pareado por usuario + Holm. Rejilla de LightGCN (PyTorch): capas 1–3 ×
reg {1e-4, 1e-3} × épocas cada 25 (hasta 600; 400 en ML-1M), más amplia que la de NumPy en la ronda 1
gracias a la velocidad. Fuente: `results/*_v2/`, tablas `results/tables/*_v2_main.md`.

| Escenario | LightGCN (PyTorch) NDCG@10 | Puesto | Mejor otro modelo (sin LightGCN NumPy) | p (Holm) | Configuración elegida | Entrenar (s): LightGCN (PyTorch) / EASE |
|---|---|---|---|---|---|---|
| MovieLens 100K | 0,1408 ± 0,0015 | 6.º de 13 | iALS 0,1517 (mejor) | 0,070 frente a iALS | 2 capas, reg 1e-3, 275 épocas | 17,7 / 0,17 |
| MovieLens 1M | 0,1084 ± 0,0007 | 3.º de 13 | EASE 0,1142 (mejor) | < 0,001 frente a EASE | 2 capas, reg 1e-3, 200 épocas | 166,2 / 2,24 |
| Last.fm 2K | **0,2880 ± 0,0009** | **1.º de 13** | EASE 0,2698 | < 0,001 | 3 capas, reg 1e-3, 500 épocas | 62,0 / 1,08 |
| ML-1M corte temporal global | **0,2181 ± 0,0003** | **1.º de 11** | ItemKNN 0,2107 | 0,039 | 3 capas, reg 1e-3, **15 épocas** | 15,9 / 2,43 |

**Resultados experimentales.**
- **Misma precisión que la versión NumPy** cuando la configuración elegida coincide (ML-100K: 0,1408 en
  las dos; Last.fm: 0,2880 en las dos, con 300 épocas en NumPy y 500 en PyTorch, diferencia de 0,00006).
- **En ML-1M la rejilla más amplia mejora a LightGCN** (0,1036 → 0,1084), pero sigue por debajo de EASE
  (p < 0,001).
- **Gana en 2 de 4 escenarios** (Last.fm y el corte temporal global, con p < 0,05 frente al siguiente
  modelo distinto de LightGCN). En ML-100K no se distingue del mejor (p = 0,070). En ML-1M pierde frente a EASE.
- **El número de épocas óptimo cambia mucho según los datos**: 15 en el corte temporal, 200–275 en
  MovieLens, 500 en Last.fm. En el corte temporal la validación cae de 0,2014 (15 épocas) a 0,1663
  (400 épocas). Una primera corrida con puntos de control desde la época 25 eligió justo el borde
  (0,2166 en test; se conserva en `results/ml1m_global_temporal_v2_rejilla25/`). Por eso se repitió
  con puntos de control desde la época 5.
- **Sigue siendo caro frente a EASE:** entrena entre 6,5 y unas 100 veces más lento, sin contar la búsqueda
  de hiperparámetros (6 configuraciones con hasta 400–600 épocas cada una). Los tiempos de la tabla se
  midieron con 4 corridas en paralelo en 4 núcleos (1 hilo, o 2 en ML-1M); la comparación de velocidad
  controlada es la de la §3.
- **Amenaza a la validez:** datasets proxy (no son compras); rejilla limitada a dim = 64 y lr = 0,005.

## 6. Decisión

**Recomendación: incluirlo como modelo opcional para evaluar con los datos reales, no como valor por
defecto ni como opción fija de la CLI.**

Por qué sí incluirlo:
- Es el modelo más preciso en los dos escenarios más exigentes (el más disperso y el corte temporal
  sin fuga), con significancia.
- Con PyTorch es viable: 2,3–2,8 veces más rápido que NumPy con 1 hilo y 4,2–6,4 veces con 4 hilos, con
  resultados equivalentes (pruebas en la §2).
- No rompe nada: PyTorch es opcional (extra `dl`); sin él, el resto funciona y sus pruebas
  se omiten.

Por qué no como valor por defecto ni como preset de la CLI:
- EASE gana o empata en 2 de 4 escenarios y entrena en segundos sin dependencias extra.
- El número de épocas óptimo va de 15 a 500 según los datos. Con un valor fijo el modelo puede quedar
  muy por debajo de su óptimo (en el corte temporal, la validación con 400 épocas es un 17 % peor).
  Necesita elegir las épocas en validación con cada dataset.
- Instalar PyTorch desde PyPI ocupa unos 5,2 GB frente a 275 MB del resto. La rueda solo-CPU es menor,
  pero no se midió.

**Cómo usarlo hoy.** Con el extra `dl` instalado, añadir a una configuración de
`experiments/run_benchmark.py` el bloque de `"LightGCN (PyTorch)"` de `experiments/configs/*_v2.json`.
La validación elige capas, regularización y épocas.

**Qué cambiaría la decisión** (roadmap R4):
1. Con los datos reales (R1), LightGCN supera a EASE con p < 0,05 en el protocolo temporal.
2. Hay *early stopping* sobre un conjunto de validación dentro de `fit`, para no fijar las épocas a
   mano.

Con las dos cosas, tendría sentido un preset `lightgcn` en la CLI. Una GPU solo cambiaría el tiempo de
entrenamiento, no la precisión, y no se midió.

**Otras conclusiones:**
- `torch_geometric` no aporta velocidad en CPU para este modelo (6–14 veces más lento que NumPy en un
  paso). Solo se usa como contraste en las pruebas.
- La versión NumPy se conserva como referencia sin dependencias.

## Referencias

- He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., Wang, M. (2020). *LightGCN: Simplifying and Powering
  Graph Convolution Network for Recommendation.* SIGIR. https://arxiv.org/abs/2002.02126
- Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme, L. *BPR: Bayesian Personalized Ranking
  from Implicit Feedback.* UAI 2009. https://arxiv.org/abs/1205.2618
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.*
  arXiv:1912.01703. https://arxiv.org/abs/1912.01703
