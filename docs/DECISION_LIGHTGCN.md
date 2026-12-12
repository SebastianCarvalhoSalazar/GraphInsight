# LightGCN con PyTorch: ¿vale la pena incluirlo?

**Pregunta.** LightGCN (He et al., SIGIR 2020) es el modelo más preciso en Last.fm, pero en la ronda 1
era el más caro de entrenar (implementación propia en NumPy/SciPy). ¿Una biblioteca de deep learning lo
hace viable? Aquí se separan **hechos** (medidos y comprobados con pruebas), **resultados experimentales**
(benchmark con el protocolo de `docs/EXPERIMENTOS.md`) y **recomendación**.

## 1. Qué se hizo

- `graphinsight/models/lightgcn_torch.py` (`LightGCNTorch`, registro `lightgcn_torch`): **la misma
  formulación** que la versión NumPy (`graph.LightGCN`): Â = D^-1/2 A D^-1/2, media de las capas
  0..K, pérdida BPR + L2 sobre los embeddings iniciales del lote, Adam, inicialización N(0, 0,1²) y el
  mismo muestreo de negativos con el generador de NumPy. Solo cambia el cálculo: productos dispersos y
  gradientes de PyTorch (Paszke et al. 2019, arXiv:1912.01703).
- Dos optimizaciones que **no cambian el resultado** (`fast=True`, por defecto):
  1. Â es simétrica, así que el gradiente de Â·E es Â·G. Con autograd estándar PyTorch transpone la
     matriz CSR en cada paso (incluye una ordenación); una `autograd.Function` propia reutiliza Â.
  2. `index_select` en lugar de indexación avanzada (su gradiente no ordena índices en CPU).
  Ambas se encontraron con el profiler de PyTorch (`aten::sort` dominaba el paso hacia atrás).
- PyTorch es una **dependencia opcional** (`requirements-dl.txt`). El módulo se importa sin PyTorch;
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

<!-- RESULTADOS -->

## 6. Decisión

<!-- DECISION -->

## Referencias

- He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., Wang, M. (2020). *LightGCN: Simplifying and Powering
  Graph Convolution Network for Recommendation.* SIGIR. https://arxiv.org/abs/2002.02126
- Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme, L. *BPR: Bayesian Personalized Ranking
  from Implicit Feedback.* UAI 2009. https://arxiv.org/abs/1205.2618
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.*
  arXiv:1912.01703. https://arxiv.org/abs/1912.01703
