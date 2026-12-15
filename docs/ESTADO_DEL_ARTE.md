# Revisión científica y estado del arte

> **Cómo leer este documento.** Las referencias se verificaron contra fuentes oficiales de metadatos
> (API REST de Crossref para DOIs y API de arXiv), con el script `experiments/verify_references.py`. El
> resultado está en `results/references_verification.json` (39/39 verificadas; las de datasets se citan en `docs/DATASETS.md`). Cuando arXiv no confirma
> la conferencia, se cita solo el preprint. Las afirmaciones sobre el contenido de un paper se apoyan en su
> abstract oficial o en el texto del paper. Las fórmulas que se implementaron (LightGCN, EASE, RP3β, y IUF y amplificación de
> GraphKNN) se cotejaron con el PDF original. Las conclusiones sobre *este* repositorio salen de nuestros experimentos
> (`docs/EXPERIMENTOS.md`), no de la literatura.

## 1. Revisión crítica del algoritmo actual

### 1.1 Formulación implementada (RSystem.py, commit `90fead8`; hoy en `legacy/RSystem.py`)

Sean `U` los usuarios, `P` los productos y `N(u) ⊆ P` los productos del usuario `u` en el grafo
bipartito no ponderado `G = (U ∪ P, E)`.

1. **Similitud.** `sim(u, v) = |N(u) ∩ N(v)| / |P|`.
2. **Vecindario.** `V(u) = argmax_{v ≠ u} sim(u, v)`, con **todos** los empatados en el máximo.
3. **Puntuación.** `score(u, i) = |{v ∈ V(u) : i ∈ N(v)}|` para `i ∉ N(u)`. El orden es descendente y
   los empates quedan en el orden de iteración de un `set`.

Es un **filtrado colaborativo basado en usuarios** (*user-based CF*), en la línea del marco de
vecindarios de Herlocker et al. (SIGIR 1999). Frente a ese marco presenta cuatro desviaciones, que
verificamos experimentalmente (`docs/AUDITORIA.md`):

| Aspecto | Formulación clásica | Implementación del repo | Consecuencia medida |
|---|---|---|---|
| Similitud | normalizada por la actividad de *cada* par (coseno, Jaccard, Pearson) | dividida por la constante `|P|`: equivale al conteo bruto de co-ocurrencias | los vecinos elegidos están en el **percentil 94 de actividad** (ML-100K, F04) |
| Vecindario | top-k, con k como hiperparámetro | todos los empatados en el máximo: de 1 a 241 vecinos (F05) | la mayoría de usuarios tiene **un solo vecino**: 71 % (ML-100K), 75 % (ML-1M), 59 % (Last.fm) (`results/*/ties.json`) |
| Ponderación | Σ sim(u, v)·r(v, i) | cada vecino vale 1 | puntuaciones enteras y pequeñas, con **empates masivos** en el top-10 |
| Sin evidencia | sin recomendación o *fallback* explícito | si `max sim = 0`, todos los usuarios son vecinos (F03); si no hay ítems nuevos, el usuario se omite (F02) | comportamiento no documentado |

El nombre de la clase y el README hablan de "similitud". Matemáticamente, sin embargo, es una
**medida de co-ocurrencia no normalizada**, y por eso premia a los usuarios que más consumen: tienen
más probabilidad de compartir ítems con cualquiera.

### 1.2 Complejidad

- Construcción del grafo: `O(|V|·|E|)` en el original, porque cada nodo se buscaba en `df[...].values`.
  Medido: exponente empírico ≈ 1,8 (F10).
- Predicción: `O(|U|²·d̄)` intersecciones de conjuntos en Python. Medido: exponente ≈ 2,1. La versión
  vectorizada (`C = X·Xᵀ` por lotes) da resultados idénticos y es entre 30 y 70 veces más rápida en
  datos sintéticos de 1.000 a 16.000 usuarios (`docs/EXPERIMENTOS.md`, escalabilidad). Sigue siendo
  `O(|U|²)`: con 64.000 usuarios tarda 136 s. Para pasar de ~10⁵ usuarios hay que usar índices de
  vecinos aproximados (§3.10) o modelos ítem-ítem.

## 2. Enfoques candidatos

Para cada familia se resumen el fundamento, el problema que resuelve, ventajas y limitaciones,
requisitos, la diferencia con el algoritmo actual y su viabilidad aquí. En la columna "aquí", ✅ marca
lo implementado y evaluado en este repositorio y 📄 lo que solo se analiza.

### 2.1 User-based y item-based CF (vecindarios) ✅

- **Fundamento.** `score(u,i) = Σ_{v∈N_k(u)} s(u,v)·x_vi` (user-based; Herlocker et al., SIGIR 1999,
  doi:10.1145/312624.312682) o `score(u,i) = Σ_{j∈N(u)} s(j,i)` con los k ítems más similares a `i`
  (item-based; Sarwar et al., WWW 2001, doi:10.1145/371920.372071; Deshpande & Karypis, ACM TOIS 2004,
  doi:10.1145/963770.963776). `s` suele ser coseno con *shrinkage*.
- **Problema que resuelve.** Recomendación top-N interpretable a partir de co-ocurrencias.
- **Ventajas.** Sin entrenamiento iterativo, explicable ("porque viste X"). El item-based admite
  pre-cálculo y es estable, porque los ítems cambian menos que los usuarios.
- **Limitaciones.** Sensible a la sparsity. La similitud ítem-ítem cuesta `O(|I|²)` en memoria densa
  (aquí se dispersifica conservando top-k por ítem).
- **Diferencia con el actual.** Es la versión "correcta" de lo que el repo intenta: normaliza, usa
  top-k y pondera. La ablation (A1–A8) mide cada paso por separado.
- **Viabilidad.** Inmediata. `UserKNN` e `ItemKNN` están implementados en `src/graphinsight/models/neighborhood.py`.

### 2.2 Modelos lineales ítem-ítem: SLIM y EASE ✅ (EASE)

- **Fundamento.** Aprenden una matriz ítem-ítem `B` tal que `X ≈ X·B` con `diag(B) = 0`. SLIM
  (Ning & Karypis, ICDM 2011, doi:10.1109/ICDM.2011.134) usa regularización L1+L2 y no negatividad.
  EASE (Steck, WWW 2019, arXiv:1905.03375) usa solo L2, lo que da una **solución cerrada**,
  verificada en el paper: `P = (XᵀX + λI)⁻¹`, `B = I − P·diagMat(1 ⊘ diag(P))`.
- **Problema.** Capturar relaciones ítem-ítem positivas *y negativas* optimizando directamente la
  reconstrucción.
- **Ventajas.** Un solo hiperparámetro (λ) y un entrenamiento determinista. Según su abstract, supera
  a varios modelos profundos en la mayoría de los datasets públicos que evalúa.
- **Limitaciones.** Invertir una matriz `|I|×|I|` densa cuesta `O(|I|³)` en tiempo y `O(|I|²)` en
  memoria: inviable a partir de unas decenas de miles de ítems sin aproximaciones.
- **Diferencia.** Sustituye el vecindario de usuarios por un modelo global ítem-ítem aprendido.
- **Viabilidad.** Alta para catálogos de hasta ~10⁴ ítems. Ver la curva de escalabilidad en ítems
  (`results/scalability/items.csv`).

### 2.3 Factorización matricial implícita: iALS y BPR-MF ✅

- **Fundamento.** Representan usuarios e ítems con vectores latentes `p_u, q_i ∈ ℝ^f` y
  `score = p_uᵀq_i`. Koren, Bell & Volinsky (IEEE Computer 2009, doi:10.1109/MC.2009.263) es la
  referencia general.
  - **iALS** (Hu, Koren & Volinsky, ICDM 2008, doi:10.1109/ICDM.2008.22) minimiza
    `Σ_{u,i} c_ui (p_ui − x_uᵀy_i)² + λ(‖X‖² + ‖Y‖²)` con confianza `c_ui = 1 + α r_ui` sobre **todas**
    las celdas, resolviendo mínimos cuadrados alternados en forma cerrada.
  - **BPR** (Rendle et al., arXiv:1205.2618, UAI 2009 según el propio preprint) optimiza un criterio
    de ranking por pares, ajustado por SGD con muestreo.
- **Problema.** Generalizar más allá de co-ocurrencias directas (transitividad latente) y reducir la
  memoria a `O((|U|+|I|)·f)`.
- **Ventajas.** Escalan y permiten recuperación por producto interno con índices ANN. Rendle et al.
  (arXiv:2110.14037) muestran que iALS bien ajustado es *muy competitivo* en benchmarks donde se lo
  había reportado como débil. Rendle et al. (arXiv:2005.09683) muestran que un producto interno bien
  ajustado supera a similitudes aprendidas con MLP.
- **Limitaciones.** Más hiperparámetros (f, λ, α, iteraciones) y sensibilidad al ajuste. En BPR, el
  muestreo de negativos introduce varianza.
- **Viabilidad.** Alta. iALS está implementado de forma exacta en NumPy. BPR-MF corresponde a LightGCN
  con K=0.

### 2.4 Paseos aleatorios en el grafo: P3α, RP3β, Personalized PageRank ✅ (P3α, RP3β)

- **Fundamento.** Puntúan `i` según la probabilidad de alcanzarlo con un paseo aleatorio que parte de `u`.
  - **P3α** (Cooper et al., WWW 2014 Companion, doi:10.1145/2567948.2579244): paseo de 3 pasos
    u→i→v→j con probabilidades de transición elevadas a α.
  - **RP3β** (Paudel et al., ACM TiiS 2017, doi:10.1145/2955101) divide la puntuación por la
    popularidad del ítem destino elevada a β para contrarrestar el sesgo de popularidad (descripción
    verificada en Ferrari Dacrema et al., arXiv:1907.06902).
  - **Personalized PageRank** (Jeh & Widom, WWW 2003, doi:10.1145/775152.775191) generaliza a paseos de
    longitud arbitraria con reinicio.
  - **Pixie** (Eksombatchai et al., arXiv:1711.07601) es un sistema de paseos aleatorios desplegado en
    Pinterest, sobre un grafo de 3.000 millones de nodos según su abstract.
- **Problema.** Explotar la **conectividad de orden superior** del grafo bipartito sin entrenar.
- **Ventajas.** Es la familia más cercana al espíritu "graph-based" del repositorio. Los modelos son
  explicables, con 2–3 hiperparámetros, y β controla explícitamente el sesgo de popularidad.
- **Limitaciones.** La matriz ítem-ítem de transición es densa antes de truncarla a top-k.
- **Diferencia.** El algoritmo original es, de hecho, un paseo u→i→v→j "degenerado": solo considera el
  `v` de mayor co-ocurrencia y pesa todos los caminos por igual. P3α/RP3β agregan **todos** los caminos,
  ponderados por probabilidad.
- **Viabilidad.** Alta. Es la evolución natural del concepto actual (ver resultados).

### 2.5 Graph Neural Networks para CF: NGCF, LightGCN, UltraGCN ✅ (LightGCN)

- **NGCF** (Wang et al., SIGIR 2019, arXiv:1905.08108) propaga embeddings sobre el grafo usuario-ítem
  para codificar la "señal colaborativa" de orden superior, con transformaciones y no linealidades.
- **LightGCN** (He et al., SIGIR 2020, arXiv:2002.02126). Su abstract informa que la transformación de
  características y la activación no lineal "contribuyen poco" y pueden degradar el rendimiento. Por eso
  se queda solo con la agregación de vecinos. Verificado en el paper:
  `E^(k+1) = D^{-1/2} A D^{-1/2} E^(k)`, `E = Σ_k α_k E^(k)` con `α_k = 1/(K+1)`, entrenado con BPR.
  Como la propagación es lineal, `E = S·E⁽⁰⁾` con `S` simétrica. Eso permitió implementarlo en
  NumPy/SciPy sin un framework de deep learning: el gradiente es `S·∂L/∂E`, comprobado con diferencias
  finitas en `tests/test_models.py`.
- **UltraGCN** (Mao et al., CIKM 2021, arXiv:2110.15114) aproxima el límite de infinitas capas mediante
  una restricción en la pérdida, para acelerar la convergencia.
- **PinSage** (Ying et al., KDD 2018, arXiv:1806.01973) es una GCN a escala web basada en paseos
  aleatorios, desplegada en Pinterest.
- **Ventajas.** Embeddings que incorporan vecindarios multi-salto. Admiten atributos (PinSage) y
  recuperación ANN.
- **Limitaciones.** Coste de entrenamiento (una propagación completa por lote) y sensibilidad a
  hiperparámetros, épocas y semilla. **La evidencia sobre su superioridad no es concluyente**:
  - Ferrari Dacrema et al. (RecSys 2019, arXiv:1907.06902) solo pudieron reproducir 7 de 18 algoritmos
    neuronales, y 6 de esos 7 fueron superados a menudo por heurísticas simples de vecinos o de grafos.
  - Anelli et al. (arXiv:2308.00404, *reproducibility track* de RecSys '23) replican seis modelos de
    grafos y los comparan con CF tradicional. Encuentran que el rendimiento depende de las
    características del dataset.
- **Viabilidad aquí.** Técnica sí (implementado). **Justificación empírica: no** en estos datasets,
  como se ve en los resultados. Se mantiene como experimento, no como recomendación de producción.

### 2.6 Grafos heterogéneos y de conocimiento: KGAT 📄

- **Fundamento.** KGAT (Wang et al., KDD 2019, arXiv:1905.07854) combina el grafo usuario-ítem con un
  grafo de conocimiento (ítem–atributo) y modela conectividades de orden superior con atención.
- **Problema.** Incorporar información lateral (*side information*) y relaciones entre ítems, para
  mejorar precisión, diversidad y explicabilidad.
- **Requisitos.** Un grafo de conocimiento de calidad (atributos, entidades), que los datos de entrada
  del repositorio (`source;target`) **no tienen**.
- **Viabilidad.** Baja hoy. Requiere primero extender el esquema de datos (§ arquitectura). MovieLens
  trae géneros y HetRec Last.fm trae etiquetas; son candidatos para un experimento futuro.

### 2.7 Modelos híbridos (CF + contenido + grafo) 📄

- **Fundamento.** Combinan señales colaborativas con atributos de ítem o usuario: interpolación de
  puntuaciones, grafos heterogéneos (§2.6) o features en un *ranker*.
- **Problema principal: cold-start.** Schein et al. (SIGIR 2002, doi:10.1145/564376.564421) estudian
  métodos y métricas específicos para cold-start. Un ítem sin interacciones es inalcanzable para CF
  puro: en nuestro protocolo se eliminaron entre 0 y 148 interacciones de test por ese motivo
  (`split_info.json`).
- **Viabilidad.** Media. Requiere atributos en el esquema de entrada. Recomendado para la fase 3 del
  roadmap.

### 2.8 Ranking en dos etapas: recuperación de candidatos + re-ranking 📄

- **Fundamento.** Un modelo barato genera cientos de candidatos y un modelo más rico los reordena
  (Covington et al., RecSys 2016, doi:10.1145/2959100.2959190).
- **Relevancia aquí.** Los modelos de este repositorio (EASE, RP3β, iALS) son excelentes generadores de
  candidatos. Un *re-ranker* aporta valor cuando hay features contextuales, que hoy no existen.

### 2.9 Sesgo de popularidad, diversidad y novedad ✅ (métricas) / 📄 (re-ranking)

- Abdollahpouri et al. (arXiv:1901.07555) proponen un re-ranking personalizado que aumenta la
  representación de la cola larga manteniendo una precisión aceptable.
- Zhou et al. (PNAS 2010, arXiv:0808.2670) muestran que un híbrido bien ajustado puede mejorar a la vez
  precisión y diversidad.
- Vargas & Castells (RecSys 2011, doi:10.1145/2043932.2043955) formalizan las métricas de novedad y
  diversidad.
- Ge et al. (RecSys 2010, doi:10.1145/1864708.1864761) proponen evaluar cobertura y serendipity.
- **Implementado:** cobertura, Gini, novedad (−log₂ pop), ARP, proporción de cola larga, diversidad
  intra-lista y serendipity frente a MostPop (`src/graphinsight/metrics.py`). RP3β (β) es el control de
  popularidad integrado en el modelo.

### 2.10 Escalabilidad de la inferencia 📄

- **Vecinos aproximados.** HNSW (Malkov & Yashunin, arXiv:1603.09320) consigue complejidad de búsqueda
  logarítmica con grafos jerárquicos. FAISS (Johnson et al., arXiv:1702.08734) hace búsqueda de
  similitud a escala de miles de millones de vectores en GPU.
- **Relevancia.** Con modelos de embeddings (iALS, LightGCN), servir top-k es una búsqueda de máximo
  producto interno, indexable. Con modelos ítem-ítem (EASE, ItemKNN, RP3β), el top-k por ítem se
  precalcula y servir es una suma dispersa.

## 3. Protocolo de evaluación: lo que dice la literatura y cómo se aplicó

| Riesgo | Referencia | Decisión en este repositorio |
|---|---|---|
| Métricas con negativos muestreados inconsistentes con las exactas | Krichene & Rendle, KDD 2020, doi:10.1145/3394486.3403226 | **Ranking completo** sobre todo el catálogo; sin muestreo |
| Fuga temporal (el modelo ve el futuro de otros usuarios) | Ji et al., ACM TOIS 2023, arXiv:2010.11060 | Protocolo principal: *holdout* temporal por usuario. Robustez: **corte temporal global** en ML-1M |
| Baselines débiles o mal ajustados | Ferrari Dacrema et al., arXiv:1907.06902; Rendle et al., arXiv:2005.09683 y arXiv:2110.14037 | Mismo presupuesto de búsqueda de hiperparámetros en validación para todos los modelos; baselines simples incluidos |
| NDCG | Järvelin & Kekäläinen, ACM TOIS 2002, doi:10.1145/582415.582418 | NDCG@K binario con IDCG truncado a min(|R|, K) |
| Comparaciones sin significancia | — | Test de Wilcoxon pareado por usuario, con corrección de Holm |

## 4. Tabla comparativa

| Modelo | Señal | Hiperparámetros | Entrenamiento | Memoria | Explicable | Cold-start de ítem | Implementado |
|---|---|---|---|---|---|---|---|
| Original (repo) | co-ocurrencia máxima | 0 | — | O(|U|²) por lote | sí | no | ✅ |
| UserKNN | coseno usuario-usuario | k, shrink | — | O(|U|²) por lote | sí | no | ✅ |
| ItemKNN | coseno ítem-ítem | k, shrink | O(nnz·d̄) | O(|I|·k) | sí | no | ✅ |
| P3α / RP3β | paseo aleatorio de 3 pasos | α, (β), k | O(nnz·d̄) | O(|I|·k) | sí | no | ✅ |
| EASE | regresión lineal ítem-ítem | λ | O(|I|³) | O(|I|²) | parcial | no | ✅ |
| iALS | factorización implícita | f, λ, α, iter. | O(iter·(nnz·f² + n·f³)) | O(n·f) | no | no | ✅ |
| MF-BPR / LightGCN | embeddings + propagación | f, K, lr, reg, épocas | O(épocas·K·nnz·f) | O(n·f) | no | no | ✅ |
| KGAT / híbridos | + atributos | muchos | alto | alto | parcial | **sí** | 📄 |

## 5. Referencias (verificadas)

Metadatos obtenidos de Crossref o arXiv (`results/references_verification.json`):

1. Herlocker, Konstan, Borchers, Riedl (1999). *An algorithmic framework for performing collaborative filtering.* SIGIR. https://doi.org/10.1145/312624.312682
2. Sarwar, Karypis, Konstan, Riedl (2001). *Item-based collaborative filtering recommendation algorithms.* WWW. https://doi.org/10.1145/371920.372071
3. Deshpande, Karypis (2004). *Item-based top-N recommendation algorithms.* ACM TOIS. https://doi.org/10.1145/963770.963776
4. Hu, Koren, Volinsky (2008). *Collaborative Filtering for Implicit Feedback Datasets.* IEEE ICDM. https://doi.org/10.1109/ICDM.2008.22
5. Rendle, Freudenthaler, Gantner, Schmidt-Thieme. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* arXiv:1205.2618 (UAI 2009 según el preprint). https://arxiv.org/abs/1205.2618
6. Ning, Karypis (2011). *SLIM: Sparse Linear Methods for Top-N Recommender Systems.* IEEE ICDM. https://doi.org/10.1109/ICDM.2011.134
7. Steck (2019). *Embarrassingly Shallow Autoencoders for Sparse Data.* WWW. https://arxiv.org/abs/1905.03375
8. Wang, He, Wang, Feng, Chua (2019). *Neural Graph Collaborative Filtering.* SIGIR. https://arxiv.org/abs/1905.08108
9. He, Deng, Wang, Li, Zhang, Wang (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.* SIGIR. https://arxiv.org/abs/2002.02126
10. Ying et al. (2018). *Graph Convolutional Neural Networks for Web-Scale Recommender Systems.* KDD. https://arxiv.org/abs/1806.01973
11. Wang, He, Cao, Liu, Chua (2019). *KGAT: Knowledge Graph Attention Network for Recommendation.* KDD. https://arxiv.org/abs/1905.07854
12. Cooper, Lee, Radzik, Siantos (2014). *Random walks in recommender systems: exact computation and simulations.* WWW Companion. https://doi.org/10.1145/2567948.2579244
13. Paudel, Christoffel, Newell, Bernstein (2017). *Updatable, Accurate, Diverse, and Scalable Recommendations for Interactive Applications.* ACM TiiS. https://doi.org/10.1145/2955101
14. Eksombatchai et al. (2017). *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time.* arXiv:1711.07601. https://arxiv.org/abs/1711.07601
15. Ferrari Dacrema, Cremonesi, Jannach (2019). *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys. https://arxiv.org/abs/1907.06902
16. Rendle, Krichene, Zhang, Anderson (2020). *Neural Collaborative Filtering vs. Matrix Factorization Revisited.* arXiv:2005.09683. https://arxiv.org/abs/2005.09683
17. Krichene, Rendle (2020). *On Sampled Metrics for Item Recommendation.* KDD. https://doi.org/10.1145/3394486.3403226
18. Rendle, Krichene, Zhang, Koren (2021). *Revisiting the Performance of iALS on Item Recommendation Benchmarks.* arXiv:2110.14037. https://arxiv.org/abs/2110.14037
19. Anelli, Malitesta, Pomo, Bellogín, Di Sciascio, Di Noia (2023). *Challenging the Myth of Graph Collaborative Filtering: a Reasoned and Reproducibility-driven Analysis.* RecSys '23 (Reproducibility Track, según el preprint). https://arxiv.org/abs/2308.00404
20. Ji, Sun, Zhang, Li (2023). *A Critical Study on Data Leakage in Recommender System Offline Evaluation.* ACM TOIS 41(3). https://arxiv.org/abs/2010.11060
21. Abdollahpouri, Burke, Mobasher (2019). *Managing Popularity Bias in Recommender Systems with Personalized Re-ranking.* arXiv:1901.07555. https://arxiv.org/abs/1901.07555
22. Harper, Konstan (2015/2016). *The MovieLens Datasets: History and Context.* ACM TiiS 5(4). https://doi.org/10.1145/2827872
23. Cantador, Brusilovsky, Kuflik (2011). *Second workshop on information heterogeneity and fusion in recommender systems (HetRec2011).* RecSys. https://doi.org/10.1145/2043932.2044016
24. Järvelin, Kekäläinen (2002). *Cumulated gain-based evaluation of IR techniques.* ACM TOIS. https://doi.org/10.1145/582415.582418
25. Kipf, Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR. https://arxiv.org/abs/1609.02907
26. Johnson, Douze, Jégou (2017). *Billion-scale similarity search with GPUs.* arXiv:1702.08734. https://arxiv.org/abs/1702.08734
27. Covington, Adams, Sargin (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys. https://doi.org/10.1145/2959100.2959190
28. Vargas, Castells (2011). *Rank and relevance in novelty and diversity metrics for recommender systems.* RecSys. https://doi.org/10.1145/2043932.2043955
29. Koren, Bell, Volinsky (2009). *Matrix Factorization Techniques for Recommender Systems.* IEEE Computer. https://doi.org/10.1109/MC.2009.263
30. Jeh, Widom (2003). *Scaling personalized web search.* WWW. https://doi.org/10.1145/775152.775191
31. Schein, Popescul, Ungar, Pennock (2002). *Methods and metrics for cold-start recommendations.* SIGIR. https://doi.org/10.1145/564376.564421
32. Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* arXiv:1603.09320. https://arxiv.org/abs/1603.09320
33. Mao et al. (2021). *UltraGCN: Ultra Simplification of Graph Convolutional Networks for Recommendation.* CIKM. https://arxiv.org/abs/2110.15114
34. Zhou, Kuscsik, Liu, Medo, Wakeling, Zhang (2010). *Solving the apparent diversity-accuracy dilemma of recommender systems.* PNAS 107. https://arxiv.org/abs/0808.2670
35. Ge, Delgado-Battenfeld, Jannach (2010). *Beyond accuracy: evaluating recommender systems by coverage and serendipity.* RecSys. https://doi.org/10.1145/1864708.1864761
36. Breese, Heckerman, Kadie (1998). *Empirical Analysis of Predictive Algorithms for Collaborative Filtering.* UAI 1998 (comentario oficial en arXiv). https://arxiv.org/abs/1301.7363 — base de GraphKNN (`docs/GRAPHKNN.md`)
37. Paszke et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* arXiv:1912.01703. https://arxiv.org/abs/1912.01703 — LightGCN en PyTorch (`docs/DECISION_LIGHTGCN.md`)
