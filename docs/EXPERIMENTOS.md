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

<!-- RESULTS -->
