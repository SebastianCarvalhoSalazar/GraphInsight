| Escenario | GraphKNN NDCG@10 | Puesto | Mejor modelo | Δ vs mejor | p vs mejor (Holm) | Δ vs UserKNN | p vs UserKNN (Holm) |
|---|---|---|---|---|---|---|---|
| MovieLens 100K | 0.1412 | 5 / 13 | iALS (0.1517) | -0.0104 | 0.077 | +0.0011 | 0.367 |
| MovieLens 1M | 0.1082 | 5 / 13 | EASE (0.1142) | -0.0060 | <0.001 | +0.0012 | 0.160 |
| Last.fm 2K | 0.2557 | 7 / 13 | LightGCN (PyTorch) (0.2880) | -0.0324 | <0.001 | +0.0180 | <0.001 |
| ML-1M corte temporal global | 0.2099 | 3 / 11 | LightGCN (PyTorch) (0.2181) | -0.0082 | 0.039 | +0.0055 | 0.112 |
