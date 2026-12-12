| Escenario | GraphKNN NDCG@10 | Puesto | Mejor modelo | Δ vs mejor | p vs mejor (Holm) | Δ vs UserKNN | p vs UserKNN (Holm) |
|---|---|---|---|---|---|---|---|
| MovieLens 100K | 0.1412 | 5 / 13 | iALS (0.1517) | -0.0104 | 0.077 | +0.0011 | 0.367 |
| Last.fm 2K | 0.2557 | 7 / 13 | LightGCN (PyTorch) (0.2880) | -0.0324 | <0.001 | +0.0180 | <0.001 |
| ML-1M corte temporal global | 0.2099 | 3 / 11 | LightGCN (PyTorch) (0.2166) | -0.0066 | 0.030 | +0.0055 | 0.075 |
