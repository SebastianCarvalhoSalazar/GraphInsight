| Variante | MovieLens 100K NDCG@10 | MovieLens 100K Cob.@10 | k elegido |
|---|---|---|---|
| Original (repo) | 0.0511 | 0.453 | — |
| A1 +fallback popularidad | 0.0929 | 0.155 | — |
| A2 similitud Jaccard | 0.0724 | 0.556 | — |
| A3 similitud coseno | 0.0675 | 0.569 | — |
| A4 top-k vecinos (overlap, count) | 0.1263 | 0.117 | 50 |
| A5 top-k + peso=similitud (overlap) | 0.1268 | 0.121 | 50 |
| A6 top-k + coseno (count) | 0.1350 | 0.154 | 50 |
| A7 UserKNN (coseno, top-k, peso) | 0.1370 | 0.160 | 50 |
| A8 UserKNN + fallback | 0.1370 | 0.160 | 50 |
| MostPop | 0.0797 | 0.039 | — |
