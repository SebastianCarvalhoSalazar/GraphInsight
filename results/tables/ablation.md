| Variante | MovieLens 100K NDCG@10 | MovieLens 100K Cob.@10 | MovieLens 1M NDCG@10 | MovieLens 1M Cob.@10 | Last.fm 2K NDCG@10 | Last.fm 2K Cob.@10 | k elegido |
|---|---|---|---|---|---|---|---|
| Original (repo) | 0.0511 | 0.453 | 0.0190 | 0.414 | 0.1159 | 0.721 | — |
| A1 +fallback popularidad | 0.0929 | 0.155 | 0.0814 | 0.075 | 0.1663 | 0.380 | — |
| A2 similitud Jaccard | 0.0724 | 0.556 | 0.0501 | 0.708 | 0.0956 | 0.735 | — |
| A3 similitud coseno | 0.0675 | 0.569 | 0.0500 | 0.716 | 0.0948 | 0.736 | — |
| A4 top-k vecinos (overlap, count) | 0.1263 | 0.117 | 0.1004 | 0.068 | 0.2248 | 0.143 | 50, 100 |
| A5 top-k + peso=similitud (overlap) | 0.1268 | 0.121 | 0.1006 | 0.071 | 0.2322 | 0.175 | 50, 100 |
| A6 top-k + coseno (count) | 0.1350 | 0.154 | 0.1047 | 0.135 | 0.2309 | 0.166 | 50, 100 |
| A7 UserKNN (coseno, top-k, peso) | 0.1370 | 0.160 | 0.1055 | 0.141 | 0.2390 | 0.201 | 50, 100 |
| A8 UserKNN + fallback | 0.1370 | 0.160 | 0.1055 | 0.141 | 0.2390 | 0.201 | 50, 100 |
| MostPop | 0.0797 | 0.039 | 0.0791 | 0.025 | 0.0877 | 0.010 | — |
