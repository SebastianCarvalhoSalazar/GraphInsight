| Paso | MovieLens 100K | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|
| Original (repo) | 0.0511 | 0.1159 | 0.0508 |
| C1 +sin vecinos sin evidencia +respaldo popularidad | 0.0929 (+0.0418; p<0.001) | 0.1663 (+0.0504; p<0.001) | 0.1911 (+0.1402; p<0.001) |
| C2 +coseno con shrink | 0.1029 (+0.0100; p=0.001) | 0.1561 (-0.0102; p<0.001) | 0.1844 (-0.0066; p=0.977) |
| C3 +k vecinos | 0.1355 (+0.0326; p<0.001) | 0.2279 (+0.0718; p<0.001) | 0.2111 (+0.0266; p<0.001) |
| C4 +peso=similitud | 0.1397 (+0.0041; p<0.001) | 0.2377 (+0.0098; p<0.001) | 0.2109 (-0.0002; p=0.736) |
| C5 +IUF | 0.1314 (-0.0083; p=0.035) | 0.2517 (+0.0141; p<0.001) | 0.2078 (-0.0030; p=0.474) |
| C6 +amplificacion | 0.1348 (+0.0034; p=0.054) | 0.2557 (+0.0039; p=0.027) | 0.2087 (+0.0009; p=0.484) |
| Original corregido | 0.1412 (+0.0901; p<0.001) | 0.2557 (+0.1398; p<0.001) | 0.2099 (+0.1591; p<0.001) |
| MostPop | 0.0797 | 0.0877 | 0.1929 |

| Parámetros elegidos en validación (Original corregido) | MovieLens 100K | Last.fm 2K | ML-1M corte temporal global |
|---|---|---|---|
| neighbors | 50 | 100 | 400 |
| shrink | 50 | 50 | 10 |
| iuf | False | True | True |
| amplification | 2.5 | 2.0 | 0.0 |
