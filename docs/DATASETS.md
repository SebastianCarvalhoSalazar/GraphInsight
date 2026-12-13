# Inventario y selección de datasets

## 1. Criterios

Cada candidato se evaluó por: tamaño (usuarios, ítems, interacciones), densidad, tipo de feedback,
marca temporal (necesaria para splits sin fuga), metadatos, licencia, compatibilidad con el esquema
del repositorio (`source;target` = arista usuario→ítem) y posibilidad de descarga **verificada desde
la fuente oficial** en este entorno.

## 2. Datasets seleccionados (descargados, verificados y usados)

Todos se descargan desde `files.grouplens.org` con `python experiments/download_data.py`. Los dos zips
de MovieLens se verifican contra el **MD5 oficial** publicado junto a cada archivo; el resultado fue
"OK" en ambos (`ml-100k` 0e33842e…, `ml-1m` c4d9eecf…). GroupLens no publica checksum para HetRec, así
que se fija el SHA-256 observado en la descarga del 2026-12-12.

| | MovieLens 100K | MovieLens 1M | HetRec 2011 Last.fm 2K |
|---|---|---|---|
| Fuente | https://files.grouplens.org/datasets/movielens/ml-100k.zip | https://files.grouplens.org/datasets/movielens/ml-1m.zip | https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip |
| Dominio / feedback | películas, valoraciones 1–5 | películas, valoraciones 1–5 | música, nº de reproducciones (implícito real) |
| Crudo (README oficial) | 100.000 valoraciones, 943 usuarios, 1.682 películas | 1.000.209 valoraciones, 6.040 usuarios, ~3.900 películas | 92.834 pares usuario-artista, 1.892 usuarios, 17.632 artistas |
| Preprocesado aquí | rating ≥ 4 = positivo | rating ≥ 4 = positivo | 5-core (usuarios e ítems con ≥ 5 interacciones) |
| Usuarios / ítems / interacciones (tras preprocesado) | 942 / 1.447 / 55.375 | 6.038 / 3.533 / 575.281 | 1.859 / 2.823 / 71.355 |
| Densidad | 4,06 % | 2,70 % | 1,36 % |
| Mediana de grado usuario / ítem | 39,5 / 13 | 58 / 49 | 41 / 10 |
| % de interacciones en el 20 % de ítems más populares | 69,0 % | 72,7 % | 66,8 % |
| Marca temporal | sí | sí | no (solo en las etiquetas) |
| Metadatos | género, edad, ocupación; títulos y 19 géneros | ídem | etiquetas, red social de amistad |
| Protocolo | *holdout* temporal por usuario (20 %) | ídem + corte temporal global (robustez) | *holdout* aleatorio por usuario (20 %, semilla 0) |
| Licencia (resumen del README oficial) | solo investigación; **no redistribuir**; uso comercial con permiso; citar Harper & Konstan (2015) | ídem | **uso no comercial**; uso comercial: contactar con Last.fm |

Las estadísticas tras el preprocesado se calculan con `graphinsight.data.describe` y se guardan en
`results/<dataset>/split_info.json`.

**Por qué estos tres.**
- **ML-100K**: iteración rápida (ablations, LightGCN, tests). Además, es el dataset donde la
  implementación original todavía corre en segundos, lo que permite comparar contra ella directamente.
- **ML-1M**: tamaño medio y marcas temporales completas. Permite el corte temporal global recomendado
  por Ji et al. (arXiv:2010.11060) y medir escalabilidad real.
- **Last.fm 2K**: otro dominio, con **feedback implícito genuino** (reproducciones) y mayor sparsity.
  Es lo más parecido al caso de uso del repositorio ("cliente compró producto").

**Limitaciones observadas en los datos** (verificadas en `docs/figures/fig_degree_distribution.png`):
- En Last.fm 2K, el grado máximo de usuario es 50: el dataset solo incluye los artistas más escuchados
  por cada usuario: el README oficial informa una media de 49,067 por usuario, y en el archivo crudo el **96,7 %**
  de los usuarios tiene exactamente 50. Eso trunca la cola de usuarios muy activos.
- MovieLens exige al menos 20 valoraciones por usuario (README oficial). Por eso no contiene usuarios en
  *cold-start* severo: el análisis por tramos de actividad (`fig_cold_start.png`) cubre un
  cold-start **parcial**, con pocas interacciones positivas tras binarizar.
- Al binarizar con rating ≥ 4, el 100K pasa de 943 a 942 usuarios: uno no tiene valoraciones ≥ 4.

**Integración sin contaminar la arquitectura.** Los loaders viven en `src/graphinsight/data.py` y producen el
mismo DataFrame largo (`user`, `item`[, `timestamp`, `weight`]) que el formato del repositorio
(`load_repo_csv`). No hay dependencias nuevas, y los datos **no se versionan** porque las licencias
prohíben redistribuirlos (`data/raw/` está en `.gitignore`).

**Nota técnica de descarga.** `files.grouplens.org` presenta una cadena de certificados que termina en
"emSign Root CA - G1". Esa raíz está en el almacén de Mozilla (paquete `certifi`), pero no estaba en el
almacén del sistema de este contenedor. La descarga se hizo **con verificación TLS completa**, pasando
un bundle que incluye esa raíz (`--cafile`). En ningún momento se desactivó la verificación.

## 3. Candidatos evaluados y no incorporados (todavía)

Estos datasets son relevantes, pero en esta sesión **no se descargaron ni se verificaron sus licencias
o estadísticas**: sus hosts no están en la lista de red permitida. Solo se indica lo que está
verificado en su publicación de referencia.

| Dataset | Referencia verificada | Qué aportaría | Qué falta para incorporarlo |
|---|---|---|---|
| Amazon Reviews 2023 | Hou et al., arXiv:2403.03952: según el abstract, más de 570 millones de reseñas y 48 millones de ítems | escala, texto, metadatos de producto (cold-start de ítem, híbridos) | permitir su host de descarga, leer su licencia y elegir una categoría manejable |
| Goodreads (UCSD Book Graph) | Wan & McAuley, RecSys 2018, doi:10.1145/3240323.3240369 | libros, señales graduadas (leído, valorado…), muy disperso | ídem |
| Yelp Open Dataset | — (no verificado) | negocios y reseñas con geolocalización y atributos | verificar términos de uso (licencia propia) |
| Gowalla / Yelp2018 / Amazon-Book (splits de LightGCN) | usados por He et al., arXiv:2002.02126 y por Anelli et al., arXiv:2308.00404 | comparabilidad directa con la literatura de GNN | obtener los splits oficiales del repositorio de los autores |

**Recomendación.** La siguiente incorporación con más valor es una categoría de **Amazon Reviews 2023**,
por su feedback de compra y sus metadatos de producto: es el caso de uso del repositorio y habilita
experimentos híbridos y de cold-start de ítem. Antes hay que revisar su licencia.
