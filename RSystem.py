"""Motor de recomendación por grafo bipartito usuario-producto (algoritmo original del repositorio).

Algoritmo (sin cambios de lógica respecto al original, commit 90fead8):
    1. Grafo bipartito: usuarios (source) — productos (target).
    2. Similitud(u, v) = |N(u) ∩ N(v)| / |P|  (P = conjunto de productos).
    3. Vecindario(u) = todos los usuarios empatados en la similitud máxima.
    4. Recomendación(u) = productos de los vecinos que u no tiene, ordenados por nº de vecinos que
       los poseen.

`_predict_graphknn` (GraphKNN) es el mismo algoritmo con sus defectos corregidos (docs/GRAPHKNN.md);
`_predict` conserva el comportamiento histórico.

Cambios de esta versión (ver docs/AUDITORIA.md):
    - `_predict` usa por defecto una implementación matricial equivalente (verificada en
      tests/test_equivalence.py) y mucho más rápida; `engine="reference"` conserva el bucle original.
    - Orden determinista: conteo descendente y, a igualdad, etiqueta del producto (F06).
    - `_setPartitions` en O(|V|) en lugar de O(|V|·|E|) (F10).
    - Errores explícitos (ValueError) en lugar de `except:` + `exit()` (F09) y validación de
      etiquetas compartidas entre usuarios y productos (F07).
    - El índice de los DataFrames de salida se llama `usuario`, para que se conserve al guardar (F01).
"""
import logging
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RecomendationSystem:
    def _setPartitions(self, G, df):
        products, users = set(df['target'].values), set(df['source'].values)
        for n in G.nodes():
            if n in products:
                G.nodes[n]['bipartite'] = 'Product'
            elif n in users:
                G.nodes[n]['bipartite'] = 'User'
        return G

    def _validate(self, df):
        missing = [c for c in ('source', 'target') if c not in df.columns]
        if missing:
            raise ValueError(f"Remember --> Column names must be: source | target (faltan {missing}; "
                             f"columnas recibidas: {list(df.columns)})")
        shared = set(df['source']) & set(df['target'])
        if shared:
            ejemplos = sorted(map(str, shared))[:5]
            raise ValueError(f"{len(shared)} etiqueta(s) aparecen a la vez como usuario y como producto "
                             f"(p. ej. {ejemplos}). Un grafo bipartito requiere identificadores disjuntos: "
                             f"añada un prefijo a usuarios o productos.")

    def _buildGraph(self, df):
        self._validate(df)
        G = nx.from_pandas_edgelist(df, 'source', 'target')
        return self._setPartitions(G, df)

    def _get_nodes_from_partition(self, G, partition):
        return [n for n in G.nodes() if G.nodes[n]['bipartite'] == partition]

    def _shared_partition_nodes(self, G, node1, node2):
        assert G.nodes[node1]['bipartite'] == G.nodes[node2]['bipartite']
        return set(G.neighbors(node1)).intersection(G.neighbors(node2))

    def _user_similarity(self, G, user1, user2, proj_nodes):
        assert G.nodes[user1]['bipartite'] == G.nodes[user2]['bipartite']
        shared_nodes = self._shared_partition_nodes(G, user1, user2)
        return len(shared_nodes) / len(proj_nodes)

    def _most_similar_users(self, G, user, user_nodes, proj_nodes):
        assert G.nodes[user]['bipartite'] == 'User'
        user_nodes = set(user_nodes)
        user_nodes.remove(user)
        similarities = defaultdict(list)
        for n in user_nodes:
            similarity = self._user_similarity(G, user, n, proj_nodes)
            similarities[similarity].append(n)
        max_similarity = max(similarities.keys())
        return sorted(similarities[max_similarity], key=str)

    def _recommend(self, G, from_user, to_user):
        from_repos = set(G.neighbors(from_user))
        to_repos = set(G.neighbors(to_user))
        return from_repos.difference(to_repos)

    # ------------------------------------------------------------------ predicción
    def _predict(self, df, G, engine="vectorized"):
        """Devuelve (recomendaciones, usuarios_similares): DataFrames indexados por `usuario`.

        Los usuarios para los que el algoritmo no encuentra productos que recomendar se omiten
        (comportamiento original) y se informa su número en el log.
        """
        if engine == "reference":
            products, users = self._predict_reference(df, G)
        else:
            products, users = self._predict_vectorized(df)
        n_users = df['source'].nunique()
        if len(products) < n_users:
            logger.warning("%d de %d usuarios sin recomendaciones (sus vecinos más similares no tienen "
                           "productos nuevos para ellos)", n_users - len(products), n_users)
        rec = pd.DataFrame.from_dict(products, orient='index').fillna('NA')
        sim = pd.DataFrame.from_dict(users, orient='index').fillna('NA')
        rec.index.name = sim.index.name = 'usuario'
        return rec, sim

    def _predict_reference(self, df, G):
        """Bucle original sobre NetworkX (O(U²·d)); orden de salida determinista."""
        products, users = {}, {}
        user_nodes = self._get_nodes_from_partition(G, 'User')
        project_nodes = self._get_nodes_from_partition(G, 'Product')
        for key in sorted(set(df['source'].values.tolist()), key=str):
            similar_users = self._most_similar_users(G, key, user_nodes, project_nodes)
            recs = [p for v in similar_users for p in self._recommend(G, v, key)]
            if recs:
                ranked = sorted(Counter(recs).items(), key=lambda x: (-x[1], str(x[0])))
                products[key] = [item for item, _ in ranked]
                users[key] = similar_users
                logger.debug("Usuario: %s --> Similares: %s --> Recomendados: %s", key, similar_users,
                             products[key])
        return products, users

    def _predict_vectorized(self, df):
        """Misma lógica en forma matricial: C = X·Xᵀ, vecinos = argmax con empates, puntuación = W·X."""
        from graphinsight.data import Interactions
        from graphinsight.models import original_repo_algorithm

        d = df.rename(columns={'source': 'user', 'target': 'item'})[['user', 'item']]
        enc = Interactions.from_frame(d)
        X = enc.matrix(d)
        model = original_repo_algorithm().fit(X)
        products, users = {}, {}
        for start in range(0, enc.n_users, 512):
            batch = np.arange(start, min(start + 512, enc.n_users))
            S = model.score(batch)
            W = model.neighbours(batch)
            seen = X[batch]
            S[seen.nonzero()] = -np.inf
            for r, u in enumerate(batch):
                cand = np.where(np.isfinite(S[r]))[0]
                if len(cand) == 0:
                    continue
                # orden: conteo descendente, a igualdad etiqueta ascendente (índices ya ordenados)
                order = cand[np.lexsort((cand, -S[r, cand]))]
                products[enc.users[u]] = enc.items[order].tolist()
                users[enc.users[u]] = enc.users[np.where(W[r] > 0)[0]].tolist()
        return products, users

    # ------------------------------------------------------------------ puntuación y explicación
    @staticmethod
    def _details(model, enc, X, rec):
        """Columnas `puntuacion_<n>` y, en modelos producto-producto, `porque_<n>` para cada producto de `rec`.

        - puntuacion: la puntuación con la que el modelo ordenó el producto. Solo es comparable dentro
          del mismo modelo y los mismos datos (cada modelo tiene su escala; en EASE puede ser negativa).
          En los modelos con respaldo de popularidad (graphknn, userknn), 0 significa "sin evidencia
          colaborativa: entra por popularidad".
        - porque (EASE, ItemKNN, RP3beta): la puntuación es Σ_j aporte(j, i) sobre los productos j que el
          usuario ya tiene; se indica el producto j con mayor aporte y su parte del total de aportes
          positivos, p. ej. "Producto7 (62%)". "NA" si ningún aporte es positivo.
        """
        cols = list(rec.columns)
        rows = enc.users.get_indexer(rec.index)
        items = np.stack([enc.items.get_indexer(rec[c].where(rec[c] != 'NA', None)) for c in cols], 1)
        scores = np.full(items.shape, np.nan)
        why = np.full(items.shape, 'NA', dtype=object) if hasattr(model, 'item_item') else None
        M = model.item_item() if why is not None else None
        score_fn = model.collaborative_score if hasattr(model, 'collaborative_score') else model.score
        for s in range(0, len(rows), 512):
            b = slice(s, s + 512)
            S = np.asarray(score_fn(rows[b]), dtype=np.float64)
            ok = items[b] >= 0
            scores[b][ok] = np.take_along_axis(S, np.where(ok, items[b], 0), 1)[ok]
            if why is None:
                continue
            for r, u in enumerate(rows[b]):
                seen = X.indices[X.indptr[u]:X.indptr[u + 1]]
                for c in np.where(ok[r])[0]:
                    i = items[b][r, c]
                    contrib = np.asarray(M[seen, i].toarray()).ravel() if hasattr(M, 'toarray') else M[seen, i]
                    pos = contrib[contrib > 0]
                    if len(pos):
                        j = seen[int(np.argmax(contrib))]
                        why[b][r, c] = f"{enc.items[j]} ({100 * contrib.max() / pos.sum():.0f}%)"
        vals = np.round(scores, 6).astype(object)
        whole = ~np.isnan(scores) & (scores == np.round(scores))
        vals[whole] = scores[whole].astype(np.int64)  # conteos (original): 3 en lugar de 3.0
        out = pd.DataFrame(vals, index=rec.index, columns=[f'puntuacion_{c}' for c in cols])
        if why is not None:
            out = out.join(pd.DataFrame(why, index=rec.index, columns=[f'porque_{c}' for c in cols]))
        return out.where(out.notna(), 'NA')

    def _original_details(self, df, rec):
        """Puntuación del algoritmo original (nº de vecinos que tienen el producto) para `rec`."""
        from graphinsight.data import Interactions
        from graphinsight.models import original_repo_algorithm

        d = df.rename(columns={'source': 'user', 'target': 'item'})[['user', 'item']]
        enc = Interactions.from_frame(d)
        X = enc.matrix(d)
        return self._details(original_repo_algorithm().fit(X), enc, X, rec)

    def _predict_graphknn(self, df, k=10, details=False, **params):
        """GraphKNN, el algoritmo original corregido (docs/GRAPHKNN.md): (recomendaciones, usuarios_similares).

        Misma idea que `_predict` (vecinos en el grafo bipartito que votan por sus productos), con los
        defectos F02–F05 y F17 corregidos. Todos los usuarios reciben k productos (respaldo de
        popularidad). `usuarios_similares` lista los vecinos de mayor a menor similitud.
        """
        from graphinsight.data import Interactions
        from graphinsight.models.neighborhood import graph_knn

        self._validate(df)
        d = df.rename(columns={'source': 'user', 'target': 'item'})[['user', 'item']]
        enc = Interactions.from_frame(d)
        X = enc.matrix(d)
        model = graph_knn(**params).fit(X)
        products, users = {}, {}
        for start in range(0, enc.n_users, 512):
            batch = np.arange(start, min(start + 512, enc.n_users))
            recs = model.recommend(batch, k, X)
            W = model.neighbours(batch)
            for r, u in enumerate(batch):
                row = [enc.items[i] for i in recs[r] if i >= 0]
                if row:
                    products[enc.users[u]] = row
                nb = np.where(W[r] > 0)[0]
                if len(nb):
                    nb = nb[np.lexsort((nb, -W[r, nb]))]  # similitud descendente; empate: etiqueta
                    users[enc.users[u]] = enc.users[nb].tolist()
        if len(users) < enc.n_users:
            logger.info("%d de %d usuarios sin vecinos con productos en común: reciben los productos más "
                        "populares", enc.n_users - len(users), enc.n_users)
        rec = pd.DataFrame.from_dict(products, orient='index').fillna('NA')
        sim = pd.DataFrame.from_dict(users, orient='index').fillna('NA')
        rec.index.name = sim.index.name = 'usuario'
        if details:
            rec = rec.join(self._details(model, enc, X, rec))
        return rec, sim

    # ------------------------------------------------------------------ otros algoritmos
    def recommend(self, df, algorithm='original', k=10, details=False, **params):
        """Recomendaciones top-k con cualquier modelo de `graphinsight.models` (uso sin GUI).

        Devuelve un DataFrame ancho (índice `usuario`, columnas 0..k-1) con el mismo formato que
        `_predict`. `algorithm='original'` equivale a `_predict` truncado a k. Con `details=True` añade al
        final las columnas `puntuacion_<n>` y, en EASE, ItemKNN y RP3beta, `porque_<n>` (ver `_details`).
        """
        from graphinsight.data import Interactions
        from graphinsight.models import build
        from graphinsight.presets import PRESETS

        self._validate(df)
        if algorithm == 'original':
            rec, _ = self._predict(df, None)
            rec = rec.iloc[:, :k].replace('NA', np.nan).dropna(how='all').fillna('NA')
            return rec.join(self._original_details(df, rec)) if details else rec
        name, defaults = PRESETS[algorithm]
        d = df.rename(columns={'source': 'user', 'target': 'item'})[['user', 'item']]
        enc = Interactions.from_frame(d)
        X = enc.matrix(d)
        model = build(name, **{**defaults, **params}).fit(X)
        recs = model.recommend(np.arange(enc.n_users), k, X)
        rows = {enc.users[u]: [enc.items[i] for i in row if i >= 0] for u, row in enumerate(recs)}
        out = pd.DataFrame.from_dict({u: r for u, r in rows.items() if r}, orient='index').fillna('NA')
        out.index.name = 'usuario'
        return out.join(self._details(model, enc, X, out)) if details else out


# Alias con la ortografía correcta; se conserva el nombre original por compatibilidad.
RecommendationSystem = RecomendationSystem
