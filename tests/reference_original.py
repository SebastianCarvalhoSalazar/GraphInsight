"""Oráculo: núcleo del algoritmo original (commit 90fead8, hoy en legacy/RSystem.py), sin cambios de lógica.

Se usa sólo en tests para verificar que la implementación vectorizada es equivalente.
Devuelve, por usuario, el Counter de productos recomendados (lo que el original ordenaba).
"""

from collections import Counter, defaultdict

import networkx as nx


def original_scores(df):
    G = nx.from_pandas_edgelist(df, "source", "target")
    targets, sources = set(df["target"]), set(df["source"])
    for n in G.nodes():
        G.nodes[n]["bipartite"] = "Product" if n in targets else "User" if n in sources else None
    users = [n for n in G.nodes() if G.nodes[n]["bipartite"] == "User"]
    products = [n for n in G.nodes() if G.nodes[n]["bipartite"] == "Product"]
    out = {}
    for key in set(df["source"]):
        sims = defaultdict(list)
        for n in set(users) - {key}:
            sims[len(set(G.neighbors(key)) & set(G.neighbors(n))) / len(products)].append(n)
        similar = sims[max(sims)]
        recs = [p for v in similar for p in set(G.neighbors(v)) - set(G.neighbors(key))]
        if recs:
            out[key] = (Counter(recs), set(similar))
    return out
