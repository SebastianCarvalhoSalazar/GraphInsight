"""Genera las figuras de docs/figures a partir de results/ (no re-ejecuta modelos salvo el ejemplo).

    python experiments/make_figures.py

Criterios: paleta categórica validada para daltonismo (azul/naranja/aqua; resto en gris), énfasis
en el algoritmo original (naranja) y en el mejor modelo (azul), un único eje Y por gráfico,
rejilla fina y recesiva, etiquetas directas selectivas. Las cifras exactas están en las tablas de
docs/EXPERIMENTOS.md (vista tabular de cada figura).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# línea guía fina entre etiqueta y punto (visible solo cuando la etiqueta se desplaza)
LEADER = dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=1, shrinkB=3)
BLUE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal (K = 0..3)
DATASETS = [("ml100k", "MovieLens 100K"), ("ml1m", "MovieLens 1M"), ("lastfm", "Last.fm 2K")]
ORIG, POP = "Original (repo)", "MostPop"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT2,
        "text.color": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    }
)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", FIG / name)


def summary(name):
    p = RES / name / "test_summary.csv"
    return pd.read_csv(p) if p.exists() else None


def color_for(label, best):
    return ORANGE if label == ORIG else BLUE if label == best else AQUA if label == POP else GRAY


def _spread_end_labels(fig, ax, anns, gap_pt=9.0):
    """Separa verticalmente etiquetas de final de línea para que no se solapen (en puntos)."""
    if not anns:
        return
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    ys = [ax.transData.transform(a.xy)[1] * to_pt for a in anns]
    order = np.argsort(ys)
    new = {}
    prev = -np.inf
    for i in order:
        y = max(ys[i], prev + gap_pt)
        new[i] = y
        prev = y
    for i, a in enumerate(anns):
        a.xyann = (a.xyann[0], new[i] - ys[i])


def _place_scatter_labels(fig, ax, anns, keep=None):
    """Coloca cada etiqueta en la posición candidata con menos choques con otras etiquetas y puntos."""
    from matplotlib.text import Text

    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    def text_bbox(a):  # solo el texto, sin la línea guía
        a.update_positions(r)
        return Text.get_window_extent(a, r)

    pts = [ax.transData.transform(a.xy) for a in anns]
    # la primera posición va pegada al punto; las demás, alejadas para que la línea guía sea visible
    cands = [
        (4, 3, "left"),
        (-4, 3, "right"),
        (12, -16, "left"),
        (-12, -16, "right"),
        (12, 14, "left"),
        (-12, 14, "right"),
        (16, -28, "left"),
        (-16, -28, "right"),
        (16, 26, "left"),
        (-16, 26, "right"),
        (20, -40, "left"),
        (-20, -40, "right"),
    ]
    placed = []
    # primero las etiquetas resaltadas (mejor, original, MostPop); una gris que no cabe sin chocar se
    # oculta (sus valores están en las tablas de docs/EXPERIMENTOS.md)
    keep = keep or set()
    order = sorted(range(len(anns)), key=lambda j: (anns[j].get_text() not in keep, -pts[j][1]))
    for j in order:
        a = anns[j]
        scores = []
        for n, (dx, dy, ha) in enumerate(cands):
            a.xyann = (dx, dy)
            a.set_ha(ha)
            bb = text_bbox(a).expanded(1.04, 1.15)
            hits = sum(bb.overlaps(q) for q in placed)
            # un punto ajeno muy cerca de la etiqueta la vuelve ambigua: margen de ~9 pt
            m = 9 * fig.dpi / 72
            near = bb.padded(m) if hasattr(bb, "padded") else bb.expanded(1, 1)
            hits += sum(near.contains(*pts[k]) for k in range(len(anns)) if k != j)
            if hits == 0:
                break
            scores.append((hits, n))
        else:
            if a.get_text() not in keep:
                a.set_visible(False)
                continue
            _, n = min(scores)
            dx, dy, ha = cands[n]
            a.xyann = (dx, dy)
            a.set_ha(ha)
        placed.append(text_bbox(a))


# 1 -------------------------------------------------------------------------------------------
def fig_degrees():
    from graphinsight.data import load_dataset

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for (short, title), c in zip(DATASETS, (BLUE, ORANGE, AQUA)):
        df = load_dataset({"ml100k": "ml-100k", "ml1m": "ml-1m", "lastfm": "lastfm-2k"}[short])
        for ax, col in zip(axes, ("user", "item")):
            deg = np.sort(df.groupby(col).size().to_numpy())
            ccdf = 1.0 - np.arange(len(deg)) / len(deg)
            ax.loglog(deg, ccdf, color=c, label=title)
    axes[0].set_title("Usuarios: grado (nº de interacciones)")
    axes[1].set_title("Ítems: grado (popularidad)")
    for ax in axes:
        ax.set_xlabel("grado k")
    axes[0].set_ylabel("P(grado ≥ k)")
    axes[1].legend(loc="lower left")
    fig.suptitle(
        "Distribución de grados del grafo bipartito (CCDF, escala log-log)", x=0.01, ha="left", fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_degree_distribution.png")


# 2 -------------------------------------------------------------------------------------------
def fig_benchmark():
    avail = [(s, t) for s, t in DATASETS if summary(s) is not None]
    fig, axes = plt.subplots(1, len(avail), figsize=(4.2 * len(avail), 4.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (short, title) in zip(axes, avail):
        S = summary(short).sort_values("ndcg@10")
        best = S.iloc[-1]["label"]
        y = np.arange(len(S))
        cols = [color_for(l, best) for l in S.label]
        ax.barh(
            y,
            S["ndcg@10"],
            xerr=S["ndcg@10_std"],
            height=0.55,
            color=cols,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2},
        )
        ax.set_yticks(y, S.label)
        for yi, v in zip(y, S["ndcg@10"]):
            ax.text(v + S["ndcg@10"].max() * 0.02, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT2)
        ax.set_xlim(0, S["ndcg@10"].max() * 1.22)
        ax.set_title(title)
        ax.set_xlabel("NDCG@10 (test)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        "Benchmark top-10: algoritmo original (naranja) frente a baselines; mejor modelo en azul",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig_benchmark_ndcg10.png")


# 3 -------------------------------------------------------------------------------------------
def fig_accuracy_vs_coverage():
    avail = [(s, t) for s, t in DATASETS if summary(s) is not None]
    fig, axes = plt.subplots(1, len(avail), figsize=(4.4 * len(avail), 3.8))
    axes = np.atleast_1d(axes)
    per_ax = []
    for ax, (short, title) in zip(axes, avail):
        S = summary(short)
        S = S[S.label != "Random"]
        best = S.sort_values("ndcg@10").iloc[-1]["label"]
        anns = []
        for _, r in S.iterrows():
            c = color_for(r.label, best)
            ax.scatter(r["coverage@10"], r["ndcg@10"], s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            anns.append(
                ax.annotate(
                    r.label.replace(" (LightGCN K=0)", ""),
                    (r["coverage@10"], r["ndcg@10"]),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=TEXT2,
                    arrowprops=LEADER,
                )
            )
        ax.set_title(title)
        ax.set_xlabel("Cobertura del catálogo @10")
        ax.margins(x=0.18, y=0.18)
        per_ax.append((ax, anns, {best, ORIG, POP}))
    axes[0].set_ylabel("NDCG@10 (test)")
    fig.suptitle(
        "Precisión frente a cobertura: el original cubre mucho catálogo pero acierta poco",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    for ax, anns, keep in per_ax:
        _place_scatter_labels(fig, ax, anns, keep)
    save(fig, "fig_accuracy_vs_coverage.png")


# 4 -------------------------------------------------------------------------------------------
def fig_ablation():
    avail = [(s, t) for s, t in DATASETS if summary(f"{s}_ablation") is not None]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    order = None
    for ax, (short, title) in zip(axes, avail):
        S = summary(f"{short}_ablation").set_index("label")
        if order is None:
            order = [l for l in S.index if l not in (POP,)]
            order = sorted(order, key=lambda l: (l != ORIG, l))[::-1] + [POP]
            order = [POP] + [l for l in order if l != POP]
        vals = [S.loc[l, "ndcg@10"] if l in S.index else np.nan for l in order]
        cols = [ORANGE if l == ORIG else AQUA if l == POP else BLUE for l in order]
        y = np.arange(len(order))
        ax.barh(y, vals, height=0.55, color=cols)
        ax.set_yticks(y, order)
        for yi, v in zip(y, vals):
            ax.text(v + np.nanmax(vals) * 0.02, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT2)
        ax.set_xlim(0, np.nanmax(vals) * 1.22)
        ax.set_title(title)
        ax.set_xlabel("NDCG@10 (test)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        "Ablation: contribución de cada componente (del algoritmo original a UserKNN)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig_ablation.png")


# 5 -------------------------------------------------------------------------------------------
def _lines(ax, df, x, y, labels, best):
    anns = []
    for l in labels:
        d = df[df.model == l].sort_values(x)
        if d.empty:
            continue
        c = color_for(l, best)
        lw, z = (2.2, 3) if c != GRAY else (1.2, 2)
        ax.plot(d[x], d[y], color=c, lw=lw, zorder=z, marker="o", ms=4.5, mec="white", mew=1.2)
        if c != GRAY:
            anns.append(
                ax.annotate(
                    l,
                    (d[x].iloc[-1], d[y].iloc[-1]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=TEXT,
                    arrowprops=LEADER,
                )
            )
    return anns


def fig_sparsity():
    avail = [(s, t) for s, t in DATASETS if (RES / s / "sparsity.csv").exists()]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 3.6))
    axes = np.atleast_1d(axes)
    per_ax = []
    for ax, (short, title) in zip(axes, avail):
        df = pd.read_csv(RES / short / "sparsity.csv")
        best = df[df.train_fraction == 1.0].sort_values("ndcg@10").iloc[-1]["model"]
        per_ax.append((ax, _lines(ax, df, "train_fraction", "ndcg@10", df.model.unique(), best)))
        ax.set_title(title)
        ax.set_xlabel("fracción de interacciones de train conservadas")
        ax.set_xlim(0.05, 1.32)
    axes[0].set_ylabel("NDCG@10 (test)")
    fig.suptitle(
        "Robustez a la sparsity. Azul: mejor de los 7 modelos evaluados aquí (sin LightGCN ni MF-BPR); "
        "gris: UserKNN, ItemKNN, RP3β, EASE o iALS",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    for ax, anns in per_ax:
        _spread_end_labels(fig, ax, anns)
    save(fig, "fig_sparsity.png")


def fig_cold_start():
    avail = [(s, t) for s, t in DATASETS if (RES / s / "cold_start.csv").exists()]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 3.6))
    axes = np.atleast_1d(axes)
    per_ax = []
    for ax, (short, title) in zip(axes, avail):
        df = pd.read_csv(RES / short / "cold_start.csv")
        S = summary(short)
        best = S.sort_values("ndcg@10").iloc[-1]["label"]
        buckets = list(dict.fromkeys(df.bucket))
        df["x"] = df.bucket.map({b: i for i, b in enumerate(buckets)})
        keep = [ORIG, POP, best] + [l for l in df.model.unique() if l not in (ORIG, POP, best, "Random")]
        per_ax.append((ax, _lines(ax, df, "x", "ndcg@10", keep, best)))
        n = df.drop_duplicates("bucket").set_index("bucket").users
        ax.set_xticks(range(len(buckets)), [f"{b}\n(n={n[b]})" for b in buckets], fontsize=7.5)
        ax.set_xlim(-0.3, len(buckets) - 0.3 + 0.9)
        ax.set_title(title)
        ax.set_xlabel("interacciones del usuario en train")
    axes[0].set_ylabel("NDCG@10 (test)")
    fig.suptitle("Usuarios con poca historia (cold-start parcial)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    for ax, anns in per_ax:
        _spread_end_labels(fig, ax, anns)
    save(fig, "fig_cold_start.png")


# 6 -------------------------------------------------------------------------------------------
def fig_scalability():
    pu, pi = RES / "scalability" / "users.csv", RES / "scalability" / "items.csv"
    if not pu.exists():
        return
    panels = [(pd.read_csv(pu), "users", "usuarios (2.000 ítems)")]
    if pi.exists():
        panels.append((pd.read_csv(pi), "items", "ítems (8.000 usuarios)"))
    # naranja: algoritmo original (continuo = NetworkX, discontinuo = vectorizado); azul: EASE
    style = {"Original (NetworkX, bucle)": (ORANGE, "-"), "Original (vectorizado)": (ORANGE, "--"), "EASE": (BLUE, "-")}
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.9))
    axes = np.atleast_1d(axes)
    for ax, (df, x, xlabel) in zip(axes, panels):
        anns = []
        for m, d in df.groupby("model"):
            c, ls = style.get(m, (GRAY, "-"))
            d = d.sort_values(x)
            ax.loglog(
                d[x],
                d.total_s,
                color=c,
                ls=ls,
                lw=2.2 if c != GRAY else 1.2,
                marker="o",
                ms=4.5,
                mec="white",
                mew=1.2,
                zorder=3 if c != GRAY else 2,
            )
            anns.append(
                ax.annotate(
                    m,
                    (d[x].iloc[-1], d.total_s.iloc[-1]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=TEXT if c != GRAY else TEXT2,
                    arrowprops=LEADER,
                )
            )
        ax.set_xlim(df[x].min() * 0.8, df[x].max() * 6)
        ax.set_xlabel(f"{xlabel}, ~20 interacciones/usuario, popularidad Zipf", fontsize=8.5)
        ax.set_ylabel("segundos (entrenar + top-10 para todos)")
        ax.set_title(
            f"Crecimiento con el nº de {x if x == 'items' else 'usuarios'}".replace("items", "ítems"), loc="left"
        )
        ax._gi_anns = anns
    fig.suptitle("Escalabilidad (1 hilo de CPU; corte a 150 s por tamaño)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    for ax in axes:
        _spread_end_labels(fig, ax, ax._gi_anns, gap_pt=8.5)
    save(fig, "fig_scalability.png")


# 7 -------------------------------------------------------------------------------------------
def fig_lightgcn_training():
    p = RES / "ml100k" / "tuning.csv"
    if not p.exists():
        return
    T = pd.read_csv(p)
    T = T[T.label.isin(["LightGCN", "MF-BPR (LightGCN K=0)"])].copy()
    if T.empty:
        return
    P = T.params.apply(json.loads)
    T["layers"], T["reg"], T["epochs"] = [p["layers"] for p in P], [p["reg"] for p in P], [p["epochs"] for p in P]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    k_anns = []
    for K in sorted(T.layers.unique()):
        d = T[T.layers == K]
        reg = d.groupby("reg")["ndcg@10"].max().idxmax()  # mejor regularización por K
        d = d[d.reg == reg].sort_values("epochs")
        ax.plot(d.epochs, d["ndcg@10"], color=BLUE_RAMP[int(K)], marker="o", ms=4, mec="white", mew=1)
        k_anns.append(
            ax.annotate(
                f"K={K}" + (" (MF-BPR)" if K == 0 else ""),
                (d.epochs.iloc[-1], d["ndcg@10"].iloc[-1]),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                arrowprops=LEADER,
            )
        )
    ax.set_xlim(T.epochs.min() - 5, T.epochs.max() * 1.25)
    ax.set_xlabel("épocas")
    ax.set_ylabel("NDCG@10 (validación)")
    ax.set_title("LightGCN en MovieLens 100K: efecto del nº de capas de propagación K", loc="left")
    _spread_end_labels(fig, ax, k_anns)
    save(fig, "fig_lightgcn_layers.png")


# 8 -------------------------------------------------------------------------------------------
def fig_pr_at_k():
    S = summary("ml1m")
    if S is None:
        return
    best = S.sort_values("ndcg@10").iloc[-1]["label"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    pr_anns = []
    for _, r in S[S.label != "Random"].iterrows():
        c = color_for(r.label, best)
        kw = dict(
            color=c,
            lw=2.2 if c != GRAY else 1.1,
            marker="o",
            ms=4.5,
            mec="white",
            mew=1.1,
            zorder=3 if c != GRAY else 2,
        )
        axes[0].plot([r[f"recall@{k}"] for k in (5, 10, 20)], [r[f"precision@{k}"] for k in (5, 10, 20)], **kw)
        axes[1].plot([5, 10, 20], [r[f"ndcg@{k}"] for k in (5, 10, 20)], **kw)
        if c != GRAY:
            pr_anns.append(
                axes[1].annotate(
                    r.label,
                    (20, r["ndcg@20"]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    arrowprops=LEADER,
                )
            )
    axes[0].set_xlabel("Recall@K")
    axes[0].set_ylabel("Precision@K")
    axes[0].set_title("Precision–Recall para K = 5, 10, 20", loc="left")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("NDCG@K")
    axes[1].set_xticks([5, 10, 20])
    axes[1].set_xlim(4, 29)
    axes[1].set_title("NDCG@K", loc="left")
    fig.suptitle(
        "MovieLens 1M (test). Naranja: original · azul: mejor · aqua: MostPop · gris: resto",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    _spread_end_labels(fig, axes[1], pr_anns)
    save(fig, "fig_precision_recall_ndcg_at_k.png")


# 9 -------------------------------------------------------------------------------------------
def fig_example():
    """Subgrafo de un usuario real de ML-100K: vecinos elegidos por el original vs UserKNN."""
    import networkx as nx

    from graphinsight.data import Interactions, load_movielens
    from graphinsight.models import UserNeighborhood, original_repo_algorithm

    df = load_movielens("ml-100k")
    enc = Interactions.from_frame(df)
    X = enc.matrix(df)
    deg = np.diff(X.indptr)
    u = int(np.argsort(deg)[len(deg) // 4])  # un usuario de actividad baja-media (percentil 25)
    orig = original_repo_algorithm().fit(X)
    knn = UserNeighborhood("cosine", 3, "similarity", allow_zero=False).fit(X)
    no = np.where(orig.neighbours(np.array([u]))[0] > 0)[0][:3]
    nk = np.where(knn.neighbours(np.array([u]))[0] > 0)[0][:3]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, nbrs, title, col in (
        (axes[0], no, "Original: vecinos = máximo |N(u)∩N(v)|", ORANGE),
        (axes[1], nk, "UserKNN: vecinos = máximo coseno", BLUE),
    ):
        G = nx.Graph()
        items_u = set(X[u].indices)
        shown_items = set()
        for v in nbrs:
            shared = items_u & set(X[v].indices)
            shown_items |= set(list(shared)[:4])
        shown_items |= set(list(items_u)[:3])
        for i in shown_items:
            G.add_edge(f"u{u}", f"i{i}")
            for v in nbrs:
                if X[v, i]:
                    G.add_edge(f"u{v}", f"i{i}")
        pos = {f"u{u}": (0, 0)}
        its = sorted(shown_items)
        for k, i in enumerate(its):
            pos[f"i{i}"] = (1, k - (len(its) - 1) / 2)
        for k, v in enumerate(nbrs):
            pos[f"u{v}"] = (2, (k - (len(nbrs) - 1) / 2) * 2.2)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GRID, width=1.2)
        nx.draw_networkx_nodes(G, pos, nodelist=[f"u{u}"], node_color=TEXT, node_size=260, ax=ax)
        nx.draw_networkx_nodes(
            G, pos, nodelist=[f"i{i}" for i in its], node_color=AQUA, node_size=110, node_shape="s", ax=ax
        )
        nx.draw_networkx_nodes(G, pos, nodelist=[f"u{v}" for v in nbrs], node_color=col, node_size=220, ax=ax)
        ax.text(0, -0.55 - len(its) / 2 * 0, f"usuario\n({deg[u]} ítems)", ha="center", va="top", fontsize=8)
        for v in nbrs:
            x, y = pos[f"u{v}"]
            ax.text(x + 0.12, y, f"vecino\n{deg[v]} ítems", va="center", fontsize=8, color=TEXT2)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlim(-0.4, 2.8)
        ax.axis("off")
    fig.suptitle(
        "Ejemplo real (MovieLens 100K): el original elige como vecinos a usuarios muy activos; "
        "cuadrados = películas compartidas",
        x=0.01,
        y=1.04,
        ha="left",
        fontweight="bold",
        fontsize=10,
    )
    save(fig, "fig_example_neighbourhood.png")


# 10 ------------------------------------------------------------------------------------------
def fig_embeddings():
    """PCA 2D de los embeddings de ítems de LightGCN (mejores hiperparámetros, ML-100K), por género."""
    from graphinsight.data import Interactions, load_movielens, load_movielens_items
    from graphinsight.models import LightGCN

    bp = RES / "ml100k" / "best_params.json"
    if not bp.exists():
        return
    params = json.loads(bp.read_text())["LightGCN"]
    df = load_movielens("ml-100k")
    enc = Interactions.from_frame(df)
    m = LightGCN(**{**params, "seed": 0}).fit(enc.matrix(df))
    V = m.V - m.V.mean(0)
    _, _, Wt = np.linalg.svd(V, full_matrices=False)
    Z = V @ Wt[:2].T
    meta = load_movielens_items("ml-100k").set_index("item").reindex(enc.items)
    genres = {"Children's": BLUE, "Horror": ORANGE, "Documentary": AQUA}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    lab = np.array(["Otro"] * len(Z), dtype=object)
    for g in genres:
        only = meta.genres.fillna("").apply(
            lambda s, g=g: (
                s.split("|") == [g] or (g in s.split("|") and not any(h in s.split("|") for h in genres if h != g))
            )
        )
        lab[only.to_numpy()] = g
    ax.scatter(Z[lab == "Otro", 0], Z[lab == "Otro", 1], s=6, color="#d9d9d9", linewidth=0, label="Otros géneros")
    for g, c in genres.items():
        k = lab == g
        ax.scatter(Z[k, 0], Z[k, 1], s=22, color=c, edgecolor="white", linewidth=0.8, label=f"{g} (n={k.sum()})")
    ax.set_xlabel("componente principal 1")
    ax.set_ylabel("componente principal 2")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Embeddings de películas aprendidos por LightGCN (PCA, MovieLens 100K)", loc="left")
    ax.text(
        0,
        -0.21,
        "Los géneros no se usan al entrenar: cualquier agrupamiento por género procede solo del grafo usuario-ítem.",
        transform=ax.transAxes,
        fontsize=7.5,
        color=TEXT2,
    )
    save(fig, "fig_embeddings_pca.png")


if __name__ == "__main__":
    for f in (
        fig_degrees,
        fig_benchmark,
        fig_accuracy_vs_coverage,
        fig_ablation,
        fig_sparsity,
        fig_cold_start,
        fig_scalability,
        fig_lightgcn_training,
        fig_pr_at_k,
        fig_example,
        fig_embeddings,
    ):
        try:
            f()
        except Exception as e:  # noqa: BLE001 - una figura que falla no bloquea al resto
            print(f"[{f.__name__}] no generada: {type(e).__name__}: {e}")
