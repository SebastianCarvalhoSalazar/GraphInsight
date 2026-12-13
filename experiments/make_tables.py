"""Genera tablas Markdown a partir de results/ (results/tables/*.md) para la documentación.

python experiments/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "tables"
DATASETS = [("ml100k", "MovieLens 100K"), ("ml1m", "MovieLens 1M"), ("lastfm", "Last.fm 2K")]


def fmt(v, std=None, d=4):
    if pd.isna(v):
        return "–"
    s = f"{v:.{d}f}"
    if std is not None and not pd.isna(std) and std > 0:
        s += f" ± {std:.{d}f}"
    return s


def main_table(name):
    p = RES / name / "test_summary.csv"
    if not p.exists():
        return None
    S = pd.read_csv(p).sort_values("ndcg@10", ascending=False)
    sig = pd.read_csv(RES / name / "significance.csv") if (RES / name / "significance.csv").exists() else None
    best = S.iloc[0]["label"]
    rows = [
        "| Modelo | NDCG@10 | Recall@20 | Precision@10 | MAP@10 | MRR@10 | HR@10 | Cobertura@10 | Gini@10 "
        "| Novedad@10 | ARP@10 | ILD@10 | Entrenar (s) | p vs mejor (Holm) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in S.iterrows():
        p_best = "—"
        if sig is not None and r.label != best:
            q = sig[(sig.reference == best) & (sig.model == r.label)]
            if len(q):
                pv = q.p_holm.iloc[0]
                p_best = "<0.001" if pv < 1e-3 else f"{pv:.3f}"
        lab = f"**{r.label}**" if r.label == best else r.label
        rows.append(
            f"| {lab} | {fmt(r['ndcg@10'], r['ndcg@10_std'])} | {fmt(r['recall@20'])} | {fmt(r['precision@10'])} | "
            f"{fmt(r['map@10'])} | {fmt(r['mrr@10'])} | {fmt(r['hit_rate@10'])} | {fmt(r['coverage@10'], d=3)} | "
            f"{fmt(r['gini@10'], d=3)} | {fmt(r['novelty@10'], d=2)} | {r['arp@10']:.0f} | {fmt(r['ild@10'], d=3)} | "
            f"{r['fit_seconds']:.2f} | {p_best} |"
        )
    return "\n".join(rows)


SCENARIOS = DATASETS + [("ml1m_global_temporal", "ML-1M corte temporal global")]


def compact_table(datasets=DATASETS, suffix=""):
    """NDCG@10 de todos los modelos en todos los datasets (tabla del README)."""
    cols, data = [], {}
    for short, title in datasets:
        p = RES / f"{short}{suffix}" / "test_summary.csv"
        if not p.exists():
            continue
        cols.append(title)
        S = pd.read_csv(p)
        for _, r in S.iterrows():
            data.setdefault(r.label, {})[title] = (r["ndcg@10"], r["ndcg@10_std"])
    if not cols:
        return None
    best = {c: max(v[c][0] for v in data.values() if c in v) for c in cols}
    order = sorted(data, key=lambda l: -np.nanmean([data[l].get(c, (np.nan,))[0] for c in cols]))
    rows = ["| Modelo | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for l in order:
        cells = []
        for c in cols:
            if c not in data[l]:
                cells.append("–")
                continue
            v, s = data[l][c]
            txt = fmt(v, s)
            cells.append(f"**{txt}**" if np.isclose(v, best[c]) else txt)
        rows.append(f"| {l} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def significance_vs_original(name):
    p = RES / name / "significance.csv"
    if not p.exists():
        return None
    sig = pd.read_csv(p)
    sig = sig[sig.reference == "Original (repo)"].sort_values("mean_diff_ndcg@10", ascending=False)
    rows = ["| Modelo | Δ NDCG@10 vs original | usuarios mejor / peor | p (Holm) |", "|---|---|---|---|"]
    for _, r in sig.iterrows():
        pv = "<0.001" if r.p_holm < 1e-3 else f"{r.p_holm:.3f}"
        rows.append(f"| {r.model} | {r['mean_diff_ndcg@10']:+.4f} | {r.wins} / {r.losses} | {pv} |")
    return "\n".join(rows)


def ablation_table():
    cols, data = [], {}
    for short, title in DATASETS:
        p = RES / f"{short}_ablation" / "test_summary.csv"
        if not p.exists():
            continue
        cols.append(title)
        S = pd.read_csv(p)
        for _, r in S.iterrows():
            data.setdefault(r.label, {})[title] = r
    if not cols:
        return None
    order = ["Original (repo)"] + sorted(l for l in data if l.startswith("A")) + ["MostPop"]
    rows = [
        "| Variante | " + " | ".join(f"{c} NDCG@10 | {c} Cob.@10" for c in cols) + " | k elegido |",
        "|---|" + "---|---|" * len(cols) + "---|",
    ]
    for l in order:
        if l not in data:
            continue
        cells, ks = [], set()
        for c in cols:
            r = data[l].get(c)
            if r is None:
                cells += ["–", "–"]
                continue
            cells += [fmt(r["ndcg@10"]), fmt(r["coverage@10"], d=3)]
            k = json.loads(r["params"]).get("neighbors")
            if isinstance(k, int):
                ks.add(str(k))
        rows.append(f"| {l} | " + " | ".join(cells) + f" | {', '.join(sorted(ks, key=int)) or '—'} |")
    return "\n".join(rows)


def corrections_table():
    """Correcciones del original, acumuladas (results/*_correcciones): NDCG@10 en test por escenario."""
    cols, data = [], {}
    for short, title in SCENARIOS:
        p = RES / f"{short}_correcciones" / "test_summary.csv"
        if not p.exists():
            continue
        cols.append(title)
        for _, r in pd.read_csv(p).iterrows():
            data.setdefault(r.label, {})[title] = r
    if not cols:
        return None
    import scipy.stats as st

    order = ["Original (repo)"] + sorted(l for l in data if l.startswith("C")) + ["GraphKNN", "MostPop"]
    # Wilcoxon pareado por usuario (NDCG@10) de cada paso frente al anterior; GraphKNN frente
    # al original. Corrección de Holm dentro de cada escenario.
    pairs = [(order[k], order[k - 1]) for k in range(1, len(order) - 2)] + [("GraphKNN", "Original (repo)")]
    pcell = {}
    for short, title in SCENARIOS:
        f = RES / f"{short}_correcciones" / "per_user.npz"
        if not f.exists():
            continue
        pu = np.load(f)
        pv = [st.wilcoxon(pu[a], pu[b]).pvalue if not np.allclose(pu[a], pu[b]) else 1.0 for a, b in pairs]
        for (a, _), q in zip(pairs, holm(pv)):
            pcell[(a, title)] = "p<0.001" if q < 1e-3 else f"p={q:.3f}"
    rows = ["| Paso | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    prev = {}
    for l in order:
        if l not in data:
            continue
        cells = []
        for c in cols:
            if c not in data[l]:
                cells.append("–")
                continue
            v = data[l][c]["ndcg@10"]
            ref = data["Original (repo)"][c]["ndcg@10"] if l == "GraphKNN" else prev.get(c)
            txt = fmt(v)
            if (l, c) in pcell and ref is not None:
                txt += f" ({v - ref:+.4f}; {pcell[(l, c)]})"
            cells.append(txt)
            if l.startswith(("Original (repo)", "C")):
                prev[c] = v
        rows.append(f"| {l} | " + " | ".join(cells) + " |")
    rows += [
        "",
        "| Parámetros elegidos en validación (GraphKNN) | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    keys = ["neighbors", "shrink", "iuf", "amplification"]
    for k in keys:
        rows.append(
            f"| {k} | " + " | ".join(str(json.loads(data["GraphKNN"][c]["params"]).get(k, "–")) for c in cols) + " |"
        )
    return "\n".join(rows)


def graphknn_table():
    """GraphKNN en la ronda 2: posición, frente al mejor modelo (Holm del benchmark) y frente a UserKNN
    (Wilcoxon pareado por usuario, Holm entre escenarios)."""
    import scipy.stats as st

    rows, pv = [], []
    for short, title in SCENARIOS:
        d = RES / f"{short}_v2"
        if not (d / "test_summary.csv").exists():
            continue
        S = pd.read_csv(d / "test_summary.csv").reset_index(drop=True)
        sig = pd.read_csv(d / "significance.csv")
        best = S.iloc[0]["label"]
        g = S[S.label == "GraphKNN"].iloc[0]
        q = sig[(sig.reference == best) & (sig.model == "GraphKNN")]
        pu = np.load(d / "per_user.npz")
        pv.append(st.wilcoxon(pu["GraphKNN"], pu["UserKNN"]).pvalue)
        rows.append(
            [
                title,
                fmt(g["ndcg@10"]),
                f"{int(S.index[S.label == 'GraphKNN'][0]) + 1} / {len(S)}",
                f"{best} ({fmt(S.iloc[0]['ndcg@10'])})",
                f"{q['mean_diff_ndcg@10'].iloc[0]:+.4f}" if len(q) else "—",
                ("<0.001" if q.p_holm.iloc[0] < 1e-3 else f"{q.p_holm.iloc[0]:.3f}") if len(q) else "—",
                f"{float(np.mean(pu['GraphKNN'] - pu['UserKNN'])):+.4f}",
            ]
        )
    if not rows:
        return None
    out = [
        "| Escenario | GraphKNN NDCG@10 | Puesto | Mejor modelo | Δ vs mejor | p vs mejor (Holm) "
        "| Δ vs UserKNN | p vs UserKNN (Holm) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r, q in zip(rows, holm(pv)):
        out.append("| " + " | ".join(r + ["<0.001" if q < 1e-3 else f"{q:.3f}"]) + " |")
    return "\n".join(out)


def holm(pvals):
    p = np.asarray(pvals, float)
    adj, running = np.empty_like(p), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def csv_table(path, index, columns, value, d=4):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    P = df.pivot_table(index=index, columns=columns, values=value, aggfunc="first", sort=False)
    rows = [f"| {index} | " + " | ".join(map(str, P.columns)) + " |", "|---|" + "---|" * len(P.columns)]
    for i, r in P.iterrows():
        rows.append(f"| {i} | " + " | ".join(fmt(v, d=d) for v in r) + " |")
    return "\n".join(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "compact_ndcg10.md": compact_table(),
        "ablation.md": ablation_table(),
        "corrections.md": corrections_table(),
        "compact_ndcg10_v2.md": compact_table(SCENARIOS, "_v2"),
        "graphknn_v2.md": graphknn_table(),
    }
    for short, _ in SCENARIOS:
        out[f"{short}_v2_main.md"] = main_table(f"{short}_v2")
        out[f"{short}_v2_vs_original.md"] = significance_vs_original(f"{short}_v2")
    for short, _ in DATASETS + [("ml1m_global_temporal", "")]:
        out[f"{short}_main.md"] = main_table(short)
        out[f"{short}_vs_original.md"] = significance_vs_original(short)
        out[f"{short}_sparsity.md"] = csv_table(RES / short / "sparsity.csv", "model", "train_fraction", "ndcg@10")
        out[f"{short}_cold_start.md"] = csv_table(RES / short / "cold_start.csv", "model", "bucket", "ndcg@10")
        lt = RES / short / "long_tail.csv"
        if lt.exists():
            df = pd.read_csv(lt).sort_values("tail_recall@20", ascending=False)
            out[f"{short}_long_tail.md"] = "\n".join(
                ["| Modelo | Recall@20 en ítems de cola | Serendipity@10 |", "|---|---|---|"]
                + [f"| {r.model} | {r['tail_recall@20']:.4f} | {r['serendipity@10']:.4f} |" for _, r in df.iterrows()]
            )
    sc = RES / "scalability"
    for f in ("users", "items"):
        p = sc / f"{f}.csv"
        if p.exists():
            df = pd.read_csv(p)
            P = df.pivot_table(index="model", columns=f, values="total_s", aggfunc="first")
            out[f"scalability_{f}.md"] = "\n".join(
                [
                    f"| Modelo \\ {f} | " + " | ".join(f"{c:,}" for c in P.columns) + " |",
                    "|---|" + "---|" * len(P.columns),
                ]
                + [
                    f"| {i} | " + " | ".join("–" if pd.isna(v) else f"{v:.2f}" for v in r) + " |"
                    for i, r in P.iterrows()
                ]
            )
    if (sc / "memory.csv").exists():
        df = pd.read_csv(sc / "memory.csv")
        out["scalability_memory.md"] = "\n".join(
            ["| Modelo | Memoria pico (MB) |", "|---|---|"]
            + [f"| {r.model} | {r.peak_mb:.1f} |" for _, r in df.iterrows()]
        )
    for k, v in out.items():
        if v:
            (OUT / k).write_text(v + "\n")
            print("->", OUT / k)


if __name__ == "__main__":
    main()
