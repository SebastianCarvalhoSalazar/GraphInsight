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
    rows = ["| Modelo | NDCG@10 | Recall@20 | Precision@10 | MAP@10 | MRR@10 | HR@10 | Cobertura@10 | Gini@10 | Novedad@10 | ARP@10 | ILD@10 | Entrenar (s) | p vs mejor (Holm) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        p_best = "—"
        if sig is not None and r.label != best:
            q = sig[(sig.reference == best) & (sig.model == r.label)]
            if len(q):
                pv = q.p_holm.iloc[0]
                p_best = "<0.001" if pv < 1e-3 else f"{pv:.3f}"
        lab = f"**{r.label}**" if r.label == best else r.label
        rows.append(f"| {lab} | {fmt(r['ndcg@10'], r['ndcg@10_std'])} | {fmt(r['recall@20'])} | {fmt(r['precision@10'])} | "
                    f"{fmt(r['map@10'])} | {fmt(r['mrr@10'])} | {fmt(r['hit_rate@10'])} | {fmt(r['coverage@10'], d=3)} | "
                    f"{fmt(r['gini@10'], d=3)} | {fmt(r['novelty@10'], d=2)} | {r['arp@10']:.0f} | {fmt(r['ild@10'], d=3)} | "
                    f"{r['fit_seconds']:.2f} | {p_best} |")
    return "\n".join(rows)


def compact_table():
    """NDCG@10 de todos los modelos en todos los datasets (tabla del README)."""
    cols, data = [], {}
    for short, title in DATASETS:
        p = RES / short / "test_summary.csv"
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
                cells.append("–"); continue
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
    rows = ["| Variante | " + " | ".join(f"{c} NDCG@10 | {c} Cob.@10" for c in cols) + " | k elegido |",
            "|---|" + "---|---|" * len(cols) + "---|"]
    for l in order:
        if l not in data:
            continue
        cells, ks = [], set()
        for c in cols:
            r = data[l].get(c)
            if r is None:
                cells += ["–", "–"]; continue
            cells += [fmt(r["ndcg@10"]), fmt(r["coverage@10"], d=3)]
            k = json.loads(r["params"]).get("neighbors")
            if isinstance(k, int):
                ks.add(str(k))
        rows.append(f"| {l} | " + " | ".join(cells) + f" | {', '.join(sorted(ks, key=int)) or '—'} |")
    return "\n".join(rows)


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
    out = {"compact_ndcg10.md": compact_table(), "ablation.md": ablation_table()}
    for short, _ in DATASETS + [("ml1m_global_temporal", "")]:
        out[f"{short}_main.md"] = main_table(short)
        out[f"{short}_vs_original.md"] = significance_vs_original(short)
        out[f"{short}_sparsity.md"] = csv_table(RES / short / "sparsity.csv", "model", "train_fraction", "ndcg@10")
        out[f"{short}_cold_start.md"] = csv_table(RES / short / "cold_start.csv", "model", "bucket", "ndcg@10")
        lt = RES / short / "long_tail.csv"
        if lt.exists():
            df = pd.read_csv(lt).sort_values("tail_recall@20", ascending=False)
            out[f"{short}_long_tail.md"] = "\n".join(
                ["| Modelo | Recall@20 en ítems de cola | Serendipity@10 |", "|---|---|---|"] +
                [f"| {r.model} | {r['tail_recall@20']:.4f} | {r['serendipity@10']:.4f} |" for _, r in df.iterrows()])
    sc = RES / "scalability"
    for f in ("users", "items"):
        p = sc / f"{f}.csv"
        if p.exists():
            df = pd.read_csv(p)
            P = df.pivot_table(index="model", columns=f, values="total_s", aggfunc="first")
            out[f"scalability_{f}.md"] = "\n".join(
                [f"| Modelo \\ {f} | " + " | ".join(f"{c:,}" for c in P.columns) + " |", "|---|" + "---|" * len(P.columns)] +
                [f"| {i} | " + " | ".join("–" if pd.isna(v) else f"{v:.2f}" for v in r) + " |" for i, r in P.iterrows()])
    if (sc / "memory.csv").exists():
        df = pd.read_csv(sc / "memory.csv")
        out["scalability_memory.md"] = "\n".join(["| Modelo | Memoria pico (MB) |", "|---|---|"] +
                                                 [f"| {r.model} | {r.peak_mb:.1f} |" for _, r in df.iterrows()])
    for k, v in out.items():
        if v:
            (OUT / k).write_text(v + "\n")
            print("->", OUT / k)


if __name__ == "__main__":
    main()
