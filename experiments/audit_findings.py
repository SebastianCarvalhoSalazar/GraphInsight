"""Reproduce, con pruebas ejecutables, los hallazgos de la auditoría del motor original.

Cada hallazgo se ejecuta contra una versión concreta del código:

    python experiments/audit_findings.py --target original    # commit 90fead8 (antes de los cambios)
    python experiments/audit_findings.py --target corregido   # commit ed6a82c (después de corregirlos)

Las dos versiones se extraen con `git show` (RSystem.py, utils.py, main.py, simplegui.py y, en
`corregido`, el paquete graphinsight/ y tests/ de ese commit) a una carpeta temporal, de modo que la evidencia
"antes" y "después" sigue siendo reproducible aunque el código se reorganice. ed6a82c es la última
versión con esos archivos en la raíz; después se reorganizaron en src/graphinsight (la API cambió) y
RSystem.py se archivó en legacy/.
Salida: results/audit_findings_<target>.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_COMMIT = "90fead8"
CORRECTED_COMMIT = "ed6a82c"
COMMITS = {"original": ORIGINAL_COMMIT, "corregido": CORRECTED_COMMIT}
ROOT_FILES = ("RSystem.py", "utils.py", "main.py", "simplegui.py")
SYNTHETIC = ROOT / "data" / "sample" / "dataset.csv"
ML100K = ROOT / "data" / "raw" / "ml-100k" / "u.data"


# --------------------------------------------------------------------------- utilidades
def _install_gui_stub() -> bool:
    """El motor original importa PySimpleGUI (y por tanto tkinter) al cargarse. En un servidor sin
    tkinter eso impide importar el motor; para poder auditarlo se instala un stub mínimo."""
    try:
        import PySimpleGUI  # noqa: F401

        return False
    except Exception:
        stub = types.ModuleType("PySimpleGUI")
        stub.Popup = lambda *a, **k: None
        for name in ("SetOptions", "PopupGetFile", "theme", "Text", "Button", "Window"):
            setattr(stub, name, lambda *a, **k: None)
        sys.modules["PySimpleGUI"] = stub
        return True


def load_target(target: str) -> Path:
    """Devuelve un directorio importable con el código a auditar."""
    commit = COMMITS[target]
    tmp = Path(tempfile.mkdtemp(prefix=f"gi_{target}_"))
    paths = list(ROOT_FILES) + (["graphinsight", "tests"] if target == "corregido" else [])
    archive = subprocess.run(["git", "archive", commit, *paths], cwd=ROOT, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
    return tmp


def import_engine(code_dir: Path):
    for m in ("RSystem", "utils", "main", "simplegui"):
        sys.modules.pop(m, None)
    sys.path.insert(0, str(code_dir))
    rs_mod = importlib.import_module("RSystem")
    ut_mod = importlib.import_module("utils")
    if not (Path(code_dir) / "graphinsight").is_dir():  # el código original no usa el paquete graphinsight
        sys.path.remove(str(code_dir))
    return rs_mod.RecomendationSystem(), ut_mod.Utils()


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def ml100k_positive() -> pd.DataFrame | None:
    if not ML100K.exists():
        return None
    df = pd.read_csv(ML100K, sep="\t", names=["u", "i", "r", "t"])
    df = df[df.r >= 4]
    return pd.DataFrame({"source": "U" + df.u.astype(str), "target": "I" + df.i.astype(str)})


def finding(fid, title, category, expected, observed, reproduced, **evidence):
    return {
        "id": fid,
        "title": title,
        "category": category,
        "expected": expected,
        "observed": observed,
        "reproduced": bool(reproduced),
        "evidence": evidence,
    }


# --------------------------------------------------------------------------- hallazgos
def f01_output_without_user(rs, ut, code_dir):
    """El CSV de salida debe identificar al usuario de cada fila."""
    df = pd.DataFrame({"source": ["u1", "u1", "u2", "u2", "u3"], "target": ["a", "b", "a", "c", "b"]})
    G = rs._buildGraph(df)
    rec, sim = quiet(rs._predict, df, G)
    with tempfile.TemporaryDirectory() as d:
        if "index" in ut._save_data.__code__.co_varnames:  # versión corregida
            ut._save_data(rec, os.path.join(d, "rec"), index=True)
        else:
            ut._save_data(rec, os.path.join(d, "rec"))
        out = pd.read_csv(os.path.join(d, "rec.csv"), sep=";", encoding="utf-8-sig")
    users_in_file = set(out.astype(str).values.ravel()) & {"u1", "u2", "u3"}
    return finding(
        "F01",
        "El CSV de recomendaciones no contiene el identificador del usuario",
        "bug confirmado",
        "cada fila identifica a su usuario",
        f"columnas={list(out.columns)}; usuarios presentes={sorted(users_in_file)}",
        reproduced=len(users_in_file) == 0,
        header=list(out.columns),
    )


def f02_silently_dropped_users(rs, ut, code_dir):
    """Usuarios sin recomendación desaparecen del resultado sin aviso."""
    res = {}
    for name, df in (("synthetic", pd.read_csv(SYNTHETIC, sep=";")), ("ml100k_pos", ml100k_positive())):
        if df is None:
            continue
        G = rs._buildGraph(df)
        t = time.perf_counter()
        rec, _ = quiet(rs._predict, df, G)
        elapsed = time.perf_counter() - t
        users = set(df.source)
        dropped = sorted(users - set(rec.index.astype(str)))
        # causa raíz: el conjunto de "más similares" sólo posee ítems que el usuario ya tiene
        cause = 0
        U = rs._get_nodes_from_partition(G, "User")
        P = rs._get_nodes_from_partition(G, "Product")
        for u in dropped:
            sim = rs._most_similar_users(G, u, U, P)
            if all(set(G[v]) <= set(G[u]) for v in sim):
                cause += 1
        res[name] = {
            "users": len(users),
            "dropped": len(dropped),
            "dropped_pct": 100 * len(dropped) / len(users),
            "dropped_explained_by_subset_neighbours": cause,
            "predict_seconds": round(elapsed, 2),
            "examples": dropped[:5],
        }
    reproduced = any(v["dropped"] > 0 for v in res.values())
    return finding(
        "F02",
        "Usuarios omitidos silenciosamente del resultado",
        "bug confirmado / limitación algorítmica",
        "todo usuario recibe recomendaciones o se informa por qué no",
        "; ".join(f"{k}: {v['dropped']}/{v['users']} omitidos" for k, v in res.items()),
        reproduced,
        **res,
    )


def f03_zero_overlap(rs, ut, code_dir):
    df = pd.DataFrame({"source": ["U1", "U2", "U3", "U4"], "target": ["P1", "P2", "P3", "P4"]})
    rec, sim = quiet(rs._predict, df, rs._buildGraph(df))
    row = [x for x in rec.loc["U1"].tolist() if x != "NA"]
    return finding(
        "F03",
        "Sin solapamiento (similitud máxima = 0) se recomienda el catálogo de todos los usuarios",
        "limitación algorítmica",
        "sin evidencia colaborativa no hay vecinos (o se usa un fallback explícito)",
        f"U1 (sin nada en común con nadie) recibe {row}; vecinos={[x for x in sim.loc['U1'] if x != 'NA']}",
        reproduced=len(row) == 3,
    )


def f04_unnormalised_similarity(rs, ut, code_dir):
    """|N(u)∩N(v)|/|P| es un recuento escalado por una constante: favorece a usuarios muy activos."""
    df = ml100k_positive()
    if df is None:
        return finding(
            "F04", "Similitud no normalizada", "inconsistencia matemática", "-", "ML-100K no disponible", False
        )
    G = rs._buildGraph(df)
    U = rs._get_nodes_from_partition(G, "User")
    P = rs._get_nodes_from_partition(G, "Product")
    deg = {u: G.degree(u) for u in U}
    rng = np.random.default_rng(0)
    sample = rng.choice(sorted(U), size=200, replace=False)
    nb_deg, ranks = [], []
    order = np.argsort(np.argsort([deg[u] for u in sorted(U)]))
    pct = dict(zip(sorted(U), order / (len(U) - 1)))
    for u in sample:
        s = rs._most_similar_users(G, u, U, P)
        nb_deg.append(np.mean([deg[v] for v in s]))
        ranks.append(np.mean([pct[v] for v in s]))
    # demostración analítica: el ranking es idéntico al de la intersección sin normalizar
    u0 = sample[0]
    raw = sorted(((len(set(G[u0]) & set(G[v])), v) for v in U if v != u0), reverse=True)[:5]
    sc = sorted(((rs._user_similarity(G, u0, v, P), v) for v in U if v != u0), reverse=True)[:5]
    same_order = [v for _, v in raw] == [v for _, v in sc]
    return finding(
        "F04",
        "La 'similitud' es un conteo de co-ocurrencias escalado por |P| (no Jaccard/coseno)",
        "inconsistencia matemática / limitación algorítmica",
        "una similitud normalizada por la actividad de cada usuario",
        f"grado medio de los vecinos elegidos={np.mean(nb_deg):.1f} vs grado medio de usuarios={np.mean(list(deg.values())):.1f}; "
        f"percentil medio de actividad de los vecinos={100 * np.mean(ranks):.1f}",
        reproduced=np.mean(ranks) > 0.75 and same_order,
        neighbour_mean_degree=float(np.mean(nb_deg)),
        user_mean_degree=float(np.mean(list(deg.values()))),
        neighbour_activity_percentile=float(100 * np.mean(ranks)),
        ranking_equals_raw_overlap=same_order,
    )


def f05_unbounded_ties(rs, ut, code_dir):
    df = pd.read_csv(SYNTHETIC, sep=";")
    G = rs._buildGraph(df)
    _, sim = quiet(rs._predict, df, G)
    n = (sim != "NA").sum(axis=1)
    return finding(
        "F05",
        "El vecindario es 'todos los empatados en el máximo': tamaño no acotado",
        "limitación algorítmica",
        "vecindario de tamaño k controlado",
        f"tamaño del vecindario: mín={n.min()}, mediana={n.median()}, máx={n.max()}",
        reproduced=n.max() > 50,
        min=int(n.min()),
        median=float(n.median()),
        max=int(n.max()),
        p95=float(n.quantile(0.95)),
    )


_DETERMINISM_SNIPPET = r"""
import sys, io, contextlib, json, types
try:
    import PySimpleGUI
except Exception:
    s = types.ModuleType('PySimpleGUI'); s.Popup = lambda *a, **k: None
    for n in ('SetOptions','PopupGetFile','theme','Text','Button','Window'): setattr(s, n, lambda *a, **k: None)
    sys.modules['PySimpleGUI'] = s
sys.path.insert(0, sys.argv[1])
import pandas as pd
from RSystem import RecomendationSystem
rs = RecomendationSystem(); df = pd.read_csv(sys.argv[2], sep=';')
with contextlib.redirect_stdout(io.StringIO()):
    rec, _ = rs._predict(df, rs._buildGraph(df))
print(json.dumps({str(k): [x for x in v if x != 'NA'] for k, v in zip(rec.index, rec.values.tolist())}))
"""


def f06_nondeterminism(rs, ut, code_dir):
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run(
            [sys.executable, "-c", _DETERMINISM_SNIPPET, str(code_dir), str(SYNTHETIC)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    a, b = outs
    common = set(a) & set(b)
    diff_order = sum(a[u] != b[u] for u in common)
    diff_set = sum(set(a[u]) != set(b[u]) for u in common)
    return finding(
        "F06",
        "El orden de las recomendaciones depende de PYTHONHASHSEED (no reproducible)",
        "bug confirmado (reproducibilidad)",
        "misma entrada => misma salida",
        f"{diff_order}/{len(common)} usuarios con orden distinto entre dos ejecuciones; "
        f"{diff_set} con conjunto distinto",
        reproduced=diff_order > 0,
        users_with_different_order=diff_order,
        users_with_different_set=diff_set,
        users=len(common),
    )


def f07_name_collision(rs, ut, code_dir):
    df = pd.DataFrame({"source": ["A", "A", "B", "X"], "target": ["X", "Y", "Y", "Z"]})
    observed, crashed = "", False
    try:
        G = rs._buildGraph(df)
        observed = f"nodo 'X' fusionado con atributos {dict(G.nodes['X'])}; "
        quiet(rs._predict, df, G)
        observed += "predict terminó sin error"
    except SystemExit:
        crashed = True
        observed += "SystemExit"
    except Exception as e:  # noqa: BLE001
        crashed = True
        observed += f"{type(e).__name__}: {e}"
    return finding(
        "F07",
        "Usuario y producto con el mismo nombre se fusionan en un nodo y el proceso falla",
        "bug confirmado",
        "usuarios y productos en particiones disjuntas, o error de validación claro",
        observed,
        reproduced=crashed and "AssertionError" in observed,
    )


def f08_cancel_dialog(rs, ut, code_dir):
    """Simula que el diálogo devuelve None (ventana cerrada / 'Salir') y ejecuta el flujo de main."""
    sys.path.insert(0, str(code_dir))
    for m in ("main", "simplegui"):
        sys.modules.pop(m, None)
    try:
        m = importlib.import_module("main")
        if hasattr(m, "run"):  # versión corregida: run() orquesta GUI + pipeline
            import simplegui

            simplegui.Simplegui._dirfile = lambda self, *a, **k: None
            code = m.run([])
            observed, reproduced = f"run() terminó limpiamente con código {code}", code != 0
        else:  # versión original: el bloque __main__ llama main(filename) sin comprobar None
            m.utils, m.recomendationsystem = ut, rs
            try:
                m.main(None)
                observed, reproduced = "sin error", False
            except Exception as e:  # noqa: BLE001
                observed, reproduced = f"excepción no controlada {type(e).__name__}: {e}", True
    finally:
        if not (Path(code_dir) / "graphinsight").is_dir():
            sys.path.remove(str(code_dir))
    return finding(
        "F08",
        "Cerrar la ventana o pulsar 'Salir' provoca una excepción no controlada",
        "bug confirmado",
        "salida limpia",
        observed,
        reproduced,
    )


def f09_misleading_errors(rs, ut, code_dir):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("source,target\nu1,a\nu2,a\n")
    observed = ""
    try:
        df = ut._read_data(f.name)
        observed = f"columnas leídas={list(df.columns)}; "
        rs._buildGraph(df)
        observed += "sin error"
    except SystemExit:
        observed += (
            "SystemExit tras mensaje 'Column names must be: source | target' (el problema real era el delimitador)"
        )
    except Exception as e:  # noqa: BLE001
        observed += f"{type(e).__name__}: {e}"
    finally:
        os.unlink(f.name)
    return finding(
        "F09",
        "except genérico + exit(): errores ocultos y mensajes engañosos (CSV con ',')",
        "deuda técnica / riesgo",
        "mensaje que indique el delimitador esperado",
        observed,
        reproduced="SystemExit" in observed,
    )


def f10_quadratic_scaling(rs, ut, code_dir):
    rng = np.random.default_rng(0)
    rows = []
    for U in (500, 1000, 2000, 4000):
        E = 5 * U
        df = pd.DataFrame(
            {
                "source": [f"C{x}" for x in rng.integers(1, U + 1, E)],
                "target": [f"P{x}" for x in rng.integers(1, 201, E)],
            }
        )
        t = time.perf_counter()
        G = rs._buildGraph(df)
        tb = time.perf_counter() - t
        t = time.perf_counter()
        quiet(rs._predict, df, G)
        tp = time.perf_counter() - t
        rows.append({"users": U, "interactions": E, "build_s": round(tb, 3), "predict_s": round(tp, 3)})
    slope_b = np.polyfit(np.log([r["users"] for r in rows]), np.log([max(r["build_s"], 1e-4) for r in rows]), 1)[0]
    slope_p = np.polyfit(np.log([r["users"] for r in rows]), np.log([r["predict_s"] for r in rows]), 1)[0]
    return finding(
        "F10",
        "Complejidad cuadrática en construcción del grafo y en predicción",
        "limitación de escalabilidad",
        "construcción ~O(|E|); predicción sub-cuadrática o paralelizable",
        f"exponente empírico (log-log): build={slope_b:.2f}, predict={slope_p:.2f}",
        reproduced=slope_p > 1.6,
        rows=rows,
        exponent_build=float(slope_b),
        exponent_predict=float(slope_p),
    )


def f11_gui_coupling(rs, ut, code_dir, stubbed):
    src = (Path(code_dir) / "utils.py").read_text()
    top_level_gui = any(l.startswith(("from PySimpleGUI", "import PySimpleGUI")) for l in src.splitlines())
    return finding(
        "F11",
        "El motor depende de PySimpleGUI/tkinter al importarse: no se puede usar sin GUI",
        "deuda técnica / riesgo de despliegue",
        "núcleo importable en un servidor sin pantalla",
        f"import de PySimpleGUI a nivel de módulo en utils.py={top_level_gui}; tkinter disponible={not stubbed}",
        reproduced=top_level_gui,
    )


def f12_duplicates_and_weights(rs, ut, code_dir):
    df = pd.read_csv(SYNTHETIC, sep=";")
    G = rs._buildGraph(df)
    dup = int(df.duplicated().sum())
    return finding(
        "F12",
        "Interacciones repetidas y su intensidad se descartan (grafo no ponderado)",
        "limitación algorítmica",
        "frecuencia/peso disponible como señal",
        f"{dup} filas duplicadas en data/sample/dataset.csv; aristas en el grafo={G.number_of_edges()} de {len(df)} filas",
        reproduced=dup > 0 and G.number_of_edges() < len(df),
        duplicates=dup,
        edges=G.number_of_edges(),
    )


def f13_main_globals(rs, ut, code_dir):
    sys.path.insert(0, str(code_dir))
    sys.modules.pop("main", None)
    try:
        m = importlib.import_module("main")
        try:
            with tempfile.TemporaryDirectory() as d:  # nunca escribir en output/ del repositorio
                if "output_dir" in m.main.__code__.co_varnames:
                    quiet(m.main, str(SYNTHETIC), output_dir=d, notify=False)
                else:
                    cwd = os.getcwd()
                    os.chdir(d)
                    try:
                        quiet(m.main, str(SYNTHETIC))
                    finally:
                        os.chdir(cwd)
            observed, reproduced = "main() se pudo invocar al importar el módulo", False
        except NameError as e:
            observed, reproduced = f"NameError: {e}", True
        except Exception as e:  # noqa: BLE001
            observed, reproduced = f"{type(e).__name__}: {e}", False
    finally:
        sys.path.remove(str(code_dir))
    return finding(
        "F13",
        "main() depende de variables globales creadas bajo __main__: no es reutilizable",
        "deuda técnica",
        "main() importable y testeable",
        observed,
        reproduced,
    )


def f14_no_evaluation(rs, ut, code_dir):
    has_tests = any((Path(code_dir) / p).exists() for p in ("tests", "test"))
    files = [Path(code_dir) / f for f in ("RSystem.py", "utils.py")] + sorted(
        (Path(code_dir) / "graphinsight").glob("*.py")
    )
    src = "".join(f.read_text() for f in files if f.exists())
    has_metrics = any(k in src.lower() for k in ("precision", "recall", "ndcg", "train_test", "split"))
    return finding(
        "F14",
        "No hay protocolo de evaluación (split, métricas) ni pruebas",
        "deuda técnica / riesgo científico",
        "métricas offline reproducibles y tests",
        f"tests={has_tests}; métricas en el código={has_metrics}",
        reproduced=not has_tests and not has_metrics,
    )


def f15_numeric_ids(rs, ut, code_dir):
    """IDs con ceros a la izquierda ('001' y '1') no deben fusionarse."""
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write("source;target\n001;P1\n1;P2\n002;P1\n")
    try:
        df = ut._read_data(f.name)
    finally:
        os.unlink(f.name)
    n = df["source"].nunique()
    return finding(
        "F15",
        "Los identificadores numéricos se convierten a enteros: '001' y '1' se fusionan",
        "bug confirmado (integridad de datos)",
        "3 usuarios distintos",
        f"usuarios leídos={df['source'].tolist()} -> {n} distintos",
        reproduced=n != 3,
    )


def run(target: str):
    stubbed = _install_gui_stub()
    code_dir = load_target(target)
    rs, ut = import_engine(code_dir)
    checks = [
        f01_output_without_user,
        f02_silently_dropped_users,
        f03_zero_overlap,
        f04_unnormalised_similarity,
        f05_unbounded_ties,
        f06_nondeterminism,
        f07_name_collision,
        f08_cancel_dialog,
        f09_misleading_errors,
        f10_quadratic_scaling,
        f12_duplicates_and_weights,
        f13_main_globals,
        f14_no_evaluation,
        f15_numeric_ids,
    ]
    results = []
    for chk in checks:
        t = time.perf_counter()
        try:
            r = chk(rs, ut, code_dir)
        except Exception as e:  # noqa: BLE001 - un fallo de la prueba se documenta, no se oculta
            r = finding(
                chk.__name__, chk.__doc__ or chk.__name__, "error de la prueba", "-", f"{type(e).__name__}: {e}", False
            )
        r["seconds"] = round(time.perf_counter() - t, 2)
        results.append(r)
        print(f"[{r['id']}] reproducido={r['reproduced']}  {r['title']}\n      -> {r['observed']}")
    results.insert(10, f11_gui_coupling(rs, ut, code_dir, stubbed))
    print(f"[F11] reproducido={results[10]['reproduced']}  {results[10]['title']}\n      -> {results[10]['observed']}")
    out = ROOT / "results" / f"audit_findings_{target}.json"
    out.parent.mkdir(exist_ok=True)
    meta = {
        "target": target,
        "commit": COMMITS[target],
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    out.write_text(json.dumps({"meta": meta, "findings": results}, indent=1, ensure_ascii=False, default=str))
    print("->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(COMMITS), default="original")
    run(ap.parse_args().target)
