"""Verifica la bibliografía contra fuentes oficiales de metadatos.

- DOIs -> API REST de Crossref (https://api.crossref.org/works/{doi})
- arXiv -> API oficial de arXiv (https://export.arxiv.org/api/query?id_list=...)

Salida: results/references_verification.json (título, autores, venue, año).
Uso:  python experiments/verify_references.py [--cafile RUTA]
"""

import argparse
import json
import ssl
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REFS = [  # (clave, tipo, identificador)
    ("herlocker1999", "doi", "10.1145/312624.312682"),
    ("sarwar2001", "doi", "10.1145/371920.372071"),
    ("deshpande2004", "doi", "10.1145/963770.963776"),
    ("hu2008", "doi", "10.1109/ICDM.2008.22"),
    ("rendle2009bpr", "arxiv", "1205.2618"),
    ("ning2011slim", "doi", "10.1109/ICDM.2011.134"),
    ("steck2019ease", "arxiv", "1905.03375"),
    ("wang2019ngcf", "arxiv", "1905.08108"),
    ("he2020lightgcn", "arxiv", "2002.02126"),
    ("ying2018pinsage", "arxiv", "1806.01973"),
    ("wang2019kgat", "arxiv", "1905.07854"),
    ("cooper2014p3", "doi", "10.1145/2567948.2579244"),
    ("paudel2016rp3b", "doi", "10.1145/2955101"),
    ("eksombatchai2018pixie", "arxiv", "1711.07601"),
    ("dacrema2019progress", "arxiv", "1907.06902"),
    ("rendle2020ncf", "arxiv", "2005.09683"),
    ("krichene2020sampled", "doi", "10.1145/3394486.3403226"),
    ("rendle2022ials", "arxiv", "2110.14037"),
    ("anelli2023myth", "arxiv", "2308.00404"),
    ("ji2023leakage", "arxiv", "2010.11060"),
    ("abdollahpouri2019pop", "arxiv", "1901.07555"),
    ("harper2015movielens", "doi", "10.1145/2827872"),
    ("cantador2011hetrec", "doi", "10.1145/2043932.2044016"),
    ("jarvelin2002ndcg", "doi", "10.1145/582415.582418"),
    ("kipf2017gcn", "arxiv", "1609.02907"),
    ("johnson2017faiss", "arxiv", "1702.08734"),
    ("covington2016youtube", "doi", "10.1145/2959100.2959190"),
    ("vargas2011novelty", "doi", "10.1145/2043932.2043955"),
    ("koren2009mf", "doi", "10.1109/MC.2009.263"),
    ("jeh2003ppr", "doi", "10.1145/775152.775191"),
    ("schein2002coldstart", "doi", "10.1145/564376.564421"),
    ("malkov2018hnsw", "arxiv", "1603.09320"),
    ("mao2021ultragcn", "arxiv", "2110.15114"),
    ("zhou2010diversity", "arxiv", "0808.2670"),
    ("ge2010serendipity", "doi", "10.1145/1864708.1864761"),
    ("hou2024amazon2023", "arxiv", "2403.03952"),
    ("wan2018goodreads", "doi", "10.1145/3240323.3240369"),
    ("breese1998empirical", "arxiv", "1301.7363"),
    ("paszke2019pytorch", "arxiv", "1912.01703"),
]
UA = {"User-Agent": "graphinsight-reference-check/1.0"}


def get(url, ctx, retries=4):
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=ctx, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as ex:  # 429/503: espera progresiva y reintenta
            if ex.code not in (429, 503) or attempt == retries:
                raise
            time.sleep(10 * (attempt + 1))


def crossref(doi, ctx):
    m = json.loads(get(f"https://api.crossref.org/works/{doi}", ctx))["message"]
    date = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[None]])[
        0
    ]
    return {
        "title": (m.get("title") or [""])[0],
        "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in m.get("author", [])],
        "venue": (m.get("container-title") or [""])[0] or m.get("publisher", ""),
        "year": date[0],
        "url": f"https://doi.org/{doi}",
    }


def arxiv(aid, ctx):
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    e = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={aid}", ctx)).find("a:entry", ns)
    jr = e.find("x:journal_ref", ns)
    doi = e.find("x:doi", ns)
    cm = e.find("x:comment", ns)
    return {
        "title": " ".join(e.find("a:title", ns).text.split()),
        "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
        "venue": jr.text if jr is not None else "",
        "comment": cm.text if cm is not None else "",
        "doi": doi.text if doi is not None else "",
        "year": int(e.find("a:published", ns).text[:4]),
        "url": f"https://arxiv.org/abs/{aid}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cafile")
    a = ap.parse_args()
    ctx = ssl.create_default_context(cafile=a.cafile)
    path = Path("results/references_verification.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    for key, kind, ident in REFS:
        if out.get(key, {}).get("status") == "VERIFIED":
            continue  # ya verificada en una ejecución previa
        try:
            out[key] = {
                "status": "VERIFIED",
                "source": kind,
                "id": ident,
                **(crossref(ident, ctx) if kind == "doi" else arxiv(ident, ctx)),
            }
        except Exception as ex:  # se documenta, no se inventa
            out[key] = {"status": "UNVERIFIED", "source": kind, "id": ident, "error": repr(ex)}
        print(key, out[key]["status"], out[key].get("title", out[key].get("error"))[:90])
        time.sleep(3 if kind == "arxiv" else 0.5)  # respeta los límites de uso de la API de arXiv
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
