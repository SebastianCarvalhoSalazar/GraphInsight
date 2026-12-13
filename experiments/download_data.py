"""Descarga los datasets públicos desde su fuente oficial (GroupLens) y verifica su integridad.

    python experiments/download_data.py [--cafile RUTA_CA]

- MovieLens 100K / 1M: se verifican contra los MD5 oficiales publicados junto a cada zip.
- HetRec 2011 Last.fm 2K: GroupLens no publica checksum; se verifica contra el SHA-256 observado al
  descargarlo para esta auditoría (2026-12-12). Si no coincide se avisa (el archivo pudo cambiar).

Licencias (resumen; leer el README de cada dataset):
- MovieLens: uso en investigación; prohibido redistribuir sin permiso y uso comercial sin permiso;
  citar Harper & Konstan (2015), doi:10.1145/2827872.
- HetRec 2011 Last.fm 2K: uso no comercial.
Por eso los datos NO se versionan en este repositorio (data/raw está en .gitignore).

Nota sobre TLS: files.grouplens.org encadena su certificado a "emSign Root CA - G1", presente en el
almacén de Mozilla (paquete `certifi`). Si su sistema no lo incluye, pase --cafile con un bundle que sí.
"""

import argparse
import hashlib
import ssl
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://files.grouplens.org/datasets"
DATASETS = {
    "ml-100k": (f"{BASE}/movielens/ml-100k.zip", "md5-url", f"{BASE}/movielens/ml-100k.zip.md5"),
    "ml-1m": (f"{BASE}/movielens/ml-1m.zip", "md5-url", f"{BASE}/movielens/ml-1m.zip.md5"),
    "lastfm-2k": (
        f"{BASE}/hetrec2011/hetrec2011-lastfm-2k.zip",
        "sha256",
        "6738f48195667ff03caaab4d32ca9a3133d8cc026b7c3cdaf6ce1010e913c59c",
    ),
}
UA = {"User-Agent": "graphinsight-data-download/1.0"}


def fetch(url, ctx):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=ctx, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cafile")
    ap.add_argument("--only", nargs="*", choices=list(DATASETS))
    a = ap.parse_args()
    ctx = ssl.create_default_context(cafile=a.cafile)
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, kind, ref) in DATASETS.items():
        if a.only and name not in a.only:
            continue
        blob = fetch(url, ctx)
        if kind == "md5-url":
            expected = fetch(ref, ctx).decode().split("=")[-1].strip()
            got = hashlib.md5(blob).hexdigest()
        else:
            expected, got = ref, hashlib.sha256(blob).hexdigest()
        status = "OK" if got == expected else "NO COINCIDE"
        print(f"{name}: {len(blob) / 1e6:.1f} MB, {kind} {status} ({got})")
        if status != "OK" and kind == "md5-url":
            raise SystemExit(f"Checksum oficial no coincide para {name}: abortando")
        zpath = RAW / Path(url).name
        zpath.write_bytes(blob)
        target = RAW / name if name == "lastfm-2k" else RAW
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)


if __name__ == "__main__":
    main()
