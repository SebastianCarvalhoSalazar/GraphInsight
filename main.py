"""GraphInsight: punto de entrada.

Sin argumentos abre la interfaz gráfica. Con --input se ejecuta sin GUI:

    python main.py --input data/sample/dataset.csv --output-dir output              # EASE (por defecto)
    python main.py --input data/sample/dataset.csv --algorithm original             # algoritmo histórico
    python main.py --input data/sample/dataset.csv --algorithm graphknn             # el original, corregido
    python main.py --input data/sample/dataset.csv --algorithm itemknn --k 10       # catálogos > 10^4 ítems

Algoritmos: ease (por defecto; ver docs/DECISION_MODELO_POR_DEFECTO.md), original (algoritmo histórico
del repositorio), graphknn (GraphKNN: el algoritmo original con sus defectos corregidos;
docs/GRAPHKNN.md) y el resto de presets de graphinsight/presets.py. Solo original y graphknn generan
SimilarUsers.csv.
"""
import argparse
import logging
import os
import sys

from RSystem import RecomendationSystem
from utils import Utils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_ALGORITHM = 'ease'
# EASE invierte una matriz densa |I|x|I|: por encima de este tamaño de catálogo el coste en tiempo
# (O(|I|^3)) y memoria (O(|I|^2)) desaconseja usarlo (docs/DECISION_MODELO_POR_DEFECTO.md, §2.4)
EASE_MAX_ITEMS = 10_000


def catalog_size_warning(n_items, algorithm):
    """Mensaje de aviso si el algoritmo elegido no es adecuado para el tamaño del catálogo (o None)."""
    if algorithm == 'ease' and n_items > EASE_MAX_ITEMS:
        return (f'El catálogo tiene {n_items} productos (> {EASE_MAX_ITEMS}): EASE puede ser lento y usar '
                'mucha memoria. Considere --algorithm itemknn.')
    return None


def main(filename, output_dir='output', algorithm=DEFAULT_ALGORITHM, k=None, sep=';', notify=True):
    """Ejecuta el pipeline completo y devuelve (recomendaciones, usuarios_similares | None)."""
    utils = Utils()
    recomendationsystem = RecomendationSystem()
    logger.info('_______START_______')
    df = utils._read_data(filename, sep=sep)
    sim = None
    if algorithm == 'original':
        G = recomendationsystem._buildGraph(df)
        rec, sim = recomendationsystem._predict(df, G)
        if k:
            rec = rec.iloc[:, :k]
        rec = rec.join(recomendationsystem._original_details(df, rec))
        utils._save_data(sim, os.path.join(output_dir, 'SimilarUsers'), index=True, index_label='usuario')
    elif algorithm == 'graphknn':
        rec, sim = recomendationsystem._predict_graphknn(df, k=k or 10, details=True)
        utils._save_data(sim, os.path.join(output_dir, 'SimilarUsers'), index=True, index_label='usuario')
    else:
        warning = catalog_size_warning(df['target'].nunique(), algorithm)
        if warning:
            logger.warning(warning)
        stale = os.path.join(output_dir, 'SimilarUsers.csv')
        if os.path.exists(stale):  # no se borra: solo se avisa de que no corresponde a esta ejecución
            logger.info('%s es de una ejecución anterior con --algorithm original o graphknn y no '
                        'se actualiza.', stale)
        rec = recomendationsystem.recommend(df, algorithm=algorithm, k=k or 10, details=True)
    utils._save_data(rec, os.path.join(output_dir, 'Recommendations'), index=True, index_label='usuario')
    if notify:
        utils._successful_process("!FINALIZADO CON EXITO!")
    logger.info('%d usuarios con recomendaciones -> %s', len(rec), os.path.abspath(output_dir))
    logger.info('_______END_______')
    return rec, sim


def parse_args(argv=None):
    from graphinsight.presets import PRESETS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', help='CSV con columnas source;target (si se omite, se abre la GUI)')
    ap.add_argument('--output-dir', default='output')
    ap.add_argument('--algorithm', default=DEFAULT_ALGORITHM,
                    choices=['original'] + sorted(PRESETS),
                    help=f'por defecto: {DEFAULT_ALGORITHM}')
    ap.add_argument('--k', type=int, default=None, help='nº de recomendaciones por usuario')
    ap.add_argument('--sep', default=';', help="delimitador del CSV (por defecto ';')")
    return ap.parse_args(argv)


def run(argv=None):
    args = parse_args(argv)
    if args.input:
        try:
            main(args.input, args.output_dir, args.algorithm, args.k, args.sep, notify=False)
        except ValueError as e:
            logger.error(str(e))
            return 2
        return 0
    from simplegui import Simplegui
    filename = Simplegui()._dirfile('.csv', 'Importar archivo CSV UTF-8:', 'CVS Files', '*.csv')
    if not filename:  # ventana cerrada o "Salir"
        logger.info('No se seleccionó ningún archivo. Saliendo.')
        return 0
    try:
        main(filename, args.output_dir, args.algorithm, args.k, args.sep)
    except ValueError as e:
        Utils()._successful_process(f"Error: {e}")
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(run())
