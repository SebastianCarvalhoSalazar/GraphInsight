"""GraphInsight: punto de entrada.

Sin argumentos abre la interfaz gráfica (comportamiento original). Con --input se ejecuta sin GUI:

    python main.py --input input/dataset.csv --output-dir output
    python main.py --input input/dataset.csv --algorithm ease --k 10

Algoritmos: original (por defecto, algoritmo histórico del repositorio) y los presets definidos en
graphinsight/presets.py (ver resultados en docs/EXPERIMENTOS.md antes de elegir).
"""
import argparse
import logging
import os
import sys

from RSystem import RecomendationSystem
from utils import Utils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(filename, output_dir='output', algorithm='original', k=None, sep=';', notify=True):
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
        utils._save_data(sim, os.path.join(output_dir, 'SimilarUsers'), index=True, index_label='usuario')
    else:
        rec = recomendationsystem.recommend(df, algorithm=algorithm, k=k or 10)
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
    ap.add_argument('--algorithm', default='original', choices=['original'] + sorted(PRESETS))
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
