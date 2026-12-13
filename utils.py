import logging
import os

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("source", "target")


class Utils:

    def _read_data(self, filename, sep=';'):
        """ _read_data: Lee archivos CSV UTF-8 con ';' como delimitador (configurable con `sep`).
            Input: Ruta del archivo
            Output: DataFrame con, al menos, las columnas `source` (usuario) y `target` (producto)
            Errores: ValueError con un mensaje accionable si no hay archivo, si el delimitador no
                     coincide o si faltan columnas.
        """
        if not filename:
            raise ValueError("No se seleccionó ningún archivo.")
        logger.info('Reading file: {}'.format(filename))
        df = pd.read_csv(filename, sep=sep, dtype=str, encoding='utf-8-sig')
        df.columns = [str(c).strip() for c in df.columns]
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            hint = ""
            if len(df.columns) == 1:
                for cand in (",", "\t", "|"):
                    if cand in df.columns[0]:
                        hint = f" El archivo parece usar {cand!r} como delimitador; se esperaba {sep!r}."
            raise ValueError(f"Faltan las columnas {missing}. Columnas leídas: {list(df.columns)}.{hint} "
                             f"Recuerde: los nombres de columna deben ser source | target.")
        n = len(df)
        df = df.dropna(subset=list(REQUIRED_COLUMNS))
        if len(df) < n:
            logger.warning('Se descartaron %d filas con source/target vacío', n - len(df))
        return df

    def _fillna(self, df):
        """ _fillna: Funcion desarrollada para llenar valores faltantes con "NR".
            Input: DataFrame
            Output: DataFrame
        """
        logger.info('Filling NaN values')
        df = df.fillna("NR")
        return df

    def _save_data(self, df, filename, index=False, index_label=None):
        """ _save_data: Guarda un DataFrame como ".csv" (';', UTF-8 con BOM para Excel).
            Input: DataFrame, ruta sin extensión; `index=True` conserva el índice (p. ej. el usuario)
            Output: ruta del archivo (sin extensión). Crea el directorio si no existe.
        """
        logger.info('Saving data...')
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        df.to_csv(filename + '.csv', index=index, index_label=index_label, header=True, sep=";",
                  encoding='utf-8-sig')
        return filename

    def _successful_process(self, message):
        """ _successful_process: Muestra un Popup con `message`. Si no hay interfaz gráfica disponible
            (servidor sin tkinter/pantalla), registra el mensaje en el log en lugar de fallar.
            Input: String
            Output: Popup o línea de log
        """
        try:
            from PySimpleGUI import Popup  # import diferido: el núcleo no depende de la GUI
            Popup(message, keep_on_top=True)
        except Exception:  # noqa: BLE001 - sin GUI disponible
            logger.info(message)
