"""Configuración común de pytest.

Las pruebas usan el paquete instalado (``pip install -e ".[dev]"``); no se modifica ``sys.path``.
``reference_original.py`` (oráculo del algoritmo original, commit 90fead8) está en esta carpeta y pytest
la añade a la ruta de importación al recoger las pruebas.
"""
