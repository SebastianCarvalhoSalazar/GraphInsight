# legacy/: código archivado (solo referencia)

Aquí está el código que se retiró al reorganizar el repositorio en `src/graphinsight/`. **No forma parte
del paquete:** `graphinsight` no lo importa y las pruebas (`tests/`) tampoco. Se conserva para poder
consultar y medir la implementación histórica.

| Archivo | Qué es | Qué lo sustituye |
|---|---|---|
| `RSystem.py` | Motor del algoritmo original (clase `RecomendationSystem`): grafo NetworkX, bucle de referencia `engine="reference"`, versión matricial, GraphKNN, puntuaciones y explicaciones, todo en una clase con métodos privados. Copia exacta del commit ed6a82c. | `graphinsight.recommend()` (`service.py`), `algorithms.py` (`original`, `graphknn`, presets), `explain.py` e `io.py` |

Los demás archivos de la raíz no se archivaron, sino que se migraron (con su historial en git):
`main.py` → `src/graphinsight/cli.py`, `utils.py` → `src/graphinsight/io.py` y
`simplegui.py` → `src/graphinsight/ui/desktop.py`.

**Quién lo usa:** solo `experiments/scalability.py`, para medir el tiempo del bucle NetworkX original (fila
«Original (NetworkX, bucle)»). Lo carga por ruta, sin importarlo como módulo del paquete.

**Equivalencia con el paquete:** la salida de `graphinsight recommend --algorithm original` es idéntica byte a
byte a la de este motor (comprobado con `data/sample/output/` en `tests/test_service.py` y `tests/test_cli.py`),
y la versión matricial se compara con el algoritmo del commit 90fead8 en `tests/test_equivalence.py`.

Para ejecutar las versiones históricas completas (con `main.py`, `utils.py` y `simplegui.py`), usar git:
`experiments/audit_findings.py --target original` (commit 90fead8) o `--target corregido` (commit ed6a82c).
