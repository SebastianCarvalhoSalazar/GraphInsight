# Auditoría técnica end-to-end

**Alcance.** Repositorio `GraphInsight` en el commit `90fead8`: 5 archivos Python, unas 200 líneas.
Se revisaron la arquitectura, la formulación matemática, los datos, la complejidad, la calidad del
código, las pruebas, la experiencia de uso y la documentación.

**Método.** Ningún hallazgo se da por confirmado sin una prueba ejecutable. Cada hallazgo se reproduce
con `experiments/audit_findings.py`, que puede ejecutarse contra el código original (lo extrae de git)
o contra la versión corregida (commit `ed6a82c`, también extraída de git):

```bash
python experiments/audit_findings.py --target original    # -> results/audit_findings_original.json
python experiments/audit_findings.py --target corregido   # -> results/audit_findings_corregido.json
```

Las correcciones tienen además pruebas de regresión en `tests/test_service.py`, `tests/test_io.py` y
`tests/test_cli.py`. Los hallazgos experimentales (calidad de las recomendaciones) salen de los
benchmarks de `docs/EXPERIMENTOS.md`.

> **Nombres de archivo.** Este documento audita el código del commit `90fead8`. `main.py`,
> `simplegui.py`, `utils.py` y `RSystem.py` eran archivos de la raíz en esa versión; en la
> reorganización 0.3 los tres primeros se migraron a `src/graphinsight/` (`cli.py`, `ui/desktop.py`,
> `io.py`) y `RSystem.py` se archivó en `legacy/` (ver `legacy/README.md`).

**Clasificación.** Cada hallazgo es un bug confirmado, un riesgo técnico, una limitación algorítmica,
una inconsistencia matemática, una deuda técnica o una oportunidad de mejora.

## 1. Arquitectura original

```
main.py ──► simplegui.Simplegui._dirfile()  (diálogo PySimpleGUI)
   │
   ├──► utils.Utils._read_data()            pd.read_csv(sep=';')
   ├──► RSystem._buildGraph()               nx.from_pandas_edgelist + _setPartitions
   ├──► RSystem._predict()                  bucle O(U²) de intersecciones de conjuntos
   └──► utils.Utils._save_data()            to_csv(index=False)  ← pierde el usuario (F01)
```

- **Responsabilidades mezcladas.** `utils` (E/S) importa la GUI, y `RSystem` importa `utils` para
  mostrar popups. El núcleo no podía usarse sin interfaz gráfica (F11).
- **Sin capa de evaluación, sin pruebas, sin dependencias declaradas** (F14). El README listaba
  `numpy` y `statistics`, importados pero no usados, y omitía PySimpleGUI.
- **Datos.** El grafo se construye solo con aristas no ponderadas: las repeticiones se pierden (F12) y
  no hay atributos ni marcas temporales.

## 2. Inventario de hallazgos

En la tabla, "Antes" es el resultado de la prueba contra el código original y "Después" contra el
código actual.

| ID | Hallazgo | Componente / causa raíz | Clasificación | Antes | Después |
|---|---|---|---|---|---|
| F01 | El CSV de recomendaciones **no identifica al usuario** | `utils._save_data` usa `index=False`, pero el usuario está en el índice del DataFrame | bug confirmado | cabecera `0;1;2…`, ningún usuario en el archivo | columna `usuario` ✅ |
| F02 | **Usuarios omitidos en silencio** | si el vecindario solo tiene ítems que el usuario ya posee, `recommendProducts` queda vacío y el usuario se descarta (`else: pass`) | bug / limitación algorítmica | 6/998 en `data/sample/dataset.csv`; las 6 causas confirmadas como "vecinos ⊆ usuario"; 0/942 en ML-100K | se conserva la lógica original (compatibilidad) y **se avisa en el log**; corregido en **GraphKNN** (`--algorithm graphknn`): respaldo de popularidad, 0 usuarios omitidos ✅ |
| F03 | Sin solapamiento con nadie, **todos los usuarios son vecinos** y se recomienda el catálogo de todos | `max(similarities)` = 0 incluye a todos | limitación algorítmica | U1 recibe P2, P3, P4 sin evidencia | se conserva en el modo original; corregido en **GraphKNN**: sin productos en común no hay vecinos ✅ |
| F04 | La "similitud" es un **conteo de co-ocurrencias** escalado por la constante `|P|` | `len(shared)/len(proj_nodes)`: el denominador no depende del par | inconsistencia matemática | ranking idéntico al de `|N(u)∩N(v)|`; los vecinos elegidos tienen grado medio 258,6 frente a 58,8 de media (**percentil 94** de actividad, ML-100K) | se conserva en el original; corregido en **GraphKNN**: coseno con *shrink* e IUF opcional (Breese et al. 1998) ✅ |
| F05 | El vecindario son **todos los empatados en el máximo**: tamaño no controlado | `similarities[max_similarity]` | limitación algorítmica | de 1 a 241 vecinos (mediana 6) | corregido en **GraphKNN**: k vecinos (ablation C3, `docs/GRAPHKNN.md`) ✅ |
| F06 | **Salida no reproducible**: el orden depende de `PYTHONHASHSEED` | `Counter` + `sorted` estable sobre listas construidas desde `set` | bug confirmado (reproducibilidad) | **902/992** usuarios con distinto orden entre dos ejecuciones | 0/992 ✅ (desempate por etiqueta) |
| F07 | Una etiqueta que es usuario **y** producto fusiona nodos y **aborta** | NetworkX usa la etiqueta como clave de nodo; `_setPartitions` asigna "Product" y luego el `assert` falla | bug confirmado | `AssertionError` sin mensaje | `ValueError` explicativo ✅ |
| F08 | Cerrar la ventana o pulsar "Salir" lanza una **excepción no controlada** | `_dirfile` devuelve `None` y `main(None)` llama a `read_csv(None)` | bug confirmado | `ValueError: Invalid file path…` | `run()` termina con código 0 ✅ |
| F09 | `except:` genérico + `exit()` **oculta errores** y da mensajes engañosos | un CSV con `,` se lee como una sola columna y el mensaje culpa a los nombres de columna | deuda técnica / riesgo | `SystemExit` con "Column names must be…" | `ValueError` que detecta el delimitador ✅ |
| F10 | **Complejidad cuadrática** en la construcción del grafo y en la predicción | `n in df['target'].values` es O(|E|) por nodo; bucle Python de intersecciones O(U²·d̄) | limitación de escalabilidad | exponentes empíricos ≈ 1,8 (construcción) y ≈ 2,1 (predicción); con 4.000 usuarios, 5,5 s + 18,7 s | con 4.000 usuarios, 0,04 s + 0,46 s; exponentes ≈ 1,1 y ≈ 1,3; predicción vectorizada **equivalente** (`tests/test_equivalence.py`); ver escalabilidad en `docs/EXPERIMENTOS.md` ✅ |
| F11 | El núcleo **depende de PySimpleGUI/tkinter al importarse** | `from PySimpleGUI import Popup` a nivel de módulo en `utils.py` | deuda técnica / riesgo de despliegue | no importable sin tkinter (confirmado en este contenedor) | import diferido con *fallback* a log ✅ |
| F12 | **Repeticiones e intensidad descartadas** | `from_pandas_edgelist` sin peso | limitación algorítmica | 575 filas duplicadas → 4.425 aristas de 5.000 filas | se conserva (binario); la señal se recoge en el roadmap (A3) |
| F13 | `main()` depende de **variables globales** creadas en `__main__` | `utils` y `recomendationsystem` solo existen al ejecutar el script | deuda técnica | `NameError` al invocarlo importado | `main()` reutilizable + CLI ✅ |
| F14 | **Sin protocolo de evaluación ni pruebas** | — | deuda técnica / riesgo científico | sin tests ni métricas | 38 tests + framework de evaluación ✅ |
| F15 | **IDs numéricos convertidos a entero**: `001` y `1` se fusionan | `pd.read_csv` infiere `int64` | bug confirmado (integridad de datos) | 3 usuarios → 2 | lectura como texto ✅ |
| F16 | El algoritmo original **rinde por debajo de recomendar lo más popular** en ML-100K y ML-1M (y muy por debajo de cualquier vecindario top-k en los tres datasets) | consecuencia combinada de F04, F05 y del desempate arbitrario | limitación algorítmica (alto impacto) | NDCG@10: 0,051 frente a 0,080 de MostPop (ML-100K); 0,019 frente a 0,079 (ML-1M). En Last.fm queda por encima de MostPop: 0,116 frente a 0,088 | alternativas evaluadas (`docs/EXPERIMENTOS.md`); EASE es ahora el valor por defecto de `main.py` (`docs/DECISION_MODELO_POR_DEFECTO.md`) ✅ |
| F17 | **Empates masivos en la frontera del top-10** del algoritmo original | puntuaciones enteras (nº de vecinos) con vecindarios de un solo usuario en la mayoría de los casos: el orden dentro del empate no aporta información | limitación algorítmica | ver `results/*/ties.json` | corregido en **GraphKNN**: k vecinos + peso = similitud^ρ eliminan los empates ✅ |
| F18 | Código muerto y duplicado | `import numpy`, `statistics.mode` y `defaultdict mydict` sin usar; `assert` duplicado | deuda técnica | presente | eliminado ✅ |
| F19 | El README no explica cómo ejecutar y lista dependencias erróneas | — | deuda técnica (documentación) | presente | README reescrito + dependencias declaradas (hoy en `pyproject.toml`) ✅ |
| F20 | `--algorithm userknn` **falla** si hay menos usuarios que vecinos pedidos (k = 50) | `np.argpartition(-S, k-1)` con `k-1 ≥ nº de usuarios` | bug confirmado (encontrado en la revisión de GraphKNN) | `ValueError: kth(=49) out of bounds (3)` con 3 usuarios | `k = min(k, nº de usuarios)` + prueba de regresión ✅ |

> **Variabilidad de F10.** Los tiempos absolutos cambian entre ejecuciones según la carga de la
> máquina (una ejecución anterior midió 6,1 s + 22,3 s con 4.000 usuarios). Los exponentes son
> estables (≈ 1,8 y ≈ 2,1 en el original). Las cifras de la tabla son las de
> `results/audit_findings_*.json`.

> **Por qué F02–F05 y F12 siguen apareciendo en `audit_findings_corregido.json`.** Son propiedades del
> algoritmo original, no fallos de implementación. Se preservan en `--algorithm original` para no romper
> la interfaz ni el comportamiento histórico (el valor por defecto de la CLI es ahora EASE). F02–F05 y
> F17 están corregidos en **GraphKNN** (`--algorithm graphknn`, [docs/GRAPHKNN.md](GRAPHKNN.md)); F12
> (repeticiones e intensidad) sigue en el roadmap (A3).

## 3. Revisión matemática

Detalle en `docs/ESTADO_DEL_ARTE.md` §1. Resumen:

1. **Similitud no normalizada** (F04). `|N(u)∩N(v)|/|P|` es monótona en el conteo bruto. Como
   `E[|N(u)∩N(v)|]` crece con `|N(v)|`, el argmax favorece sistemáticamente a los usuarios más activos.
   Lo medimos: percentil 94 de actividad.
2. **Vecindario por argmax con empates** (F05). Sin un parámetro k, el tamaño del vecindario lo decide
   la distribución de empates. Con datos reales eso produce **vecindarios de un solo usuario** en la
   mayoría de los casos (71 % en ML-100K, 75 % en ML-1M y 59 % en Last.fm; `results/*/ties.json`) y
   un modelo de alta varianza.
3. **Puntuación entera sin ponderar** (F17). Con un único vecino, todos los candidatos tienen
   puntuación 1. El ranking dentro de ese empate no contiene información: en el original lo decidía el
   hash de Python (F06), y aquí, el orden alfabético.
4. **Cold-start** (F03). Sin evidencia, el algoritmo no se abstiene: recomienda la unión de todo.

Se verificó que la implementación vectorizada **reproduce exactamente** esta formulación (mismos
ítems, mismas puntuaciones, mismos vecindarios) con el oráculo `tests/reference_original.py` sobre
grafos aleatorios y sobre `data/sample/dataset.csv`.

## 4. Datos

- `data/sample/dataset.csv` (antes `input/dataset.csv`): 5.000 filas, 998 clientes, 20 productos; distribución **uniforme**, generada con
  `random.choice` y sin semilla (snippet del README). No se parece a datos reales, que tienen colas
  largas (ver `docs/figures/fig_degree_distribution.png`), y no sirve para medir calidad: no hay señal
  que aprender. Se reemplaza por MovieLens y Last.fm para la evaluación (`docs/DATASETS.md`).
- Validación de entrada añadida: columnas requeridas, delimitador, filas vacías, IDs como texto y
  colisión usuario/producto.

## 5. Experiencia de uso y documentación

- La GUI solo permitía elegir un archivo; los errores se mostraban como un popup genérico o como un
  `exit()`.
- Se añadió una CLI (hoy `graphinsight recommend --input … --algorithm … --k …`) con códigos de salida (0 éxito,
  2 entrada inválida).
- Propuestas para la GUI en el roadmap (D4, D5): selector de algoritmo y explicaciones.

## 6. Hallazgos no confirmados o descartados

| Hipótesis inicial | Resultado |
|---|---|
| "El original omite muchos usuarios en datos reales" | **No confirmado**: 0/942 en ML-100K. Ocurre en el dataset sintético (6/998) por su estructura uniforme con solo 20 productos |
| "La memoria del original es el cuello de botella" | No medido de forma aislada en el original. El cuello de botella observado es el **tiempo** (exponente ≈ 2,1); la memoria de las alternativas se mide en `results/scalability/memory.csv` |
| "El grafo NetworkX aporta algo que no aportan las matrices" | Descartado para el cálculo. NetworkX no se usa en ninguna operación que no sea equivalente a operaciones de matrices dispersas, y la equivalencia está verificada |
| "El problema principal del original es la similitud sin normalizar" | **Refutado por la ablation** (`docs/EXPERIMENTOS.md` §3.2). Normalizar la similitud (Jaccard o coseno) manteniendo el vecindario por empates **empeora** el NDCG@10 en los tres datasets. El factor dominante es el tamaño del vecindario: con top-k, el NDCG@10 se multiplica por 1,9–5,3 |
| "Un modelo GNN (LightGCN) supera siempre a los baselines clásicos" | **No confirmado**: gana solo en Last.fm; en ML-100K y ML-1M queda quinto (`docs/EXPERIMENTOS.md` §3.10) |
