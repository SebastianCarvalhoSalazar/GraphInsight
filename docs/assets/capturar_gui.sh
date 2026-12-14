#!/bin/bash
# Regenera las capturas de la GUI de docs/assets/ ejecutando `graphinsight gui` en una pantalla
# virtual y simulando los clics.
#
# Requisitos (Ubuntu): sudo apt install xvfb xdotool imagemagick ffmpeg python3-tk
#                      pip install -e ".[gui]"
# Uso, desde la raíz del repositorio:
#   xvfb-run -a -s "-screen 0 900x600x24" bash docs/assets/capturar_gui.sh [carpeta_destino]
#
# Los clics usan coordenadas relativas a la ventana, medidas con la fuente por defecto de Xvfb. Con
# otras fuentes el diseño cambia: revise las capturas y ajuste las coordenadas si hace falta.
set -euo pipefail
OUT=${1:-docs/assets}
GI=${GRAPHINSIGHT:-graphinsight}
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$GI" gui --output-dir output > "$TMP/gui.log" 2>&1 &
PID=$!
sleep 3
W=$(xdotool search --name GraphInsight | head -1)
eval "$(xdotool getwindowgeometry --shell "$W")"
ffmpeg -loglevel error -y -f x11grab -framerate 12 -video_size "${WIDTH}x${HEIGHT}" -i "$DISPLAY+$X,$Y" "$TMP/flujo.mp4" &
FF=$!
sleep 1
click() { xdotool mousemove --window "$W" "$1" "$2" click 1; sleep "${3:-0.6}"; }

click 113 241 1.5                                   # Recomendar sin archivo: error de validación
import -window "$W" "$OUT/gui_error.png"
click 438 69 0.3                                    # campo "Archivo CSV"
xdotool type --delay 45 "data/sample/dataset.csv"
sleep 0.6
click 438 112 1.2                                   # desplegable de algoritmos
import -window root "$TMP/root.png"
convert "$TMP/root.png" -crop "${WIDTH}x${HEIGHT}+${X}+${Y}" +repage "$OUT/gui_algoritmos.png"
click 358 184 0.8                                   # graphknn
click 113 241 7                                     # Recomendar
import -window "$W" "$OUT/gui_resultado.png"
sleep 1.5
kill -INT "$FF"
wait "$FF" || true
click 318 241 2                                     # Salir
wait "$PID"
ffmpeg -loglevel error -y -i "$TMP/flujo.mp4" \
  -vf "fps=8,scale=680:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none" \
  "$OUT/gui_flujo.gif"
cat "$TMP/gui.log"
