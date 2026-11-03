#!/bin/bash
# Re-export the Graphite Ice assets after editing them in Inkscape.
#   ui-kit/graphite/*.svg        Inkscape documents (edit these)
#   static/assets/*.svg          plain SVG the dashboard loads (generated, don't edit)
# Needs Inkscape 1.x on PATH (macOS: /Applications/Inkscape.app/Contents/MacOS/inkscape).
set -euo pipefail
cd "$(dirname "$0")"
INKSCAPE=${INKSCAPE:-inkscape}
command -v "$INKSCAPE" >/dev/null || INKSCAPE=/Applications/Inkscape.app/Contents/MacOS/inkscape
out=../static/assets
mkdir -p "$out/icons"
for src in graphite/*.svg graphite/icons/*.svg; do
  rel=${src#graphite/}
  "$INKSCAPE" "$src" --export-plain-svg --export-type=svg --export-filename="$out/$rel" 2>/dev/null
done
echo "Exported $(ls "$out"/*.svg "$out"/icons/*.svg | wc -l | tr -d ' ') assets to static/assets/"
