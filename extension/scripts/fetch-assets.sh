#!/usr/bin/env bash
# Copies the Studio look (Argon, Font Awesome, Open Sans, jQuery, Bootstrap, Chart.js 2) and
# the current API bindings into ./public, where index.html and server.js expect them.
#
#   ./scripts/fetch-assets.sh                 # clones edgeimpulse/example-studio-extension-with-ui
#   ./scripts/fetch-assets.sh path/to/clone   # or uses a checkout you already have
#
# The bindings come from Studio itself: the copy in the example repo can predate the
# postMessage handshake (__POSTMESSAGE__) and the learn block custom data API.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
studio="${STUDIO_HOST:-https://studio.edgeimpulse.com}"
src="${1:-}"
if [[ -z "$src" ]]; then
    src="$(mktemp -d)/example"
    git clone --depth 1 https://github.com/edgeimpulse/example-studio-extension-with-ui.git "$src"
fi
[[ -d "$src/public/assets" ]] || { echo "no public/assets in $src" >&2; exit 1; }

mkdir -p "$here/public"
for d in assets fonts; do
    rm -rf "$here/public/$d"
    cp -R "$src/public/$d" "$here/public/$d"
done
rm -rf "$here/public/assets/pyodide"          # 50 MB this extension doesn't use
cp "$here/ei-tokens.css" "$here/public/assets/ei-tokens.css"

for f in edge-impulse-api.js edge-impulse-api.d.ts; do
    curl -fsSL "$studio/api-bindings/browser/$f" -o "$here/public/assets/studio-api/$f"
done
grep -q __POSTMESSAGE__ "$here/public/assets/studio-api/edge-impulse-api.js" ||
    { echo "the bindings from $studio don't know __POSTMESSAGE__" >&2; exit 1; }
grep -q listLearnBlockCustomDataFiles "$here/public/assets/studio-api/edge-impulse-api.js" ||
    { echo "the bindings from $studio have no learn block custom data API" >&2; exit 1; }
echo "assets in $here/public ($(du -sh "$here/public" | cut -f1))"
