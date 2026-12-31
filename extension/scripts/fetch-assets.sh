#!/usr/bin/env bash
# Copies the Studio look (Argon, Font Awesome, Open Sans, jQuery, Bootstrap, Chart.js 2),
# the current API bindings, onnxruntime-web (the Test tab) and js-yaml (the dataset upload)
# into ./public, where index.html and server.js expect them.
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
# npm packages, pinned and checked: name version sha256 of the tarball
npm_pkg() {
    local name="$1" version="$2" sum="$3" tmp
    tmp="$(mktemp -d)"
    curl -fsSL "https://registry.npmjs.org/$name/-/$name-$version.tgz" -o "$tmp/pkg.tgz"
    echo "$sum  $tmp/pkg.tgz" | shasum -a 256 -c - >/dev/null ||
        { echo "$name-$version.tgz doesn't match its pinned sha256" >&2; exit 1; }
    tar -xzf "$tmp/pkg.tgz" -C "$tmp"
    echo "$tmp/package"
}
ort="$(npm_pkg onnxruntime-web 1.31.1 bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c)"
rm -rf "$here/public/assets/ort" && mkdir -p "$here/public/assets/ort"
# the WebAssembly build only: one thread, no WebGPU / WebGL
cp "$ort/dist/ort.wasm.min.js" "$ort/dist/ort-wasm-simd-threaded.mjs" "$ort/dist/ort-wasm-simd-threaded.wasm" \
    "$here/public/assets/ort/"
echo "onnxruntime-web 1.31.1, MIT License, Copyright (c) Microsoft Corporation. https://github.com/microsoft/onnxruntime" \
    > "$here/public/assets/ort/LICENSE.txt"
yaml="$(npm_pkg js-yaml 5.6.2 068063ea689ace4d35a6dfdbacfa6750594e71a854e8235656adc022c37a6e2d)"
rm -rf "$here/public/assets/js-yaml" && mkdir -p "$here/public/assets/js-yaml"
cp "$yaml/dist/browser/js-yaml.umd.min.js" "$yaml/LICENSE" "$here/public/assets/js-yaml/"

echo "assets in $here/public ($(du -sh "$here/public" | cut -f1))"
