#!/usr/bin/env bash
# Push the block to Edge Impulse as two learn blocks from this one folder:
#   od   parameters.json      detection / segmentation / pose / OBB (object detection projects)
#   cls  parameters-cls.json  classification (image classification projects)
#
#   ./scripts/push.sh            # both
#   ./scripts/push.sh od         # one of them; extra arguments go to edge-impulse-blocks push
#
# Each variant is staged in .push/<variant> with its own parameters.json, and keeps its own
# block id in .ei-block-config-<variant>, so the two never overwrite each other. The first
# push of a variant runs "edge-impulse-blocks init" (interactive: organization, new block).
# The image is built by Edge Impulse; the checkpoints are downloaded during that build.
set -euo pipefail

BLOCK="$(cd "$(dirname "$0")/.." && pwd)"
variants=(od cls)
if [[ $# -gt 0 && ( $1 == od || $1 == cls ) ]]; then variants=("$1"); shift; fi

shopt -s nullglob
labels=("$BLOCK"/labels/*.jsonl)
shopt -u nullglob

for v in "${variants[@]}"; do
    stage="$BLOCK/.push/$v"
    rm -rf "$stage"
    mkdir -p "$stage/ly26_ei" "$stage/scripts" "$stage/labels"
    cp "$BLOCK"/{Dockerfile,.dockerignore,train.py,requirements.txt,requirements_convert.txt,requirements_libreyolo.txt,requirements_torch_2.13.0_cuda.txt} "$stage/"
    cp "$BLOCK"/ly26_ei/*.py "$stage/ly26_ei/"
    cp "$BLOCK/scripts/fetch_weights.py" "$stage/scripts/"
    touch "$stage/labels/.gitkeep"
    if [[ $v == od ]]; then
        cp "$BLOCK/parameters.json" "$stage/parameters.json"
        if [[ ${#labels[@]} -eq 0 ]]; then
            echo "od: no labels/*.jsonl. Detection trains fine; segmentation, pose and OBB need"
            echo "    python3 scripts/export_labels.py first (polygons, keypoints and rotated boxes"
            echo "    only reach the block that way)."
        else
            cp "${labels[@]}" "$stage/labels/"
            echo "od: built-in labels: $(cat "${labels[@]}" | wc -l | tr -d ' ') samples from ${#labels[@]} file(s)"
        fi
    else
        cp "$BLOCK/parameters-cls.json" "$stage/parameters.json"
    fi

    [[ -f "$BLOCK/.ei-block-config-$v" ]] && cp "$BLOCK/.ei-block-config-$v" "$stage/.ei-block-config"
    (
        cd "$stage"
        [[ -f .ei-block-config ]] || edge-impulse-blocks init
        cp .ei-block-config "$BLOCK/.ei-block-config-$v"
        edge-impulse-blocks push "$@"
    )
    cp "$stage/.ei-block-config" "$BLOCK/.ei-block-config-$v"
done
