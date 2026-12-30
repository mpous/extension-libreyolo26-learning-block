"""Export a project's polygons, keypoints and rotated boxes into the block (labels/ly26_labels.jsonl).

Learn blocks run without network access and Studio passes them only the axis-aligned
boxes, so segmentation, pose and OBB labels have to be built into the block. They live in
the sample metadata key ``ly26_v1`` (format in ly26_ei/labels.py); the ``obb_v1``
documents of the OBB editor extension are exported too. Run this before each push:

    export EI_PROJECT_API_KEY=ei_...     # project key (Dashboard -> Keys); read-only is enough
    python3 scripts/export_labels.py     # then ./scripts/push.sh

Writes one line per sample with a document: {"file", "id", "category", "ly26_v1" or "obb_v1"}.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

METADATA_KEYS = ("ly26_v1", "obb_v1")  # the first one a sample has wins
PAGE = 500


def check_host(url: str, allow: bool) -> str:
    u = urllib.parse.urlparse(url)
    ok = u.scheme == "https" and (u.hostname == "edgeimpulse.com" or (u.hostname or "").endswith(".edgeimpulse.com"))
    if not ok and not allow:
        sys.exit(f"Refusing to send the API key to {u.scheme}://{u.hostname} (use --allow-host to override)")
    return url.rstrip("/")


class Api:
    def __init__(self, endpoint: str, key: str):
        self.endpoint, self._key = endpoint, key

    def get(self, path: str, **query):
        url = f"{self.endpoint}/api/{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        req = urllib.request.Request(url, headers={"x-api-key": self._key, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.load(r)
        except urllib.error.HTTPError as e:
            sys.exit(f"GET /api/{path}: HTTP {e.code} {e.read()[:300].decode(errors='replace')}")
        if not body.get("success", True):
            sys.exit(f"GET /api/{path}: {body.get('error')}")
        return body


def samples(api: Api, project_id: int, category: str):
    offset = 0
    while True:
        page = api.get(f"{project_id}/raw-data", category=category, limit=PAGE, offset=offset, excludeSensors="true")
        rows = page.get("samples") or []
        yield from rows
        if len(rows) < PAGE:
            return
        offset += PAGE


def document(md: dict) -> tuple[str, dict] | None:
    """(metadata key, parsed document) of a sample, or None."""
    for key in METADATA_KEYS:
        raw = md.get(key)
        if not raw:
            continue
        doc = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(doc, dict) or doc.get("v") != 1 or "img" not in doc or "objs" not in doc:
            raise ValueError(f"not a version 1 {key} document")
        return key, doc
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "labels", "ly26_labels.jsonl"))
    ap.add_argument("--endpoint", default=os.environ.get("EI_API_ENDPOINT", "https://studio.edgeimpulse.com/v1"))
    ap.add_argument("--allow-host", action="store_true", help="allow an endpoint outside edgeimpulse.com")
    a = ap.parse_args()
    key = os.environ.get("EI_PROJECT_API_KEY", "")
    if not key.startswith("ei_"):
        sys.exit("Set EI_PROJECT_API_KEY to the project's API key (ei_...).")
    api = Api(check_host(a.endpoint, a.allow_host), key)
    project_id = int(api.get("projects/api-key-info")["projectId"])

    lines = []
    counts = {"samples": 0, "unreadable": 0, "fetched_individually": 0, **{k: 0 for k in METADATA_KEYS}}
    kinds: dict[str, int] = {}
    for s in samples(api, project_id, "all"):
        counts["samples"] += 1
        md = s.get("metadata")
        if md is None:  # older list responses leave metadata out
            md = (api.get(f"{project_id}/raw-data/{s['id']}", excludeSensors="true").get("sample") or {}).get("metadata")
            counts["fetched_individually"] += 1
        try:
            found = document(md or {})
        except ValueError as e:
            counts["unreadable"] += 1
            print(f"sample {s['id']}: {e}", file=sys.stderr)
            continue
        if not found:
            continue
        mkey, doc = found
        counts[mkey] += 1
        for o in doc.get("objs") or []:
            kinds[o.get("t", "?")] = kinds.get(o.get("t", "?"), 0) + 1
        lines.append(json.dumps({"file": s.get("filename"), "id": s["id"], "category": s.get("category"), mkey: doc},
                                separators=(",", ":")))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))
    os.replace(tmp, a.out)
    print(f"project {project_id}: {json.dumps(counts)}, objects by type: {json.dumps(kinds)}")
    print(f"wrote {len(lines)} lines to {os.path.relpath(a.out)}")
    if not lines:
        print("No ly26_v1 / obb_v1 labels found. Detection and classification don't need any; for segmentation, "
              "pose and OBB, add them with scripts/upload_yolo_dataset.py or the OBB editor.", file=sys.stderr)


if __name__ == "__main__":
    main()
