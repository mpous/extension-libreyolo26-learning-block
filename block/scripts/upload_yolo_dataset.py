"""Upload a YOLO-format dataset (detect / segment / pose / obb) to an Edge Impulse project.

Every image is uploaded with its axis-aligned boxes, which Studio shows and passes to the
learn block. The polygons, keypoints or rotated boxes go into the sample's ``ly26_v1``
metadata, which scripts/export_labels.py then bakes into the block:

    export EI_PROJECT_API_KEY=ei_...          # project key with write access
    python3 scripts/upload_yolo_dataset.py path/to/data.yaml --task seg
    python3 scripts/export_labels.py && ./scripts/push.sh

The dataset is the usual Ultralytics layout: data.yaml with ``path``, ``train``, ``val``
(and optionally ``test``) image folders, labels in the matching ``labels`` folders, and
``kpt_shape`` / ``flip_idx`` for pose. train goes to the training set, val and test to the
test set. Needs Pillow and PyYAML (pip install pillow pyyaml).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CATEGORY = {"train": "training", "val": "testing", "test": "testing"}
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp", ".webp": "image/webp"}


def check_host(url: str, allow: bool) -> str:
    u = urllib.parse.urlparse(url)
    ok = u.scheme == "https" and (u.hostname == "edgeimpulse.com" or (u.hostname or "").endswith(".edgeimpulse.com"))
    if not ok and not allow:
        sys.exit(f"Refusing to send the API key to {u.scheme}://{u.hostname} (use --allow-host to override)")
    return url.rstrip("/")


def request(method: str, url: str, key: str, body: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"x-api-key": key, "Accept": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {urllib.parse.urlparse(url).path}: HTTP {e.code} "
                           f"{e.read()[:300].decode(errors='replace')}") from None
    if isinstance(out, dict) and out.get("success") is False:
        raise RuntimeError(f"{method} {urllib.parse.urlparse(url).path}: {out.get('error')}")
    return out


def multipart(parts: list[tuple[str, bytes, str]]) -> tuple[bytes, str]:
    """``parts``: (file name, content, content type), all in the ``data`` field."""
    boundary = uuid.uuid4().hex
    out = b""
    for name, content, ctype in parts:
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="data"; filename="{name}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n").encode() + content + b"\r\n"
    return out + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


# ---- dataset ------------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    import yaml

    cfg = yaml.safe_load(path.read_text()) or {}
    root = Path(cfg.get("path") or path.parent)
    cfg["_root"] = root if root.is_absolute() else (path.parent / root).resolve()
    names = cfg.get("names") or {}
    cfg["names"] = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    return cfg


def images_of(cfg: dict, split: str) -> list[Path]:
    entry = cfg.get(split)
    if not entry:
        return []
    out = []
    for e in entry if isinstance(entry, list) else [entry]:
        p = Path(e) if Path(e).is_absolute() else cfg["_root"] / e
        if p.suffix == ".txt":  # a list of image paths
            out += [Path(line.strip()) if Path(line.strip()).is_absolute() else cfg["_root"] / line.strip()
                    for line in p.read_text().splitlines() if line.strip()]
        else:
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXT)
    return out


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")  # the last images/ folder
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def parse_labels(task: str, lines: list[str], w: int, h: int, names: list[str], kpt_shape):
    """YOLO lines -> (Edge Impulse boxes, ly26_v1 objects)."""
    boxes, objs = [], []
    for n, line in enumerate(lines, 1):
        v = line.split()
        if not v:
            continue
        c = int(float(v[0]))
        if not 0 <= c < len(names):
            raise ValueError(f"line {n}: class {c} outside 0..{len(names) - 1}")
        label = names[c]
        nums = [float(x) for x in v[1:]]
        if task in ("det", "pose"):
            cx, cy, bw, bh = nums[:4]
            x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            if task == "pose":
                k, d = kpt_shape
                raw = nums[4:4 + k * d]
                if len(raw) != k * d:
                    raise ValueError(f"line {n}: expected {k * d} keypoint values, got {len(nums) - 4}")
                kpts = [[round(raw[i * d] * w, 2), round(raw[i * d + 1] * h, 2), int(raw[i * d + 2]) if d == 3 else 2]
                        for i in range(k)]
                objs.append({"l": label, "t": "pose", "box": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                             "kpts": kpts})
        else:
            pts = [[nums[i] * w, nums[i + 1] * h] for i in range(0, len(nums) - 1, 2)]
            if task == "obb" and len(pts) != 4:
                raise ValueError(f"line {n}: an OBB label has 4 corners, got {len(pts)}")
            if len(pts) < 3:
                raise ValueError(f"line {n}: a polygon needs 3 points or more")
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            objs.append({"l": label, "t": "obb" if task == "obb" else "poly",
                         "pts": [[round(x, 2), round(y, 2)] for x, y in pts]})
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            boxes.append({"label": label, "x": round(x0), "y": round(y0),
                          "width": round(x1 - x0), "height": round(y1 - y0)})
    return boxes, objs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path, help="data.yaml of the dataset")
    ap.add_argument("--task", choices=("det", "seg", "pose", "obb"), required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--limit", type=int, default=0, help="at most this many images per split (0: all)")
    ap.add_argument("--dry-run", action="store_true", help="parse everything, upload nothing")
    ap.add_argument("--endpoint", default=os.environ.get("EI_API_ENDPOINT", "https://studio.edgeimpulse.com/v1"))
    ap.add_argument("--ingestion", default=os.environ.get("EI_INGESTION_ENDPOINT", "https://ingestion.edgeimpulse.com"))
    ap.add_argument("--allow-host", action="store_true", help="allow endpoints outside edgeimpulse.com")
    a = ap.parse_args()
    from PIL import Image

    cfg = load_config(a.data)
    names = cfg["names"]
    kpt_shape = cfg.get("kpt_shape") if a.task == "pose" else None
    if a.task == "pose" and not kpt_shape:
        sys.exit("Pose needs kpt_shape in data.yaml.")
    flip_idx = cfg.get("flip_idx") if a.task == "pose" else None

    key = os.environ.get("EI_PROJECT_API_KEY", "")
    if not a.dry_run and not key.startswith("ei_"):
        sys.exit("Set EI_PROJECT_API_KEY to the project's API key (ei_...).")
    studio, ingestion = check_host(a.endpoint, a.allow_host), check_host(a.ingestion, a.allow_host)
    project_id = None if a.dry_run else int(request("GET", f"{studio}/api/projects/api-key-info", key)["projectId"])

    counts = {"images": 0, "uploaded": 0, "boxes": 0, "objects": 0, "no_labels": 0, "failed": 0}
    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        imgs = images_of(cfg, split)
        imgs = imgs[: a.limit] if a.limit else imgs
        print(f"{split}: {len(imgs)} images -> {CATEGORY.get(split, 'training')}")
        for img in imgs:
            counts["images"] += 1
            try:
                with Image.open(img) as im:
                    w, h = im.size
                lp = label_path(img)
                lines = lp.read_text().splitlines() if lp.exists() else []
                counts["no_labels"] += not lines
                boxes, objs = parse_labels(a.task, lines, w, h, names, kpt_shape)
                counts["boxes"] += len(boxes)
                counts["objects"] += len(objs)
                if a.dry_run:
                    continue
                bbs = {"version": 1, "type": "bounding-box-labels", "boundingBoxes": {img.name: boxes}}
                body, ctype = multipart([(img.name, img.read_bytes(), MIME.get(img.suffix.lower(), "application/octet-stream")),
                                         ("bounding_boxes.labels", json.dumps(bbs).encode(), "application/json")])
                res = request("POST", f"{ingestion}/api/{CATEGORY.get(split, 'training')}/files", key, body,
                              {"Content-Type": ctype, "x-add-date-id": "1"})
                f = (res.get("files") or [{}])[0]
                if not f.get("success", True) or not isinstance(f.get("sampleId"), int):
                    raise RuntimeError(f.get("error") or "ingestion returned no sample id")
                if objs:
                    doc = {"v": 1, "img": [w, h], "objs": objs}
                    if kpt_shape:
                        doc["kpt_shape"] = list(kpt_shape)
                    if flip_idx:
                        doc["flip_idx"] = list(flip_idx)
                    meta = json.dumps({"metadata": {"ly26_v1": json.dumps(doc, separators=(",", ":"))}}).encode()
                    for attempt in range(3):  # a new sample can take a moment to become editable
                        try:
                            request("POST", f"{studio}/api/{project_id}/raw-data/{f['sampleId']}/metadata", key, meta,
                                    {"Content-Type": "application/json"})
                            break
                        except RuntimeError:
                            if attempt == 2:
                                raise
                            time.sleep(1 + attempt)
                counts["uploaded"] += 1
            except (OSError, ValueError, RuntimeError) as e:
                counts["failed"] += 1
                print(f"  {img}: {e}", file=sys.stderr)
    print(json.dumps(counts))
    if not a.dry_run and a.task != "det":
        print("Next: python3 scripts/export_labels.py, then ./scripts/push.sh")


if __name__ == "__main__":
    main()
