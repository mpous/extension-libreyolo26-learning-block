"""Masks, keypoints and rotated boxes for the Edge Impulse boxes.

Studio gives a learn block only axis-aligned boxes, with no sample metadata and no
network. Polygons, keypoints and rotated boxes are kept in the sample metadata key
``ly26_v1`` and baked into the block before a push (``scripts/export_labels.py`` writes
``labels/*.jsonl``, one ``{"id": <sample id>, "ly26_v1": <document>}`` per line).
The ``obb_v1`` documents of the OBB editor extension are read too.

A document, all geometry in pixels of the original image::

    {"v": 1, "img": [W, H], "kpt_shape": [17, 3], "flip_idx": [0, 2, 1, ...],
     "objs": [{"l": "car", "t": "poly", "pts": [[x, y], ...]},
              {"l": "ship", "t": "obb", "pts": [[x, y], [x, y], [x, y], [x, y]]},
              {"l": "tank", "t": "circle", "c": [cx, cy, r]},
              {"l": "person", "t": "pose", "box": [x0, y0, x1, y1], "kpts": [[x, y, v], ...]}]}

``Y`` is in input pixels after Studio's resize. Rather than re-implement the resize
modes, each one (squash, fit shortest = center crop, fit longest = letterbox) is tried and
the one under which the shapes' boxes best match the ``Y`` boxes wins. The class and box of
every target come from ``Y``. Per task, a ``Y`` box without a matching shape becomes:

- detect: nothing is needed;
- segment: the image is left out (a box would teach a rectangular mask);
- pose: a box with every keypoint marked absent (v = 0), which the loss ignores;
- obb: an upright rotated box.
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

METADATA_KEYS = ("ly26_v1", "obb_v1")
MATCH_IOU = 0.5
# The shapes each task can use; a document may carry several kinds per object
TASK_KINDS = {"segment": ("poly", "circle", "obb"), "obb": ("obb", "poly", "circle"), "pose": ("pose",)}
COCO_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


@dataclass
class Obj:
    label: str
    kind: str  # poly | obb | circle | pose
    pts: np.ndarray  # outline (poly / obb / circle), (K, 2)
    box: Optional[np.ndarray] = None  # pose: x0, y0, x1, y1
    kpts: Optional[np.ndarray] = None  # pose: (K, 3)

    def outline(self) -> np.ndarray:
        if self.kind == "pose":
            x0, y0, x1, y1 = self.box
            return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        return self.pts


@dataclass
class Doc:
    img: tuple[int, int]
    objs: list[Obj]
    kpt_shape: Optional[list[int]] = None
    flip_idx: Optional[list[int]] = None


def parse_doc(d) -> Doc:
    if isinstance(d, str):
        d = json.loads(d)
    if not isinstance(d, dict) or d.get("v") != 1:
        raise ValueError(f"unsupported document version {d.get('v') if isinstance(d, dict) else d!r}")
    img = d.get("img")
    if not (isinstance(img, list) and len(img) == 2 and all(isinstance(v, (int, float)) and v > 0 for v in img)):
        raise ValueError(f"'img' must be [width, height] in pixels, got {img!r}")
    objs = []
    for i, o in enumerate(d.get("objs") or []):
        label, kind = o.get("l"), o.get("t")
        if not isinstance(label, str) or not label:
            raise ValueError(f"objs[{i}]: missing label 'l'")
        if kind == "circle":
            cx, cy, r = (float(v) for v in o["c"])
            a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            objs.append(Obj(label, kind, np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)))
        elif kind in ("poly", "obb"):
            pts = np.asarray(o.get("pts"), float)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or (kind == "obb" and len(pts) != 4):
                raise ValueError(f"objs[{i}]: bad 'pts' for {kind}")
            objs.append(Obj(label, kind, pts))
        elif kind == "pose":
            box = np.asarray(o.get("box"), float).reshape(4)
            kpts = np.asarray(o.get("kpts"), float)
            if kpts.ndim != 2 or kpts.shape[1] not in (2, 3):
                raise ValueError(f"objs[{i}]: 'kpts' must be [[x, y, v], ...]")
            if kpts.shape[1] == 2:
                kpts = np.concatenate([kpts, np.full((len(kpts), 1), 2.0)], 1)
            objs.append(Obj(label, kind, np.zeros((0, 2)), box=box, kpts=kpts))
        else:
            raise ValueError(f"objs[{i}]: unknown type {kind!r}")
    return Doc((int(img[0]), int(img[1])), objs, d.get("kpt_shape"), d.get("flip_idx"))


def find_label_files(spec: Optional[str], block_dir: str) -> list[str]:
    """``spec`` is a file, directory or glob; default ``<block>/labels/*.jsonl``."""
    spec = spec or os.path.join(block_dir, "labels")
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.jsonl")))
    if any(c in spec for c in "*?["):
        return sorted(glob.glob(spec))
    return [spec] if os.path.exists(spec) else []


def read_label_files(paths: Sequence[str]) -> tuple[dict[int, Doc], list[str]]:
    """Sample ID -> Doc. Later lines win. Returns (docs, problems)."""
    docs, problems = {}, []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    key = next(k for k in METADATA_KEYS if rec.get(k))
                    docs[int(rec.get("id", rec.get("sampleId")))] = parse_doc(rec[key])
                except (StopIteration, ValueError, KeyError, TypeError) as e:
                    problems.append(f"{os.path.basename(path)}:{n}: {e or 'no ly26_v1 / obb_v1 document'}")
    return docs, problems


def keypoint_layout(docs: dict[int, Doc]) -> tuple[list[int], list[int]]:
    """``kpt_shape`` and ``flip_idx`` of the documents; COCO's 17 points if there are none."""
    shapes = Counter(tuple(d.kpt_shape) for d in docs.values() if d.kpt_shape)
    counts = Counter(len(o.kpts) for d in docs.values() for o in d.objs if o.kind == "pose")
    if shapes:
        shape = list(shapes.most_common(1)[0][0])
    elif counts:
        shape = [counts.most_common(1)[0][0], 3]
    else:
        shape = [17, 3]
    shape[1] = 3  # targets always carry visibility
    flips = Counter(tuple(d.flip_idx) for d in docs.values()
                    if d.flip_idx and len(d.flip_idx) == shape[0])
    if flips:
        flip = list(flips.most_common(1)[0][0])
    elif shape[0] == 17:
        flip = COCO_FLIP_IDX
    else:
        flip = list(range(shape[0]))  # no left / right swap
    return shape, flip


# ---- geometry -------------------------------------------------------------------------

@dataclass
class Transform:
    """Original pixels -> input pixels."""
    mode: str
    sx: float
    sy: float
    ox: float
    oy: float

    def apply(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        return np.stack([pts[:, 0] * self.sx + self.ox, pts[:, 1] * self.sy + self.oy], 1)


def resize_candidates(src: tuple[int, int], dst: tuple[int, int]) -> list[Transform]:
    (W, H), (w, h) = src, dst
    out = [Transform("squash", w / W, h / H, 0.0, 0.0)]
    for mode, s in (("fit-shortest", max(w / W, h / H)), ("fit-longest", min(w / W, h / H))):
        out.append(Transform(mode, s, s, (w - W * s) / 2, (h - H * s) / 2))
    return out


def clip_polygon(pts: np.ndarray, w: float, h: float) -> np.ndarray:
    """Sutherland-Hodgman against the image rectangle."""
    poly = [tuple(p) for p in np.asarray(pts, float)]
    for axis, limit, keep_below in ((0, 0.0, False), (0, w, True), (1, 0.0, False), (1, h, True)):
        if not poly:
            break
        inside = (lambda p: p[axis] <= limit) if keep_below else (lambda p: p[axis] >= limit)
        out = []
        for i, cur in enumerate(poly):
            prev = poly[i - 1]
            if inside(cur) != inside(prev):
                t = (limit - prev[axis]) / (cur[axis] - prev[axis])
                out.append(tuple(prev[k] + t * (cur[k] - prev[k]) for k in (0, 1)))
            if inside(cur):
                out.append(cur)
        poly = out
    return np.asarray(poly, float).reshape(-1, 2)


def min_area_corners(pts: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.boxPoints(cv2.minAreaRect(np.asarray(pts, np.float32))).astype(float)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def _match(doc: Doc, y_boxes: list, t: Transform, dst, classes) -> tuple[list, float]:
    """Greedy one-to-one match by IoU and class: ([(obj i, box j)], total IoU)."""
    if not doc.objs or not y_boxes:
        return [], 0.0
    w, h = dst
    ours = []
    for o in doc.objs:
        p = t.apply(o.outline())
        ours.append([np.clip(p[:, 0].min(), 0, w), np.clip(p[:, 1].min(), 0, h),
                     np.clip(p[:, 0].max(), 0, w), np.clip(p[:, 1].max(), 0, h)])
    theirs = np.array([[b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]] for b in y_boxes], float)
    iou = _iou_matrix(np.array(ours), theirs)
    if classes:
        same = np.array([[_label_of(b, classes) == o.label for b in y_boxes] for o in doc.objs])
        iou = np.where(same, iou, 0.0)
    pairs, used_i, used_j, total = [], set(), set(), 0.0
    for flat in np.argsort(-iou, axis=None, kind="stable"):
        i, j = (int(v) for v in np.unravel_index(flat, iou.shape))
        if iou[i, j] < MATCH_IOU:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
        total += float(iou[i, j])
    return pairs, total


def _label_of(box: dict, classes: Sequence[str]) -> Optional[str]:
    k = int(box["label"]) - 1
    return classes[k] if 0 <= k < len(classes) else None


# ---- targets --------------------------------------------------------------------------

@dataclass
class LabelStats:
    images: int = 0
    images_with_labels: int = 0  # sample found in the labels file
    images_skipped: int = 0  # segment: an object without a polygon
    targets: int = 0
    targets_with_shape: int = 0
    targets_without_shape: int = 0
    shapes_dropped: int = 0  # shape without a matching Y box
    resize_modes: Counter = field(default_factory=Counter)

    def add(self, o: "LabelStats") -> None:
        for k in ("images", "images_with_labels", "images_skipped", "targets", "targets_with_shape",
                  "targets_without_shape", "shapes_dropped"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.resize_modes.update(o.resize_modes)

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "resize_modes"}
        d["resize_modes"] = dict(self.resize_modes)
        return d


def yolo_lines(task: str, entry: dict, doc: Optional[Doc], dst: tuple[int, int],
               classes: Optional[Sequence[str]], num_keypoints: int = 17) -> tuple[Optional[list[str]], LabelStats]:
    """YOLO label lines (normalized to the input) for one ``Y`` entry; None skips the image."""
    w, h = dst
    st = LabelStats(images=1)
    boxes = entry.get("boundingBoxes") or []
    st.targets = len(boxes)
    shapes: dict[int, tuple[Obj, Transform]] = {}
    if doc is not None and task != "detect":
        st.images_with_labels = 1
        doc = Doc(doc.img, [o for o in doc.objs if o.kind in TASK_KINDS[task]], doc.kpt_shape, doc.flip_idx)
        best = None
        for t in resize_candidates(doc.img, dst):
            pairs, score = _match(doc, boxes, t, dst, classes)
            if best is None or score > best[2] + 1e-9:
                best = (t, pairs, score)
        t, pairs, _ = best
        if pairs:
            st.resize_modes[t.mode] += 1
        shapes = {j: (doc.objs[i], t) for i, j in pairs}
        st.shapes_dropped = len(doc.objs) - len(pairs)
    st.targets_with_shape = len(shapes)
    st.targets_without_shape = len(boxes) - len(shapes)

    lines = []
    for j, b in enumerate(boxes):
        c = int(b["label"]) - 1
        x0, y0 = max(0.0, float(b["x"])), max(0.0, float(b["y"]))
        x1, y1 = min(float(w), float(b["x"]) + float(b["w"])), min(float(h), float(b["y"]) + float(b["h"]))
        if x1 <= x0 or y1 <= y0:
            continue
        box = f"{(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
        shape = shapes.get(j)
        if task == "detect":
            lines.append(f"{c} {box}")
        elif task == "segment":
            ring = clip_polygon(shape[1].apply(shape[0].outline()), w, h) if shape else np.zeros((0, 2))
            if len(ring) < 3:
                st.images_skipped = 1
                return None, st
            lines.append(f"{c} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in ring))
        elif task == "pose":
            kp = np.zeros((num_keypoints, 3))
            if shape and shape[0].kind == "pose":
                o, t = shape
                k = min(num_keypoints, len(o.kpts))
                kp[:k, :2] = t.apply(o.kpts[:k, :2])
                kp[:k, 2] = o.kpts[:k, 2]
                outside = (kp[:, 0] < 0) | (kp[:, 0] > w) | (kp[:, 1] < 0) | (kp[:, 1] > h)
                kp[outside | (kp[:, 2] <= 0)] = 0.0
            kp[:, 0] /= w
            kp[:, 1] /= h
            lines.append(f"{c} {box} " + " ".join(f"{x:.6f} {y:.6f} {int(v)}" for x, y, v in kp))
        elif task == "obb":
            if shape:
                corners = min_area_corners(shape[1].apply(shape[0].outline()))
            else:
                corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            lines.append(f"{c} " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in corners))
        else:
            raise ValueError(f"no YOLO labels for task {task!r}")
    return lines, st
