"""Edge Impulse arrays -> the dataset layout libreyolo trains on.

Detection-type tasks::

    root/data.yaml
    root/images/{train,val}/000000.png
    root/labels/{train,val}/000000.txt     # YOLO lines, class 0-based, coordinates 0..1

Classification (an ImageFolder; the folders sort in class order)::

    root/train/000_<name>/000000.png
    root/val/000_<name>/000000.png

Images are written as 8-bit PNGs in BGR, as OpenCV reads them; grayscale is repeated
to three channels (the exported model does the same with a one-channel input).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .ei_data import Split
from .labels import Doc, LabelStats, yolo_lines

VAL_FRACTION = 0.15


@dataclass
class Prepared:
    root: str
    data: str  # what libreyolo's train(data=...) takes: data.yaml, or the ImageFolder root
    n_train: int
    n_val: int
    val_from_train: bool
    kpt_shape: Optional[list[int]] = None
    flip_idx: Optional[list[int]] = None
    stats: dict = field(default_factory=dict)  # per split, LabelStats.to_json()


def carve_val(train: Split, fraction: float = VAL_FRACTION, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Row indices (train, val) when Studio gave no validation split."""
    n = len(train.x)
    if n < 2:
        raise ValueError("Need at least 2 training images to hold out a validation set.")
    order = np.random.default_rng(seed).permutation(n)
    k = min(n - 1, max(1, round(n * fraction)))
    return np.sort(order[k:]), np.sort(order[:k])


def _bgr(img: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(img, np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, -1)
    return a[..., ::-1]


def _write_png(path: str, img: np.ndarray) -> None:
    if not cv2.imwrite(path, _bgr(img)):
        raise OSError(f"could not write {path}")


def _folder(i: int, name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "class"
    return f"{i:03d}_{safe}"


def write_classify(root: str, parts: dict[str, list[tuple[Split, np.ndarray]]], names: list[str]) -> dict[str, int]:
    """``parts``: split name -> [(EI split, row indices)]. Returns images written per split."""
    counts = {}
    for split, sources in parts.items():
        for c, name in enumerate(names):
            os.makedirs(os.path.join(root, split, _folder(c, name)), exist_ok=True)
        n = 0
        for src, rows in sources:
            for r in rows:
                label = int(src.labels[r])
                if not 0 <= label < len(names):
                    raise ValueError(f"{src.name} row {r}: class {label} outside 0..{len(names) - 1}")
                _write_png(os.path.join(root, split, _folder(label, names[label]), f"{n:06d}.png"), src.x[r])
                n += 1
        counts[split] = n
    return counts


def write_detection(root: str, task: str, parts: dict[str, list[tuple[Split, np.ndarray]]], names: list[str],
                    docs: dict[int, Doc], kpt_shape: Optional[list[int]], flip_idx: Optional[list[int]]):
    """Images, YOLO labels and data.yaml. Returns (images written per split, stats per split)."""
    counts, stats = {}, {}
    for split, sources in parts.items():
        img_dir, lbl_dir = (os.path.join(root, d, split) for d in ("images", "labels"))
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        st, n = LabelStats(), 0
        for src, rows in sources:
            h, w = src.x.shape[1:3]
            for r in rows:
                entry = src.boxes[r]
                sid = entry.get("sampleId")
                doc = docs.get(int(sid)) if sid is not None else None
                lines, s = yolo_lines(task, entry, doc, (w, h), names,
                                      num_keypoints=kpt_shape[0] if kpt_shape else 17)
                st.add(s)
                if lines is None:
                    continue
                stem = f"{n:06d}"
                _write_png(os.path.join(img_dir, stem + ".png"), src.x[r])
                with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))
                n += 1
        counts[split], stats[split] = n, st.to_json()
    cfg = {"path": os.path.abspath(root), "train": "images/train", "val": "images/val",
           "nc": len(names), "names": {i: n for i, n in enumerate(names)}}
    if task == "pose":
        cfg["kpt_shape"] = list(kpt_shape)
        cfg["flip_idx"] = list(flip_idx)
    with open(os.path.join(root, "data.yaml"), "w") as f:
        json.dump(cfg, f, indent=2)  # JSON is valid YAML
    return counts, stats


def prepare(root: str, task: str, train: Split, val: Optional[Split], names: list[str],
            docs: Optional[dict[int, Doc]] = None, kpt_shape=None, flip_idx=None) -> Prepared:
    """Write the training set; ``val`` None holds out part of ``train``."""
    os.makedirs(root, exist_ok=True)
    if val is not None and len(val.x):
        parts = {"train": [(train, np.arange(len(train.x)))], "val": [(val, np.arange(len(val.x)))]}
        carved = False
    else:
        tr, va = carve_val(train)
        parts = {"train": [(train, tr)], "val": [(train, va)]}
        carved = True
    if task == "classify":
        counts = write_classify(root, parts, names)
        return Prepared(root, root, counts["train"], counts["val"], carved)
    counts, stats = write_detection(root, task, parts, names, docs or {}, kpt_shape, flip_idx)
    for split in ("train", "val"):
        if counts[split] == 0:
            raise ValueError(_empty_message(task, split, stats[split]))
    return Prepared(root, os.path.join(root, "data.yaml"), counts["train"], counts["val"], carved,
                    kpt_shape if task == "pose" else None, flip_idx if task == "pose" else None, stats)


def _empty_message(task: str, split: str, st: dict) -> str:
    if task == "segment" and st.get("images_skipped"):
        return (f"No {split} image has a polygon for every box ({st['images_skipped']} skipped). "
                "Segmentation needs the polygons baked into the block: label the samples with "
                "polygons (ly26_v1 metadata), run scripts/export_labels.py and push the block again. "
                "To train on the boxes alone, set Task to Detection.")
    return f"The {split} split has no images."
