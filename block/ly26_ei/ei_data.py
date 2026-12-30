"""What Edge Impulse hands a learn block.

``--data-directory`` holds ``X_split_{train,test}.npy`` (NHWC float32, 0..1 with
``imageInputScaling: 0..1``) and ``Y_split_{train,test}.npy``: for object detection a
JSON list despite the extension, ``[{"sampleId", "boundingBoxes": [{"label" (1-based),
"x", "y", "w", "h"}]}]`` in input pixels and in the order of X; for classification one
row per image (one-hot, or the class index). ``test`` is Studio's validation split.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

STRIDE = 32


@dataclass
class Split:
    name: str
    x: np.ndarray  # (N, H, W, C), memory-mapped
    boxes: Optional[list] = None  # object detection: the Y entries
    labels: Optional[np.ndarray] = None  # classification: 0-based class per image

    @property
    def sample_ids(self) -> list:
        return [e.get("sampleId") for e in self.boxes] if self.boxes is not None else [None] * len(self.x)


def read_info(path: Optional[str]) -> dict:
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def has_split(data_dir: str, split: str) -> bool:
    return os.path.exists(os.path.join(data_dir, f"X_split_{split}.npy"))


def load_split(data_dir: str, split: str, classify: bool, n_classes: Optional[int] = None) -> Split:
    x = np.load(os.path.join(data_dir, f"X_split_{split}.npy"), mmap_mode="r")
    if x.ndim != 4:
        raise ValueError(f"X_split_{split}.npy: expected (N, H, W, C) images, got shape {x.shape}. "
                         "Use an image processing block.")
    y_path = os.path.join(data_dir, f"Y_split_{split}.npy")
    if classify:
        labels = _class_labels(y_path, n_classes)
        if len(labels) != len(x):
            raise ValueError(f"X_split_{split} has {len(x)} rows but Y_split_{split} has {len(labels)}")
        return Split(split, x, labels=labels)
    boxes = load_y_boxes(y_path)
    if len(boxes) != len(x):
        raise ValueError(f"X_split_{split} has {len(x)} rows but Y_split_{split} has {len(boxes)}")
    return Split(split, x, boxes=boxes)


def load_y_boxes(path: str) -> list:
    with open(path, "rb") as f:
        raw = f.read()
    try:
        y = json.loads(raw)
    except ValueError:
        raise ValueError(f"{os.path.basename(path)} is not object detection labels. For classification "
                         "use the 'LibreYOLO26 classification' block.") from None
    if not isinstance(y, list):
        raise ValueError(f"{os.path.basename(path)}: expected a JSON list, got {type(y).__name__}")
    return y


def _class_labels(path: str, n_classes: Optional[int]) -> np.ndarray:
    try:
        y = np.load(path)
    except ValueError:
        raise ValueError(f"{os.path.basename(path)} holds bounding boxes. For detection, segmentation, "
                         "pose and OBB use the 'LibreYOLO26' object detection block.") from None
    if y.ndim == 2 and y.shape[1] > 1:
        return y.argmax(1).astype(np.int64)
    y = y.reshape(-1).astype(np.int64)
    # Class indices: 1-based when they run up to the number of classes
    if n_classes and len(y) and y.min() >= 1 and y.max() == n_classes:
        y = y - 1
    return y


def class_names(info: dict, n_from_data: int) -> list[str]:
    names = list(info.get("classes") or [])
    if len(names) >= n_from_data and names:
        return [str(n) for n in names]
    return names + [f"class{i + 1}" for i in range(len(names), max(n_from_data, 1))]


def n_classes_in(splits: list[Split]) -> int:
    n = 0
    for s in splits:
        if s.labels is not None and len(s.labels):
            n = max(n, int(s.labels.max()) + 1)
        for e in s.boxes or []:
            for b in e.get("boundingBoxes") or []:
                n = max(n, int(b["label"]))
    return n


def check_input(x: np.ndarray, classify: bool) -> tuple[int, int, int]:
    """(height, width, channels), or a clear error for inputs the model can't take."""
    _, h, w, c = x.shape
    if c not in (1, 3):
        raise ValueError(f"Input has {c} channels; use RGB or grayscale images.")
    if not classify and (h % STRIDE or w % STRIDE):
        raise ValueError(f"Input size {w}x{h} must be a multiple of {STRIDE}. Change the image block's size.")
    if not classify and h != w:
        raise ValueError(f"Input size {w}x{h} is not square. LibreYOLO26 trains on square images; "
                         "set the image block to a square size such as 320x320 or 640x640.")
    vmax = float(np.asarray(x[: min(len(x), 16)]).max()) if len(x) else 1.0
    if vmax > 1.0 + 1e-3:
        raise ValueError(f"Pixels go up to {vmax:g}; this block expects 0..1 ('imageInputScaling': '0..1').")
    return int(h), int(w), int(c)
