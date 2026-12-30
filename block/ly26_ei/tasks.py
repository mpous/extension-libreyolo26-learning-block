"""Tasks, sizes and the pretrained weights each combination starts from.

The image holds all 18 LibreYOLO checkpoints (Apache-2.0, from huggingface.co/LibreYOLO),
because training has no network access.
"""
from __future__ import annotations

import os
from pathlib import Path

# Studio parameter value -> libreyolo task
TASKS = {"det": "detect", "seg": "segment", "pose": "pose", "obb": "obb", "cls": "classify"}
SIZES = ("n", "s", "m")
WEIGHTS = ("task", "coco", "obj365", "none")

# The checkpoint each task ships with, and what it was trained on
_SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose", "obb": "-obb", "classify": "-cls"}
TASK_DATASET = {"detect": "COCO", "segment": "COCO", "pose": "COCO keypoints", "obb": "DOTA", "classify": "ImageNet"}

DEFAULT_WEIGHTS_DIR = os.environ.get("LY26_WEIGHTS_DIR", "/app/weights")


def stem(size: str, kind: str = "") -> str:
    return f"LibreYOLO26{size}{kind}"


def all_stems() -> list[str]:
    """The 18 checkpoints: every task's own, plus the Objects365 detectors."""
    return [stem(s, k) for s in SIZES for k in (*_SUFFIX.values(), "-obj365")]


def weights_file(task: str, size: str, weights: str) -> tuple[str | None, str]:
    """(checkpoint file name or None, description) for a task, size and weights choice."""
    if weights not in WEIGHTS:
        raise ValueError(f"unknown weights {weights!r}, expected one of {WEIGHTS}")
    if weights == "none":
        return None, "random initialization"
    if weights == "task" or (weights == "coco" and task == "detect"):
        return stem(size, _SUFFIX[task]) + ".pt", f"LibreYOLO26{size} {task} ({TASK_DATASET[task]})"
    if task == "classify" and size == "s":
        # The s classifier has a narrower backbone than the s detector, so detector weights don't fit
        raise ValueError("The s classifier has another backbone than the s detector, so it can only "
                         "start from its ImageNet weights. Use 'Task weights', or size n or m.")
    if weights == "coco":
        return stem(size) + ".pt", f"LibreYOLO26{size} detector (COCO)"
    return stem(size, "-obj365") + ".pt", f"LibreYOLO26{size} detector (Objects365)"


def resolve_weights(task: str, size: str, weights: str, weights_dir: str | os.PathLike = DEFAULT_WEIGHTS_DIR):
    """Absolute path of the checkpoint (or None) and its description. Fails if it is missing."""
    name, desc = weights_file(task, size, weights)
    if name is None:
        return None, desc
    path = Path(weights_dir) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is not in the block image. Rebuild it (scripts/fetch_weights.py).")
    return path.resolve(), desc
