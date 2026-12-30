"""PyTorch -> ONNX for Edge Impulse.

Two graphs are exported per run:

- ``model.onnx``, the one Studio deploys. Detection-type tasks become one tensor
  ``[1, 4 + C, N]``: normalized cx, cy, w, h, then the class scores, which is what the SDK's
  ``yolov11`` post-processing reads. Boxes and scores share the 0..1 range, so the single
  int8 scale of that tensor fits both. Segmentation, pose and OBB keep only their boxes
  here (OBB: the upright box around the rotated one), with the task's quality output fused
  into the scores the way libreyolo ranks them. Classification gets the ImageNet
  normalization and a softmax inside the graph, so Studio can feed 0..1 pixels.
- ``full/model_<task>.onnx``, libreyolo's own export with every output of the task
  (masks, keypoints, angles). It goes to the learn block's custom data.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from libreyolo.models.libreyolo26.boxes import rotated_boxes_from_distances
from libreyolo.models.libreyolo26.nn import ExportWrapper, _flat, fuse
from libreyolo.postprocess.libreyolo26 import QUALITY_WEIGHT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OPSET = 13

# Position of the quality output in head.decode() per task
_QUALITY_INDEX = {"segment": 4, "pose": 4, "obb": 2}


class EIDetection(nn.Module):
    """LibreYOLO26 detect / segment / pose / obb -> ``[1, 4 + C, N]`` for the yolov11 decoder."""

    def __init__(self, net: nn.Module, task: str, size: str, imgsz: tuple[int, int], channels: int = 3):
        super().__init__()
        self.inner = ExportWrapper(net.eval(), imgsz)  # fused copy with fixed cell centers
        self.task, self.channels = task, channels
        self.weight = QUALITY_WEIGHT.get(task, {}).get(size)
        h, w = imgsz
        self.register_buffer("norm", torch.tensor([1.0 / w, 1.0 / h, 1.0 / w, 1.0 / h]), persistent=False)

    def forward(self, x):
        if self.channels == 1:
            x = x.repeat(1, 3, 1, 1)
        m = self.inner.model
        p2, *feats = m.backbone(x)
        head = m.head
        raw, _ = head.raw(m.neck(*feats)[-len(head.strides):], p2)
        centers, strides = self.inner.centers.float(), self.inner.strides.float()
        if self.task == "obb":
            # The upright box around the rotated one, from the direction vector: the angle
            # itself needs ATAN, which int8 TFLite has no builtin kernel for.
            cx, cy, bw, bh, c, s = rotated_boxes_from_distances(_flat(raw["boxes"]), _flat(raw["angles"]), centers, strides)
            c, s = c.abs(), s.abs()
            xywh = torch.cat((cx, cy, bw * c + bh * s, bw * s + bh * c), -1)
            out = (None, _flat(raw["scores"]).sigmoid(), _flat(raw["quality"]).sigmoid())
            scores = out[1]
        else:
            out = head.decode(raw, centers, strides)
            boxes, scores = out[0], out[1]
            x1, y1, x2, y2 = boxes.unbind(-1)
            xywh = torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), -1)
        if self.weight is not None:
            q = out[_QUALITY_INDEX[self.task]]
            # score**(1-w) * quality**w, written with exp/log so it stays in builtin int8 ops
            scores = torch.exp((1.0 - self.weight) * torch.log(scores.clamp(1e-6, 1.0))
                               + self.weight * torch.log(q.clamp(1e-6, 1.0)))
        return torch.cat((xywh * self.norm, scores), -1).permute(0, 2, 1)


class EIClassifier(nn.Module):
    """LibreYOLO26 classifier taking 0..1 RGB, returning softmax probabilities ``[1, C]``."""

    def __init__(self, net: nn.Module, channels: int = 3):
        super().__init__()
        self.net = fuse(copy.deepcopy(net).eval())
        self.channels = channels
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if self.channels == 1:
            x = x.repeat(1, 3, 1, 1)
        return torch.softmax(self.net((x - self.mean) / self.std), dim=-1)


def ei_module(model, task: str, imgsz: tuple[int, int], channels: int) -> nn.Module:
    net = model.model.to("cpu").float().eval()
    if task == "classify":
        return EIClassifier(net, channels).eval()
    return EIDetection(net, task, model.size, imgsz, channels).eval()


def export_ei_onnx(model, task: str, imgsz: tuple[int, int], channels: int, path: Path) -> Path:
    module = ei_module(model, task, imgsz, channels)
    dummy = torch.rand(1, channels, *imgsz)
    with torch.no_grad():
        module(dummy)
        torch.onnx.export(module, dummy, str(path), dynamo=False, opset_version=OPSET,
                          input_names=["images"], output_names=["output"], do_constant_folding=True)
    return path  # simplified by ly26_ei.convert, whose onnx / onnxsim pair is known to work


def export_full_onnx(model, imgsz: tuple[int, int], path: Path) -> Path:
    """libreyolo's own ONNX export, with all outputs of the task and its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = model.export(format="onnx", imgsz=list(imgsz), output_path=str(path), simplify=False)
    return Path(out)


__all__ = ["EIClassifier", "EIDetection", "ei_module", "export_ei_onnx", "export_full_onnx"]
