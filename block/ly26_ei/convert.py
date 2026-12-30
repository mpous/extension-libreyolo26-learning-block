"""ONNX -> LiteRT (TFLite) float32 and int8, and a numeric check of both against ONNX.

- The ONNX model is simplified in place first (onnx2tf can't convert the raw export).
  onnxsim lives here rather than in the training environment because onnx 1.22 with
  onnxsim 0.6.5 can crash the interpreter.
- One onnx2tf run with the ``tf_converter`` backend writes the float32 model and a
  SavedModel. (The default ``flatbuffer_direct`` backend drops the final transpose, which
  gives ``[1, N, 4 + C]`` instead of the ``[1, 4 + C, N]`` the SDK decodes.)
- int8 is one ``TFLiteConverter`` pass over that SavedModel, with the training images as
  representative data. The attention matmuls and the box decode after the last
  convolutions stay in float (see ``FLOAT_OPS`` and ``decode_tail``).
  Input and output are int8 (what Studio expects in ``model_quantized_int8_io.tflite``) and only
  builtin ops are allowed, because the Edge Impulse runtimes have no Flex delegate.
  (onnx2tf's direct backend refuses this graph for strict int8: the attention block
  splits a computed tensor that it treats as a weight.)

Conversion runs on the CPU (``CUDA_VISIBLE_DEVICES=-1``), so TensorFlow and PyTorch
never compete for the GPU. onnx2tf and TensorFlow pin other numpy / onnx versions than
the training stack, so in the block image they live in their own site directory and
train.py runs this module as a separate process::

    python3 -m ly26_ei.convert --onnx model.onnx --task detect --f32 model.tflite \
        --int8 model_quantized_int8_io.tflite --calib calib.npy --check check.npy --report r.json

It imports neither torch nor libreyolo.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable

import numpy as np


def _onnx2tf(args: list[str], log_name: str, work: Path) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    threads = str(max(1, os.cpu_count() or 1))
    env.setdefault("TF_NUM_INTRAOP_THREADS", threads)
    env.setdefault("OMP_NUM_THREADS", threads)
    cmd = [sys.executable, "-m", "onnx2tf", *args, "-v", "error"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(work))
    (work / f"{log_name}.log").write_text(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout)[-2000:]
        raise RuntimeError(f"onnx2tf ({log_name}) failed with exit code {r.returncode}:\n{tail}")


def simplify(onnx_path: Path) -> bool:
    """onnxsim, in place. False leaves the model as it was."""
    import onnx
    import onnxsim

    simplified, ok = onnxsim.simplify(onnx.load(str(onnx_path)))
    if ok:
        onnx.save(simplified, str(onnx_path))
    return bool(ok)


def to_tflite(onnx_path: Path, f32_path: Path, int8_path: Path | None, calib_nhwc: np.ndarray | None,
              task: str = "detect") -> dict:
    """Write the float32 model, and the int8 one if ``int8_path`` is given.

    ``calib_nhwc``: float32 images [N, H, W, C], scaled the way the model takes them.
    Returns ``{"float32": seconds, "int8": seconds or None, "int8_error": str or None,
    "float_nodes": number of decode ops kept in float}``.
    """
    timing = {"float32": None, "int8": None, "int8_error": None, "float_nodes": 0}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        t = time.time()
        _onnx2tf(["-i", str(onnx_path), "-o", str(work / "sm"), "-tb", "tf_converter"], "onnx2tf", work)
        produced = work / "sm" / f"{onnx_path.stem}_float32.tflite"
        if not produced.exists():
            raise RuntimeError(f"onnx2tf did not write {produced.name}: {sorted(os.listdir(work / 'sm'))}")
        shutil.copy2(produced, f32_path)
        timing["float32"] = round(time.time() - t, 1)
        if int8_path is not None:
            t = time.time()
            try:
                nodes = [] if task == "classify" else decode_tail(f32_path)
                timing["float_nodes"] = len(nodes)
                _quantize(work / "sm", int8_path, calib_nhwc, float_nodes=nodes)
                timing["int8"] = round(time.time() - t, 1)
            except Exception as e:  # the float32 model is still usable
                timing["int8_error"] = str(e).strip().splitlines()[-1][:500] if str(e).strip() else repr(e)
    return timing


# Ops left in float inside the int8 model. The attention BATCH_MATMULs multiply two
# activations; LiteRT's XNNPACK delegate gets their int8 version wrong (scores collapse),
# while the builtin kernels are fine. They run at stride 32 on a few hundred cells, so
# float costs little, and the result is the same on every runtime.
FLOAT_OPS = ("BATCH_MATMUL",)


def decode_tail(f32_path: Path) -> list[str]:
    """Names of the ops that work on the N flattened candidates (box decode, quality fusion).

    In int8 these lose too much: one shared scale per tensor for coordinates, distances and
    log scores. Measured against ONNX on 30 images, keeping them in float raises the
    detection F1 of int8 from 0.77 to 0.88 (detect), 0.42 to 0.89 (pose) and 0.23 to 0.67
    (obb), for about 20 extra quantize / dequantize ops on tensors of a few thousand values.
    """
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(f32_path))
    n = int(it.get_output_details()[0]["shape"][-1])
    tensors = {t["index"]: t for t in it.get_tensor_details()}
    names = []
    for op in it._get_ops_details():
        if op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            continue
        t = tensors[op["outputs"][0]]
        if len(t["shape"]) <= 3 and n in (int(d) for d in t["shape"]):
            names.append(t["name"].split(";")[0])
    return names


def _quantize(saved_model: Path, out_path: Path, calib_nhwc: np.ndarray, float_ops=FLOAT_OPS,
              float_nodes: list[str] | None = None) -> None:
    import tensorflow as tf
    from tensorflow.lite.python import convert as tfl_convert

    def representative():
        for img in calib_nhwc:
            yield [np.asarray(img, np.float32)[None]]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.representative_dataset = representative
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    if not float_ops and not float_nodes:
        out_path.write_bytes(converter.convert())
        return
    # Calibrate once, then quantize with the denylist (what QuantizationDebugger does,
    # but keeping int8 input and output)
    converter.experimental_mlir_quantizer = True
    converter._experimental_calibrate_only = True
    calibrated = converter.convert()
    out_path.write_bytes(tfl_convert.mlir_quantize(
        calibrated, fully_quantize=True, input_data_type=tf.int8, output_data_type=tf.int8,
        denylisted_ops=list(float_ops), denylisted_nodes=list(float_nodes or [])))


# ---- verification ---------------------------------------------------------------------

def run_onnx(onnx_path: Path, images_nhwc: np.ndarray) -> list[np.ndarray]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    outs = []
    for img in images_nhwc:
        x = np.transpose(np.asarray(img, np.float32), (2, 0, 1))[None]
        outs.append(sess.run(None, {name: x})[0][0])
    return outs


def run_tflite(tflite_path: Path, images_nhwc: np.ndarray, xnnpack: bool = False) -> list[np.ndarray]:
    """Run a LiteRT model on float images, quantizing the input / dequantizing the output.

    ``xnnpack=False`` uses the builtin kernels, the same arithmetic as the Edge Impulse
    SDK. LiteRT's default XNNPACK delegate miscomputes the int8 attention
    ``BATCH_MATMUL`` of this graph (both operands are activations), so it is only used
    to report that difference.
    """
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    resolver = OpResolverType.AUTO if xnnpack else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    it = Interpreter(model_path=str(tflite_path), experimental_op_resolver_type=resolver)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    outs = []
    for img in images_nhwc:
        x = np.asarray(img, np.float32)[None]
        if inp["dtype"] != np.float32:
            s, z = inp["quantization"]
            info = np.iinfo(inp["dtype"])
            x = np.clip(np.round(x / s + z), info.min, info.max).astype(inp["dtype"])
        it.set_tensor(inp["index"], x)
        it.invoke()
        y = it.get_tensor(out["index"])
        if out["dtype"] != np.float32:
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        outs.append(y[0])
    return outs


def _detections(out: np.ndarray, thr: float, iou: float = 0.5, cap: int = 100):
    """``[4 + C, N]`` normalized cxcywh + scores -> class-aware NMS'd (boxes xyxy, classes)."""
    scores = out[4:]
    cls, best = scores.argmax(0), scores.max(0)
    keep = np.where(best >= thr)[0]
    keep = keep[np.argsort(-best[keep])][: cap * 10]
    cx, cy, w, h = out[:4, keep]
    boxes = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
    chosen = []
    for i in range(len(keep)):
        if len(chosen) >= cap:
            break
        if all(cls[keep[j]] != cls[keep[i]] or _iou(boxes[i], boxes[j]) < iou for j in chosen):
            chosen.append(i)
    return boxes[chosen], cls[keep[chosen]]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_f1(ref: list[np.ndarray], got: list[np.ndarray], thr: float = 0.25) -> float | None:
    """F1 of the converted model's detections against ONNX's (same class, IoU >= 0.5)."""
    tp = n_ref = n_got = 0
    for r, g in zip(ref, got):
        rb, rc = _detections(r, thr)
        gb, gc = _detections(g, thr)
        n_ref, n_got = n_ref + len(rb), n_got + len(gb)
        used = set()
        for b, c in zip(rb, rc):
            cands = [(j, _iou(b, gb[j])) for j in range(len(gb)) if j not in used and gc[j] == c]
            j, best = max(cands, key=lambda t: t[1], default=(None, 0.0))
            if j is not None and best >= 0.5:
                used.add(j)
                tp += 1
    if n_ref == 0:
        return None  # ONNX finds nothing above the threshold (e.g. a short run): nothing to compare
    return 2 * tp / (n_ref + n_got)


def compare(task: str, ref: list[np.ndarray], got: list[np.ndarray]) -> dict:
    """How close a converted model is to ONNX, in terms the task cares about."""
    for r, g in zip(ref, got):
        if r.shape != g.shape:
            raise RuntimeError(f"converted output is {list(g.shape)}, ONNX gives {list(r.shape)}")
    diffs = [float(np.abs(r - g).max()) for r, g in zip(ref, got)]
    res = {"images": len(ref), "max_abs_diff": max(diffs) if diffs else None}
    if task == "classify":
        res["top1_agreement"] = float(np.mean([int(np.argmax(r) == np.argmax(g)) for r, g in zip(ref, got)]))
        return res
    res["detection_f1"] = detection_f1(ref, got)
    # Score of the 20 best candidates of ONNX, and how many of them stay in the top 20
    agree, score_diff = [], []
    for r, g in zip(ref, got):
        rs, gs = r[4:].max(0), g[4:].max(0)
        top_r, top_g = np.argsort(-rs)[:20], set(np.argsort(-gs)[:20])
        agree.append(len(set(top_r) & top_g) / 20)
        score_diff.append(float(np.abs(rs - gs)[top_r].mean()))
    res["top20_overlap"] = float(np.mean(agree))
    res["top20_score_diff"] = float(np.mean(score_diff))
    return res


def check_shape(tflite_path: Path, expected_out: Iterable[int]) -> list[int]:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(tflite_path))
    shape = [int(d) for d in it.get_output_details()[0]["shape"]]
    if shape != list(expected_out):
        raise RuntimeError(f"{tflite_path.name}: output shape {shape}, expected {list(expected_out)}")
    return shape


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, round(time.time() - t, 1)


# ---- command line (run by train.py in the converter's environment) ----------------------

def convert_and_verify(onnx_path: Path, task: str, f32_path: Path, int8_path: Path | None,
                       calib: np.ndarray | None, check: np.ndarray, expected_out: list[int]) -> dict:
    """Both conversions, the output shape check and the comparison with ONNX."""
    report = {"simplified": simplify(onnx_path)}
    report["timing_s"] = to_tflite(onnx_path, f32_path, int8_path, calib, task)
    report["float_ops_in_int8"] = list(FLOAT_OPS)
    ref = run_onnx(onnx_path, check)
    check_shape(f32_path, expected_out)
    report["float32"] = compare(task, ref, run_tflite(f32_path, check))
    if int8_path is not None and int8_path.exists():
        check_shape(int8_path, expected_out)
        report["int8"] = compare(task, ref, run_tflite(int8_path, check))
        report["int8_xnnpack"] = compare(task, ref, run_tflite(int8_path, check, xnnpack=True))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ONNX -> LiteRT float32 / int8 with a check against ONNX")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--f32", type=Path, required=True)
    ap.add_argument("--int8", type=Path)
    ap.add_argument("--calib", type=Path, help="float32 NHWC images (.npy) for int8 calibration")
    ap.add_argument("--check", type=Path, required=True, help="float32 NHWC images (.npy) to compare on")
    ap.add_argument("--expected-out", required=True, help="output shape, comma-separated")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(argv)
    for k in ("onnx", "f32", "int8", "calib", "check", "report"):  # onnx2tf runs in a temp dir
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    calib = np.load(a.calib) if a.calib else None
    if a.int8 is not None and calib is None:
        ap.error("--int8 needs --calib")
    report = convert_and_verify(a.onnx, a.task, a.f32, a.int8, calib, np.load(a.check),
                                [int(d) for d in a.expected_out.split(",")])
    a.report.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
