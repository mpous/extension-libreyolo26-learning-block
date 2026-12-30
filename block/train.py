"""Edge Impulse learn block: LibreYOLO26 detection, segmentation, pose, OBB or classification.

Studio runs ``train.py --info-file ... --data-directory /home --out-directory /home/out``
plus the parameters from parameters.json. There is no network access: the 18 pretrained
checkpoints are in the image, and the polygons / keypoints / rotated boxes that Studio
can't pass are built into the block (labels/*.jsonl, see scripts/export_labels.py).

Writes ``model.tflite`` (float32) and ``model_quantized_int8_io.tflite`` to the out
directory, and to ``/home/custom_data`` a manifest, the training history, the
conversion report, label statistics and the ONNX models (``model_full_<task>.onnx``
keeps the masks, keypoints and angles that Studio's object detection output leaves out).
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

import numpy as np

from ly26_ei import dataset as DS
from ly26_ei import ei_data as D
from ly26_ei import labels as L
from ly26_ei.tasks import DEFAULT_WEIGHTS_DIR, SIZES, TASKS, WEIGHTS, resolve_weights

BLOCK_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_VERSION = 1
F32_NAME, INT8_NAME = "model.tflite", "model_quantized_int8_io.tflite"
# Below these, the int8 model gets a warning in the log (agreement with ONNX on held-out images)
INT8_WARN = {"detection_f1": 0.6, "top1_agreement": 0.8}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--info-file")
    p.add_argument("--data-directory", required=True)
    p.add_argument("--out-directory", required=True)
    p.add_argument("--task", choices=sorted(TASKS), default="det")
    p.add_argument("--model-size", choices=SIZES, default="n")
    p.add_argument("--weights", choices=WEIGHTS, default="task",
                   help="task: the task's own checkpoint; coco / obj365: the detector of that dataset; none: random")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=0.0, help="0: libreyolo's default for the task")
    p.add_argument("--patience", type=int, default=0, help="stop after this many epochs without improvement; 0: off")
    p.add_argument("--hflip", type=float, default=0.5)
    p.add_argument("--int8", choices=("yes", "no"), default="yes")
    p.add_argument("--calib-samples", type=int, default=200)
    p.add_argument("--labels", help="labels file, directory or glob (default: labels/*.jsonl in the block)")
    p.add_argument("--weights-dir", default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--custom-data", default=os.environ.get("LY26_CUSTOM_DATA", "/home/custom_data"))
    p.add_argument("--work-dir", help="for the YOLO dataset and the training run (default: a temp dir)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=0)
    args, unknown = p.parse_known_args(argv)
    if unknown:
        print(f"ignoring unknown arguments: {unknown}")
    return args


def log(msg):
    print(msg, flush=True)


def fail(msg):
    """A problem with the project's data or the block's settings: one clear line, no traceback."""
    log(f"ERROR: {msg}")
    sys.exit(1)


class _OutOfTime(Exception):
    pass


class EpochLog:
    """One line per epoch, the history for custom data, and Studio's training time limit."""

    def __init__(self, t0: float, budget: float, reserve: float):
        self.t0, self.budget, self.reserve = t0, budget, reserve
        self.history, self.stopped, self.metric_name = [], None, None

    def on_train_epoch_end(self, e):
        row = {"epoch": e.epoch, "loss": round(float(e.train_loss), 4),  # epoch is 1-based
               "metric": None if e.current_metric is None else round(float(e.current_metric), 4),
               **{k: round(float(v), 4) for k, v in e.val_metrics.items() if not k.startswith("speed/")},
               "seconds": round(float(e.epoch_seconds), 1)}
        self.history.append(row)
        self.metric_name = e.current_metric_name or self.metric_name
        metric = f" {e.current_metric_name}={e.current_metric:.4f}" if e.current_metric is not None else ""
        best = f" (best {e.best_metric:.4f} at epoch {e.best_epoch})" if e.best_metric is not None else ""
        log(f"Epoch {e.epoch}/{e.total_epochs} loss={e.train_loss:.4f}{metric}{best} {e.epoch_seconds:.0f}s")
        elapsed = time.time() - self.t0
        if self.budget and elapsed + 1.2 * e.epoch_seconds + self.reserve > self.budget and e.epoch < e.total_epochs:
            self.stopped = f"time limit ({self.budget:.0f}s) after epoch {e.epoch} of {e.total_epochs}"
            raise _OutOfTime(self.stopped)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    task = TASKS[args.task]
    classify = task == "classify"
    info = D.read_info(args.info_file)
    budget = float(info.get("maxTrainingTimeSeconds") or 0)

    # ---- data ----------------------------------------------------------------------
    n_hint = len(info.get("classes") or []) or None
    try:
        train = D.load_split(args.data_directory, "train", classify, n_hint)
        val = D.load_split(args.data_directory, "test", classify, n_hint) \
            if D.has_split(args.data_directory, "test") else None
        H, W, C = D.check_input(train.x, classify)
    except ValueError as ex:
        fail(str(ex))
    names = D.class_names(info, D.n_classes_in([s for s in (train, val) if s]))
    log(f"LibreYOLO26{args.model_size} {task}: input {W}x{H}x{C}, {len(names)} classes {names}, "
        f"{len(train.x)} train / {len(val.x) if val else 0} validation images")
    if not classify and min(H, W) < 160:
        log(f"WARNING: a {W}x{H} input leaves a {W // 32}x{H // 32} grid at stride 32, so small objects get "
            "lost. Set the image block to 320x320 (or 640x640 for small objects).")

    docs, kpt_shape, flip_idx = {}, None, None
    if task in ("segment", "pose", "obb"):
        files = L.find_label_files(args.labels, BLOCK_DIR)
        docs, problems = L.read_label_files(files)
        log(f"ly26_v1 labels: {len(docs)} samples from {len(files)} file(s)"
            + (f", {len(problems)} unreadable line(s): {problems[:5]}" if problems else ""))
        if not docs and task == "segment":
            fail("Instance segmentation needs polygons, and none are built into the block "
                 "(labels/*.jsonl), so this project's boxes can't train it. To train on the boxes, set "
                 "Task to Detection. To train masks, add polygons (scripts/upload_yolo_dataset.py --task seg), "
                 "run scripts/export_labels.py and push the block again.")
        if not docs:
            what = {"segment": "polygons", "pose": "keypoints", "obb": "rotated boxes"}[task]
            log(f"WARNING: no {what} built into the block (labels/*.jsonl). Run scripts/export_labels.py "
                "and push the block again." + ("" if task == "segment" else
                                               f" Training on the boxes alone; the {what} won't be learned."))
        if task == "pose":
            kpt_shape, flip_idx = L.keypoint_layout(docs)
            log(f"keypoints: kpt_shape {kpt_shape}, flip_idx {flip_idx}")

    work = Path(args.work_dir or tempfile.mkdtemp(prefix="ly26_")).resolve()
    try:
        prep = DS.prepare(str(work / "dataset"), task, train, val, names, docs, kpt_shape, flip_idx)
    except ValueError as ex:
        fail(str(ex))
    log(f"dataset: {prep.n_train} train / {prep.n_val} val images"
        + (" (validation held out from training: Studio sent no validation split)" if prep.val_from_train else ""))
    for split, st in prep.stats.items():
        log(f"labels {split}: {json.dumps(st)}")
        if task != "detect" and docs and st["targets"] and not st["targets_with_shape"]:
            log(f"WARNING: no {split} box matched a shape of the labels file. Were the labels exported "
                "from this project?")

    # ---- model ---------------------------------------------------------------------
    import torch
    from libreyolo import LibreYOLO26

    weights, weights_desc = resolve_weights(task, args.model_size, args.weights, args.weights_dir)
    log(f"starting from: {weights_desc}" + (f" ({weights.name})" if weights else ""))
    device = "0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log("WARNING: no GPU, training on the CPU")
    else:
        log(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
            f"cuDNN {torch.backends.cudnn.version()}")
    model = LibreYOLO26(None, size=args.model_size, task=task, nb_classes=len(names), device="cpu")

    n_check = min(30, prep.n_val)
    reserve = 240.0 + (60.0 if args.int8 == "yes" else 0.0) * {"n": 1, "s": 1.5, "m": 2}[args.model_size]
    cb = EpochLog(t0, budget, reserve)
    kw = dict(epochs=args.epochs, batch=args.batch_size, imgsz=H, device=device, seed=args.seed,
              pretrained=str(weights) if weights else False, project=str(work / "runs"), name="train",
              exist_ok=True, patience=args.patience, workers=args.workers, callbacks=[cb])
    if args.learning_rate > 0:
        kw["lr0"] = args.learning_rate
    if not classify:
        kw["flip_prob"] = args.hflip
        kw["no_aug_epochs"] = min(15, args.epochs // 4)
        if args.workers == 0:
            kw["persistent_workers"] = False
    results, t_train = {}, time.time()
    try:
        results = model.train(prep.data, **kw)
    except _OutOfTime:
        log(f"Stopping early: {cb.stopped}")
        best = work / "runs" / "train" / "weights" / "best.pt"
        last = best.with_name("last.pt")
        ckpt = best if best.exists() else last
        if not ckpt.exists():
            sys.exit("Ran out of time before the first checkpoint. Lower the number of epochs or the model size.")
        model = LibreYOLO26(str(ckpt), size=args.model_size, task=task, nb_classes=len(names), device="cpu")
        results = {"best_checkpoint": str(ckpt) if ckpt == best else None, "last_checkpoint": str(last)}
    t_train = time.time() - t_train
    scored = [r for r in cb.history if r["metric"] is not None]
    best_row = max(scored, key=lambda r: r["metric"]) if scored else None
    summary = {k: results.get(k) for k in ("best_mAP50", "best_mAP50_95", "best_metric_name", "best_epoch")
               if results.get(k) is not None}
    if best_row and "best_epoch" not in summary:  # stopped early: from the epoch history
        summary = {"best_metric_name": cb.metric_name, "best_metric": best_row["metric"],
                   "best_epoch": best_row["epoch"]}
    elif best_row:  # the task's own metric, whatever libreyolo files it under
        summary.setdefault("best_metric_name", cb.metric_name)
        summary["best_metric"] = best_row["metric"]
    log(f"training: {t_train:.0f}s, {len(cb.history)} epochs, {json.dumps(summary)}")

    # ---- export --------------------------------------------------------------------
    from ly26_ei.export import export_ei_onnx, export_full_onnx

    out = Path(args.out_directory).resolve()
    out.mkdir(parents=True, exist_ok=True)
    onnx_dir = work / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    ei_onnx = export_ei_onnx(model, task, (H, W), C, onnx_dir / "model.onnx")
    expected = onnx_output_shape(ei_onnx)
    log(f"model.onnx: input [1, {C}, {H}, {W}], output {expected}")
    full_onnx = None
    try:
        full_onnx = export_full_onnx(model, (H, W), onnx_dir / f"model_full_{task}.onnx")
    except Exception as e:  # only custom data needs it
        log(f"WARNING: libreyolo's full ONNX export failed: {e}")

    calib_src, check_src = train, (val if val is not None and len(val.x) else train)
    rng = np.random.default_rng(args.seed)
    check = sample_images(check_src, n_check or min(30, len(check_src.x)), rng)
    np.save(onnx_dir / "check.npy", check)
    if args.int8 == "yes":
        np.save(onnx_dir / "calib.npy", sample_images(calib_src, args.calib_samples, rng))

    report, conv_error = None, None
    try:
        report = convert(ei_onnx, task, out / F32_NAME, out / INT8_NAME if args.int8 == "yes" else None,
                         onnx_dir, expected)
    except RuntimeError as e:
        conv_error = str(e)
        log(f"WARNING: LiteRT conversion failed, writing model.onnx instead:\n{conv_error}")
        shutil.copyfile(ei_onnx, out / "model.onnx")
    if report:
        log_conversion(report, task)

    write_custom_data(args, task, names, (H, W, C), weights_desc, prep, cb, results, summary, best_row,
                      report, conv_error, ei_onnx, full_onnx, kpt_shape, flip_idx, time.time() - t0)
    log(f"done in {time.time() - t0:.0f}s")


def onnx_output_shape(path: Path) -> list[int]:
    import onnx

    dims = onnx.load(str(path)).graph.output[0].type.tensor_type.shape.dim
    return [int(d.dim_value) for d in dims]


def sample_images(split: D.Split, n: int, rng) -> np.ndarray:
    n = max(1, min(n, len(split.x)))
    idx = np.sort(rng.choice(len(split.x), size=n, replace=False))
    return np.asarray(split.x[idx], np.float32)


def convert(onnx_path: Path, task: str, f32: Path, int8: Path | None, work: Path, expected: list[int]) -> dict:
    """ly26_ei.convert in the converter's own environment (see the Dockerfile)."""
    env = dict(os.environ)
    extra = os.environ.get("LY26_CONVERT_PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (extra, BLOCK_DIR) if p)
    env["CUDA_VISIBLE_DEVICES"] = ""  # the conversion runs on the CPU; keep TensorFlow off the GPU
    python = os.environ.get("LY26_CONVERT_PYTHON", sys.executable)
    report_path = work / "conversion.json"
    cmd = [python, "-m", "ly26_ei.convert", "--onnx", str(onnx_path), "--task", task, "--f32", str(f32),
           "--check", str(work / "check.npy"), "--expected-out", ",".join(map(str, expected)),
           "--report", str(report_path)]
    if int8 is not None:
        cmd += ["--int8", str(int8), "--calib", str(work / "calib.npy")]
    log("converting to LiteRT" + (" (float32 and int8)" if int8 else " (float32)") + "...")
    t = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(work), capture_output=True, text=True)
    (work / "convert.log").write_text(r.stdout + "\n" + r.stderr)
    if r.returncode != 0 or not report_path.exists():
        raise RuntimeError((r.stderr or r.stdout)[-3000:])
    report = json.loads(report_path.read_text())
    report["seconds"] = round(time.time() - t, 1)
    return report


def log_conversion(report: dict, task: str) -> None:
    timing = report.get("timing_s", {})
    int8 = f", int8 {timing['int8']}s" if timing.get("int8") is not None else ""
    log(f"LiteRT: float32 {timing.get('float32')}s{int8}, {report.get('seconds')}s in total")
    for name in ("float32", "int8", "int8_xnnpack"):
        if name in report:
            log(f"  {name} vs ONNX: {json.dumps(report[name])}")
    if timing.get("int8_error"):
        log(f"WARNING: int8 conversion failed ({timing['int8_error']}); only the float32 model was written")
    q = report.get("int8") or {}
    for key, low in INT8_WARN.items():
        if q.get(key) is not None and q[key] < low:
            log(f"WARNING: the int8 model agrees poorly with the float model ({key} {q[key]:.2f}). "
                "Deploy the float32 (unoptimized) model, or calibrate on more images.")


def write_custom_data(args, task, names, hwc, weights_desc, prep, cb, results, summary, best_row,
                      report, conv_error, ei_onnx, full_onnx, kpt_shape, flip_idx, seconds):
    out = Path(args.custom_data)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log(f"could not create {out}: {e}; skipping custom data")
        return
    files = {
        "metrics.json": {"summary": summary, "best_epoch_row": best_row, "history": cb.history,
                         "stopped_early": cb.stopped},
        "conversion.json": report if report else {"error": conv_error},
        "label_stats.json": prep.stats,
    }
    for name, obj in files.items():
        (out / name).write_text(json.dumps(obj, indent=2))
    copied = list(files)
    for src in (ei_onnx, full_onnx):
        if src and Path(src).exists():
            shutil.copyfile(src, out / Path(src).name)
            copied.append(Path(src).name)
    H, W, C = hwc
    manifest = {
        "version": MANIFEST_VERSION, "block": "libreyolo26", "task": task, "task_param": args.task,
        "model_size": args.model_size, "weights": args.weights, "weights_description": weights_desc,
        "input": {"width": W, "height": H, "channels": C}, "classes": names,
        "kpt_shape": kpt_shape, "flip_idx": flip_idx,
        "epochs": {"requested": args.epochs, "completed": len(cb.history)}, "stopped_early": cb.stopped,
        "metrics": summary, "images": {"train": prep.n_train, "val": prep.n_val,
                                       "val_from_train": prep.val_from_train},
        "int8": (report or {}).get("int8"), "float32": (report or {}).get("float32"),
        "seconds": round(seconds), "files": sorted(copied) + ["manifest.json"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"custom data written to {out}: {manifest['files']}")


if __name__ == "__main__":
    main()
