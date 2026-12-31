# LibreYOLO26 for Edge Impulse

![LibreYOLO26 for Edge Impulse: tiles for the det, seg, pose, OBB and cls tasks and the n, s and m sizes, the PyTorch to ONNX to LiteRT int8 pipeline, and the Edge Impulse logo](docs/cover.png)

A GPU custom learning block that fine-tunes [LibreYOLO26](https://github.com/LibreYOLO/libreyolo26)
(libreyolo 1.10.0) for **detection, segmentation, pose, OBB or classification**, at size
**n, s or m**, from **COCO, Objects365, the task's own weights or random**. It exports to ONNX,
then to LiteRT **float32** and **int8**. A `learn_block` Studio extension picks the task, size
and weights, starts training, and shows what the run produced. It also uploads YOLO datasets
with their keypoints, polygons or rotated boxes, shows them, and tests pose models in the
browser.

```
block/       the learning block (Docker)
extension/   the Studio extension (static page + server.js)
```

## The block

### Two variants, one code base

Studio ties a learning block to one project type, so `scripts/push.sh` pushes the same code twice:

| Variant | `parameters` | Studio project | Tasks |
| --- | --- | --- | --- |
| `od` | `parameters.json` (`operatesOn: object_detection`, `objectDetectionLastLayer: yolov11`) | Object detection | det, seg, pose, obb |
| `cls` | `parameters-cls.json` (`operatesOn: image`) | Image classification | cls |

```bash
cd block
./scripts/push.sh          # both variants (asks edge-impulse-blocks init the first time)
./scripts/push.sh od       # or one
```

The organization block ID of each variant is kept in `.ei-block-config-od` /
`.ei-block-config-cls`, so later pushes update the same blocks. Edge Impulse builds the
image remotely.

### Parameters

| Parameter | Values | Notes |
| --- | --- | --- |
| `task` | det / seg / pose / obb (od), cls (cls) | |
| `model-size` | n / s / m | |
| `weights` | `task` (the task's own: COCO; pose: COCO keypoints; OBB: DOTA; cls: ImageNet), `coco`, `obj365`, `none` | The detectors give the backbone (and the box head, for the box tasks) to every task. The cls **s** model has a narrower backbone than the s detector, so it starts from ImageNet or from random weights only. |
| `epochs`, `batch-size`, `learning-rate` (0 = libreyolo's default), `patience`, `hflip` | | Training stops before Studio's time limit and keeps the best epoch. |
| `int8`, `calib-samples` | | |

Every checkpoint is Apache-2.0. All 18 of them are downloaded into the image at build time
(`scripts/fetch_weights.py`), because training has no network access.

### Output

| Where | What |
| --- | --- |
| `model.tflite` | float32. OD tasks: `[1, 4 + C, N]`, normalized cxcywh + class scores, the `yolov11` layout Studio decodes. cls: class probabilities. |
| `model_quantized_int8_io.tflite` | int8 in and out, builtin ops only |
| `/home/custom_data` | `manifest.json` (version 1), `metrics.json` (per-epoch history), `conversion.json` (LiteRT vs ONNX), `label_stats.json`, `model.onnx`, `model_full_<task>.onnx` |

The conversion runs ONNX → onnxsim → onnx2tf (`tf_converter` backend) for float32, then one
`TFLiteConverter` int8 pass with training images as calibration data. onnx2tf, TensorFlow and
onnxsim live in their own directory (`/opt/convert`), because they pin other numpy and onnx
versions than libreyolo. `train.py` runs `python -m ly26_ei.convert` as a separate process.

### int8

- The attention `BATCH_MATMUL`s stay in float. LiteRT's XNNPACK delegate miscomputes their
  int8 version (both operands are activations). The builtin kernels, which match the Edge
  Impulse SDK's arithmetic, are fine. The cost is small: they run at stride 32.
- The box decode after the last convolutions also stays in float. In int8 it loses too much,
  because coordinates, distances and scores share one scale per tensor. Keeping it in float
  raised the int8 F1 against ONNX from 0.77 to 0.88 (det), from 0.42 to 0.89 (pose) and from
  0.23 to 0.67 (OBB) on the test models.
- Every run compares both LiteRT models with ONNX on up to 30 validation images. It reports
  max abs diff, detection F1 (or top-1 agreement for cls) and top-20 overlap, on the builtin
  kernels and on XNNPACK. The log warns below an F1 of 0.6 or a top-1 of 0.8. If that
  happens, deploy the float32 model or calibrate on more images.

### Segmentation, pose and OBB labels

Studio passes only axis-aligned boxes to a learning block, and training has no network
access. So polygons, keypoints and rotated boxes are **built into the block**:

```bash
export EI_PROJECT_API_KEY=ei_...                          # project key with write access
python3 scripts/upload_yolo_dataset.py data.yaml --task seg   # YOLO dataset -> project
python3 scripts/export_labels.py                          # project -> labels/ly26_labels.jsonl
./scripts/push.sh od                                      # rebuild with the labels
```

- `upload_yolo_dataset.py` takes a standard Ultralytics `data.yaml`. It uploads each image
  with its boxes (which Studio shows and trains on) and stores the shapes in the sample's
  `ly26_v1` metadata. train goes to the training set; val and test go to the testing set.
  It needs Pillow and PyYAML.
- `export_labels.py` (standard library only) writes every `ly26_v1` document to the block.
  It also exports `obb_v1` documents from the OBB editor extension.
- At train time the block matches the labels to Studio's samples and reports the matches in
  `label_stats.json`. Boxes without a shape are handled per task:
  - seg drops the image, because a box would teach a rectangular mask;
  - pose keeps the box with every keypoint marked absent;
  - obb trains it as an upright box.
- **Re-export and re-push whenever the labels change.** The labels in the image are a
  snapshot.
- The extension's **Dataset** tab does the upload step in the browser, with the same
  `ly26_v1` documents (see below). `export_labels.py` and `push.sh` still run on your machine.

### What Studio deploys

For det, Studio's deployment is the whole model. **For seg, pose and OBB, Studio's
deployment, live classification and model testing use the boxes only**: Studio has no
output format for masks, keypoints or angles. The model trained on them, so the shared
backbone benefits from the extra supervision. The model with every output is
`model_full_<task>.onnx` in the custom data (the libreyolo export, read through
`readLearnBlockCustomDataFile`).

### Local run

```bash
cd block
pip install -r requirements_torch_2.13.0_cuda.txt --no-deps && pip install -r requirements.txt
pip install -r requirements_libreyolo.txt --no-deps   # --no-deps keeps pip from adding CUDA wheels
pip install --target /opt/convert -r requirements_convert.txt
python3 scripts/fetch_weights.py weights
# data/: X_split_train.npy, Y_split_train.npy (+ test) as Studio exports them,
# e.g. with `edge-impulse-blocks runner --download-data data/`
LY26_CONVERT_PYTHONPATH=/opt/convert python3 train.py --data-directory data --out-directory out \
    --weights-dir weights --custom-data out/custom_data --task det --model-size n --epochs 5
```

## The extension

`extension/index.html` is a single static page, styled with Argon/Bootstrap like Studio,
with no build step.

- **Model card.** It lists the LibreYOLO26 blocks this learning block can use (from
  `getKeras().transferLearningModels`) and has:
  - task buttons (tasks the project type can't use are disabled, with a reason);
  - size buttons and a weights select (detector weights are disabled for cls s);
  - every other block parameter, built from the block's own definitions.
- **Save and Save and train.** Both call `learn.setKeras` (visual mode, the organization
  block). Save and train then calls `jobs.trainKerasJob` and streams the job log.
- **Results**, read from the custom data:
  - the best metric, cycles completed, int8 agreement and training time;
  - a loss and metric chart per epoch;
  - the LiteRT vs ONNX table;
  - built-in label coverage and the file list;
  - a note when the results came from a different task, size or weights than the current settings.
- **Dataset tab.**
  - Choose the folder of a YOLO dataset (`data.yaml` with its `images/` and `labels/`
    folders). The tab finds `data.yaml`, lists the splits and guesses the task: pose when
    there is `kpt_shape`, otherwise from the label files.
  - Upload does what `upload_yolo_dataset.py` does: each image with its boxes through the
    Ingestion API, then its shapes in the `ly26_v1` metadata. train goes to the training set;
    val and test go to the test set. You can skip images Studio already has, and cap
    the number of images per split for a quick try.
  - It ends with the next steps: `export_labels.py`, `./scripts/push.sh od`, then train.
  - **Samples** shows each set with its shapes drawn from the `ly26_v1` metadata: keypoints
    and skeletons, polygons and rotated boxes. Samples without a document show their Studio
    boxes, dashed. Click a sample to see it large, with its objects listed.
- **Test tab (pose).**
  - It downloads `model_full_pose.onnx` from the custom data and runs it in the browser with
    onnxruntime-web (WebAssembly, float32).
  - It runs on the enabled test samples that have a `ly26_v1` document, fetched after the
    impulse's resize. The ground truth goes through the same resize.
  - It reports keypoint and box mAP50-95, mAP50 and mAP75. These are computed like the
    training log: COCO mAP over every detection above 0.001, with COCO's sigmas for 17
    keypoints. It also shows precision, recall and F1 at a confidence threshold you can
    change without running the model again, and the time per image.
  - Images are listed with the most mistakes first: ground truth green and dashed,
    detections in color.
  - **Try your own image** runs the model on a picture from your computer.
  - The detections, the mAP and the label parsing were checked against libreyolo's
    postprocessing, pycocotools and `upload_yolo_dataset.py`. onnxruntime-web gives the same
    detections as onnxruntime.
- **Limits.**
  - Testing is for pose models. The other tasks show their results on the Model tab only.
  - The deployed int8 `model.onnx` / LiteRT model gives boxes only, so the Test tab measures
    the float32 full model.
  - Ground truth comes only from `ly26_v1` documents, not from the Studio boxes.
  - Photos with an EXIF rotation can end up with their labels turned: browsers apply the
    rotation and Python's Pillow doesn't. Remove the rotation before uploading. YOLO datasets
    rarely have it.
  - Each sample's document is stored as one metadata value, so images with hundreds of
    detailed polygons make large values.

```bash
cd extension
./scripts/fetch-assets.sh     # Studio CSS, fonts, Chart.js 2, onnxruntime-web, js-yaml and the API bindings -> public/
node server.js                # http://localhost:8080, sends frame-ancestors for Studio
```

Deploy the folder (with `public/`) to any HTTPS host that can set headers. `_headers` covers
Cloudflare. Register it on the organization's **Extensions** page with:

| Field | Value |
| --- | --- |
| `navbarLocation` | `learn_block` |
| `authMethod` | `api_key_via_postmessage` |
| `requiredApiKeyRole` | `admin`, because it saves block settings, starts training and uploads data |

Inside Studio the key arrives by postMessage, checked against the parent frame and the
validated Studio origin. Opened on its own, the page asks for a project API key and keeps it
in memory only. In that case add `?impulseId=…&learnId=…` to the URL.

`extension/ly26.js` holds the logic that doesn't touch the page: dataset parsing, the resize
transforms, postprocessing and COCO evaluation. It runs in Node too, which is how it was
checked against the Python references.
