/*
 * LibreYOLO26 extension: the parts that don't touch the page, so node can test them.
 *
 * - YOLO datasets: data.yaml, label files, and the ly26_v1 documents the block reads
 *   (a port of block/scripts/upload_yolo_dataset.py);
 * - Studio's image resize, from original pixels to model input pixels;
 * - libreyolo's postprocess of the full ONNX export (detect and pose);
 * - COCO evaluation (pycocotools' COCOeval) for boxes and keypoints, the one behind the
 *   keypoints mAP in the training log.
 *
 * Exposes window.LY26 in the browser and module.exports in node.
 */
(function (root, factory) {
    if (typeof module === 'object' && module.exports) module.exports = factory();
    else root.LY26 = factory();
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    var IMAGE_EXT = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'];
    // train goes to the training set, val and test to the test set
    var CATEGORY = { train: 'training', val: 'testing', test: 'testing' };
    var COCO_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15];
    // COCO's 17 keypoints: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
    var COCO_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7],
        [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
    var COCO17_OKS_SIGMAS = [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062,
        0.107, 0.107, 0.087, 0.087, 0.089, 0.089];
    // libreyolo.postprocess.libreyolo26
    var QUALITY_WEIGHT = {
        segment: { n: 0.65, s: 0.65, m: 0.75, l: 0.65, xl: 0.65 },
        pose: { n: 0.8, s: 0.85, m: 0.85, l: 0.85, xl: 0.85 },
        obb: { n: 0.8, s: 0.8, m: 0.8, l: 0.8, xl: 0.8 },
    };
    var VAL_IOU = 0.7;  // NMS overlap of libreyolo's val()
    var VAL_CONF = 0.001;  // and its confidence threshold
    var MAX_DET = 300;
    var MAX_CANDIDATES = 10000;

    // ---- paths -----------------------------------------------------------------------

    function normPath(p) {
        var out = [];
        String(p).replace(/\\/g, '/').split('/').forEach(function (s) {
            if (s === '' || s === '.') return;
            if (s === '..') out.pop(); else out.push(s);
        });
        return out.join('/');
    }

    function join() {
        return normPath(Array.prototype.slice.call(arguments).filter(function (s) { return s; }).join('/'));
    }

    function dirname(p) {
        var i = p.lastIndexOf('/');
        return i === -1 ? '' : p.slice(0, i);
    }

    function basename(p) { return p.slice(p.lastIndexOf('/') + 1); }

    function extname(p) {
        var b = basename(p), i = b.lastIndexOf('.');
        return i <= 0 ? '' : b.slice(i).toLowerCase();
    }

    function isImage(p) { return IMAGE_EXT.indexOf(extname(p)) !== -1; }

    function isAbsolute(p) { return /^([a-zA-Z]:)?[\\/]/.test(String(p)); }

    // images/<...>/x.jpg -> labels/<...>/x.txt, at the last images/ folder
    function labelPath(img) {
        var parts = img.split('/');
        var i = parts.lastIndexOf('images');
        if (i !== -1) parts[i] = 'labels';
        var name = parts[parts.length - 1], dot = name.lastIndexOf('.');
        parts[parts.length - 1] = (dot > 0 ? name.slice(0, dot) : name) + '.txt';
        return parts.join('/');
    }

    // ---- dataset ---------------------------------------------------------------------

    /* data.yaml (already parsed) -> what the upload needs. */
    function readConfig(cfg) {
        if (!cfg || typeof cfg !== 'object') throw new Error('data.yaml is empty or not a mapping');
        var names = cfg.names || {};
        if (Array.isArray(names)) {
            names = names.map(String);
        } else if (typeof names === 'object') {
            names = Object.keys(names).sort(function (a, b) { return Number(a) - Number(b); })
                .map(function (k) { return String(names[k]); });
        } else {
            throw new Error('names in data.yaml must be a list or a mapping');
        }
        if (!names.length) throw new Error('data.yaml has no class names');
        var kpt = cfg.kpt_shape;
        if (kpt !== undefined && kpt !== null) {
            if (!Array.isArray(kpt) || kpt.length !== 2 || !(kpt[0] >= 1) || (kpt[1] !== 2 && kpt[1] !== 3)) {
                throw new Error('kpt_shape in data.yaml must be [keypoints, 2 or 3]');
            }
            kpt = [Number(kpt[0]), Number(kpt[1])];
        } else {
            kpt = null;
        }
        var flip = Array.isArray(cfg.flip_idx) ? cfg.flip_idx.map(Number) : null;
        if (flip && kpt && flip.length !== kpt[0]) flip = null;
        var splits = {};
        ['train', 'val', 'test'].forEach(function (s) {
            var e = cfg[s];
            if (e === undefined || e === null || e === '') return;
            splits[s] = (Array.isArray(e) ? e : [e]).map(String);
        });
        return { path: cfg.path === undefined || cfg.path === null ? '' : String(cfg.path),
            names: names, kpt_shape: kpt, flip_idx: flip, splits: splits };
    }

    /*
     * The images of one split. ``paths`` are every file of the chosen folder, relative to
     * it; ``yamlPath`` is data.yaml's. A browser can't follow an absolute ``path``, so an
     * entry is tried under ``path``, then next to data.yaml, then as the tail of any
     * folder that has images. ``readText(path)`` reads the image lists (.txt entries).
     */
    async function splitImages(conf, yamlPath, paths, split, readText) {
        var here = dirname(yamlPath);
        var root = conf.path && !isAbsolute(conf.path) ? join(here, conf.path) : here;
        var images = paths.filter(isImage).sort();
        var set = {};
        paths.forEach(function (p) { set[p] = true; });
        var out = [], missing = [];

        function under(dir) {
            var pre = dir ? dir + '/' : '';
            return images.filter(function (p) { return p.indexOf(pre) === 0; });
        }

        function byTail(entry) {
            var tail = normPath(entry.replace(/^([a-zA-Z]:)?[\\/]+/, '')).replace(/^(\.\.\/)+/, '');
            var segs = tail.split('/');
            // an absolute path keeps meaning only in its last folders (images/train)
            for (var n = Math.min(segs.length, isAbsolute(entry) ? 2 : segs.length); n >= 1; n--) {
                var t = '/' + segs.slice(segs.length - n).join('/') + '/';
                var found = images.filter(function (p) { return ('/' + p).indexOf(t) !== -1; });
                if (found.length) return found;
            }
            return [];
        }

        function resolveFile(entry, base) {
            var c = [isAbsolute(entry) ? '' : join(base, entry), join(root, entry), join(here, entry)];
            for (var i = 0; i < c.length; i++) if (c[i] && set[c[i]]) return c[i];
            var hits = byTail(entry).filter(function (p) {
                return ('/' + p).slice(-(basename(entry).length + 1)) === '/' + basename(entry);
            });
            return hits[0] || null;
        }

        for (var k = 0; k < (conf.splits[split] || []).length; k++) {
            var entry = conf.splits[split][k];
            if (extname(entry) === '.txt') {
                var list = isAbsolute(entry) ? null : [join(root, entry), join(here, entry)].filter(function (p) { return set[p]; })[0];
                if (!list) {
                    var t = byTail(entry);
                    list = paths.filter(function (p) { return basename(p) === basename(entry); })[0];
                    if (!list && !t.length) { missing.push(entry); continue; }
                }
                var lines = (await readText(list)).split(/\r?\n/).map(function (l) { return l.trim(); }).filter(Boolean);
                lines.forEach(function (l) {
                    var p = resolveFile(l, dirname(list));
                    if (p) out.push(p); else missing.push(l);
                });
                continue;
            }
            var dirs = isAbsolute(entry) ? [] : [join(root, entry), join(here, entry)];
            var found = [];
            for (var d = 0; d < dirs.length && !found.length; d++) {
                if (set[dirs[d]] && isImage(dirs[d])) found = [dirs[d]];
                else found = under(dirs[d]);
            }
            if (!found.length) found = byTail(entry);
            if (found.length) out = out.concat(found); else missing.push(entry);
        }
        var seen = {};
        out = out.filter(function (p) { return seen[p] ? false : (seen[p] = true); });
        return { images: out, missing: missing };
    }

    function r2(v) { return Math.round(v * 100) / 100; }

    /* YOLO label lines -> { boxes: Edge Impulse boxes, objs: ly26_v1 objects }. */
    function parseLabels(task, text, w, h, names, kptShape) {
        var boxes = [], objs = [];
        String(text || '').split(/\r?\n/).forEach(function (line, n) {
            var v = line.trim().split(/\s+/).filter(Boolean);
            if (!v.length) return;
            var where = 'line ' + (n + 1) + ': ';
            var c = Math.trunc(Number(v[0]));
            if (!(c >= 0 && c < names.length)) throw new Error(where + 'class ' + v[0] + ' outside 0..' + (names.length - 1));
            var label = names[c];
            var nums = v.slice(1).map(Number);
            if (nums.some(function (x) { return !isFinite(x); })) throw new Error(where + 'not a number');
            var x0, y0, x1, y1;
            if (task === 'det' || task === 'pose') {
                if (nums.length < 4) throw new Error(where + 'expected cx cy w h');
                var cx = nums[0], cy = nums[1], bw = nums[2], bh = nums[3];
                x0 = (cx - bw / 2) * w; y0 = (cy - bh / 2) * h; x1 = (cx + bw / 2) * w; y1 = (cy + bh / 2) * h;
                if (task === 'pose') {
                    var k = kptShape[0], d = kptShape[1];
                    var raw = nums.slice(4, 4 + k * d);
                    if (raw.length !== k * d) {
                        throw new Error(where + 'expected ' + (k * d) + ' keypoint values, got ' + (nums.length - 4));
                    }
                    var kpts = [];
                    for (var i = 0; i < k; i++) {
                        kpts.push([r2(raw[i * d] * w), r2(raw[i * d + 1] * h), d === 3 ? Math.trunc(raw[i * d + 2]) : 2]);
                    }
                    objs.push({ l: label, t: 'pose', box: [r2(x0), r2(y0), r2(x1), r2(y1)], kpts: kpts });
                }
            } else {
                var pts = [];
                for (var j = 0; j + 1 < nums.length; j += 2) pts.push([nums[j] * w, nums[j + 1] * h]);
                if (task === 'obb' && pts.length !== 4) throw new Error(where + 'an OBB label has 4 corners, got ' + pts.length);
                if (pts.length < 3) throw new Error(where + 'a polygon needs 3 points or more');
                var xs = pts.map(function (p) { return p[0]; }), ys = pts.map(function (p) { return p[1]; });
                x0 = Math.min.apply(null, xs); y0 = Math.min.apply(null, ys);
                x1 = Math.max.apply(null, xs); y1 = Math.max.apply(null, ys);
                objs.push({ l: label, t: task === 'obb' ? 'obb' : 'poly',
                    pts: pts.map(function (p) { return [r2(p[0]), r2(p[1])]; }) });
            }
            x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(w, x1); y1 = Math.min(h, y1);
            if (x1 - x0 >= 1 && y1 - y0 >= 1) {
                boxes.push({ label: label, x: Math.round(x0), y: Math.round(y0),
                    width: Math.round(x1 - x0), height: Math.round(y1 - y0) });
            }
        });
        return { boxes: boxes, objs: objs };
    }

    /* The ly26_v1 metadata value, or null when there is nothing beyond the boxes. */
    function makeDoc(w, h, objs, kptShape, flipIdx) {
        if (!objs.length) return null;
        var doc = { v: 1, img: [w, h], objs: objs };
        if (kptShape) doc.kpt_shape = kptShape.slice();
        if (flipIdx) doc.flip_idx = flipIdx.slice();
        return JSON.stringify(doc);
    }

    function boundingBoxesFile(filename, boxes) {
        var bb = {};
        bb[filename] = boxes;
        return JSON.stringify({ version: 1, type: 'bounding-box-labels', boundingBoxes: bb });
    }

    /* A ly26_v1 document (string or object) -> { img, objs, kpt_shape, flip_idx }; throws when malformed. */
    function parseDoc(d) {
        if (typeof d === 'string') d = JSON.parse(d);
        if (!d || typeof d !== 'object' || d.v !== 1) throw new Error('unsupported document version');
        var img = d.img;
        if (!Array.isArray(img) || img.length !== 2 || !(img[0] > 0) || !(img[1] > 0)) throw new Error("'img' must be [width, height]");
        var objs = (d.objs || []).map(function (o, i) {
            if (!o || typeof o.l !== 'string' || !o.l) throw new Error('objs[' + i + ']: missing label');
            if (o.t === 'pose') {
                var kp = (o.kpts || []).map(function (k) { return [Number(k[0]), Number(k[1]), k.length > 2 ? Number(k[2]) : 2]; });
                if (!Array.isArray(o.box) || o.box.length !== 4) throw new Error('objs[' + i + ']: bad box');
                return { l: o.l, t: 'pose', box: o.box.map(Number), kpts: kp };
            }
            if (o.t === 'poly' || o.t === 'obb') {
                if (!Array.isArray(o.pts) || o.pts.length < 3) throw new Error('objs[' + i + ']: bad pts');
                return { l: o.l, t: o.t, pts: o.pts.map(function (p) { return [Number(p[0]), Number(p[1])]; }) };
            }
            if (o.t === 'circle') {
                var c = (o.c || []).map(Number), pts = [];
                for (var a = 0; a < 32; a++) pts.push([c[0] + c[2] * Math.cos(a * Math.PI / 16), c[1] + c[2] * Math.sin(a * Math.PI / 16)]);
                return { l: o.l, t: 'circle', pts: pts };
            }
            throw new Error('objs[' + i + ']: unknown type ' + o.t);
        });
        return { img: [Number(img[0]), Number(img[1])], objs: objs, kpt_shape: d.kpt_shape || null, flip_idx: d.flip_idx || null };
    }

    // ---- Studio's resize ---------------------------------------------------------------

    function anchorOf(anchor) {
        var a = String(anchor || 'middle-center');
        return [/left/.test(a) ? 0 : /right/.test(a) ? 1 : 0.5, /top/.test(a) ? 0 : /bottom/.test(a) ? 1 : 0.5];
    }

    /*
     * Original pixels -> input pixels for the image input block: squash; fit-short scales
     * the shorter side to fit and crops; fit-long scales the longer side and pads; crop
     * cuts the input size out of the unscaled image. Crops follow cropAnchor.
     */
    function resizeTransform(mode, W, H, w, h, anchor) {
        var an = anchorOf(anchor);
        if (mode === 'fit-short' || mode === 'fit-long') {
            var s = mode === 'fit-short' ? Math.max(w / W, h / H) : Math.min(w / W, h / H);
            var ax = mode === 'fit-short' ? an[0] : 0.5, ay = mode === 'fit-short' ? an[1] : 0.5;
            return { sx: s, sy: s, ox: (w - W * s) * ax, oy: (h - H * s) * ay };
        }
        if (mode === 'crop') return { sx: 1, sy: 1, ox: (w - W) * an[0], oy: (h - H) * an[1] };
        return { sx: w / W, sy: h / H, ox: 0, oy: 0 };
    }

    function applyT(t, x, y) { return [x * t.sx + t.ox, y * t.sy + t.oy]; }

    /*
     * Ground truth of one test image in input pixels, from its ly26_v1 document: pose
     * objects with their keypoints, the way the block builds its training labels
     * (keypoints outside the image are marked absent).
     */
    function groundTruth(doc, t, w, h, classes) {
        var out = [];
        doc.objs.forEach(function (o) {
            if (o.t !== 'pose') return;
            var cls = classes.indexOf(o.l);
            if (cls === -1) return;
            var a = applyT(t, o.box[0], o.box[1]), b = applyT(t, o.box[2], o.box[3]);
            var box = [clamp(Math.min(a[0], b[0]), 0, w), clamp(Math.min(a[1], b[1]), 0, h),
                clamp(Math.max(a[0], b[0]), 0, w), clamp(Math.max(a[1], b[1]), 0, h)];
            if (box[2] - box[0] < 1 || box[3] - box[1] < 1) return;
            var kpts = o.kpts.map(function (k) {
                var p = applyT(t, k[0], k[1]);
                var v = k[2] > 0 && p[0] >= 0 && p[0] <= w && p[1] >= 0 && p[1] <= h ? k[2] : 0;
                return v ? [p[0], p[1], v] : [0, 0, 0];
            });
            out.push({ cls: cls, box: box, kpts: kpts });
        });
        return out;
    }

    // ---- postprocess -------------------------------------------------------------------

    function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

    function iouXyxy(a, b) {
        var iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
        var ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
        if (iw <= 0 || ih <= 0) return 0;
        var inter = iw * ih;
        var union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        return union > 0 ? inter / union : 0;
    }

    /*
     * libreyolo's postprocess of one image of the full ONNX export, in input pixels.
     * ``out``: { n, classes, boxes [n*4] xyxy, scores [n*C], keypoints? [n*K*3],
     * quality? [n], numKeypoints? }. Options: conf, iou, width, height, task, size, maxDet.
     * Returns [{ cls, score, rawScore, box, kpts? }], best first; ``rawScore`` is the class
     * score before the quality fusion. NMS goes by the raw score, so keeping the results with
     * rawScore > c and score > c gives the postprocess at conf c without running it again.
     */
    function postprocess(out, opt) {
        var conf = opt.conf, thr = opt.iou === undefined ? VAL_IOU : opt.iou;
        var W = opt.width, H = opt.height, C = out.classes, n = out.n;
        var cand = [];
        for (var i = 0; i < n; i++) {
            var b = out.boxes;
            var f = [clamp(b[i * 4], 0, W), clamp(b[i * 4 + 1], 0, H), clamp(b[i * 4 + 2], 0, W), clamp(b[i * 4 + 3], 0, H)];
            // boxes in the padding go first, so they never take the place of a real object
            if (!(f[2] > f[0] && f[3] > f[1]) || !f.every(isFinite)) continue;
            for (var c = 0; c < C; c++) {
                var s = out.scores[i * C + c];
                if (s > conf) cand.push({ i: i, cls: c, score: s, rawScore: s, raw: [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]], box: f });
            }
        }
        cand.sort(function (a, b) { return b.score - a.score; });
        if (cand.length > MAX_CANDIDATES) cand.length = MAX_CANDIDATES;
        var keep = [];
        for (var j = 0; j < cand.length && keep.length < (opt.maxDet || MAX_DET); j++) {
            var d = cand[j], ok = true;
            for (var k = 0; k < keep.length && ok; k++) {
                if (keep[k].cls === d.cls && iouXyxy(keep[k].raw, d.raw) > thr) ok = false;
            }
            if (ok) keep.push(d);
        }
        var weight = out.quality && QUALITY_WEIGHT[opt.task] ? QUALITY_WEIGHT[opt.task][opt.size] : undefined;
        if (weight !== undefined) {
            keep.forEach(function (d) {
                d.score = Math.pow(clamp(d.score, 1e-7, 1), 1 - weight) * Math.pow(clamp(out.quality[d.i], 1e-7, 1), weight);
            });
            keep.sort(function (a, b) { return b.score - a.score; });
            keep = keep.filter(function (d) { return d.score > conf; });
        }
        var K = out.keypoints ? out.numKeypoints : 0;
        return keep.map(function (d) {
            var r = { cls: d.cls, score: d.score, rawScore: d.rawScore, box: d.box };
            if (K) {
                r.kpts = [];
                for (var q = 0; q < K; q++) {
                    var o = (d.i * K + q) * 3;
                    r.kpts.push([clamp(out.keypoints[o], 0, W), clamp(out.keypoints[o + 1], 0, H), out.keypoints[o + 2]]);
                }
            }
            return r;
        });
    }

    /* onnxruntime-web outputs of a batch of one -> the ``out`` of postprocess(). */
    function fromOrt(results) {
        var boxes = results.boxes, scores = results.scores;
        if (!boxes || !scores) throw new Error('the model has no boxes and scores outputs');
        var n = boxes.dims[1];
        var out = { n: n, classes: scores.dims[2], boxes: boxes.data, scores: scores.data };
        if (results.keypoints) {
            if (results.keypoints.dims[3] !== 3) throw new Error('keypoints output is not [x, y, visibility]');
            out.keypoints = results.keypoints.data;
            out.numKeypoints = results.keypoints.dims[2];
        }
        if (results.quality) out.quality = results.quality.data;
        return out;
    }

    /* ImageData (RGBA) -> Float32 [1, 3, H, W], RGB in 0..1. */
    function toChw(imageData) {
        var w = imageData.width, h = imageData.height, px = imageData.data, plane = w * h;
        var out = new Float32Array(3 * plane);
        for (var i = 0; i < plane; i++) {
            out[i] = px[i * 4] / 255;
            out[plane + i] = px[i * 4 + 1] / 255;
            out[2 * plane + i] = px[i * 4 + 2] / 255;
        }
        return out;
    }

    // ---- COCO evaluation (pycocotools' COCOeval) ----------------------------------------

    var IOU_THRS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
    var EPS = 2.220446049250313e-16;  // np.spacing(1)

    function oksSigmas(k) {
        if (k === 17) return COCO17_OKS_SIGMAS.slice();
        var s = [];
        for (var i = 0; i < k; i++) s.push(1 / k);
        return s;
    }

    /* COCOeval.computeOks for one detection and one ground truth. */
    function oks(gt, dt, sigmas) {
        var g = gt.kpts, d = dt.kpts;
        var bb = [gt.box[0], gt.box[1], gt.box[2] - gt.box[0], gt.box[3] - gt.box[1]];
        var area = bb[2] * bb[3];
        var x0 = bb[0] - bb[2], x1 = bb[0] + bb[2] * 2, y0 = bb[1] - bb[3], y1 = bb[1] + bb[3] * 2;
        var visible = g.filter(function (k) { return k[2] > 0; }).length;
        var sum = 0, cnt = 0;
        for (var i = 0; i < g.length; i++) {
            if (visible > 0 && !(g[i][2] > 0)) continue;
            var dx, dy;
            if (visible > 0) {
                dx = d[i][0] - g[i][0]; dy = d[i][1] - g[i][1];
            } else {
                dx = Math.max(0, x0 - d[i][0]) + Math.max(0, d[i][0] - x1);
                dy = Math.max(0, y0 - d[i][1]) + Math.max(0, d[i][1] - y1);
            }
            var vars = Math.pow(sigmas[i] * 2, 2);
            sum += Math.exp(-((dx * dx + dy * dy) / vars / (area + EPS) / 2));
            cnt++;
        }
        return cnt ? sum / cnt : 0;
    }

    /*
     * COCO AP over images [{ gt: [{cls, box, kpts?}], dt: [{cls, score, box, kpts?}] }].
     * kind 'bbox' (maxDets 100) or 'keypoints' (maxDets 20; ground truth without a visible
     * keypoint is ignored). Area range "all", every category. Returns
     * { map, map50, map75, perClass: {cls: ap} } (-1 where there is no ground truth).
     */
    function cocoEval(images, kind, opt) {
        opt = opt || {};
        var maxDet = kind === 'keypoints' ? 20 : 100;
        var sigmas = opt.sigmas;
        var T = IOU_THRS.length;
        var perCat = {};  // cls -> { scores, matched[t], ignored[t], npig }

        images.forEach(function (im) {
            var cats = {};
            im.gt.forEach(function (g) { cats[g.cls] = true; });
            im.dt.forEach(function (d) { cats[d.cls] = true; });
            Object.keys(cats).forEach(function (key) {
                var c = Number(key);
                var gts = im.gt.filter(function (g) { return g.cls === c; }).map(function (g) {
                    var ig = kind === 'keypoints' && !g.kpts.some(function (k) { return k[2] > 0; });
                    return { g: g, ignore: ig };
                });
                // non-ignored ground truth first, stable
                gts = gts.filter(function (x) { return !x.ignore; }).concat(gts.filter(function (x) { return x.ignore; }));
                var dts = im.dt.filter(function (d) { return d.cls === c; }).slice()
                    .sort(function (a, b) { return b.score - a.score; }).slice(0, maxDet);
                var ious = dts.map(function (d) {
                    return gts.map(function (x) { return kind === 'keypoints' ? oks(x.g, d, sigmas) : iouXyxy(x.g.box, d.box); });
                });
                var acc = perCat[c] || (perCat[c] = { scores: [], matched: IOU_THRS.map(function () { return []; }),
                    ignored: IOU_THRS.map(function () { return []; }), npig: 0 });
                acc.npig += gts.filter(function (x) { return !x.ignore; }).length;
                for (var t = 0; t < T; t++) {
                    var gtm = gts.map(function () { return false; });
                    for (var di = 0; di < dts.length; di++) {
                        var best = Math.min(IOU_THRS[t], 1 - 1e-10), m = -1;
                        for (var gi = 0; gi < gts.length; gi++) {
                            if (gtm[gi]) continue;
                            if (m > -1 && !gts[m].ignore && gts[gi].ignore) break;
                            if (ious[di][gi] < best) continue;
                            best = ious[di][gi]; m = gi;
                        }
                        if (m === -1) {
                            acc.matched[t].push(false); acc.ignored[t].push(false);
                        } else {
                            gtm[m] = true;
                            acc.matched[t].push(true); acc.ignored[t].push(gts[m].ignore);
                        }
                    }
                }
                dts.forEach(function (d) { acc.scores.push(d.score); });
            });
        });

        var R = 101, perClass = {}, all = [], at50 = [], at75 = [];
        Object.keys(perCat).forEach(function (key) {
            var acc = perCat[key];
            if (!acc.npig) { perClass[key] = -1; return; }
            var order = acc.scores.map(function (s, i) { return i; })
                .sort(function (a, b) { return acc.scores[b] - acc.scores[a] || a - b; });  // mergesort
            var apT = [];
            for (var t = 0; t < T; t++) {
                var tp = 0, fp = 0, rc = [], pr = [];
                order.forEach(function (i) {
                    if (acc.ignored[t][i]) return;  // pycocotools keeps them out of both counts
                    if (acc.matched[t][i]) tp++; else fp++;
                    rc.push(tp / acc.npig);
                    pr.push(tp / (tp + fp + EPS));
                });
                for (var p = pr.length - 1; p > 0; p--) if (pr[p] > pr[p - 1]) pr[p - 1] = pr[p];
                var q = 0;
                for (var r = 0, pi = 0; r < R; r++) {
                    var thr = r === 100 ? 1 : r * 0.01;  // np.linspace(0, 1, 101)
                    while (pi < rc.length && rc[pi] < thr) pi++;
                    if (pi < rc.length) q += pr[pi];
                }
                apT.push(q / R);
            }
            perClass[key] = apT.reduce(function (a, b) { return a + b; }, 0) / T;
            all.push(perClass[key]); at50.push(apT[0]); at75.push(apT[5]);
        });
        function mean(a) { return a.length ? a.reduce(function (x, y) { return x + y; }, 0) / a.length : -1; }
        return { map: mean(all), map50: mean(at50), map75: mean(at75), perClass: perClass };
    }

    /*
     * Precision, recall and F1 at one confidence: detections at or above ``conf`` matched
     * one to one, best score first, at IoU (or OKS) 0.5 with ground truth of their class.
     */
    function matchAt(gt, dt, conf, kind, sigmas) {
        var ds = dt.filter(function (d) { return d.score >= conf; }).sort(function (a, b) { return b.score - a.score; });
        var gts = kind === 'keypoints' ? gt.filter(function (g) { return g.kpts.some(function (k) { return k[2] > 0; }); }) : gt;
        var used = gts.map(function () { return false; }), tp = 0, quality = [];
        ds.forEach(function (d) {
            var best = 0.5, m = -1;
            gts.forEach(function (g, i) {
                if (used[i] || g.cls !== d.cls) return;
                var v = kind === 'keypoints' ? oks(g, d, sigmas) : iouXyxy(g.box, d.box);
                if (v >= best) { best = v; m = i; }
            });
            if (m !== -1) { used[m] = true; tp++; quality.push(best); }
        });
        return { tp: tp, fp: ds.length - tp, fn: gts.length - tp, gt: gts.length, dt: ds.length, quality: quality };
    }

    function prf(c) {
        var p = c.tp + c.fp ? c.tp / (c.tp + c.fp) : null;
        var r = c.tp + c.fn ? c.tp / (c.tp + c.fn) : null;
        return { precision: p, recall: r, f1: p !== null && r !== null && p + r > 0 ? 2 * p * r / (p + r) : (p === null && r === null ? null : 0) };
    }

    return {
        IMAGE_EXT: IMAGE_EXT, CATEGORY: CATEGORY, COCO_FLIP_IDX: COCO_FLIP_IDX, COCO_SKELETON: COCO_SKELETON,
        QUALITY_WEIGHT: QUALITY_WEIGHT, VAL_IOU: VAL_IOU, VAL_CONF: VAL_CONF,
        normPath: normPath, join: join, dirname: dirname, basename: basename, extname: extname, isImage: isImage,
        labelPath: labelPath, readConfig: readConfig, splitImages: splitImages, parseLabels: parseLabels,
        makeDoc: makeDoc, boundingBoxesFile: boundingBoxesFile, parseDoc: parseDoc,
        resizeTransform: resizeTransform, applyT: applyT, groundTruth: groundTruth,
        iouXyxy: iouXyxy, postprocess: postprocess, fromOrt: fromOrt, toChw: toChw,
        oksSigmas: oksSigmas, oks: oks, cocoEval: cocoEval, matchAt: matchAt, prf: prf,
    };
});
