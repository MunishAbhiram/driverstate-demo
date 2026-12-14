#!/usr/bin/env python3
"""Train DriverState for real-photo robustness (run this on Colab with a GPU).

    !git clone -b real-photo-robustness https://github.com/MunishAbhiram/driverstate-demo.git
    %cd driverstate-demo
    !pip install -q -r training/requirements-train.txt
    !python training/train.py --data_dir /content/data --out_dir /content/drive/MyDrive/driverstate_out

What it does, in order:
  1. Reads State Farm's driver_imgs_list.csv and splits WHOLE DRIVERS into train/val/test.
  2. Detects the person in every image once (TFLite detector) and caches the boxes.
  3. Trains the custom CNN baseline and/or pretrained EfficientNet-B0 on person crops with
     strong augmentation (no horizontal flips).
  4. Exports TFLite, then re-scores val/test (and optional real photos / non-driver images)
     through the SAME preprocessing code the Flask app uses.
  5. Recalibrates the rejection thresholds on those scores and writes a drop-in bundle
     (<out_dir>/effb0/bundle -> copy to models/effb0/ in the repo).

Nothing here reads the test split until the very end; thresholds are calibrated on validation
(plus optional real photos), never on test.
"""
from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import hashlib
import json
import platform
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

import calibration as cal  # noqa: E402
from augment import PRESETS, GPUAugment, build_dataset  # noqa: E402
from gating import nearest_distance  # noqa: E402
from person_crop import CropConfig, PersonDetector, _make_interpreter, crop_person, pick_person, to_model_input  # noqa: E402

# Classic COCO SSD-MobileNet (post-processed outputs: boxes, classes, scores, count). The MediaPipe
# EfficientDet/SSD files output raw anchors and do NOT work with person_crop.py.
DETECTOR_URL = "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NUM_CLASSES = 10
CLASS_NAMES = json.loads((ROOT / "models/class_names.json").read_text(encoding="utf-8"))
BUNDLE_MODEL_NAME = {"effb0": "driverstate_effb0.tflite", "cnn": "driverstate_cnn_baseline.tflite"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True, help="folder containing driver_imgs_list.csv and imgs/train/c0..c9")
    p.add_argument("--out_dir", default="driverstate_out")
    p.add_argument("--model", choices=["effb0", "cnn", "both"], default="both")
    p.add_argument("--aug", choices=["none", "light", "strong"], default="strong")
    p.add_argument("--no_crop", action="store_true", help="disable person cropping (ablation)")
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_ratios", type=float, nargs=3, default=(0.6, 0.2, 0.2), metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--effb0_size", type=int, default=224)
    p.add_argument("--cnn_size", type=int, default=96)
    p.add_argument("--epochs_head", type=int, default=4, help="EfficientNet stage 1: frozen backbone")
    p.add_argument("--epochs_finetune", type=int, default=16, help="EfficientNet stage 2: unfrozen, BN frozen")
    p.add_argument("--epochs_cnn", type=int, default=40)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_finetune", type=float, default=2e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    # person cropping
    p.add_argument("--no_gpu_aug", dest="gpu_aug", action="store_false", help="run the per-batch augmentation in tf.data on the CPU (slow on small machines)")
    p.add_argument("--detector_path", default=str(ROOT / "models/person_detector.tflite"))
    p.add_argument("--detector_url", default=DETECTOR_URL)
    p.add_argument("--person_class_id", type=int, default=None, help="default: auto-detect from State Farm images")
    p.add_argument("--crop_margin", type=float, default=0.20)
    p.add_argument("--min_detection_rate", type=float, default=0.50)
    # calibration
    p.add_argument("--real_dir", help="optional real driver photos: real_dir/c0 .. c9 (calibration + honest hold-out)")
    p.add_argument("--negatives_dir", help="optional non-driver images (any layout) used to calibrate rejection")
    p.add_argument("--real_holdout_frac", type=float, default=0.5, help="share of real/negative images kept out of calibration")
    p.add_argument("--target_precision", type=float, default=0.90)
    p.add_argument("--min_support", type=int, default=25)
    p.add_argument("--max_far", type=float, default=0.05, help="max share of negatives the distance gate may admit")
    p.add_argument("--bank_per_class", type=int, default=150)
    p.add_argument("--max_images_per_class", type=int, default=None, help="debug: subsample")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run for testing the code path")
    args = p.parse_args()
    if args.smoke:
        args.epochs_head = args.epochs_finetune = args.epochs_cnn = 1
        args.batch_size, args.bank_per_class, args.min_support = 8, 5, 3
    return args


# ---------------------------------------------------------------- data/splits
def load_manifest(data_dir: Path, max_per_class=None, seed=0):
    csv_path, root = data_dir / "driver_imgs_list.csv", data_dir / "imgs" / "train"
    if not csv_path.is_file() or not root.is_dir():
        raise SystemExit(f"Expected {csv_path} and {root}/c0..c9. See README 'Dataset' for the layout.")
    items, missing = [], 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            path = root / row["classname"] / row["img"]
            if not path.is_file():
                missing += 1
                continue
            items.append({"path": str(path), "rel": f"{row['classname']}/{row['img']}", "label": int(row["classname"][1:]), "subject": row["subject"]})
    if missing:
        raise SystemExit(f"{missing} images listed in the CSV are missing on disk.")
    if max_per_class:
        rng, kept = np.random.default_rng(seed), []
        for c in range(NUM_CLASSES):
            cls = [it for it in items if it["label"] == c]
            kept += [cls[i] for i in rng.permutation(len(cls))[:max_per_class]]
        items = kept
    return items


def make_splits(items, ratios, seed, out_dir: Path):
    path = out_dir / "splits.json"
    counts = collections.Counter(it["subject"] for it in items)
    if path.is_file():
        assignment = json.loads(path.read_text())["subject_to_split"]
        if set(assignment) != set(counts):
            raise SystemExit(f"{path} lists different drivers than the dataset; delete it to re-split.")
        log("reusing", path)
    else:
        assignment = cal.driver_split(dict(counts), ratios, seed)
        path.write_text(json.dumps({"seed": seed, "ratios": list(ratios), "subject_to_split": assignment}, indent=1))
    splits = {n: [it for it in items if assignment[it["subject"]] == n] for n in ("train", "val", "test")}
    drivers = {n: {it["subject"] for it in v} for n, v in splits.items()}
    assert not (drivers["train"] & drivers["val"]) and not (drivers["train"] & drivers["test"]) and not (drivers["val"] & drivers["test"]), "driver leakage between splits"
    for n, v in splits.items():
        log(f"{n}: {len(v)} images, {len(drivers[n])} drivers")
    return splits


# ------------------------------------------------------------ person detector
def ensure_detector(path: Path, url: str) -> Path:
    if path.is_file():
        try:  # an existing file is trusted only if it actually loads (guards against truncated downloads)
            _make_interpreter(path)
            return path
        except Exception as e:
            log(f"{path} is not a loadable TFLite model ({e!r:.80}); downloading a fresh copy")
    log("downloading person detector from", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if url.lower().endswith(".zip"):  # the default model ships as a zip containing detect.tflite
            import tempfile, zipfile
            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "detector.zip"
                urllib.request.urlretrieve(url, zpath)
                with zipfile.ZipFile(zpath) as z:
                    member = next(n for n in z.namelist() if n.endswith(".tflite"))
                    path.write_bytes(z.read(member))
        else:
            urllib.request.urlretrieve(url, path)
    except Exception as e:  # network/URL problems are common enough to deserve a clear message
        raise SystemExit(f"Could not download the person detector ({e}). Pass --detector_path to an existing "
                         "SSD-style TFLite detector, or run with --no_crop.")
    return path


def autodetect_person_class(detector: PersonDetector, items, n=60):
    """State Farm frames always contain a person, so the most common top-1 class is 'person'."""
    step = max(1, len(items) // n)
    votes = collections.Counter()
    for it in items[::step][:n]:
        _, classes, scores = detector.raw_detections(Image.open(it["path"]).convert("RGB"))
        if len(scores):
            votes[int(round(float(classes[int(np.argmax(scores))])))] += 1
    if not votes:
        raise SystemExit("The detector found nothing in the sample images; check the detector model.")
    cls, count = votes.most_common(1)[0]
    log(f"person class id = {cls} ({count}/{sum(votes.values())} top detections; votes: {dict(votes)})")
    if count / sum(votes.values()) < 0.6:
        log("WARNING: the top detection class is inconsistent - pass --person_class_id explicitly.")
    return cls


def compute_person_boxes(items, detector: PersonDetector, cfg: CropConfig, detector_path: Path, cache_path: Path):
    meta = {"cfg": {k: v for k, v in cfg.to_dict().items() if k in ("person_class_id", "min_score", "min_area_frac", "input_mean", "input_std")},
            "detector_sha1": hashlib.sha1(detector_path.read_bytes()).hexdigest()}
    cache = {}
    if cache_path.is_file():
        stored = json.loads(cache_path.read_text())
        if stored.get("meta") == meta:
            cache = stored["boxes"]
        else:
            log("detector settings changed; recomputing person boxes")
    todo = [it for it in items if it["rel"] not in cache]
    log(f"person boxes: {len(cache)} cached, {len(todo)} to compute")
    for i, it in enumerate(todo):
        im = Image.open(it["path"]).convert("RGB")
        box, score = pick_person(detector.detect_people(im), cfg)
        cache[it["rel"]] = {"box": list(box) if box else None, "score": score}
        if (i + 1) % 2000 == 0:
            log(f"  detected {i + 1}/{len(todo)}")
            cache_path.write_text(json.dumps({"meta": meta, "boxes": cache}))
    cache_path.write_text(json.dumps({"meta": meta, "boxes": cache}))
    return cache


def boxes_array(items, cache):
    out = np.zeros((len(items), 4), np.float32)
    for i, it in enumerate(items):
        entry = cache.get(it["rel"])
        out[i] = entry["box"] if entry and entry["box"] else (0, 0, 1, 1)
    return out


def detection_report(splits, cache):
    report = {}
    for name, items in splits.items():
        found = [bool(cache[it["rel"]]["box"]) for it in items]
        by_class = {f"c{c}": float(np.mean([f for f, it in zip(found, items) if it["label"] == c])) for c in range(NUM_CLASSES)}
        report[name] = {"person_found": float(np.mean(found)), "by_class": by_class}
    return report


# --------------------------------------------------------------------- models
def build_cnn(size):
    """Custom 4-block CNN baseline (rebuilt from the README description: 96x96, from scratch, 4 blocks)."""
    inp = keras.Input((size, size, 3), name="image")
    x = keras.layers.Rescaling(1 / 255.0)(inp)
    for i, width in enumerate((32, 64, 128, 256)):
        for j in range(2):
            x = keras.layers.Conv2D(width, 3, padding="same", use_bias=False, name=f"b{i}_conv{j}")(x)
            x = keras.layers.BatchNormalization(momentum=0.9, name=f"b{i}_bn{j}")(x)
            x = keras.layers.ReLU(name=f"b{i}_relu{j}")(x)
        x = keras.layers.MaxPooling2D(name=f"b{i}_pool")(x)
        x = keras.layers.Dropout(0.25, name=f"b{i}_drop")(x)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    emb = keras.layers.Dense(256, activation="relu", name="embedding")(x)
    probs = keras.layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(keras.layers.Dropout(0.4, name="head_drop")(emb))
    return keras.Model(inp, [probs, emb], name="driverstate_cnn"), None


def build_effb0(size, weights):
    inp = keras.Input((size, size, 3), name="image")  # 0..255; EfficientNet normalises internally
    backbone = keras.applications.EfficientNetB0(include_top=False, weights=None if weights == "none" else "imagenet", input_shape=(size, size, 3))
    # Pretrained: BatchNorm + stochastic depth stay in inference mode, also when fine-tuning.
    # From scratch (test runs only) the backbone must be allowed to train its BatchNorm.
    x = backbone(inp, training=False) if weights == "imagenet" else backbone(inp)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.3, name="drop_a")(x)
    emb = keras.layers.Dense(256, activation="relu", name="embedding")(x)
    probs = keras.layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(keras.layers.Dropout(0.3, name="drop_b")(emb))
    return keras.Model(inp, [probs, emb], name="driverstate_effb0"), backbone


def compile_for(full, lr, label_smoothing, aug_preset=None):
    # train on probs only; shares all layers/weights with `full`. The batch augmentation (if any) is the first
    # layer, so it runs on the GPU in training and is skipped by predict()/evaluate().
    x = GPUAugment(aug_preset, name="gpu_augment")(full.input) if aug_preset is not None else full.input
    model = keras.Model(full.input, full(x)[0])
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
        jit_compile=False,  # the batch augmentation uses ops XLA cannot compile
    )
    return model


def fit_model(kind, args, size, train_ds, val_ds, steps):
    keras.backend.clear_session()
    full, backbone = build_effb0(size, args.weights) if kind == "effb0" else build_cnn(size)
    gpu_preset = PRESETS[args.aug] if args.gpu_aug else None
    history = {}
    early = lambda p: keras.callbacks.EarlyStopping(monitor="val_loss", patience=p, restore_best_weights=True)
    if kind == "effb0":
        pretrained = args.weights == "imagenet"
        if pretrained:
            backbone.trainable = False
            stage1 = compile_for(full, args.lr_head, args.label_smoothing, gpu_preset)
            log(f"stage 1: head only ({sum(int(np.prod(w.shape)) for w in stage1.trainable_weights):,} trainable params)")
            history["head"] = stage1.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, verbose=2).history
        else:
            log("--weights none: training from scratch (no head-only stage, BatchNorm left trainable). For code testing only.")
        backbone.trainable = True
        for layer in backbone.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                if pretrained:
                    layer.trainable = False  # keep ImageNet statistics; small-batch BN updates hurt more than they help
                else:
                    layer.momentum = 0.9  # tiny test datasets have too few steps for the default 0.99 averages to settle
        schedule = keras.optimizers.schedules.CosineDecay(args.lr_finetune, decay_steps=max(1, args.epochs_finetune * steps), alpha=0.02)
        stage2 = compile_for(full, schedule, args.label_smoothing, gpu_preset)
        log(f"stage 2: fine-tune ({sum(int(np.prod(w.shape)) for w in stage2.trainable_weights):,} trainable params{', BN frozen' if pretrained else ''})")
        history["finetune"] = stage2.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune, callbacks=[early(4)], verbose=2).history
        model = stage2
    else:
        model = compile_for(full, 1e-3, args.label_smoothing, gpu_preset)
        cbs = [early(6), keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)]
        history["cnn"] = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_cnn, callbacks=cbs, verbose=2).history
    return full, model, history


def export_tflite(full, out_path: Path):
    def convert(converter):
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]  # fp16 weights; compute stays float32 on CPU
        return converter.convert()

    try:
        data = convert(tf.lite.TFLiteConverter.from_keras_model(full))
    except Exception as e:
        log("from_keras_model failed, retrying via SavedModel:", repr(e)[:200])
        saved = out_path.parent / "_saved_model"
        full.export(str(saved))
        data = convert(tf.lite.TFLiteConverter.from_saved_model(str(saved)))
        shutil.rmtree(saved, ignore_errors=True)
    out_path.write_bytes(data)
    log(f"exported {out_path.name}: {len(data) / 1e6:.1f} MB")


# ------------------------------------------------------------ deploy-path I/O
class TFLiteScorer:
    """Scores images with the exported TFLite model through the app's own preprocessing."""

    def __init__(self, tflite_path, crop_cfg: CropConfig, detector, box_cache):
        self.it = _make_interpreter(tflite_path, num_threads=2)
        inp = self.it.get_input_details()[0]
        self.size, self.in_idx, self.in_dtype = int(inp["shape"][1]), inp["index"], inp["dtype"]
        outs = self.it.get_output_details()
        self.p_idx = next(d for d in outs if d["shape"][-1] == NUM_CLASSES)["index"]
        self.e_idx = next(d for d in outs if d["shape"][-1] != NUM_CLASSES)["index"]
        self.cfg, self.detector, self.cache = crop_cfg, detector, box_cache

    def prepare(self, path, key):
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if self.cfg.enabled:
            entry = self.cache.get(key)
            if entry is None:
                box, score = pick_person(self.detector.detect_people(im), self.cfg)
                entry = self.cache[key] = {"box": list(box) if box else None, "score": score}
            im = crop_person(im, None, self.cfg, tuple(entry["box"]) if entry["box"] else None, entry["score"]).image
        return to_model_input(im, self.size)

    def invoke(self, x):
        self.it.set_tensor(self.in_idx, x[None].astype(self.in_dtype))
        self.it.invoke()
        return self.it.get_tensor(self.p_idx).reshape(-1).copy(), self.it.get_tensor(self.e_idx).reshape(-1).copy()

    def score(self, paths, keys, label=""):
        probs, embs = [], []
        for i, (p, k) in enumerate(zip(paths, keys)):
            pr, em = self.invoke(self.prepare(p, k))
            probs.append(pr)
            embs.append(em)
            if (i + 1) % 1000 == 0:
                log(f"  scored {i + 1}/{len(paths)} {label}")
        return np.array(probs), np.array(embs)


def build_bank(scorer, train_items, per_class, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(NUM_CLASSES):
        idx = [i for i, it in enumerate(train_items) if it["label"] == c]
        chosen += [train_items[i] for i in rng.permutation(idx)[:per_class]]
    _, emb = scorer.score([it["path"] for it in chosen], [it["rel"] for it in chosen], "(reference bank)")
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    return emb.astype(np.float16)


def distances(bank16, embs):
    bank = bank16.astype(np.float32)
    return np.array([nearest_distance(bank, e) for e in embs])


def list_images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def is_holdout(path: Path, frac: float) -> bool:
    return int(hashlib.md5(path.name.encode()).hexdigest(), 16) % 1000 < frac * 1000


def load_external(real_dir, negatives_dir, frac):
    """Return {'real_cal','real_hold','neg_cal','neg_hold'} -> (paths, labels|None)."""
    out = {}
    if real_dir:
        rows = [(p, c) for c in range(NUM_CLASSES) if (Path(real_dir) / f"c{c}").is_dir() for p in list_images(Path(real_dir) / f"c{c}")]
        for name, hold in (("real_cal", False), ("real_hold", True)):
            sel = [(p, c) for p, c in rows if is_holdout(p, frac) == hold]
            out[name] = ([p for p, _ in sel], np.array([c for _, c in sel]))
    if negatives_dir:
        rows = list_images(Path(negatives_dir))
        for name, hold in (("neg_cal", False), ("neg_hold", True)):
            out[name] = ([p for p in rows if is_holdout(p, frac) == hold], None)
    return out


# -------------------------------------------------------------------- one run
def plot_confusion(cm, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), [f"c{i}" for i in range(NUM_CLASSES)])
    ax.set_yticks(range(NUM_CLASSES), [f"c{i}" for i in range(NUM_CLASSES)])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_kind(kind, args, splits, crop_cfg, detector, detector_path, box_cache, external, out_root: Path):
    out = out_root / kind
    bundle = out / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    size = args.effb0_size if kind == "effb0" else args.cnn_size
    log(f"===== {kind}: {size}px, aug={args.aug}, crop={'on' if crop_cfg.enabled else 'off'} =====")

    def ds(items, train):
        return build_dataset([it["path"] for it in items], [it["label"] for it in items], boxes_array(items, box_cache),
                             size=size, batch=args.batch_size, train=train, aug=args.aug if train else "none",
                             eval_margin=crop_cfg.margin, seed=args.seed, gpu_aug=args.gpu_aug)

    tr, va, te = splits["train"], splits["val"], splits["test"]
    full, model, history = fit_model(kind, args, size, ds(tr, True), ds(va, False), len(tr) // args.batch_size)
    (out / "history.json").write_text(json.dumps({k: {m: [float(x) for x in v] for m, v in h.items()} for k, h in history.items()}))
    full.save_weights(str(out / "final.weights.h5"))

    y = {n: np.array([it["label"] for it in splits[n]]) for n in splits}
    keras_probs = {n: model.predict(ds(splits[n], False), verbose=0) for n in ("val", "test")}
    keras_metrics = {n: cal.classification_metrics(y[n], keras_probs[n].argmax(1)) for n in keras_probs}
    log(f"Keras path: val acc {keras_metrics['val']['accuracy']:.4f}, test acc {keras_metrics['test']['accuracy']:.4f}")

    tflite_path = bundle / BUNDLE_MODEL_NAME[kind]
    export_tflite(full, tflite_path)
    scorer = TFLiteScorer(tflite_path, crop_cfg, detector, box_cache)

    # TFLite vs Keras on identical inputs: catches conversion problems.
    probe = [(it["path"], it["rel"]) for it in va[:: max(1, len(va) // 24)][:24]]
    xs = np.stack([scorer.prepare(p, k) for p, k in probe])
    lite = np.stack([scorer.invoke(x)[0] for x in xs])
    parity = float(np.abs(lite - full.predict(xs, verbose=0)[0]).max())
    log(f"TFLite vs Keras max |dp| = {parity:.4f}")
    if parity > 0.05:
        log("WARNING: exported model disagrees with the Keras model; do not deploy before investigating.")

    bank = build_bank(scorer, tr, args.bank_per_class, args.seed)
    np.save(bundle / "reference_embeddings.npy", bank)

    def score_items(items, label):
        pr, em = scorer.score([it["path"] for it in items], [it["rel"] for it in items], label)
        return pr, distances(bank, em)

    sets = {}
    for n in ("val", "test"):
        pr, d = score_items(splits[n], n)
        sets[n] = cal.Scores(pr, d, y[n])
    for name, (paths, labels) in external.items():
        if not paths:
            continue
        pr, em = scorer.score(paths, ["ext/" + str(p) for p in paths], name)
        sets[name] = cal.Scores(pr, distances(bank, em), labels)

    deploy_metrics = {n: cal.classification_metrics(y[n], sets[n].probs.argmax(1)) for n in ("val", "test")}
    log(f"Deploy path (TFLite + app preprocessing): val acc {deploy_metrics['val']['accuracy']:.4f}, test acc {deploy_metrics['test']['accuracy']:.4f}")

    settings, cal_report = cal.calibrate_thresholds(
        sets["val"], sets.get("real_cal"), sets.get("neg_cal"), args.target_precision, args.min_support, args.max_far)
    gates = {n: cal.evaluate_gates(sets[n], settings) for n in sets}
    for n, g in gates.items():
        log(f"gates[{n}]: accepted {g['acceptance_rate']:.1%}" + (f", accepted accuracy {g['accepted_accuracy']:.1%}" if g.get("accepted_accuracy") is not None else ""))

    external_metrics = {n: cal.classification_metrics(sets[n].labels, sets[n].probs.argmax(1))
                        for n in ("real_cal", "real_hold") if n in sets and sets[n].labels is not None and len(sets[n])}
    test_subjects = np.array([it["subject"] for it in te])
    per_driver = {s: float((sets["test"].probs.argmax(1)[test_subjects == s] == y["test"][test_subjects == s]).mean()) for s in sorted(set(test_subjects))}
    plot_confusion(deploy_metrics["test"]["confusion_matrix"], out / "confusion_matrix_test.png")

    uses_crop = crop_cfg.enabled
    settings.update({
        "person_crop": dataclasses.replace(crop_cfg, enabled=uses_crop).to_dict(),
        "training": {"model": "efficientnet_b0" if kind == "effb0" else "custom_cnn", "img_size": size, "aug": args.aug,
                     "horizontal_flip": False, "split": "driver-wise", "seed": args.seed,
                     "weights": args.weights if kind == "effb0" else "none"},
        "calibration": cal_report,
        "heldout_test_accuracy": deploy_metrics["test"]["accuracy"],
        "heldout_test_macro_f1": deploy_metrics["test"]["macro_f1"],
        "heldout_test_acceptance_rate": gates["test"]["acceptance_rate"],
        "heldout_test_accepted_accuracy_after_abstention": gates["test"]["accepted_accuracy"],
        "invalid_image_false_acceptance": (
            gates["neg_hold"]["acceptance_rate"] if "neg_hold" in gates else "not measured: no --negatives_dir supplied"),
    })
    (bundle / "rejection_thresholds.json").write_text(json.dumps(settings, indent=2))
    if uses_crop:
        shutil.copy(detector_path, bundle / crop_cfg.detector_model)
    metrics = {"model": kind, "keras_path": keras_metrics, "deploy_path": deploy_metrics, "tflite_vs_keras_max_abs_diff": parity,
               "gates": gates, "external_deploy_path": external_metrics, "per_driver_test_accuracy": per_driver, "calibration": cal_report,
               "env": {"tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version()}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"{kind} done -> {out}")
    return metrics


def write_comparison(results, out_root: Path, args, detection):
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    lines = ["# Results (held-out drivers)", "",
             f"aug={args.aug}, crop={'off' if args.no_crop else 'on'}, seed={args.seed}. Everything is scored with the exported TFLite model "
             "and the app's own preprocessing; gated numbers use the recalibrated thresholds.", "",
             "| model | test acc | test macro-F1 | test accepted | test accuracy when accepted | real hold-out acc (all photos) | real accepted | real acc when accepted | non-driver accepted |",
             "|---|---|---|---|---|---|---|---|---|"]
    for kind, m in results.items():
        g, d = m["gates"], m["deploy_path"]
        rh, rm = g.get("real_hold"), m["external_deploy_path"].get("real_hold")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            kind, pct(d["test"]["accuracy"]), pct(d["test"]["macro_f1"]), pct(g["test"]["acceptance_rate"]), pct(g["test"]["accepted_accuracy"]),
            pct(rm["accuracy"]) if rm else "n/a", pct(rh["acceptance_rate"]) if rh else "n/a", pct(rh["accepted_accuracy"]) if rh else "n/a",
            pct(g["neg_hold"]["acceptance_rate"]) if "neg_hold" in g else "not measured"))
    cal_src = next(iter(results.values()))["calibration"]["calibration_source"]
    lines += ["", f"Calibration source: **{cal_src}**."]
    if cal_src == "statefarm_val_only":
        lines.append("State Farm validation alone cannot tell you how real photos or unrelated images are treated; "
                     "supply --real_dir and --negatives_dir and re-run before trusting the thresholds on real photos.")
    if detection:
        lines += ["", "Person detection rate: " + ", ".join(f"{n} {v['person_found']:.1%}" for n, v in detection.items())]
    (out_root / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(args.seed)
    log("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPUs:", [g.name for g in tf.config.list_physical_devices("GPU")] or "none (training will be slow)")

    items = load_manifest(Path(args.data_dir), args.max_images_per_class, args.seed)
    log(f"{len(items)} labelled images, {len({it['subject'] for it in items})} drivers")
    splits = make_splits(items, args.split_ratios, args.seed, out_root)

    crop_cfg = CropConfig(enabled=not args.no_crop, margin=args.crop_margin)
    detector, detector_path, box_cache, detection = None, None, {}, None
    if crop_cfg.enabled:
        detector_path = ensure_detector(Path(args.detector_path), args.detector_url)
        detector = PersonDetector(detector_path, crop_cfg, num_threads=2)
        cls = args.person_class_id if args.person_class_id is not None else autodetect_person_class(detector, items)
        crop_cfg = dataclasses.replace(crop_cfg, person_class_id=cls)
        detector.cfg = crop_cfg
        box_cache = compute_person_boxes(items, detector, crop_cfg, detector_path, out_root / "person_boxes.json")
        detection = detection_report(splits, box_cache)
        (out_root / "person_detection_report.json").write_text(json.dumps(detection, indent=2))
        rate = float(np.mean([bool(v["box"]) for v in box_cache.values()]))
        log(f"person found in {rate:.1%} of images; weakest class: {min(detection['train']['by_class'].items(), key=lambda kv: kv[1])}")
        if rate < args.min_detection_rate:
            raise SystemExit(f"Person detected in only {rate:.1%} of images (< {args.min_detection_rate:.0%}). The detector, its output "
                             "format or --person_class_id is probably wrong. Re-run with --no_crop to compare, or fix the detector.")

    external = load_external(args.real_dir, args.negatives_dir, args.real_holdout_frac)
    for name, (paths, _) in external.items():
        log(f"{name}: {len(paths)} images")
    if not external:
        log("NOTE: no --real_dir/--negatives_dir given; rejection thresholds will be calibrated on State Farm validation only.")

    kinds = ["cnn", "effb0"] if args.model == "both" else [args.model]
    results = {k: run_kind(k, args, splits, crop_cfg, detector, detector_path, box_cache, external, out_root) for k in kinds}
    write_comparison(results, out_root, args, detection)
    if "effb0" in results:
        log("Deploy: copy", out_root / "effb0" / "bundle", "to models/effb0/ in the repo, commit, redeploy.")


if __name__ == "__main__":
    main()
