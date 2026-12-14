"""DriverState inference service. A trained model is required; no weights are fabricated."""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from gating import GateConfig, decide, message_for, nearest_distance
from person_crop import CropConfig, crop_person, load_detector, to_model_input

ROOT = Path(__file__).resolve().parent

# Two model bundles are supported.
#   * models/effb0/  - EfficientNet-B0 + person crop + recalibrated gates, produced by
#                      training/train.py. Used automatically when present.
#   * models/*.tflite - the original MobileNetV2 ensemble. Used when no bundle exists,
#                      or when DRIVERSTATE_MODEL is set explicitly.
def _resolve_bundle(src: Path) -> Path:
    """Join *.partNN files into a temp folder.

    GitHub's browser upload caps file size, so large bundle files are committed as
    ordered parts (driverstate_effb0.tflite.part00, .part01, ...). Whole files are copied as-is.
    """
    if not src.is_dir() or not list(src.glob("*.part[0-9]*")):
        return src
    import shutil
    import tempfile
    dst = Path(tempfile.gettempdir()) / "driverstate_bundle"
    dst.mkdir(exist_ok=True)
    names = {p.name.rsplit(".part", 1)[0] for p in src.glob("*.part[0-9]*")}
    for f in src.iterdir():
        if f.is_file() and ".part" not in f.name:
            shutil.copy2(f, dst / f.name)
    for name in names:
        parts = sorted(src.glob(name + ".part[0-9]*"), key=lambda p: int(p.name.rsplit(".part", 1)[1]))
        tmp = dst / f"{name}.{os.getpid()}.tmp"
        with open(tmp, "wb") as out:
            for p in parts:
                out.write(p.read_bytes())
        os.replace(tmp, dst / name)
    return dst

BUNDLE_DIR = _resolve_bundle(Path(os.getenv("DRIVERSTATE_BUNDLE", ROOT / "models/effb0")))
USING_BUNDLE = (
    "DRIVERSTATE_MODEL" not in os.environ
    and (BUNDLE_DIR / "driverstate_effb0.tflite").is_file()
    and (BUNDLE_DIR / "rejection_thresholds.json").is_file()
)
if USING_BUNDLE:
    MODEL_PATH = BUNDLE_DIR / "driverstate_effb0.tflite"
    ENSEMBLE_MODEL_PATH = None
    THRESHOLDS_PATH = BUNDLE_DIR / "rejection_thresholds.json"
    REFERENCE_PATH = BUNDLE_DIR / "reference_embeddings.npy"
else:
    MODEL_PATH = Path(os.getenv("DRIVERSTATE_MODEL", ROOT / "models/driverstate_cnn.tflite"))
    ENSEMBLE_MODEL_PATH = Path(os.getenv("DRIVERSTATE_AUX_MODEL", ROOT / "models/driverstate_aux_160.tflite"))
    THRESHOLDS_PATH = Path(os.getenv("DRIVERSTATE_THRESHOLDS", ROOT / "models/rejection_thresholds.json"))
    REFERENCE_PATH = Path(os.getenv("DRIVERSTATE_REFERENCE_EMBEDDINGS", ROOT / "models/driverstate_reference_embeddings.npy"))
IMG_SIZE = int(os.getenv("DRIVERSTATE_IMAGE_SIZE", "96"))
MAX_BYTES = 8 * 1024 * 1024
MIN_SIDE = 96
MIN_LAPLACIAN_VARIANCE = 12.0
MAX_NORMALIZED_EDGE_ENERGY = 0.35
try:
    _threshold_settings = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
except FileNotFoundError:
    _threshold_settings = {}
GATES = GateConfig.from_dict(_threshold_settings)
if "DRIVERSTATE_CONFIDENCE_THRESHOLD" in os.environ:
    GATES.confidence_threshold = float(os.environ["DRIVERSTATE_CONFIDENCE_THRESHOLD"])
if "DRIVERSTATE_MARGIN_THRESHOLD" in os.environ:
    GATES.margin_threshold = float(os.environ["DRIVERSTATE_MARGIN_THRESHOLD"])
CROP = CropConfig.from_dict(_threshold_settings.get("person_crop"))
ImageFile.LOAD_TRUNCATED_IMAGES = False
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
CLASSES = json.loads((ROOT / "models/class_names.json").read_text(encoding="utf-8"))
_model = None
_ensemble_model = None
_reference_embeddings = None
_detector = None
_model_lock = threading.Lock()


def load_models():
    global _model, _ensemble_model, _reference_embeddings, _detector
    if _model is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError("The trained activity inference model is not installed yet.")
        from ai_edge_litert.interpreter import Interpreter
        _model = Interpreter(model_path=str(MODEL_PATH), num_threads=1)
        _model.allocate_tensors()
    ensemble_weight = float(_threshold_settings.get("ensemble_weight_160", 0.0))
    if ensemble_weight > 0 and _ensemble_model is None:
        if ENSEMBLE_MODEL_PATH is None or not ENSEMBLE_MODEL_PATH.is_file():
            raise RuntimeError("The second calibrated activity model is missing.")
        from ai_edge_litert.interpreter import Interpreter
        _ensemble_model = Interpreter(model_path=str(ENSEMBLE_MODEL_PATH), num_threads=1)
        _ensemble_model.allocate_tensors()
    if _reference_embeddings is None:
        if not REFERENCE_PATH.is_file():
            raise RuntimeError("The image qualification reference bank is not installed yet.")
        _reference_embeddings = np.load(REFERENCE_PATH, mmap_mode="r").astype(np.float32)
    if CROP.enabled and _detector is None:
        _detector = load_detector(THRESHOLDS_PATH.parent, CROP)
    return _model


def decode_and_check(data):
    if not data:
        raise ValueError("Choose an image to analyse.")
    if len(data) > MAX_BYTES:
        raise ValueError("Image is too large (maximum 8 MB).")
    try:
        im = Image.open(io.BytesIO(data))
        if im.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Use a JPEG, PNG, or WebP image.")
        im.verify()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("This file is not a readable image. Try a JPEG or PNG.")
    if min(im.size) < MIN_SIDE:
        raise ValueError("Unclear image: it is too small to analyse. Upload a larger driver photo.")
    # Variance of a discrete Laplacian estimates blur; deliberately treated as a
    # coarse quality guard, not a universal image-quality measure.
    gray = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    if float(lap.var()) < MIN_LAPLACIAN_VARIANCE:
        raise ValueError("Unclear image: it looks severely blurred. Upload a sharper driver photo.")
    contrast = max(float(gray.std()), 1e-6)
    edge_energy = max(float(np.abs(np.diff(gray, axis=0)).mean()), float(np.abs(np.diff(gray, axis=1)).mean())) / contrast
    if edge_energy > MAX_NORMALIZED_EDGE_ENERGY:
        raise ValueError("Unclear image: it looks like noise or a heavily corrupted photo.")
    return im


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is too large (maximum 8 MB)."), 413


@app.post("/api/analyse")
def analyse():
    try:
        if "image" not in request.files:
            raise ValueError("Choose an image to analyse.")
        uploaded = request.files["image"]
        if not uploaded.filename:
            raise ValueError("Choose an image to analyse.")
        im = decode_and_check(uploaded.read())
        model = load_models()
        input_detail = model.get_input_details()[0]
        output_detail = model.get_output_details()[0]
        input_shape = input_detail["shape"]
        model_size = int(input_shape[1])
        if input_shape[1] != input_shape[2]:
            raise RuntimeError("The activity model must use square image inputs.")
        # The exported model embeds its own preprocessing, so the LiteRT input
        # must remain in the original 0..255 pixel range.
        crop = None
        if CROP.enabled:
            # Same crop as training: the largest confident person, or the full frame.
            with _model_lock:
                crop = crop_person(im, _detector, CROP)
        model_im = crop.image if crop is not None else im
        x = to_model_input(model_im, model_size)
        with _model_lock:
            model.set_tensor(input_detail["index"], x[None, ...].astype(input_detail["dtype"]))
            model.invoke()
            outputs = model.get_output_details()
            probs_detail = next((d for d in outputs if "prob" in d["name"].lower() or d["shape"][-1] == len(CLASSES)), outputs[0])
            embedding_detail = next((d for d in outputs if d["index"] != probs_detail["index"]), None)
            probs = np.asarray(model.get_tensor(probs_detail["index"])).reshape(-1)
            embedding = None if embedding_detail is None else np.asarray(model.get_tensor(embedding_detail["index"])).reshape(-1)
            ensemble_weight = float(_threshold_settings.get("ensemble_weight_160", 0.0))
            if ensemble_weight > 0:
                aux_input = _ensemble_model.get_input_details()[0]
                aux_output = next((d for d in _ensemble_model.get_output_details() if d["shape"][-1] == len(CLASSES)), None)
                if aux_output is None:
                    raise RuntimeError("The second activity model has an invalid output shape.")
                aux_size = int(aux_input["shape"][1])
                if aux_input["shape"][1] != aux_input["shape"][2]:
                    raise RuntimeError("The second activity model must use square image inputs.")
                aux_image = to_model_input(model_im, aux_size)
                _ensemble_model.set_tensor(aux_input["index"], aux_image[None].astype(aux_input["dtype"]))
                _ensemble_model.invoke()
                aux_probs = np.asarray(_ensemble_model.get_tensor(aux_output["index"])).reshape(-1)
                if aux_probs.size != len(CLASSES) or not np.isfinite(aux_probs).all():
                    raise RuntimeError("The second activity model output is invalid.")
                probs = (1.0 - ensemble_weight) * probs + ensemble_weight * aux_probs
        if probs.size != len(CLASSES) or not np.isfinite(probs).all():
            raise RuntimeError("Model output does not match the 10 expected classes.")
        # Compare normalized features with reference embeddings from valid
        # training photos. This is a coarse out-of-distribution guard.
        if embedding is None:
            raise RuntimeError("The image qualification model is missing its feature output.")
        if _reference_embeddings.ndim != 2 or _reference_embeddings.shape[1] != embedding.size:
            raise RuntimeError("The image qualification reference bank is invalid.")
        distance = nearest_distance(_reference_embeddings, embedding)
        decision = decide(probs, distance, GATES)
        if not decision.accepted:
            return jsonify(error=message_for(decision, GATES)), 422
        key = f"c{decision.best}"
        payload = dict(prediction=CLASSES[key], class_id=key, confidence=decision.confidence,
                       probabilities=[{"class_id": f"c{i}", "activity": CLASSES[f"c{i}"], "probability": float(probs[i])} for i in range(10)])
        if crop is not None:
            payload["person_crop"] = {"person_found": crop.detected, "box": list(crop.box_px)}
        return jsonify(payload)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RequestEntityTooLarge:
        return jsonify(error="Image is too large (maximum 8 MB)."), 413
    except RuntimeError as e:
        return jsonify(error=str(e)), 503
    except Exception:
        app.logger.exception("Inference failed")
        return jsonify(error="Analysis failed unexpectedly. Please try another image."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
