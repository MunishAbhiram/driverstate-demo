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

ROOT = Path(__file__).resolve().parent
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
CONFIDENCE_THRESHOLD = float(os.getenv("DRIVERSTATE_CONFIDENCE_THRESHOLD", _threshold_settings.get("confidence_threshold", ".45")))
MARGIN_THRESHOLD = float(os.getenv("DRIVERSTATE_MARGIN_THRESHOLD", _threshold_settings.get("margin_threshold", ".08")))
EMBEDDING_DISTANCE_THRESHOLD = float(_threshold_settings.get("embedding_distance_threshold", 1.0))
PHONE_GROUP_RATIO = float(_threshold_settings.get("phone_group_ratio", 1.5))
CLASS_CONFIDENCE_THRESHOLDS = {
    int(key): float(value)
    for key, value in _threshold_settings.get("class_confidence_thresholds", {}).items()
}
SAFE_PASSENGER_OVERRIDE_THRESHOLD = float(
    _threshold_settings.get("safe_passenger_override_threshold", 0.30)
)
SAFE_PASSENGER_MAX_OTHER_ACTION = float(
    _threshold_settings.get("safe_passenger_max_other_action", 0.20)
)
ImageFile.LOAD_TRUNCATED_IMAGES = False
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
CLASSES = json.loads((ROOT / "models/class_names.json").read_text(encoding="utf-8"))
_model = None
_ensemble_model = None
_reference_embeddings = None
_model_lock = threading.Lock()


def load_models():
    global _model, _ensemble_model, _reference_embeddings
    if _model is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError("The trained activity inference model is not installed yet.")
        from ai_edge_litert.interpreter import Interpreter
        _model = Interpreter(model_path=str(MODEL_PATH), num_threads=1)
        _model.allocate_tensors()
    ensemble_weight = float(_threshold_settings.get("ensemble_weight_160", 0.0))
    if ensemble_weight > 0 and _ensemble_model is None:
        if not ENSEMBLE_MODEL_PATH.is_file():
            raise RuntimeError("The second calibrated activity model is missing.")
        from ai_edge_litert.interpreter import Interpreter
        _ensemble_model = Interpreter(model_path=str(ENSEMBLE_MODEL_PATH), num_threads=1)
        _ensemble_model.allocate_tensors()
    if _reference_embeddings is None:
        if not REFERENCE_PATH.is_file():
            raise RuntimeError("The image qualification reference bank is not installed yet.")
        _reference_embeddings = np.load(REFERENCE_PATH, mmap_mode="r").astype(np.float32)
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
        # MobileNetV2's preprocessing is embedded in the exported model, so the
        # LiteRT input must remain in the original 0..255 pixel range.
        x = np.asarray(im.resize((model_size, model_size), resample=Image.Resampling.BILINEAR), dtype=np.float32)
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
                aux_image = np.asarray(im.resize((aux_size, aux_size), resample=Image.Resampling.BILINEAR), dtype=np.float32)
                _ensemble_model.set_tensor(aux_input["index"], aux_image[None].astype(aux_input["dtype"]))
                _ensemble_model.invoke()
                aux_probs = np.asarray(_ensemble_model.get_tensor(aux_output["index"])).reshape(-1)
                if aux_probs.size != len(CLASSES) or not np.isfinite(aux_probs).all():
                    raise RuntimeError("The second activity model output is invalid.")
                probs = (1.0 - ensemble_weight) * probs + ensemble_weight * aux_probs
        if probs.size != len(CLASSES) or not np.isfinite(probs).all():
            raise RuntimeError("Model output does not match the 10 expected classes.")
        order = np.argsort(probs)
        best = int(order[-1]); confidence = float(probs[best]); margin = confidence - float(probs[order[-2]])
        # The two phone classes encode which hand holds the phone. If the
        # combined phone evidence clearly beats every other activity, choose
        # the stronger hand class and measure its margin against non-phone
        # activities. This avoids treating phone/drinking uncertainty as a
        # confident drinking prediction while preserving the 10-class output.
        phone_evidence = float(probs[2] + probs[4])
        strongest_non_phone = float(np.max(np.delete(probs, [2, 4])))
        if phone_evidence >= PHONE_GROUP_RATIO * strongest_non_phone:
            best = 2 if probs[2] >= probs[4] else 4
            confidence = float(probs[best])
            margin = confidence - strongest_non_phone
        # Stock photos of a driver smiling or speaking can be mistaken for
        # passenger conversation. Recover the safe-driving label only when the
        # model also gives it meaningful support and no other distraction class
        # has comparable evidence. This is intentionally narrow; it does not
        # lower the general confidence or rejection gates.
        safe_passenger_recovery = (
            best == 9
            and confidence < CLASS_CONFIDENCE_THRESHOLDS.get(9, 0.0)
            and float(probs[0]) >= SAFE_PASSENGER_OVERRIDE_THRESHOLD
            and float(np.max(probs[1:9])) < SAFE_PASSENGER_MAX_OTHER_ACTION
        )
        if safe_passenger_recovery:
            best = 0
            confidence = float(probs[0])
            competing = np.delete(probs, [0, 9])
            margin = confidence - float(np.max(competing))
        # Compare normalized CNN features with class prototypes learned only from
        # the supplied valid training photos. This is a coarse OOD guard.
        if embedding is None:
            raise RuntimeError("The image qualification model is missing its feature output.")
        embedding = embedding.astype(np.float32)
        embedding /= max(float(np.linalg.norm(embedding)), 1e-12)
        if _reference_embeddings.ndim != 2 or _reference_embeddings.shape[1] != embedding.size:
            raise RuntimeError("The image qualification reference bank is invalid.")
        nearest_distance = 1.0
        for start in range(0, len(_reference_embeddings), 2048):
            similarities = _reference_embeddings[start:start + 2048] @ embedding
            nearest_distance = min(nearest_distance, float(1.0 - np.max(similarities)))
        if nearest_distance > EMBEDDING_DISTANCE_THRESHOLD:
            return jsonify(error="Can't proceed: this doesn't look like a driver-in-vehicle image. Upload a clear driver photo."), 422
        if confidence < CONFIDENCE_THRESHOLD or margin < MARGIN_THRESHOLD:
            return jsonify(error="Unclear image: I can't identify the driver activity confidently. Try a clearer photo."), 422
        key = f"c{best}"
        if key in _threshold_settings.get("disabled_classes", []):
            reason = _threshold_settings.get("disabled_class_message", "The activity is not reliable enough to classify.")
            return jsonify(error=f"Can't proceed with this image. {reason}"), 422
        class_threshold = CLASS_CONFIDENCE_THRESHOLDS.get(best, 0.0)
        if not safe_passenger_recovery and confidence < class_threshold:
            return jsonify(error="Unclear image: the driving activity is too uncertain to label. Try a clearer photo."), 422
        return jsonify(prediction=CLASSES[key], class_id=key, confidence=confidence,
                       probabilities=[{"class_id": f"c{i}", "activity": CLASSES[f"c{i}"], "probability": float(probs[i])} for i in range(10)])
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
