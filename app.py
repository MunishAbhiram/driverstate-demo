"""DriverState inference service. A trained model is required; no weights are fabricated."""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageFile, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("DRIVERSTATE_MODEL", ROOT / "models/driverstate_cnn.tflite"))
THRESHOLDS_PATH = Path(os.getenv("DRIVERSTATE_THRESHOLDS", ROOT / "models/rejection_thresholds.json"))
IMG_SIZE = int(os.getenv("DRIVERSTATE_IMAGE_SIZE", "96"))
MAX_BYTES = 8 * 1024 * 1024
MIN_SIDE = 96
MIN_LAPLACIAN_VARIANCE = 12.0
try:
    _threshold_settings = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
except FileNotFoundError:
    _threshold_settings = {}
CONFIDENCE_THRESHOLD = float(os.getenv("DRIVERSTATE_CONFIDENCE_THRESHOLD", _threshold_settings.get("confidence_threshold", ".45")))
MARGIN_THRESHOLD = float(os.getenv("DRIVERSTATE_MARGIN_THRESHOLD", _threshold_settings.get("margin_threshold", ".08")))
ImageFile.LOAD_TRUNCATED_IMAGES = False
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
CLASSES = json.loads((ROOT / "models/class_names.json").read_text(encoding="utf-8"))
_model = None
_model_lock = threading.Lock()


def load_models():
    global _model
    if _model is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError("The trained activity inference model is not installed yet.")
        from ai_edge_litert.interpreter import Interpreter
        _model = Interpreter(model_path=str(MODEL_PATH), num_threads=1)
        _model.allocate_tensors()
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
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("This file is not a readable image. Try a JPEG or PNG.")
    if min(im.size) < MIN_SIDE:
        raise ValueError("Image is too small to analyse (each side must be at least 96 px).")
    # Variance of a discrete Laplacian estimates blur; deliberately treated as a
    # coarse quality guard, not a universal image-quality measure.
    gray = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    if float(lap.var()) < MIN_LAPLACIAN_VARIANCE:
        raise ValueError("The image looks severely blurred. Upload a sharper image.")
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
        x = np.asarray(im.resize((model_size, model_size)), dtype=np.float32) / 255.0
        with _model_lock:
            model.set_tensor(input_detail["index"], x[None, ...].astype(input_detail["dtype"]))
            model.invoke()
            probs = np.asarray(model.get_tensor(output_detail["index"])).reshape(-1)
        if probs.size != len(CLASSES) or not np.isfinite(probs).all():
            raise RuntimeError("Model output does not match the 10 expected classes.")
        order = np.argsort(probs)
        best = int(order[-1]); confidence = float(probs[best]); margin = confidence - float(probs[order[-2]])
        if confidence < CONFIDENCE_THRESHOLD or margin < MARGIN_THRESHOLD:
            return jsonify(error="Can't proceed with this image. Upload a clear photo showing a driver in a vehicle."), 422
        key = f"c{best}"
        return jsonify(prediction=CLASSES[key], class_id=key, confidence=confidence,
                       probabilities=[{"class_id": f"c{i}", "activity": CLASSES[f"c{i}"], "probability": float(probs[i])} for i in range(10)])
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RuntimeError as e:
        return jsonify(error=str(e)), 503
    except Exception:
        app.logger.exception("Inference failed")
        return jsonify(error="Analysis failed unexpectedly. Please try another image."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
