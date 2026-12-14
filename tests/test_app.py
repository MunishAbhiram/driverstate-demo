"""Flask app: legacy bundle keeps working; a new models/effb0-style bundle is picked up and used."""
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def scene(seed=0, size=(200, 150)):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", size, tuple(int(v) for v in rng.integers(40, 120, 3)))
    d = ImageDraw.Draw(im)
    d.ellipse([50, 20, 100, 75], fill=(220, 170, 140))
    d.rectangle([40, 75, 110, 150], fill=(180, 50, 50))
    d.rectangle([110, 85, 160, 97], fill=(220, 170, 140))
    return im


def png_bytes(im):
    buf = io.BytesIO(); im.save(buf, "PNG"); return buf.getvalue()


def load_app(monkeypatch, bundle=None):
    monkeypatch.delenv("DRIVERSTATE_MODEL", raising=False)
    monkeypatch.setenv("DRIVERSTATE_BUNDLE", str(bundle) if bundle else str(ROOT / "no-such-bundle"))
    sys.modules.pop("app", None)
    return importlib.import_module("app")


def post(app_module, im):
    client = app_module.app.test_client()
    r = client.post("/api/analyse", data={"image": (io.BytesIO(png_bytes(im)), "x.png")}, content_type="multipart/form-data")
    return r.status_code, r.get_json()


def test_legacy_models_still_serve(monkeypatch):
    m = load_app(monkeypatch)
    assert not m.USING_BUNDLE and not m.CROP.enabled and m.GATES.phone_group_ratio == 1.5
    status, body = post(m, scene())
    assert status in (200, 422), body
    if status == 200:
        assert len(body["probabilities"]) == 10 and "person_crop" not in body
    status, body = post(m, Image.fromarray(np.random.default_rng(0).integers(0, 255, (160, 160, 3), dtype=np.uint8)))
    assert status in (400, 422)  # noise is refused


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    tf = pytest.importorskip("tensorflow")
    keras = pytest.importorskip("keras")
    d = tmp_path_factory.mktemp("bundle")
    inp = keras.Input((32, 32, 3), name="image")
    x = keras.layers.Rescaling(1 / 255.0)(inp)
    x = keras.layers.GlobalAveragePooling2D()(x)
    emb = keras.layers.Dense(8, activation="relu", name="embedding", kernel_initializer=keras.initializers.RandomNormal(seed=1))(x)
    probs = keras.layers.Dense(10, activation="softmax", name="probs", kernel_initializer=keras.initializers.RandomNormal(stddev=3.0, seed=2))(emb)
    full = keras.Model(inp, [probs, emb])
    (d / "driverstate_effb0.tflite").write_bytes(tf.lite.TFLiteConverter.from_keras_model(full).convert())

    class Det(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([1, 320, 320, 3], tf.float32)])
        def __call__(self, x):
            z = tf.reduce_sum(x) * 0.0
            return {"a": tf.constant([[0.9]]) + z, "b": tf.constant([[[0.05, 0.15, 0.95, 0.85]]]) + z,
                    "c": tf.constant([1.0]) + z, "d": tf.constant([[0.0]]) + z}
    det = Det()
    (d / "person_detector.tflite").write_bytes(
        tf.lite.TFLiteConverter.from_concrete_functions([det.__call__.get_concrete_function()], det).convert())
    # reference bank = embeddings of the scene itself, so its distance is ~0
    from person_crop import CropConfig, crop_person, to_model_input
    crop = crop_person(scene(), None, CropConfig(enabled=True), (0.15, 0.05, 0.85, 0.95)).image
    e = full.predict(to_model_input(crop, 32)[None], verbose=0)[1][0]
    np.save(d / "reference_embeddings.npy", (e / np.linalg.norm(e))[None].astype(np.float16))
    settings = {"confidence_threshold": 0.0, "margin_threshold": 0.0, "embedding_distance_threshold": 0.5,
                "class_confidence_thresholds": {}, "legacy_heuristics": False,
                "person_crop": CropConfig(enabled=True, person_class_id=0).to_dict()}
    (d / "rejection_thresholds.json").write_text(json.dumps(settings))
    return d


def test_bundle_is_picked_up_and_crops(monkeypatch, tiny_bundle):
    m = load_app(monkeypatch, tiny_bundle)
    assert m.USING_BUNDLE and m.CROP.enabled and m.GATES.phone_group_ratio is None
    status, body = post(m, scene())
    assert status == 200, body
    assert body["person_crop"]["person_found"] is True
    x0, y0, x1, y1 = body["person_crop"]["box"]
    assert (x1 - x0) < 200 and 0 <= x0 and x1 <= 200  # cropped, inside the 200x150 image
    assert abs(sum(p["probability"] for p in body["probabilities"]) - 1) < 1e-3


def test_bundle_gates_reject_with_the_calibrated_thresholds(monkeypatch, tiny_bundle, tmp_path):
    import shutil
    strict = tmp_path / "b"; shutil.copytree(tiny_bundle, strict)
    s = json.loads((strict / "rejection_thresholds.json").read_text())
    s["embedding_distance_threshold"] = -1.0  # nothing can be this close
    (strict / "rejection_thresholds.json").write_text(json.dumps(s))
    m = load_app(monkeypatch, strict)
    status, body = post(m, scene())
    assert status == 422 and "driver-in-vehicle" in body["error"]
    s["embedding_distance_threshold"] = 0.5; s["confidence_threshold"] = 1.01
    (strict / "rejection_thresholds.json").write_text(json.dumps(s))
    m = load_app(monkeypatch, strict)
    assert post(m, scene())[0] == 422


def test_missing_detector_is_a_clear_503(monkeypatch, tiny_bundle, tmp_path):
    import shutil
    broken = tmp_path / "b"; shutil.copytree(tiny_bundle, broken)
    (broken / "person_detector.tflite").unlink()
    m = load_app(monkeypatch, broken)
    status, body = post(m, scene())
    assert status == 503 and "person detector" in body["error"]
