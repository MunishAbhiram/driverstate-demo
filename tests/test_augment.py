import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from PIL import Image

import augment as aug
import person_crop as pc

GEOMETRY_ONLY = {**aug.PRESETS["strong"], "bright": (1, 1), "contrast": (1, 1), "sat": (1, 1), "gamma": (1, 1), "cast": 0.0,
                 "gray_p": 0.0, "blur_p": 0.0, "noise_p": 0.0, "erase_p": 0.0}


def test_geometry_never_mirrors_the_image():
    """Left half bright, right half dark. A horizontal flip would reverse that; rotation/shear/zoom must not."""
    size = 64
    img = np.zeros((size, size, 3), np.float32)
    img[:, : size // 2] = 255.0
    batch = tf.constant(np.repeat(img[None], 512, axis=0))
    out = aug.augment_batch(batch, GEOMETRY_ONLY).numpy()
    left, right = out[:, :, : size // 2].mean((1, 2, 3)), out[:, :, size // 2:].mean((1, 2, 3))
    assert (left > right + 50).all(), "geometric augmentation reversed left/right"
    assert not np.allclose(out, img[None]), "geometric augmentation did nothing"
    assert out.std(axis=0).mean() > 1.0  # per-image random parameters, not one shared transform


def test_strong_preset_is_finite_and_in_range():
    rng = np.random.default_rng(0)
    batch = tf.constant(rng.uniform(0, 255, (16, 96, 96, 3)).astype(np.float32))
    out = aug.augment_batch(batch, aug.PRESETS["strong"]).numpy()
    assert out.shape == (16, 96, 96, 3) and np.isfinite(out).all() and out.min() >= 0 and out.max() <= 255


def test_no_flip_ops_in_source():
    src = open(aug.__file__).read().lower()
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("#", '"', "'")))
    assert "flip_left_right" not in code and "randomflip" not in code and "random_flip" not in code


def test_tf_crop_matches_numpy_crop():
    rng = np.random.default_rng(3)
    for _ in range(200):
        w, h = int(rng.integers(200, 1500)), int(rng.integers(200, 1500))
        x0, y0 = rng.uniform(0, 0.6, 2); x1, y1 = x0 + rng.uniform(0.1, 0.4), y0 + rng.uniform(0.1, 0.4)
        box = (float(x0), float(y0), float(min(x1, 1)), float(min(y1, 1)))
        want = np.array(pc.crop_box_px(box, w, h, 0.2))
        got = aug.crop_box_tf(tf.constant(box, tf.float32), tf.constant(float(w)), tf.constant(float(h)), 0.2).numpy()
        assert np.abs(want - got).max() <= 1, (box, w, h, want, got)


def test_dataset_shapes(tmp_path):
    paths = []
    for i in range(6):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    boxes = np.array([[0.2, 0.2, 0.8, 0.9]] * 3 + [[0, 0, 1, 1]] * 3, np.float32)
    for train, preset in ((True, "strong"), (False, "none")):
        ds = aug.build_dataset(paths, [0, 1, 2, 3, 4, 5], boxes, size=64, batch=3, train=train, aug=preset, eval_margin=0.2)
        x, y = next(iter(ds))
        assert x.shape == (3, 64, 64, 3) and y.shape == (3, 10) and float(tf.reduce_max(x)) <= 255
