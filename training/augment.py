"""tf.data input pipeline and augmentation for DriverState.

NO HORIZONTAL FLIPS, anywhere. Classes come in left/right pairs (c1 texting
right / c3 texting left, c2 phone right / c4 phone left), so a mirrored image
carries the wrong label. Rotation, shear, zoom, shift and mild perspective are
used for geometry instead.

Two stages:
  1. per image (CPU, in ``load_example``): decode, person crop with a randomly
     jittered box, antialiased resize, low-resolution and JPEG degradation.
  2. per batch (``augment_batch``): affine/perspective warp, colour, blur, noise
     and random erasing, with independent random parameters for every image.
"""
from __future__ import annotations

import math

import numpy as np
import keras
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
ASPECT_LO, ASPECT_HI = 0.75, 4.0 / 3.0  # keep in sync with person_crop.ASPECT_RANGE

PRESETS = {
    "none": None,
    "light": dict(
        rot=5.0, zoom=0.08, shear=0.0, shift=0.04, persp=0.0,
        bright=(0.8, 1.2), contrast=(0.8, 1.2), sat=(0.8, 1.2), gamma=(0.85, 1.15), cast=0.05,
        gray_p=0.0, blur_p=0.0, noise_p=0.0, noise_std=0.0, erase_p=0.0, lowres_p=0.0, jpeg_p=0.0,
        crop_margin=(0.12, 0.28), crop_shift=0.04,
    ),
    "strong": dict(
        rot=15.0, zoom=0.15, shear=0.10, shift=0.08, persp=4e-4,
        bright=(0.55, 1.45), contrast=(0.6, 1.5), sat=(0.5, 1.5), gamma=(0.7, 1.4), cast=0.12,
        gray_p=0.10, blur_p=0.40, noise_p=0.40, noise_std=12.0, erase_p=0.35, lowres_p=0.40, jpeg_p=0.30,
        crop_margin=(0.05, 0.40), crop_shift=0.10,
    ),
}


def _u(shape, lo, hi):
    return tf.random.uniform(shape, lo, hi, dtype=tf.float32)


# ---------------------------------------------------------------- crop boxes
def crop_box_tf(box_norm, width, height, margin, shift_x=0.0, shift_y=0.0):
    """TF twin of person_crop.crop_box_px (plus optional jitter). Returns int32 [x0,y0,x1,y1]."""
    x0, y0, x1, y1 = box_norm[0], box_norm[1], box_norm[2], box_norm[3]
    w = tf.maximum((x1 - x0) * width, 1.0) * (1.0 + 2.0 * margin)
    h = tf.maximum((y1 - y0) * height, 1.0) * (1.0 + 2.0 * margin)
    ratio = w / h
    w2 = tf.where(ratio < ASPECT_LO, h * ASPECT_LO, w)
    h2 = tf.where(ratio > ASPECT_HI, w / ASPECT_HI, h)
    w2, h2 = tf.minimum(w2, width), tf.minimum(h2, height)
    cx = (x0 + x1) / 2.0 * width + shift_x * w2
    cy = (y0 + y1) / 2.0 * height + shift_y * h2
    left = tf.clip_by_value(cx - w2 / 2.0, 0.0, width - w2)
    top = tf.clip_by_value(cy - h2 / 2.0, 0.0, height - h2)
    ix0, iy0 = tf.floor(left), tf.floor(top)
    ix1 = tf.minimum(tf.math.ceil(left + w2), width)
    iy1 = tf.minimum(tf.math.ceil(top + h2), height)
    ix1, iy1 = tf.maximum(ix1, ix0 + 1.0), tf.maximum(iy1, iy0 + 1.0)
    return tf.cast(tf.stack([ix0, iy0, ix1, iy1]), tf.int32)


# ------------------------------------------------------------ per-image stage
def _lowres(x, size):
    """Simulate a small photo that was upscaled: shrink to 35-100% then resize back."""
    s = tf.cast(tf.maximum(16.0, _u([], 0.35, 1.0) * tf.cast(size, tf.float32)), tf.int32)
    small = tf.image.resize(x, [s, s], antialias=True)
    return tf.image.resize(small, [size, size], method="bilinear")


def _jpeg(x):
    u8 = tf.cast(tf.clip_by_value(x, 0.0, 255.0), tf.uint8)
    return tf.cast(tf.image.random_jpeg_quality(u8, 30, 91), tf.float32)


def load_example(path, label, box_norm, *, size, train, preset, eval_margin, num_classes=10):
    data = tf.io.read_file(path)
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    shape = tf.shape(img)
    height, width = tf.cast(shape[0], tf.float32), tf.cast(shape[1], tf.float32)
    if train and preset is not None:
        margin = _u([], *preset["crop_margin"])
        s = preset["crop_shift"]
        box = crop_box_tf(box_norm, width, height, margin, _u([], -s, s), _u([], -s, s))
    else:
        box = crop_box_tf(box_norm, width, height, eval_margin)
    crop = img[box[1]:box[3], box[0]:box[2], :]
    x = tf.image.resize(crop, [size, size], method="bilinear", antialias=True)  # float32, 0..255
    x = tf.clip_by_value(x, 0.0, 255.0)
    if train and preset is not None:
        if preset["lowres_p"] > 0:
            x = tf.cond(_u([], 0, 1) < preset["lowres_p"], lambda: _lowres(x, size), lambda: x)
        if preset["jpeg_p"] > 0:
            x = tf.cond(_u([], 0, 1) < preset["jpeg_p"], lambda: _jpeg(x), lambda: x)
    x.set_shape([size, size, 3])
    return x, tf.one_hot(label, num_classes)


# ------------------------------------------------------------- per-batch stage
def _gaussian_filter(sigma):
    k = int(2 * math.ceil(3 * sigma) + 1)
    ax = np.arange(k) - k // 2
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    kernel = np.outer(g, g).astype(np.float32)
    return tf.constant(np.tile(kernel[:, :, None, None], (1, 1, 3, 1))), k // 2


def _blur(x, sigma):
    filt, pad = _gaussian_filter(sigma)
    xp = tf.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]], mode="REFLECT")
    return tf.nn.depthwise_conv2d(xp, filt, [1, 1, 1, 1], "VALID")


def geometric_params(batch, size, p):
    """Per-image 3x3 homographies (output->input pixel coords) as the 8-vector tf expects."""
    theta = _u([batch], -p["rot"], p["rot"]) * math.pi / 180.0
    zoom = 1.0 + _u([batch], -p["zoom"], p["zoom"])
    squeeze = 1.0 + _u([batch], -0.05, 0.05)
    shear = _u([batch], -p["shear"], p["shear"]) if p["shear"] > 0 else tf.zeros([batch])
    tx = _u([batch], -p["shift"], p["shift"]) * size
    ty = _u([batch], -p["shift"], p["shift"]) * size
    sx, sy = zoom, zoom * squeeze
    c, s = tf.cos(theta), tf.sin(theta)
    a00, a01 = c * sx, (c * shear - s) * sy
    a10, a11 = s * sx, (s * shear + c) * sy
    persp = p["persp"]
    c0 = _u([batch], -persp, persp) if persp > 0 else tf.zeros([batch])
    c1 = _u([batch], -persp, persp) if persp > 0 else tf.zeros([batch])
    one, zero = tf.ones([batch]), tf.zeros([batch])
    # relative-to-centre homography: affine @ perspective
    affine = tf.stack([tf.stack([a00, a01, tx], -1), tf.stack([a10, a11, ty], -1), tf.stack([zero, zero, one], -1)], 1)
    persp_m = tf.stack([tf.stack([one, zero, zero], -1), tf.stack([zero, one, zero], -1), tf.stack([c0, c1, one], -1)], 1)
    centre = (size - 1) / 2.0
    to_origin = tf.constant([[1, 0, -centre], [0, 1, -centre], [0, 0, 1]], tf.float32)
    from_origin = tf.constant([[1, 0, centre], [0, 1, centre], [0, 0, 1]], tf.float32)
    h = from_origin @ (affine @ persp_m) @ to_origin  # [B,3,3]
    h = h / h[:, 2:3, 2:3]
    return tf.reshape(h, [batch, 9])[:, :8]


def augment_batch(x, p):
    """x: float32 [B,S,S,3] in 0..255. Every image gets its own random parameters."""
    batch = tf.shape(x)[0]
    size = x.shape[1]
    x = tf.raw_ops.ImageProjectiveTransformV3(
        images=x, transforms=geometric_params(batch, float(size), p), output_shape=tf.constant([size, size]),
        interpolation="BILINEAR", fill_mode="NEAREST", fill_value=0.0,  # not REFLECT: that mirrors content at the borders
    )
    x = x * _u([batch, 1, 1, 1], *p["bright"])
    mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    x = (x - mean) * _u([batch, 1, 1, 1], *p["contrast"]) + mean
    luma = tf.reduce_sum(x * tf.constant([0.299, 0.587, 0.114]), axis=-1, keepdims=True)
    x = luma + (x - luma) * _u([batch, 1, 1, 1], *p["sat"])
    x = x * _u([batch, 1, 1, 3], 1.0 - p["cast"], 1.0 + p["cast"])  # white-balance / colour cast
    x = 255.0 * tf.pow(tf.clip_by_value(x, 0.0, 255.0) / 255.0, _u([batch, 1, 1, 1], *p["gamma"]))
    if p["gray_p"] > 0:  # greyscale / infrared-camera look
        gray = tf.reduce_sum(x * tf.constant([0.299, 0.587, 0.114]), axis=-1, keepdims=True)
        use = tf.cast(_u([batch, 1, 1, 1], 0, 1) < p["gray_p"], tf.float32)
        x = use * tf.tile(gray, [1, 1, 1, 3]) + (1.0 - use) * x
    if p["blur_p"] > 0:
        pick = tf.random.uniform([batch, 1, 1, 1], 0, 3, dtype=tf.int32)
        apply = _u([batch, 1, 1, 1], 0, 1) < p["blur_p"]
        blurred = [_blur(x, s) for s in (0.8, 1.5, 2.5)]
        out = x
        for i, b in enumerate(blurred):
            out = tf.where(apply & (pick == i), b, out)
        x = out
    if p["noise_p"] > 0:
        std = _u([batch, 1, 1, 1], 0.0, p["noise_std"]) * tf.cast(_u([batch, 1, 1, 1], 0, 1) < p["noise_p"], tf.float32)
        x = x + tf.random.normal(tf.shape(x)) * std
    if p["erase_p"] > 0:  # small random erasing
        fsize = tf.cast(size, tf.float32)
        area = _u([batch], 0.02, 0.12) * fsize * fsize
        aspect = tf.exp(_u([batch], math.log(0.3), math.log(3.3)))
        eh = tf.minimum(tf.sqrt(area * aspect), fsize)
        ew = tf.minimum(tf.sqrt(area / aspect), fsize)
        top, left = _u([batch], 0, 1) * (fsize - eh), _u([batch], 0, 1) * (fsize - ew)
        ys = tf.range(size, dtype=tf.float32)[None, :, None]
        xs = tf.range(size, dtype=tf.float32)[None, None, :]
        inside = (
            (ys >= top[:, None, None]) & (ys < (top + eh)[:, None, None])
            & (xs >= left[:, None, None]) & (xs < (left + ew)[:, None, None])
        )
        inside = inside[..., None] & (_u([batch, 1, 1, 1], 0, 1) < p["erase_p"])
        x = tf.where(inside, _u([batch, 1, 1, 3], 0.0, 255.0), x)
    return tf.clip_by_value(x, 0.0, 255.0)


def build_dataset(paths, labels, boxes_norm, *, size, batch, train, aug, eval_margin, seed=0, gpu_aug=False):
    """paths: list[str]; labels: int array; boxes_norm: float32 [N,4] (x0,y0,x1,y1; [0,0,1,1] = full frame)."""
    preset = PRESETS[aug]
    ds = tf.data.Dataset.from_tensor_slices(
        (tf.constant(list(paths)), tf.constant(np.asarray(labels), tf.int32), tf.constant(np.asarray(boxes_norm), tf.float32))
    )
    if train:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def _load(path, label, box):
        return load_example(path, label, box, size=size, train=train, preset=preset, eval_margin=eval_margin)

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE, deterministic=not train)
    ds = ds.batch(batch, drop_remainder=train)
    if train and preset is not None and not gpu_aug:  # with gpu_aug the batch stage runs inside the model (GPUAugment)
        ds = ds.map(lambda x, y: (augment_batch(x, preset), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


class GPUAugment(keras.layers.Layer):
    """Runs the per-batch augmentation inside the model so it executes on the GPU (identity at inference).

    tf.data map functions run on the CPU; on a 2-core machine the blurs/warps alone took ~25 min/epoch."""

    def __init__(self, preset, **kw):
        super().__init__(**kw)
        self.preset = preset

    def call(self, x, training=None):
        if training:
            return augment_batch(tf.cast(x, tf.float32), self.preset)
        return x

    def compute_output_shape(self, input_shape):
        return input_shape
