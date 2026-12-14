"""Person cropping shared by training and the Flask app.

State Farm frames are 640x480 shots from a fixed dashboard camera where the
driver fills most of the frame. Real photos are framed very differently (wide
cabin shots, selfies, dash-cam views), so the classifier sees the driver at a
different scale than it was trained on. Cropping to the detected person before
resizing removes most of that scale gap.

The same code path is used when building training crops, when calibrating the
rejection thresholds and when serving, so there is no train/serve skew in the
crop. Only numpy, Pillow and a TFLite runtime (ai-edge-litert) are required.

Detector contract: a TFLite SSD-style detector with post-processed outputs
(boxes [1,N,4] as ymin,xmin,ymax,xmax in 0..1, classes [1,N], scores [1,N],
count [1]) in any output order, e.g. MediaPipe's EfficientDet-Lite0.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

# The crop's width/height is kept inside this range so the final square resize
# never distorts the person more than the original 4:3 -> 1:1 resize did.
ASPECT_RANGE = (0.75, 4.0 / 3.0)


@dataclass(frozen=True)
class CropConfig:
    enabled: bool = False
    detector_model: str = "person_detector.tflite"  # relative to the bundle folder
    person_class_id: int = 0  # COCO "person" (0-indexed in MediaPipe EfficientDet)
    min_score: float = 0.30
    min_area_frac: float = 0.04  # ignore detections smaller than 4% of the image
    margin: float = 0.20  # extra context kept around the box, per side
    input_mean: float = 127.5  # only used when the detector takes float input
    input_std: float = 127.5
    output_indices: Optional[dict] = None  # force {"boxes":i,"classes":i,"scores":i,"count":i}

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "CropConfig":
        data = dict(data or {})
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CropResult:
    image: Image.Image
    box_px: tuple  # (x0, y0, x1, y1) in source pixels
    detected: bool
    score: float = 0.0


def _make_interpreter(model_path, num_threads=1):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(model_path), num_threads=num_threads)
    it.allocate_tensors()
    return it


def _is_integer_valued(x: np.ndarray) -> bool:
    return bool(np.all(np.abs(x - np.round(x)) < 1e-6))


def _looks_like_scores(x: np.ndarray) -> bool:
    return bool(x.min() >= 0 and x.max() <= 1 + 1e-6 and np.all(np.diff(x) <= 1e-6))


def parse_detection_outputs(tensors, output_indices=None):
    """Return (boxes[N,4], classes[N], scores[N]) from post-processed SSD outputs.

    Output order differs between exporters, so tensors are identified by shape
    and value range unless ``output_indices`` pins them explicitly.
    """
    tensors = [np.asarray(t) for t in tensors]
    if output_indices:
        boxes = tensors[output_indices["boxes"]].reshape(-1, 4)
        classes = tensors[output_indices["classes"]].reshape(-1)
        scores = tensors[output_indices["scores"]].reshape(-1)
        count = int(round(float(tensors[output_indices["count"]].reshape(-1)[0]))) if "count" in output_indices else len(scores)
    else:
        boxes, count, candidates = None, None, []
        for t in tensors:
            if t.ndim == 3 and t.shape[-1] == 4:
                boxes = t[0]
            elif t.ndim <= 1 and t.size == 1:  # [1] or scalar; a [1,1] tensor is a one-detection score/class list
                count = int(round(float(t.reshape(-1)[0])))
            elif t.ndim in (1, 2):
                candidates.append(t.reshape(-1))
        if boxes is None or len(candidates) != 2:
            raise RuntimeError(
                "Unrecognised person-detector outputs (shapes: %s). Expected boxes [1,N,4], classes, scores and count."
                % [tuple(t.shape) for t in tensors]
            )
        a, b = candidates
        if max(float(a.max(initial=0)), float(b.max(initial=0))) == 0.0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)  # nothing detected
        a_int, b_int = _is_integer_valued(a), _is_integer_valued(b)
        if a_int != b_int:
            classes, scores = (a, b) if a_int else (b, a)
        else:
            a_s, b_s = _looks_like_scores(a), _looks_like_scores(b)
            if a_s == b_s:
                raise RuntimeError("Cannot tell the detector's class and score outputs apart; set output_indices.")
            scores, classes = (a, b) if a_s else (b, a)
    n = min(len(scores), len(classes), len(boxes))
    if count is not None:
        n = min(n, max(count, 0))
    return boxes[:n], classes[:n], scores[:n]


class PersonDetector:
    def __init__(self, model_path, cfg: CropConfig, num_threads: int = 1):
        self.cfg = cfg
        self._it = _make_interpreter(model_path, num_threads)
        detail = self._it.get_input_details()[0]
        shape = detail["shape"]
        if len(shape) != 4:
            raise RuntimeError("The person detector must take a [1,H,W,3] image input.")
        self._in_index = detail["index"]
        self._in_dtype = detail["dtype"]
        self._h, self._w = int(shape[1]), int(shape[2])
        if self._in_dtype not in (np.uint8, np.float32):
            raise RuntimeError("Unsupported person-detector input type %s." % self._in_dtype)

    def raw_detections(self, im: Image.Image):
        """All detections (any class) as (boxes ymin,xmin,ymax,xmax; classes; scores)."""
        small = im.convert("RGB").resize((self._w, self._h), Image.Resampling.BILINEAR)
        arr = np.asarray(small)
        if self._in_dtype == np.float32:
            arr = (arr.astype(np.float32) - self.cfg.input_mean) / self.cfg.input_std
        self._it.set_tensor(self._in_index, arr[None].astype(self._in_dtype))
        self._it.invoke()
        outs = [self._it.get_tensor(d["index"]) for d in self._it.get_output_details()]
        return parse_detection_outputs(outs, self.cfg.output_indices)

    def detect_people(self, im: Image.Image):
        """[(score, (x0, y0, x1, y1))] in 0..1 image coordinates, person class only."""
        boxes, classes, scores = self.raw_detections(im)
        people = []
        for (ymin, xmin, ymax, xmax), cls, score in zip(boxes, classes, scores):
            if int(round(float(cls))) != self.cfg.person_class_id:
                continue
            x0, y0 = max(0.0, float(xmin)), max(0.0, float(ymin))
            x1, y1 = min(1.0, float(xmax)), min(1.0, float(ymax))
            if x1 > x0 and y1 > y0:
                people.append((float(score), (x0, y0, x1, y1)))
        return people


def pick_person(people, cfg: CropConfig):
    """Largest confident person box (the driver is normally the biggest person)."""
    best, best_area, best_score = None, 0.0, 0.0
    for score, (x0, y0, x1, y1) in people:
        area = (x1 - x0) * (y1 - y0)
        if score < cfg.min_score or area < cfg.min_area_frac:
            continue
        if area > best_area:
            best, best_area, best_score = (x0, y0, x1, y1), area, score
    return best, best_score


def crop_box_px(box_norm, width: int, height: int, margin: float):
    """Deterministic pixel crop for a person box. ``None`` means the full frame.

    The box grows by ``margin`` per side, its aspect ratio is clamped to
    ASPECT_RANGE by extending the short side, and it is shifted/clamped to stay
    inside the image. Integer pixels so Pillow and the training pipeline agree.
    """
    if box_norm is None:
        return (0, 0, int(width), int(height))
    x0, y0, x1, y1 = box_norm
    w = max((x1 - x0) * width, 1.0) * (1 + 2 * margin)
    h = max((y1 - y0) * height, 1.0) * (1 + 2 * margin)
    lo, hi = ASPECT_RANGE
    ratio = w / h
    if ratio < lo:
        w = h * lo
    elif ratio > hi:
        h = w / hi
    w, h = min(w, width), min(h, height)
    cx, cy = (x0 + x1) / 2 * width, (y0 + y1) / 2 * height
    left = min(max(cx - w / 2, 0.0), width - w)
    top = min(max(cy - h / 2, 0.0), height - h)
    ix0, iy0 = int(math.floor(left)), int(math.floor(top))
    ix1, iy1 = min(int(math.ceil(left + w)), width), min(int(math.ceil(top + h)), height)
    return (ix0, iy0, max(ix1, ix0 + 1), max(iy1, iy0 + 1))


def crop_person(im: Image.Image, detector: Optional[PersonDetector], cfg: CropConfig, person_box=None, score=0.0):
    """Crop ``im`` to the person. Pass ``person_box`` to reuse a cached detection.

    Falls back to the full frame when nobody is found, which is exactly what
    training does for the same images.
    """
    if person_box is None and detector is not None:
        person_box, score = pick_person(detector.detect_people(im), cfg)
    box = crop_box_px(person_box, im.width, im.height, cfg.margin)
    return CropResult(im.crop(box), box, person_box is not None, float(score))


def to_model_input(im: Image.Image, size: int) -> np.ndarray:
    """Resize to the model's square input. Pixel range stays 0..255 (preprocessing is in the model)."""
    return np.asarray(im.resize((size, size), resample=Image.Resampling.BILINEAR), dtype=np.float32)


def load_detector(bundle_dir, cfg: CropConfig, num_threads: int = 1) -> PersonDetector:
    path = Path(bundle_dir) / cfg.detector_model
    if not path.is_file():
        raise RuntimeError("The person detector model is missing: %s" % path)
    return PersonDetector(path, cfg, num_threads)
