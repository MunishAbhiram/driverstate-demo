import numpy as np
import pytest
from PIL import Image

import person_crop as pc


def test_crop_box_defaults_and_bounds():
    assert pc.crop_box_px(None, 640, 480, 0.2) == (0, 0, 640, 480)
    x0, y0, x1, y1 = pc.crop_box_px((0.3, 0.2, 0.7, 0.9), 640, 480, 0.2)
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
    w, h = x1 - x0, y1 - y0
    assert pc.ASPECT_RANGE[0] - 0.02 <= w / h <= pc.ASPECT_RANGE[1] + 0.02
    # box near the border is shifted inside, never padded
    x0, y0, x1, y1 = pc.crop_box_px((0.0, 0.0, 0.3, 0.3), 640, 480, 0.2)
    assert x0 == 0 and y0 == 0


def test_crop_contains_person_with_margin():
    box = (0.30, 0.25, 0.60, 0.75)
    x0, y0, x1, y1 = pc.crop_box_px(box, 1000, 1000, 0.2)
    assert x0 <= 300 and x1 >= 600 and y0 <= 250 and y1 >= 750


def test_pick_largest_confident_person():
    cfg = pc.CropConfig(min_score=0.3, min_area_frac=0.04)
    people = [(0.9, (0.0, 0.0, 0.1, 0.1)), (0.5, (0.2, 0.2, 0.8, 0.9)), (0.2, (0.0, 0.0, 1.0, 1.0))]
    box, score = pc.pick_person(people, cfg)
    assert box == (0.2, 0.2, 0.8, 0.9) and score == 0.5
    assert pc.pick_person([], cfg) == (None, 0.0)


BOXES = np.array([[[0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]]], dtype=np.float32)
CLASSES = np.array([[0.0, 17.0]], dtype=np.float32)
SCORES = np.array([[0.9, 0.4]], dtype=np.float32)
COUNT = np.array([2.0], dtype=np.float32)


@pytest.mark.parametrize("order", [(BOXES, CLASSES, SCORES, COUNT), (SCORES, BOXES, COUNT, CLASSES), (COUNT, CLASSES, BOXES, SCORES)])
def test_parse_outputs_any_order(order):
    boxes, classes, scores = pc.parse_detection_outputs(list(order))
    assert boxes.shape == (2, 4) and list(classes) == [0, 17] and np.allclose(scores, [0.9, 0.4])


def test_parse_outputs_respects_count_and_empty():
    _, classes, _ = pc.parse_detection_outputs([BOXES, CLASSES, SCORES, np.array([1.0])])
    assert len(classes) == 1
    z = np.zeros((1, 2), np.float32)
    boxes, classes, scores = pc.parse_detection_outputs([BOXES * 0, z, z, np.array([0.0])])
    assert len(scores) == 0


def test_parse_outputs_rejects_unknown_format():
    with pytest.raises(RuntimeError):
        pc.parse_detection_outputs([np.zeros((1, 100, 85))])


def test_crop_person_uses_cached_box_and_falls_back_to_full_frame():
    im = Image.new("RGB", (640, 480))
    cfg = pc.CropConfig(enabled=True)
    full = pc.crop_person(im, None, cfg)
    assert not full.detected and full.image.size == (640, 480)
    part = pc.crop_person(im, None, cfg, person_box=(0.3, 0.2, 0.6, 0.8), score=0.8)
    assert part.detected and part.image.size[0] < 640


def test_parse_outputs_single_detection():
    boxes, classes, scores = pc.parse_detection_outputs([
        np.array([[0.9]], np.float32), np.array([1.0], np.float32),
        np.array([[[0.1, 0.1, 0.9, 0.9]]], np.float32), np.array([[0.0]], np.float32)])
    assert boxes.shape == (1, 4) and list(classes) == [0] and np.allclose(scores, [0.9])
