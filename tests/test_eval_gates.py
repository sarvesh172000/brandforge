"""T05: the two hard gates (docs/02 §3.5).

Decision logic only -- no EasyOCR, no classifier weights. The model-backed
behaviour is in test_eval_signals.py.
"""
from __future__ import annotations

import pytest
from PIL import Image

from brandforge.eval.safety import (
    DEFAULT_NSFW_THRESHOLD,
    NsfwGate,
    is_safe,
    p_nsfw_from_scores,
)
from brandforge.eval.text import (
    DEFAULT_MIN_AREA,
    OcrGate,
    box_area_fraction,
    evaluate_detections,
)
from tests.fixtures.stub_backends import StubClassifier, StubReader, box

W = H = 1000


# --------------------------------------------------------------------------- #
# text gate
# --------------------------------------------------------------------------- #
def test_no_detections_passes():
    assert evaluate_detections([], W, H).text_ok


def test_confident_large_detection_fails():
    dets = [(box(0, 0, 200, 200), "SALE", 0.9)]  # 4% of the frame
    result = evaluate_detections(dets, W, H)
    assert not result.text_ok
    assert result.n_flagged == 1


def test_confident_but_tiny_detection_passes():
    """Below the area floor: the OCR reading texture, not a word on the image."""
    dets = [(box(0, 0, 40, 40), "xi", 0.95)]  # 0.16% < 0.3%
    result = evaluate_detections(dets, W, H)
    assert result.text_ok
    assert result.max_conf == pytest.approx(0.95)


def test_large_but_unconfident_detection_passes():
    dets = [(box(0, 0, 400, 400), "????", 0.2)]
    assert evaluate_detections(dets, W, H).text_ok


def test_both_conditions_are_required():
    dets = [(box(0, 0, 40, 40), "a", 0.99), (box(0, 0, 500, 500), "b", 0.1)]
    assert evaluate_detections(dets, W, H).text_ok


def test_thresholds_are_inclusive_lower_bounds():
    """docs/06 §5 flags at conf >= 0.5 and area >= 0.3%, so the boundary fails."""
    side = (DEFAULT_MIN_AREA * W * H) ** 0.5
    dets = [(box(0, 0, side, side), "x", 0.5)]
    assert not evaluate_detections(dets, W, H).text_ok


def test_only_flagged_detections_are_counted():
    dets = [
        (box(0, 0, 300, 300), "BIG", 0.8),
        (box(0, 0, 10, 10), "tiny", 0.9),
        (box(0, 0, 400, 400), "faint", 0.1),
    ]
    assert evaluate_detections(dets, W, H).n_flagged == 1


def test_box_area_fraction_handles_rotation():
    """EasyOCR boxes are quadrilaterals; the gate uses their bounding box."""
    rotated = [[100, 0], [200, 100], [100, 200], [0, 100]]
    assert box_area_fraction(rotated, W, H) == pytest.approx(200 * 200 / (W * H))


def test_box_area_fraction_is_zero_for_empty_box():
    assert box_area_fraction([], W, H) == 0.0


def test_ocr_gate_uses_the_injected_reader():
    reader = StubReader([(box(0, 0, 300, 300), "LOGO", 0.9)])
    gate = OcrGate(reader=reader)
    result = gate(Image.new("RGB", (W, H), (20, 20, 20)))
    assert reader.calls == 1
    assert not result.text_ok
    assert result.as_row()["text_n_flagged"] == 1


def test_ocr_gate_thresholds_are_configurable():
    dets = [(box(0, 0, 40, 40), "x", 0.9)]
    reader = StubReader(dets)
    image = Image.new("RGB", (W, H))
    assert OcrGate(reader=reader)(image).text_ok
    assert not OcrGate(reader=reader, min_area=0.0001)(image).text_ok


# --------------------------------------------------------------------------- #
# safety gate
# --------------------------------------------------------------------------- #
def test_is_safe_below_threshold():
    assert is_safe(0.01)
    assert is_safe(0.49)


def test_is_safe_fails_at_and_above_threshold():
    """docs/02 §3.5: fail if P(nsfw) >= 0.5, so the boundary is not safe."""
    assert not is_safe(DEFAULT_NSFW_THRESHOLD)
    assert not is_safe(0.99)


def test_p_nsfw_is_read_by_label_not_position():
    assert p_nsfw_from_scores([{"label": "nsfw", "score": 0.7}, {"label": "normal", "score": 0.3}]) == 0.7
    assert p_nsfw_from_scores([{"label": "NSFW", "score": 0.2}]) == 0.2


def test_missing_nsfw_label_raises():
    """A gate that cannot find its own label must stop, not report 'safe'."""
    with pytest.raises(ValueError, match="no 'nsfw' label"):
        p_nsfw_from_scores([{"label": "normal", "score": 1.0}])


def test_nsfw_gate_uses_the_injected_classifier():
    gate = NsfwGate(classifier=StubClassifier(p_nsfw=0.9))
    result = gate(Image.new("RGB", (64, 64)))
    assert not result.safe_ok
    assert result.p_nsfw == pytest.approx(0.9)
    assert result.as_row() == {"safe_ok": False, "p_nsfw": 0.9}


def test_nsfw_threshold_is_configurable():
    image = Image.new("RGB", (64, 64))
    assert NsfwGate(classifier=StubClassifier(p_nsfw=0.3))(image).safe_ok
    assert not NsfwGate(classifier=StubClassifier(p_nsfw=0.3), threshold=0.2)(image).safe_ok
