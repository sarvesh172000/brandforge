"""Unwanted text / logo gate (docs/02 §3.5, docs/06 §5).

A hard gate, not a scored signal: SDXL renders garbled lettering often enough
that a brand image with visible text is simply not deliverable, however good it
looks otherwise. Safety and text never trade off against style (docs/02 §4).

A detection counts against the image when it is both confident and large enough
to notice. Tiny low-confidence boxes are the OCR seeing texture in gravel, so
the area floor is what stops the gate firing on every outdoor scene.

The decision logic is a pure function of the detections, so it is tested without
EasyOCR; only `OcrGate.detect` needs the real reader.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_CONF_THRESHOLD = 0.5
DEFAULT_MIN_AREA = 0.003  # 0.3% of the frame


@dataclass(frozen=True)
class TextResult:
    text_ok: bool
    n_flagged: int
    max_conf: float
    max_area: float

    def as_row(self) -> dict:
        return {
            "text_ok": self.text_ok,
            "text_n_flagged": self.n_flagged,
            "text_max_conf": self.max_conf,
            "text_max_area": self.max_area,
        }


def box_area_fraction(box: Sequence[Sequence[float]], width: int, height: int) -> float:
    """Axis-aligned area of an EasyOCR quadrilateral, as a share of the frame."""
    if not box or width <= 0 or height <= 0:
        return 0.0
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return ((max(xs) - min(xs)) * (max(ys) - min(ys))) / float(width * height)


def evaluate_detections(
    detections: Sequence[tuple[Any, str, float]],
    width: int,
    height: int,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    min_area: float = DEFAULT_MIN_AREA,
) -> TextResult:
    """Apply the gate to EasyOCR output `[(box, text, conf), ...]`."""
    flagged = []
    max_conf = 0.0
    max_area = 0.0
    for box, _text, conf in detections:
        conf = float(conf)
        area = box_area_fraction(box, width, height)
        max_conf = max(max_conf, conf)
        max_area = max(max_area, area)
        if conf >= conf_threshold and area >= min_area:
            flagged.append((conf, area))
    return TextResult(not flagged, len(flagged), max_conf, max_area)


class OcrGate:
    """EasyOCR wrapper. One `Reader` is built lazily and reused (docs/03 §6)."""

    def __init__(
        self,
        reader: Any = None,
        *,
        gpu: bool = True,
        languages: Sequence[str] = ("en",),
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        min_area: float = DEFAULT_MIN_AREA,
    ) -> None:
        self._reader = reader
        self._gpu = gpu
        self._languages = list(languages)
        self.conf_threshold = conf_threshold
        self.min_area = min_area

    @property
    def reader(self) -> Any:
        if self._reader is None:
            import easyocr  # imported here so the gate can be tested without it

            self._reader = easyocr.Reader(self._languages, gpu=self._gpu)
        return self._reader

    def detect(self, image) -> list[tuple[Any, str, float]]:
        import numpy as np

        return list(self.reader.readtext(np.asarray(image.convert("RGB"))))

    def __call__(self, image) -> TextResult:
        detections = self.detect(image)
        return evaluate_detections(
            detections, image.width, image.height, self.conf_threshold, self.min_area
        )
