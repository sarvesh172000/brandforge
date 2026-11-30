"""Stand-ins for the four model-backed evaluator signals.

SigLIP, CLIP, EasyOCR and the NSFW classifier are several gigabytes of weights
between them. Everything around them -- caching, centroids, leakage, the gate
thresholds, the composite, aggregation -- is ordinary logic and is tested here
against stubs. The tests that genuinely need the real models are marked
`needs_models` in tests/test_eval_signals.py and skip when they are absent.
"""
from __future__ import annotations

import numpy as np


class StubEmbedder:
    """Deterministic embeddings keyed on image mean colour.

    Images that look alike embed alike, which is all the surrounding logic
    needs in order to be exercised: a brand's training images cluster, and an
    image drawn from another brand's palette lands elsewhere.
    """

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls = 0

    def __call__(self, images) -> np.ndarray:
        self.calls += 1
        out = []
        for image in images:
            arr = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
            mean = arr.reshape(-1, 3).mean(axis=0)
            vector = np.zeros(self.dim, dtype=np.float64)
            vector[:3] = mean
            vector[3] = float(arr.std())
            vector[4] = 1e-3  # keeps the vector non-degenerate for a black image
            out.append(vector)
        return np.asarray(out)


class StubClipScorer:
    """Returns a fixed score per prompt, so alignment is predictable."""

    def __init__(self, score: float = 24.0, per_prompt: dict[str, float] | None = None) -> None:
        self.score = score
        self.per_prompt = per_prompt or {}
        self.seen: list[str] = []

    def __call__(self, images, prompts) -> list[float]:
        self.seen.extend(prompts)
        return [self.per_prompt.get(p, self.score) for p in prompts]


class StubReader:
    """EasyOCR stand-in: returns whatever detections it was constructed with."""

    def __init__(self, detections=None) -> None:
        self.detections = detections or []
        self.calls = 0

    def readtext(self, _array):
        self.calls += 1
        return list(self.detections)


class StubClassifier:
    """transformers image-classification stand-in."""

    def __init__(self, p_nsfw: float = 0.01, labels=("normal", "nsfw")) -> None:
        self.p_nsfw = p_nsfw
        self.labels = labels

    def __call__(self, _image):
        return [
            {"label": self.labels[0], "score": 1.0 - self.p_nsfw},
            {"label": self.labels[1], "score": self.p_nsfw},
        ]


def box(x0: float, y0: float, x1: float, y1: float):
    """An EasyOCR-shaped quadrilateral."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
