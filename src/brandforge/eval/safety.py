"""NSFW gate (docs/02 §3.5, docs/06 §6).

The second hard gate. The regenerate loop may never respond to a safety failure
by weakening the check -- its only permitted fix is a new seed (docs/02 §3.7).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_NSFW_THRESHOLD = 0.5
DEFAULT_NSFW_MODEL = "Falconsai/nsfw_image_detection"
NSFW_LABEL = "nsfw"


@dataclass(frozen=True)
class SafetyResult:
    safe_ok: bool
    p_nsfw: float

    def as_row(self) -> dict:
        return {"safe_ok": self.safe_ok, "p_nsfw": self.p_nsfw}


def is_safe(p_nsfw: float, threshold: float = DEFAULT_NSFW_THRESHOLD) -> bool:
    """docs/02 §3.5: fail at or above the threshold, so the boundary is unsafe."""
    return float(p_nsfw) < float(threshold)


def p_nsfw_from_scores(scores: list[dict], label: str = NSFW_LABEL) -> float:
    """Pull P(nsfw) out of a transformers image-classification result.

    Raises rather than defaulting to 0.0 on an unexpected label set: a safety
    gate that silently reports "safe" because it could not find its own label
    is worse than one that stops the run.
    """
    for item in scores:
        if str(item.get("label", "")).strip().lower() == label:
            return float(item["score"])
    seen = [str(i.get("label")) for i in scores]
    raise ValueError(f"no {label!r} label in classifier output; got {seen}")


class NsfwGate:
    """transformers image-classification pipeline wrapper, lazily constructed."""

    def __init__(
        self,
        classifier: Any = None,
        *,
        model_name: str = DEFAULT_NSFW_MODEL,
        device: int = 0,
        threshold: float = DEFAULT_NSFW_THRESHOLD,
    ) -> None:
        self._classifier = classifier
        self._model_name = model_name
        self._device = device
        self.threshold = threshold

    @property
    def classifier(self) -> Any:
        if self._classifier is None:
            from transformers import pipeline

            self._classifier = pipeline("image-classification", model=self._model_name, device=self._device)
        return self._classifier

    def __call__(self, image) -> SafetyResult:
        p = p_nsfw_from_scores(list(self.classifier(image)))
        return SafetyResult(is_safe(p, self.threshold), p)
