"""Prompt alignment via CLIPScore (docs/02 §3.5, docs/06 §4).

Scored against the **trigger-free** prompt in every mode. The trigger is a style
token the base model has never seen, so including it would penalise the baseline
for not knowing a word that was invented for the LoRA -- and the LoRA vs base
comparison is the whole point of B2.

CLIPScore is only meaningful relative to a reference: B2 asks that alignment
stay within 3% of base on the same prompt and seed, and the composite consumes
`clipscore_norm`, the raw score over the base model's median on val prompts
(docs/02 §3.5). `normalize()` is that division, kept here next to the metric.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_MODEL = "openai/clip-vit-large-patch14"
CLIP_TOKEN_LIMIT = 77


def strip_trigger(text: str, trigger: str) -> str:
    """Remove the brand trigger from a prompt, wherever it sits.

    Prompts built by `data.prompts` are already trigger-free, so this is for
    anything reconstructed from a sidecar's `prompt_sent` or typed by hand.
    """
    if not trigger:
        return text.strip()
    parts = [p.strip() for p in text.split(",")]
    kept = [p for p in parts if p and p.lower() != trigger.strip().lower()]
    return ", ".join(kept)


def normalize(clipscore: float | np.ndarray, base_median: float) -> float | np.ndarray:
    """`clipscore_norm` = score / the base model's median on val prompts."""
    if not base_median or not np.isfinite(base_median) or base_median <= 0:
        raise ValueError(f"base_median must be a positive finite number, got {base_median!r}")
    return clipscore / base_median


class ClipScorer:
    """torchmetrics CLIPScore wrapper.

    `score_fn` keeps the surrounding logic testable without the weights. The
    metric accumulates across calls, so it is reset after every image, as the
    official usage in docs/06 §4 shows.
    """

    def __init__(
        self,
        score_fn: Any = None,
        *,
        model_name: str = DEFAULT_MODEL,
        device: str = "cuda",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._score_fn = score_fn
        self._metric = None

    @property
    def metric(self) -> Any:
        if self._metric is None:
            from torchmetrics.multimodal.clip_score import CLIPScore

            self._metric = CLIPScore(model_name_or_path=self.model_name).to(self.device)
        return self._metric

    def score(self, images: Sequence[Any], prompts: Sequence[str]) -> list[float]:
        """CLIPScore per (image, trigger-free prompt) pair."""
        if len(images) != len(prompts):
            raise ValueError(f"{len(images)} images against {len(prompts)} prompts")
        if self._score_fn is not None:
            return [float(v) for v in self._score_fn(images, prompts)]

        import torch

        out = []
        for image, prompt in zip(images, prompts):
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
            out.append(float(self.metric(tensor, [prompt]).item()))
            self.metric.reset()
        return out
