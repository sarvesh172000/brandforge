"""What the loop changes after a failed attempt, and why (docs/02 §3.7).

Pure functions over a `RequestState`: no pipeline, no evaluator, no disk. The
policy is the part that is easy to get subtly wrong and impossible to debug
from a results file, so it is separated from the machinery that runs it.

Two rules shape everything here:

* **Never weaken safety.** A safety failure buys a new seed and nothing else.
  The gate is conjunctive precisely so it cannot be traded against style
  (docs/02 §4), and the retry policy must not re-introduce that trade.
* **Never edit the request.** A palette fix goes into `prompt_extra`, which the
  pipeline appends to what it *sends*; `prompt` stays the user's original text,
  because that is what CLIPScore is measured against. Folding the fix into the
  request would grade the image against our own patch and make the alignment
  signal drift upward with every retry.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from brandforge.data.kit import BrandKit
from brandforge.eval.composite import FEATURES, EvaluatorParams, standardize

#: Extra negatives added after an unwanted-text detection, beyond the brand's own.
TEXT_NEGATIVES = "text, letters, words, typography, signage, watermark, caption, logo"
DEFAULT_STYLE_STEP = 0.1
DEFAULT_STYLE_MAX = 1.2
MAX_ATTEMPTS = 3

#: Reasons the policy can act on. "text" and "safety" come from the gates;
#: the rest name which standardized feature fell short of the fitted threshold.
REASONS = ("text", "safety", "palette", "style", "clipscore")


@dataclass(frozen=True)
class RequestState:
    """Everything one request carries from attempt to attempt."""

    prompt_id: str
    brand: str
    prompt: str                 # the original request; never edited
    trigger: str
    negative_prompt: str
    seeds: tuple[int, ...]
    prompt_extra: str = ""      # appended to what is *sent*, not to `prompt`
    adapter_weight: float = 1.0
    attempt: int = 1

    @property
    def seed(self) -> int:
        if self.attempt > len(self.seeds):
            raise ValueError(
                f"request {self.prompt_id} has {len(self.seeds)} seeds but is on attempt "
                f"{self.attempt}. Raise prompts.seeds_per_prompt in configs/default.yaml so "
                "every attempt gets its own seed (docs/02 §3.7)."
            )
        return int(self.seeds[self.attempt - 1])

    def as_record(self) -> dict:
        """The record `SdxlGenerator.generate` consumes for this attempt."""
        return {
            "id": self.prompt_id,
            "brand": self.brand,
            "split": "test",
            "prompt": self.prompt,
            "prompt_extra": self.prompt_extra,
            "trigger": self.trigger,
            "negative_prompt": self.negative_prompt,
            "seeds": list(self.seeds),
        }

    def differs_from(self, other: RequestState) -> bool:
        """True when this attempt would not simply repeat `other`."""
        return (
            self.seed != other.seed
            or self.prompt_extra != other.prompt_extra
            or self.negative_prompt != other.negative_prompt
            or self.adapter_weight != other.adapter_weight
        )


def fail_reasons(row: dict, params: EvaluatorParams) -> list[str]:
    """Why this attempt failed, in terms the fix rules can act on.

    `decide()` reports a score failure as the single reason "score", which is
    not actionable: raising the LoRA weight does nothing for a palette problem.
    So on a score failure this names the signals that came in below the mean
    calibration saw -- and, if none did, the weakest one anyway, so the loop
    always has something to change rather than retrying identical inputs.
    """
    reasons = []
    if not row["text_ok"]:
        reasons.append("text")
    if not row["safe_ok"]:
        reasons.append("safety")
    if row.get("above_threshold"):
        return reasons

    z = standardize(
        np.array([row["palette"], row["style"], row["clipscore_norm"]], dtype=float), params
    )
    weak = [name for name, value in zip(FEATURES, z) if value < 0]
    if not weak:
        weak = [FEATURES[int(np.argmin(z))]]
    reasons += [name.replace("_norm", "") for name in weak]
    return reasons


def apply_fixes(
    state: RequestState,
    reasons: list[str],
    kit: BrandKit,
    *,
    style_step: float = DEFAULT_STYLE_STEP,
    style_max: float = DEFAULT_STYLE_MAX,
) -> RequestState:
    """The next attempt's state, given why the last one failed (docs/02 §3.7)."""
    prompt_extra = state.prompt_extra
    negative = state.negative_prompt
    weight = state.adapter_weight

    if "palette" in reasons:
        words = ", ".join(kit.palette_words)
        if words not in prompt_extra:
            prompt_extra = f"{prompt_extra}, {words}" if prompt_extra else words
    if "text" in reasons:
        for phrase in TEXT_NEGATIVES.split(", "):
            if phrase not in negative:
                negative = f"{negative}, {phrase}"
    if "style" in reasons:
        weight = min(round(weight + style_step, 3), style_max)
    # "safety" and "clipscore" change nothing but the seed, which every attempt
    # advances anyway: weakening the safety gate is never a retry strategy, and
    # editing the request to chase CLIPScore would answer a different question.

    return replace(
        state,
        prompt_extra=prompt_extra,
        negative_prompt=negative,
        adapter_weight=weight,
        attempt=state.attempt + 1,
    )
