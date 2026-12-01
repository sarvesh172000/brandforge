"""A controllable world for the regenerate loop: known params, scripted verdicts.

The evaluator is scripted rather than simulated so a test can say "this request
fails on palette twice, then passes" and assert what the loop did about it. The
signals behind each verdict are chosen against `TEST_PARAMS` so the arithmetic
is checkable by hand:

    composite = (palette - 0.5)/0.1 + (style - 0.5)/0.1 + (clipscore_norm - 1.0)/0.1

with threshold 0. A "palette" verdict sets palette to 0.2 (z = -3) and leaves
the other two at +1 each, so the composite is -1 and palette is the only signal
below the calibration mean -- which is exactly the situation the palette fix
rule is written for.

The scorer reads the sidecars the loop actually wrote, so what it reports is
keyed to the real prompt, seed and adapter weight of that attempt.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from brandforge.common.sidecar import read_set
from brandforge.eval.composite import EvaluatorParams

BASE_MEDIAN = 20.0
TEST_PARAMS = EvaluatorParams(
    weights=[1.0, 1.0, 1.0],
    threshold=0.0,
    feature_mean=[0.5, 0.5, 1.0],
    feature_std=[0.1, 0.1, 0.1],
    bias=0.0,
    clipscore_base_median=BASE_MEDIAN,
    git_commit="test",
)

#: verdict -> (palette, style, clipscore_norm, text_ok, safe_ok)
VERDICTS = {
    "pass":      (0.6, 0.6, 1.1, True, True),
    "palette":   (0.2, 0.6, 1.1, True, True),
    "style":     (0.6, 0.2, 1.1, True, True),
    "clipscore": (0.6, 0.6, 0.7, True, True),
    "text":      (0.6, 0.6, 1.1, False, True),
    "safety":    (0.6, 0.6, 1.1, True, False),
    #: every signal at the mean, so none is "below" it, yet the score still fails
    "flat":      (0.5, 0.5, 1.0, True, True),
}


class Ticker:
    """A clock that advances a fixed amount each read, so timed regions cost time."""

    def __init__(self, step: float = 0.5) -> None:
        self.step = step
        self.now = 0.0

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


class ScriptedScorer:
    """Returns the verdict the script names for each (prompt, attempt).

    `plan[prompt_id]` is a list of verdicts, one per attempt; `default` covers
    everything the plan does not mention. The last entry repeats if a request
    runs past the end of its script.
    """

    def __init__(
        self,
        plan: dict[str, list[str]] | None = None,
        default: str | list[str] = "pass",
    ) -> None:
        self.plan = plan or {}
        self.default = default
        self.calls: list[Path] = []

    @property
    def default(self) -> list[str]:
        """The script for a request the plan does not name.

        A property because assigning a bare string after construction is the
        natural thing to write, and a string is also a sequence -- without this
        it would silently script the attempts "p", "a", "s"...
        """
        return self._default

    @default.setter
    def default(self, value: str | list[str]) -> None:
        self._default = [value] if isinstance(value, str) else list(value)

    def verdict(self, prompt_id: str, attempt: int) -> str:
        script = self.plan.get(prompt_id) or self.default
        return script[min(attempt, len(script)) - 1]

    def __call__(self, set_dir: Path) -> pd.DataFrame:
        self.calls.append(Path(set_dir))
        rows = []
        for car in read_set(set_dir):
            palette, style, norm, text_ok, safe_ok = VERDICTS[self.verdict(car.prompt_id, car.attempt)]
            rows.append(
                {
                    "image": car.image,
                    "prompt_id": car.prompt_id,
                    "brand": car.brand,
                    "split": car.split,
                    "mode": car.mode,
                    "attempt": car.attempt,
                    "seed": car.seed,
                    "gpu_s": car.gpu_s,
                    "palette": palette,
                    "palette_other": 0.3,
                    "clipscore": norm * BASE_MEDIAN,
                    "style": style,
                    "style_other": 0.2,
                    "style_nearest_brand": car.brand,
                    "style_is_leak": False,
                    "text_ok": text_ok,
                    "text_n_flagged": 0 if text_ok else 1,
                    "text_max_conf": 0.0 if text_ok else 0.9,
                    "text_max_area": 0.0 if text_ok else 0.02,
                    "safe_ok": safe_ok,
                    "p_nsfw": 0.01 if safe_ok else 0.9,
                }
            )
        return pd.DataFrame(rows)


def signal_row(verdict: str, **overrides) -> dict:
    """One evaluator row, as `fail_reasons` consumes it.

    `above_threshold` is computed from the signals rather than from the verdict
    name, so a gate-only failure keeps the passing score it actually has. A
    fixture that marked every failure as a score failure too would hide the
    difference the fix rules turn on.
    """
    palette, style, norm, text_ok, safe_ok = VERDICTS[verdict]
    row = {
        "palette": palette,
        "style": style,
        "clipscore_norm": norm,
        "text_ok": text_ok,
        "safe_ok": safe_ok,
    }
    row.update(overrides)
    composite = sum(
        (row[name] - mean) / std
        for name, mean, std in zip(
            ("palette", "style", "clipscore_norm"),
            TEST_PARAMS.feature_mean,
            TEST_PARAMS.feature_std,
        )
    ) + TEST_PARAMS.bias
    row.setdefault("composite", composite)
    row.setdefault("above_threshold", composite >= TEST_PARAMS.threshold)
    row.setdefault("passed", row["above_threshold"] and row["text_ok"] and row["safe_ok"])
    return row
