"""Composite brand-compliance decision (docs/02 §3.5, docs/04 §5).

    pass = text_ok AND safe_ok AND (w . z >= tau)

`z` is `[palette, style, clipscore_norm]` standardized with the means and
standard deviations recorded at calibration time. The gates are conjunctive and
sit outside the weighted sum on purpose: safety must never be traded off against
style (docs/02 §4).

**This module refuses to score before calibration.** `w`, `tau` and the feature
statistics are fit on the *calib* half of the human ratings and frozen to
`results/evaluator_params.json` (docs/04 §5); from then on they are read-only.
Inventing defaults here would silently convert hard rule 4 into a suggestion --
so with no params file, scoring raises and says which command produces it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FEATURES = ("palette", "style", "clipscore_norm")
DEFAULT_PARAMS_PATH = Path("results/evaluator_params.json")


class NotCalibratedError(RuntimeError):
    """Raised when a composite score is requested before `make calibrate` ran."""


@dataclass(frozen=True)
class EvaluatorParams:
    """The frozen output of calibration."""

    weights: list[float]
    threshold: float
    feature_mean: list[float]
    feature_std: list[float]
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    bias: float = 0.0
    clipscore_base_median: float | None = None
    git_commit: str | None = None

    def __post_init__(self) -> None:
        n = len(self.features)
        for name in ("weights", "feature_mean", "feature_std"):
            got = len(getattr(self, name))
            if got != n:
                raise ValueError(f"{name} has {got} entries but there are {n} features")
        if any(s <= 0 for s in self.feature_std):
            raise ValueError("feature_std entries must be positive")

    def save(self, path: Path = DEFAULT_PARAMS_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_PARAMS_PATH) -> EvaluatorParams:
        path = Path(path)
        if not path.exists():
            raise NotCalibratedError(
                f"no frozen evaluator params at {path}. The weights and threshold are fit on "
                "the calib half of the human ratings and must be frozen before any test-set "
                "or loop number is computed (docs/04 §5). Run `make calibrate` first."
            )
        return cls(**json.loads(path.read_text()))


def standardize(features: np.ndarray, params: EvaluatorParams) -> np.ndarray:
    mean = np.asarray(params.feature_mean, dtype=np.float64)
    std = np.asarray(params.feature_std, dtype=np.float64)
    return (np.asarray(features, dtype=np.float64) - mean) / std


def composite_score(features: np.ndarray, params: EvaluatorParams) -> np.ndarray:
    """`w . z + bias` for one feature vector or an (N, F) block.

    The bias is the logistic regression's intercept. It shifts every score by a
    constant, so it changes nothing that `tau` could not absorb; it is kept so a
    saved model round-trips exactly rather than being quietly re-centred.
    """
    z = standardize(np.atleast_2d(features), params)
    scores = z @ np.asarray(params.weights, dtype=np.float64) + params.bias
    return scores if np.ndim(features) > 1 else scores[0]


def decide(
    *,
    palette: float,
    style: float,
    clipscore_norm: float,
    text_ok: bool,
    safe_ok: bool,
    params: EvaluatorParams,
) -> dict:
    """The full gate-plus-score decision for one image."""
    score = float(composite_score(np.array([palette, style, clipscore_norm]), params))
    above = bool(score >= params.threshold)
    passed = bool(text_ok) and bool(safe_ok) and above
    reasons = []
    if not text_ok:
        reasons.append("text")
    if not safe_ok:
        reasons.append("safety")
    if not above:
        reasons.append("score")
    return {
        "composite": score,
        "above_threshold": above,
        "passed": passed,
        "fail_reasons": reasons,
    }
