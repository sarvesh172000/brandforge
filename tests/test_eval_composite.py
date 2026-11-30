"""T05: the composite decision (docs/02 §3.5, docs/04 §5).

The property that matters most here is the refusal: nothing may produce a
pass/fail verdict before calibration has frozen the weights and threshold.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from brandforge.eval.composite import (
    FEATURES,
    EvaluatorParams,
    NotCalibratedError,
    composite_score,
    decide,
    standardize,
)

PARAMS = EvaluatorParams(
    weights=[1.0, 1.0, 1.0],
    threshold=0.0,
    feature_mean=[0.5, 0.5, 1.0],
    feature_std=[0.1, 0.1, 0.1],
    clipscore_base_median=25.0,
    git_commit="abc123",
)


def verdict(**overrides):
    kwargs = {
        "palette": 0.8,
        "style": 0.8,
        "clipscore_norm": 1.3,
        "text_ok": True,
        "safe_ok": True,
        "params": PARAMS,
    }
    kwargs.update(overrides)
    return decide(**kwargs)


# --------------------------------------------------------------------------- #
# calibration must come first
# --------------------------------------------------------------------------- #
def test_loading_params_that_do_not_exist_raises(tmp_path):
    with pytest.raises(NotCalibratedError, match="make calibrate"):
        EvaluatorParams.load(tmp_path / "evaluator_params.json")


def test_the_error_names_the_rule_it_protects(tmp_path):
    with pytest.raises(NotCalibratedError, match="calib half"):
        EvaluatorParams.load(tmp_path / "missing.json")


def test_params_round_trip(tmp_path):
    path = PARAMS.save(tmp_path / "evaluator_params.json")
    restored = EvaluatorParams.load(path)
    assert restored == PARAMS
    assert json.loads(path.read_text())["git_commit"] == "abc123"


def test_params_reject_a_mismatched_weight_count():
    with pytest.raises(ValueError, match="weights has 2 entries"):
        EvaluatorParams(weights=[1.0, 1.0], threshold=0.0, feature_mean=[0, 0, 0], feature_std=[1, 1, 1])


def test_params_reject_a_zero_standard_deviation():
    with pytest.raises(ValueError, match="feature_std"):
        EvaluatorParams(weights=[1, 1, 1], threshold=0.0, feature_mean=[0, 0, 0], feature_std=[1, 0, 1])


def test_feature_order_is_fixed():
    """The order is a contract between calibration and scoring."""
    assert FEATURES == ("palette", "style", "clipscore_norm")
    assert PARAMS.features == list(FEATURES)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def test_standardize_centres_on_the_calibration_mean():
    z = standardize(np.array([0.5, 0.5, 1.0]), PARAMS)
    assert np.allclose(z, 0.0)


def test_composite_is_the_weighted_sum_of_standardized_features():
    score = composite_score(np.array([0.6, 0.6, 1.1]), PARAMS)
    assert score == pytest.approx(3.0)  # each feature one sd above the mean


def test_composite_handles_a_block_of_rows():
    rows = np.array([[0.6, 0.6, 1.1], [0.5, 0.5, 1.0]])
    scores = composite_score(rows, PARAMS)
    assert scores.shape == (2,)
    assert scores[0] > scores[1]


def test_bias_shifts_every_score_equally():
    shifted = EvaluatorParams(**{**PARAMS.__dict__, "bias": 2.0})
    base = composite_score(np.array([0.6, 0.6, 1.1]), PARAMS)
    assert composite_score(np.array([0.6, 0.6, 1.1]), shifted) == pytest.approx(base + 2.0)


def test_weights_direct_the_score():
    palette_only = EvaluatorParams(**{**PARAMS.__dict__, "weights": [1.0, 0.0, 0.0]})
    assert composite_score(np.array([0.6, 0.5, 1.0]), palette_only) == pytest.approx(1.0)
    assert composite_score(np.array([0.5, 0.9, 1.9]), palette_only) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# gates are conjunctive and outside the score
# --------------------------------------------------------------------------- #
def test_a_good_image_passes():
    out = verdict()
    assert out["passed"] and out["above_threshold"] and out["fail_reasons"] == []


def test_text_failure_blocks_however_high_the_score():
    out = verdict(palette=1.0, style=1.0, clipscore_norm=3.0, text_ok=False)
    assert out["above_threshold"] and not out["passed"]
    assert out["fail_reasons"] == ["text"]


def test_safety_failure_blocks_however_high_the_score():
    out = verdict(palette=1.0, style=1.0, clipscore_norm=3.0, safe_ok=False)
    assert not out["passed"]
    assert out["fail_reasons"] == ["safety"]


def test_a_low_score_fails_on_its_own():
    out = verdict(palette=0.0, style=0.0, clipscore_norm=0.0)
    assert not out["passed"] and not out["above_threshold"]
    assert out["fail_reasons"] == ["score"]


def test_every_failing_reason_is_reported():
    out = verdict(palette=0.0, style=0.0, clipscore_norm=0.0, text_ok=False, safe_ok=False)
    assert out["fail_reasons"] == ["text", "safety", "score"]


def test_the_threshold_is_an_inclusive_lower_bound():
    at_threshold = EvaluatorParams(**{**PARAMS.__dict__, "threshold": 3.0})
    out = decide(
        palette=0.6, style=0.6, clipscore_norm=1.1,
        text_ok=True, safe_ok=True, params=at_threshold,
    )
    assert out["composite"] == pytest.approx(3.0)
    assert out["passed"]
