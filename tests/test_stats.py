import pytest

from brandforge.common.stats import wilson_ci


def test_known_value():
    """40/50 at alpha=0.05, against the closed form computed independently.

        z     = 1.959963984540054
        denom = 1 + z^2/n                                  = 1.076829
        centre= (p + z^2/2n) / denom                       = 0.778596
        half  = z*sqrt(p(1-p)/n + z^2/4n^2) / denom        = 0.108967
        => [0.669629, 0.887562]
    """
    ci = wilson_ci(40, 50)
    assert ci["point"] == pytest.approx(0.8)
    assert ci["low"] == pytest.approx(0.669629, abs=1e-6)
    assert ci["high"] == pytest.approx(0.887562, abs=1e-6)
    assert ci["n"] == 50 and ci["successes"] == 40


def test_interval_stays_in_unit_range_at_the_ends():
    """Where the normal approximation escapes [0, 1], Wilson must not."""
    for successes, n in [(0, 50), (50, 50), (0, 1), (1, 1)]:
        ci = wilson_ci(successes, n)
        assert 0.0 <= ci["low"] <= ci["point"] <= ci["high"] <= 1.0


def test_interval_narrows_with_n():
    narrow = wilson_ci(800, 1000)
    wide = wilson_ci(8, 10)
    assert (narrow["high"] - narrow["low"]) < (wide["high"] - wide["low"])


def test_contains_the_point_estimate():
    ci = wilson_ci(43, 50)
    assert ci["low"] < ci["point"] < ci["high"]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        wilson_ci(5, 0)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)
    with pytest.raises(ValueError):
        wilson_ci(-1, 10)


# --------------------------------------------------------------------------- #
# results files must be valid JSON
# --------------------------------------------------------------------------- #
def test_write_result_emits_valid_json_for_undefined_metrics(tmp_path):
    """NaN is a bare token that strict JSON parsers reject.

    style_other is genuinely undefined on a single-brand set, so it must land as
    null rather than as something only Python can read back.
    """
    import json

    from brandforge.common.manifest import write_result

    path = write_result(
        "probe",
        {"defined": 0.5, "undefined": float("nan"), "huge": float("inf"),
         "nested": {"also_nan": float("nan")}, "listed": [1.0, float("nan")]},
        {},
        tmp_path,
    )
    raw = path.read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    metrics = json.loads(raw)["metrics"]          # strict parse, no constants hook
    assert metrics["defined"] == 0.5
    assert metrics["undefined"] is None
    assert metrics["huge"] is None
    assert metrics["nested"]["also_nan"] is None
    assert metrics["listed"] == [1.0, None]


def test_spearman_matches_the_hand_computed_rho():
    """Ranks are 1..5 in both, d = [0, -1, +1, 0, 0], so sum d^2 = 2 and

        rho = 1 - 6*sum(d^2) / (n(n^2-1)) = 1 - 12/120 = 0.9
    """
    from brandforge.common.stats import spearman_ci

    ci = spearman_ci([1, 2, 3, 4, 5], [1, 3, 2, 4, 5], n_resamples=500)

    assert ci["point"] == pytest.approx(0.9)
    assert ci["n"] == 5
    assert ci["low"] <= ci["point"] <= ci["high"]


def test_spearman_is_rank_based_not_linear():
    """A monotone but curved relationship is rho = 1; Pearson would not be."""
    from brandforge.common.stats import spearman_ci

    x = [1, 2, 3, 4, 5, 6]
    assert spearman_ci(x, [v**3 for v in x], n_resamples=200)["point"] == pytest.approx(1.0)
    assert spearman_ci(x, [-(v**3) for v in x], n_resamples=200)["point"] == pytest.approx(-1.0)


def test_the_spearman_interval_narrows_with_more_pairs():
    """The CI has to carry the uncertainty of the sample size, not just the point."""
    import numpy as np

    from brandforge.common.stats import spearman_ci

    rng = np.random.default_rng(0)
    big = rng.normal(size=400)
    small = big[:40]
    wide = spearman_ci(small, 0.6 * small + rng.normal(size=40), n_resamples=800)
    narrow = spearman_ci(big, 0.6 * big + rng.normal(size=400), n_resamples=800)

    assert (narrow["high"] - narrow["low"]) < (wide["high"] - wide["low"])


def test_spearman_refuses_unusable_input():
    from brandforge.common.stats import spearman_ci

    with pytest.raises(ValueError, match="same shape"):
        spearman_ci([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="at least 3 pairs"):
        spearman_ci([1, 2], [1, 2])
    with pytest.raises(ValueError, match="one of them is constant"):
        spearman_ci([1, 1, 1, 1], [1, 2, 3, 4])


def test_krippendorff_alpha_is_none_when_it_is_undefined():
    """Alpha divides by expected disagreement. One rater, or one value across
    the whole matrix, leaves nothing to divide by -- and both are real
    outcomes, not bugs: a spot-check everyone passes looks exactly like this.
    The package raises on them, which would lose a run's numbers at the last
    step, so they come back as null instead.
    """
    import numpy as np

    from brandforge.common.stats import krippendorff_alpha

    assert krippendorff_alpha([[1, 1, 1, 1]], "nominal") is None          # one rater
    assert krippendorff_alpha([[1, 1], [1, 1]], "nominal") is None        # one value
    assert krippendorff_alpha([[1, np.nan], [np.nan, 1]], "nominal") is None

    with pytest.raises(ValueError, match="raters x items"):
        krippendorff_alpha([1, 2, 3])


def test_krippendorff_alpha_is_one_when_the_raters_agree():
    from brandforge.common.stats import krippendorff_alpha

    data = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]
    assert krippendorff_alpha(data, "ordinal") == pytest.approx(1.0)
