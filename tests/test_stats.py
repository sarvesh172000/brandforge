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
