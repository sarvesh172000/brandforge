"""T09: cross-brand leakage (docs/04 §2).

The claim being measured is "per-brand adapters keep customers separate", so
the test that matters is the one where an image satisfies *both* brands. These
build the scored table by hand, because what is under test is which columns get
substituted and how the rates are pooled -- not the signals themselves.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from brandforge.eval.leakage import (
    as_other_brand,
    leakage_for_set,
    leakage_metrics,
    load_g1_sets,
    main,
)
from tests.fixtures.loop_world import BASE_MEDIAN, TEST_PARAMS

#: (palette, style) pairs that pass or fail against TEST_PARAMS with the other
#: two signals held at +1 standard deviation each.
ON_BRAND = (0.6, 0.6)
OFF_BRAND = (0.2, 0.2)


def _row(brand: str, own=ON_BRAND, other=OFF_BRAND, *, confused=False, **kw) -> dict:
    row = {
        "image": f"{brand}.png",
        "prompt_id": f"test_{brand}_0000",
        "brand": brand,
        "split": "test",
        "mode": "lora",
        "attempt": 1,
        "seed": 1,
        "gpu_s": 1.0,
        "palette": own[0],
        "palette_other": other[0],
        "style": own[1],
        "style_other": other[1],
        "style_nearest_brand": "x" if confused else brand,
        "style_is_leak": confused,
        "clipscore": 1.1 * BASE_MEDIAN,
        "text_ok": True,
        "safe_ok": True,
    }
    return {**row, **kw}


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# the substitution


def test_only_the_palette_and_style_signals_are_swapped() -> None:
    """The gates and CLIPScore are brand-independent: unwanted text is unwanted
    for anyone, and the prompt is the prompt."""
    frame = _frame([_row("a")])
    swapped = as_other_brand(frame)

    assert swapped["palette"].tolist() == frame["palette_other"].tolist()
    assert swapped["style"].tolist() == frame["style_other"].tolist()
    for column in ("clipscore", "text_ok", "safe_ok", "prompt_id", "brand"):
        assert swapped[column].tolist() == frame[column].tolist()
    assert frame["palette"].tolist() == [ON_BRAND[0]], "the input is not mutated"


def test_a_table_scored_before_the_other_brand_columns_existed_is_named() -> None:
    frame = _frame([_row("a")]).drop(columns=["palette_other"])

    with pytest.raises(ValueError, match="make score"):
        as_other_brand(frame)


# --------------------------------------------------------------------------- #
# the rate


def test_an_image_that_satisfies_both_brands_is_leakage() -> None:
    frame = _frame([_row("a", own=ON_BRAND, other=ON_BRAND), _row("a")])

    stats = leakage_for_set(frame, TEST_PARAMS)

    assert stats["n_images"] == 2
    assert stats["leakage"] == 0.5
    assert stats["pass_own_brand"] == 1.0, "both are on brand for their own brand"
    assert stats["leakage_ci"]["successes"] == 1


def test_leakage_is_zero_when_the_other_brand_rejects_everything() -> None:
    stats = leakage_for_set(_frame([_row("a") for _ in range(4)]), TEST_PARAMS)

    assert stats["leakage"] == 0.0
    assert stats["leakage_ci"]["high"] > 0.0, "zero of four is not proof of zero"


def test_a_gate_failure_is_not_leakage() -> None:
    """The image satisfies B's palette and style, but no one would publish it."""
    frame = _frame([_row("a", other=ON_BRAND, text_ok=False)])

    assert leakage_for_set(frame, TEST_PARAMS)["leakage"] == 0.0


def test_confusion_comes_from_the_nearest_centroid_not_the_threshold() -> None:
    """Reported separately because it needs no threshold, so it stays meaningful
    if the calibrated one later moves."""
    frame = _frame([_row("a", confused=True), _row("a"), _row("a"), _row("a")])

    stats = leakage_for_set(frame, TEST_PARAMS)

    assert stats["confusion_rate"] == 0.25
    assert stats["leakage"] == 0.0


def test_a_single_brand_project_has_nothing_to_leak_into() -> None:
    frame = _frame([_row("a", other=(float("nan"), float("nan")))])

    with pytest.raises(ValueError, match="only one brand"):
        leakage_for_set(frame, TEST_PARAMS)


# --------------------------------------------------------------------------- #
# pooling


def test_the_macro_rate_pools_images_rather_than_averaging_brand_rates() -> None:
    """With unequal set sizes the two differ, and the headline number should be
    the share of generated images that leaked."""
    frames = {
        "a": _frame([_row("a", other=ON_BRAND)] + [_row("a")] * 3),      # 1 of 4
        "b": _frame([_row("b", other=ON_BRAND)] * 6 + [_row("b")] * 2),  # 6 of 8
    }

    metrics = leakage_metrics(frames, TEST_PARAMS)

    assert metrics["leakage_a"] == 0.25
    assert metrics["leakage_b"] == 0.75
    assert metrics["leakage_macro"] == pytest.approx(7 / 12)
    assert metrics["leakage_macro"] != pytest.approx((0.25 + 0.75) / 2)
    assert metrics["n_images"] == 12


def test_the_metrics_carry_the_keys_t09_promises() -> None:
    frames = {"a": _frame([_row("a")] * 2), "b": _frame([_row("b")] * 2)}

    metrics = leakage_metrics(frames, TEST_PARAMS)

    for key in ("leakage_a", "leakage_b", "leakage_macro"):
        assert isinstance(metrics[key], float), key
    assert metrics["brands"] == ["a", "b"]
    assert metrics["detail_a"]["style_other_mean"] == pytest.approx(OFF_BRAND[1])


def test_no_sets_is_refused() -> None:
    with pytest.raises(ValueError, match="no scored G1 sets"):
        leakage_metrics({}, TEST_PARAMS)


# --------------------------------------------------------------------------- #
# CLI


def test_a_missing_g1_set_points_at_the_commands(tmp_path) -> None:
    with pytest.raises(ValueError, match="make gen-eval"):
        load_g1_sets(["a"], tmp_path)


def test_main_writes_the_leakage_file(tmp_path, capsys) -> None:
    import yaml

    runs = tmp_path / "runs"
    runs.mkdir()
    for brand in ("a", "b"):
        _frame([_row(brand, other=ON_BRAND)] + [_row(brand)] * 3).to_parquet(
            runs / f"scores_test_{brand}_lora.parquet", index=False
        )
    params_path = tmp_path / "evaluator_params.json"
    TEST_PARAMS.save(params_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "brands": ["a", "b"], "evaluator": {"params_file": str(params_path)}
    }))

    code = main([
        "--config", str(config), "--runs-dir", str(runs),
        "--results-dir", str(tmp_path / "results"),
    ])

    assert code == 0
    metrics = json.loads((tmp_path / "results" / "leakage.json").read_text())["metrics"]
    assert metrics["leakage_macro"] == pytest.approx(0.25)
    assert "leakage 25.0%" in capsys.readouterr().out


def test_main_reports_a_missing_params_file(tmp_path, capsys) -> None:
    import yaml

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "brands": ["a"], "evaluator": {"params_file": str(tmp_path / "nope.json")}
    }))

    assert main(["--config", str(config), "--runs-dir", str(tmp_path)]) == 1
    assert "make calibrate" in capsys.readouterr().err
