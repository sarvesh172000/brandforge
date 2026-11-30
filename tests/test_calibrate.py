"""T08: calibration, agreement and LoRA vs base (docs/04 §5).

The split is what makes these numbers mean anything, and it is the easiest
thing in the project to break by accident, so most of these tests are about
*which rows were read when*: calib fits, heldout reports, and the two never
swap. The rest check the arithmetic against values worked out by hand.

The fixture's signals track a latent quality that also drives the ratings, so a
working fit recovers positive weights and a strong correlation. Those numbers
describe the fixture, not the real evaluator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brandforge.eval import calibrate as calibrate_mod
from brandforge.eval.calibrate import (
    agreement,
    build_rating_table,
    calibrate,
    choose_threshold,
    compare_lora_vs_base,
    fit_params,
    inter_rater_reliability,
    load_human_labels,
    load_scored_sets,
    macro_lora_vs_base,
    main,
    paired_table,
    run_comparisons,
)
from brandforge.eval.composite import FEATURES, EvaluatorParams, NotCalibratedError
from brandforge.eval.run import apply_params
from tests.fixtures.synthetic_ratings import RATERS, build_calibration_world

CONFIG = {"brands": ["a", "b"]}
FAST = 300          # bootstrap resamples; the CI width is not what is under test


@pytest.fixture
def world(tmp_path):
    return build_calibration_world(tmp_path)


def _calibrate(world, tmp_path, **kw):
    return calibrate(
        rating_set_path=world["rating_set"],
        ratings_path=world["ratings"],
        runs_dir=world["runs_dir"],
        results_dir=tmp_path / "results",
        params_path=tmp_path / "results" / "evaluator_params.json",
        config=CONFIG,
        n_resamples=FAST,
        **kw,
    )


def _metrics(path: Path) -> dict:
    return json.loads(Path(path).read_text())["metrics"]


# --------------------------------------------------------------------------- #
# human labels


def test_labels_average_the_scores_and_take_a_majority(tmp_path) -> None:
    path = tmp_path / "ratings.csv"
    pd.DataFrame(
        [
            {"rater_id": "r1", "item_id": "x", "score": 5, "publishable": 1},
            {"rater_id": "r2", "item_id": "x", "score": 4, "publishable": 1},
            {"rater_id": "r3", "item_id": "x", "score": 3, "publishable": 0},
            {"rater_id": "r1", "item_id": "y", "score": 2, "publishable": 0},
            {"rater_id": "r2", "item_id": "y", "score": 1, "publishable": 1},
            {"rater_id": "r3", "item_id": "y", "score": 2, "publishable": 0},
        ]
    ).to_csv(path, index=False)

    labels = load_human_labels(path).set_index("item_id")

    assert labels.loc["x", "mean_rating"] == 4.0
    assert labels.loc["x", "publishable_majority"] == 1      # 2 of 3
    assert labels.loc["y", "mean_rating"] == pytest.approx(5 / 3)
    assert labels.loc["y", "publishable_majority"] == 0      # 1 of 3


def test_an_item_with_one_rater_is_dropped(tmp_path, capsys) -> None:
    """A single vote has no majority, so "publishable" would be that rater's opinion."""
    path = tmp_path / "ratings.csv"
    pd.DataFrame(
        [
            {"rater_id": "r1", "item_id": "x", "score": 5, "publishable": 1},
            {"rater_id": "r1", "item_id": "y", "score": 2, "publishable": 0},
            {"rater_id": "r2", "item_id": "y", "score": 3, "publishable": 0},
        ]
    ).to_csv(path, index=False)

    labels = load_human_labels(path)

    assert labels["item_id"].tolist() == ["y"]
    assert "fewer than 2 raters" in capsys.readouterr().out


def test_a_rater_who_resubmits_counts_once(tmp_path) -> None:
    """The app appends; a corrected rating must not become a second vote."""
    path = tmp_path / "ratings.csv"
    pd.DataFrame(
        [
            {"rater_id": "r1", "item_id": "x", "score": 1, "publishable": 0},
            {"rater_id": "r1", "item_id": "x", "score": 5, "publishable": 1},
            {"rater_id": "r2", "item_id": "x", "score": 5, "publishable": 1},
        ]
    ).to_csv(path, index=False)

    labels = load_human_labels(path).set_index("item_id")

    assert labels.loc["x", "n_raters"] == 2
    assert labels.loc["x", "mean_rating"] == 5.0


def test_missing_ratings_point_at_the_rating_app(tmp_path) -> None:
    with pytest.raises(ValueError, match="make rating-app"):
        load_human_labels(tmp_path / "nope.csv")


def test_a_ratings_file_missing_a_column_is_named(tmp_path) -> None:
    path = tmp_path / "ratings.csv"
    pd.DataFrame([{"rater_id": "r1", "item_id": "x"}]).to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"missing columns \['publishable', 'score'\]"):
        load_human_labels(path)


# --------------------------------------------------------------------------- #
# inter-rater reliability


def test_alpha_and_pairwise_rho_cover_every_rater(world) -> None:
    items = sorted(pd.read_csv(world["ratings"])["item_id"].unique().tolist())
    stats = inter_rater_reliability(world["ratings"], items)

    assert stats["n_raters"] == len(RATERS)
    assert sorted(stats["pairwise_rater_rho"]) == ["r1~r2", "r1~r3", "r2~r3"]
    assert 0.0 < stats["krippendorff_alpha"] <= 1.0
    assert stats["mean_pairwise_rater_rho"] == pytest.approx(
        float(np.mean(list(stats["pairwise_rater_rho"].values())))
    )


def test_identical_raters_give_alpha_one(tmp_path) -> None:
    rows = [
        {"rater_id": r, "item_id": f"i{i}", "score": s, "publishable": int(s >= 4)}
        for r in ("r1", "r2", "r3")
        for i, s in enumerate([1, 2, 3, 4, 5, 1, 5, 3])
    ]
    path = tmp_path / "ratings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    stats = inter_rater_reliability(path, [f"i{i}" for i in range(8)])

    assert stats["krippendorff_alpha"] == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in stats["pairwise_rater_rho"].values())


def test_a_random_rater_pulls_alpha_down(tmp_path) -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(1, 6, 40)
    rows = []
    for rater, scores in (
        ("r1", truth),
        ("r2", np.clip(truth + rng.integers(-1, 2, 40), 1, 5)),
        ("r3", rng.integers(1, 6, 40)),          # rates at random
    ):
        rows += [
            {"rater_id": rater, "item_id": f"i{i}", "score": int(s), "publishable": int(s >= 4)}
            for i, s in enumerate(scores)
        ]
    path = tmp_path / "ratings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    items = [f"i{i}" for i in range(40)]

    two_raters = tmp_path / "two_raters.csv"
    frame = pd.read_csv(path)
    frame[frame["rater_id"] != "r3"].to_csv(two_raters, index=False)

    with_noise = inter_rater_reliability(path, items)["krippendorff_alpha"]
    without = inter_rater_reliability(two_raters, items)["krippendorff_alpha"]

    assert with_noise < without


# --------------------------------------------------------------------------- #
# the split guard -- T08's done-check


def test_the_table_records_which_half_was_read(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])

    assert (table.calib_reads, table.heldout_reads) == (0, 0)
    assert len(table.rows("calib")) == 60
    assert (table.calib_reads, table.heldout_reads) == (1, 0)
    assert len(table.rows("heldout")) == 60
    assert table.heldout_reads == 1
    assert table.counts() == {"n_rated_images": 120, "n_calib": 60, "n_heldout": 60}


def test_fit_params_refuses_rows_from_the_wrong_half(world) -> None:
    """The done-check, at the function that does the fitting."""
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    both = pd.concat([table.rows("calib"), table.rows("heldout")], ignore_index=True)

    with pytest.raises(ValueError, match="hard rule 4"):
        fit_params(both)
    with pytest.raises(ValueError, match="hard rule 4"):
        fit_params(table.rows("heldout"))


def test_calibration_aborts_if_anything_read_heldout_before_freezing(
    world, tmp_path, monkeypatch
) -> None:
    """The done-check, at the orchestration level: a future refactor that
    'just peeks' at the other half must not be able to ship a params file."""
    real = calibrate_mod.build_rating_table

    def leaky(*args, **kwargs):
        table = real(*args, **kwargs)
        table.rows("heldout")
        return table

    monkeypatch.setattr(calibrate_mod, "build_rating_table", leaky)

    with pytest.raises(RuntimeError, match="read the heldout half"):
        _calibrate(world, tmp_path)
    assert not (tmp_path / "results" / "evaluator_params.json").exists()


def test_a_test_prompt_in_the_rating_set_stops_calibration(world, tmp_path) -> None:
    frame = pd.read_csv(world["rating_set"])
    frame.loc[0, "prompt_id"] = "test_a_0007"
    frame.to_csv(world["rating_set"], index=False)

    with pytest.raises(ValueError, match="hard rule 4"):
        build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])


def test_an_unscored_rating_image_is_named(world) -> None:
    path = world["runs_dir"] / "scores_val_a_lora.parquet"
    frame = pd.read_parquet(path)
    frame.iloc[1:].to_parquet(path, index=False)

    with pytest.raises(ValueError, match="no scored row"):
        build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])


def test_a_missing_scored_table_points_at_make_score(tmp_path) -> None:
    with pytest.raises(ValueError, match="make score"):
        load_scored_sets(["val_a_lora"], tmp_path)


# --------------------------------------------------------------------------- #
# fitting


def test_the_fit_recovers_positive_weights(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    params, report = fit_params(table.rows("calib"), git_commit="abc123")

    assert params.features == list(FEATURES)
    assert all(w > 0 for w in params.weights), "every signal should push toward publishable"
    assert params.git_commit == "abc123"
    assert 0.0 < report["calib_f1"] <= 1.0
    assert report["n_calib_base_images"] == 20


def test_the_clipscore_denominator_is_the_calib_base_median(world) -> None:
    """Fitted, so it comes from calib only -- never from the test G0 set."""
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    calib = table.rows("calib")
    expected = float(np.median(calib[calib["source"] == "base"]["clipscore"]))

    params, _ = fit_params(calib)

    assert params.clipscore_base_median == pytest.approx(expected)
    heldout_base = table.rows("heldout")
    heldout_median = float(np.median(heldout_base[heldout_base["source"] == "base"]["clipscore"]))
    assert params.clipscore_base_median != pytest.approx(heldout_median)


def test_params_round_trip_through_json(world, tmp_path) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    params, _ = fit_params(table.rows("calib"))
    path = params.save(tmp_path / "params.json")

    assert EvaluatorParams.load(path) == params


def test_calibration_with_no_base_images_is_refused(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    calib = table.rows("calib")

    with pytest.raises(ValueError, match="no base-model images"):
        fit_params(calib[calib["source"] != "base"])


def test_one_sided_labels_are_refused(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    calib = table.rows("calib")
    calib["publishable_majority"] = 1

    with pytest.raises(ValueError, match="same publishable label"):
        fit_params(calib)


def test_a_constant_signal_is_refused(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    calib = table.rows("calib")
    calib["palette"] = 0.7

    with pytest.raises(ValueError, match=r"\['palette'\] are constant"):
        fit_params(calib)


# --------------------------------------------------------------------------- #
# threshold selection


def test_the_threshold_scores_the_deployed_rule_including_the_gates() -> None:
    """Tuning tau on the score alone would raise it to catch images the text and
    safety gates already reject, and the deployed threshold would be too strict."""
    #                     ok   ok   ok   TEXT SAFE TEXT  ok
    scores = np.array([0.1, 0.2, 1.0, 1.1, 1.2, 1.3, 1.4])
    labels = np.array([0,   0,   1,   0,   0,   0,   1])
    ok = np.array([True, True, True, False, False, False, True])

    with_gates = choose_threshold(scores, ok, labels)
    score_only = choose_threshold(scores, np.ones(len(scores), dtype=bool), labels)

    # Knowing the gates reject the three high-scoring negatives, tau can sit at
    # 1.0 and catch both publishable images.
    assert with_gates.threshold == pytest.approx(1.0)
    assert with_gates.f1 == 1.0
    # Blind to them, F1 is best by climbing above all three -- losing a real
    # positive to a stricter threshold than the deployed rule ever needed.
    assert score_only.threshold == pytest.approx(1.4)
    assert score_only.recall == 0.5


def test_the_threshold_maximizes_f1() -> None:
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    labels = np.array([0, 0, 1, 1])
    ok = np.ones(4, dtype=bool)

    choice = choose_threshold(scores, ok, labels)

    assert choice.threshold == pytest.approx(2.0)
    assert (choice.precision, choice.recall, choice.f1) == (1.0, 1.0, 1.0)
    assert choice.n_candidates == 4


def test_ties_break_toward_precision() -> None:
    """Two thresholds with the same F1: take the one that is wrong less often."""
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 0, 1, 1])
    ok = np.ones(5, dtype=bool)

    choice = choose_threshold(scores, ok, labels)

    assert choice.threshold == pytest.approx(3.0)
    assert choice.precision == 1.0


# --------------------------------------------------------------------------- #
# agreement


def test_agreement_reads_sixty_heldout_images(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    params, _ = fit_params(table.rows("calib"))

    stats = agreement(table.rows("heldout"), params, n_resamples=FAST)

    assert stats["spearman_heldout"]["n"] == 60
    assert stats["spearman_heldout"]["low"] <= stats["spearman_heldout"]["point"]
    assert stats["spearman_heldout"]["point"] <= stats["spearman_heldout"]["high"]
    assert stats["spearman_heldout"]["point"] > 0.5, "signals track the raters in this fixture"
    assert 0.5 < stats["auroc_heldout"] <= 1.0
    assert 0.0 <= stats["precision_at_tau"] <= 1.0


def test_auroc_is_absent_when_every_heldout_label_agrees(world) -> None:
    table = build_rating_table(world["rating_set"], world["ratings"], world["runs_dir"])
    params, _ = fit_params(table.rows("calib"))
    heldout = table.rows("heldout")
    heldout["publishable_majority"] = 1

    assert agreement(heldout, params, n_resamples=FAST)["auroc_heldout"] is None


# --------------------------------------------------------------------------- #
# LoRA vs base


def _test_frames(world):
    return (
        load_scored_sets(["test_a_base"], world["runs_dir"]),
        load_scored_sets(["test_a_lora"], world["runs_dir"]),
    )


def test_the_pairing_refuses_different_seeds(world) -> None:
    """Hard rule 5: a seed difference would make the gain partly luck."""
    base, lora = _test_frames(world)
    lora.loc[3, "seed"] = lora.loc[3, "seed"] + 1

    with pytest.raises(ValueError, match="different seeds"):
        paired_table(base, lora)


def test_the_pairing_refuses_disjoint_prompts(world) -> None:
    base, lora = _test_frames(world)
    lora["prompt_id"] = lora["prompt_id"] + "_other"

    with pytest.raises(ValueError, match="share no prompt ids"):
        paired_table(base, lora)


def test_lora_beats_base_on_the_paired_pass_rate(world, tmp_path) -> None:
    paths = _calibrate(world, tmp_path)
    params = EvaluatorParams.load(paths["params"])
    base, lora = _test_frames(world)

    metrics, pair = compare_lora_vs_base(base, lora, params, n_resamples=FAST)

    assert metrics["n_prompts"] == len(pair) == 60
    assert metrics["pass_lora"]["point"] > metrics["pass_base"]["point"]
    assert metrics["pass_diff"]["diff"] > 0
    assert metrics["pass_diff"]["significant"] is True
    assert metrics["signals_lora"]["style_mean"] > metrics["signals_base"]["style_mean"]


def test_the_clip_ratio_is_a_ratio_of_means(world, tmp_path) -> None:
    params = EvaluatorParams.load(_calibrate(world, tmp_path)["params"])
    base, lora = _test_frames(world)

    metrics, _ = compare_lora_vs_base(base, lora, params, n_resamples=FAST)
    pair = paired_table(apply_params(base, params), apply_params(lora, params))
    expected = pair["clipscore_lora"].mean() / pair["clipscore_base"].mean()

    assert metrics["clip_ratio"]["point"] == pytest.approx(expected)
    assert metrics["clip_ratio_drop_pct"] == pytest.approx((1 - expected) * 100)


def test_the_clip_drop_is_positive_when_the_adapter_costs_alignment(tmp_path) -> None:
    """The realistic trade: the LoRA buys brand fit and pays prompt alignment.

    The cost is set well above the fixture's own CLIPScore lift, so the sign of
    the drop is a property of the arithmetic rather than of the random draw.
    """
    world = build_calibration_world(tmp_path, clip_cost=3.0)
    params = EvaluatorParams.load(_calibrate(world, tmp_path)["params"])
    base, lora = _test_frames(world)

    metrics, _ = compare_lora_vs_base(base, lora, params, n_resamples=FAST)

    assert metrics["clip_ratio"]["point"] < 1.0
    assert metrics["clip_ratio_drop_pct"] > 0
    assert metrics["clip_ratio"]["high"] < 1.0, "the interval excludes no change"


def test_the_macro_file_pools_both_brands(world, tmp_path) -> None:
    params = EvaluatorParams.load(_calibrate(world, tmp_path)["params"])
    pairs = []
    for brand in ("a", "b"):
        _, pair = compare_lora_vs_base(
            load_scored_sets([f"test_{brand}_base"], world["runs_dir"]),
            load_scored_sets([f"test_{brand}_lora"], world["runs_dir"]),
            params, n_resamples=FAST,
        )
        pairs.append(pair)

    macro = macro_lora_vs_base(pairs, n_resamples=FAST)

    assert macro["n_prompts"] == 120
    assert macro["brands"] == ["a", "b"]
    assert macro["pass_diff"]["n"] == 120


# --------------------------------------------------------------------------- #
# end to end


def test_calibrate_writes_the_params_and_the_agreement(world, tmp_path) -> None:
    written = _calibrate(world, tmp_path)

    assert written["params"].exists() and written["agreement"].exists()
    metrics = _metrics(written["agreement"])
    assert metrics["n_rated_images"] == 120
    assert metrics["n_calib"] == metrics["n_heldout"] == 60
    assert metrics["n_raters"] == 3
    assert "krippendorff_alpha" in metrics
    assert metrics["spearman_heldout"]["n"] == 60


def test_the_test_sets_cannot_be_scored_before_the_params_are_frozen(world, tmp_path) -> None:
    with pytest.raises(NotCalibratedError, match="make calibrate"):
        EvaluatorParams.load(tmp_path / "results" / "evaluator_params.json")

    _calibrate(world, tmp_path)
    params = EvaluatorParams.load(tmp_path / "results" / "evaluator_params.json")

    assert run_comparisons(
        ["a", "b"], params, CONFIG, runs_dir=world["runs_dir"],
        results_dir=tmp_path / "results", n_resamples=FAST,
    )


def test_the_resume_placeholders_resolve(world, tmp_path) -> None:
    """docs/07 §1 reads these exact dotted paths; a rename here breaks the resume."""
    _calibrate(world, tmp_path)
    params = EvaluatorParams.load(tmp_path / "results" / "evaluator_params.json")
    run_comparisons(["a", "b"], params, CONFIG, runs_dir=world["runs_dir"],
                    results_dir=tmp_path / "results", n_resamples=FAST)

    macro = _metrics(tmp_path / "results" / "lora_vs_base_macro.json")
    agree = _metrics(tmp_path / "results" / "evaluator_agreement.json")

    for value in (
        macro["pass_base"]["point"], macro["pass_lora"]["point"],
        macro["pass_diff"]["diff"], macro["clip_ratio_drop_pct"],
        agree["spearman_heldout"]["point"], agree["krippendorff_alpha"],
        agree["n_rated_images"],
    ):
        assert isinstance(value, (int, float))


def test_results_json_is_strictly_parseable(world, tmp_path) -> None:
    """Hard rule 1: results/*.json is the only route a metric takes to disk,
    so it has to be readable by something other than Python."""
    _calibrate(world, tmp_path)
    for path in (tmp_path / "results").glob("*.json"):
        json.loads(path.read_text(), parse_constant=_no_constants)


def _no_constants(name: str):
    raise AssertionError(f"results JSON contains the non-standard token {name}")


# --------------------------------------------------------------------------- #
# CLI


def test_main_writes_every_file(world, tmp_path, capsys) -> None:
    code = main([
        "--rating-set", str(world["rating_set"]),
        "--ratings", str(world["ratings"]),
        "--runs-dir", str(world["runs_dir"]),
        "--results-dir", str(tmp_path / "results"),
        "--config", str(_config(tmp_path)),
        "--resamples", str(FAST),
    ])

    assert code == 0
    names = sorted(p.name for p in (tmp_path / "results").glob("*.json"))
    assert names == [
        "evaluator_agreement.json", "evaluator_params.json",
        "lora_vs_base_a.json", "lora_vs_base_b.json", "lora_vs_base_macro.json",
    ]
    assert "make score" in capsys.readouterr().out


def test_main_can_stop_before_the_test_sets(world, tmp_path) -> None:
    code = main([
        "--rating-set", str(world["rating_set"]), "--ratings", str(world["ratings"]),
        "--runs-dir", str(world["runs_dir"]), "--results-dir", str(tmp_path / "results"),
        "--config", str(_config(tmp_path)), "--resamples", str(FAST), "--skip-comparisons",
    ])

    assert code == 0
    assert not (tmp_path / "results" / "lora_vs_base_macro.json").exists()


def test_main_reports_missing_ratings(tmp_path, capsys) -> None:
    code = main([
        "--rating-set", str(tmp_path / "rating_set.csv"),
        "--ratings", str(tmp_path / "ratings.csv"),
        "--config", str(_config(tmp_path)),
    ])

    assert code == 1
    assert "ERROR" in capsys.readouterr().err


def _config(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "brands": ["a", "b"],
        "evaluator": {"params_file": str(tmp_path / "results" / "evaluator_params.json")},
    }))
    return path
