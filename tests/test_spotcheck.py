"""T11: the blind spot-check of delivered images (docs/04 §2, §3).

This is the number that answers "your loop passes its own evaluator, so why
should I believe the pass rate". Two things have to be true for it to mean
anything, and both are tested here: the images rated are the ones the system
actually delivered, and an item counts only once at least two people have
judged it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from brandforge.common.sidecar import Sidecar
from brandforge.human.rating_app import RATING_COLUMNS
from brandforge.human.rating_set import read_set as read_rating_set
from brandforge.human.spotcheck import (
    MIN_RATERS,
    accepted_sidecars,
    build_set,
    main,
    rater_agreement,
    spotcheck_metrics,
)
from tests.fixtures.synthetic_kit import photo_like

BRANDS = ("a", "b")
RATERS = ("r1", "r2", "r3")


def _accepted(tmp_path: Path, *, per_brand: int = 30, brands=BRANDS, split: str = "test") -> Path:
    """A loop `accepted/` directory per brand, as `link_accepted` leaves it."""
    loop_dir = tmp_path / "runs" / "loop"
    for brand in brands:
        directory = loop_dir / f"test_{brand}" / "accepted"
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(per_brand):
            prompt_id = f"{split}_{brand}_{index:04d}"
            photo_like(index, 32).save(directory / f"{prompt_id}.png")
            Sidecar(
                image=f"{prompt_id}.png", prompt_id=prompt_id, brand=brand, split=split,
                mode="lora", prompt="a thing on a rock", prompt_sent="syn style, a thing on a rock",
                negative_prompt="text", seed=1000 + index, steps=30, cfg=6.0, gpu_s=2.0,
                attempt=1 + index % 3,
            ).write(directory)
    return loop_dir


def _ratings(tmp_path: Path, items, votes: dict[str, list[int]] | None = None,
             *, default=(1, 1, 1)) -> Path:
    """A spot-check ratings CSV: `votes[item_id]` is one 0/1 per rater."""
    votes = votes or {}
    rows = []
    for item in items:
        for rater, vote in zip(RATERS, votes.get(item.item_id, default)):
            if vote is None:
                continue
            rows.append({
                "rater_id": rater, "item_id": item.item_id, "score": "",
                "publishable": vote, "note": "", "app_mode": "spotcheck",
                "order_index": 0, "seconds": 3.0, "rated_at": "2026-11-20T09:30:00+00:00",
            })
    path = tmp_path / "spotcheck_ratings.csv"
    pd.DataFrame(rows)[list(RATING_COLUMNS)].to_csv(path, index=False)
    return path


def _build(tmp_path, loop_dir, **kw):
    return build_set(list(BRANDS), loop_dir=loop_dir,
                     out_path=tmp_path / "spotcheck_set.csv", **kw)


# --------------------------------------------------------------------------- #
# the set


def test_the_set_takes_25_delivered_images_per_brand(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))

    assert len(items) == 50
    assert sorted(i.board_brand for i in items).count("a") == 25
    assert all(i.source == "accepted" and i.split == "spotcheck" for i in items)
    assert all(i.prompt_id.startswith("test_") for i in items)
    assert len({i.item_id for i in items}) == 50


def test_the_sample_is_deterministic_in_the_seed(tmp_path) -> None:
    loop_dir = _accepted(tmp_path)

    first = [i.item_id for i in _build(tmp_path, loop_dir, seed=1)]
    again = [i.item_id for i in _build(tmp_path, loop_dir, seed=1)]
    other = [i.item_id for i in _build(tmp_path, loop_dir, seed=2)]

    assert first == again
    assert first != other


def test_every_sampled_image_is_on_disk(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))

    assert all(Path(i.image_path).exists() for i in items)


def test_a_sidecar_naming_a_file_that_is_not_there_is_caught(tmp_path) -> None:
    """The failure mode this guards: the loop links an image accepted on
    attempt two under its delivered name, so a sidecar copied verbatim from the
    attempt directory would point at a file that is not in this one."""
    loop_dir = _accepted(tmp_path, per_brand=26)
    stray = loop_dir / "test_a" / "accepted" / "test_a_0000.png"
    stray.unlink()

    with pytest.raises(ValueError, match="do not exist"):
        _build(tmp_path, loop_dir)


def test_a_missing_accepted_directory_points_at_make_loop(tmp_path) -> None:
    with pytest.raises(ValueError, match="make loop"):
        accepted_sidecars("a", tmp_path / "runs" / "loop")


def test_val_images_in_the_accepted_directory_are_refused(tmp_path) -> None:
    """The spot-check reports on delivered test images, not a val rehearsal."""
    loop_dir = _accepted(tmp_path, split="val")

    with pytest.raises(ValueError, match="delivered"):
        accepted_sidecars("a", loop_dir)


def test_too_few_delivered_images_is_refused_not_padded(tmp_path) -> None:
    with pytest.raises(ValueError, match="only 10 accepted images"):
        _build(tmp_path, _accepted(tmp_path, per_brand=10))


def test_the_set_csv_round_trips(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))

    assert read_rating_set(tmp_path / "spotcheck_set.csv") == sorted(
        items, key=lambda i: i.item_id
    )


def test_the_set_is_built_from_the_loops_own_output(tmp_path) -> None:
    """The wiring that matters: T09 delivers, T11 rates exactly that."""
    from brandforge.data import prompts as prompts_mod
    from brandforge.data.kit import load_kit
    from brandforge.gen.pipeline import SdxlGenerator
    from brandforge.loop.regenerate import run_brand
    from tests.fixtures.loop_world import TEST_PARAMS, ScriptedScorer, Ticker
    from tests.fixtures.stub_backends import StubPipe
    from tests.fixtures.synthetic_kit import build_prompt_project

    brands_dir, config_path = build_prompt_project(
        tmp_path, brands=("a",), slot_size=12, n_val=4, n_test=6
    )
    prompts_mod.build(brands_dir, config_path, tmp_path / "prompts")
    generator = SdxlGenerator(StubPipe(), config={"brands": ["a"]}, brands_dir=brands_dir,
                              sync=lambda: None, clock=Ticker(0.5))
    generator._loaded_adapters.add("brand_a")

    outcome = run_brand(
        "a", tmp_path / "prompts" / "test_a.jsonl", tmp_path / "runs" / "loop" / "test_a",
        params=TEST_PARAMS,
        scorer=ScriptedScorer(plan={"test_a_0000": ["palette", "pass"]}, default="pass"),
        generator=generator, kit=load_kit("a", brands_dir), config={"brands": ["a"]},
        limit=4, sync=lambda: None, clock=Ticker(0.25),
    )
    assert len(outcome.accepted) == 4

    items = build_set(["a"], loop_dir=tmp_path / "runs" / "loop",
                      out_path=tmp_path / "set.csv", per_brand=4)

    assert len(items) == 4
    assert all(Path(i.image_path).exists() for i in items)
    # test_a_0000 was delivered by its second attempt; the set points at that file.
    delivered = next(i for i in items if i.prompt_id == "test_a_0000")
    assert "attempt2" in str(Path(delivered.image_path).resolve())
    assert Sidecar.read(Path(delivered.image_path).with_suffix(".json")).image == "test_a_0000.png"


# --------------------------------------------------------------------------- #
# the rate


def test_the_majority_rate_carries_a_wilson_interval(tmp_path) -> None:
    """40 of 50, against the closed form already checked in test_stats."""
    items = _build(tmp_path, _accepted(tmp_path))
    votes = {i.item_id: ([0, 0, 1] if n < 10 else [1, 1, 1]) for n, i in enumerate(sorted(
        items, key=lambda i: i.item_id))}
    ratings = _ratings(tmp_path, items, votes)

    metrics = spotcheck_metrics(items, ratings)

    assert metrics["publishable"]["successes"] == 40
    assert metrics["publishable"]["n"] == 50
    assert metrics["publishable"]["point"] == pytest.approx(0.8)
    assert metrics["publishable"]["low"] == pytest.approx(0.669629, abs=1e-5)
    assert metrics["publishable"]["high"] == pytest.approx(0.887562, abs=1e-5)
    assert metrics["n_rated"] == 50 and metrics["n_unrated"] == 0


def test_a_single_rater_does_not_make_a_majority(tmp_path) -> None:
    """docs/02 §3.6 asks for at least two; one vote is one person's opinion."""
    items = _build(tmp_path, _accepted(tmp_path))
    thin = sorted(items, key=lambda i: i.item_id)[:6]
    votes = {i.item_id: [1, None, None] for i in thin}
    ratings = _ratings(tmp_path, items, votes)

    metrics = spotcheck_metrics(items, ratings)

    assert metrics["min_raters"] == MIN_RATERS
    assert metrics["n_rated"] == 44
    assert metrics["n_unrated"] == 6
    assert metrics["publishable"]["n"] == 44


def test_a_split_vote_is_not_publishable(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))
    one = min(items, key=lambda i: i.item_id)
    ratings = _ratings(tmp_path, items, {one.item_id: [1, 0, 0]})

    metrics = spotcheck_metrics(items, ratings)

    assert metrics["publishable"]["successes"] == 49
    assert metrics["rejected_prompt_ids"] == [one.prompt_id]


def test_rates_are_reported_per_brand_as_well(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))
    votes = {i.item_id: ([0, 0, 1] if i.board_brand == "a" else [1, 1, 1]) for i in items}

    metrics = spotcheck_metrics(items, _ratings(tmp_path, items, votes))

    assert metrics["publishable_a"]["point"] == 0.0
    assert metrics["publishable_b"]["point"] == 1.0
    assert metrics["publishable"]["point"] == pytest.approx(0.5)


def test_unanimity_is_reported_beside_the_majority(tmp_path) -> None:
    """A 2-of-3 majority and a 3-of-3 one are different kinds of evidence."""
    items = sorted(_build(tmp_path, _accepted(tmp_path)), key=lambda i: i.item_id)
    votes = {i.item_id: [1, 1, 0] for i in items[:25]}

    metrics = spotcheck_metrics(items, _ratings(tmp_path, items, votes))

    assert metrics["publishable"]["point"] == 1.0
    assert metrics["unanimous_yes"] == pytest.approx(0.5)


def test_agreement_is_reported_for_the_binary_votes(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))
    metrics = spotcheck_metrics(items, _ratings(tmp_path, items, {}, default=(1, 1, 0)))

    assert metrics["n_raters"] == 3
    # r3 disagrees with both of the others on every image.
    assert metrics["pairwise_agreement"] == {"r1~r2": 1.0, "r1~r3": 0.0, "r2~r3": 0.0}
    assert metrics["mean_pairwise_agreement"] == pytest.approx(1 / 3)
    assert metrics["krippendorff_alpha_publishable"] is not None


def test_perfect_agreement_on_one_value_has_undefined_alpha(tmp_path) -> None:
    """Everyone says yes to everything: nothing varies, so alpha is undefined
    rather than 1.0, and it is reported as null instead of invented."""
    items = _build(tmp_path, _accepted(tmp_path))

    metrics = spotcheck_metrics(items, _ratings(tmp_path, items, {}))

    assert metrics["krippendorff_alpha_publishable"] is None
    assert metrics["mean_pairwise_agreement"] == 1.0


def test_no_ratings_yet_points_at_the_app(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))
    ratings = _ratings(tmp_path, items, {i.item_id: [1, None, None] for i in items})

    with pytest.raises(ValueError, match="make spotcheck-app"):
        spotcheck_metrics(items, ratings)


def test_an_empty_set_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="set is empty"):
        spotcheck_metrics([], tmp_path / "nope.csv")


def test_rater_agreement_handles_a_single_rater(tmp_path) -> None:
    items = _build(tmp_path, _accepted(tmp_path))
    ratings = _ratings(tmp_path, items, {i.item_id: [1, None, None] for i in items})

    stats = rater_agreement(ratings, [i.item_id for i in items])

    assert stats["n_raters"] == 1
    assert stats["pairwise_agreement"] == {}
    assert stats["mean_pairwise_agreement"] is None


# --------------------------------------------------------------------------- #
# CLI


def _config(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"brands": list(BRANDS), "gpu_usd_per_hour": 0.72}))
    return path


def test_main_builds_the_set_then_reports_on_it(tmp_path, capsys) -> None:
    loop_dir = _accepted(tmp_path)
    set_path = tmp_path / "spotcheck_set.csv"

    assert main([
        "--build", "--config", str(_config(tmp_path)), "--loop-dir", str(loop_dir),
        "--set", str(set_path),
    ]) == 0
    items = read_rating_set(set_path)
    ratings = _ratings(tmp_path, items, {
        i.item_id: [0, 0, 1] for i in sorted(items, key=lambda i: i.item_id)[:5]
    })

    assert main([
        "--report", "--config", str(_config(tmp_path)), "--set", str(set_path),
        "--ratings", str(ratings), "--results-dir", str(tmp_path / "results"),
    ]) == 0

    metrics = json.loads((tmp_path / "results" / "spotcheck.json").read_text())["metrics"]
    assert metrics["publishable"]["point"] == pytest.approx(0.9)
    assert len(metrics["rejected_prompt_ids"]) == 5
    assert "publishable 90.0%" in capsys.readouterr().out


def test_the_resume_placeholder_resolves(tmp_path) -> None:
    """docs/07 §1 reads `spotcheck` -> `metrics.publishable.point`."""
    items = _build(tmp_path, _accepted(tmp_path))
    metrics = spotcheck_metrics(items, _ratings(tmp_path, items, {}))

    assert isinstance(metrics["publishable"]["point"], float)


def test_main_needs_an_action(tmp_path) -> None:
    with pytest.raises(SystemExit):
        main(["--config", str(_config(tmp_path))])


def test_main_reports_a_missing_loop_run(tmp_path, capsys) -> None:
    assert main([
        "--build", "--config", str(_config(tmp_path)),
        "--loop-dir", str(tmp_path / "nothing"), "--set", str(tmp_path / "set.csv"),
    ]) == 1
    assert "make loop" in capsys.readouterr().err
