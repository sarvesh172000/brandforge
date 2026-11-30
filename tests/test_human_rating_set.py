"""T07: the 120-image rating set (docs/02 §3.6).

The plan is the only thing standing between the human study and two silent
failures: a test prompt leaking into threshold tuning (hard rule 4), and a
calib/heldout split that is not stratified, which would fit the threshold
against an easier negative class than agreement is reported on.

Every image here is a 64px stub from `StubPipe`; what is under test is the
allocation, the split, the CSV contract and which adapter rendered what.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from brandforge.common.sidecar import Sidecar
from brandforge.data import prompts as prompts_mod
from brandforge.gen.pipeline import SdxlGenerator
from brandforge.human.rating_set import (
    PER_BRAND_SOURCES,
    SPLITS,
    RatingItem,
    assign_splits,
    build_plan,
    build_spotcheck_set,
    generate_plan_images,
    main,
    missing_images,
    plan_brand,
    plan_summary,
    read_set,
    set_dir_name,
    verify_against_sidecars,
    verify_plan,
    write_set,
)
from tests.fixtures.stub_backends import StubPipe
from tests.fixtures.synthetic_kit import build_prompt_project

SMALL = {"base": 2, "lora": 3, "cross": 1}


def _project(tmp_path: Path, *, n_val: int, n_test: int = 4) -> tuple[Path, Path, Path]:
    """Two brands with val/test prompt files on disk. Returns (brands, config, prompts)."""
    brands_dir, config_path = build_prompt_project(
        tmp_path, brands=("a", "b"), slot_size=12, n_val=n_val, n_test=n_test
    )
    prompts_dir = tmp_path / "prompts"
    prompts_mod.build(brands_dir, config_path, prompts_dir)
    return brands_dir, config_path, prompts_dir


def _plan(tmp_path: Path, *, n_val: int = 40, counts=None, seed: int = 0) -> list[RatingItem]:
    _, _, prompts_dir = _project(tmp_path, n_val=n_val)
    return build_plan(
        ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen",
        counts=counts, seed=seed,
    )


# --------------------------------------------------------------------------- #
# shape


def test_the_plan_matches_the_design(tmp_path: Path) -> None:
    """20 base + 30 LoRA + 10 cross per brand, 60 calib / 60 heldout."""
    items = _plan(tmp_path)
    summary = plan_summary(items)

    assert summary["total"] == 120
    assert summary["brand_a"] == summary["brand_b"] == 60
    assert summary["source_base"] == 40
    assert summary["source_lora"] == 60
    assert summary["source_cross"] == 20
    assert summary["split_calib"] == summary["split_heldout"] == 60
    verify_plan(items)


def test_every_rating_image_comes_from_a_val_prompt(tmp_path: Path) -> None:
    """Hard rule 4: the 200 test prompts per brand never tune anything."""
    assert all(i.prompt_id.startswith("val_") for i in _plan(tmp_path))


def test_no_prompt_is_used_twice_in_the_same_source(tmp_path: Path) -> None:
    """Otherwise two rated items would be the same image under two ids."""
    items = _plan(tmp_path)
    pairs = [(i.board_brand, i.source, i.prompt_id) for i in items]

    assert len(set(pairs)) == len(pairs)


def test_no_prompt_is_used_more_than_twice(tmp_path: Path) -> None:
    """60 slots over 40 prompts forces 20 repeats; a third sighting is a bug."""
    items = _plan(tmp_path)
    for brand in ("a", "b"):
        used = [i.prompt_id for i in items if i.board_brand == brand]
        assert max(used.count(p) for p in set(used)) == 2
        assert len(set(used)) == 40


def test_each_item_points_at_its_own_image(tmp_path: Path) -> None:
    paths = [i.image_path for i in _plan(tmp_path)]
    assert len(set(paths)) == len(paths)


def test_cross_items_carry_the_other_brands_adapter(tmp_path: Path) -> None:
    for item in _plan(tmp_path):
        if item.source == "cross":
            assert item.adapter_brand != item.board_brand
            assert item.prompt_id.startswith(f"val_{item.board_brand}_")
            assert item.mode == "lora"
        elif item.source == "lora":
            assert item.adapter_brand == item.board_brand
        else:
            assert item.adapter_brand == ""
            assert item.mode == "base"


def test_set_dir_keeps_cross_images_out_of_the_plain_val_sets() -> None:
    assert set_dir_name("a", "base", "") == "val_a_base"
    assert set_dir_name("a", "lora", "a") == "val_a_lora"
    assert set_dir_name("a", "cross", "b") == "val_a_cross_b"


def test_the_plan_is_deterministic_and_seed_sensitive(tmp_path: Path) -> None:
    first = _plan(tmp_path, seed=0)
    again = _plan(tmp_path, seed=0)
    other = _plan(tmp_path, seed=7)

    assert [i.item_id for i in first] == [i.item_id for i in again]
    assert [i.item_id for i in first] != [i.item_id for i in other]


def test_the_plan_records_the_seed_from_the_prompt_file(tmp_path: Path) -> None:
    """Matched comparisons (hard rule 5) need the seed to come from prompts/."""
    _, _, prompts_dir = _project(tmp_path, n_val=40)
    records = {r["id"]: r for r in prompts_mod.read_jsonl(prompts_dir / "val_a.jsonl")}
    items = build_plan(["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "gen")

    for item in items:
        if item.board_brand == "a":
            assert item.seed == records[item.prompt_id]["seeds"][0]


# --------------------------------------------------------------------------- #
# split


def test_the_split_is_stratified_by_brand_and_source(tmp_path: Path) -> None:
    items = _plan(tmp_path)
    groups: dict[tuple[str, str], list[str]] = {}
    for item in items:
        groups.setdefault((item.board_brand, item.source), []).append(item.split)

    assert len(groups) == 6
    for key, splits in groups.items():
        calib = splits.count("calib")
        assert calib == len(splits) - calib == PER_BRAND_SOURCES[key[1]] // 2


def test_odd_groups_leave_the_two_halves_equal(tmp_path: Path) -> None:
    """A 3-item group cannot split in half; the remainders must still cancel,
    or heldout -- the only half agreement may be reported on -- ends up smaller."""
    items = _plan(tmp_path, n_val=4, counts=SMALL)
    summary = plan_summary(items)

    assert summary["split_calib"] == summary["split_heldout"] == summary["total"] // 2
    for brand in ("a", "b"):
        for source, size in SMALL.items():
            splits = [i.split for i in items if i.board_brand == brand and i.source == source]
            assert len(splits) == size
            assert abs(splits.count("calib") - splits.count("heldout")) == size % 2


def test_assign_splits_is_deterministic() -> None:
    items = [
        RatingItem(f"a_lora_val_a_{i:04d}", "a", "lora", "a", "lora", f"val_a_{i:04d}", i, f"x/{i}.png")
        for i in range(10)
    ]
    first = {i.item_id: i.split for i in assign_splits(items, seed=3)}
    again = {i.item_id: i.split for i in assign_splits(items, seed=3)}

    assert first == again
    assert set(first.values()) == set(SPLITS)


# --------------------------------------------------------------------------- #
# refusals


def test_a_source_bigger_than_the_val_set_is_refused() -> None:
    with pytest.raises(ValueError, match="only 5 val prompts exist"):
        plan_brand([f"val_a_{i:04d}" for i in range(5)], "a", "b", counts={"lora": 6})


def test_counts_that_force_a_third_use_are_refused() -> None:
    with pytest.raises(ValueError, match="three times"):
        plan_brand(
            [f"val_a_{i:04d}" for i in range(4)], "a", "b",
            counts={"base": 4, "lora": 4, "cross": 1},
        )


def test_build_plan_needs_two_brands_to_make_cross_items(tmp_path: Path) -> None:
    _, _, prompts_dir = _project(tmp_path, n_val=40)
    with pytest.raises(ValueError, match="exactly 2 brands"):
        build_plan(["a"], prompts_dir=prompts_dir)


def test_verify_plan_catches_a_test_prompt(tmp_path: Path) -> None:
    items = _plan(tmp_path)
    items[0] = replace(items[0], prompt_id="test_a_0003")

    with pytest.raises(ValueError, match="non-val prompts"):
        verify_plan(items)


def test_verify_plan_catches_an_unstratified_split(tmp_path: Path) -> None:
    items = _plan(tmp_path)
    items = [replace(i, split="calib") for i in items]

    with pytest.raises(ValueError, match="halves must match"):
        verify_plan(items)


def test_verify_plan_catches_a_duplicate_item(tmp_path: Path) -> None:
    items = _plan(tmp_path)
    items[1] = replace(items[1], item_id=items[0].item_id)

    with pytest.raises(ValueError, match="duplicate rating items"):
        verify_plan(items)


def test_build_plan_refuses_a_prompt_file_holding_test_rows(tmp_path: Path) -> None:
    _, _, prompts_dir = _project(tmp_path, n_val=40)
    path = prompts_dir / "val_a.jsonl"
    path.write_text(path.read_text() + (prompts_dir / "test_a.jsonl").read_text().splitlines()[0] + "\n")

    with pytest.raises(ValueError, match="hard rule 4"):
        build_plan(["a", "b"], prompts_dir=prompts_dir)


# --------------------------------------------------------------------------- #
# CSV


def test_the_csv_round_trips(tmp_path: Path) -> None:
    items = _plan(tmp_path)
    path = write_set(items, tmp_path / "human" / "rating_set.csv")

    assert read_set(path) == sorted(items, key=lambda i: i.item_id)
    assert path.read_text().splitlines()[0].startswith("item_id,board_brand,source")


def test_read_set_names_the_wrong_columns(tmp_path: Path) -> None:
    path = tmp_path / "rating_set.csv"
    path.write_text("item_id,board_brand\nx,a\n")

    with pytest.raises(ValueError, match="missing"):
        read_set(path)


def test_read_set_points_at_the_builder_when_the_file_is_absent(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rating_set --build"):
        read_set(tmp_path / "nope.csv")


# --------------------------------------------------------------------------- #
# generation


def _generate(tmp_path: Path, items: list[RatingItem], brands_dir: Path, prompts_dir: Path, **kw):
    pipe = StubPipe()
    generator = SdxlGenerator(pipe, brands_dir=brands_dir, sync=lambda: None, clock=lambda: 0.0)
    for brand in ("a", "b"):
        pipe.loaded.append((f"lora_{brand}", f"brand_{brand}"))
        generator._loaded_adapters.add(f"brand_{brand}")
    written = generate_plan_images(
        items, prompts_dir=prompts_dir, generator=generator, brands_dir=brands_dir, **kw
    )
    return pipe, written


def test_generation_renders_exactly_the_planned_images(tmp_path: Path) -> None:
    brands_dir, _, prompts_dir = _project(tmp_path, n_val=4)
    items = build_plan(
        ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen", counts=SMALL
    )
    pipe, written = _generate(tmp_path, items, brands_dir, prompts_dir)

    assert sum(written.values()) == len(items) == 12
    assert missing_images(items) == []
    assert sorted(written) == [
        "val_a_base", "val_a_cross_b", "val_a_lora",
        "val_b_base", "val_b_cross_a", "val_b_lora",
    ]
    assert sum(len(c["prompt"]) for c in pipe.calls) == 12


def test_a_cross_image_is_sent_the_other_brands_trigger(tmp_path: Path) -> None:
    """The point of a cross item: brand B's LoRA, fired by its own token, on
    brand A's requested content. Left on A's trigger the adapter barely
    activates and the item degenerates into a second base image."""
    brands_dir, _, prompts_dir = _project(tmp_path, n_val=4)
    items = [
        i for i in build_plan(
            ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen", counts=SMALL
        )
        if i.board_brand == "a" and i.source == "cross"
    ]
    pipe, _ = _generate(tmp_path, items, brands_dir, prompts_dir)

    sent = [p for call in pipe.calls for p in call["prompt"]]
    assert sent and all(p.startswith("synb style, ") for p in sent)
    assert pipe.adapters == {"brand_b": 1.0}

    car = Sidecar.read(Path(items[0].image_path).with_suffix(".json"))
    assert (car.brand, car.prompt_id) == ("b", items[0].prompt_id)
    assert verify_against_sidecars(items) == []


def test_a_base_image_is_sent_no_trigger(tmp_path: Path) -> None:
    brands_dir, _, prompts_dir = _project(tmp_path, n_val=4)
    items = [
        i for i in build_plan(
            ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen", counts=SMALL
        )
        if i.source == "base"
    ]
    pipe, _ = _generate(tmp_path, items, brands_dir, prompts_dir)

    sent = [p for call in pipe.calls for p in call["prompt"]]
    assert sent and not any("style," in p for p in sent)
    assert pipe.lora_enabled is False


def test_generation_resumes_instead_of_redoing_work(tmp_path: Path) -> None:
    brands_dir, _, prompts_dir = _project(tmp_path, n_val=4)
    items = build_plan(
        ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen", counts=SMALL
    )
    _generate(tmp_path, items, brands_dir, prompts_dir)
    pipe, written = _generate(tmp_path, items, brands_dir, prompts_dir)

    assert sum(written.values()) == 0
    assert pipe.calls == []


def test_a_stale_image_is_caught_before_a_rater_sees_it(tmp_path: Path) -> None:
    """Prompts rebuilt, images not: the rater would rate last week's picture."""
    brands_dir, _, prompts_dir = _project(tmp_path, n_val=4)
    items = build_plan(
        ["a", "b"], prompts_dir=prompts_dir, gen_dir=tmp_path / "runs" / "gen", counts=SMALL
    )
    _generate(tmp_path, items, brands_dir, prompts_dir)
    assert verify_against_sidecars(items) == []

    stale = replace(items[0], seed=items[0].seed + 1)
    problems = verify_against_sidecars([stale])
    assert len(problems) == 1
    assert "sidecar seed" in problems[0]

    Path(items[1].image_path).with_suffix(".json").unlink()
    assert "no sidecar" in verify_against_sidecars([items[1]])[0]


# --------------------------------------------------------------------------- #
# spot-check set


def _accepted(brand: str, n: int) -> list[Sidecar]:
    return [
        Sidecar(
            image=f"test_{brand}_{i:04d}.png", prompt_id=f"test_{brand}_{i:04d}", brand=brand,
            split="test", mode="lora", prompt="a thing", prompt_sent="t, a thing",
            negative_prompt="text", seed=100 + i, steps=30, cfg=6.0, gpu_s=1.0,
        )
        for i in range(n)
    ]


def test_the_spotcheck_set_takes_25_accepted_images_per_brand() -> None:
    items = build_spotcheck_set(_accepted("a", 60) + _accepted("b", 60), Path("runs/loop/accepted"))
    summary = plan_summary(items)

    assert summary["total"] == 50
    assert summary["brand_a"] == summary["brand_b"] == 25
    assert all(i.source == "accepted" and i.split == "spotcheck" for i in items)
    assert all(i.prompt_id.startswith("test_") for i in items)
    assert len({i.item_id for i in items}) == 50


def test_the_spotcheck_set_is_deterministic() -> None:
    cars = _accepted("a", 40) + _accepted("b", 40)
    first = build_spotcheck_set(cars, Path("x"), seed=5)
    again = build_spotcheck_set(cars, Path("x"), seed=5)

    assert [i.item_id for i in first] == [i.item_id for i in again]


def test_too_few_accepted_images_is_refused_not_padded() -> None:
    with pytest.raises(ValueError, match="only 10 accepted images"):
        build_spotcheck_set(_accepted("a", 10) + _accepted("b", 30), Path("x"))


# --------------------------------------------------------------------------- #
# CLI


def test_main_refuses_to_write_a_set_whose_images_do_not_exist(tmp_path: Path, capsys) -> None:
    _, config_path, prompts_dir = _project(tmp_path, n_val=40)
    argv = [
        "--build", "--config", str(config_path), "--prompts-dir", str(prompts_dir),
        "--gen-dir", str(tmp_path / "runs" / "gen"), "--out", str(tmp_path / "rating_set.csv"),
    ]

    assert main(argv) == 1
    assert "do not exist yet" in capsys.readouterr().err
    assert not (tmp_path / "rating_set.csv").exists()


def test_main_writes_the_plan_when_asked_to_review_it(tmp_path: Path, capsys) -> None:
    _, config_path, prompts_dir = _project(tmp_path, n_val=40)
    out = tmp_path / "rating_set.csv"

    assert main([
        "--build", "--allow-missing-images", "--config", str(config_path),
        "--prompts-dir", str(prompts_dir), "--gen-dir", str(tmp_path / "gen"), "--out", str(out),
    ]) == 0
    assert "total=120" in capsys.readouterr().out
    assert len(read_set(out)) == 120
