"""T06: checkpoint selection on val prompts (docs/02 §3.3).

The world here is three fake checkpoints and a scorer whose numbers are written
by the test, so each assertion is about the *rule* -- within 3% of base, highest
quality, ties to the earlier checkpoint -- rather than about what any model
would produce. One test drives the real generator with a stub pipeline, so the
adapter plumbing is exercised too.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from brandforge.data import prompts as prompts_mod
from brandforge.gen.pipeline import SELECTED_FILE, SdxlGenerator, resolve_lora_path
from brandforge.gen.select import (
    CLIP_TOLERANCE,
    WEIGHT_FILE,
    Checkpoint,
    apply_clip_constraint,
    default_scorer,
    discover_checkpoints,
    explain,
    main,
    provisional_quality,
    run,
    score_frame,
    select,
    write_selection,
)
from tests.fixtures.stub_backends import StubPipe, StubScheduler
from tests.fixtures.synthetic_kit import build_prompt_project

CONFIG = {
    "brands": ["a"],
    "generation": {
        "resolution": 64,
        "batch_size": 4,
        "modes": {"base": {"steps": 30, "cfg": 6.0}, "lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0}},
    },
}


def _write_checkpoints(lora_dir, brand="a", steps=(500, 1000, 1500)):
    root = lora_dir / f"lora_{brand}"
    for step in steps:
        path = root / f"checkpoint-{step}"
        path.mkdir(parents=True, exist_ok=True)
        (path / WEIGHT_FILE).write_bytes(b"fake lora weights")
    return root


@pytest.fixture
def world(tmp_path):
    brands_dir, config_path = build_prompt_project(tmp_path, brands=("a",), n_val=4, n_test=8)
    prompts_mod.build(brands_dir, config_path, tmp_path / "prompts")
    _write_checkpoints(tmp_path / "runs")
    return {
        "root": tmp_path,
        "brands_dir": brands_dir,
        "config_path": config_path,
        "prompts_dir": tmp_path / "prompts",
        "lora_dir": tmp_path / "runs",
        "gen_dir": tmp_path / "runs" / "gen",
        "results_dir": tmp_path / "results",
    }


def _frame(n=4, *, palette=0.8, style=0.8, clipscore=0.30, text_ok=True, safe_ok=True, gpu_s=1.0):
    return pd.DataFrame({
        "image": [f"p{i}.png" for i in range(n)],
        "prompt_id": [f"p{i}" for i in range(n)],
        "palette": [palette] * n,
        "style": [style] * n,
        "clipscore": [clipscore] * n,
        "text_ok": [text_ok] * n,
        "safe_ok": [safe_ok] * n,
        "gpu_s": [gpu_s] * n,
    })


def _scripted_scorer(by_set: dict[str, pd.DataFrame]):
    """Scores keyed by set-directory name, so a test writes each checkpoint's numbers."""
    seen = []

    def scorer(set_dir):
        seen.append(set_dir.name)
        return by_set[set_dir.name]

    scorer.seen = seen  # type: ignore[attr-defined]
    return scorer


def _generator(world):
    pipe = StubPipe(side=32)
    return SdxlGenerator(
        pipe, config=CONFIG, brands_dir=world["brands_dir"], lora_dir=world["lora_dir"],
        sync=lambda: None, lcm_scheduler=lambda _: StubScheduler(),
    ), pipe


# --------------------------------------------------------------------------- #
# candidates


def test_checkpoints_are_discovered_earliest_first(world) -> None:
    found = discover_checkpoints("a", world["lora_dir"])
    assert [c.step for c in found] == [500, 1000, 1500]
    assert all(c.path.name.startswith("checkpoint-") for c in found)


def test_a_checkpoint_without_weights_is_not_a_candidate(world) -> None:
    (world["lora_dir"] / "lora_a" / "checkpoint-1000" / WEIGHT_FILE).unlink()
    assert [c.step for c in discover_checkpoints("a", world["lora_dir"])] == [500, 1500]


def test_final_weights_are_the_candidate_when_checkpointing_was_off(tmp_path) -> None:
    root = tmp_path / "lora_a"
    root.mkdir(parents=True)
    (root / WEIGHT_FILE).write_bytes(b"w")
    found = discover_checkpoints("a", tmp_path)
    assert [c.step for c in found] == [None]
    assert found[0].label == "final"


def test_final_weights_are_not_a_second_candidate_beside_the_last_checkpoint(world) -> None:
    """They are the same weights; a duplicate would only buy a meaningless tie."""
    (world["lora_dir"] / "lora_a" / WEIGHT_FILE).write_bytes(b"w")
    assert [c.step for c in discover_checkpoints("a", world["lora_dir"])] == [500, 1000, 1500]


def test_no_checkpoints_names_make_train(world) -> None:
    import shutil

    shutil.rmtree(world["lora_dir"] / "lora_a")
    generator, _ = _generator(world)
    with pytest.raises(ValueError, match="make train BRAND=a"):
        run("a", generator=generator, scorer=_scripted_scorer({}), config=CONFIG,
            prompts_dir=world["prompts_dir"], gen_dir=world["gen_dir"], lora_dir=world["lora_dir"])


def test_missing_val_prompts_name_make_prompts(world) -> None:
    generator, _ = _generator(world)
    with pytest.raises(ValueError, match="make prompts"):
        run("a", generator=generator, scorer=_scripted_scorer({}), config=CONFIG,
            prompts_dir=world["root"] / "nowhere", gen_dir=world["gen_dir"],
            lora_dir=world["lora_dir"])


# --------------------------------------------------------------------------- #
# provisional quality


def test_quality_is_the_equal_weight_mean_of_palette_and_style() -> None:
    assert provisional_quality(_frame(palette=0.6, style=0.8)) == pytest.approx(0.7)


def test_a_gated_image_scores_zero_however_good_its_palette() -> None:
    """Text and NSFW are gates, not terms: a logo does not become acceptable
    because the colours were right."""
    frame = _frame(n=2, palette=1.0, style=1.0)
    frame.loc[0, "text_ok"] = False
    assert provisional_quality(frame) == pytest.approx(0.5)


def test_quality_of_an_empty_set_is_nan() -> None:
    assert pd.isna(provisional_quality(_frame(0)))


def test_score_frame_reports_the_gate_fail_rate(world) -> None:
    frame = _frame(n=4)
    frame.loc[0, "safe_ok"] = False
    score = score_frame(frame, Checkpoint(500, world["lora_dir"]))
    assert score.gate_fail_rate == pytest.approx(0.25)
    assert score.step == 500
    assert score.gpu_s == pytest.approx(4.0)


# --------------------------------------------------------------------------- #
# the rule


def _scores(spec, base_clip=0.30, tolerance=CLIP_TOLERANCE):
    """spec: {step: (quality, clipscore_mean)}."""
    scores = []
    for step, (quality, clip) in spec.items():
        frame = _frame(palette=quality, style=quality, clipscore=clip)
        scores.append(score_frame(frame, Checkpoint(step, Path(f"checkpoint-{step}"))))
    base = score_frame(_frame(clipscore=base_clip))
    return apply_clip_constraint(scores, base, tolerance=tolerance), base


def test_highest_quality_wins_among_eligible_checkpoints() -> None:
    scores, _ = _scores({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)})
    assert select(scores).step == 1000


def test_a_checkpoint_outside_the_clip_tolerance_is_not_eligible() -> None:
    """docs/02 §3.3: style gains that cost prompt alignment do not count."""
    scores, _ = _scores({500: (0.70, 0.30), 1000: (0.95, 0.26), 1500: (0.80, 0.295)})
    by_step = {s.step: s for s in scores}
    assert by_step[1000].eligible is False
    assert by_step[1500].eligible is True
    assert select(scores).step == 1500


def test_exactly_three_percent_down_is_still_eligible() -> None:
    scores, _ = _scores({500: (0.70, 0.30 * (1 - CLIP_TOLERANCE))})
    assert scores[0].eligible is True
    assert scores[0].clip_ratio == pytest.approx(1 - CLIP_TOLERANCE)


def test_ties_go_to_the_earlier_checkpoint() -> None:
    """Fewer steps on a few dozen images means less memorisation."""
    scores, _ = _scores({500: (0.80, 0.30), 1000: (0.80, 0.30), 1500: (0.80, 0.30)})
    assert select(scores).step == 500


def test_nothing_eligible_selects_nothing() -> None:
    scores, _ = _scores({500: (0.90, 0.20), 1000: (0.95, 0.21)})
    assert select(scores) is None


def test_the_explanation_quotes_the_best_ratio_and_a_fix() -> None:
    scores, base = _scores({500: (0.90, 0.20), 1000: (0.95, 0.21)})
    from brandforge.gen.select import Selection

    message = explain(Selection(brand="a", base=base, scores=scores, chosen=None))
    assert "70.0%" in message
    assert "configs/train.yaml" in message


# --------------------------------------------------------------------------- #
# the run


def _by_set(spec, *, base_clip=0.30, brand="a"):
    sets = {f"val_{brand}_base": _frame(clipscore=base_clip)}
    for step, (quality, clip) in spec.items():
        sets[f"val_{brand}_ckpt{step}"] = _frame(palette=quality, style=quality, clipscore=clip)
    return sets


def test_run_scores_every_checkpoint_against_one_base_set(world) -> None:
    generator, _ = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    selection = run(
        "a", generator=generator, scorer=scorer, config=CONFIG,
        prompts_dir=world["prompts_dir"], gen_dir=world["gen_dir"], lora_dir=world["lora_dir"],
        results_dir=world["results_dir"],
    )
    assert scorer.seen == ["val_a_base", "val_a_ckpt500", "val_a_ckpt1000", "val_a_ckpt1500"]
    assert selection.chosen.step == 1000


def test_every_checkpoint_sees_the_same_prompts_and_the_same_seeds(world) -> None:
    """Hard rule 5. A checkpoint that got easier prompts would win for free."""
    generator, pipe = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])

    seeds = [tuple(call["generator"]) for call in pipe.calls]
    assert len(set(seeds)) == 1, "every set must be generated at the same seeds"
    records = prompts_mod.read_jsonl(world["prompts_dir"] / "val_a.jsonl")
    assert list(seeds[0]) == [r["seeds"][0] for r in records]


def test_each_checkpoint_generates_through_its_own_adapter(world) -> None:
    generator, pipe = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])

    loaded = [name for _, name in pipe.loaded]
    assert loaded == ["brand_a_500", "brand_a_1000", "brand_a_1500"]
    assert "disable_lora" in pipe.events                      # the base set
    assert "set_adapters:brand_a_1500" in pipe.events
    # Weights came from the checkpoint directory, not from runs/lora_a.
    assert all("checkpoint-" in path for path, _ in pipe.loaded)


def test_the_base_set_is_generated_without_the_trigger(world) -> None:
    generator, pipe = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])
    base_call, lora_call = pipe.calls[0], pipe.calls[1]
    assert not any("syna style" in p for p in base_call["prompt"])
    assert all("syna style" in p for p in lora_call["prompt"])


def test_existing_images_are_not_regenerated(world) -> None:
    """Selection is 4 x 40 images on a GPU; an interrupted run must resume."""
    generator, pipe = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    kwargs = {
        "generator": generator, "scorer": scorer, "config": CONFIG,
        "prompts_dir": world["prompts_dir"], "gen_dir": world["gen_dir"],
        "lora_dir": world["lora_dir"], "results_dir": world["results_dir"],
    }
    run("a", **kwargs)
    first = len(pipe.calls)
    run("a", **kwargs)
    assert len(pipe.calls) == first, "a second run must generate nothing"


def test_the_choice_is_recorded_where_the_generator_reads_it(world) -> None:
    generator, _ = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.30)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])

    pointer = world["lora_dir"] / "lora_a" / SELECTED_FILE
    assert json.loads(pointer.read_text())["step"] == 1000
    assert resolve_lora_path("a", world["lora_dir"]).name == "checkpoint-1000"


def test_selection_leaves_every_checkpoint_on_disk(world) -> None:
    generator, _ = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.85, 0.30), 1000: (0.70, 0.30), 1500: (0.70, 0.30)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])
    for step in (500, 1000, 1500):
        assert (world["lora_dir"] / "lora_a" / f"checkpoint-{step}" / WEIGHT_FILE).exists()


def test_the_result_file_records_the_rule_and_every_candidate(world) -> None:
    generator, _ = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.70, 0.30), 1000: (0.85, 0.30), 1500: (0.80, 0.26)}))
    run("a", generator=generator, scorer=scorer, config=CONFIG, prompts_dir=world["prompts_dir"],
        gen_dir=world["gen_dir"], lora_dir=world["lora_dir"], results_dir=world["results_dir"])

    payload = json.loads((world["results_dir"] / "ckpt_selection_a.json").read_text())
    metrics = payload["metrics"]
    assert metrics["selected_step"] == 1000
    assert [c["step"] for c in metrics["checkpoints"]] == [500, 1000, 1500]
    assert metrics["quality_is_provisional"] is True
    assert "ties to the earlier checkpoint" in metrics["selection_rule"]
    assert metrics["n_eligible"] == 2
    assert payload["manifest"]["config_hash"]


def test_no_eligible_checkpoint_writes_the_result_and_no_pointer(world) -> None:
    """The run is a real finding, not a crash: the numbers are recorded, and
    nothing downstream is pointed at a checkpoint that failed the rule."""
    generator, _ = _generator(world)
    scorer = _scripted_scorer(_by_set({500: (0.90, 0.20), 1000: (0.95, 0.21), 1500: (0.95, 0.21)}))
    selection = run("a", generator=generator, scorer=scorer, config=CONFIG,
                    prompts_dir=world["prompts_dir"], gen_dir=world["gen_dir"],
                    lora_dir=world["lora_dir"], results_dir=world["results_dir"])
    assert selection.chosen is None
    payload = json.loads((world["results_dir"] / "ckpt_selection_a.json").read_text())
    assert payload["metrics"]["selected_step"] is None
    assert not (world["lora_dir"] / "lora_a" / SELECTED_FILE).exists()


def test_selection_does_not_decide_with_a_threshold(world) -> None:
    """Calibration has not run yet, so there is no threshold to decide with; the
    scorer must be called with params=None."""
    import brandforge.eval.run as eval_run

    calls = {}

    def fake_score_set(set_dir, **kwargs):
        calls.update(kwargs)
        return _frame()

    original = eval_run.score_set
    eval_run.score_set = fake_score_set
    try:
        default_scorer(world["brands_dir"], CONFIG)(world["gen_dir"] / "val_a_base")
    finally:
        eval_run.score_set = original
    assert calls["params"] is None


# --------------------------------------------------------------------------- #
# pointer handling


def test_a_pointer_at_a_deleted_checkpoint_names_make_select(world) -> None:
    score = score_frame(_frame(), Checkpoint(1000, world["lora_dir"] / "lora_a" / "checkpoint-1000"))
    write_selection("a", score, world["lora_dir"] / "lora_a" / "checkpoint-1000", world["lora_dir"])
    import shutil

    shutil.rmtree(world["lora_dir"] / "lora_a" / "checkpoint-1000")
    with pytest.raises(ValueError, match="make select"):
        resolve_lora_path("a", world["lora_dir"])


def test_an_unreadable_pointer_names_make_select(world) -> None:
    (world["lora_dir"] / "lora_a" / SELECTED_FILE).write_text("{not json")
    with pytest.raises(ValueError, match="make select"):
        resolve_lora_path("a", world["lora_dir"])


def test_without_a_pointer_the_final_weights_are_used(world) -> None:
    assert resolve_lora_path("a", world["lora_dir"]) == world["lora_dir"] / "lora_a"


# --------------------------------------------------------------------------- #
# CLI


def test_the_cli_reports_a_failed_selection_as_an_error(world, monkeypatch, capsys) -> None:
    import brandforge.gen.select as select_mod

    generator, _ = _generator(world)
    monkeypatch.setattr(select_mod, "SdxlGenerator", lambda **kwargs: generator)
    monkeypatch.setattr(
        select_mod, "default_scorer",
        lambda *a, **k: _scripted_scorer(_by_set({500: (0.9, 0.2), 1000: (0.9, 0.2), 1500: (0.9, 0.2)})),
    )
    code = main([
        "--brand", "a", "--config", str(world["config_path"]),
        "--brands-dir", str(world["brands_dir"]), "--prompts-dir", str(world["prompts_dir"]),
        "--gen-dir", str(world["gen_dir"]), "--lora-dir", str(world["lora_dir"]),
        "--results-dir", str(world["results_dir"]),
    ])
    assert code == 1
    assert (world["results_dir"] / "ckpt_selection_a.json").exists()
    assert "no checkpoint for brand 'a'" in capsys.readouterr().err
