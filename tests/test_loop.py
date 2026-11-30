"""T09: running the loop, logging it, resuming it and costing it.

The pipeline is a stub and the evaluator is scripted, so each test can say
"this request fails on palette twice, then passes" and check what the loop did
about it -- including what it actually sent to the pipeline on attempt 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from brandforge.data import prompts as prompts_mod
from brandforge.data.kit import load_kit
from brandforge.gen.pipeline import SdxlGenerator
from brandforge.loop.regenerate import (
    ATTEMPTS_LOG,
    AttemptRecord,
    best_attempt,
    loop_metrics,
    macro_metrics,
    main,
    read_log,
    run_brand,
    show_log,
)
from tests.fixtures.loop_world import TEST_PARAMS, ScriptedScorer, Ticker
from tests.fixtures.stub_backends import StubPipe
from tests.fixtures.synthetic_kit import PALETTE_WORDS, build_prompt_project

CONFIG = {
    "brands": ["a", "b"],
    "gpu_usd_per_hour": 0.72,
    "generation": {"modes": {"lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0}}},
    "loop": {"max_attempts": 3, "style_weight_step": 0.1, "style_weight_max": 1.2},
}


@pytest.fixture
def project(tmp_path):
    brands_dir, config_path = build_prompt_project(
        tmp_path, brands=("a", "b"), slot_size=12, n_val=4, n_test=6
    )
    prompts_mod.build(brands_dir, config_path, tmp_path / "prompts")
    return brands_dir, tmp_path / "prompts"


def _generator(brands_dir, pipe=None):
    pipe = pipe or StubPipe()
    generator = SdxlGenerator(pipe, config=CONFIG, brands_dir=brands_dir,
                              sync=lambda: None, clock=Ticker(0.5))
    for brand in ("a", "b"):
        generator._loaded_adapters.add(f"brand_{brand}")
    return generator, pipe


def _run(tmp_path, project, scorer, *, brand="a", limit=3, pipe=None, resume=True, **kw):
    brands_dir, prompts_dir = project
    generator, pipe = _generator(brands_dir, pipe)
    outcome = run_brand(
        brand,
        prompts_dir / f"test_{brand}.jsonl",
        tmp_path / "runs" / "loop" / f"test_{brand}",
        params=TEST_PARAMS,
        scorer=scorer,
        generator=generator,
        kit=load_kit(brand, brands_dir),
        config=CONFIG,
        limit=limit,
        resume=resume,
        sync=lambda: None,
        clock=Ticker(0.25),
        **kw,
    )
    return outcome, pipe


def _sent(pipe) -> list[str]:
    return [p for call in pipe.calls for p in call["prompt"]]


# --------------------------------------------------------------------------- #
# the happy path


def test_everything_accepted_on_the_first_attempt(tmp_path, project) -> None:
    outcome, pipe = _run(tmp_path, project, ScriptedScorer(default="pass"))

    assert len(outcome.accepted) == 3
    assert outcome.flagged == {}
    assert [r.attempt for r in outcome.log] == [1, 1, 1]
    assert len(pipe.calls) == 1, "one batch, one round"


def test_nothing_is_regenerated_once_a_request_is_accepted(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette", "pass"]}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    attempts = [r for r in outcome.log if r.prompt_id == "test_a_0001"]
    assert len(attempts) == 1
    assert len(scorer.calls) == 2, "two rounds, and the second holds one image"


# --------------------------------------------------------------------------- #
# the fixes, end to end


def test_a_palette_failure_retries_with_the_palette_words_appended(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette", "pass"]}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    first, second = (r for r in outcome.log if r.prompt_id == "test_a_0000")
    assert first.fail_reasons == ["palette"]
    assert "appended palette words" in first.next_fix
    assert second.prompt == first.prompt, "the request itself is never edited"
    assert second.prompt_extra == ", ".join(PALETTE_WORDS)
    assert ", ".join(PALETTE_WORDS) in second.prompt_sent
    assert second.passed


def test_a_style_failure_retries_at_a_higher_lora_weight(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["style", "style", "pass"]}, default="pass")
    outcome, pipe = _run(tmp_path, project, scorer)

    weights = [r.adapter_weight for r in outcome.log if r.prompt_id == "test_a_0000"]
    assert weights == [1.0, 1.1, 1.2]
    assert pipe.adapters == {"brand_a": 1.2}


def test_a_safety_failure_only_changes_the_seed(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["safety", "pass"]}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    first, second = (r for r in outcome.log if r.prompt_id == "test_a_0000")
    assert first.fail_reasons == ["safety"]
    assert second.seed != first.seed
    assert second.negative_prompt == first.negative_prompt
    assert second.adapter_weight == first.adapter_weight
    assert second.prompt_extra == first.prompt_extra


def test_each_attempt_uses_its_own_seed(tmp_path, project) -> None:
    """Hard rule 5's companion: a retry that reused the seed would redraw the
    same noise and, for a seed-sensitive failure, the same image."""
    scorer = ScriptedScorer(plan={"test_a_0000": ["safety", "safety", "pass"]}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    seeds = [r.seed for r in outcome.log if r.prompt_id == "test_a_0000"]
    assert len(set(seeds)) == 3


def test_requests_at_different_weights_are_generated_separately(tmp_path, project) -> None:
    """`set_adapters` is pipeline-wide, so a mixed batch would silently give one
    of the two groups the wrong LoRA weight."""
    scorer = ScriptedScorer(
        plan={"test_a_0000": ["style", "pass"], "test_a_0001": ["palette", "pass"]},
        default="pass",
    )
    _, pipe = _run(tmp_path, project, scorer)

    round_two = list(pipe.calls[1:])
    assert len(round_two) == 2, "one call per weight group"
    assert sorted(len(c["prompt"]) for c in round_two) == [1, 1]


# --------------------------------------------------------------------------- #
# giving up


def test_three_failures_flag_the_request_rather_than_looping(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette"] * 4}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    assert sorted(outcome.accepted) == ["test_a_0001", "test_a_0002"]
    assert sorted(outcome.flagged) == ["test_a_0000"]
    assert len([r for r in outcome.log if r.prompt_id == "test_a_0000"]) == 3


def test_a_flagged_request_delivers_its_best_attempt() -> None:
    def record(attempt, composite, text_ok=True):
        return AttemptRecord(
            prompt_id="p", brand="a", attempt=attempt, seed=attempt, adapter_weight=1.0,
            prompt="x", prompt_extra="", prompt_sent="t, x", negative_prompt="n",
            image=f"a{attempt}.png", gpu_s=1.0, eval_s=0.1, palette=0.5, style=0.5,
            clipscore=20.0, clipscore_norm=1.0, composite=composite, text_ok=text_ok,
            safe_ok=True, passed=False, fail_reasons=["palette"],
        )

    log = [record(1, 0.9, text_ok=False), record(2, -0.5), record(3, -0.1)]

    # The highest composite belongs to attempt 1, but a gate rejected it, and a
    # gate failure is not something a higher score makes up for.
    assert best_attempt(log, "p").attempt == 3


# --------------------------------------------------------------------------- #
# the log


def test_the_log_records_every_attempt_and_reads_back(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette", "pass"]}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)
    path = outcome.out_dir / ATTEMPTS_LOG

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(outcome.log) == 4
    assert read_log(path) == outcome.log
    assert all(set(row) == set(rows[0]) for row in rows)


def test_a_sample_of_attempt_logs_reads_sensibly(tmp_path, project) -> None:
    """T09's done-check, run as a test rather than read by eye."""
    scorer = ScriptedScorer(
        plan={"test_a_0000": ["palette", "pass"], "test_a_0001": ["style", "text", "pass"]},
        default="pass",
    )
    outcome, _ = _run(tmp_path, project, scorer)

    text = show_log(outcome.out_dir / ATTEMPTS_LOG, 10)

    assert "ACCEPT" in text and "retry" in text
    assert "palette:" in text and "appended palette words" in text
    assert "style:" in text and "LoRA weight 1.0 -> 1.1" in text
    assert "text:" in text and "strengthened negative prompt" in text
    assert "sent: syn" in text, "the log shows what the pipeline was actually given"


def test_accepted_images_are_gathered_in_one_place(tmp_path, project) -> None:
    """T11 rates these and `make sign` signs them; neither should have to walk
    three attempt directories to find out which image was delivered."""
    outcome, _ = _run(tmp_path, project, ScriptedScorer(
        plan={"test_a_0000": ["palette", "pass"]}, default="pass"))
    accepted_dir = outcome.out_dir / "accepted"

    images = sorted(p.name for p in accepted_dir.glob("*.png"))
    assert images == ["test_a_0000.png", "test_a_0001.png", "test_a_0002.png"]
    assert all((accepted_dir / f"{pid}.json").exists() for pid in outcome.accepted)
    # test_a_0000 was delivered by its second attempt, not its first.
    assert "attempt2" in str(Path(accepted_dir / "test_a_0000.png").resolve())


# --------------------------------------------------------------------------- #
# resuming


def test_resuming_regenerates_nothing(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette", "pass"]}, default="pass")
    first, _ = _run(tmp_path, project, scorer)

    again, pipe = _run(tmp_path, project, ScriptedScorer(default="safety"))

    assert pipe.calls == [], "no GPU work on a completed run"
    assert sorted(again.accepted) == sorted(first.accepted)
    assert len(again.log) == len(first.log)


def test_resuming_mid_run_continues_from_the_logged_state(tmp_path, project) -> None:
    """A crash after round 1 must not restart the loop at attempt 1, and the
    fixes it replays must be the ones the uninterrupted run would have applied."""
    plan = {"test_a_0000": ["palette", "pass"]}
    interrupted, _ = _run(tmp_path, project, ScriptedScorer(plan=plan, default="pass"),
                          max_attempts=1)
    assert sorted(interrupted.flagged) == ["test_a_0000"]

    resumed, pipe = _run(tmp_path, project, ScriptedScorer(plan=plan, default="pass"))

    assert sorted(resumed.accepted) == ["test_a_0000", "test_a_0001", "test_a_0002"]
    assert [r.attempt for r in resumed.log if r.prompt_id == "test_a_0000"] == [1, 2]
    assert ", ".join(PALETTE_WORDS) in _sent(pipe)[0], "the palette fix survived the restart"


def test_resuming_an_exhausted_request_does_not_give_it_a_fourth_try(tmp_path, project) -> None:
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette"] * 4}, default="pass")
    first, _ = _run(tmp_path, project, scorer)
    assert sorted(first.flagged) == ["test_a_0000"]

    again, pipe = _run(tmp_path, project, scorer)

    assert pipe.calls == []
    assert sorted(again.flagged) == ["test_a_0000"]
    assert len(again.log) == len(first.log)
    assert max(r.attempt for r in again.log) == 3


def test_no_resume_starts_over(tmp_path, project) -> None:
    scorer = ScriptedScorer(default="pass")
    _run(tmp_path, project, scorer)
    _, pipe = _run(tmp_path, project, scorer, resume=False)

    assert pipe.calls == [], "images on disk are still reused; only the log is ignored"


# --------------------------------------------------------------------------- #
# refusals


def test_too_few_seeds_points_at_the_prompt_config(tmp_path, project) -> None:
    _, prompts_dir = project
    path = prompts_dir / "test_a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["seeds"] = row["seeds"][:2]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    with pytest.raises(ValueError, match="seeds_per_prompt"):
        _run(tmp_path, project, ScriptedScorer(default="pass"))


def test_an_undecided_row_points_at_calibrate(tmp_path, project) -> None:
    from dataclasses import replace

    uncalibrated = replace(TEST_PARAMS, clipscore_base_median=None)
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)

    with pytest.raises(ValueError, match="make calibrate"):
        run_brand(
            "a", prompts_dir / "test_a.jsonl", tmp_path / "runs" / "loop" / "test_a",
            params=uncalibrated, scorer=ScriptedScorer(default="pass"), generator=generator,
            kit=load_kit("a", brands_dir), config=CONFIG, limit=2,
            sync=lambda: None, clock=Ticker(0.25),
        )


# --------------------------------------------------------------------------- #
# metrics


def test_cost_counts_every_attempt_including_the_ones_that_failed(tmp_path, project) -> None:
    """docs/04 §2: the seconds spent on a request that was never accepted are
    still part of what an accepted image costs."""
    scorer = ScriptedScorer(plan={"test_a_0000": ["palette"] * 4}, default="pass")
    outcome, _ = _run(tmp_path, project, scorer)

    metrics = loop_metrics(outcome, gpu_usd_per_hour=0.72, n_resamples=200)
    total = sum(r.gpu_s + r.eval_s for r in outcome.log)

    assert metrics["n_requests"] == 3
    assert metrics["n_accepted"] == 2
    assert metrics["gpu_s_total"] == pytest.approx(total)
    assert metrics["gpu_s_per_accepted"]["point"] == pytest.approx(total / 2)
    assert metrics["usd_per_accepted"] == pytest.approx(total / 2 * 0.72 / 3600)


def test_acceptance_is_reported_by_attempt(tmp_path, project) -> None:
    scorer = ScriptedScorer(
        plan={"test_a_0000": ["palette", "pass"], "test_a_0001": ["palette"] * 4},
        default="pass",
    )
    outcome, _ = _run(tmp_path, project, scorer)
    metrics = loop_metrics(outcome, n_resamples=200)

    assert metrics["accept_attempt_1"]["successes"] == 1
    assert metrics["accept_attempt_2"]["successes"] == 1
    assert metrics["accept_attempt_3"]["successes"] == 0
    assert metrics["accept_within_3"]["successes"] == 2
    assert metrics["accept_within_3"]["n"] == 3
    assert metrics["fail_reason_counts"] == {"palette": 4}


def test_the_price_is_null_rather_than_guessed(tmp_path, project) -> None:
    outcome, _ = _run(tmp_path, project, ScriptedScorer(default="pass"))
    metrics = loop_metrics(outcome, gpu_usd_per_hour=None, n_resamples=200)

    assert metrics["usd_per_accepted"] is None
    assert metrics["gpu_usd_per_hour"] is None
    assert metrics["gpu_s_per_accepted"]["point"] > 0


def test_a_run_with_nothing_accepted_reports_no_cost_per_image(tmp_path, project) -> None:
    outcome, _ = _run(tmp_path, project, ScriptedScorer(default="palette"))
    metrics = loop_metrics(outcome, gpu_usd_per_hour=0.72, n_resamples=200)

    assert metrics["n_accepted"] == 0
    assert metrics["gpu_s_per_accepted"] is None
    assert metrics["usd_per_accepted"] is None
    assert metrics["attempts_per_accepted"] is None


def test_the_macro_file_pools_requests_from_both_brands(tmp_path, project) -> None:
    a, _ = _run(tmp_path, project, ScriptedScorer(default="pass"), brand="a")
    b, _ = _run(tmp_path, project, ScriptedScorer(plan={"test_b_0000": ["palette"] * 4},
                                                  default="pass"), brand="b")

    macro = macro_metrics([a, b], gpu_usd_per_hour=0.72, n_resamples=200)

    assert macro["brands"] == ["a", "b"]
    assert macro["n_requests"] == 6
    assert macro["n_accepted"] == 5
    assert macro["accept_within_3"]["point"] == pytest.approx(5 / 6)
    assert macro["gpu_s_per_accepted"]["point"] > 0


def test_the_resume_placeholders_resolve(tmp_path, project) -> None:
    """docs/07 §1 reads `accept_within_3.point` and `gpu_s_per_accepted.point`."""
    outcome, _ = _run(tmp_path, project, ScriptedScorer(default="pass"))
    macro = macro_metrics([outcome], gpu_usd_per_hour=0.72, n_resamples=200)

    assert isinstance(macro["accept_within_3"]["point"], float)
    assert isinstance(macro["gpu_s_per_accepted"]["point"], float)


# --------------------------------------------------------------------------- #
# CLI


def test_main_needs_a_brand(capsys) -> None:
    with pytest.raises(SystemExit):
        main([])


def test_main_shows_the_log(tmp_path, project, capsys) -> None:
    _run(tmp_path, project, ScriptedScorer(default="pass"))
    config_path = tmp_path / "loop_config.yaml"
    import yaml

    config_path.write_text(yaml.safe_dump({**CONFIG, "brands": ["a"]}))

    code = main([
        "--brand", "a", "--show", "5", "--config", str(config_path),
        "--loop-dir", str(tmp_path / "runs" / "loop"),
    ])

    assert code == 0
    assert "ACCEPT test_a_0000" in capsys.readouterr().out
