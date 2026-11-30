"""T10: the LCM fast path -- tuned on val, timed, and costed in pass rate.

The pipeline is a stub that charges a clock for the work each call represents
(steps x batch x 2 if CFG > 1), so every latency number below is arithmetic a
reader can check rather than a measurement of this machine.
"""
from __future__ import annotations

import pandas as pd
import pytest

from brandforge.data import prompts as prompts_mod
from brandforge.gen.fast_path import (
    BATCH_SIZES,
    CFG_GRID,
    FAST_MODE,
    SLOW_MODE,
    CfgTrial,
    LatencyResult,
    fast_path_metrics,
    load_scored,
    measure_latency,
    pass_comparison,
    speedups,
    tune_cfg,
)
from brandforge.gen.pipeline import SdxlGenerator
from tests.fixtures.loop_world import BASE_MEDIAN, TEST_PARAMS
from tests.fixtures.stub_backends import CostClock, StubScheduler, TimedStubPipe
from tests.fixtures.synthetic_kit import build_prompt_project

UNIT = 0.001
CONFIG = {
    "brands": ["a", "b"],
    "generation": {
        "resolution": 64,
        "batch_size": 4,
        "modes": {
            "lora": {"steps": 30, "cfg": 6.0, "adapter_weight": 1.0},
            "lora_lcm": {"steps": 4, "cfg": 1.5, "adapter_weight": 1.0},
        },
    },
}


@pytest.fixture
def project(tmp_path):
    brands_dir, config_path = build_prompt_project(
        tmp_path, brands=("a", "b"), slot_size=12, n_val=8, n_test=40
    )
    prompts_mod.build(brands_dir, config_path, tmp_path / "prompts")
    return brands_dir, tmp_path / "prompts"


def _generator(brands_dir, *, jitter: float = 0.0):
    clock = CostClock()
    pipe = TimedStubPipe(clock, unit=UNIT, jitter=jitter)
    generator = SdxlGenerator(
        pipe, config=CONFIG, brands_dir=brands_dir,
        sync=lambda: None, clock=clock, lcm_scheduler=lambda _: StubScheduler(),
    )
    for name in ("brand_a", "brand_b", "lcm"):
        generator._loaded_adapters.add(name)
    return generator, pipe


def _records(prompts_dir, brand="a", split="test"):
    return prompts_mod.read_jsonl(prompts_dir / f"{split}_{brand}.jsonl")


# --------------------------------------------------------------------------- #
# latency


def test_warm_up_batches_are_generated_and_thrown_away(project) -> None:
    """The first call through a pipeline pays for allocation and kernel choice;
    counting it would flatter whichever mode happened to run second."""
    brands_dir, prompts_dir = project
    generator, pipe = _generator(brands_dir)

    result = measure_latency(
        generator, _records(prompts_dir), brand="a", mode=SLOW_MODE,
        batch_size=2, config=CONFIG, warmup=2, repeats=3,
    )

    assert len(pipe.calls) == 5, "five batches generated"
    assert len(result.batch_seconds) == 3, "three timed"


def test_per_image_latency_divides_the_batch(project) -> None:
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)

    result = measure_latency(
        generator, _records(prompts_dir), brand="a", mode=SLOW_MODE,
        batch_size=4, config=CONFIG, warmup=1, repeats=3,
    )

    # 30 steps x 4 images x 2 (CFG 6.0 runs the UNet twice) x UNIT per batch.
    assert result.batch_seconds == pytest.approx((30 * 4 * 2 * UNIT,) * 3)
    assert result.p50 == pytest.approx(30 * 2 * UNIT)
    assert result.images_per_s == pytest.approx(4 / (30 * 4 * 2 * UNIT))
    assert (result.steps, result.cfg, result.batch_size) == (30, 6.0, 4)


def test_p95_is_not_just_the_median(project) -> None:
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir, jitter=0.5)

    result = measure_latency(
        generator, _records(prompts_dir), brand="a", mode=SLOW_MODE,
        batch_size=1, config=CONFIG, warmup=1, repeats=5,
    )

    assert result.p95 > result.p50 > 0


def test_the_cfg_override_reaches_the_pipeline(project) -> None:
    brands_dir, prompts_dir = project
    generator, pipe = _generator(brands_dir)

    result = measure_latency(
        generator, _records(prompts_dir), brand="a", mode=FAST_MODE,
        batch_size=1, cfg=1.0, config=CONFIG, warmup=0, repeats=2,
    )

    assert {c["guidance_scale"] for c in pipe.calls} == {1.0}
    assert {c["num_inference_steps"] for c in pipe.calls} == {4}
    assert result.cfg == 1.0
    assert result.p50 == pytest.approx(4 * UNIT), "CFG 1.0 means one UNet pass per step"


def test_too_few_prompts_to_time_is_refused(project) -> None:
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)

    with pytest.raises(ValueError, match="needs 44 prompts"):
        measure_latency(
            generator, _records(prompts_dir), brand="a", mode=SLOW_MODE,
            batch_size=4, config=CONFIG, warmup=1, repeats=10,
        )


def test_the_generators_batch_size_is_left_as_it_was(project) -> None:
    """The benchmark borrows the generator; the loop and gen-eval share it."""
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)
    before = generator.batch_size

    measure_latency(generator, _records(prompts_dir), brand="a", mode=SLOW_MODE,
                    batch_size=1, config=CONFIG, warmup=0, repeats=1)

    assert generator.batch_size == before


# --------------------------------------------------------------------------- #
# speedup


def _latency(mode, batch_size, cfg, steps, seconds):
    return LatencyResult(mode, batch_size, cfg, steps, tuple(seconds))


def test_the_speedup_is_the_ratio_of_the_medians(project) -> None:
    """30 steps with guidance against 4 steps with guidance: 60 UNet passes
    per image against 8, so 7.5x -- and the measurement should say so."""
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)
    records = _records(prompts_dir)

    slow = {b: measure_latency(generator, records, brand="a", mode=SLOW_MODE,
                               batch_size=b, config=CONFIG, warmup=1, repeats=3)
            for b in BATCH_SIZES}
    fast = {b: measure_latency(generator, records, brand="a", mode=FAST_MODE,
                               batch_size=b, cfg=1.5, config=CONFIG, warmup=1, repeats=3)
            for b in BATCH_SIZES}

    out = speedups(slow, fast)

    assert out["speedup_b1"] == pytest.approx(7.5)
    assert out["speedup_b4"] == pytest.approx(7.5)
    assert out[f"latency_{SLOW_MODE}_b4"]["p50_s_per_image"] == pytest.approx(30 * 2 * UNIT)
    assert out[f"latency_{FAST_MODE}_b1"]["cfg"] == 1.5


def test_dropping_guidance_doubles_the_speedup(project) -> None:
    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)
    records = _records(prompts_dir)

    slow = {1: measure_latency(generator, records, brand="a", mode=SLOW_MODE,
                               batch_size=1, config=CONFIG, warmup=1, repeats=3)}
    fast = {1: measure_latency(generator, records, brand="a", mode=FAST_MODE,
                               batch_size=1, cfg=1.0, config=CONFIG, warmup=1, repeats=3)}

    assert speedups(slow, fast)["speedup_b1"] == pytest.approx(15.0)


def test_a_batch_size_measured_for_only_one_mode_is_refused() -> None:
    slow = {1: _latency(SLOW_MODE, 1, 6.0, 30, [0.6]), 4: _latency(SLOW_MODE, 4, 6.0, 30, [2.4])}
    fast = {1: _latency(FAST_MODE, 1, 1.5, 4, [0.08])}

    with pytest.raises(ValueError, match=r"batch size\(s\) \[4\]"):
        speedups(slow, fast)


def test_a_zero_latency_fast_path_is_refused() -> None:
    with pytest.raises(ValueError, match="measured 0.0 s/image"):
        speedups({1: _latency(SLOW_MODE, 1, 6.0, 30, [0.6])},
                 {1: _latency(FAST_MODE, 1, 1.5, 4, [0.0])})


# --------------------------------------------------------------------------- #
# CFG, tuned on val


class SweepScorer:
    """Returns a pass rate per CFG, from images the sweep actually generated."""

    def __init__(self, by_cfg: dict[float, float]) -> None:
        self.by_cfg = by_cfg
        self.seen: list[str] = []

    def __call__(self, set_dir):
        from brandforge.common.sidecar import read_set

        cars = read_set(set_dir)
        self.seen += [c.prompt_id for c in cars]
        rate = self.by_cfg[cars[0].cfg]
        rows = []
        for index, car in enumerate(cars):
            good = index < round(rate * len(cars))
            rows.append({
                "image": car.image, "prompt_id": car.prompt_id, "brand": car.brand,
                "split": car.split, "mode": car.mode, "attempt": 1, "seed": car.seed,
                "gpu_s": car.gpu_s,
                "palette": 0.6 if good else 0.2, "palette_other": 0.3,
                "style": 0.6 if good else 0.2, "style_other": 0.2,
                "style_nearest_brand": car.brand, "style_is_leak": False,
                "clipscore": 1.1 * BASE_MEDIAN,
                "text_ok": True, "text_n_flagged": 0, "text_max_conf": 0.0,
                "text_max_area": 0.0, "safe_ok": True, "p_nsfw": 0.01,
            })
        return pd.DataFrame(rows)


def _tune(tmp_path, project, by_cfg, **kw):
    brands_dir, prompts_dir = project
    generator, pipe = _generator(brands_dir)
    scorer = SweepScorer(by_cfg)
    best, trials = tune_cfg(
        generator, _records(prompts_dir, split="val"), brand="a", scorer=scorer,
        params=TEST_PARAMS, out_dir=tmp_path / "gen", **kw,
    )
    return best, trials, scorer, pipe


def test_the_sweep_runs_on_val_prompts_only(tmp_path, project) -> None:
    """Hard rule 4: the 200 test prompts per brand tune nothing."""
    _, trials, scorer, _ = _tune(tmp_path, project, {1.0: 0.5, 1.5: 0.75, 2.0: 0.25})

    assert len(trials) == len(CFG_GRID)
    assert scorer.seen and all(p.startswith("val_a_") for p in scorer.seen)
    assert [t.cfg for t in trials] == list(CFG_GRID)
    assert [t.n_images for t in trials] == [8, 8, 8]


def test_the_best_cfg_is_the_one_with_the_highest_pass_rate(tmp_path, project) -> None:
    best, _, _, _ = _tune(tmp_path, project, {1.0: 0.25, 1.5: 0.75, 2.0: 0.5})

    assert best.cfg == 1.5
    assert best.pass_rate == pytest.approx(0.75)


def test_a_tie_goes_to_the_cheaper_cfg(tmp_path, project) -> None:
    """CFG above 1 runs the UNet twice per step, so at equal compliance the
    lower setting is strictly better."""
    best, _, _, _ = _tune(tmp_path, project, {1.0: 0.75, 1.5: 0.75, 2.0: 0.75})

    assert best.cfg == 1.0


def test_the_sweep_sends_each_cfg_to_the_pipeline(tmp_path, project) -> None:
    _, _, _, pipe = _tune(tmp_path, project, {1.0: 0.5, 1.5: 0.5, 2.0: 0.5})

    assert sorted({c["guidance_scale"] for c in pipe.calls}) == list(CFG_GRID)
    assert {c["num_inference_steps"] for c in pipe.calls} == {4}


def test_the_sweep_reuses_images_it_already_generated(tmp_path, project) -> None:
    _tune(tmp_path, project, {1.0: 0.5, 1.5: 0.5, 2.0: 0.5})
    _, _, _, pipe = _tune(tmp_path, project, {1.0: 0.5, 1.5: 0.5, 2.0: 0.5})

    assert pipe.calls == []


def test_the_sweep_refuses_an_undecided_image(tmp_path, project) -> None:
    from dataclasses import replace

    brands_dir, prompts_dir = project
    generator, _ = _generator(brands_dir)

    with pytest.raises(ValueError, match="make calibrate"):
        tune_cfg(
            generator, _records(prompts_dir, split="val"), brand="a",
            scorer=SweepScorer({c: 0.5 for c in CFG_GRID}),
            params=replace(TEST_PARAMS, clipscore_base_median=None),
            out_dir=tmp_path / "gen",
        )


def test_an_empty_val_set_is_refused(tmp_path, project) -> None:
    brands_dir, _ = project
    generator, _ = _generator(brands_dir)

    with pytest.raises(ValueError, match="make prompts"):
        tune_cfg(generator, [], brand="a", scorer=SweepScorer({}), params=TEST_PARAMS,
                 out_dir=tmp_path / "gen")


# --------------------------------------------------------------------------- #
# what the speed costs


def _scored(mode: str, passes: list[bool], seeds: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for index, good in enumerate(passes):
        rows.append({
            "image": f"{index}.png", "prompt_id": f"test_a_{index:04d}", "brand": "a",
            "split": "test", "mode": mode, "attempt": 1,
            "seed": (seeds or list(range(len(passes))))[index], "gpu_s": 1.0,
            "palette": 0.6 if good else 0.2, "palette_other": 0.3,
            "style": 0.6 if good else 0.2, "style_other": 0.2,
            "style_nearest_brand": "a", "style_is_leak": False,
            "clipscore": 1.1 * BASE_MEDIAN,
            "text_ok": True, "safe_ok": True,
        })
    return pd.DataFrame(rows)


def test_the_pass_drop_is_positive_when_the_fast_path_is_worse() -> None:
    slow = _scored(SLOW_MODE, [True] * 8 + [False] * 2)      # 80%
    fast = _scored(FAST_MODE, [True] * 6 + [False] * 4)      # 60%

    out = pass_comparison(slow, fast, TEST_PARAMS, n_resamples=500)

    assert out["n_prompts"] == 10
    assert out["pass_lora"]["point"] == pytest.approx(0.8)
    assert out["pass_lora_lcm"]["point"] == pytest.approx(0.6)
    assert out["pass_diff"]["diff"] == pytest.approx(-0.2)
    assert out["pass_drop_points"] == pytest.approx(20.0)


def test_a_fast_path_that_wins_reports_a_negative_drop() -> None:
    """Reported as it comes rather than clipped: "no drop" and "an improvement"
    are different findings."""
    out = pass_comparison(
        _scored(SLOW_MODE, [True] * 5 + [False] * 5),
        _scored(FAST_MODE, [True] * 7 + [False] * 3),
        TEST_PARAMS, n_resamples=500,
    )

    assert out["pass_drop_points"] == pytest.approx(-20.0)


def test_the_comparison_refuses_different_seeds() -> None:
    """Hard rule 5: G1 and G2 are compared on the same prompts and seeds."""
    slow = _scored(SLOW_MODE, [True] * 4)
    fast = _scored(FAST_MODE, [True] * 4, seeds=[0, 1, 99, 3])

    with pytest.raises(ValueError, match="different seeds"):
        pass_comparison(slow, fast, TEST_PARAMS, n_resamples=100)


def test_the_comparison_refuses_disjoint_prompts() -> None:
    fast = _scored(FAST_MODE, [True] * 4)
    fast["prompt_id"] = fast["prompt_id"] + "_x"

    with pytest.raises(ValueError, match="not comparable"):
        pass_comparison(_scored(SLOW_MODE, [True] * 4), fast, TEST_PARAMS, n_resamples=100)


# --------------------------------------------------------------------------- #
# the results file


def test_the_metrics_carry_the_keys_t10_promises() -> None:
    latency = speedups(
        {1: _latency(SLOW_MODE, 1, 6.0, 30, [0.6]), 4: _latency(SLOW_MODE, 4, 6.0, 30, [2.4])},
        {1: _latency(FAST_MODE, 1, 1.5, 4, [0.08]), 4: _latency(FAST_MODE, 4, 1.5, 4, [0.32])},
    )
    comparison = pass_comparison(
        _scored(SLOW_MODE, [True] * 8 + [False] * 2),
        _scored(FAST_MODE, [True] * 6 + [False] * 4),
        TEST_PARAMS, n_resamples=500,
    )
    trials = [CfgTrial(1.0, 8, 0.5, 0.1), CfgTrial(1.5, 8, 0.75, 0.9)]

    metrics = fast_path_metrics(latency, comparison, cfg_choice=trials[1], cfg_trials=trials)

    for key in ("speedup_b1", "speedup_b4", "pass_drop_points"):
        assert isinstance(metrics[key], float), key
    assert isinstance(metrics["pass_diff"]["diff"], float)
    assert metrics["cfg_chosen"] == 1.5
    assert metrics["cfg_chosen_on"] == "val"
    assert [t["cfg"] for t in metrics["cfg_sweep"]] == [1.0, 1.5]
    assert metrics["speedup_b1"] == pytest.approx(7.5)


def test_a_missing_scored_set_points_at_the_commands(tmp_path) -> None:
    with pytest.raises(ValueError, match="make gen-eval"):
        load_scored("test_a_lora_lcm", tmp_path)


# --------------------------------------------------------------------------- #
# CLI guard rails (the benchmark itself needs a GPU)


def test_main_reports_a_missing_params_file(tmp_path, capsys) -> None:
    """The fast path compares pass rates, so it cannot run before the threshold
    is frozen -- and it should say which command freezes it."""
    import yaml

    from brandforge.gen.fast_path import main

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "brands": ["a"], "evaluator": {"params_file": str(tmp_path / "nope.json")}
    }))

    assert main(["--config", str(config)]) == 1
    assert "make calibrate" in capsys.readouterr().err


def test_main_needs_a_brand(tmp_path) -> None:
    import yaml

    from brandforge.gen.fast_path import main

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"brands": []}))

    with pytest.raises(SystemExit):
        main(["--config", str(config)])
