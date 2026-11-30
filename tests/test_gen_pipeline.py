"""T04: SDXL generation with brand LoRAs (docs/02 §3.4).

Everything but the weights: mode selection, adapter wiring, batching, seeding,
synchronized timing and sidecar output. The pipeline itself is a double.
"""
from __future__ import annotations

import json

import pytest

from brandforge.common.sidecar import Sidecar, read_set
from brandforge.data.prompts import prompt_for_mode
from brandforge.gen.pipeline import (
    DEFAULT_MODE_SETTINGS,
    LCM_ADAPTER,
    GenResult,
    SdxlGenerator,
    SynchronizedTimer,
    chunked,
    generate_set,
    image_name,
    main,
    mode_settings,
    pending_records,
    write_results,
)
from tests.fixtures.stub_backends import RecordingClock, StubPipe, StubScheduler
from tests.fixtures.synthetic_kit import build_config, build_kit

BRAND = "a"
TRIGGER = "syn style"


def records(n=3, split="val", brand=BRAND):
    return [
        {
            "id": f"{split}_{brand}_{i:04d}",
            "brand": brand,
            "split": split,
            "prompt": f"subject {i}, a place, side profile, hard light",
            "trigger": TRIGGER,
            "negative_prompt": "text, watermark",
            "seeds": [1000 + i, 2000 + i, 3000 + i],
        }
        for i in range(n)
    ]


def make_generator(tmp_path, *, batch_size=4, clock=None, loaded=("brand_a", LCM_ADAPTER)):
    build_kit(tmp_path, BRAND, n_images=1, side=64, trigger=TRIGGER)
    pipe = StubPipe()
    clock = clock or RecordingClock()
    gen = SdxlGenerator(
        pipe,
        config={"generation": {"resolution": 64, "batch_size": batch_size}},
        brands_dir=tmp_path / "brands",
        sync=clock.sync,
        clock=clock.clock,
        lcm_scheduler=lambda _config: StubScheduler("lcm"),
    )
    gen._loaded_adapters.update(loaded)
    return gen, pipe, clock


# --------------------------------------------------------------------------- #
# modes (docs/02 §3.4)
# --------------------------------------------------------------------------- #
def test_base_uses_no_adapters_and_the_default_scheduler():
    s = mode_settings("base", BRAND)
    assert s.adapters == () and not s.uses_lora
    assert s.scheduler == "default"
    assert (s.steps, s.cfg) == (30, 6.0)


def test_lora_selects_only_that_brands_adapter():
    s = mode_settings("lora", "b")
    assert s.adapters == (("brand_b", 1.0),)
    assert s.scheduler == "default"
    assert (s.steps, s.cfg) == (30, 6.0)


def test_lcm_stacks_the_lcm_adapter_and_switches_scheduler():
    s = mode_settings("lora_lcm", BRAND)
    assert [n for n, _ in s.adapters] == ["brand_a", LCM_ADAPTER]
    assert s.scheduler == "lcm"
    assert (s.steps, s.cfg) == (4, 1.5)


def test_mode_settings_come_from_config():
    config = {"generation": {"modes": {"lora_lcm": {"steps": 8, "cfg": 2.0, "adapter_weight": 0.9}}}}
    s = mode_settings("lora_lcm", BRAND, config)
    assert (s.steps, s.cfg) == (8, 2.0)
    assert s.adapter_weights["brand_a"] == 0.9
    assert s.adapter_weights[LCM_ADAPTER] == 1.0


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        mode_settings("turbo", BRAND)


def test_defaults_match_the_design_document():
    assert DEFAULT_MODE_SETTINGS["base"] == {"steps": 30, "cfg": 6.0}
    assert DEFAULT_MODE_SETTINGS["lora_lcm"]["steps"] == 4


def test_apply_mode_disables_lora_for_base(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    gen.apply_mode(mode_settings("base", BRAND))
    assert pipe.lora_enabled is False
    assert pipe.adapters is None


def test_apply_mode_sets_the_named_adapter(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    gen.apply_mode(mode_settings("lora", BRAND))
    assert pipe.lora_enabled is True
    assert pipe.adapters == {"brand_a": 1.0}


def test_lcm_mode_swaps_the_scheduler(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    assert pipe.scheduler.name == "default"
    gen.apply_mode(mode_settings("lora_lcm", BRAND))
    assert pipe.scheduler.name == "lcm"


def test_leaving_lcm_restores_the_default_scheduler(tmp_path):
    """30-step LoRA after an LCM run must not inherit LCMScheduler."""
    gen, pipe, _ = make_generator(tmp_path)
    gen.apply_mode(mode_settings("lora_lcm", BRAND))
    gen.apply_mode(mode_settings("lora", BRAND))
    assert pipe.scheduler.name == "default"
    gen.apply_mode(mode_settings("lora_lcm", BRAND))
    gen.apply_mode(mode_settings("base", BRAND))
    assert pipe.scheduler.name == "default"


def test_apply_mode_refuses_an_unloaded_adapter(tmp_path):
    gen, _, _ = make_generator(tmp_path, loaded=("brand_a",))
    with pytest.raises(ValueError, match="adapters not loaded"):
        gen.apply_mode(mode_settings("lora_lcm", BRAND))


def test_load_adapters_refuses_an_untrained_brand(tmp_path):
    gen, _, _ = make_generator(tmp_path, loaded=())
    with pytest.raises(ValueError, match="make train BRAND=a"):
        gen.load_adapters([BRAND])


# --------------------------------------------------------------------------- #
# synchronized timing (hard rule 7)
# --------------------------------------------------------------------------- #
def test_timer_syncs_before_reading_the_clock():
    clock = RecordingClock(step=1.0)
    with SynchronizedTimer(clock.sync, clock.clock) as timer:
        pass
    assert clock.log == ["sync", "clock", "sync", "clock"], clock.log
    assert timer.seconds == pytest.approx(1.0)


def test_timer_syncs_even_when_the_body_raises():
    clock = RecordingClock()
    with pytest.raises(RuntimeError), SynchronizedTimer(clock.sync, clock.clock):
        raise RuntimeError("boom")
    assert clock.log.count("sync") == 2


def test_generation_is_timed_inside_a_sync_pair(tmp_path):
    gen, _, clock = make_generator(tmp_path, batch_size=2)
    gen.generate(records(2), brand=BRAND, mode="lora")
    assert clock.log == ["sync", "clock", "sync", "clock"]


def test_per_image_gpu_seconds_divide_the_batch_time(tmp_path):
    """docs/02 §3.4: per-image GPU-s is batch time / batch size."""
    gen, _, _ = make_generator(tmp_path, batch_size=4, clock=RecordingClock(step=8.0))
    results = gen.generate(records(4), brand=BRAND, mode="lora")
    assert all(r.sidecar.gpu_s == pytest.approx(2.0) for r in results)


def test_a_partial_batch_divides_by_its_own_size(tmp_path):
    gen, _, _ = make_generator(tmp_path, batch_size=4, clock=RecordingClock(step=6.0))
    results = gen.generate(records(2), brand=BRAND, mode="lora")
    assert all(r.sidecar.gpu_s == pytest.approx(3.0) for r in results)


# --------------------------------------------------------------------------- #
# batching
# --------------------------------------------------------------------------- #
def test_chunked_splits_evenly_and_keeps_the_remainder():
    assert list(chunked([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_chunked_rejects_a_zero_batch():
    with pytest.raises(ValueError, match="batch size"):
        list(chunked([1], 0))


def test_generation_batches_by_the_configured_size(tmp_path):
    gen, pipe, _ = make_generator(tmp_path, batch_size=2)
    gen.generate(records(5), brand=BRAND, mode="lora")
    assert [len(c["prompt"]) for c in pipe.calls] == [2, 2, 1]


def test_every_prompt_is_generated_exactly_once(tmp_path):
    gen, _, _ = make_generator(tmp_path, batch_size=2)
    results = gen.generate(records(5), brand=BRAND, mode="lora")
    assert [r.sidecar.prompt_id for r in results] == [f"val_a_{i:04d}" for i in range(5)]


# --------------------------------------------------------------------------- #
# matched comparisons (hard rule 5)
# --------------------------------------------------------------------------- #
def test_seed_index_selects_from_the_prompt_record(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    for index, expected in ((0, 1000), (1, 2000), (2, 3000)):
        results = gen.generate(records(1), brand=BRAND, mode="lora", seed_index=index)
        assert results[0].sidecar.seed == expected


def test_all_modes_use_the_same_seed_for_the_same_prompt(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    seeds = {
        mode: [r.sidecar.seed for r in gen.generate(records(3), brand=BRAND, mode=mode)]
        for mode in ("base", "lora", "lora_lcm")
    }
    assert seeds["base"] == seeds["lora"] == seeds["lora_lcm"]


def test_an_out_of_range_seed_index_is_rejected(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    with pytest.raises(ValueError, match="no index 7"):
        gen.generate(records(1), brand=BRAND, mode="lora", seed_index=7)


def test_base_omits_the_trigger_and_lora_includes_it(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    rec = records(1)
    gen.generate(rec, brand=BRAND, mode="base")
    assert pipe.calls[-1]["prompt"] == [rec[0]["prompt"]]
    gen.generate(rec, brand=BRAND, mode="lora")
    assert pipe.calls[-1]["prompt"] == [f"{TRIGGER}, {rec[0]['prompt']}"]
    assert pipe.calls[-1]["prompt"] == [prompt_for_mode(rec[0], "lora")]


def test_sampler_settings_reach_the_pipeline(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    gen.generate(records(1), brand=BRAND, mode="lora_lcm")
    call = pipe.calls[-1]
    assert call["num_inference_steps"] == 4
    assert call["guidance_scale"] == 1.5
    assert call["height"] == call["width"] == 64


def test_negative_prompt_falls_back_to_the_brand_default(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    rec = records(1)
    rec[0]["negative_prompt"] = ""
    gen.generate(rec, brand=BRAND, mode="lora")
    assert "blurry" in pipe.calls[-1]["negative_prompt"][0]


# --------------------------------------------------------------------------- #
# output: PNG + sidecar
# --------------------------------------------------------------------------- #
def test_images_and_sidecars_are_written_together(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    out = tmp_path / "runs" / "gen" / "val_a_lora"
    write_results(gen.generate(records(3), brand=BRAND, mode="lora"), out)
    assert sorted(p.name for p in out.glob("*.png")) == [f"val_a_{i:04d}.png" for i in range(3)]
    cars = read_set(out)
    assert len(cars) == 3
    assert all(c.gpu_s > 0 for c in cars)
    assert all(c.mode == "lora" for c in cars)


def test_sidecar_records_the_adapter_weights(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    out = tmp_path / "set"
    write_results(gen.generate(records(1), brand=BRAND, mode="lora_lcm"), out)
    car = Sidecar.read(out / "val_a_0000.json")
    assert car.adapter_weights == {"brand_a": 1.0, LCM_ADAPTER: 1.0}
    assert car.steps == 4 and car.cfg == 1.5


def test_image_name_suffixes_only_loop_retries():
    assert image_name("test_a_0001") == "test_a_0001.png"
    assert image_name("test_a_0001", 1) == "test_a_0001.png"
    assert image_name("test_a_0001", 3) == "test_a_0001_a3.png"


def test_pending_records_skips_what_already_exists(tmp_path):
    out = tmp_path / "set"
    out.mkdir()
    (out / "val_a_0000.png").touch()
    todo = pending_records(records(3), out)
    assert [r["id"] for r in todo] == ["val_a_0001", "val_a_0002"]


# --------------------------------------------------------------------------- #
# generate_set and the CLI
# --------------------------------------------------------------------------- #
def write_prompts(tmp_path, n=3):
    path = tmp_path / "prompts" / "val_a.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records(n)))
    return path


def test_generate_set_writes_a_whole_set(tmp_path, capsys):
    gen, _, _ = make_generator(tmp_path)
    prompts = write_prompts(tmp_path, 3)
    out = tmp_path / "runs" / "gen" / "val_a_lora"
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands")
    assert len(list(out.glob("*.png"))) == 3
    assert "GPU-s" in capsys.readouterr().out


def test_generate_set_resumes_instead_of_regenerating(tmp_path, capsys):
    gen, pipe, _ = make_generator(tmp_path)
    prompts = write_prompts(tmp_path, 3)
    out = tmp_path / "set"
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands")
    before = len(pipe.calls)
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands")
    assert len(pipe.calls) == before, "a completed set must not be regenerated"
    assert "already generated" in capsys.readouterr().out


def test_overwrite_forces_regeneration(tmp_path):
    gen, pipe, _ = make_generator(tmp_path)
    prompts = write_prompts(tmp_path, 2)
    out = tmp_path / "set"
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands")
    before = len(pipe.calls)
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands", overwrite=True)
    assert len(pipe.calls) > before


def test_limit_generates_a_smoke_sample(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    prompts = write_prompts(tmp_path, 5)
    out = tmp_path / "set"
    generate_set(BRAND, "lora", prompts, out, generator=gen, brands_dir=tmp_path / "brands", limit=2)
    assert len(list(out.glob("*.png"))) == 2


def test_cli_requires_a_target(tmp_path):
    with pytest.raises(SystemExit):
        main(["--config", str(build_config(tmp_path))])


def test_gen_result_carries_image_and_sidecar(tmp_path):
    gen, _, _ = make_generator(tmp_path)
    result = gen.generate(records(1), brand=BRAND, mode="lora")[0]
    assert isinstance(result, GenResult)
    assert result.image.size == (64, 64)
    assert result.sidecar.prompt_id == "val_a_0000"
