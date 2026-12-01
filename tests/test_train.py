"""T03: the LoRA training command, its preflight, and what it records.

No GPU and no diffusers here. The deliverable of `brandforge.gen.train` is a
list of strings plus a metadata file, which is exactly the part that is worth
testing: a wrong `--train_data_dir` or a truncated validation prompt costs an
hour of GPU time to discover otherwise.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from brandforge.data import prompts as prompts_mod
from brandforge.gen.train import (
    LAUNCHER,
    META_FILE,
    build_argv,
    checkpoint_steps,
    load_train_config,
    main,
    preflight,
    train_meta,
    validation_prompt,
    write_meta,
)
from tests.fixtures.synthetic_kit import build_prompt_project

TRAIN_CONFIG = {
    "script": "scripts/train_text_to_image_lora_sdxl.py",
    "resolution": 1024,
    "rank": 16,
    "learning_rate": 1.0e-4,
    "lr_scheduler": "constant",
    "max_train_steps": 1500,
    "checkpointing_steps": 500,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "mixed_precision": "fp16",
    "use_8bit_adam": True,
    "gradient_checkpointing": True,
    "random_flip": True,
    "seed": 42,
}
CONFIG = {
    "brands": ["a"],
    "models": {"sdxl": "stabilityai/stable-diffusion-xl-base-1.0", "vae": "madebyollin/sdxl-vae-fp16-fix"},
}


@pytest.fixture
def world(tmp_path):
    """A clean one-brand project, prompt sets built, training script present."""
    brands_dir, config_path = build_prompt_project(tmp_path, brands=("a",), n_val=4, n_test=8)
    prompts_mod.build(brands_dir, config_path, tmp_path / "prompts")
    script = tmp_path / "scripts" / "train_text_to_image_lora_sdxl.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("# a stand-in for the diffusers training script\n")
    train_config = {**TRAIN_CONFIG, "script": str(script)}
    train_config_path = tmp_path / "configs" / "train.yaml"
    train_config_path.write_text(yaml.safe_dump(train_config))
    return {
        "root": tmp_path,
        "brands_dir": brands_dir,
        "config_path": config_path,
        "prompts_dir": tmp_path / "prompts",
        "lora_dir": tmp_path / "runs",
        "script": script,
        "train_config": train_config,
        "train_config_path": train_config_path,
    }


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


# --------------------------------------------------------------------------- #
# the command


def test_the_command_matches_the_documented_flags(world) -> None:
    argv = build_argv(
        "a", world["train_config"], CONFIG,
        brands_dir=world["brands_dir"], lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"],
    )
    assert argv[:2] == list(LAUNCHER)
    assert argv[2] == str(world["script"])
    assert _flag(argv, "--pretrained_model_name_or_path") == CONFIG["models"]["sdxl"]
    assert _flag(argv, "--pretrained_vae_model_name_or_path") == CONFIG["models"]["vae"]
    assert _flag(argv, "--rank") == "16"
    assert _flag(argv, "--learning_rate") == "0.0001"
    assert _flag(argv, "--max_train_steps") == "1500"
    assert _flag(argv, "--checkpointing_steps") == "500"
    assert _flag(argv, "--mixed_precision") == "fp16"
    assert _flag(argv, "--seed") == "42"
    for flag in ("--random_flip", "--gradient_checkpointing", "--use_8bit_adam"):
        assert flag in argv


def test_train_data_dir_points_at_the_images_not_the_brand_folder(world) -> None:
    """brands/<id> holds brand.yaml and provenance.csv; the ImageFolder loader
    must never see them (docs/06 §1)."""
    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"])
    data_dir = Path(_flag(argv, "--train_data_dir"))
    assert data_dir == world["brands_dir"] / "a" / "train"
    assert (data_dir / "metadata.jsonl").exists()
    assert not (data_dir / "brand.yaml").exists()


def test_output_dir_is_where_the_generator_looks_for_the_adapter(world) -> None:
    from brandforge.gen.pipeline import resolve_lora_path

    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"])
    assert Path(_flag(argv, "--output_dir")) == resolve_lora_path("a", world["lora_dir"])


def test_boolean_flags_are_omitted_when_the_config_turns_them_off(world) -> None:
    argv = build_argv(
        "a", {**world["train_config"], "use_8bit_adam": False, "random_flip": False},
        CONFIG, brands_dir=world["brands_dir"], lora_dir=world["lora_dir"],
        prompts_dir=world["prompts_dir"],
    )
    assert "--use_8bit_adam" not in argv
    assert "--random_flip" not in argv
    assert "--gradient_checkpointing" in argv


def test_resume_asks_accelerate_for_the_latest_checkpoint(world) -> None:
    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"], resume=True)
    assert _flag(argv, "--resume_from_checkpoint") == "latest"


def test_extra_flags_land_at_the_end(world) -> None:
    """docs/03 §6 fights OOM by adding flags; they must reach the script."""
    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"],
                      extra=["--enable_xformers_memory_efficient_attention"])
    assert argv[-1] == "--enable_xformers_memory_efficient_attention"


# --------------------------------------------------------------------------- #
# the validation prompt


def test_validation_prompt_is_a_val_prompt_with_the_trigger(world) -> None:
    prompt = validation_prompt("a", brands_dir=world["brands_dir"], prompts_dir=world["prompts_dir"])
    records = prompts_mod.read_jsonl(world["prompts_dir"] / "val_a.jsonl")
    assert prompt.startswith("syna style")
    assert prompt == prompts_mod.prompt_for_mode(records[0], "lora")


def test_validation_prompt_never_comes_from_the_test_split(world) -> None:
    """Hard rule 4: a test prompt may not influence training in any way."""
    prompt = validation_prompt("a", brands_dir=world["brands_dir"], prompts_dir=world["prompts_dir"])
    test_prompts = {r["prompt"] for r in prompts_mod.read_jsonl(world["prompts_dir"] / "test_a.jsonl")}
    assert not any(p in prompt for p in test_prompts)


def test_validation_prompt_falls_back_to_the_trigger_with_no_prompt_sets(world) -> None:
    prompt = validation_prompt("a", brands_dir=world["brands_dir"], prompts_dir=world["root"] / "nowhere")
    assert prompt == "syna style"


def test_the_prompt_survives_as_one_argument(world) -> None:
    """A prompt has spaces in it; the shell wrapper reads NUL-separated argv for
    exactly this reason."""
    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"])
    assert " " in _flag(argv, "--validation_prompt")
    assert argv.count(_flag(argv, "--validation_prompt")) == 1


# --------------------------------------------------------------------------- #
# preflight


def test_preflight_passes_on_a_clean_project(world) -> None:
    assert preflight("a", world["train_config"], brands_dir=world["brands_dir"]) == []


def test_preflight_names_check_data_for_a_bad_kit(world) -> None:
    brand_yaml = world["brands_dir"] / "a" / "brand.yaml"
    kit = yaml.safe_load(brand_yaml.read_text())
    kit["display_name"] = "CHANGE-ME"
    brand_yaml.write_text(yaml.safe_dump(kit))
    problems = preflight("a", world["train_config"], brands_dir=world["brands_dir"])
    assert problems and "make check-data" in problems[0]


def test_preflight_catches_a_missing_metadata_file(world) -> None:
    (world["brands_dir"] / "a" / "train" / "metadata.jsonl").unlink()
    problems = preflight("a", world["train_config"], brands_dir=world["brands_dir"])
    assert any("metadata.jsonl" in p for p in problems)


def test_preflight_catches_the_missing_diffusers_script_and_quotes_the_fetch(world) -> None:
    world["script"].unlink()
    problems = preflight("a", world["train_config"], brands_dir=world["brands_dir"])
    assert len(problems) == 1
    assert "raw.githubusercontent.com/huggingface/diffusers" in problems[0]


def test_preflight_catches_a_missing_train_directory(world) -> None:
    train_dir = world["brands_dir"] / "a" / "train"
    for path in train_dir.iterdir():
        path.unlink()
    train_dir.rmdir()
    problems = preflight("a", world["train_config"], brands_dir=world["brands_dir"])
    assert any("docs/03" in p for p in problems)


# --------------------------------------------------------------------------- #
# checkpoints and metadata


def test_checkpoint_steps_are_the_documented_500_1000_1500(world) -> None:
    assert checkpoint_steps(world["train_config"]) == [500, 1000, 1500]


def test_checkpoint_steps_stop_at_max_train_steps() -> None:
    assert checkpoint_steps({"checkpointing_steps": 400, "max_train_steps": 1000}) == [400, 800]


def test_train_meta_records_the_exact_command_and_the_script_hash(world) -> None:
    import hashlib

    argv = build_argv("a", world["train_config"], CONFIG, brands_dir=world["brands_dir"],
                      lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"])
    meta = train_meta("a", argv, world["train_config"], CONFIG)
    assert meta["command"] == argv
    assert meta["command_line"] == " ".join(argv)
    assert meta["script_sha256"] == hashlib.sha256(world["script"].read_bytes()).hexdigest()
    assert meta["checkpoint_steps"] == [500, 1000, 1500]
    # The environment record is the same one every result file carries, so the
    # diffusers and accelerate versions that trained this LoRA are in it.
    assert "git_commit" in meta["manifest"] and "git_dirty" in meta["manifest"]
    assert meta["manifest"]["config_hash"]


def test_write_meta_lands_next_to_the_weights(world) -> None:
    path = write_meta({"brand": "a"}, world["lora_dir"] / "lora_a")
    assert path == world["lora_dir"] / "lora_a" / META_FILE
    assert json.loads(path.read_text())["brand"] == "a"


def test_load_train_config_reads_the_committed_file() -> None:
    config = load_train_config(Path("configs/train.yaml"))
    assert config["max_train_steps"] == 1500
    assert config["checkpointing_steps"] == 500


def test_load_train_config_names_the_missing_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="no training config"):
        load_train_config(tmp_path / "train.yaml")


# --------------------------------------------------------------------------- #
# CLI


def _argv(world, *extra: str) -> list[str]:
    return [
        "--brand", "a",
        "--config", str(world["config_path"]),
        "--train-config", str(world["train_config_path"]),
        "--brands-dir", str(world["brands_dir"]),
        "--prompts-dir", str(world["prompts_dir"]),
        "--lora-dir", str(world["lora_dir"]),
        *extra,
    ]


def test_print_argv_emits_nul_separated_arguments_and_writes_meta(world, capsys) -> None:
    assert main(_argv(world, "--print-argv")) == 0
    printed = capsys.readouterr().out.split("\0")
    assert printed == build_argv(
        "a", world["train_config"], yaml.safe_load(world["config_path"].read_text()),
        brands_dir=world["brands_dir"], lora_dir=world["lora_dir"], prompts_dir=world["prompts_dir"],
    )
    meta = json.loads((world["lora_dir"] / "lora_a" / META_FILE).read_text())
    assert meta["command"] == printed


def test_a_dry_run_writes_nothing(world, capsys) -> None:
    """Looking at the command must not leave a train_meta.json behind for a run
    that never happened."""
    assert main(_argv(world)) == 0
    assert "accelerate launch" in capsys.readouterr().out
    assert not (world["lora_dir"] / "lora_a" / META_FILE).exists()


def test_the_cli_refuses_a_project_that_would_waste_the_gpu(world, capsys) -> None:
    world["script"].unlink()
    assert main(_argv(world, "--print-argv")) == 1
    captured = capsys.readouterr()
    assert "cannot train" in captured.err
    # Nothing on stdout: the wrapper execs stdout, so a refusal must not look
    # like a command.
    assert captured.out == ""


def test_the_cli_warns_when_no_checkpoint_lands_on_the_final_step(world, capsys) -> None:
    world["train_config_path"].write_text(
        yaml.safe_dump({**world["train_config"], "checkpointing_steps": 700})
    )
    assert main(_argv(world, "--print-argv")) == 0
    assert "none on the final step" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# the shell wrapper


def test_the_wrapper_execs_what_the_module_prints(world) -> None:
    """scripts/train_lora.sh is the one piece that cannot be imported, so it is
    driven here with a fake interpreter and a fake `accelerate`."""
    root = world["root"]
    fake_python = root / "fake_python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        # Stand in for `python -m brandforge.gen.train --print-argv`: emit an
        # argv whose first element is a recorder and whose prompt has spaces.
        'printf "%s\\0" "$(dirname "$0")/fake_accelerate" launch train.py '
        '--validation_prompt "syna style, a shoe on wet asphalt" --output_dir runs/lora_a\n'
    )
    recorder = root / "argv.txt"
    fake_accelerate = root / "fake_accelerate"
    fake_accelerate.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > {recorder}\n'
    )
    fake_python.chmod(0o755)
    fake_accelerate.chmod(0o755)

    script = Path("scripts/train_lora.sh").resolve()
    done = subprocess.run(
        ["bash", str(script), "a"],
        cwd=root, env={"PY": str(fake_python), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert recorder.read_text().splitlines() == [
        "launch", "train.py",
        "--validation_prompt", "syna style, a shoe on wet asphalt",
        "--output_dir", "runs/lora_a",
    ]


def test_the_wrapper_fails_loudly_when_the_module_produces_nothing(world) -> None:
    root = world["root"]
    failing = root / "failing_python"
    failing.write_text("#!/usr/bin/env bash\necho 'ERROR cannot train' >&2\nexit 1\n")
    failing.chmod(0o755)
    done = subprocess.run(
        ["bash", str(Path("scripts/train_lora.sh").resolve()), "a"],
        cwd=root, env={"PY": str(failing), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 1
    assert "produced no command" in done.stderr


def test_the_wrapper_needs_a_brand(world) -> None:
    done = subprocess.run(
        ["bash", str(Path("scripts/train_lora.sh").resolve())],
        cwd=world["root"], capture_output=True, text=True, check=False,
    )
    assert done.returncode == 2
    assert "usage" in done.stderr


def test_the_entry_point_script_is_a_shim() -> None:
    """`make train` runs the wrapper, which must stay thin enough that the
    tested module is what actually decides anything."""
    text = Path("scripts/train_lora.sh").read_text()
    assert "brandforge.gen.train" in text
    assert "--pretrained_model_name_or_path" not in text  # flags live in one place


def test_module_runs_as_a_script(world) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "brandforge.gen.train", *_argv(world)],
        cwd=Path.cwd(), capture_output=True, text=True, check=False,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
    )
    assert done.returncode == 0, done.stderr
    assert "accelerate launch" in done.stdout
