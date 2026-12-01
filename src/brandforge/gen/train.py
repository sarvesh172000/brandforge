"""The LoRA training command, built in one place (T03, docs/02 §3.3).

Training itself is diffusers' `train_text_to_image_lora_sdxl.py`, copied into
`scripts/` at the tag matching the installed diffusers (docs/03 §4). This module
does the three things around it that are ours:

1. **Preflight.** Every condition that would waste an hour of GPU time is
   checked first -- the kit validates, `train/` holds `metadata.jsonl`, the
   training script is actually on disk -- and each failure names the command
   that fixes it.
2. **The command.** Hyperparameters come from `configs/train.yaml` and model
   ids from `configs/default.yaml`, so the flags in docs/06 §1 are generated
   rather than retyped per brand.
3. **`runs/lora_<brand>/train_meta.json`.** The exact argv, the git commit, and
   the SHA-256 of the training script, written *before* the run starts. The
   script is a downloaded file that is not in our history, so its hash is the
   only thing that pins what actually trained these weights.

`scripts/train_lora.sh` is a thin wrapper: it asks this module for the argv and
execs it. One source of truth means the command that runs and the command
recorded in `train_meta.json` cannot drift apart.

Nothing here imports torch. The command is a list of strings, so the whole of
it -- flags, config plumbing, preflight, metadata -- is testable on a laptop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from brandforge.common.manifest import run_manifest
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config, load_kit
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import prompt_for_mode, read_jsonl
from brandforge.gen.pipeline import LORA_DIR

TRAIN_CONFIG_PATH = Path("configs/train.yaml")
META_FILE = "train_meta.json"
LAUNCHER = ("accelerate", "launch")
DEFAULT_SCRIPT = Path("scripts/train_text_to_image_lora_sdxl.py")

#: docs/03 §4, quoted verbatim so an operator can paste it after a failed preflight.
SCRIPT_FETCH = (
    'V=$(python -c "import diffusers;print(diffusers.__version__)") && '
    "wget -O {path} "
    "https://raw.githubusercontent.com/huggingface/diffusers/v$V/"
    "examples/text_to_image/train_text_to_image_lora_sdxl.py"
)


def load_train_config(path: Path = TRAIN_CONFIG_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ValueError(f"no training config at {path}")
    return yaml.safe_load(path.read_text()) or {}


# --------------------------------------------------------------------------- #
# preflight


def preflight(
    brand: str,
    train_config: dict,
    *,
    brands_dir: Path = BRANDS_DIR,
    script_path: Path | None = None,
) -> list[str]:
    """Everything that would make this run pointless, as fixable messages.

    Checked before the GPU is touched: a two-hour run that dies on a missing
    `metadata.jsonl`, or trains on a kit that `make check-data` would reject, is
    GPU-seconds spent on nothing.
    """
    problems: list[str] = []
    brand_dir = Path(brands_dir) / brand

    try:
        load_kit(brand, brands_dir)
    except ValueError as exc:
        problems.append(f"{exc}\n  fix: `make check-data`")

    train_dir = brand_dir / "train"
    if not train_dir.is_dir():
        problems.append(
            f"no training images at {train_dir}\n"
            "  fix: build the brand kit (docs/03 §3), then `make check-data`"
        )
    elif not (train_dir / "metadata.jsonl").exists():
        problems.append(
            f"{train_dir} has no metadata.jsonl, which the ImageFolder loader requires "
            '(one {"file_name": ..., "text": ...} per line, docs/06 §1)'
        )

    script = Path(script_path or train_config.get("script") or DEFAULT_SCRIPT)
    if not script.exists():
        problems.append(
            f"no training script at {script}\n  fix: " + SCRIPT_FETCH.format(path=script)
        )
    return problems


# --------------------------------------------------------------------------- #
# the command


def validation_prompt(brand: str, *, brands_dir: Path = BRANDS_DIR, prompts_dir: Path = PROMPTS_DIR) -> str:
    """A validation prompt for the training script's periodic samples.

    The first **val** prompt, run through `prompt_for_mode` so the trigger is
    attached exactly the way the generator will attach it later. Test prompts
    are never touched (hard rule 4), and nothing is invented: with no prompt
    sets on disk yet the trigger alone is the honest fallback.
    """
    path = Path(prompts_dir) / f"val_{brand}.jsonl"
    if path.exists():
        records = read_jsonl(path)
        if records:
            return prompt_for_mode(records[0], "lora")
    return load_kit(brand, brands_dir).trigger


def build_argv(
    brand: str,
    train_config: dict,
    config: dict | None = None,
    *,
    brands_dir: Path = BRANDS_DIR,
    lora_dir: Path = LORA_DIR,
    prompts_dir: Path = PROMPTS_DIR,
    resume: bool = False,
    extra: list[str] | None = None,
) -> list[str]:
    """The `accelerate launch` command for one brand (docs/06 §1)."""
    models = (config or {}).get("models") or {}
    script = str(train_config.get("script") or DEFAULT_SCRIPT)
    output_dir = Path(lora_dir) / f"lora_{brand}"

    argv = [
        *LAUNCHER,
        script,
        "--pretrained_model_name_or_path", str(models.get("sdxl", "stabilityai/stable-diffusion-xl-base-1.0")),
        "--pretrained_vae_model_name_or_path", str(models.get("vae", "madebyollin/sdxl-vae-fp16-fix")),
        # The folder that holds the images and metadata.jsonl, never brands/<id>:
        # the ImageFolder loader would otherwise see brand.yaml and provenance.csv.
        "--train_data_dir", str(Path(brands_dir) / brand / "train"),
        "--image_column", "image",
        "--caption_column", "text",
        "--resolution", str(int(train_config.get("resolution", 1024))),
        "--train_batch_size", str(int(train_config.get("train_batch_size", 1))),
        "--gradient_accumulation_steps", str(int(train_config.get("gradient_accumulation_steps", 4))),
        "--rank", str(int(train_config.get("rank", 16))),
        "--learning_rate", f"{float(train_config.get('learning_rate', 1e-4)):g}",
        "--lr_scheduler", str(train_config.get("lr_scheduler", "constant")),
        "--lr_warmup_steps", str(int(train_config.get("lr_warmup_steps", 0))),
        "--max_train_steps", str(int(train_config.get("max_train_steps", 1500))),
        "--checkpointing_steps", str(int(train_config.get("checkpointing_steps", 500))),
        "--mixed_precision", str(train_config.get("mixed_precision", "fp16")),
        "--seed", str(int(train_config.get("seed", 42))),
        "--validation_prompt", validation_prompt(brand, brands_dir=brands_dir, prompts_dir=prompts_dir),
        "--output_dir", str(output_dir),
    ]
    for flag, key in (
        ("--random_flip", "random_flip"),
        ("--gradient_checkpointing", "gradient_checkpointing"),
        ("--use_8bit_adam", "use_8bit_adam"),
    ):
        if train_config.get(key):
            argv.append(flag)
    if resume:
        # accelerate writes checkpoint-<step>/ under output_dir; "latest" picks
        # the highest step, which is what resuming an interrupted run means.
        argv += ["--resume_from_checkpoint", "latest"]
    return argv + list(extra or [])


def checkpoint_steps(train_config: dict) -> list[int]:
    """The steps the run will checkpoint at, which selection (T06) then scores."""
    every = int(train_config.get("checkpointing_steps", 500))
    total = int(train_config.get("max_train_steps", 1500))
    if every < 1:
        raise ValueError("checkpointing_steps must be >= 1")
    return list(range(every, total + 1, every))


# --------------------------------------------------------------------------- #
# metadata


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def train_meta(brand: str, argv: list[str], train_config: dict, config: dict | None = None) -> dict:
    """What produced these weights, written before the run starts.

    The environment half comes from `run_manifest()`, the same record every
    result file carries: git commit, dirty flag, and the installed diffusers,
    accelerate and torch versions, which is what a training run actually
    depends on. The training script itself is downloaded rather than committed
    (docs/03 §4), so its SHA-256 is the only record of which version trained
    these weights.
    """
    script = Path(argv[len(LAUNCHER)]) if len(argv) > len(LAUNCHER) else None
    return {
        "brand": brand,
        "command": list(argv),
        "command_line": " ".join(argv),
        "script": str(script) if script else None,
        "script_sha256": _sha256(script) if script else None,
        "train_config": train_config,
        "checkpoint_steps": checkpoint_steps(train_config),
        "manifest": run_manifest(config or {}),
    }


def write_meta(meta: dict, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / META_FILE
    path.write_text(json.dumps(meta, indent=2, default=str))
    return path


# --------------------------------------------------------------------------- #
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the LoRA training command for one brand (T03); `make train` runs it.",
    )
    parser.add_argument("--brand", required=True)
    parser.add_argument(
        "--print-argv",
        action="store_true",
        help="print the command NUL-separated for scripts/train_lora.sh to exec, "
             "and write train_meta.json because the run is about to start",
    )
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--lora-dir", type=Path, default=LORA_DIR)
    parser.add_argument("extra", nargs="*", help="further flags passed straight to the training script")
    args = parser.parse_args(argv)

    try:
        train_config = load_train_config(args.train_config)
        config = load_config(args.config)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1

    problems = preflight(args.brand, train_config, brands_dir=args.brands_dir)
    if problems:
        print(f"ERROR cannot train brand {args.brand!r}:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1

    steps = checkpoint_steps(train_config)
    if steps and steps[-1] != int(train_config.get("max_train_steps", 1500)):
        print(
            f"note: checkpoints land at {steps}, none on the final step "
            f"{train_config.get('max_train_steps')}; `make select` can only choose from these",
            file=sys.stderr,
        )

    command = build_argv(
        args.brand, train_config, config,
        brands_dir=args.brands_dir, lora_dir=args.lora_dir, prompts_dir=args.prompts_dir,
        resume=args.resume, extra=args.extra,
    )

    if not args.print_argv:
        # A dry run: print the command and write nothing, so inspecting it never
        # leaves behind a train_meta.json for a run that did not happen.
        print(" ".join(command))
        print(f"\n(dry run: nothing written; `make train BRAND={args.brand}` runs it)", file=sys.stderr)
        return 0

    meta_path = write_meta(
        train_meta(args.brand, command, train_config, config),
        Path(args.lora_dir) / f"lora_{args.brand}",
    )
    print(f"wrote {meta_path}", file=sys.stderr)
    sys.stdout.write("\0".join(command))
    return 0


if __name__ == "__main__":
    sys.exit(main())
