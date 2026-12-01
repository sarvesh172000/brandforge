"""Checkpoint selection on val prompts (T06, docs/02 §3.3).

Training writes a LoRA every 500 steps. The last one is not automatically the
best one: past some point the adapter keeps getting better at the brand's
palette while getting worse at the prompt. Selection measures that trade-off
and picks a checkpoint, on **val** prompts only -- test prompts select nothing
(hard rule 4).

The rule, from docs/02 §3.3: generate the val prompts once per checkpoint at a
matched seed, keep the checkpoints whose mean CLIPScore stays within 3% of base,
and among those take the highest brand quality; ties go to the **earlier**
checkpoint, because fewer steps on a few dozen images means less memorisation.

**Why "quality" and not the composite.** Selection runs before calibration, so
no threshold and no fitted weights exist yet. Deciding with a made-up threshold
would be an invented number, so quality here is explicitly provisional: equal
weights on palette and style, with the hard gates zeroing an image outright, and
it is used for this ranking and nothing else. Calibration (T08) later fits the
real weights against human ratings and never reads these.

Selection is non-destructive. Every checkpoint stays on disk and the choice is
recorded in `runs/lora_<brand>/selected.json`, which `resolve_lora_path` reads,
so a different choice is one file away and never a retrain.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from brandforge.common.manifest import RESULTS_DIR, write_result
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import read_jsonl
from brandforge.gen.pipeline import (
    GEN_DIR,
    LORA_DIR,
    SELECTED_FILE,
    SdxlGenerator,
    write_results,
)

WEIGHT_FILE = "pytorch_lora_weights.safetensors"
CKPT_PREFIX = "checkpoint-"
CLIP_TOLERANCE = 0.03          # docs/02 §3.3: within 3% of base
REFERENCE_SET = "base"
SEED_INDEX = 0                 # one seed per val prompt, the same one for every checkpoint

Scorer = Callable[[Path], pd.DataFrame]


# --------------------------------------------------------------------------- #
# candidates


@dataclass(frozen=True)
class Checkpoint:
    """One set of LoRA weights that selection may choose."""

    step: int | None           # None = the final weights in runs/lora_<brand>/
    path: Path

    @property
    def label(self) -> str:
        return "final" if self.step is None else str(self.step)

    @property
    def sort_key(self) -> int:
        return 10**9 if self.step is None else self.step

    def adapter_name(self, brand: str) -> str:
        return f"brand_{brand}_{self.label}"

    def set_name(self, brand: str) -> str:
        return f"val_{brand}_ckpt{self.label}"


def discover_checkpoints(brand: str, lora_dir: Path = LORA_DIR) -> list[Checkpoint]:
    """Every checkpoint of brand `brand`'s LoRA, earliest first.

    `checkpoint-<step>/` directories are what accelerate writes at every
    `--checkpointing_steps`. A run trained with checkpointing off leaves only
    the final weights, which is then the single candidate -- selection still
    reports its numbers, it simply has no choice to make.
    """
    root = Path(lora_dir) / f"lora_{brand}"
    found = [
        Checkpoint(int(path.name[len(CKPT_PREFIX):]), path)
        for path in sorted(root.glob(f"{CKPT_PREFIX}*"))
        if path.is_dir() and path.name[len(CKPT_PREFIX):].isdigit() and (path / WEIGHT_FILE).exists()
    ]
    if found:
        # The final weights duplicate the last checkpoint, so they are not a
        # separate candidate: generating them again would buy a meaningless tie.
        return sorted(found, key=lambda c: c.sort_key)
    if (root / WEIGHT_FILE).exists():
        return [Checkpoint(None, root)]
    return []


# --------------------------------------------------------------------------- #
# scoring


def provisional_quality(frame: pd.DataFrame) -> float:
    """Equal-weight palette and style, with the hard gates zeroing an image.

    The stand-in for a composite that does not exist yet. Text and NSFW are
    gates rather than terms here for the same reason they are in the calibrated
    composite (docs/04 §4): an image with a logo in it is not a better
    checkpoint's image because its palette happened to be good.
    """
    if frame.empty:
        return float("nan")
    gate_ok = frame["text_ok"].astype(bool) & frame["safe_ok"].astype(bool)
    per_image = (frame["palette"].astype(float) + frame["style"].astype(float)) / 2.0
    return float(per_image.where(gate_ok, 0.0).mean())


@dataclass
class CheckpointScore:
    """What one checkpoint scored on the val prompts."""

    step: int | None
    label: str
    n_images: int
    quality: float
    palette_mean: float
    style_mean: float
    clipscore_mean: float
    gate_fail_rate: float
    gpu_s: float
    clip_ratio: float | None = None
    eligible: bool | None = None

    @property
    def sort_key(self) -> int:
        return 10**9 if self.step is None else self.step

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "label": self.label,
            "n_images": self.n_images,
            "quality": self.quality,
            "palette_mean": self.palette_mean,
            "style_mean": self.style_mean,
            "clipscore_mean": self.clipscore_mean,
            "gate_fail_rate": self.gate_fail_rate,
            "gpu_s": self.gpu_s,
            "clip_ratio": self.clip_ratio,
            "eligible": self.eligible,
        }


def score_frame(frame: pd.DataFrame, checkpoint: Checkpoint | None = None) -> CheckpointScore:
    """Summarise one scored set. `checkpoint=None` means the base reference."""
    return CheckpointScore(
        step=checkpoint.step if checkpoint else None,
        label=checkpoint.label if checkpoint else REFERENCE_SET,
        n_images=len(frame),
        quality=provisional_quality(frame),
        palette_mean=float(frame["palette"].astype(float).mean()),
        style_mean=float(frame["style"].astype(float).mean()),
        clipscore_mean=float(frame["clipscore"].astype(float).mean()),
        gate_fail_rate=float(
            (~(frame["text_ok"].astype(bool) & frame["safe_ok"].astype(bool))).mean()
        ),
        gpu_s=float(frame["gpu_s"].astype(float).sum()),
    )


def apply_clip_constraint(
    scores: Sequence[CheckpointScore],
    base: CheckpointScore,
    *,
    tolerance: float = CLIP_TOLERANCE,
) -> list[CheckpointScore]:
    """Fill `clip_ratio` and `eligible` against the base CLIPScore mean."""
    out = []
    for score in scores:
        ratio = (
            score.clipscore_mean / base.clipscore_mean
            if base.clipscore_mean not in (0.0, None) and pd.notna(base.clipscore_mean)
            else None
        )
        score.clip_ratio = None if ratio is None else float(ratio)
        score.eligible = None if ratio is None else bool(ratio >= 1.0 - tolerance)
        out.append(score)
    return out


def select(scores: Sequence[CheckpointScore]) -> CheckpointScore | None:
    """Highest quality among the eligible checkpoints; ties to the earlier one."""
    eligible = [s for s in scores if s.eligible]
    if not eligible:
        return None
    return max(eligible, key=lambda s: (s.quality, -s.sort_key))


# --------------------------------------------------------------------------- #
# the run


@dataclass
class Selection:
    """The outcome of one brand's selection run."""

    brand: str
    base: CheckpointScore
    scores: list[CheckpointScore]
    chosen: CheckpointScore | None
    checkpoints: dict[str, str] = field(default_factory=dict)
    tolerance: float = CLIP_TOLERANCE

    def metrics(self) -> dict:
        return {
            "brand": self.brand,
            "n_val_prompts": self.base.n_images,
            "seed_index": SEED_INDEX,
            "selection_rule": (
                "highest provisional quality -- equal-weight palette and style, hard gates "
                "zeroing an image -- among checkpoints whose mean CLIPScore is within "
                f"{self.tolerance:.0%} of base; ties to the earlier checkpoint"
            ),
            "quality_is_provisional": True,
            "clip_tolerance": self.tolerance,
            "clipscore_base_mean": self.base.clipscore_mean,
            "base": self.base.as_dict(),
            "checkpoints": [s.as_dict() for s in self.scores],
            "checkpoint_paths": self.checkpoints,
            "selected_step": self.chosen.step if self.chosen else None,
            "selected_label": self.chosen.label if self.chosen else None,
            "selected_quality": self.chosen.quality if self.chosen else None,
            "selected_clip_ratio": self.chosen.clip_ratio if self.chosen else None,
            "n_eligible": sum(1 for s in self.scores if s.eligible),
            "gpu_s_total": self.base.gpu_s + sum(s.gpu_s for s in self.scores),
        }


def write_selection(brand: str, chosen: CheckpointScore, path: Path, lora_dir: Path = LORA_DIR) -> Path:
    """Record the choice where `resolve_lora_path` will find it."""
    root = Path(lora_dir) / f"lora_{brand}"
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / SELECTED_FILE
    pointer.write_text(json.dumps({
        "brand": brand,
        "step": chosen.step,
        "label": chosen.label,
        "path": str(path),
        "quality": chosen.quality,
        "clip_ratio": chosen.clip_ratio,
        "selected_by": "make select",
    }, indent=2))
    return pointer


def _generate_and_score(
    generator: SdxlGenerator,
    records: Sequence[dict],
    *,
    brand: str,
    set_dir: Path,
    scorer: Scorer,
    mode: str,
    adapter_name: str | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    todo = [r for r in records if overwrite or not (set_dir / f"{r['id']}.png").exists()]
    if todo:
        results = generator.generate(
            todo, brand=brand, mode=mode, seed_index=SEED_INDEX, adapter_name=adapter_name,
        )
        write_results(results, set_dir)
    return scorer(set_dir)


def run(
    brand: str,
    *,
    generator: SdxlGenerator,
    scorer: Scorer,
    config: dict | None = None,
    prompts_dir: Path = PROMPTS_DIR,
    gen_dir: Path = GEN_DIR,
    lora_dir: Path = LORA_DIR,
    results_dir: Path | None = None,
    tolerance: float = CLIP_TOLERANCE,
    overwrite: bool = False,
    write: bool = True,
) -> Selection:
    """Score every checkpoint on the val prompts and record the choice."""
    config = config or {}
    prompts_path = Path(prompts_dir) / f"val_{brand}.jsonl"
    if not prompts_path.exists():
        raise ValueError(f"no val prompts at {prompts_path}. Run `make prompts` first.")
    records = read_jsonl(prompts_path)
    if not records:
        raise ValueError(f"{prompts_path} is empty")

    checkpoints = discover_checkpoints(brand, lora_dir)
    if not checkpoints:
        raise ValueError(
            f"no LoRA checkpoints under {Path(lora_dir) / f'lora_{brand}'}. "
            f"Run `make train BRAND={brand}` first (T03)."
        )

    # Base first, on the same prompts and the same seed (hard rule 5): it is the
    # CLIPScore reference every checkpoint is judged against.
    base_frame = _generate_and_score(
        generator, records, brand=brand, set_dir=Path(gen_dir) / f"val_{brand}_{REFERENCE_SET}",
        scorer=scorer, mode="base", overwrite=overwrite,
    )
    base = score_frame(base_frame)
    print(f"  base: CLIPScore {base.clipscore_mean:.4f} over {base.n_images} val images")

    scores = []
    for checkpoint in checkpoints:
        generator.load_adapter(checkpoint.adapter_name(brand), checkpoint.path)
        frame = _generate_and_score(
            generator, records, brand=brand, set_dir=Path(gen_dir) / checkpoint.set_name(brand),
            scorer=scorer, mode="lora", adapter_name=checkpoint.adapter_name(brand),
            overwrite=overwrite,
        )
        scores.append(score_frame(frame, checkpoint))
        print(
            f"  step {checkpoint.label}: quality {scores[-1].quality:.3f} "
            f"(palette {scores[-1].palette_mean:.3f}, style {scores[-1].style_mean:.3f}), "
            f"CLIPScore {scores[-1].clipscore_mean:.4f}"
        )

    scores = apply_clip_constraint(scores, base, tolerance=tolerance)
    chosen = select(scores)
    selection = Selection(
        brand=brand, base=base, scores=scores, chosen=chosen, tolerance=tolerance,
        checkpoints={c.label: str(c.path) for c in checkpoints},
    )

    if write:
        kwargs = {} if results_dir is None else {"results_dir": Path(results_dir)}
        path = write_result(f"ckpt_selection_{brand}", selection.metrics(), config, **kwargs)
        print(f"wrote {path}")
    if chosen is not None and write:
        by_label = {c.label: c for c in checkpoints}
        pointer = write_selection(brand, chosen, by_label[chosen.label].path, lora_dir)
        print(f"selected step {chosen.label} -> {pointer}")
    return selection


def explain(selection: Selection) -> str:
    """Why no checkpoint qualified, in the operator's terms."""
    worst = max((s.clip_ratio or 0.0) for s in selection.scores) if selection.scores else 0.0
    return (
        f"no checkpoint for brand {selection.brand!r} kept CLIPScore within "
        f"{selection.tolerance:.0%} of base: the best was {worst:.1%} of the base mean. "
        "The LoRA is trading prompt alignment for style. Retrain with fewer steps or a lower "
        "learning rate (configs/train.yaml), or checkpoint more often so there is an earlier "
        "candidate to choose."
    )


# --------------------------------------------------------------------------- #
# CLI


def default_scorer(brands_dir: Path, config: dict) -> Scorer:
    """Signals only: selection runs before a threshold exists."""
    from brandforge.eval.run import score_set

    def scorer(set_dir: Path) -> pd.DataFrame:
        return score_set(set_dir, brands_dir=brands_dir, config=config, params=None)

    return scorer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pick a LoRA checkpoint on val prompts (docs/02 §3.3).")
    parser.add_argument("--brand", required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--lora-dir", type=Path, default=LORA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--tolerance", type=float, default=CLIP_TOLERANCE)
    parser.add_argument("--overwrite", action="store_true", help="regenerate images that exist")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        generator = SdxlGenerator(config=config, brands_dir=args.brands_dir, lora_dir=args.lora_dir)
        selection = run(
            args.brand,
            generator=generator,
            scorer=default_scorer(args.brands_dir, config),
            config=config,
            prompts_dir=args.prompts_dir,
            gen_dir=args.gen_dir,
            lora_dir=args.lora_dir,
            results_dir=args.results_dir,
            tolerance=args.tolerance,
            overwrite=args.overwrite,
        )
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1

    if selection.chosen is None:
        print(f"ERROR {explain(selection)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
