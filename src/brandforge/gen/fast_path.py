"""The 4-step LCM fast path: tune it on val, then measure what it costs (T10).

Three numbers, in the order they have to be produced:

1. **CFG, tuned on val.** LCM-LoRA wants a much lower guidance scale than a
   30-step sampler. The grid {1.0, 1.5, 2.0} is swept on **val** prompts and
   scored with the already-frozen evaluator -- test prompts tune nothing
   (hard rule 4), and the threshold was frozen before any of this ran
   (docs/04 §5).
2. **Latency, p50 and p95 per image at batch 1 and batch 4.** Warm-up batches
   are generated and thrown away before the clock matters: the first call
   through a pipeline pays for allocation and kernel selection, and counting it
   would flatter whichever mode happened to run second.
3. **What the speed costs**, as a paired pass-rate difference on test prompts.
   A fast path that quietly drops ten points of brand compliance is not a fast
   path, it is a different product.

`speedup` is latency(G1) / latency(G2) at the same batch size, from the p50, so
one slow outlier cannot manufacture a speedup. `pass_drop_points` is G1 minus
G2 in points, positive when the fast path is worse; a negative value means LCM
did better, and is reported as it comes rather than clipped.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from brandforge.common.manifest import write_result
from brandforge.common.stats import paired_bootstrap_diff, wilson_ci
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config
from brandforge.data.prompts import OUT_DIR as PROMPTS_DIR
from brandforge.data.prompts import read_jsonl
from brandforge.eval.calibrate import paired_table
from brandforge.eval.composite import EvaluatorParams
from brandforge.eval.run import RUNS_DIR, apply_params
from brandforge.gen.pipeline import GEN_DIR, SdxlGenerator, mode_settings, write_results

RESULTS_DIR = Path("results")
CFG_GRID = (1.0, 1.5, 2.0)          # docs/02 §3.8
BATCH_SIZES = (1, 4)
WARMUP_BATCHES = 1
TIMED_BATCHES = 5
SLOW_MODE = "lora"                  # G1
FAST_MODE = "lora_lcm"              # G2
N_BOOTSTRAP = 10_000

Scorer = Callable[[Path], pd.DataFrame]


# --------------------------------------------------------------------------- #
# latency


@dataclass(frozen=True)
class LatencyResult:
    """Per-batch wall time for one (mode, batch size, cfg), warm-up excluded."""

    mode: str
    batch_size: int
    cfg: float
    steps: int
    batch_seconds: tuple[float, ...]

    @property
    def per_image_seconds(self) -> np.ndarray:
        return np.asarray(self.batch_seconds, dtype=float) / self.batch_size

    @property
    def p50(self) -> float:
        return float(np.percentile(self.per_image_seconds, 50))

    @property
    def p95(self) -> float:
        return float(np.percentile(self.per_image_seconds, 95))

    @property
    def images_per_s(self) -> float:
        return float(self.batch_size / np.mean(self.batch_seconds))

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "batch_size": self.batch_size,
            "cfg": self.cfg,
            "steps": self.steps,
            "n_batches": len(self.batch_seconds),
            "p50_s_per_image": self.p50,
            "p95_s_per_image": self.p95,
            "images_per_s": self.images_per_s,
        }


def measure_latency(
    generator: SdxlGenerator,
    records: Sequence[dict],
    *,
    brand: str,
    mode: str,
    batch_size: int,
    cfg: float | None = None,
    config: dict | None = None,
    warmup: int = WARMUP_BATCHES,
    repeats: int = TIMED_BATCHES,
) -> LatencyResult:
    """Time `repeats` batches of `batch_size`, after discarding `warmup` of them.

    Each batch is generated on its own so the timer brackets exactly one batch;
    `SdxlGenerator` already syncs the device on both sides of the clock
    (hard rule 7), so the seconds here are work done, not work queued.
    """
    needed = (warmup + repeats) * batch_size
    if len(records) < needed:
        raise ValueError(
            f"latency at batch {batch_size} needs {needed} prompts "
            f"({warmup} warm-up + {repeats} timed batches), got {len(records)}"
        )
    settings = mode_settings(mode, brand, config or generator.config, cfg=cfg)
    previous = generator.batch_size
    generator.batch_size = batch_size
    try:
        seconds = []
        for index in range(warmup + repeats):
            batch = records[index * batch_size : (index + 1) * batch_size]
            results = generator.generate(batch, brand=brand, mode=mode, cfg=cfg)
            if index >= warmup:
                # generate() divides the batch time across its images, so summing
                # the batch's images recovers the wall time of that one batch.
                seconds.append(float(sum(r.sidecar.gpu_s for r in results)))
    finally:
        generator.batch_size = previous
    return LatencyResult(mode, batch_size, settings.cfg, settings.steps, tuple(seconds))


def speedups(slow: dict[int, LatencyResult], fast: dict[int, LatencyResult]) -> dict:
    """latency(G1)/latency(G2) per batch size, from the p50."""
    out: dict = {}
    for batch_size in sorted(set(slow) & set(fast)):
        a, b = slow[batch_size], fast[batch_size]
        if b.p50 <= 0:
            raise ValueError(f"the fast path measured {b.p50} s/image at batch {batch_size}")
        out[f"speedup_b{batch_size}"] = float(a.p50 / b.p50)
        out[f"latency_{SLOW_MODE}_b{batch_size}"] = a.as_dict()
        out[f"latency_{FAST_MODE}_b{batch_size}"] = b.as_dict()
    missing = sorted(set(slow) ^ set(fast))
    if missing:
        raise ValueError(f"batch size(s) {missing} were measured for only one of the two modes")
    return out


# --------------------------------------------------------------------------- #
# CFG, tuned on val


@dataclass(frozen=True)
class CfgTrial:
    cfg: float
    n_images: int
    pass_rate: float
    composite_mean: float

    def as_dict(self) -> dict:
        return {
            "cfg": self.cfg,
            "n_images": self.n_images,
            "pass_rate": self.pass_rate,
            "composite_mean": self.composite_mean,
        }


def tune_cfg(
    generator: SdxlGenerator,
    records: Sequence[dict],
    *,
    brand: str,
    scorer: Scorer,
    params: EvaluatorParams,
    out_dir: Path = GEN_DIR,
    grid: Sequence[float] = CFG_GRID,
    overwrite: bool = False,
) -> tuple[CfgTrial, list[CfgTrial]]:
    """Sweep the guidance scale on **val** prompts and return the best setting.

    Ties go to the lower CFG: at equal brand compliance the cheaper setting
    wins, because CFG above 1 means a second, unconditional pass through the
    UNet on most pipelines.
    """
    if not records:
        raise ValueError(f"no val prompts for brand {brand}; run `make prompts` first")

    trials = []
    for cfg in grid:
        set_dir = Path(out_dir) / f"val_{brand}_lcm_cfg{cfg:g}".replace(".", "p")
        todo = [r for r in records if overwrite or not (set_dir / f"{r['id']}.png").exists()]
        if todo:
            results = generator.generate(todo, brand=brand, mode=FAST_MODE, cfg=cfg)
            write_results(results, set_dir)
        frame = apply_params(scorer(set_dir), params)
        if frame["passed"].isna().any():
            raise ValueError(
                "the CFG sweep scored an undecided image: the evaluator had no frozen "
                "threshold. Run `make calibrate` before the fast path (docs/04 §5)."
            )
        trials.append(
            CfgTrial(
                cfg=float(cfg),
                n_images=len(frame),
                pass_rate=float(frame["passed"].astype(bool).mean()),
                composite_mean=float(frame["composite"].mean()),
            )
        )
        print(f"  cfg {cfg}: pass {trials[-1].pass_rate:.1%} over {trials[-1].n_images} val images")

    best = max(trials, key=lambda t: (t.pass_rate, t.composite_mean, -t.cfg))
    return best, trials


# --------------------------------------------------------------------------- #
# what the speed costs


def pass_comparison(
    slow: pd.DataFrame,
    fast: pd.DataFrame,
    params: EvaluatorParams,
    *,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> dict:
    """Paired G1-vs-G2 pass rates on the same prompts and the same seeds."""
    pair = paired_table(
        apply_params(slow, params), apply_params(fast, params), suffixes=("_lora", "_lcm")
    )
    passed_slow = pair["passed_lora"].to_numpy(dtype=bool)
    passed_fast = pair["passed_lcm"].to_numpy(dtype=bool)
    diff = paired_bootstrap_diff(
        passed_slow.astype(float), passed_fast.astype(float), n_resamples=n_resamples, seed=seed
    )
    return {
        "n_prompts": len(pair),
        "pass_lora": wilson_ci(int(passed_slow.sum()), len(pair)),
        "pass_lora_lcm": wilson_ci(int(passed_fast.sum()), len(pair)),
        "pass_diff": diff,
        # Positive when the fast path is worse. Negative means LCM did better,
        # and is left as it comes rather than clipped to zero.
        "pass_drop_points": float(-diff["diff"] * 100.0),
        "clipscore_lora_mean": float(pair["clipscore_lora"].mean()),
        "clipscore_lora_lcm_mean": float(pair["clipscore_lcm"].mean()),
    }


def load_scored(set_name: str, runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    path = Path(runs_dir) / f"scores_{set_name}.parquet"
    if not path.exists():
        raise ValueError(f"no scored set at {path}. Run `make gen-eval` then `make score`.")
    return pd.read_parquet(path)


def fast_path_metrics(
    latency: dict,
    comparison: dict,
    *,
    cfg_choice: CfgTrial | None = None,
    cfg_trials: Sequence[CfgTrial] = (),
) -> dict:
    """The `fast_path.json` payload (docs/07 reads `speedup_b1`, `pass_drop_points`)."""
    metrics = {**latency, **comparison}
    if cfg_choice is not None:
        metrics["cfg_chosen"] = cfg_choice.cfg
        metrics["cfg_chosen_on"] = "val"
    if cfg_trials:
        metrics["cfg_sweep"] = [t.as_dict() for t in cfg_trials]
    return metrics


# --------------------------------------------------------------------------- #
# CLI


def default_scorer(brands_dir: Path, config: dict, params: EvaluatorParams) -> Scorer:
    from brandforge.eval.run import score_set

    def scorer(set_dir: Path) -> pd.DataFrame:
        return score_set(set_dir, brands_dir=brands_dir, config=config, params=params)

    return scorer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LCM fast-path benchmark (docs/02 §3.8).")
    parser.add_argument("--brand", help="which brand to benchmark; default the first configured")
    parser.add_argument("--tune", action="store_true", help="sweep CFG on val prompts first")
    parser.add_argument("--cfg", type=float, help="guidance scale to benchmark with")
    parser.add_argument("--batch", type=int, action="append", dest="batches")
    parser.add_argument("--warmup", type=int, default=WARMUP_BATCHES)
    parser.add_argument("--repeats", type=int, default=TIMED_BATCHES)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        brands = list(config.get("brands") or [])
        brand = args.brand or (brands[0] if brands else None)
        if not brand:
            parser.error("no brands configured; pass --brand")
        params = EvaluatorParams.load(
            Path((config.get("evaluator") or {}).get("params_file", "results/evaluator_params.json"))
        )
        batches = args.batches or list(BATCH_SIZES)

        generator = SdxlGenerator(config=config, brands_dir=args.brands_dir)
        generator.load_adapters([brand], with_lcm=True)

        cfg = args.cfg
        choice, trials = None, []
        if args.tune:
            print(f"tuning CFG on val prompts for brand {brand}")
            choice, trials = tune_cfg(
                generator,
                read_jsonl(args.prompts_dir / f"val_{brand}.jsonl"),
                brand=brand,
                scorer=default_scorer(args.brands_dir, config, params),
                params=params,
                out_dir=args.gen_dir,
            )
            cfg = choice.cfg if cfg is None else cfg
            print(f"chose cfg {choice.cfg} (pass {choice.pass_rate:.1%} on val)")

        records = read_jsonl(args.prompts_dir / f"test_{brand}.jsonl")
        slow, fast = {}, {}
        for batch_size in batches:
            print(f"timing batch {batch_size}")
            slow[batch_size] = measure_latency(
                generator, records, brand=brand, mode=SLOW_MODE, batch_size=batch_size,
                config=config, warmup=args.warmup, repeats=args.repeats,
            )
            fast[batch_size] = measure_latency(
                generator, records, brand=brand, mode=FAST_MODE, batch_size=batch_size,
                cfg=cfg, config=config, warmup=args.warmup, repeats=args.repeats,
            )

        metrics = fast_path_metrics(
            speedups(slow, fast),
            pass_comparison(
                load_scored(f"test_{brand}_{SLOW_MODE}", args.runs_dir),
                load_scored(f"test_{brand}_{FAST_MODE}", args.runs_dir),
                params, seed=args.seed, n_resamples=args.resamples,
            ),
            cfg_choice=choice,
            cfg_trials=trials,
        )
        metrics["brand"] = brand
        path = write_result("fast_path", metrics, config, args.results_dir)
        print(f"wrote {path}")
        print(
            f"  speedup b1 {metrics['speedup_b1']:.1f}x, "
            f"pass drop {metrics['pass_drop_points']:+.1f} points"
        )
        if choice is not None:
            print(
                f"  set generation.modes.lora_lcm.cfg: {choice.cfg} in {args.config} and re-run "
                "`make gen-eval` so the G2 set uses the tuned value"
            )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
