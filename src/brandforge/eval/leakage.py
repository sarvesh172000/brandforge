"""Cross-brand leakage: would brand B's evaluator accept brand A's image? (docs/04 §2)

The claim the project makes is that per-brand adapters keep customers separate.
That is only worth saying if it is measured in the direction a customer would
worry about: not "does A's image look like A", but "does A's image *also*
satisfy B" -- which is the same image judged against the other brand's palette
and the other brand's style centroid, with the same frozen weights and the same
threshold.

Both halves come straight out of the scored table: `palette_other` and
`style_other` are what the strongest *competing* brand would say (T05 scores
every image against every configured brand, which is why those columns exist).
Nothing is re-rendered and no model runs here.

Also reported: the nearest-centroid confusion rate, the share of images whose
closest brand centroid is not their own. It needs no threshold at all, so it
stays meaningful even if the calibrated one later moves.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from brandforge.common.manifest import write_result
from brandforge.common.stats import wilson_ci
from brandforge.data.kit import CONFIG_PATH, load_config
from brandforge.eval.composite import EvaluatorParams
from brandforge.eval.run import RUNS_DIR, apply_params

RESULTS_DIR = Path("results")


def as_other_brand(df: pd.DataFrame) -> pd.DataFrame:
    """The same images with the *other* brand's palette and style substituted.

    Only those two signals move: the gates and CLIPScore are brand-independent
    (unwanted text is unwanted for anyone, and the prompt is the prompt), so
    swapping them would measure something other than brand confusion.
    """
    missing = sorted({"palette_other", "style_other"} - set(df.columns))
    if missing:
        raise ValueError(
            f"the scored table has no {missing}; it was written before T05 scored every "
            "image against every configured brand. Re-run `make score`."
        )
    swapped = df.copy()
    swapped["palette"] = df["palette_other"]
    swapped["style"] = df["style_other"]
    return swapped


def leakage_for_set(df: pd.DataFrame, params: EvaluatorParams) -> dict:
    """Leakage and confusion for one brand's G1 set."""
    own = apply_params(df, params)
    other = apply_params(as_other_brand(df), params)

    undefined = int(other["composite"].isna().sum())
    if undefined == len(other):
        raise ValueError(
            "every image has an undefined cross-brand score: the project has only one "
            "brand, so there is nothing for it to leak into"
        )
    leaked = other["passed"].fillna(False).astype(bool)
    confused = df["style_is_leak"].astype(bool)
    return {
        "n_images": len(df),
        "leakage": float(leaked.mean()),
        "leakage_ci": wilson_ci(int(leaked.sum()), len(df)),
        "pass_own_brand": float(own["passed"].fillna(False).astype(bool).mean()),
        "confusion_rate": float(confused.mean()),
        "confusion_ci": wilson_ci(int(confused.sum()), len(df)),
        "palette_own_mean": float(df["palette"].mean()),
        "palette_other_mean": float(df["palette_other"].mean()),
        "style_own_mean": float(df["style"].mean()),
        "style_other_mean": float(np.nanmean(df["style_other"].to_numpy(dtype=float))),
    }


def leakage_metrics(frames: dict[str, pd.DataFrame], params: EvaluatorParams) -> dict:
    """`leakage_<brand>` per brand plus the pooled `leakage_macro` (docs/07 §1)."""
    if not frames:
        raise ValueError("no scored G1 sets to measure leakage on")

    metrics: dict = {"brands": sorted(frames)}
    per_brand = {brand: leakage_for_set(frames[brand], params) for brand in sorted(frames)}
    total_images = 0
    total_leaked = 0
    total_confused = 0
    for brand, stats in per_brand.items():
        metrics[f"leakage_{brand}"] = stats["leakage"]
        metrics[f"leakage_{brand}_ci"] = stats["leakage_ci"]
        metrics[f"confusion_{brand}"] = stats["confusion_rate"]
        metrics[f"detail_{brand}"] = stats
        total_images += stats["n_images"]
        total_leaked += stats["leakage_ci"]["successes"]
        total_confused += stats["confusion_ci"]["successes"]

    metrics["leakage_macro"] = float(total_leaked / total_images)
    metrics["leakage_macro_ci"] = wilson_ci(total_leaked, total_images)
    metrics["confusion_macro"] = float(total_confused / total_images)
    metrics["n_images"] = total_images
    return metrics


def load_g1_sets(brands: list[str], runs_dir: Path = RUNS_DIR) -> dict[str, pd.DataFrame]:
    frames = {}
    for brand in brands:
        path = Path(runs_dir) / f"scores_test_{brand}_lora.parquet"
        if not path.exists():
            raise ValueError(f"no scored G1 set at {path}. Run `make gen-eval` then `make score`.")
        frames[brand] = pd.read_parquet(path)
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-brand leakage on the G1 sets (docs/04 §2).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        params = EvaluatorParams.load(
            Path((config.get("evaluator") or {}).get("params_file", "results/evaluator_params.json"))
        )
        frames = load_g1_sets(list(config.get("brands") or []), args.runs_dir)
        metrics = leakage_metrics(frames, params)
        path = write_result("leakage", metrics, config, args.results_dir)
        print(f"wrote {path}")
        for brand in metrics["brands"]:
            print(f"  brand {brand}: leakage {metrics[f'leakage_{brand}']:.1%}, "
                  f"nearest-centroid confusion {metrics[f'confusion_{brand}']:.1%}")
        print(f"  macro: {metrics['leakage_macro']:.1%}")
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
