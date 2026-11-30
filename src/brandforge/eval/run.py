"""Score a generated set with every signal (T05, docs/04 §2).

Two files come out, and only one of them is a result:

* `runs/scores_<set>.parquet` -- one row per image, every signal, intermediate
  data, gitignored.
* `results/scores_<set>.json` -- the aggregates, written through
  `write_result()` because those are metrics and hard rule 1 allows no other
  route to disk.

The composite column is filled only when `results/evaluator_params.json` exists.
Before calibration the signals are still scored and stored; the pass/fail
decision is simply absent, rather than computed against a made-up threshold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from brandforge.common.manifest import write_result
from brandforge.common.sidecar import read_set
from brandforge.data.kit import BRANDS_DIR, CONFIG_PATH, load_config, load_kit
from brandforge.eval.align import DEFAULT_MODEL as CLIP_DEFAULT
from brandforge.eval.align import ClipScorer, normalize
from brandforge.eval.composite import EvaluatorParams, NotCalibratedError, decide
from brandforge.eval.palette import palette_adherence
from brandforge.eval.safety import DEFAULT_NSFW_MODEL as NSFW_DEFAULT
from brandforge.eval.safety import NsfwGate
from brandforge.eval.style import DEFAULT_MODEL as SIGLIP_DEFAULT
from brandforge.eval.style import SiglipEmbedder, brand_centroids, style_scores
from brandforge.eval.text import OcrGate

RUNS_DIR = Path("runs")
GEN_DIR = RUNS_DIR / "gen"


def score_set(
    set_dir: Path,
    *,
    brands_dir: Path = BRANDS_DIR,
    config: dict | None = None,
    embedder: SiglipEmbedder | None = None,
    scorer: ClipScorer | None = None,
    ocr: OcrGate | None = None,
    nsfw: NsfwGate | None = None,
    params: EvaluatorParams | None = None,
) -> pd.DataFrame:
    """Every signal for every image in one generated set."""
    config = config or {}
    eval_cfg = config.get("evaluator") or {}
    set_dir = Path(set_dir)
    cars = read_set(set_dir)

    # Every *configured* brand, not only the ones in this set: `style_other` and
    # `palette_other` are what brand B's evaluator would say about brand A's
    # image, and leakage (docs/04 §2) is exactly that number. Scoring a
    # single-brand set against itself alone would leave both undefined.
    brand_ids = sorted({c.brand for c in cars})
    all_brands = sorted(set(config.get("brands") or []) | set(brand_ids))
    kits = {b: load_kit(b, brands_dir) for b in all_brands}
    images = [Image.open(set_dir / c.image).convert("RGB") for c in cars]

    models = config.get("models") or {}
    embedder = embedder or SiglipEmbedder(model_name=models.get("siglip", SIGLIP_DEFAULT))
    centroids = brand_centroids(all_brands, embedder, brands_dir)
    # encode_paths, not encode: generated images go through the content-hash cache
    # too, so re-scoring a set after a threshold change costs no GPU time.
    embeddings = embedder.encode_paths([set_dir / c.image for c in cars])

    scorer = scorer or ClipScorer(model_name=models.get("clip", CLIP_DEFAULT))
    clip_scores = scorer.score(images, [c.prompt for c in cars])

    ocr = ocr or OcrGate(
        conf_threshold=float(eval_cfg.get("ocr_conf", 0.5)),
        min_area=float(eval_cfg.get("ocr_min_area", 0.003)),
    )
    nsfw = nsfw or NsfwGate(
        model_name=models.get("nsfw", NSFW_DEFAULT),
        threshold=float(eval_cfg.get("nsfw_threshold", 0.5)),
    )
    de_threshold = float(eval_cfg.get("palette_de_threshold", 20.0))

    rows = []
    for i, car in enumerate(cars):
        kit = kits[car.brand]
        row: dict = {
            "image": car.image,
            "prompt_id": car.prompt_id,
            "brand": car.brand,
            "split": car.split,
            "mode": car.mode,
            "attempt": car.attempt,
            "seed": car.seed,
            "gpu_s": car.gpu_s,
            "palette": palette_adherence(images[i], kit.palette_hex, de_threshold),
            "palette_other": _best_other_palette(images[i], kits, car.brand, de_threshold),
            "clipscore": clip_scores[i],
        }
        row.update(style_scores(embeddings[i], centroids, car.brand))
        row.update(ocr(images[i]).as_row())
        row.update(nsfw(images[i]).as_row())
        rows.append(row)

    for im in images:
        im.close()
    return apply_params(pd.DataFrame(rows), params)


DECISION_COLUMNS = ("clipscore_norm", "composite", "above_threshold", "passed", "fail_reasons")


def apply_params(df: pd.DataFrame, params: EvaluatorParams | None) -> pd.DataFrame:
    """Fill `clipscore_norm` and the pass/fail decision from frozen params.

    Kept separate from signal scoring because calibration (T08) re-decides a
    set that was already scored before the threshold existed -- no models, no
    GPU, and provably the same rule as the one `score_set` applies, because it
    is this function in both cases.

    With no params, or before a base median exists, the signals stand and the
    decision is absent rather than computed against a made-up threshold.
    """
    df = df.copy()
    base_median = params.clipscore_base_median if params is not None else None
    if params is None or not base_median:
        return df.assign(**{c: (np.nan if c in ("clipscore_norm", "composite") else None)
                            for c in DECISION_COLUMNS})

    df["clipscore_norm"] = normalize(df["clipscore"].to_numpy(dtype=float), float(base_median))
    verdicts = []
    for row in df.itertuples(index=False):
        if not np.isfinite(row.clipscore_norm):
            verdicts.append(
                {"composite": np.nan, "above_threshold": None, "passed": None, "fail_reasons": None}
            )
            continue
        verdict = decide(
            palette=row.palette,
            style=row.style,
            clipscore_norm=row.clipscore_norm,
            text_ok=row.text_ok,
            safe_ok=row.safe_ok,
            params=params,
        )
        verdict["fail_reasons"] = ",".join(verdict["fail_reasons"])
        verdicts.append(verdict)
    for column in DECISION_COLUMNS[1:]:
        df[column] = [v[column] for v in verdicts]
    return df


def _best_other_palette(image, kits: dict, brand: str, de_threshold: float) -> float:
    """Palette adherence against the best-matching *other* brand's palette.

    The mirror of `style_other`: the strongest competing claim on this image.
    NaN when the project has only one brand, which is honest -- there is nothing
    for it to leak into.
    """
    others = [palette_adherence(image, k.palette_hex, de_threshold)
              for b, k in kits.items() if b != brand]
    return max(others) if others else float("nan")


def aggregate(df: pd.DataFrame) -> dict:
    """Set-level metrics (docs/04 §2 'Signal means'). Means only -- CIs belong
    to the paired comparisons in T08, which resample over prompts."""
    metrics: dict = {
        "n_images": len(df),
        "brands": sorted(df["brand"].unique().tolist()),
        "modes": sorted(df["mode"].unique().tolist()),
        "palette_mean": float(df["palette"].mean()),
        "palette_other_mean": float(df["palette_other"].mean()),
        "style_mean": float(df["style"].mean()),
        "style_other_mean": float(df["style_other"].mean()),
        "clipscore_mean": float(df["clipscore"].mean()),
        "text_fail_rate": float((~df["text_ok"].astype(bool)).mean()),
        "nsfw_fail_rate": float((~df["safe_ok"].astype(bool)).mean()),
        "style_leak_rate": float(df["style_is_leak"].astype(bool).mean()),
        "gpu_s_total": float(df["gpu_s"].sum()),
    }
    if df["composite"].notna().any():
        metrics["composite_mean"] = float(df["composite"].mean())
        metrics["pass_rate"] = float(df["passed"].astype(bool).mean())
        metrics["calibrated"] = True
    else:
        metrics["calibrated"] = False
    return metrics


def run(
    set_name: str,
    *,
    gen_dir: Path = GEN_DIR,
    brands_dir: Path = BRANDS_DIR,
    config_path: Path = CONFIG_PATH,
    runs_dir: Path = RUNS_DIR,
    **backends,
) -> tuple[Path, Path]:
    config = load_config(config_path)
    params_path = Path((config.get("evaluator") or {}).get("params_file", "results/evaluator_params.json"))
    try:
        params = EvaluatorParams.load(params_path)
    except NotCalibratedError:
        params = None
        print(f"note: {params_path} does not exist yet; signals scored, pass/fail left blank")

    df = score_set(gen_dir / set_name, brands_dir=brands_dir, config=config, params=params, **backends)

    table_path = Path(runs_dir) / f"scores_{set_name}.parquet"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(table_path, index=False)

    result_path = write_result(f"scores_{set_name}", aggregate(df), config)
    print(f"wrote {table_path} ({len(df)} rows) and {result_path}")
    return table_path, result_path


def discover_sets(gen_dir: Path = GEN_DIR) -> list[str]:
    gen_dir = Path(gen_dir)
    if not gen_dir.is_dir():
        return []
    return sorted(p.name for p in gen_dir.iterdir() if p.is_dir() and any(p.glob("*.json")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score generated sets with every evaluator signal.")
    parser.add_argument("--set", dest="set_name", help="name of a directory under runs/gen/")
    parser.add_argument("--all", action="store_true", help="score every set under runs/gen/")
    parser.add_argument("--gen-dir", type=Path, default=GEN_DIR)
    parser.add_argument("--brands-dir", type=Path, default=BRANDS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)

    if not args.set_name and not args.all:
        parser.error("pass --set <name> or --all")
    names = [args.set_name] if args.set_name else discover_sets(args.gen_dir)
    if not names:
        print(f"ERROR no generated sets under {args.gen_dir}", file=sys.stderr)
        return 1
    try:
        for name in names:
            run(name, gen_dir=args.gen_dir, brands_dir=args.brands_dir, config_path=args.config)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
