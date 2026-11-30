"""Calibrate the evaluator against the human ratings, then freeze it (T08, docs/04 §5).

The order is the whole point, and it is enforced here rather than trusted:

1. Join the 120 rated images to their scored signals and to the human labels.
2. Fit `w`, the bias and the feature statistics on the **calib** half only, and
   choose `tau` by F1 on the same half.
3. Freeze everything to `results/evaluator_params.json`.
4. *Only then* touch the **heldout** half, to report agreement.
5. *Only then* apply the frozen params to the test sets (G0/G1).

`RatingTable` records every read, and the run aborts if a heldout row was read
before the params were frozen. Hard rule 4 is otherwise a sentence in a document
that nothing checks; the circularity it protects against (docs/04 §3) is the
first thing an interviewer will push on, since the loop retries until the
evaluator says pass, so the loop's own pass rate proves nothing.

Inputs are the parquet tables `make score` already wrote, so calibration needs
no models and no GPU: it re-decides from stored signals.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from brandforge.common.manifest import write_result
from brandforge.common.stats import (
    paired_bootstrap_diff,
    ratio_bootstrap_ci,
    spearman_ci,
    wilson_ci,
)
from brandforge.data.kit import CONFIG_PATH, load_config
from brandforge.eval.composite import FEATURES, EvaluatorParams
from brandforge.eval.run import RUNS_DIR, apply_params
from brandforge.human.rating_app import RATINGS_PATH
from brandforge.human.rating_set import RATING_SET_PATH, read_set

RESULTS_DIR = Path("results")
PARAMS_PATH = Path("results/evaluator_params.json")
N_BOOTSTRAP = 5_000
#: An item needs at least this many raters before "majority publishable" means anything.
MIN_RATERS = 2
#: sklearn's inverse regularization strength. 60 rows and 3 features is a small
#: fit; leaving the default L2 in place keeps one lucky feature from dominating.
LOGREG_C = 1.0
GATE_COLUMNS = ("text_ok", "safe_ok")
#: A feature flatter than this carries no information at the scale these signals
#: live on (palette and style are 0-1, clipscore_norm is around 1). Testing for
#: an exact zero is not enough: a column that is constant in intent still comes
#: back from np.std as something like 3e-16, and dividing by that turns rounding
#: noise into a standardized feature with a real-looking weight.
MIN_FEATURE_STD = 1e-9


# --------------------------------------------------------------------------- #
# human labels


def load_human_labels(ratings_path: Path = RATINGS_PATH, *, min_raters: int = MIN_RATERS) -> pd.DataFrame:
    """One row per rated item: mean 1-5 rating and the majority publishable vote."""
    ratings_path = Path(ratings_path)
    if not ratings_path.exists():
        raise ValueError(
            f"no human ratings at {ratings_path}. Collect them first: `make boards`, "
            "`make rating-images` (GPU), `make rating-set`, then `make rating-app` for "
            "each rater (T07)."
        )
    raw = pd.read_csv(ratings_path)
    missing = sorted({"rater_id", "item_id", "score", "publishable"} - set(raw.columns))
    if missing:
        raise ValueError(f"{ratings_path} is missing columns {missing}")

    raw = raw.drop_duplicates(subset=["rater_id", "item_id"], keep="last")
    raw["score"] = pd.to_numeric(raw["score"], errors="coerce")
    raw["publishable"] = pd.to_numeric(raw["publishable"], errors="coerce")

    grouped = raw.groupby("item_id", sort=True)
    labels = pd.DataFrame(
        {
            "n_raters": grouped["rater_id"].nunique(),
            "mean_rating": grouped["score"].mean(),
            "publishable_votes": grouped["publishable"].sum(),
        }
    ).reset_index()
    labels["publishable_majority"] = (
        labels["publishable_votes"] > labels["n_raters"] / 2
    ).astype(int)

    thin = labels[labels["n_raters"] < min_raters]
    if not thin.empty:
        print(
            f"note: dropping {len(thin)} item(s) rated by fewer than {min_raters} raters "
            "(no majority is defined for them)"
        )
    return labels[labels["n_raters"] >= min_raters].reset_index(drop=True)


def rater_matrix(ratings_path: Path, item_ids: list[str], column: str = "score") -> np.ndarray:
    """(raters x items) with NaN where a rater did not rate that item."""
    raw = pd.read_csv(ratings_path).drop_duplicates(subset=["rater_id", "item_id"], keep="last")
    raw[column] = pd.to_numeric(raw[column], errors="coerce")
    wide = raw.pivot(index="rater_id", columns="item_id", values=column)
    return wide.reindex(columns=item_ids).to_numpy(dtype=float)


def inter_rater_reliability(ratings_path: Path, item_ids: list[str]) -> dict:
    """Krippendorff's alpha over all rated items, plus pairwise rater Spearman.

    Reported over every item, both halves: this measures the raters, not the
    evaluator, so withholding half of it would only make it noisier. The mean
    pairwise rho is the empirical ceiling on how well *anything* can track the
    mean rating, which is what makes a modest evaluator rho interpretable
    (docs/04 §2, "human-adjusted ceiling").
    """
    import krippendorff
    from scipy.stats import spearmanr

    scores = rater_matrix(ratings_path, item_ids, "score")
    publishable = rater_matrix(ratings_path, item_ids, "publishable")

    raters = sorted(pd.read_csv(ratings_path)["rater_id"].unique().tolist())
    pairwise = {}
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            both = np.isfinite(scores[i]) & np.isfinite(scores[j])
            if both.sum() < 3:
                continue
            rho = spearmanr(scores[i][both], scores[j][both]).statistic
            pairwise[f"{raters[i]}~{raters[j]}"] = float(rho) if np.isfinite(rho) else None

    values = [v for v in pairwise.values() if v is not None]
    return {
        "n_raters": len(raters),
        "raters": raters,
        "krippendorff_alpha": float(
            krippendorff.alpha(reliability_data=scores, level_of_measurement="ordinal")
        ),
        "krippendorff_alpha_publishable": float(
            krippendorff.alpha(reliability_data=publishable, level_of_measurement="nominal")
        ),
        "pairwise_rater_rho": pairwise,
        "mean_pairwise_rater_rho": float(np.mean(values)) if values else None,
    }


# --------------------------------------------------------------------------- #
# joining signals to labels


def load_scored_sets(set_names: list[str], runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """Concatenate `runs/scores_<set>.parquet` for the named sets."""
    frames = []
    for name in set_names:
        path = Path(runs_dir) / f"scores_{name}.parquet"
        if not path.exists():
            raise ValueError(
                f"no scored table at {path}. Score the generated sets first: `make score`."
            )
        frame = pd.read_parquet(path)
        frame["set_name"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class RatingTable:
    """The joined table, which remembers whether anything read the heldout half.

    Not a convention: `calibrate()` refuses to freeze params if `heldout_reads`
    is non-zero, so the split survives a future refactor that quietly reaches
    for "all the data" while fitting.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self.calib_reads = 0
        self.heldout_reads = 0

    def rows(self, split: str) -> pd.DataFrame:
        if split == "calib":
            self.calib_reads += 1
        elif split == "heldout":
            self.heldout_reads += 1
        else:
            raise ValueError(f"unknown split {split!r}; expected calib or heldout")
        return self._df[self._df["split"] == split].copy()

    @property
    def item_ids(self) -> list[str]:
        """Every item id, in a stable order. Carries no signal and no label."""
        return sorted(self._df["item_id"].tolist())

    def counts(self) -> dict:
        return {
            "n_rated_images": len(self._df),
            "n_calib": int((self._df["split"] == "calib").sum()),
            "n_heldout": int((self._df["split"] == "heldout").sum()),
        }


def build_rating_table(
    rating_set_path: Path = RATING_SET_PATH,
    ratings_path: Path = RATINGS_PATH,
    runs_dir: Path = RUNS_DIR,
) -> RatingTable:
    """Join rating set -> scored signals -> human labels, on item identity."""
    items = pd.DataFrame(
        [
            {
                "item_id": i.item_id,
                "split": i.split,
                "source": i.source,
                "board_brand": i.board_brand,
                "prompt_id": i.prompt_id,
                "set_name": Path(i.image_path).parent.name,
                "image": Path(i.image_path).name,
            }
            for i in read_set(rating_set_path)
        ]
    )
    leaked = sorted(items.loc[~items["prompt_id"].str.startswith("val_"), "prompt_id"])
    if leaked:
        raise ValueError(
            f"{len(leaked)} rating items come from non-val prompts ({leaked[:3]}); the "
            "threshold is never tuned on test prompts (hard rule 4)"
        )

    scores = load_scored_sets(sorted(items["set_name"].unique().tolist()), runs_dir)
    joined = items.merge(scores, on=["set_name", "image"], how="left", suffixes=("", "_scored"))
    unscored = joined[joined["palette"].isna()]
    if not unscored.empty:
        raise ValueError(
            f"{len(unscored)} rated images have no scored row (first: "
            f"{unscored.iloc[0]['item_id']}). Re-run `make score`."
        )

    labels = load_human_labels(ratings_path)
    table = joined.merge(labels, on="item_id", how="inner")
    unrated = sorted(set(joined["item_id"]) - set(table["item_id"]))
    if unrated:
        print(f"note: {len(unrated)} of {len(joined)} images have too few ratings and are excluded")
    if table.empty:
        raise ValueError("no image has both a scored row and enough human ratings")
    return RatingTable(table.reset_index(drop=True))


# --------------------------------------------------------------------------- #
# fitting (calib only)


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    precision: float
    recall: float
    f1: float
    n_candidates: int


def gates_ok(df: pd.DataFrame) -> np.ndarray:
    ok = np.ones(len(df), dtype=bool)
    for column in GATE_COLUMNS:
        ok &= df[column].to_numpy(dtype=bool)
    return ok


def _prf(predicted: np.ndarray, actual: np.ndarray) -> tuple[float, float, float]:
    tp = float(np.sum(predicted & actual))
    precision = tp / max(float(np.sum(predicted)), 1.0) if predicted.any() else 0.0
    recall = tp / max(float(np.sum(actual)), 1.0) if actual.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def fit_weights(z: np.ndarray, y: np.ndarray, *, c: float = LOGREG_C) -> tuple[list[float], float]:
    """Logistic regression of majority-publishable on the standardized features."""
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y)) < 2:
        raise ValueError(
            "every calib image has the same publishable label, so no threshold can be "
            "fitted. Widen the rating set, or check the ratings CSV."
        )
    model = LogisticRegression(C=c, max_iter=1000)
    model.fit(z, y)
    return [float(w) for w in model.coef_[0]], float(model.intercept_[0])


def choose_threshold(scores: np.ndarray, ok: np.ndarray, y: np.ndarray) -> ThresholdChoice:
    """`tau` maximizing F1 of the *deployed* rule, ties toward higher precision.

    The candidates are the observed scores, and the rule scored at each one is
    `gates_ok AND score >= tau` -- the same conjunction the loop will run. Tuning
    tau on the score alone would push it up to catch images the text and safety
    gates already reject, and the deployed threshold would then be too strict.
    """
    candidates = np.unique(scores)
    best = None
    for tau in candidates:
        predicted = ok & (scores >= tau)
        precision, recall, f1 = _prf(predicted, y.astype(bool))
        key = (f1, precision, float(tau))
        if best is None or key > best[0]:
            best = (key, ThresholdChoice(float(tau), precision, recall, f1, len(candidates)))
    if best is None:          # unreachable: `scores` always has at least one row
        raise ValueError("choose_threshold needs at least one scored image")
    return best[1]


def fit_params(calib: pd.DataFrame, *, git_commit: str | None = None) -> tuple[EvaluatorParams, dict]:
    """Fit and freeze everything the evaluator needs, from the calib half alone."""
    splits = sorted(calib["split"].unique().tolist())
    if splits != ["calib"]:
        raise ValueError(
            f"fit_params was handed rows from {splits}; weights and threshold are fitted on "
            "the calib half only (hard rule 4)"
        )

    if tuple(FEATURES) != ("palette", "style", "clipscore_norm"):
        raise ValueError(
            f"this fit builds the feature matrix in the order {('palette', 'style', 'clipscore_norm')} "
            f"but FEATURES is {FEATURES}; the saved weights would be mislabelled"
        )

    base = calib[calib["source"] == "base"]
    if base.empty:
        raise ValueError(
            "no base-model images in the calib half, so clipscore_norm has no denominator. "
            "The rating set must include base images (docs/02 §3.6)."
        )
    base_median = float(np.median(base["clipscore"].to_numpy(dtype=float)))
    if not np.isfinite(base_median) or base_median <= 0:
        raise ValueError(f"base CLIPScore median is {base_median}; cannot normalize against it")

    features = calib[["palette", "style"]].to_numpy(dtype=float)
    norm = (calib["clipscore"].to_numpy(dtype=float) / base_median).reshape(-1, 1)
    raw = np.hstack([features, norm])

    mean = raw.mean(axis=0)
    std = raw.std(axis=0, ddof=0)
    if np.any(std < MIN_FEATURE_STD):
        flat = [FEATURES[i] for i, s in enumerate(std) if s < MIN_FEATURE_STD]
        raise ValueError(
            f"feature(s) {flat} are constant across the calib half (std < {MIN_FEATURE_STD:g}); "
            "standardizing would divide by rounding noise"
        )
    z = (raw - mean) / std

    y = calib["publishable_majority"].to_numpy(dtype=int)
    weights, bias = fit_weights(z, y)
    scores = z @ np.asarray(weights) + bias
    choice = choose_threshold(scores, gates_ok(calib), y)

    params = EvaluatorParams(
        weights=weights,
        threshold=choice.threshold,
        feature_mean=[float(v) for v in mean],
        feature_std=[float(v) for v in std],
        features=list(FEATURES),
        bias=bias,
        clipscore_base_median=base_median,
        git_commit=git_commit,
    )
    report = {
        "n_calib_publishable": int(y.sum()),
        "n_calib_base_images": len(base),
        "clipscore_base_median": base_median,
        "threshold": choice.threshold,
        "threshold_candidates": choice.n_candidates,
        "calib_precision": choice.precision,
        "calib_recall": choice.recall,
        "calib_f1": choice.f1,
        "weights": dict(zip(FEATURES, weights)),
        "bias": bias,
    }
    return params, report


# --------------------------------------------------------------------------- #
# agreement (heldout only)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """AUROC of the composite against the majority publishable label."""
    from sklearn.metrics import roc_auc_score

    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def agreement(heldout: pd.DataFrame, params: EvaluatorParams, *, seed: int = 0,
              n_resamples: int = N_BOOTSTRAP) -> dict:
    """Spearman, AUROC and precision/recall at the frozen tau, on heldout only."""
    scored = apply_params(heldout, params)
    composite = scored["composite"].to_numpy(dtype=float)
    mean_rating = scored["mean_rating"].to_numpy(dtype=float)
    y = scored["publishable_majority"].to_numpy(dtype=int)
    predicted = scored["passed"].to_numpy(dtype=bool)
    precision, recall, f1 = _prf(predicted, y.astype(bool))

    return {
        "spearman_heldout": spearman_ci(composite, mean_rating, n_resamples=n_resamples, seed=seed),
        "auroc_heldout": auroc(composite, y),
        "precision_at_tau": precision,
        "recall_at_tau": recall,
        "f1_at_tau": f1,
        "pass_rate_heldout": float(predicted.mean()),
        "publishable_rate_heldout": float(y.mean()),
        "mean_rating_heldout": float(np.nanmean(mean_rating)),
    }


# --------------------------------------------------------------------------- #
# LoRA vs base on the test sets (frozen params only)


def paired_table(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    suffixes: tuple[str, str] = ("_base", "_lora"),
) -> pd.DataFrame:
    """Inner-join two scored sets on prompt id, refusing an unmatched comparison.

    Hard rule 5: same prompts *and* same seeds. A seed mismatch means one set
    was regenerated with different noise, and the difference between them would
    then be partly a difference in luck. `suffixes` lets the fast path pair G1
    against G2 through this same check rather than a second copy of it.
    """
    pair = left.merge(right, on="prompt_id", suffixes=suffixes)
    if pair.empty:
        raise ValueError(
            f"the two sets share no prompt ids, so {suffixes[0].lstrip('_')} and "
            f"{suffixes[1].lstrip('_')} are not comparable"
        )
    dropped = len(left) - len(pair)
    if dropped:
        print(f"note: {dropped} prompt(s) present in one set only were dropped from the pairing")
    mismatched = pair[pair[f"seed{suffixes[0]}"] != pair[f"seed{suffixes[1]}"]]
    if not mismatched.empty:
        raise ValueError(
            f"{len(mismatched)} prompt(s) were generated with different seeds in the two sets "
            f"(first: {mismatched.iloc[0]['prompt_id']}). Matched comparisons use the same "
            "prompts and the same seeds (hard rule 5)."
        )
    return pair


def _clip_ratio(clip_base: np.ndarray, clip_lora: np.ndarray, *, seed: int, n_resamples: int) -> dict:
    """mean(CLIPScore LoRA) / mean(CLIPScore base), CI by resampling prompts in pairs.

    A ratio of means, not a mean of ratios: the headline claim is "CLIPScore
    within x% of base" over the set, and the two differ whenever base scores
    vary. Resampling the pair keeps numerator and denominator on the same
    prompts.
    """
    ratio = ratio_bootstrap_ci(clip_lora, clip_base, n_resamples=n_resamples, seed=seed)
    return {**ratio, "drop_pct": float((1.0 - ratio["point"]) * 100.0)}


def compare_lora_vs_base(
    base: pd.DataFrame,
    lora: pd.DataFrame,
    params: EvaluatorParams,
    *,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> tuple[dict, pd.DataFrame]:
    """Paired pass-rate difference, CLIPScore ratio and signal means for one brand.

    Returns the metrics and the paired frame, so the macro file pools exactly
    the rows the per-brand files reported on.
    """
    base, lora = apply_params(base, params), apply_params(lora, params)
    pair = paired_table(base, lora)
    passed_base = pair["passed_base"].to_numpy(dtype=bool)
    passed_lora = pair["passed_lora"].to_numpy(dtype=bool)
    clip_base = pair["clipscore_base"].to_numpy(dtype=float)
    clip_lora = pair["clipscore_lora"].to_numpy(dtype=float)
    ratio = _clip_ratio(clip_base, clip_lora, seed=seed, n_resamples=n_resamples)

    metrics = {
        "n_prompts": len(pair),
        "pass_base": wilson_ci(int(passed_base.sum()), len(pair)),
        "pass_lora": wilson_ci(int(passed_lora.sum()), len(pair)),
        "pass_diff": paired_bootstrap_diff(
            passed_base.astype(float), passed_lora.astype(float),
            n_resamples=n_resamples, seed=seed,
        ),
        "clip_ratio": ratio,
        "clip_ratio_drop_pct": ratio["drop_pct"],
        "clipscore_base_mean": float(clip_base.mean()),
        "clipscore_lora_mean": float(clip_lora.mean()),
    }
    for label, scored in (("base", base), ("lora", lora)):
        metrics[f"signals_{label}"] = {
            "palette_mean": float(scored["palette"].mean()),
            "style_mean": float(scored["style"].mean()),
            "style_other_mean": float(scored["style_other"].mean()),
            "composite_mean": float(scored["composite"].mean()),
            "text_fail_rate": float((~scored["text_ok"].astype(bool)).mean()),
            "nsfw_fail_rate": float((~scored["safe_ok"].astype(bool)).mean()),
        }
    return metrics, pair


def macro_lora_vs_base(
    pairs: list[pd.DataFrame], *, seed: int = 0, n_resamples: int = N_BOOTSTRAP
) -> dict:
    """Both brands' prompts pooled, so the headline number weights them equally."""
    pooled = pd.concat(pairs, ignore_index=True)
    passed_base = pooled["passed_base"].to_numpy(dtype=bool)
    passed_lora = pooled["passed_lora"].to_numpy(dtype=bool)
    clip_base = pooled["clipscore_base"].to_numpy(dtype=float)
    clip_lora = pooled["clipscore_lora"].to_numpy(dtype=float)
    ratio = _clip_ratio(clip_base, clip_lora, seed=seed, n_resamples=n_resamples)

    return {
        "n_prompts": len(pooled),
        "brands": sorted(pooled["brand_base"].unique().tolist()),
        "pass_base": wilson_ci(int(passed_base.sum()), len(pooled)),
        "pass_lora": wilson_ci(int(passed_lora.sum()), len(pooled)),
        "pass_diff": paired_bootstrap_diff(
            passed_base.astype(float), passed_lora.astype(float),
            n_resamples=n_resamples, seed=seed,
        ),
        "clip_ratio": ratio,
        "clip_ratio_drop_pct": ratio["drop_pct"],
    }


def run_comparisons(
    brands: list[str],
    params: EvaluatorParams,
    config: dict,
    *,
    runs_dir: Path = RUNS_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> list[Path]:
    """`lora_vs_base_<brand>.json` per brand plus the pooled macro file."""
    written, pairs = [], []
    for brand in brands:
        base = load_scored_sets([f"test_{brand}_base"], runs_dir)
        lora = load_scored_sets([f"test_{brand}_lora"], runs_dir)
        metrics, pair = compare_lora_vs_base(
            base, lora, params, seed=seed, n_resamples=n_resamples
        )
        written.append(write_result(f"lora_vs_base_{brand}", metrics, config, results_dir))
        pairs.append(pair)

    written.append(
        write_result(
            "lora_vs_base_macro",
            macro_lora_vs_base(pairs, seed=seed, n_resamples=n_resamples),
            config,
            results_dir,
        )
    )
    return written


# --------------------------------------------------------------------------- #
# orchestration


def calibrate(
    *,
    rating_set_path: Path = RATING_SET_PATH,
    ratings_path: Path = RATINGS_PATH,
    runs_dir: Path = RUNS_DIR,
    results_dir: Path = RESULTS_DIR,
    params_path: Path = PARAMS_PATH,
    config: dict | None = None,
    seed: int = 0,
    n_resamples: int = N_BOOTSTRAP,
) -> dict[str, Path]:
    """Fit on calib, freeze, then report agreement on heldout. In that order."""
    config = config if config is not None else {}
    table = build_rating_table(rating_set_path, ratings_path, runs_dir)

    calib = table.rows("calib")
    params, fit_report = fit_params(calib, git_commit=_git_commit(config))

    if table.heldout_reads:
        raise RuntimeError(
            f"calibration read the heldout half {table.heldout_reads} time(s) before freezing "
            "the params. Weights and threshold are fitted on calib only, and agreement is "
            "reported on heldout (hard rule 4, docs/04 §5)."
        )
    saved = params.save(params_path)

    heldout = table.rows("heldout")
    metrics = {
        **table.counts(),
        **fit_report,
        **agreement(heldout, params, seed=seed, n_resamples=n_resamples),
        **inter_rater_reliability(ratings_path, table.item_ids),
    }
    agreement_path = write_result("evaluator_agreement", metrics, config, results_dir)
    return {"params": saved, "agreement": agreement_path}


def _git_commit(config: dict) -> str | None:
    from brandforge.common.manifest import run_manifest

    return run_manifest(config).get("git_commit")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the evaluator on the calib half, freeze it, report heldout agreement."
    )
    parser.add_argument("--rating-set", type=Path, default=RATING_SET_PATH)
    parser.add_argument("--ratings", type=Path, default=RATINGS_PATH)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--skip-comparisons", action="store_true",
                        help="calibrate only; do not touch the test sets")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        params_path = Path(
            (config.get("evaluator") or {}).get("params_file", PARAMS_PATH)
        )
        written = calibrate(
            rating_set_path=args.rating_set,
            ratings_path=args.ratings,
            runs_dir=args.runs_dir,
            results_dir=args.results_dir,
            params_path=params_path,
            config=config,
            seed=args.seed,
            n_resamples=args.resamples,
        )
        for name, path in written.items():
            print(f"wrote {path} ({name})")

        if args.skip_comparisons:
            print("skipping the test-set comparison (--skip-comparisons)")
            return 0

        params = EvaluatorParams.load(params_path)
        brands = list(config.get("brands") or [])
        for path in run_comparisons(
            brands, params, config, runs_dir=args.runs_dir, results_dir=args.results_dir,
            seed=args.seed, n_resamples=args.resamples,
        ):
            print(f"wrote {path}")
        print(
            "note: results/scores_<set>.json still holds the pre-calibration aggregates; "
            "re-run `make score` to refresh them with the frozen threshold."
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
