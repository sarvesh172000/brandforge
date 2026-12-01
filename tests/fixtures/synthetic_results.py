"""A plausible `results/` directory, and the image sets the gallery reads (T13).

The payloads mirror the real shapes: `write_result()` wraps metrics in a
manifest, rates carry Wilson intervals, paired differences carry a
`significant` flag. The default set makes every docs/01 §B target pass, so a
test can move one number and assert that exactly one verdict changes.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from brandforge.common.sidecar import Sidecar

COMMIT = "a" * 40


def wilson(point: float, *, low: float | None = None, high: float | None = None, n: int = 200) -> dict:
    span = 0.05
    return {
        "point": point,
        "low": max(0.0, point - span) if low is None else low,
        "high": min(1.0, point + span) if high is None else high,
        "n": n,
        "successes": round(point * n),
    }


def diff(value: float, *, low: float, high: float, significant: bool = True, n: int = 200) -> dict:
    return {"diff": value, "low": low, "high": high, "n": n, "significant": significant}


def ratio(point: float, *, low: float, high: float, drop_pct: float) -> dict:
    return {"point": point, "low": low, "high": high, "n": 200, "drop_pct": drop_pct}


def result(name: str, metrics: dict, *, commit: str = COMMIT, dirty: bool = False,
           config_hash: str = "cfg0", gpu: str | None = "NVIDIA A10G") -> dict:
    return {
        "name": name,
        "metrics": metrics,
        "manifest": {
            "timestamp_utc": "2026-11-30T12:00:00+00:00",
            "git_commit": commit,
            "git_dirty": dirty,
            "python": "3.11.9",
            "platform": "Linux",
            "gpu": gpu,
            "packages": {"torch": "2.4.0"},
            "config_hash": config_hash,
            "config": {"brands": ["a", "b"]},
        },
    }


def full_payloads(brands=("a", "b")) -> dict[str, dict]:
    """Every result file, with every acceptance target met."""
    payloads: dict[str, dict] = {
        "kit_stats": result("kit_stats", {
            "brands": list(brands),
            "images_per_brand": {b: 30 for b in brands},
            "images_per_brand_min": 30,
        }),
        "evaluator_agreement": result("evaluator_agreement", {
            "n_rated_images": 120, "n_calib": 60, "n_heldout": 60,
            "spearman_heldout": {"point": 0.61, "low": 0.42, "high": 0.76, "n": 60},
            "auroc_heldout": 0.83,
            "precision_at_tau": 0.81, "recall_at_tau": 0.74, "f1_at_tau": 0.77,
            "n_raters": 3, "raters": ["r1", "r2", "r3"],
            "krippendorff_alpha": 0.58,
            "krippendorff_alpha_publishable": 0.51,
            "mean_pairwise_rater_rho": 0.62,
        }),
        "spotcheck": result("spotcheck", {
            "n_set": 50, "n_rated": 50, "n_unrated": 0, "min_raters": 2,
            "publishable": wilson(0.86, n=50),
            "unanimous_yes": 0.64,
            "rejected_prompt_ids": ["test_a_0011", "test_b_0140"],
            **{f"publishable_{b}": wilson(0.86, n=25) for b in brands},
        }),
        "fast_path": result("fast_path", {
            "brand": brands[0], "speedup_b1": 3.4, "speedup_b4": 3.1,
            "pass_lora": wilson(0.62), "pass_lora_lcm": wilson(0.58),
            "pass_drop_points": 4.2, "cfg_chosen": 1.5, "cfg_chosen_on": "val",
        }),
        "leakage": result("leakage", {
            "brands": list(brands),
            "leakage_macro": 0.04, "leakage_macro_ci": wilson(0.04, n=400),
            "confusion_macro": 0.06, "n_images": 400,
            **{f"leakage_{b}": 0.04 for b in brands},
            **{f"confusion_{b}": 0.06 for b in brands},
        }),
        "c2pa": result("c2pa", {
            "n_delivered": 364, "n_verified": 364, "coverage": 1.0,
            "tamper_detected": True, "signer_trusted": False,
            "validation_states": {"Valid": 364}, "failures": [],
        }),
        "neardup": result("neardup", {
            "backend": "faiss 1.16.0",
            "n_train_images": {b: 30 for b in brands},
            "theta": 0.9312,
            "calibration": {
                "theta": 0.9312, "theta_chosen_on": "val",
                "precision": 0.94, "recall": 0.97, "f1": 0.95, "auroc": 0.991,
                "n_positives": 180, "n_negatives": 80,
                "positive_similarity_mean": 0.97, "negative_similarity_mean": 0.61,
                "negatives_flagged": 0.05,
            },
            "flagged_lora_macro": wilson(0.015, n=400),
            "flagged_base_macro": wilson(0.0, n=400),
            "flagged_macro": 0.015,
            "top_matches": [
                {"set": "test_a_lora", "brand": "a", "image": "test_a_0042.png",
                 "prompt_id": "test_a_0042", "train_image": "train_07.png", "similarity": 0.962},
            ],
            **{f"flagged_{b}_lora": {"n_images": 200, "n_flagged": 3, "flagged": wilson(0.015),
                                     "similarity_mean": 0.58, "similarity_max": 0.96}
               for b in brands},
            **{f"flagged_{b}_base": {"n_images": 200, "n_flagged": 0, "flagged": wilson(0.0),
                                     "similarity_mean": 0.41, "similarity_max": 0.72}
               for b in brands},
        }),
        # Not a result: frozen parameters, no metrics key. The report must skip it.
        "evaluator_params": {"weights": [0.5, 0.3, 0.2], "threshold": 1.1},
    }
    for brand in brands:
        payloads[f"lora_vs_base_{brand}"] = result(f"lora_vs_base_{brand}", {
            "n_prompts": 200,
            "pass_base": wilson(0.18), "pass_lora": wilson(0.62),
            "pass_diff": diff(0.44, low=0.33, high=0.54),
            "clip_ratio": ratio(0.988, low=0.971, high=1.004, drop_pct=1.2),
            "clip_ratio_drop_pct": 1.2,
        })
        payloads[f"loop_{brand}"] = result(f"loop_{brand}", {
            "n_requests": 200, "n_accepted": 182, "n_flagged": 18, "n_attempts": 291,
            "accept_within_3": wilson(0.91),
            "accept_attempt_1": wilson(0.62), "accept_attempt_2": wilson(0.22),
            "accept_attempt_3": wilson(0.07),
            "gpu_s_per_accepted": {"point": 41.2, "low": 38.4, "high": 44.6, "n": 200},
            "usd_per_accepted": 0.0137, "gpu_usd_per_hour": 1.2,
            "fail_reason_counts": {"palette": 60, "style": 32, "text": 4},
        })
    payloads["lora_vs_base_macro"] = result("lora_vs_base_macro", {
        "brands": list(brands),
        "pass_base": wilson(0.18, n=400), "pass_lora": wilson(0.62, n=400),
        "pass_diff": diff(0.44, low=0.35, high=0.52, n=400),
        "clip_ratio": ratio(0.988, low=0.975, high=1.001, drop_pct=1.2),
        "clip_ratio_drop_pct": 1.2,
    })
    payloads["loop_macro"] = result("loop_macro", {
        "brands": list(brands), "n_requests": 400, "n_accepted": 364,
        "accept_within_3": wilson(0.91, n=400),
        "gpu_s_per_accepted": {"point": 41.2, "low": 39.1, "high": 43.4, "n": 400},
        "usd_per_accepted": 0.0137,
        "fail_reason_counts": {"palette": 120, "style": 64, "clipscore": 31, "text": 8, "safety": 1},
    })
    return payloads


def write_results(results_dir: Path, payloads: dict[str, dict] | None = None) -> Path:
    """Write payloads to `results_dir` the way `write_result()` would."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (full_payloads() if payloads is None else payloads).items():
        (results_dir / f"{name}.json").write_text(json.dumps(payload, indent=2))
    return results_dir


# --------------------------------------------------------------------------- #
# Image sets for the gallery


def _png(path: Path, shade: int, side: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (side, side), (shade, shade, shade)).save(path)


def _sidecar(directory: Path, prompt_id: str, *, brand: str, mode: str, seed: int,
             attempt: int = 1, image: str | None = None) -> None:
    image = image or f"{prompt_id}.png"
    _png(directory / image, shade=60 + seed % 120)
    Sidecar(
        image=image, prompt_id=prompt_id, brand=brand, split="test", mode=mode,
        prompt=f"a product shot for {prompt_id}", prompt_sent=f"brz {prompt_id}",
        negative_prompt="text, watermark", seed=seed, steps=30, cfg=6.0,
        gpu_s=2.5, attempt=attempt,
    ).write(directory)


def make_image_sets(
    root: Path,
    brand: str = "a",
    *,
    n_prompts: int = 6,
    loop_prompts: int | None = None,
    seed_mismatch: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    """`runs/gen/test_<brand>_{base,lora}` and `runs/loop/<brand>/accepted`.

    `loop_prompts` truncates the delivered set (not every request is accepted);
    `seed_mismatch` makes those prompts' base and lora seeds disagree, which the
    gallery must refuse to put side by side.
    """
    gen_dir = Path(root) / "gen"
    loop_dir = Path(root) / "loop"
    ids = [f"test_{brand}_{i:04d}" for i in range(n_prompts)]
    for i, prompt_id in enumerate(ids):
        seed = 1000 + i
        _sidecar(gen_dir / f"test_{brand}_base", prompt_id, brand=brand, mode="base", seed=seed)
        _sidecar(
            gen_dir / f"test_{brand}_lora", prompt_id, brand=brand, mode="lora",
            seed=seed + (7 if prompt_id in seed_mismatch else 0),
        )
    delivered = ids if loop_prompts is None else ids[:loop_prompts]
    for i, prompt_id in enumerate(delivered):
        _sidecar(
            loop_dir / brand / "accepted", prompt_id, brand=brand, mode="lora",
            seed=1000 + i, attempt=1 + (i % 3),
        )
    return gen_dir, loop_dir
