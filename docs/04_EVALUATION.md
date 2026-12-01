# 04 · Evaluation: BrandForge

## 1. Generated sets (all on **test** prompts, 200 per brand, same seeds)
| ID | Set | Use |
|---|---|---|
| G0 | Base SDXL, 30 steps, no trigger | Baseline |
| G1 | Base + brand LoRA, 30 steps | Main system |
| G2 | Base + brand LoRA + LCM-LoRA, 4 steps | Fast path |
| G3 | Loop outputs (G1 mode, ≤3 attempts) | Delivered images |

## 2. Metrics
| Metric | Definition | File |
|---|---|---|
| **Brand pass rate** | share of images with `pass = text_ok ∧ safe_ok ∧ score ≥ τ` (frozen params) | `lora_vs_base_{a,b}.json` |
| Pass-rate gain | paired bootstrap of pass(G1) − pass(G0) over prompts | same |
| CLIPScore ratio | mean CLIPScore(G1) / mean CLIPScore(G0), CI by bootstrap | same |
| Signal means | palette, style, text-gate fail rate, NSFW fail rate per set | `scores_{set}.json` (aggregates) |
| **Evaluator agreement** | Spearman ρ between composite score and mean human 1–5 rating on the **heldout** half (60 images); also AUROC of the score vs majority "publishable" | `evaluator_agreement.json` |
| Inter-rater reliability | Krippendorff's α (ordinal) over the 3 raters, all 120 images; also pairwise Spearman | same |
| Human-adjusted ceiling | if α is low, ρ is capped by rater noise; report both and explain | same |
| **Loop acceptance** | share of requests accepted within 1, 2, 3 attempts | `loop_{a,b}.json` |
| **Cost per accepted image** | Σ GPU-s (gen + eval) ÷ #accepted; $ = GPU-s × price/3600; CI by bootstrapping requests | same |
| **Human spot-check** | share of 50 accepted images rated publishable by majority of ≥2 raters; Wilson 95% CI | `spotcheck.json` |
| **Fast path** | per-image latency p50/p95 at batch 1 and 4; speedup = latency(G1)/latency(G2); pass-rate difference (paired) | `fast_path.json` |
| **Leakage** | for brand A's G1 images: share passing **brand B's** evaluator (palette+style vs B), and vice versa; also nearest-centroid confusion rate | `leakage.json` |
| | Computed from the scored table alone: `palette_other` and `style_other` are already what the strongest *competing* brand would say, because T05 scores every image against every configured brand. Only those two signals are swapped — the gates and CLIPScore are brand-independent. `leakage_macro` pools images, not per-brand rates. |  |
| C2PA coverage | share of delivered files whose manifest reads back with the expected custom assertion | `c2pa.json` |
| (stretch) Memorization | share of test generations flagged near-duplicate of training images at calibrated θ; θ precision/recall | `neardup.json` |
| | Reported with the **base-model flag rate at the same θ** as a control: G0 images were generated without the adapter, so they cannot have memorized the training set. θ is fitted on augmented training images vs val generations, which bounds it in two ways (docs/02 §3.10). |  |

**Two files per scored set, and only one of them is a result.** The per-image
table (one row per image: every signal, the composite, the gates) is intermediate
data and goes to `runs/scores_<set>.parquet`, which is gitignored. The aggregates
over that table (signal means, gate fail rates, pass rate) are metrics, so they
reach disk only through `write_result("scores_<set>", ...)` → `results/scores_<set>.json`,
per hard rule 1. Never read a number for the report out of the parquet.

## 3. Why the human data matters (the circularity problem)
The loop retries until the evaluator says "pass", so the loop's evaluator pass rate is near 100% by construction. That number alone proves nothing. Two numbers make it meaningful:
1. **Evaluator agreement on held-out human ratings** (ρ, AUROC) shows the evaluator tracks what people judge on-brand.
2. **Human spot-check of accepted outputs** shows directly what share of delivered images people find publishable.
Report both prominently. Expect Firefly interviewers to probe exactly this.

## 4. Statistics
- Rates of one set: Wilson score interval (small n) via `common.stats.wilson_ci`, or `bootstrap_ci`.
- Paired comparisons (G1 vs G0, G2 vs G1): `paired_bootstrap_diff` over prompts.
- Spearman ρ CI: bootstrap over images (resample image ids, recompute ρ), 5,000 resamples.
- Krippendorff's α: the `krippendorff` package, `level_of_measurement="ordinal"`, data shape (raters × items).
- Cost per accepted: bootstrap over requests.

## 5. Calibration procedure (frozen before any test-set number is computed)
1. Score the 120 rating images with all five signals.
2. On the 60 **calib** images: fit `w` by logistic regression on the majority "publishable" label, using `[palette, style, clipscore_norm]` standardized; choose `τ` maximizing F1 on calib (break ties toward higher precision).
3. Save `evaluator_params.json` (w, τ, feature means/stds, git commit). From then on, the code loads these params read-only.
4. On the 60 **heldout** images: report ρ (score vs mean rating), AUROC, precision/recall at τ.

How this is implemented (`brandforge.eval.calibrate`):
- **The split is enforced, not trusted.** `RatingTable` counts reads of each half, and `calibrate()` refuses to write the params file if anything read heldout before freezing. `fit_params()` separately rejects any frame that is not entirely calib. Without a runtime check, hard rule 4 is a sentence nothing enforces — and the circularity in §3 is the first thing an interviewer probes.
- **τ is chosen on the deployed rule**, `text_ok ∧ safe_ok ∧ score ≥ τ`, not on the score alone. Tuning τ against the score in isolation pushes it up to catch images the gates already reject, leaving the shipped threshold stricter than it ever needed to be.
- **`clipscore_base_median` is a fitted parameter**, so it comes from the base images in the **calib** half, never from the test G0 set.
- **Calibration needs no models and no GPU.** It reads the `runs/scores_<set>.parquet` tables `make score` already wrote and re-decides from the stored signals, through the same `apply_params()` the scorer uses — so the two can't drift.
- **CLIPScore ratio is a ratio of means**, not a mean of ratios, resampled in pairs. The claim is "within x% of base over the set"; the two differ whenever base scores vary.

## 6. README results table
| Brand | Pass rate base → LoRA (Δ, 95% CI) | CLIPScore ratio | Loop accept ≤3 | GPU-s / accepted | Human publishable (accepted) | LCM speedup / Δpass | Leakage |
|---|---|---|---|---|---|---|---|
| A | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| B | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
Plus: evaluator ρ = [ ] (heldout, n=60), α = [ ]. All filled by `make report`.

`make report` writes this table into README.md between `<!-- BEGIN GENERATED: results -->`
and `<!-- END GENERATED: results -->`, together with the docs/01 §B acceptance verdicts,
which are recomputed from the JSON rather than typed (docs/02 §3.12). A cell with no
result is an em dash, listed underneath with the command that produces it. Editing inside
the markers is pointless — the next `make report` overwrites it.
