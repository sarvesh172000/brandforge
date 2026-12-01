# 07 · Resume mapping and interview prep: BrandForge

## 1. Placeholders (`make resume-numbers`)
| Placeholder | Source → key |
|---|---|
| `N_IMAGES_PER_BRAND` | `kit_stats` → `metrics.images_per_brand_min` |
| `PASS_BASE` / `PASS_LORA` | `lora_vs_base_macro` → `metrics.pass_base.point` / `metrics.pass_lora.point` (×100), the average over both brands. Per-brand numbers go in the write-up |
| `PASS_GAIN` | `lora_vs_base_macro` → `metrics.pass_diff.diff` (×100) |
| `CLIP_RATIO_DROP_PCT` | `lora_vs_base_macro` → `metrics.clip_ratio_drop_pct` |
| `SPEARMAN` | `evaluator_agreement` → `metrics.spearman_heldout.point` |
| `ALPHA` | `evaluator_agreement` → `metrics.krippendorff_alpha` |
| `N_RATED` | `evaluator_agreement` → `metrics.n_rated_images` |
| `LOOP_ACCEPT` | `loop_macro` → `metrics.accept_within_3.point` (×100) |
| `GPU_S_PER_ACCEPTED` | `loop_macro` → `metrics.gpu_s_per_accepted.point` |
| `HUMAN_PUBLISHABLE` | `spotcheck` → `metrics.publishable.point` (×100) |
| `LCM_SPEEDUP` | `fast_path` → `metrics.speedup_b1` |
| `LCM_PASS_DROP` | `fast_path` → `metrics.pass_drop_points` |
| `LEAKAGE` | `leakage` → `metrics.leakage_macro` (×100) |
| `NEARDUP_FLAGGED` | `neardup` → `metrics.flagged_macro` (×100), the share of test generations flagged as near-duplicates of a training image at the calibrated θ |

## 2. Resume entry (fill from the output above)
```latex
\item \textbf{Fine-tuned per-brand SDXL LoRAs} for 2 fictional brands from [N_IMAGES_PER_BRAND] rights-cleared images each; on 200 unseen prompts per brand, raised the brand pass rate from [PASS_BASE]\% to [PASS_LORA]\% with [LEAKAGE]\% cross-brand leakage, keeping CLIPScore within [CLIP_RATIO_DROP_PCT]\% of base.
\item \textbf{Built a brand-compliance evaluator} (palette distance, SigLIP style similarity, CLIPScore, OCR text/logo detection, NSFW filter) calibrated against 3 human raters on [N_RATED] images: Spearman [SPEARMAN] on a held-out half, Krippendorff's $\alpha$ [ALPHA].
\item \textbf{Shipped a verify-and-regenerate loop} accepting [LOOP_ACCEPT]\% of requests within 3 attempts at [GPU_S_PER_ACCEPTED] GPU-s per accepted image ([HUMAN_PUBLISHABLE]\% rated publishable in a blind human spot-check); 4-step LCM-LoRA cut latency [LCM_SPEEDUP]$\times$ at a [LCM_PASS_DROP]-point pass-rate cost; every output carries \textbf{C2PA Content Credentials}.
```
That's 3 bullets of about 2 lines each, the same footprint as the preview you rendered.

### Fallbacks
| Situation | Wording |
|---|---|
| Spearman < 0.5 | "…agreement with human ratings: Spearman [x] (inter-rater α [y]); analysis of where the evaluator and raters disagree is in the write-up". Honest, and still interesting |
| Human publishable < 80% | Keep it and pair it with the fail reasons ("most rejections: palette drift in low-light scenes") |
| LCM drop > 8 points | "…LCM path [x]× faster at a [y]-point pass-rate cost; the regenerate loop recovers [z]%" (if you measured that) |

## 3. Deep-dive questions (Firefly-flavored)
1. **Your loop passes its own evaluator. Why should I trust the pass rate?** (Held-out human agreement plus a blind spot-check of accepted outputs; docs/04 §3.)
2. **Is this commercially safe?** (LoRA data is rights-cleared with a provenance log; the SDXL base model is not trained on licensed-only data, which is exactly why a commercially safe base like Firefly matters. Say this proactively.)
3. **How do you stop brand A's style leaking into brand B's outputs?** (Separate adapters per brand, set per request; leakage measured both ways.)
4. **What does C2PA prove and not prove?** (It binds provenance and your compliance assertion to the file and detects tampering; it doesn't prove the content is true; your test cert isn't trusted.)
5. **Why hard gates plus a soft score?** (Safety must never trade off against style.)
6. **How did you choose τ, and what's the precision/recall trade-off?** (F1 on calib; quote held-out P/R.)
7. **How would you scale to 1,000 brands?** (Adapter hot-swapping/caching; per-brand evaluator references precomputed; batch requests by adapter; storage per LoRA is MBs.)
8. **Where does cost per accepted image go, and how would you cut it?** (Retry rate × per-attempt cost; LCM path; early-exit evaluation that runs the cheap gates first; batching.)
9. **Memorization: how do you know the LoRA isn't copying training images?** A SigLIP index over each brand's training images; a generation is flagged when its nearest training image is within θ. Quote `NEARDUP_FLAGGED` with the **base-model control** beside it — base images cannot have memorized anything, so their flag rate is the floor θ imposes. Then volunteer the two bounds before they are asked for: θ is fitted against *augmented* training images, which are easier than a real reconstruction, and against negatives assumed not to be copies.
10. **What would you change for video (Prashant's area)?** (Temporal consistency checks, per-frame plus clip-level style, cost per second of video.)
