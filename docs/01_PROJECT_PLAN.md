# 01 · Project plan: BrandForge

## Goal
Show that per-brand custom models plus a **human-validated** compliance evaluator and a regenerate loop deliver on-brand, safe, provenance-stamped images at a measured cost. Every claim is checked against human judgment, not only against the evaluator itself.

## Assumptions
- 2 fictional brands (A: retail/sneakers, bold palette, product close-ups · B: travel, warm light, wide landscapes). A third brand is a stretch.
- 60 training images per brand, rights-cleared (docs/03 §3).
- One 24 GB GPU. SDXL base `stabilityai/stable-diffusion-xl-base-1.0`, fp16 VAE `madebyollin/sdxl-vae-fp16-fix`, few-step adapter `latent-consistency/lcm-lora-sdxl`.
- 3 human raters (friends/classmates), about 45 minutes each.

## 10-day plan
| Day | Work | Done when |
|---|---|---|
| 0 (before day 1) | Build both brand kits: shoot/collect, grade, caption, provenance (docs/03 §3) | `make check-data` passes |
| 1 | T00–T02: repo, kit loader + validation, prompt sets | `prompts/{val,test}_{a,b}.jsonl` committed |
| 2 | T03: train LoRA A and B (≈1–2 GPU h each; run B while coding) | checkpoints at 500/1000/1500 steps |
| 3 | T04–T05: generation pipeline; evaluator signals 1–5 with tests | `make score` works on a sample |
| 4 | T06: checkpoint selection on val; generate base/LoRA test sets | `results/ckpt_selection_{a,b}.json`; images in runs/ |
| 5 | T07: rating set + Gradio app; collect ratings from 3 raters | `human/ratings.csv` with 3×120 rows |
| 6 | T08: calibrate weights + threshold on calib half; agreement on heldout half; LoRA vs base pass rates | `results/evaluator_agreement.json`, `results/lora_vs_base_{a,b}.json` |
| 7 | T09: regenerate loop + cost accounting; leakage | `results/loop_{a,b}.json`, `results/leakage.json` |
| 8 | T10: LCM-LoRA fast path + batching benchmark; T11 spot-check app, collect 50 ratings | `results/fast_path.json`, `results/spotcheck.json` |
| 9 | T12: C2PA signing + verification; (stretch) near-dup index | `results/c2pa.json` |
| 10 | T13: report, README gallery (a 3×4 grid per brand: base vs LoRA vs loop), write-up | RESULTS.md, WRITEUP.md, `make resume-numbers` |

## Acceptance targets
| ID | Target | Measured by |
|---|---|---|
| B1 | LoRA raises brand pass rate by **≥ 20 points** over base SDXL (same prompts and seeds), CI excludes 0 | `lora_vs_base_{a,b}.json` |
| B2 | Prompt alignment preserved: mean CLIPScore within **3%** of base | same files |
| B3 | Evaluator vs mean human rating: Spearman **≥ 0.5** on the held-out half (stretch 0.6); Krippendorff's α reported | `evaluator_agreement.json` |
| B4 | Loop accepts **≥ 85%** of requests within 3 attempts | `loop_{a,b}.json` |
| B5 | GPU-seconds (and $) per accepted image reported, with a CI | `loop_{a,b}.json` |
| B6 | Humans rate **≥ 80%** of loop-accepted images publishable (50-image spot-check) | `spotcheck.json` |
| B7 | 4-step LCM path **≥ 3× faster** per image, pass rate drop **≤ 8 points** | `fast_path.json` |
| B8 | Cross-brand leakage **≤ 10%** | `leakage.json` |
| B9 | **100%** of delivered images carry a C2PA manifest that reads back | `c2pa.json` |

If any target is missed, report the real number; see fallback wording in docs/07.

## Cut list (in order)
1. Near-duplicate index (stretch)
2. FastAPI service
3. torch.compile experiments
4. Third brand
Never cut: the human ratings (B3, B6). Without them the evaluator and loop numbers are circular.

## Risks
| Risk | Mitigation |
|---|---|
| Not enough rights-cleared images with a consistent look | Shoot your own photos and apply one consistent color grade per brand (docs/03 §3). The grade *is* the brand look. |
| LoRA overfits (copies training images) | Rank 16, ≤1,500 steps, pick the checkpoint on val; the near-dup check (stretch) quantifies memorization |
| SDXL renders garbled text | That's what the OCR gate is for. Add "text, watermark, logo, letters" to the negative prompt by default and measure how often the gate still fires |
| Raters disagree a lot (low α) | Tighten the rubric with 5 anchor examples per score; run a 10-image practice round; report α honestly |
| diffusers example script requires a newer diffusers than installed | Use the script from the **same release tag** as your installed diffusers (docs/03 §4) |
