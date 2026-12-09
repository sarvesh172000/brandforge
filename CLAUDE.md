# CLAUDE.md: BrandForge

## What this project is
Brand-safe custom image generation for 2 **fictional** brands:
- per-brand SDXL LoRA trained on rights-cleared images
- 5-signal brand-compliance evaluator (palette, style, prompt alignment, unwanted text, NSFW), calibrated against 3 human raters
- verify-and-regenerate loop (≤3 attempts) with GPU-seconds per accepted image
- 4-step LCM-LoRA fast path
- C2PA Content Credentials on every output
- SigLIP + FAISS brand-library index for near-duplicate/memorization checks, with a base-model control

Design: `docs/02_SYSTEM_DESIGN.md` · Plan: `docs/01_PROJECT_PLAN.md` · Metrics: `docs/04_EVALUATION.md` · APIs: `docs/06_API_REFERENCE.md`.

## Hard rules
1. **No invented numbers.** Metrics reach docs/README only through `brandforge.common.manifest.write_result()` and `make report`. If a result doesn't exist, say so and give the command that produces it.
2. **Rights-cleared data only.** Never download images from the web in code. Training images come only from `brands/<id>/train/` with a matching row in `brands/<id>/provenance.csv` (source, license, author, date). The data loader must refuse an image with no provenance row.
3. **No real brands, logos, trademarks or identifiable people** in prompts, training data or outputs. Prompt templates must not contain brand names other than our fictional ones.
4. **Splits are sacred.** Test prompts (`prompts/test_<brand>.jsonl`, 200 per brand) are never used for checkpoint selection, threshold tuning or loop design; use `prompts/val_<brand>.jsonl` (40 per brand). Human-rating calibration uses only the `calib` half; agreement is reported on the `heldout` half.
5. **Matched comparisons.** Base vs LoRA vs LCM comparisons use the same prompts and the same seeds.
6. **Never edit `results/*.json` or `RESULTS.md` by hand.**
7. **GPU timing:** wrap timed regions with `torch.cuda.synchronize()` before reading the clock.
8. Tests for every module (`make test` must pass); small Conventional Commits.

## Commands
```
make setup            # app env
make check-data       # validate brand kits + provenance
make prompts          # build val/test prompt sets (seeded)
make train BRAND=a    # LoRA training (GPU, uses diffusers example script)
make select BRAND=a   # checkpoint selection on val prompts
make gen-eval         # generate base/LoRA/LCM sets for test prompts (GPU)
make score            # run evaluator on all generated sets
make rating-app       # local Gradio app for human ratings
make calibrate        # fit weights/threshold on calib half, report agreement on heldout half
make loop             # verify-and-regenerate on test prompts (GPU)
make spotcheck-app    # human spot-check of accepted loop outputs
make sign             # C2PA-sign outputs + verify
make neardup          # memorization check: near-dup index + base-model control
make serve            # FastAPI /generate, one request through the same loop (GPU)
make setup-demo       # laptop env: no torch/diffusers; runs the tests and the demo
make demo             # the service + page with placeholder images, no GPU
make test | make report | make resume-numbers
```

## Layout
```
brands/<id>/brand.yaml          palette, imagery rules, negative rules, trigger token
brands/<id>/train/ (images + metadata.jsonl only), brands/<id>/provenance.csv, prompt_slots.yaml
prompts/                        val/test prompt sets (generated, committed)
src/brandforge/
  data/kit.py                   load + validate brand kits
  data/prompts.py               template-based prompt generator
  gen/pipeline.py               SDXL + LoRA (+LCM) loading, batched generation, timing
  gen/train.py                  the LoRA training command, preflight, train_meta.json
  gen/select.py                 checkpoint selection on val prompts
  eval/palette.py style.py align.py text.py safety.py composite.py
  loop/regenerate.py            verify-and-regenerate policy
  provenance/c2pa_sign.py       sign + read back
  retrieval/index.py            SigLIP + FAISS near-dup / memorization check
  human/rating_app.py           Gradio rating UI; writes ratings CSV
  serve/api.py                  FastAPI /generate, /brands, /health, /images/<id>
  serve/web/index.html          the page served at /
  serve/demo.py                 demo mode: the same service without a GPU
  common/{stats,manifest}.py
scripts/train_lora.sh, select_ckpt.py, calibrate.py, make_report.py
runs/ (gitignored)  results/  figures/
```
