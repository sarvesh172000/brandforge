# 05 · Tasks for Claude Code: BrandForge

Paste one prompt at a time; review the diff; run the done-check; commit.

## Where each ticket stands

All 16 tickets are code-complete and tested. Two done-checks have actually been run and
passed (T00, T13); T12, T14 and T15 were exercised for real against stubbed model weights.
Every other done-check needs something that is not code: the two brand kits, a GPU, or the
three raters.

The `**Status:**` line on each ticket separates the two claims, because "the code is written
and tested on fixtures" and "the done-check passed on real data" are not the same statement
and this project does not get to blur them.

### T00: Scaffold
> Read CLAUDE.md and all docs. Set up the repo layout from CLAUDE.md, pyproject (deps from docs/03 §2), Makefile targets (stubs ok), and move common/stats.py, common/manifest.py, eval/palette.py (already tested) and scripts/make_report.py into place. Add tests for palette.py: a solid on-palette image scores 1.0, an off-palette one 0.0, a half/half image 0.5 ± 0.01.
**Done:** `make test` green.
**Status:** done. `make test` is green — 567 passed, 4 skipped. The four skips need EasyOCR, torch or Gradio, which live on the GPU box.

### T01: Brand kit loader + validation
> Implement data/kit.py and `make check-data` per design §2 and §3.1: brand.yaml schema (pydantic), caption/provenance completeness, license allow-list, min resolution, perceptual-hash duplicate detection (imagehash), and that `brands/<id>/train/` exists and contains nothing but images and `metadata.jsonl` (docs/02 §2). Also refuse leftover scaffold placeholders (display_name == "CHANGE-ME", unset trigger) and a null configs/default.yaml -> gpu_usd_per_hour. Exit non-zero with a clear report on any violation. Tests use a tiny synthetic kit in tests/fixtures.
Also write_result("kit_stats", {images_per_brand: {...}, images_per_brand_min, license_counts}).
**Done:** both real kits pass; fixtures each fail on their own violation (missing provenance row, `CHANGE-ME` display_name, null gpu_usd_per_hour, stray file in train/); results/kit_stats.json exists.
**Status:** code done — [data/kit.py](../src/brandforge/data/kit.py), [tests/test_kit.py](../tests/test_kit.py). The fixture half of the done-check passes: each bad fixture fails on its own violation. The real-kit half cannot run — `brands/a/brand.yaml` still reads `display_name: "CHANGE-ME"` and both `provenance.csv` files are a header row with nothing under it.

### T02: Prompt sets
> Implement data/prompts.py per design §3.2: slot vocabularies in brands/<id>/prompt_slots.yaml, seeded generation of 40 val + 200 test prompts per brand, overlap rejection against training captions, 3 fixed seeds per prompt. Write prompts/{val,test}_{a,b}.jsonl.
**Done:** files committed; a test asserts val/test are disjoint, don't overlap captions, and that each brand's slot-size product is ≥ 10 × (n_val + n_test) (docs/02 §3.2 headroom rule).
**Status:** code done — [data/prompts.py](../src/brandforge/data/prompts.py), [tests/test_prompts.py](../tests/test_prompts.py). `prompts/` is empty: the sets are generated from the kits' slot vocabularies and rejected against the training captions, so they wait on T01's data.

### T03: LoRA training (GPU)
> Write scripts/train_lora.sh wrapping the committed diffusers script (docs/03 §4) with the arguments in docs/06 §1, reading brand id and hyperparameters from configs/train.yaml. Checkpoints at 500/1000/1500. Save the exact command and git commit into runs/lora_<brand>/train_meta.json.
**Done:** both brands trained; checkpoint folders exist.
**Status:** code done — [gen/train.py](../src/brandforge/gen/train.py), [scripts/train_lora.sh](../scripts/train_lora.sh), [tests/test_train.py](../tests/test_train.py). The module builds the docs/06 §1 command from `configs/train.yaml`, runs the preflight that would otherwise cost an hour of GPU time to discover (kit validates, `metadata.jsonl` present, the downloaded diffusers script on disk — each failure naming its fix), and writes `runs/lora_<brand>/train_meta.json` with the exact argv, the run manifest and the script's SHA-256. The wrapper execs what the module prints, which is also what the metadata records. The done-check needs the brand kits, the diffusers script (docs/03 §4) and a GPU.

### T04: Generator
> Implement gen/pipeline.py per design §3.4 (modes base/lora/lora_lcm, named adapters, batching, synchronized GPU timing, PNG + JSON sidecar). CLI: `python -m brandforge.gen.pipeline --brand a --mode lora --prompts prompts/val_a.jsonl --seed-index 0 --out runs/gen/val_a_lora`.
**Done:** 8 val images per mode for brand A look right; sidecars contain gpu_s.
**Status:** code done — [gen/pipeline.py](../src/brandforge/gen/pipeline.py), [tests/test_gen_pipeline.py](../tests/test_gen_pipeline.py), which drives the real code with a stub pipeline: named adapters, batching, the seed contract and the sidecar schema are all covered. The done-check needs SDXL weights and a GPU, and the timing path needs a real `torch.cuda.synchronize()`.

### T05: Evaluator signals
> Implement eval/style.py (SigLIP centroid + other-brand cosine), eval/align.py (CLIPScore, trigger removed from text), eval/text.py (EasyOCR gate), eval/safety.py (NSFW classifier gate), and eval/run.py writing the per-image table to runs/scores_<set>.parquet (intermediate) and the aggregates via write_result to results/scores_<set>.json (docs/04 §2). Cache embeddings. Tests on fixture images: OCR detects text in an image with rendered text (draw it with PIL); style cosine of a training image to its own centroid > other centroid.
**Done:** `make score SET=val_a_lora` writes a scores file.
**Status:** code done — [eval/](../src/brandforge/eval/) `style.py` `align.py` `text.py` `safety.py` `run.py`, tested by [test_eval_signals.py](../tests/test_eval_signals.py), [test_eval_style_align.py](../tests/test_eval_style_align.py), [test_eval_gates.py](../tests/test_eval_gates.py) and [test_eval_run.py](../tests/test_eval_run.py). Three of the suite's four skips sit here, waiting on EasyOCR and torch. The done-check needs generated images.

### T06: Checkpoint selection + test generation (GPU)
> Implement scripts/select_ckpt.py per design §3.3 on val prompts (temporary equal weights, palette+style mean, before calibration exists). Write results/ckpt_selection_{a,b}.json. Then generate G0 and G1 on test prompts with seed index 0 for both brands. Don't score test sets yet (calibration must come first).
**Done:** selection files + test images exist.
**Status:** code done — [gen/select.py](../src/brandforge/gen/select.py), [scripts/select_ckpt.py](../scripts/select_ckpt.py), [tests/test_select.py](../tests/test_select.py). Every checkpoint generates the val prompts at one matched seed, the ones whose mean CLIPScore falls more than 3% below base are dropped, and the highest provisional quality wins with ties to the earlier checkpoint; `results/ckpt_selection_<brand>.json` records every candidate and the rule. Quality is equal-weight palette and style with the hard gates zeroing an image, labelled provisional in the result, because no calibrated threshold exists yet. The choice is a pointer — `runs/lora_<brand>/selected.json`, read by `resolve_lora_path` — so no checkpoint is overwritten. The second half of the ticket, G0 and G1 over the test prompts, is `make gen-eval`. The done-check needs trained checkpoints and a GPU.

### T07: Rating set + app
> Build the 120-image rating set from val prompts per design §3.6 (20 base / 30 LoRA / 10 other-brand LoRA per brand), with a stratified calib/heldout split saved to human/rating_set.csv. Implement human/rating_app.py (Gradio): brand board panel, image, 1–5 score, publishable yes/no, note; per-rater shuffle; blind to source; append to human/ratings.csv. Also generate human/brand_board_<id>.png (12 training images + palette swatches + rules text).
**Done:** you complete 10 practice ratings yourself; the CSV schema is right. Then collect all 3 raters.
**Order:** `make boards` -> `make rating-images` (GPU; plans and renders exactly the 120) -> `make rating-set` -> `make rating-app`, then give each rater their own `?rater=<id>` URL. The practice ratings need real images, so they come after the first `make rating-images` on the GPU box. The spot-check set is built from the loop's accepted sidecars, so it waits for T09.
**Status:** code done — [human/board.py](../src/brandforge/human/board.py), [rating_set.py](../src/brandforge/human/rating_set.py), [rating_app.py](../src/brandforge/human/rating_app.py), tested by [test_human_board.py](../tests/test_human_board.py), [test_human_rating_set.py](../tests/test_human_rating_set.py) and [test_human_app.py](../tests/test_human_app.py); the Gradio import is the fourth skip. The stratified split, the blinding and the CSV schema are tested. The done-check needs rendered rating images and three people.

### T08: Calibration + agreement + LoRA vs base
> Implement scripts/calibrate.py per docs/04 §5: fit w and τ on calib only, freeze them to results/evaluator_params.json, report agreement on heldout (Spearman with bootstrap CI, AUROC, P/R at τ) and Krippendorff's α → results/evaluator_agreement.json. Then score G0/G1 test sets with the frozen params and write lora_vs_base_{a,b}.json (paired pass-rate diff, CLIPScore ratio, signal means) plus lora_vs_base_macro.json (prompts from both brands pooled; keys pass_base, pass_lora, pass_diff, clip_ratio_drop_pct).
**Done:** all files exist; code asserts that calibration read no heldout rows.
**Order:** `make score` (fills `runs/scores_*.parquet`, including the six rating-set directories) -> collect ratings with `make rating-app` -> `make calibrate`, which fits, freezes, reports agreement and then writes the LoRA-vs-base files. Re-run `make score` afterwards so `results/scores_<set>.json` carries the pass rate at the frozen threshold.
**Status:** code done — [eval/calibrate.py](../src/brandforge/eval/calibrate.py), [scripts/calibrate.py](../scripts/calibrate.py), tested by [test_calibrate.py](../tests/test_calibrate.py) and [test_eval_composite.py](../tests/test_eval_composite.py). The done-check's real content — that calibration reads no heldout row — is asserted in code and covered by a test that fails if a heldout row leaks in. The output files need ratings.

### T09: Loop + leakage (GPU)
> Implement loop/regenerate.py per design §3.7 and run it on all test prompts per brand. Write loop_{a,b}.json (acceptance by attempt, GPU-s and $ per accepted with CI, fail-reason counts) and loop_macro.json (both brands pooled; keys accept_within_3, gpu_s_per_accepted). Implement leakage per docs/04 §2 → leakage.json (keys leakage_a, leakage_b, leakage_macro).
**Done:** files exist; a sample of 10 attempt logs reads sensibly.
**Order:** `make calibrate` must have frozen the threshold first — the loop refuses an undecided image. Then `make loop` (GPU, resumable: re-running continues from `attempts.jsonl`), `make loop-log` to read the sample, and `make leakage`, which needs only the scored G1 tables.
**Status:** code done — [loop/policy.py](../src/brandforge/loop/policy.py), [regenerate.py](../src/brandforge/loop/regenerate.py), [eval/leakage.py](../src/brandforge/eval/leakage.py), tested by [test_loop_policy.py](../tests/test_loop_policy.py), [test_loop.py](../tests/test_loop.py) and [test_leakage.py](../tests/test_leakage.py), including the refusal to judge an undecided image and the resume from `attempts.jsonl`. The done-check needs frozen parameters and a GPU.

### T10: Fast path (GPU)
> Add lora_lcm mode benchmarks: tune CFG ∈ {1.0, 1.5, 2.0} on val, then on test measure latency p50/p95 at batch 1 and 4 for G1 vs G2 and the paired pass-rate difference → fast_path.json (keys speedup_b1, speedup_b4, pass_diff, pass_drop_points as a positive number of points).
**Order:** `make calibrate` first (the sweep scores with the frozen threshold). Then `make fast-path`, which tunes CFG on val and times both modes. It prints the chosen CFG; set `generation.modes.lora_lcm.cfg` in `configs/default.yaml` and re-run `make gen-eval` + `make score` so the G2 set the pass-rate comparison reads was generated at the tuned value.
**Status:** code done — [gen/fast_path.py](../src/brandforge/gen/fast_path.py), [tests/test_fast_path.py](../tests/test_fast_path.py), including the matched prompts and seeds and the sign convention that makes `pass_drop_points` a positive number of points. The numbers are latency measurements, so the done-check is a GPU.

### T11: Spot-check
> Sample 50 accepted loop images (25/brand, seeded), launch the rating app in spot-check mode (publishable yes/no only), compute the majority-publishable rate with a Wilson CI → spotcheck.json.
**Order:** `make loop` first. Then `make spotcheck-set`, `make spotcheck-app` for each rater (`?rater=r1`, `r2`, ...), and `make spotcheck` to write the result. Re-running `--report` as ratings arrive is safe; it says how many images still need a second rater.
**Status:** code done — [human/spotcheck.py](../src/brandforge/human/spotcheck.py), [tests/test_spotcheck.py](../tests/test_spotcheck.py): the seeded 25-per-brand sample, spot-check mode, the majority rule and the Wilson interval. The done-check needs accepted loop images and raters.

### T12: C2PA
> Implement provenance/c2pa_sign.py following docs/06 §7 and the copied official example in docs/c2pa_examples. Sign all delivered loop images as JPEG; read each back; verify the custom assertion matches the attempt log → c2pa.json (coverage, failures). Document the test-certificate caveat in README.
**Order:** `make loop` first — the signer reads the loop's `accepted/` directory and its `attempts.jsonl`. Then `make test-cert` (or docs/03 §5) and `make sign`. No GPU and no network are needed for either.
**Status:** code done and exercised for real — [provenance/c2pa_sign.py](../src/brandforge/provenance/c2pa_sign.py), [tests/test_c2pa.py](../tests/test_c2pa.py) sign actual JPEGs with a throwaway certificate, read the manifest back, compare the custom assertion field by field against the attempt record, and tamper with a copy to confirm the reader notices. `docs/c2pa_examples` was never copied in; the implementation was written against the installed `c2pa-python` API instead. Only coverage over real delivered images is missing.

### T13: Report
> `make report`; README results table from JSON; a gallery figure (per brand, 4 test prompts × [base, LoRA, loop-accepted]); WRITEUP.md with design, results, the circularity discussion, limitations (base-model training data, test certs, small rater pool), and `make resume-numbers` output.
**Order:** anything, at any point. `make report` is the one target that is safe to run at every stage of the project: with an empty `results/` it writes the real documents with every cell marked not measured and every gap paired with the command that fills it. Run it after each experiment; the documents are a pure function of `results/`, so `git diff` after a rebuild shows exactly which numbers moved. `make gallery` alone rebuilds just the figures, and needs `make gen-eval` and `make loop` to have produced images.
**Status:** done — [report/](../src/brandforge/report/), tested by [test_report.py](../tests/test_report.py) and [test_gallery.py](../tests/test_gallery.py). `make report` runs today against an empty `results/` and writes `RESULTS.md`, the README block and `WRITEUP.md` with every cell marked not measured; a second run is byte-identical. The gallery figures are the one part that waits on images.

### T14 (stretch): Near-duplicate / memorization index
> Implement retrieval/index.py per design §3.10: a SigLIP index over each brand's training images, θ calibrated on augmented training images vs val generations, and the share of test generations flagged → neardup.json (keys theta, flagged_macro, flagged_lora_macro, flagged_base_macro, top_matches).
**Done:** `neardup.json` exists; the base-model control is reported at the same θ; the ten closest pairs can be opened and looked at.
**Order:** `make gen-eval` and `make rating-images` first — θ is fitted against the val generations and reported on the test sets. No GPU is needed beyond the embeddings, and those come from the same content-hashed cache `make score` already filled, so `make neardup` on an already-scored project is close to free.
**Status:** code done — [retrieval/index.py](../src/brandforge/retrieval/index.py), [tests/test_neardup.py](../tests/test_neardup.py), run against real `faiss-cpu` and against the exact numpy fallback, which is equivalent rather than approximate. θ fitting, the base-model control and the top-matches dump are covered. The done-check needs generations.

### T15 (stretch): Service
> Implement serve/api.py per design §3.11: `POST /generate {brand_id, prompt, mode, max_attempts}` → image path, accepted, attempts, scores, gpu_seconds, c2pa; `GET /brands`; `GET /health`. The request must go through `loop.regenerate.run_brand`, not a second copy of the policy.
**Done:** `make serve` answers all three endpoints; an accepted image comes back signed and verified; a request that never passes returns no `image_path`.
**Order:** `make calibrate` first — the service refuses to start without a frozen threshold. `make test-cert` if you want `c2pa: true`; without credentials the service still serves images and reports `c2pa: false`.
**Status:** code done and exercised over HTTP — [serve/api.py](../src/brandforge/serve/api.py), [tests/test_api.py](../tests/test_api.py). A live uvicorn served every endpoint with a stub pipeline and a real C2PA certificate: an accepted image came back signed and verified, an unknown brand 404'd, a misspelled field 422'd, the retry path ran, and a request that never passed returned `image_path: null`. The service also serves a page at `/` ([serve/web/index.html](../src/brandforge/serve/web/index.html)) and `GET /images/{request_id}`, and [serve/demo.py](../src/brandforge/serve/demo.py) runs the whole thing without a GPU for demonstration — placeholder images, a stand-in evaluator, `demo: true` on every response ([tests/test_demo.py](../tests/test_demo.py)). Running it on SDXL needs a GPU.
