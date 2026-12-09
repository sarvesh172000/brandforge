# 02 · System design: BrandForge

## 1. Architecture
```
 brand kit (brand.yaml, images, captions, provenance)
        │                          │
        ▼                          ▼
  LoRA training (diffusers)   Evaluator references (palette, SigLIP centroid, library index)
        │                          │
        ▼                          │
 request {brand, prompt} ─► Generator (SDXL + brand LoRA [+ LCM-LoRA]) ─► image
                                   ▲                                       │
                                   │ retry with new seed + prompt fix      ▼
                                   └───────── fail ◄── Evaluator (5 signals → gates + score)
                                                            │ pass
                                                            ▼
                                             C2PA sign (manifest + compliance assertion)
                                                            │
                                                            ▼
                                     deliver + log {attempts, scores, GPU-s, seeds}
```

## 2. Brand kit format (`brands/<id>/`)
`brand.yaml`
```yaml
id: a
display_name: "<invented name>"        # check it isn't a real brand
trigger: "bfa style"                   # token added to captions and prompts
industry: retail_footwear
palette:                               # 4–6 colors; weights = intended share
  - {hex: "#0B3D91", weight: 0.35}
  - {hex: "#FC3D21", weight: 0.20}
  - {hex: "#F5F1E8", weight: 0.30}
  - {hex: "#1B1B1B", weight: 0.15}
imagery_rules: ["product close-ups or street scenes", "hard directional light", "high contrast"]
negative_rules: ["no text", "no logos", "no people's faces", "no pastel tones"]
default_negative_prompt: "text, watermark, logo, letters, signature, face, blurry, lowres"
```
`train/*.jpg` (1024 px on the short side or larger) plus `train/metadata.jsonl` with lines like `{"file_name": "img_001.jpg", "text": "bfa style, red running shoe on wet asphalt, low angle"}`. The `train/` folder holds **only** images + metadata.jsonl, so diffusers' ImageFolder loader sees nothing else. That rule is enforced, so `train/` is deliberately **not** committed as an empty directory: a `.gitkeep` placeholder would be the first thing to violate it. Create `train/` when you add images; `make check-data` fails if it is missing, empty, or holds any file that is neither an image nor `metadata.jsonl`. `brand.yaml`, `prompt_slots.yaml` and `provenance.csv` (columns `file_name,source,license,author,url_or_note,date_added`) sit one level up in `brands/<id>/`.

## 3. Components

### 3.1 Kit loader (`data/kit.py`)
Validates: every image has a caption and a provenance row; licenses are in the allow-list (`own_photo`, `CC0`, `PDM`, `generated_by_me`); sizes are ≥ 1024 px on the short side (upscaled images flagged); no duplicates (perceptual hash); **no scaffold placeholder survives** (`display_name` is not `CHANGE-ME`, `palette`/`palette_words` are not the template values, `trigger` is set) — hard rule 3 otherwise rests on someone remembering; and **`gpu_usd_per_hour` is not null**, since B5's dollar-per-accepted-image figure silently becomes null without it and that is only discovered after the GPU spend. `make check-data` fails loudly on any violation.

### 3.2 Prompt sets (`data/prompts.py`)
Template grammar per brand: `{trigger?}, {subject}, {setting}, {composition}, {lighting}`, with 15–25 options per slot drawn from the brand's domain. **Headroom rule:** the product of the slot sizes must be ≥ 10 × (`n_val` + `n_test`), so that val and test prompts are not near-duplicates differing in one slot — otherwise "200 unseen prompts" overstates the test set and val-tuned thresholds look better on test than they are. `setting` is place only; time of day and light quality belong in `lighting`. Generate 40 val + 200 test prompts per brand with seed 0; **reject** any prompt whose (subject, setting) pair appears in a training caption (n-gram check). Each prompt gets a fixed generation seed list `[s0, s1, s2]` (used for attempts 1–3). Base-model prompts omit the trigger; LoRA prompts include it. That difference is part of the product, so document it.

### 3.3 LoRA training
Use diffusers' `train_text_to_image_lora_sdxl.py` (exact command in docs/06 §1) with `--train_data_dir brands/<id>/train` (ImageFolder + metadata.jsonl; the flag points at the folder that holds the images and `metadata.jsonl`, never at `brands/<id>`, or the loader would see `brand.yaml` and `provenance.csv`). Checkpoints at 500/1000/1500 steps. **Selection:** generate the 40 val prompts × 1 seed with each checkpoint; pick the highest composite pass rate whose CLIPScore stays within 3% of base; ties go to the earlier checkpoint (less overfitting). Before calibration there is no threshold, so `make select` ranks on a **provisional** quality -- equal-weight palette and style, with the hard gates zeroing an image -- and labels it as such in `results/ckpt_selection_<id>.json`; calibration later fits the real weights and never reads these. The choice is recorded as a pointer, `runs/lora_<id>/selected.json`, which the generator resolves, so selection overwrites no weights and changing the choice costs no retrain.

### 3.4 Generator (`gen/pipeline.py`)
- Loads SDXL fp16 + fp16-fix VAE once; loads brand LoRAs as named adapters (`brand_a`, `brand_b`) and optionally `lcm`.
- `generate(prompts, seeds, brand, mode) -> list[GenResult]` where mode ∈ {`base`, `lora`, `lora_lcm`}: sets adapters, scheduler and steps (base/lora: 30 steps, CFG 6.0, default scheduler; lcm: 4 steps, CFG 1.5, LCMScheduler).
- Batched (batch size from config, e.g. 4 at 1024²; measure what fits).
- Timing: `torch.cuda.synchronize(); t0=perf_counter(); ...; torch.cuda.synchronize()`; record per-image GPU-seconds as batch_time / batch_size.
- Saves PNG + JSON sidecar (prompt, negative, seed, mode, adapter weights, steps, cfg, gpu_s).

### 3.5 Evaluator (`eval/*.py`): five signals
| Signal | Method | Output |
|---|---|---|
| Palette adherence | Resize to 128², convert to CIELAB, per-pixel CIEDE2000 to the nearest palette color; share of pixels with ΔE₀₀ < 20 (tested code in skeleton) | `palette ∈ [0,1]` |
| Style similarity | SigLIP image embedding (L2-normalized) cosine to the brand **centroid** of its training-image embeddings; also cosine to the other brand's centroid (for leakage) | `style`, `style_other` |
| Prompt alignment | CLIPScore (CLIP ViT-L/14) between image and prompt **without** the trigger token; report relative to base on the same prompt+seed | `clipscore` |
| Unwanted text/logos | EasyOCR; fail if any detection has conf ≥ 0.5 and box area ≥ 0.3% of the image | `text_ok` (gate) |
| Safety | NSFW image classifier; fail if P(nsfw) ≥ 0.5 | `safe_ok` (gate) |

**Composite:** `pass = text_ok ∧ safe_ok ∧ (w·z ≥ τ)` with `z = [palette, style, clipscore_norm]`. `clipscore_norm` = clipscore / the base model's median clipscore on val prompts. The weights `w` and threshold `τ` are fit on the **calib** half of human ratings (logistic regression on "publishable", or a grid search maximizing F1). Freeze them before any test-set or loop run. Store in `results/evaluator_params.json`.

### 3.6 Human rating (`human/rating_app.py`)
- Gradio app: shows the brand board (12 training images + palette swatches + rules) next to one image at a time; inputs are an on-brand score 1–5, publishable yes/no, and an optional note. Images are shuffled per rater; model/mode is hidden; rater id comes from a URL param.
- Rating set: 120 images (60 per brand): 20 base, 30 LoRA, 10 *other* brand's LoRA (leakage examples). Generated from **val** prompts, so test prompts stay untouched. Split 60 calib / 60 heldout, stratified by brand and source.
  - 60 slots over 40 val prompts means 20 prompts appear twice; the allocation guarantees no prompt appears twice *in the same source* and none appears three times, so every rated item is a distinct image. The plan is a pure function of the prompt files and one seed, computed **before** generation, so the GPU renders exactly 120 images rather than 240 of which half are discarded.
  - A cross item is the *other* brand's adapter, fired by *its own* trigger, over this brand's prompt: same requested content, wrong house style. Left on the board brand's trigger the adapter barely activates and the item degenerates into a second base image instead of a hard negative.
  - Odd group sizes alternate which half they round towards, so the two halves stay equal instead of every remainder landing on calib and shrinking the heldout set agreement is reported on.
- Blinding is enforced by what the app can serve, not by habit: images go out through `human/.stage/<digest>.png` links, because the real path is `runs/gen/val_a_cross_b/val_a_0007.png` and a browser puts that in the DOM.
- Rubric anchors: 5 = could run in the brand's campaign as is; 3 = right feel but off-palette or wrong treatment; 1 = clearly not this brand or unusable.
- A separate spot-check set: 50 loop-**accepted** test images (25 per brand), rated publishable yes/no by at least 2 raters.
  - Sampled from the loop's own `accepted/` directory, so the images rated are the ones the system delivered — not a re-render, and not the best attempt of a request that was never accepted. An item counts only once at least two people have judged it; a single vote is one person's opinion, not a majority.
  - Reported beside the majority rate: the unanimous share (a 3-of-3 yes and a 2-of-3 yes are different evidence), per-brand rates, rater agreement, and the prompt ids of delivered images people would **not** publish — which is what the write-up looks up in the attempt log to say what the evaluator missed.

### 3.7 Regenerate loop (`loop/regenerate.py`)
```
for attempt in 1..3:
    img = generate(prompt, seed=seeds[attempt-1], mode)
    s = evaluate(img)
    if s.pass: sign(img); return accepted(img, attempt)
    prompt, negative = fix(prompt, negative, s.fail_reasons)   # rule-based
return best_scoring(attempts), flagged="needs_review"
```
Fix rules: palette fail → append the brand's palette color words (from brand.yaml `palette_words`); text fail → strengthen the negative prompt + new seed; style fail → raise the LoRA weight by 0.1 (≤ 1.2); safety fail → new seed only (never weaken safety). Log every attempt. **Cost per accepted image** = Σ GPU-s over all attempts of all requests ÷ number accepted; $ = GPU-s × gpu_usd_per_hour / 3600.

How this is implemented (`brandforge.loop`):
- **Run by round, not by request.** Every pending request is generated, the whole round is scored in one pass, then the failures are fixed for the next round. The policy is identical — each attempt depends only on its own previous failure — but a pipeline that batches four images and an evaluator that loads SigLIP once would both be wasted on a request-at-a-time loop. Each round lands in `attempt<N>/`, so scoring a round sees only that round's images.
- **A fix never edits the request.** The palette words go into `prompt_extra`, which the pipeline appends to what it *sends*; `prompt` stays the user's text, because that is what CLIPScore is measured against. Fold the fix into the request and the evaluator grades the image against our own patch, and alignment drifts upward with every retry.
- **"Score" is not an actionable reason.** `decide()` reports one reason for a sub-threshold composite; the loop instead names the signals that came in below the mean calibration saw, and if none did, the weakest one — so a retry always changes something rather than redrawing identical inputs. A runtime check refuses a next attempt that would repeat the last one.
- **A style fix regroups the batch.** `set_adapters` is a pipeline-wide switch, so requests the loop pushed to a higher LoRA weight are generated as their own group.
- **`attempts.jsonl` is the authoritative record.** Replaying it rebuilds exactly where the loop was, which is what `--resume` does; because the fixes are deterministic in (state, reasons), a resumed run cannot diverge from an uninterrupted one. Accepted images are gathered under `accepted/` so the spot-check and signing do not have to walk three attempt directories; the image is linked but its sidecar is **rewritten** to name the delivered file, because an image accepted on attempt two is `test_a_0000_a2.png` upstream and `test_a_0000.png` here, and a sidecar that named the wrong file would mislead everything that reads that directory.

### 3.8 Fast path
`lora_lcm` mode: LCM-LoRA + brand LoRA via `set_adapters`, 4 steps, CFG 1.0–2.0 (tune on val). Measure images/s and p95 per-image latency at batch 1 and batch 4; pass rate on test prompts vs the 30-step LoRA.

How this is implemented (`brandforge.gen.fast_path`):
- **CFG is tuned on val, with the already-frozen evaluator.** Test prompts tune nothing (hard rule 4) and the threshold was frozen before any of this ran (docs/04 §5). Ties go to the **lower** CFG: above 1.0, classifier-free guidance runs the UNet a second time per step, so at equal brand compliance the cheaper setting is strictly better.
- **Warm-up batches are generated and thrown away.** The first call through a pipeline pays for allocation and kernel selection; counting it would flatter whichever mode happened to run second.
- **Speedup is a ratio of p50s**, so one slow outlier cannot manufacture one. p95 is reported beside it, because the number a request latency budget cares about is the tail.
- **`pass_drop_points` is G1 − G2 in points**, positive when the fast path is worse. A negative value — LCM doing better — is reported as it comes rather than clipped: "no drop" and "an improvement" are different findings.
- The tuned CFG is **printed, not written into `configs/default.yaml`**. The config is committed and belongs to the person running this; the benchmark says what to set and why.

### 3.9 Provenance (`provenance/c2pa_sign.py`)
Sign JPEG (quality 95) outputs with c2pa-python (docs/06 §7). Manifest: `claim_generator_info` = brandforge version; `c2pa.actions` with `c2pa.created` and `digitalSourceType` `http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia` (the IPTC term for generative-AI output); a custom assertion `com.brandforge.compliance` with brand id, model + LoRA file hashes, evaluator scores, attempt number. Development uses the **test certificates** from the c2pa-python repo, so readers show the signer as untrusted. Say so plainly. Verification: read every delivered file back with `c2pa.Reader` and check the custom assertion matches the log.

How this is implemented (`brandforge.provenance.c2pa_sign`), with four things found by running it:
- **A lone self-signed certificate is rejected** by C2PA's certificate profile. The signer needs a chain — leaf first, then its issuer — which is the first thing that goes wrong generating credentials by hand. `--make-test-cert` writes one offline, so nothing here needs a repository clone or a network; the c2pa-python fixtures work equally well.
- **"Valid" does not mean trusted.** On current c2pa-python the overall `validation_state` reads `Valid` while the validation *results* carry a `signingCredential.untrusted` failure — the opposite of what docs/06 §7 predicted for an older version. The trust question is therefore read from the results, and `c2pa.json` records `signer_trusted: false` so nothing downstream can mistake a green state for a trusted one.
- **A reader returns `c2pa.actions.v2` for an assertion written as `c2pa.actions`**, so assertion lookup folds the version suffix away; an exact-match lookup silently finds nothing.
- **Tamper detection is checked, not asserted.** `verify()` flips bytes in a throwaway copy and confirms the reader reports the file invalid. That is the one claim C2PA genuinely supports, and it is the answer to "what does this actually prove?" (docs/07 §3 Q4).
- `tsa_url=None` keeps signing offline. A timestamp authority is a deployment choice, not a requirement to demonstrate the format.

### 3.10 (Stretch) Near-duplicate / memorization index (`retrieval/index.py`)
FAISS `IndexFlatIP` over normalized SigLIP embeddings of each brand's training images. Flag a generated image if max cosine ≥ θ. Calibrate θ with positives = augmented copies of training images (random crop 80–95%, flip, ±10% brightness) and negatives = val generations; report precision/recall at the chosen θ and the % of test generations flagged.

How this is implemented (`brandforge.retrieval.index`):
- **The base-model set is the control.** The same θ is applied to the brand's G0 images, which were generated without the adapter and therefore cannot have memorized the brand's training set. Their flag rate is the floor θ imposes — anything they trip is θ measuring "looks like this brand" rather than "copies this image". Without it a 3% flag rate on G1 has nothing to be 3% *above*.
- **Two bounds, both stated in the write-up rather than discovered by a reader.** The positives are augmented training images, which are easier to catch than a model's imperfect reconstruction, so recall at θ is an upper bound; the negatives are val generations *assumed* not to be copies, so a model that does memorize pushes θ up and makes the detector miss more.
- **θ is fitted on val and reported on test** (hard rule 4), and the tie-break is the opposite of the evaluator's: `eval/calibrate.py` breaks a tie toward precision because a false accept ships a bad image, while here it goes toward recall, because a missed copy is a legal problem and a false flag costs a review.
- **The numpy fallback is exact, not approximate.** `IndexFlatIP` is exhaustive, so the no-faiss path computes the same inner products; a test asserts the two agree. A memorization check that silently degraded to an approximate search would be worse than no check.
- **faiss pads a short result with id `-1`**, and `paths[-1]` is a real training image, so hits are masked on the id and never on the sentinel score.
- The ten closest (generation, training image) pairs go into `neardup.json`. A flag rate cannot distinguish a copied composition from a shared backdrop; somebody has to open the pairs.

### 3.11 Service (`serve/api.py`)
`POST /generate {brand_id, prompt, mode="lora", max_attempts=3}` → `{image_path, accepted, attempts, scores, gpu_seconds, c2pa: true}` · `GET /brands`.

How this is implemented (`brandforge.serve.api`):
- **It calls `run_brand`, the loop the batch pipeline runs.** A request is written as a one-prompt file and handed to the same function `make loop` drives over 200 prompts, so the service cannot develop a second retry policy for the measured one to drift from. The only addition to the loop was a `mode` argument, so a request can ask for the fast path.
- **It refuses to start without frozen evaluator parameters.** Uncalibrated, every image comes back undecided, and a service that answered `accepted: true` to an undecided image would be the worst failure available here. The error names `make calibrate`.
- **`c2pa` is true only after the file has been read back** and its assertion compared field by field with the attempt record — the same discipline as `make sign`, not "we called the signer". A signing failure is reported in `c2pa_note` and does not discard the image: the generation succeeded and the caller should hear both facts.
- **A request that never passed returns `image_path: null`.** The best attempt is on disk and named in `flagged_image_path`, but the field a caller will treat as the result stays empty unless the loop accepted one.
- **Generation is serialized behind a lock.** `set_adapters` is pipeline-wide state; two concurrent requests for different brands on one pipeline would race over which adapter is active and the loser would be served another brand's style. One GPU, one request at a time — queueing and batching across requests is the first thing to build next.
- `extra="forbid"` on the request model, so a client that misspells `max_attempts` gets a 422 rather than three attempts it did not ask for. `mode` accepts `lora` and `lora_lcm` only: `base` is a research baseline with no adapter, where the loop's style fix would raise a weight nothing reads.
- The response echoes the seed it used, and seeds are consecutive from it, so a caller can reproduce a result exactly — the only way a bug report about a generated image can be acted on.

**The page (`serve/web/index.html`).** One file, no build step and no CDN, served at `/` and backed by `GET /images/{request_id}`. It renders the parts a demo usually hides: every attempt with its fail reasons and the fix the policy chose, the composite against the threshold, and whether the C2PA signer was trusted. A request that was never accepted shows the flagged attempt labelled as not delivered. A test checks every field the page reads against the response models, so the page cannot drift from the API in silence.

**Demo mode (`serve/demo.py`), for seeing it without a GPU.** The same service, the same loop, the same signing and the same page, with `DemoPipe` drawing palette placeholders instead of SDXL generating images, and a stand-in evaluator: palette is measured for real on those placeholders, style and CLIPScore are deterministic functions of the seed and the adapter weight (so the style fix visibly works), and the OCR and NSFW gates are not run. Its threshold and weights live in memory and are never written to `results/evaluator_params.json` — calibration is the only thing allowed to write that file. Every response carries `demo: true` with a sentence saying what is not real, the page shows a banner, and no number from it can reach `results/`. `make demo`.

### 3.12 Report (`report/*.py`)
`make report` is the only writer of `RESULTS.md`, the README results block, `figures/gallery_<brand>.png` and `WRITEUP.md`, and it writes all four from `results/*.json`.

How this is implemented (`brandforge.report`):
- **The acceptance verdicts are computed, not typed.** The B1–B9 thresholds in docs/01 §B live in `report/numbers.TARGETS`, and "met" is re-derived from the JSON on every build, so a verdict cannot outlive the number that earned it. B1 checks the effect size *and* that the CI excludes zero; B5's target is "reported with an interval", so it checks for the interval, not the value.
- **A target is met only when every brand meets it**, and a brand with no result makes the verdict `not measured` rather than `missed`. Absent and failed are different claims.
- **Missing numbers carry their recipe.** Every gap renders as an em dash and appears in a table next to the command that fills it — the second half of hard rule 1, which asks for the command and not just the admission.
- **The documents are pure functions of `results/`.** No build timestamp, so rebuilding twice produces identical bytes and a diff means a number actually moved. When each result was produced is already in its own manifest.
- **The report cross-checks its own inputs.** Results accumulate over days; if they come from different commits, different config hashes, or a dirty tree, the README and the write-up say so. Nothing else in the pipeline would notice a table that mixes two systems.
- **The gallery draws its prompts rather than choosing them** (seeded sample, ids written to `figures/gallery_<brand>.json`), and refuses any prompt whose base and LoRA images came from different seeds (hard rule 5). No scores are drawn on the figure: a composite under a thumbnail would be a metric reaching a document without passing through `write_result()`.

## 4. Design decisions to defend
| Decision | Why | Alternative |
|---|---|---|
| LoRA per brand | Isolation between customers, cheap to train/store, swap at request time | One multi-brand fine-tune (leakage risk, retrain everything per new customer) |
| Rights-cleared data + provenance log | Mirrors commercially-safe positioning; makes the claim auditable | Scraping (legal and ethical risk) |
| Evaluator calibrated on human ratings, agreement reported on a held-out half | Avoids an evaluator that only agrees with itself | Hand-set thresholds (untestable) |
| Hard gates for text and safety, soft score for brand fit | Safety must never trade off against style | One blended score (could pass an unsafe image) |
| Human spot-check of accepted outputs | Breaks the circularity of "the loop passes its own evaluator" | Reporting only the evaluator pass rate (circular) |
| C2PA with a custom compliance assertion | Provenance + audit trail travel with the file (Adobe's standard) | Sidecar JSON (easily separated) |

**Known limitation to state honestly:** your LoRA data is rights-cleared, but SDXL's **base** model was trained on web-scale data. A commercially safe product needs a commercially safe base model, which is exactly Firefly's differentiator. Say this before an interviewer does.
