<h1 align="center">BrandForge</h1>

<p align="center">
  <b>Brand-safe image generation that checks its own work.</b><br>
  A custom image model per brand, an evaluator calibrated against real people,<br>
  a retry loop that fixes what it gets wrong, and a tamper-evident record on every image it delivers.
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-655%20passed%20%C2%B7%205%20skipped-2ea44f">
  <img alt="Stack" src="https://img.shields.io/badge/SDXL%20%2B%20LoRA-diffusers-ee4c2c">
  <img alt="Provenance" src="https://img.shields.io/badge/provenance-C2PA-1b4ed8">
  <img alt="Results" src="https://img.shields.io/badge/measured%20results-none%20yet-lightgrey">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-8250df">
</p>

---

## What is this, in plain words

Imagine a shoe company with a style guide. It says: *use these four colours, photograph products
in hard light, never put words or logos in the picture, never show a face.* A human designer
reads that book and follows it.

**BrandForge teaches a computer to do the same thing — and then checks whether it actually did.**

Three steps, and the middle one is the interesting part:

1. **Learn the look.** You give it a few dozen photos you own the rights to. It trains a small
   add-on called a *LoRA* — think of it as a style lens clipped onto a big camera — so a general
   image generator starts drawing in *your* brand's style.
2. **Mark its own homework.** Every image is scored on five things: are the colours right, does it
   look like the brand, does it match what was asked for, did any text sneak in, is it safe. Fail
   any of those and the image is rejected.
3. **Try again, differently.** A rejected image is not just thrown away. The system reads *why* it
   failed and changes something specific — "the colours were off, so say the colour names in the
   prompt", "the style was weak, so turn the style lens up" — and tries again, up to three times.

Whatever finally passes gets a **Content Credential**: a sealed label stuck to the image saying
which model made it, with which settings, and what it scored. Change one pixel afterwards and the
seal breaks.

> **Why bother?** "The AI made something pretty" is easy. "The AI made something my brand can
> legally publish" is hard. This project is about the second one — and about being able to
> *prove* it with numbers that were checked against human judgement rather than asserted.

<br>

## What it actually does

| | Capability | What that means |
|---|---|---|
| 🎨 | **A model per brand** | One SDXL LoRA trained per fictional brand, on rights-cleared images only. Every training image needs a provenance row — source, licence, author, date — or the loader refuses to read it. |
| 📏 | **A five-signal evaluator** | Palette distance, style similarity, prompt alignment, an OCR text gate and an NSFW gate, combined into one pass/fail decision. |
| 🧑‍⚖️ | **Calibrated against people** | Three humans rate 120 images. Half of those ratings fit the evaluator's weights and threshold; the other half is held back to report how well it agrees. The evaluator never grades itself. |
| 🔁 | **A verify-and-regenerate loop** | Up to three attempts per request, each fix chosen from the specific reason the last attempt failed, with GPU-seconds per accepted image tracked throughout. |
| ⚡ | **A four-step fast path** | LCM-LoRA inference benchmarked against the normal path on the same prompts and the same seeds, so both the speed-up and what it costs in quality are measured. |
| 🔐 | **C2PA Content Credentials** | Every delivered image is signed, read back, and compared field by field against the loop's own log *before* the system claims it is signed. |
| 🔍 | **A memorization check** | A searchable index of the training images answers "is the model just copying what it was trained on?" — with base-model images as a control. |
| 🌐 | **A service and a web page** | `POST /generate` runs one request through the exact same loop, and a browser page shows every attempt, every score and the provenance state. |

<br>

## See it running

**No GPU. No model downloads. About a minute.**

```bash
git clone https://github.com/sarvesh172000/brandforge.git
cd brandforge

make setup-demo     # a Python venv without torch or diffusers
make demo           # → http://127.0.0.1:8000
```

Open the page, pick a brand, type a prompt, press **Generate**. You get the verdict, the image,
the five signals against the threshold, and a timeline of every attempt the loop made — including
the ones that failed and the specific fix it chose next.

Try brand **a** with seed **297**: the first attempt fails on style, the policy raises the style
strength from 1.0 to 1.1 and changes the seed, and the second attempt passes. That single screen
is the whole argument of the project.

> [!IMPORTANT]
> **Demo mode is honest about being a demo.** It draws palette placeholders instead of generating
> images, and `style` and `clipscore` are stand-in numbers derived from the seed rather than model
> outputs. `palette` *is* measured for real on the placeholder. Every response carries
> `"demo": true` with a sentence saying exactly what is not real, the page shows a banner, and the
> demo's threshold lives in memory where it can never be written into `results/`.
>
> It exists so the API and the loop can be *seen* before anyone has a GPU — never to stand in for
> a measurement.

With real weights and a calibrated evaluator, `make serve` is the same service with SDXL behind
it and no demo flag.

<br>

## How it works

```mermaid
flowchart LR
    K["<b>Brand kit</b><br/>palette · rules<br/>rights-cleared photos"] --> T["<b>Train</b><br/>one LoRA<br/>per brand"]
    T --> S["<b>Select</b><br/>best checkpoint<br/>on val prompts"]
    S --> G["<b>Generate</b><br/>SDXL + LoRA"]
    G --> E{"<b>Evaluate</b><br/>five signals"}
    E -- "pass" --> C["<b>Sign</b><br/>C2PA credential<br/>and read it back"]
    E -- "fail" --> F["<b>Fix</b><br/>reason → change<br/>up to 3 attempts"]
    F --> G
    C --> D["<b>Delivered</b><br/>image + record<br/>+ cost"]
```

### The five signals

Each answers a different question. The first three are scored and weighted; the last two are hard
gates that can only ever reject.

| Signal | The question it answers | How |
|---|---|---|
| **Palette** | Are these the brand's colours? | CIEDE2000 colour distance against the brand palette |
| **Style** | Does it look like this brand? | SigLIP embedding similarity to the brand's own training images |
| **Alignment** | Is it what was asked for? | CLIPScore against the user's prompt, normalised by the base model's median |
| **Text** | Did letters or a logo sneak in? | OCR gate — confident text of meaningful size rejects the image |
| **Safety** | Is it safe to publish? | NSFW classifier gate |

> A gate is not a score. Safety and text sit *outside* the weighted sum on purpose, so no amount
> of beautiful brand styling can outvote them.

### Why the human ratings matter

A system that both generates images and decides whether they are good has an obvious problem: it
marks its own homework. The fix is to split the human ratings in two and never let the halves
touch.

```mermaid
flowchart TD
    H["<b>3 people rate 120 images</b><br/>blind to which model made them"] --> A["<b>calib half</b>"]
    H --> B["<b>heldout half</b>"]
    A --> P["fit the weights and threshold,<br/><i>then freeze them</i>"]
    P --> L["the loop and every<br/>reported number use these"]
    B --> R["report agreement:<br/>Spearman ρ, Krippendorff α<br/><i>never tuned on</i>"]
    L -.->|"judged against"| R
```

On top of that, 50 of the images the loop *accepted* go back to the same raters in a blind
spot-check. If humans do not find them publishable, the pass rate was measuring the wrong thing.

### The retry rules

| Why it failed | What changes on the next attempt |
|---|---|
| Palette | Append the brand's own colour words to the prompt, new seed |
| Style | Raise the LoRA weight by 0.1 (capped at 1.2) |
| Text | Strengthen the negative prompt, new seed |
| Safety | New seed only — **never** weaken a safety setting |

A fix never edits the user's request. The extra words go into a separate field that the pipeline
appends when it *sends* the prompt, because alignment is measured against what the user actually
asked for. Fold the fix into the request and the score drifts upward with every retry while the
image gets no better.

<br>

## Project status

> [!NOTE]
> **The build is complete. Nothing has been measured yet** — and this README will not pretend
> otherwise. Every number below is generated from `results/*.json` by `make report`. Where no
> experiment has run you see `—` and the command that would produce it. No number in this
> repository was ever typed in by hand.

Every ticket in [docs/05](docs/05_TASKS_FOR_CLAUDE_CODE.md) is implemented and tested — T00
through T13, plus both stretch items. **655 tests pass; 5 skip** on a laptop because they need
EasyOCR, torch, Gradio or faiss, which live on the GPU box. Every module that needs model weights
or a GPU takes its backend by injection, so the whole suite runs on a laptop with neither.

What remains is not code, and cannot be written: **the two brand kits**
([docs/03](docs/03_DATA_AND_ENVIRONMENT.md) §3), **a GPU**, and **three human raters**.

<details>
<summary><b>Every component, where it lives, and what runs it</b></summary>

<br>

| Piece | Code | Run by |
|---|---|---|
| Brand kits: schema, provenance gate, near-duplicate training images | [data/kit.py](src/brandforge/data/kit.py) | `make check-data` |
| Seeded val/test prompt sets, disjoint from the training captions | [data/prompts.py](src/brandforge/data/prompts.py) | `make prompts` |
| LoRA training command, preflight, `train_meta.json` | [gen/train.py](src/brandforge/gen/train.py), [scripts/train_lora.sh](scripts/train_lora.sh) | `make train` |
| Checkpoint selection on val prompts, 3% CLIPScore guard | [gen/select.py](src/brandforge/gen/select.py) | `make select` |
| SDXL + per-brand LoRA, LCM fast path, synchronized GPU timing | [gen/pipeline.py](src/brandforge/gen/pipeline.py) | `make gen-eval` |
| Five evaluator signals and the gated composite | [eval/](src/brandforge/eval/) | `make score` |
| Rating set, brand boards, blind rating app for three raters | [human/rating_app.py](src/brandforge/human/rating_app.py) | `make boards`, `make rating-set`, `make rating-app` |
| Calibration on the calib half; agreement reported on heldout | [eval/calibrate.py](src/brandforge/eval/calibrate.py) | `make calibrate` |
| Verify-and-regenerate loop, GPU-seconds per accepted image | [loop/regenerate.py](src/brandforge/loop/regenerate.py) | `make loop` |
| Cross-brand leakage, both directions | [eval/leakage.py](src/brandforge/eval/leakage.py) | `make leakage` |
| Four-step LCM benchmark on the same prompts and seeds | [gen/fast_path.py](src/brandforge/gen/fast_path.py) | `make fast-path` |
| Blind human spot-check of delivered images | [human/spotcheck.py](src/brandforge/human/spotcheck.py) | `make spotcheck` |
| C2PA signing, read-back, and a deliberate tamper check | [provenance/c2pa_sign.py](src/brandforge/provenance/c2pa_sign.py) | `make sign` |
| Memorization check: SigLIP index + base-model control | [retrieval/index.py](src/brandforge/retrieval/index.py) | `make neardup` |
| HTTP service, one request through the same loop | [serve/api.py](src/brandforge/serve/api.py) | `make serve` |
| The page it serves at `/` | [serve/web/index.html](src/brandforge/serve/web/index.html) | `make serve`, `make demo` |
| Demo mode: all of the above without a GPU | [serve/demo.py](src/brandforge/serve/demo.py) | `make demo` |
| Tables, galleries, write-up, resume numbers | [report/](src/brandforge/report/) | `make report`, `make resume-numbers` |

</details>

<!-- BEGIN GENERATED: results -->
<!-- Written by `make report` from results/*.json. Do not edit by hand (hard rule 6). -->

## Results

**No experiment has been run yet**, so there is nothing here to report. The table
below is the shape of the answer, not an answer. Every cell is filled by
`make report` from `results/*.json` once the runs exist; see *Reproducing it* in
[WRITEUP.md](WRITEUP.md) for the order.

| Brand | Pass rate base → LoRA (Δ, 95% CI) | CLIPScore ratio | Loop accept ≤3 | GPU-s / accepted | Human publishable (accepted) | LCM speedup / Δpass | Leakage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | — | — | — | — | — | — | — |
| B | — | — | — | — | — | — | — |

Evaluator agreement: Spearman ρ = — on the heldout half (n = —), AUROC = —, inter-rater α = —.

### Acceptance targets

| Target | Claim | Verdict | Measured |
| --- | --- | --- | --- |
| B1 | LoRA raises the brand pass rate by ≥ 20 points over base, CI excludes 0 | not measured | — |
| B2 | Prompt alignment preserved: mean CLIPScore within 3% of base | not measured | — |
| B3 | Evaluator vs mean human rating: Spearman ≥ 0.5 on the heldout half | not measured | — |
| B4 | The loop accepts ≥ 85% of requests within 3 attempts | not measured | — |
| B5 | GPU-seconds per accepted image reported, with a CI | not measured | — |
| B6 | Humans rate ≥ 80% of loop-accepted images publishable | not measured | — |
| B7 | 4-step LCM path ≥ 3× faster per image, pass-rate drop ≤ 8 points | not measured | — |
| B8 | Cross-brand leakage ≤ 10% | not measured | — |
| B9 | 100% of delivered images carry a C2PA manifest that reads back | not measured | — |

### Not measured yet

| Result | Produced by |
|---|---|
| `results/c2pa.json` | `make sign` |
| `results/evaluator_agreement.json` | `make calibrate` |
| `results/fast_path.json` | `make fast-path` |
| `results/kit_stats.json` | `make check-data` |
| `results/leakage.json` | `make leakage` |
| `results/loop_a.json` | `make loop` |
| `results/loop_b.json` | `make loop` |
| `results/loop_macro.json` | `make loop` |
| `results/lora_vs_base_a.json` | `make calibrate` |
| `results/lora_vs_base_b.json` | `make calibrate` |
| `results/lora_vs_base_macro.json` | `make calibrate` |
| `results/neardup.json` | `make neardup` |
| `results/spotcheck.json` | `make spotcheck` |

<!-- END GENERATED: results -->

<br>

## The rules this project runs on

Enforced by code and tests, not by good intentions.

| | Rule | Why |
|---|---|---|
| 1 | **No invented numbers.** Metrics reach the docs only through `write_result()` and `make report`. | A number you cannot trace to a run is a number you made up. |
| 2 | **Rights-cleared data only.** Every training image needs a provenance row, and the loader refuses one without it. Nothing is ever downloaded from the web in code. | The whole premise is a model a company could legally use. |
| 3 | **No real brands, logos, trademarks or identifiable people** anywhere — data, prompts or outputs. | Both brands here are invented. |
| 4 | **Splits are sacred.** The 200 test prompts per brand tune nothing. Calibration uses the calib half; agreement is reported on the heldout half. | Tuning on your test set means your results only describe your test set. |
| 5 | **Matched comparisons.** Base vs LoRA vs LCM use the same prompts and the same seeds. | Otherwise a difference might just be a different random draw. |
| 6 | **Never hand-edit `results/*.json` or `RESULTS.md`.** | They are outputs, not drafts. |
| 7 | **GPU timing synchronizes the device** before reading the clock. | CUDA is asynchronous: time it naively and you measure when the work was *queued*. |
| 8 | **Tests for every module**, small conventional commits. | 655 of them so far. |

<br>

## Repository layout

```
brands/<id>/            brand.yaml (palette, rules, trigger) · train/ · provenance.csv
prompts/                generated val/test prompt sets, committed
src/brandforge/
  data/                 brand kit loading + validation · prompt generation
  gen/                  training command · checkpoint selection · SDXL pipeline · fast path
  eval/                 palette · style · align · text · safety · composite · calibrate · leakage
  loop/                 the verify-and-regenerate policy
  human/                brand boards · rating app · spot-check
  provenance/           C2PA signing and read-back
  retrieval/            SigLIP + FAISS near-duplicate index
  serve/                FastAPI service · web page · demo mode
  report/               RESULTS.md, the README table, galleries, WRITEUP.md
  common/               statistics · run manifests · sidecars
tests/                  655 tests, no GPU required
results/                generated JSON — the only place a metric may live
runs/                   gitignored: images, checkpoints, logs
```

<br>

## Documentation

| File | Covers |
|---|---|
| [docs/01_PROJECT_PLAN.md](docs/01_PROJECT_PLAN.md) | 10-day plan, acceptance targets B1–B9, cut list |
| [docs/02_SYSTEM_DESIGN.md](docs/02_SYSTEM_DESIGN.md) | Architecture, every component, data formats, decisions to defend |
| [docs/03_DATA_AND_ENVIRONMENT.md](docs/03_DATA_AND_ENVIRONMENT.md) | Building the brand kits legally, GPU, environment, model downloads |
| [docs/04_EVALUATION.md](docs/04_EVALUATION.md) | Metrics, the human-rating protocol, statistics, the circularity fix |
| [docs/05_TASKS_FOR_CLAUDE_CODE.md](docs/05_TASKS_FOR_CLAUDE_CODE.md) | Ordered tickets, each with its status and done-check |
| [docs/06_API_REFERENCE.md](docs/06_API_REFERENCE.md) | Offline cheat-sheet: diffusers, LCM-LoRA, SigLIP, CLIPScore, EasyOCR, C2PA |
| [docs/07_RESUME_AND_INTERVIEW.md](docs/07_RESUME_AND_INTERVIEW.md) | Result → placeholder map, deep-dive questions |
| [WRITEUP.md](WRITEUP.md) | Generated: design, results, the circularity argument, limitations |
| [CLAUDE.md](CLAUDE.md) | Hard rules, commands, layout |

<br>

## Running it for real

```bash
make setup          # the GPU box: model stack, rating apps, everything
make setup-demo     # a laptop: the same code without torch, diffusers, EasyOCR or Gradio
make test           # must be green before anything else
```

**Before any generation work, build the two brand kits**
([docs/03](docs/03_DATA_AND_ENVIRONMENT.md) §3). That step is manual, it is the slowest part of
the project, and nothing downstream is valid without it. Then:

```bash
make check-data     # validates both kits + provenance; fails on any violation
make prompts        # seeded val/test prompt sets
```

`brands/<id>/train/` does not exist until you add images to it, and it must contain nothing but
images and `metadata.jsonl`. Set `gpu_usd_per_hour` in `configs/default.yaml` before the loop
runs, or the cost-per-accepted-image figure cannot be reported.

From there the run order is fixed, and §6 of [WRITEUP.md](WRITEUP.md) lists it as one block of
commands. Two places in it are not interchangeable: `make score` comes before `make calibrate`,
because calibration re-decides stored signals rather than re-running a model, and `make calibrate`
comes before `make loop`, because the loop needs a frozen threshold. The full command list is in
[CLAUDE.md](CLAUDE.md); [docs/05](docs/05_TASKS_FOR_CLAUDE_CODE.md) keeps the per-ticket
done-checks.

<br>

## Known limitations

<details open>
<summary><b>Stated up front, because they are the interesting part</b></summary>

<br>

- **The base model is not commercially clean.** The LoRA training data is rights-cleared, but
  SDXL's base model was trained on web-scale data. A commercially safe product needs a
  commercially safe base model — which is precisely the differentiator this project is built to
  reason about, not one it claims to solve.
- **The C2PA certificates are development certificates.** Either the public test fixtures from the
  c2pa-python repository, or a throwaway chain from
  `python -m brandforge.provenance.c2pa_sign --make-test-cert`, which needs no network. The root
  is on no trust list, every reader reports `signingCredential.untrusted`, and `results/c2pa.json`
  records `signer_trusted: false`.

  Read the validation state carefully: current c2pa-python can report **"Valid" while the signer
  is untrusted**, because "valid" there means the manifest is internally consistent and the pixels
  are unmodified — not that anyone vouches for who signed it. The claim this project makes is
  *"the credential is intact, bound to these pixels, and says exactly what the loop's own log
  says"*, and `make sign` checks all three — including by tampering with a copy on purpose and
  confirming the reader notices.
- **Three raters is a small panel.** Krippendorff's α is reported so you can see how much they
  agreed, and a low α caps how high the evaluator's agreement can possibly go. Both numbers are
  reported together or not at all.
- **The memorization check has two bounds.** The threshold is fitted against *augmented* training
  images, which are easier to match than a real reconstruction, and against negatives assumed not
  to be copies. The base-model flag rate is reported beside it as a control, because base images
  cannot have memorized a training set they never saw.
- **Model licences**, including SDXL's CreativeML Open RAIL++-M and its use-based restrictions,
  are listed in [docs/03](docs/03_DATA_AND_ENVIRONMENT.md) §2.

</details>

<br>

## License

[MIT](LICENSE) — the code in this repository. Copyright (c) 2026 Sarvesh Waghmare.

Two things the MIT licence does **not** cover, because they are not mine to license:
the **model weights** (SDXL is CreativeML Open RAIL++-M, with use-based restrictions —
see [docs/03](docs/03_DATA_AND_ENVIRONMENT.md) §2), and the **brand-kit images**, which
carry whatever licence their `provenance.csv` row records.
