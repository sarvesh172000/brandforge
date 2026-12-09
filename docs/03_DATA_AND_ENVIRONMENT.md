# 03 · Data and environment: BrandForge

## 1. Hardware
| Need | Minimum | Notes |
|---|---|---|
| GPU | 1 × 24 GB (RTX 4090 / L4 / A10G / 3090) | SDXL LoRA training at 1024² fits with gradient checkpointing + 8-bit Adam; inference at fp16 |
| Disk | ≥ 60 GB | SDXL weights (~7 GB fp16 variant), CLIP/SigLIP, generated images |
| Your time | ~1 day before day 1 | Building the brand kits (§3) |

Record the actual GPU price in `configs/default.yaml → gpu_usd_per_hour`.

## 2. Environment (two installs, one dependency list)
`pyproject.toml` splits the dependencies where the hardware splits them:

| Install | Command | What it gets you |
|---|---|---|
| base | `make setup-demo` | the whole test suite (5 skips), `make report`, `make sign`, `make neardup` on the numpy path, and `make demo` |
| + `gpu`, `apps` | `make setup` | training, generation, the five real signals, the rating apps — the GPU box |

```bash
make setup          # python3.11 -m venv .venv && pip install -e ".[gpu,apps,dev]"
make setup-demo     # python3.11 -m venv .venv && pip install -e ".[dev]"
pip freeze > requirements.lock      # commit; don't upgrade mid-project
```
Install the CUDA build of torch first on the GPU box if the default wheel is not the one you want.
`bitsandbytes` is declared behind a `platform_system == "Linux"` marker, because `--use_8bit_adam` (set in `configs/train.yaml`) needs it on the GPU box but it has no macOS build. `faiss-cpu` sits in the `gpu` extra for the same kind of reason: it has no wheel everywhere, and `retrieval/index.py` falls back to an exact numpy search that is equivalent rather than approximate.
Download models once:
```bash
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --include "*.json" "*.txt" "*fp16.safetensors" "tokenizer*/*"
huggingface-cli download madebyollin/sdxl-vae-fp16-fix
huggingface-cli download latent-consistency/lcm-lora-sdxl
huggingface-cli download google/siglip-so400m-patch14-384
huggingface-cli download openai/clip-vit-large-patch14
huggingface-cli download Falconsai/nsfw_image_detection
```
If a `--include` pattern misses files, download the repo without `--include`; it's larger but always works. **Model licenses:** SDXL is under the CreativeML Open RAIL++-M license (use-based restrictions; read it and link it in your README). Check each model card's license once and list them in README.

## 3. Building the brand kits (the part only you can do)

### Allowed sources (record each in `provenance.csv`)
| Source | License value | Notes |
|---|---|---|
| Photos you take | `own_photo` | Best option. No identifiable people, no visible logos/trademarks (cover or crop them). |
| Openverse with the CC0 / Public Domain Mark filter | `CC0` / `PDM` | Keep the original URL in `url_or_note` |
| Wikimedia Commons files marked public domain or CC0 | `PDM` / `CC0` | Same |
| Images you generate and then grade (only if short on images) | `generated_by_me` | Keep these to ≤ 25% of a kit and note it in the README |

**Avoid:** Unsplash/Pexels (their own licenses, not CC0), stock sites, anything with people's faces, product photos showing real brands.

### Make the look consistent (this is what the LoRA learns)
1. Choose a palette of 4–6 colors per brand. Make the two brands clearly different (e.g. A: navy/red/cream/black; B: amber/terracotta/sand/teal).
2. Shoot or collect 60–80 images per brand that fit the imagery rules.
3. Apply **one consistent color grade per brand** to every image: the same preset in Lightroom (on-theme for Adobe), or a Python LUT/color-transfer script. The grade is the brand's visual signature.
4. Crop to at least 1024 px on the short side; export JPEG quality 95.
5. Caption each image: `"<trigger>, <subject>, <setting>, <composition>, <lighting>"`. Describe content, **not** the style (the trigger token carries the style).
6. Fill `provenance.csv`; run `make check-data`.

**Brand names:** invent them and make sure they aren't real brands before using them anywhere (a quick web search is enough).

## 4. diffusers training script version
The training script lives in the diffusers repo under `examples/text_to_image/train_text_to_image_lora_sdxl.py`. The copy on `main` calls `check_min_version(...)` with a **development** version, so it fails against a pip release. Do one of these:
```bash
# Option A (recommended): get the script from the tag matching your installed diffusers
V=$(python -c "import diffusers;print(diffusers.__version__)")
wget -O scripts/train_text_to_image_lora_sdxl.py \
  https://raw.githubusercontent.com/huggingface/diffusers/v$V/examples/text_to_image/train_text_to_image_lora_sdxl.py
# Option B: install diffusers from source, then use the main-branch script
pip install git+https://github.com/huggingface/diffusers
```
Download the script once on day 1 and commit it, so you never need the network again for training.

## 5. C2PA test certificates
```bash
git clone --depth 1 https://github.com/contentauth/c2pa-python /tmp/c2pa-python
mkdir -p certs && cp /tmp/c2pa-python/tests/fixtures/es256_certs.pem /tmp/c2pa-python/tests/fixtures/es256_private.key certs/
cp -r /tmp/c2pa-python/examples docs/c2pa_examples     # offline copy of the official examples for your installed version
```
These are **public test credentials**, fine for a demo. Readers will report the signer as untrusted; document that. Never use them for anything real.

## 6. Troubleshooting
| Symptom | Fix |
|---|---|
| OOM while training | `--train_batch_size 1 --gradient_accumulation_steps 4 --gradient_checkpointing --use_8bit_adam --mixed_precision fp16`; add `--enable_xformers_memory_efficient_attention` if xformers is installed |
| Black/NaN images in fp16 | Use the `madebyollin/sdxl-vae-fp16-fix` VAE |
| `check_min_version` error | §4 above |
| LoRA has no visible effect | Did you include the trigger in prompts? Is the adapter weight 1.0? Did `set_adapters` include it? |
| EasyOCR slow | `gpu=True`; resize to 1024 long side before OCR; reuse one `Reader` instance |
| c2pa import or signature errors | Compare against `docs/c2pa_examples/sign.py` from your installed version (the API changed across versions) |
