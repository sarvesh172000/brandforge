# 06 · API reference (offline cheat-sheet): BrandForge

✅ = executed while writing this kit. 🔎 = argument names checked against the current source or official example. Others follow the documented APIs; if a name differs in your installed version, read the installed source.

## 1. LoRA training command 🔎 (all flags exist in the current script)
```bash
accelerate launch scripts/train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 \
  --pretrained_vae_model_name_or_path madebyollin/sdxl-vae-fp16-fix \
  --train_data_dir brands/a/train --image_column image --caption_column text \
  --resolution 1024 --random_flip \
  --train_batch_size 1 --gradient_accumulation_steps 4 --gradient_checkpointing \
  --rank 16 --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 \
  --max_train_steps 1500 --checkpointing_steps 500 \
  --mixed_precision fp16 --use_8bit_adam --seed 42 \
  --validation_prompt "bfa style, red running shoe on wet asphalt" \
  --output_dir runs/lora_a
```
`make train BRAND=a` builds exactly this command from `configs/train.yaml` (`brandforge.gen.train`), runs its preflight checks and records the argv, the run manifest and the training script's SHA-256 in `runs/lora_a/train_meta.json`; the flags below are the reference it generates against.

`--train_data_dir` loads with the HF ImageFolder loader and **requires `metadata.jsonl`** (`{"file_name": ..., "text": ...}`) in that folder. The final LoRA is saved to `--output_dir` via `save_lora_weights` (a `.safetensors` file); intermediate checkpoints go to `checkpoint-<step>/`. `brands/a/train/` holds only images + metadata.jsonl; `brand.yaml` and `provenance.csv` live one level up so the ImageFolder loader never sees them. If `--image_column image` errors in your version, drop the flag (`image` is the ImageFolder default).

## 2. Inference: SDXL + brand LoRA (+ LCM-LoRA)
```python
import torch
from diffusers import StableDiffusionXLPipeline, AutoencoderKL, LCMScheduler

vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", vae=vae,
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
default_sched = pipe.scheduler

pipe.load_lora_weights("runs/lora_a", adapter_name="brand_a")
pipe.load_lora_weights("runs/lora_b", adapter_name="brand_b")
pipe.load_lora_weights("latent-consistency/lcm-lora-sdxl", adapter_name="lcm")

def set_mode(mode, brand):
    if mode == "base":
        pipe.disable_lora(); pipe.scheduler = default_sched; return dict(num_inference_steps=30, guidance_scale=6.0)
    pipe.enable_lora()
    if mode == "lora":
        pipe.set_adapters([f"brand_{brand}"], adapter_weights=[1.0]); pipe.scheduler = default_sched
        return dict(num_inference_steps=30, guidance_scale=6.0)
    if mode == "lora_lcm":
        pipe.set_adapters([f"brand_{brand}", "lcm"], adapter_weights=[1.0, 1.0])
        pipe.scheduler = LCMScheduler.from_config(default_sched.config)
        return dict(num_inference_steps=4, guidance_scale=1.5)

kw = set_mode("lora", "a")
gens = [torch.Generator("cuda").manual_seed(s) for s in seeds]
images = pipe(prompt=prompts, negative_prompt=[neg]*len(prompts), generator=gens,
              height=1024, width=1024, **kw).images
```
Timing: `torch.cuda.synchronize(); t0=time.perf_counter(); ...; torch.cuda.synchronize(); dt=time.perf_counter()-t0`.

## 3. SigLIP style embeddings
```python
from transformers import AutoModel, AutoProcessor
m = AutoModel.from_pretrained("google/siglip-so400m-patch14-384", torch_dtype=torch.float16).to("cuda").eval()
p = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
with torch.no_grad():
    inputs = p(images=pil_list, return_tensors="pt").to("cuda")
    emb = m.get_image_features(**inputs).float()
emb = torch.nn.functional.normalize(emb, dim=-1)
centroid = torch.nn.functional.normalize(train_emb.mean(0), dim=-1)
style = emb @ centroid          # cosine similarity
```

## 4. CLIPScore (torchmetrics)
```python
from torchmetrics.multimodal.clip_score import CLIPScore
metric = CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to("cuda")
img_t = torch.from_numpy(np.array(pil)).permute(2, 0, 1).unsqueeze(0).to("cuda")   # uint8 [1,3,H,W]
score = metric(img_t, [prompt_without_trigger]).item()    # 100 * max(cos, 0)
metric.reset()
```
CLIP's text encoder truncates at 77 tokens; keep prompts short.

## 5. OCR gate (EasyOCR)
```python
import easyocr, numpy as np
reader = easyocr.Reader(["en"], gpu=True)            # create once
dets = reader.readtext(np.array(pil))                # [(bbox, text, conf), ...]
H, W = pil.height, pil.width
def area(b): xs=[p[0] for p in b]; ys=[p[1] for p in b]; return (max(xs)-min(xs))*(max(ys)-min(ys))/(H*W)
text_ok = not any(conf >= 0.5 and area(b) >= 0.003 for b, _, conf in dets)
```

## 6. NSFW gate
```python
from transformers import pipeline
clf = pipeline("image-classification", model="Falconsai/nsfw_image_detection", device=0)
p_nsfw = next(x["score"] for x in clf(pil) if x["label"].lower() == "nsfw")
safe_ok = p_nsfw < 0.5
```
Labels are `normal` / `nsfw`; print `clf.model.config.id2label` once to confirm.

## 7. C2PA signing and reading 🔎 (adapted from the official `examples/sign.py`)
```python
import json, c2pa
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

certs = open("certs/es256_certs.pem", "rb").read()
key = serialization.load_pem_private_key(open("certs/es256_private.key", "rb").read(), password=None)
def sign_cb(data: bytes) -> bytes:
    return key.sign(data, ec.ECDSA(hashes.SHA256()))

manifest = {
    "claim_generator_info": [{"name": "brandforge", "version": "0.1.0"}],
    "format": "image/jpeg",
    "title": out_name,
    "ingredients": [],
    "assertions": [
        {"label": "c2pa.actions", "data": {"actions": [{
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"}]}},
        {"label": "com.brandforge.compliance", "data": {
            "brand": "a", "lora_sha256": lora_hash, "attempt": attempt, "scores": scores}},
    ],
}
with c2pa.Context() as ctx:
    with c2pa.Signer.from_callback(sign_cb, c2pa.C2paSigningAlg.ES256, certs.decode("utf-8"),
                                   "http://timestamp.digicert.com") as signer:
        with c2pa.Builder(manifest, ctx) as builder:
            builder.sign_file(src_jpg, dst_jpg, signer)
    with open(dst_jpg, "rb") as f, c2pa.Reader("image/jpeg", f, context=ctx) as reader:
        report = json.loads(reader.json())
```
- The timestamp URL needs internet at signing time. If you're offline, check whether your installed version accepts an empty/None TSA URL (see `docs/c2pa_examples`).
- Without loaded trust settings the validation state reads "Invalid" (untrusted test cert). Your check is "manifest present + custom assertion matches the log", not "trusted".
  - **Measured on c2pa-python 0.39 / c2pa-rs 0.92 this is no longer true of the state**: `get_validation_state()` returns `Valid` and the untrusted-credential failure appears in `get_validation_results()` under `activeManifest.failure` as `signingCredential.untrusted`. Read trust from the results, never from the state. The conclusion is unchanged — your check is still "present + matches the log".
  - A **single self-signed certificate fails** with `Signature: the certificate is invalid`. Supply a chain (leaf then issuer) in the PEM you hand to `Signer.from_callback`.
  - An assertion written as `c2pa.actions` reads back as `c2pa.actions.v2`.
  - Reading a file with no manifest raises `ManifestNotFound`, it does not return an empty report.
- If `c2pa.Context` doesn't exist in your installed version, follow `docs/c2pa_examples/sign.py` from that version.

## 8. Palette adherence ✅ (in skeleton: `eval/palette.py`)
CIEDE2000 per pixel to the nearest palette color; share of pixels with ΔE < 20. Tested: on-palette 1.0, off-palette 0.0, half/half 0.5.

## 9. Agreement statistics ✅
```python
import krippendorff
from scipy.stats import spearmanr
alpha = krippendorff.alpha(reliability_data=ratings_raters_x_items, level_of_measurement="ordinal")
rho, p = spearmanr(evaluator_scores, ratings.mean(axis=0))
from sklearn.metrics import roc_auc_score
auroc = roc_auc_score(majority_publishable, evaluator_scores)
```

## 10. Near-duplicate index (stretch)
```python
import faiss
index = faiss.IndexFlatIP(d); index.add(train_emb.numpy().astype("float32"))   # normalized vectors
sims, ids = index.search(gen_emb.numpy().astype("float32"), 1)
flag = sims[:, 0] >= theta
```

## 11. Gradio rating app (minimal)
```python
import gradio as gr
with gr.Blocks() as demo:
    board = gr.Image(label="Brand board"); img = gr.Image(label="Image to rate")
    score = gr.Radio([1, 2, 3, 4, 5], label="On-brand (1–5)"); pub = gr.Radio(["yes", "no"], label="Publishable?")
    note = gr.Textbox(label="Note (optional)"); btn = gr.Button("Submit & next")
    btn.click(submit_and_next, [score, pub, note], [board, img, score, pub, note])
demo.launch()
```
