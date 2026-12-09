PY ?= .venv/bin/python
BRAND ?= a
PORT ?= 8000
SET ?=

.PHONY: setup setup-demo demo check-data prompts train select gen-eval score leakage fast-path boards rating-set rating-images rating-app calibrate loop loop-log spotcheck-set spotcheck-app spotcheck test-cert sign neardup serve test lint gallery report resume-numbers

setup:              # the GPU box: model stack, rating apps, everything
	python3.11 -m venv .venv && .venv/bin/pip install -e ".[gpu,apps,dev]"

setup-demo:         # a laptop: no torch, no diffusers; runs `make test` and `make demo`
	python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"

check-data:
	$(PY) -m brandforge.data.kit --check

prompts:
	$(PY) -m brandforge.data.prompts --config configs/default.yaml

train:              # (GPU)
	PY=$(PY) bash scripts/train_lora.sh $(BRAND)

select:             # (GPU)
	$(PY) scripts/select_ckpt.py --brand $(BRAND)

gen-eval:           # (GPU) G0/G1/G2 on test prompts
	$(PY) -m brandforge.gen.pipeline --all-test-sets

score:
	$(PY) -m brandforge.eval.run $(if $(SET),--set $(SET),--all)

boards:             # brand boards the raters judge against
	$(PY) -m brandforge.human.board

rating-set:         # plan + write human/rating_set.csv (images must exist)
	$(PY) -m brandforge.human.rating_set --build

rating-images:      # (GPU) render exactly the 120 planned rating images
	$(PY) -m brandforge.human.rating_set --generate --build

rating-app:
	$(PY) -m brandforge.human.rating_app --mode rating

calibrate:
	$(PY) scripts/calibrate.py

loop:               # (GPU)
	$(PY) -m brandforge.loop.regenerate --all-brands

loop-log:           # read a sample of attempt logs (T09 done-check)
	$(PY) -m brandforge.loop.regenerate --all-brands --show 10

leakage:
	$(PY) -m brandforge.eval.leakage

fast-path:          # (GPU) tune LCM CFG on val, then time G1 vs G2
	$(PY) -m brandforge.gen.fast_path --tune

spotcheck-set:      # sample 50 delivered images for the blind spot-check
	$(PY) -m brandforge.human.spotcheck --build

spotcheck-app:
	$(PY) -m brandforge.human.rating_app --mode spotcheck

spotcheck:          # majority-publishable rate with a Wilson CI
	$(PY) -m brandforge.human.spotcheck --report

test-cert:          # throwaway C2PA signing credentials (offline, untrusted by design)
	$(PY) -m brandforge.provenance.c2pa_sign --make-test-cert

sign:
	$(PY) -m brandforge.provenance.c2pa_sign --all

neardup:            # memorization check: near-duplicate index over the training images
	$(PY) -m brandforge.retrieval.index

demo:               # the service and its page with placeholder images -- no GPU, no weights
	$(PY) -m brandforge.serve.demo --host 127.0.0.1 --port $(PORT) \
	  $(if $(CERTS),--certs $(CERTS) --key $(KEY),)

serve:              # (GPU) FastAPI service on 127.0.0.1:8000; CERTS=... KEY=... to sign
	$(PY) -m brandforge.serve.api $(if $(CERTS),--certs $(CERTS) --key $(KEY),)

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

gallery:            # per-brand base / LoRA / loop-accepted figure
	$(PY) -m brandforge.report.gallery

report:             # RESULTS.md + README table + galleries + WRITEUP.md
	$(PY) scripts/make_report.py

resume-numbers:
	$(PY) scripts/make_report.py --resume
